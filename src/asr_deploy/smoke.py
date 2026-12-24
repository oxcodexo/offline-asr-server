"""End-to-end GPU smoke check for enabled models through the public API."""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from asr_deploy.acceptance import (
    DEFAULT_BASE_URL,
    DEFAULT_REQUEST_TIMEOUT,
    ApiClient,
    AudioUpload,
    HttpResponse,
    HttpTransport,
    decode_json_object,
    redact_secret,
    resolve_api_key,
)
from asr_deploy.common import DeploymentError
from asr_deploy.fixtures import (
    AcceptanceError,
    Fixture,
    SelectedFixture,
    load_fixture_catalog,
    load_model_manifest,
    resolve_fixture_selections,
    select_models,
)
from asr_gateway.languages import normalize_language

_DURATION_EPSILON_SECONDS = 0.001
_SRT_TIMESTAMP = r"(?:\d{2,}):[0-5]\d:[0-5]\d,\d{3}"
_SRT_TIMING_LINE = re.compile(
    rf"^({_SRT_TIMESTAMP}) --> ({_SRT_TIMESTAMP})$"
)
_SRT_TIMESTAMP_VALUE = re.compile(r"^(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})$")
_VTT_TIMESTAMP = r"(?:(?:\d{2,}):)?[0-5]\d:[0-5]\d\.\d{3}"
_VTT_TIMING_LINE = re.compile(
    rf"^({_VTT_TIMESTAMP}) --> ({_VTT_TIMESTAMP})$"
)
_VTT_TIMESTAMP_VALUE = re.compile(
    r"^(?:(\d{2,}):)?([0-5]\d):([0-5]\d)\.(\d{3})$"
)


@dataclass(frozen=True)
class TranscriptSegment:
    """One timestamped segment returned by ``verbose_json``."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    """Validated ``verbose_json`` transcription response."""

    text: str
    language: str
    duration: float
    segments: tuple[TranscriptSegment, ...]


@dataclass(frozen=True)
class SubtitleCue:
    """One parsed SRT or WebVTT cue with millisecond timestamps."""

    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class SmokeModelResult:
    """Pass/fail result and request timings for one enabled model."""

    model_id: str
    fixture_id: str
    fixture_path: Path
    language_requested: str | None
    language_returned: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None


def _finite_number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AcceptanceError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise AcceptanceError(f"{label} must be a finite number")
    return number


def _non_empty_string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceError(f"{label} must be a non-empty string")
    return value.strip()


def validate_returned_language(value: object, *, selection: SelectedFixture) -> str:
    """Validate and canonicalize the language reported by the API."""

    model_id = selection.model.id
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceError(f"model {model_id!r} returned an empty language")
    try:
        canonical = normalize_language(value)
    except ValueError as exc:
        raise AcceptanceError(
            f"model {model_id!r} returned invalid language {value!r}: {exc}"
        ) from None
    if selection.allowed_languages and canonical not in selection.allowed_languages:
        expected = ", ".join(sorted(selection.allowed_languages))
        raise AcceptanceError(
            f"model {model_id!r} returned language {canonical!r}; expected one "
            f"declared/fixture-compatible language: {expected}"
        )
    return canonical


def validate_verbose_json(
    payload: object, *, selection: SelectedFixture
) -> Transcript:
    """Validate transcript text, language, duration, and monotonic segments."""

    if not isinstance(payload, dict):
        raise AcceptanceError("verbose_json response must be a JSON object")
    model_id = selection.model.id
    text = _non_empty_string(
        payload.get("text"), label=f"model {model_id!r} verbose_json text"
    )
    language = validate_returned_language(
        payload.get("language"), selection=selection
    )
    duration = _finite_number(
        payload.get("duration"),
        label=f"model {model_id!r} verbose_json duration",
    )
    if duration <= 0:
        raise AcceptanceError(
            f"model {model_id!r} verbose_json duration must be positive, got {duration}"
        )
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise AcceptanceError(
            f"model {model_id!r} verbose_json segments must be a non-empty list"
        )
    segments: list[TranscriptSegment] = []
    previous_end: float | None = None
    for index, raw in enumerate(raw_segments):
        label = f"model {model_id!r} verbose_json segments[{index}]"
        if not isinstance(raw, dict):
            raise AcceptanceError(f"{label} must be an object")
        start = _finite_number(raw.get("start"), label=f"{label}.start")
        end = _finite_number(raw.get("end"), label=f"{label}.end")
        if start < 0:
            raise AcceptanceError(f"{label}.start must be non-negative")
        if end < start:
            raise AcceptanceError(
                f"{label} end {end} is before start {start}"
            )
        if end > duration + _DURATION_EPSILON_SECONDS:
            raise AcceptanceError(
                f"{label}.end {end} exceeds reported duration {duration}"
            )
        if (
            previous_end is not None
            and start < previous_end - _DURATION_EPSILON_SECONDS
        ):
            raise AcceptanceError(
                f"{label}.start {start} is not monotonic after previous end "
                f"{previous_end}"
            )
        segment_text = _non_empty_string(raw.get("text"), label=f"{label}.text")
        segments.append(
            TranscriptSegment(start=start, end=end, text=segment_text)
        )
        previous_end = end
    return Transcript(
        text=text,
        language=language,
        duration=duration,
        segments=tuple(segments),
    )


def _parse_timestamp_ms(value: str, *, pattern: re.Pattern[str], label: str) -> int:
    match = pattern.fullmatch(value.strip())
    if match is None:
        raise AcceptanceError(f"{label} has invalid timestamp {value!r}")
    hours_text, minutes_text, seconds_text, millis_text = match.groups()
    hours = int(hours_text) if hours_text is not None else 0
    minutes = int(minutes_text)
    seconds = int(seconds_text)
    millis = int(millis_text)
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def _validate_cues(
    raw_cues: Sequence[tuple[int, int, str]], *, label: str
) -> tuple[SubtitleCue, ...]:
    if not raw_cues:
        raise AcceptanceError(f"{label} must contain at least one cue")
    cues: list[SubtitleCue] = []
    previous_end = 0
    for index, (start_ms, end_ms, text) in enumerate(raw_cues, start=1):
        if end_ms <= start_ms:
            raise AcceptanceError(
                f"{label} cue {index} must end after it starts"
            )
        if start_ms < previous_end:
            raise AcceptanceError(
                f"{label} cue {index} overlaps or moves backwards in time"
            )
        cues.append(SubtitleCue(start_ms=start_ms, end_ms=end_ms, text=text))
        previous_end = end_ms
    return tuple(cues)


def parse_srt_cues(text: str) -> tuple[SubtitleCue, ...]:
    """Parse and validate SubRip (SRT) formatting and cue ordering."""

    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.strip()
    if not stripped:
        raise AcceptanceError("SRT response is empty")
    blocks = re.split(r"\n[ \t]*\n", stripped)
    raw_cues: list[tuple[int, int, str]] = []
    expected_index = 1
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3:
            raise AcceptanceError(
                f"SRT cue {expected_index} is missing index, timing, or text"
            )
        index_text = lines[0].strip()
        if index_text != str(expected_index):
            raise AcceptanceError(
                f"SRT cue index {index_text!r} is not sequential "
                f"(expected {expected_index})"
            )
        timing = _SRT_TIMING_LINE.fullmatch(lines[1].strip())
        if timing is None:
            raise AcceptanceError(
                f"SRT cue {expected_index} has invalid timing line {lines[1]!r}"
            )
        start_ms = _parse_timestamp_ms(
            timing.group(1), pattern=_SRT_TIMESTAMP_VALUE, label="SRT cue"
        )
        end_ms = _parse_timestamp_ms(
            timing.group(2), pattern=_SRT_TIMESTAMP_VALUE, label="SRT cue"
        )
        body_lines = [line for line in lines[2:] if line.strip()]
        if len(body_lines) != len(lines) - 2 or not body_lines:
            raise AcceptanceError(f"SRT cue {expected_index} has empty text")
        raw_cues.append((start_ms, end_ms, "\n".join(body_lines).strip()))
        expected_index += 1
    return _validate_cues(raw_cues, label="SRT")


def parse_vtt_cues(text: str) -> tuple[SubtitleCue, ...]:
    """Parse and validate WebVTT formatting and cue ordering."""

    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "WEBVTT":
        raise AcceptanceError("VTT response must start with WEBVTT")
    body = "\n".join(lines[1:]).strip()
    if not body:
        raise AcceptanceError("VTT response contains no cues")
    blocks = re.split(r"\n[ \t]*\n", body)
    raw_cues: list[tuple[int, int, str]] = []
    for cue_number, block in enumerate(blocks, start=1):
        block_lines = block.split("\n")
        timing_index = 0
        if "-->" not in block_lines[0]:
            timing_index = 1
        if timing_index >= len(block_lines):
            raise AcceptanceError(f"VTT cue {cue_number} is missing a timing line")
        timing_line = block_lines[timing_index].strip()
        timing = _VTT_TIMING_LINE.fullmatch(timing_line)
        if timing is None:
            raise AcceptanceError(
                f"VTT cue {cue_number} has invalid timing line {timing_line!r}"
            )
        payload_lines = block_lines[timing_index + 1 :]
        if not payload_lines or any(not line.strip() for line in payload_lines):
            raise AcceptanceError(f"VTT cue {cue_number} has empty text")
        start_ms = _parse_timestamp_ms(
            timing.group(1), pattern=_VTT_TIMESTAMP_VALUE, label="VTT cue"
        )
        end_ms = _parse_timestamp_ms(
            timing.group(2), pattern=_VTT_TIMESTAMP_VALUE, label="VTT cue"
        )
        raw_cues.append(
            (start_ms, end_ms, "\n".join(payload_lines).strip())
        )
    return _validate_cues(raw_cues, label="VTT")


def _decode_text_response(response: HttpResponse, *, context: str) -> str:
    try:
        return response.body.decode("utf-8")
    except UnicodeDecodeError:
        raise AcceptanceError(f"{context} returned non-UTF-8 text") from None


def check_model(
    client: ApiClient,
    selection: SelectedFixture,
    *,
    timeout: float,
    clock: Callable[[], float] = time.perf_counter,
) -> SmokeModelResult:
    """Run verbose_json, SRT, and VTT sync checks for one model."""

    model_id = selection.model.id
    fixture = selection.fixture
    timings: dict[str, float] = {}
    language_returned: str | None = None
    error: str | None = None
    stage = "fixture"
    try:
        audio = AudioUpload.from_path(fixture.path)
        stage = "verbose_json"
        started = clock()
        response = client.transcribe_sync(
            model_id,
            audio,
            response_format="verbose_json",
            language=selection.language_hint,
            timeout=timeout,
        )
        timings[stage] = max(0.0, (clock() - started) * 1000.0)
        payload = decode_json_object(
            response, context=f"model {model_id!r} verbose_json"
        )
        transcript = validate_verbose_json(payload, selection=selection)
        language_returned = transcript.language
        for response_format, parser in (
            ("srt", parse_srt_cues),
            ("vtt", parse_vtt_cues),
        ):
            stage = response_format
            started = clock()
            response = client.transcribe_sync(
                model_id,
                audio,
                response_format=response_format,
                language=selection.language_hint,
                timeout=timeout,
            )
            timings[stage] = max(0.0, (clock() - started) * 1000.0)
            body = _decode_text_response(
                response, context=f"model {model_id!r} {response_format}"
            )
            parser(body)
    except DeploymentError as exc:
        error = f"{stage}: {exc}"
    return SmokeModelResult(
        model_id=model_id,
        fixture_id=fixture.id,
        fixture_path=fixture.path,
        language_requested=selection.language_hint,
        language_returned=language_returned,
        timings_ms=timings,
        error=error,
    )


def run_smoke(
    client: ApiClient,
    selections: Sequence[SelectedFixture],
    *,
    timeout: float,
    clock: Callable[[], float] = time.perf_counter,
) -> list[SmokeModelResult]:
    """Check every selection in order and return all per-model results."""

    return [
        check_model(client, selection, timeout=timeout, clock=clock)
        for selection in selections
    ]


def build_parser(default_fixtures_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test every enabled model through the public gateway API "
            "with bundled license-clear speech fixtures. Verifies verbose_json "
            "text, returned language, monotonic segments, and SRT/VTT output, "
            "then prints per-model timings and exits non-zero on any failure."
        )
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"gateway API base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "API key (or set ASR_API_KEY); never printed in output or errors"
        ),
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="MODEL",
        help="limit to model ID/alias (repeatable; default: all enabled models)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="read enabled models from a TOML model manifest instead of GET /v1/models",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=default_fixtures_dir,
        help=f"bundled fixture directory (default: {default_fixtures_dir})",
    )
    parser.add_argument(
        "--fixture",
        action="append",
        default=[],
        metavar="MODEL=[LANG:]PATH",
        help=(
            "per-model fixture override (repeatable), e.g. "
            "fihria-asr-0.6b=ary:/path/to/darija.wav"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=f"per-request HTTP timeout in seconds (default: {DEFAULT_REQUEST_TIMEOUT:g})",
    )
    return parser


def _format_timings(timings: Mapping[str, float]) -> str:
    return " ".join(
        f"{name}={value:.1f}ms" for name, value in timings.items()
    )


def smoke_main(
    argv: Sequence[str] | None = None,
    *,
    default_fixtures_dir: Path,
    transport: HttpTransport | None = None,
    printer: Callable[[str], None] = print,
    clock: Callable[[], float] = time.perf_counter,
    environ: Mapping[str, str] | None = None,
) -> int:
    parser = build_parser(default_fixtures_dir)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")

    api_key: str | None = None

    def emit(line: str) -> None:
        printer(redact_secret(line, api_key))

    try:
        api_key = resolve_api_key(args.api_key, env=environ)
        client = ApiClient(
            args.base_url,
            api_key,
            timeout=args.timeout,
            transport=transport,
        )
        fixtures: list[Fixture] = load_fixture_catalog(args.fixtures_dir)
        if args.manifest is not None:
            manifest_path = args.manifest
            if not manifest_path.is_absolute():
                manifest_path = Path.cwd() / manifest_path
            models = load_model_manifest(manifest_path)
        else:
            models = client.list_models()
        selected_models = select_models(models, args.model)
        selections = resolve_fixture_selections(
            selected_models, fixtures, args.fixture
        )
    except DeploymentError as exc:
        print(
            f"error: {redact_secret(str(exc), api_key)}",
            file=sys.stderr,
        )
        return 1

    emit(
        f"Smoke testing {len(selections)} model(s) with {len(fixtures)} "
        f"bundled fixture(s)"
    )
    results = run_smoke(
        client, selections, timeout=args.timeout, clock=clock
    )
    passed = 0
    failed = 0
    for result in results:
        timings = _format_timings(result.timings_ms)
        if result.passed:
            passed += 1
            detail = f"language={result.language_returned}"
            if timings:
                detail = f"{detail} {timings}"
            emit(
                f"[PASS] {result.model_id} fixture={result.fixture_id} {detail}"
            )
        else:
            failed += 1
            line = (
                f"[FAIL] {result.model_id} fixture={result.fixture_id}: "
                f"{result.error}"
            )
            if timings:
                line = f"{line} ({timings})"
            emit(line)
    emit(f"Smoke summary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


__all__ = [
    "SmokeModelResult",
    "SubtitleCue",
    "Transcript",
    "TranscriptSegment",
    "build_parser",
    "check_model",
    "parse_srt_cues",
    "parse_vtt_cues",
    "run_smoke",
    "smoke_main",
    "validate_returned_language",
    "validate_verbose_json",
]
