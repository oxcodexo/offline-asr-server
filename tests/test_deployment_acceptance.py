from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import urllib.parse
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from asr_deploy.acceptance import (
    ApiClient,
    ApiRequestError,
    AudioUpload,
    HttpRequest,
    HttpResponse,
    build_multipart,
    normalize_base_url,
    redact_secret,
    resolve_api_key,
    urllib_transport,
)
from asr_deploy.fixtures import (
    AcceptanceError,
    ModelTarget,
    load_fixture_catalog,
    load_model_manifest,
    parse_fixture_override,
    parse_models_payload,
    resolve_fixture_overrides,
    resolve_fixture_selections,
    select_models,
)
from asr_deploy.loadtest import (
    LatencyStats,
    LoadExecution,
    LoadOptions,
    LoadTarget,
    OperationOutcome,
    execute_operation,
    is_sync_operation,
    loadtest_main,
    percentile,
    run_load,
    should_cancel_job,
    summarize_execution,
    summarize_latencies,
    validate_options,
)
from asr_deploy.smoke import (
    check_model,
    parse_srt_cues,
    parse_vtt_cues,
    smoke_main,
    validate_returned_language,
    validate_verbose_json,
)
from asr_gateway.formats import Segment, render_srt, render_vtt
from tests.deployment_support import ROOT, write_manifest

FIXTURES_DIR = ROOT / "fixtures" / "audio"
API_KEY = "acceptance-test-api-key-0123456789abcdef"
API_KEY_2 = "second-acceptance-key-0123456789abcdef"
BASE_URL = "http://gateway.example:8080"

DEFAULT_MODELS_PAYLOAD: dict[str, Any] = {
    "object": "list",
    "data": [
        {
            "id": "fihria-asr-0.6b",
            "aliases": ["fihria"],
            "languages": ["ar", "ary"],
            "object": "model",
        },
        {
            "id": "voxtral-mini-3b",
            "aliases": ["voxtral-mini"],
            "languages": ["en", "fr"],
            "object": "model",
        },
    ],
}


class ManualClock:
    """Thread-safe deterministic clock for smoke/load tests."""

    def __init__(self, start: float = 100.0, step: float = 0.01) -> None:
        self._now = start
        self._step = step
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            current = self._now
            self._now += self._step
            return current

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._now += max(seconds, self._step)

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


def _header(request: HttpRequest, name: str) -> str | None:
    target = name.lower()
    for key, value in request.headers.items():
        if key.lower() == target:
            return value
    return None


def _json_response(
    payload: object, *, status: int = 200, headers: Mapping[str, str] | None = None
) -> HttpResponse:
    return HttpResponse(
        status=status,
        headers=headers or {"content-type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )


def _text_response(
    text: str, *, status: int = 200, content_type: str = "text/plain"
) -> HttpResponse:
    return HttpResponse(
        status=status,
        headers={"content-type": content_type},
        body=text.encode("utf-8"),
    )


def _parse_multipart(request: HttpRequest) -> dict[str, bytes]:
    content_type = _header(request, "Content-Type")
    assert content_type is not None, "missing Content-Type"
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = content_type.split("boundary=", 1)[1].strip('"')
    delimiter = f"--{boundary}".encode()
    body = request.body
    assert body is not None
    fields: dict[str, bytes] = {}
    for chunk in body.split(delimiter)[1:]:
        if chunk.startswith(b"--"):
            break
        assert chunk.startswith(b"\r\n")
        part = chunk[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        head, separator, payload = part.partition(b"\r\n\r\n")
        assert separator, "multipart part is missing a header/body separator"
        match = re.search(rb'name="([^"]+)"', head)
        assert match is not None, "multipart part is missing a field name"
        fields[match.group(1).decode("utf-8")] = payload
    return fields


def _path(request: HttpRequest) -> str:
    return urllib.parse.urlsplit(request.url).path


class SmokeTransport:
    """Fake public gateway transport for smoke tests."""

    def __init__(
        self,
        *,
        expected_key: str = API_KEY,
        returned_languages: Mapping[str, str] | None = None,
        models_payload: Mapping[str, Any] | None = None,
        default_language: str = "en",
        verbose_payload_override: Mapping[str, Any] | None = None,
    ) -> None:
        self.expected_key = expected_key
        self.returned_languages = dict(returned_languages or {})
        self.models_payload = dict(models_payload or DEFAULT_MODELS_PAYLOAD)
        self.default_language = default_language
        self.verbose_payload_override = verbose_payload_override
        self.requests: list[HttpRequest] = []
        self._lock = threading.Lock()

    def __call__(self, request: HttpRequest) -> HttpResponse:
        with self._lock:
            self.requests.append(request)
        assert _header(request, "Authorization") == f"Bearer {self.expected_key}"
        path = _path(request)
        if request.method == "GET" and path == "/v1/models":
            return _json_response(self.models_payload)
        assert request.method == "POST" and path == "/v1/audio/transcriptions"
        fields = _parse_multipart(request)
        model_id = fields["model"].decode("utf-8")
        response_format = fields.get("response_format", b"json").decode("utf-8")
        language = self.returned_languages.get(model_id, self.default_language)
        segments = [
            {"start": 0.0, "end": 1.25, "text": "hello"},
            {"start": 1.5, "end": 2.25, "text": "world"},
        ]
        if response_format == "verbose_json":
            payload: dict[str, Any] = (
                dict(self.verbose_payload_override)
                if self.verbose_payload_override is not None
                else {
                    "task": "transcribe",
                    "language": language,
                    "duration": 4.1,
                    "text": "hello world",
                    "segments": segments,
                }
            )
            return _json_response(payload)
        rendered_segments = [
            Segment(start=0.0, end=1.25, text="hello"),
            Segment(start=1.5, end=2.25, text="world"),
        ]
        if response_format == "srt":
            return _text_response(render_srt(rendered_segments))
        if response_format == "vtt":
            return _text_response(render_vtt(rendered_segments))
        raise AssertionError(f"unexpected response_format {response_format!r}")

    @property
    def transcription_requests(self) -> list[HttpRequest]:
        return [
            request
            for request in self.requests
            if _path(request) == "/v1/audio/transcriptions"
        ]


class LoadTransport:
    """Thread-safe fake public gateway transport for load tests."""

    def __init__(
        self,
        *,
        expected_key: str = API_KEY,
        models_payload: Mapping[str, Any] | None = None,
        cancel_mode: str = "queued",
        job_mode: str = "success",
        fail_sync: bool = False,
        fail_models: bool = False,
        fail_jobs: bool = False,
        error_body_suffix: str = "",
    ) -> None:
        self.expected_key = expected_key
        self.models_payload = dict(models_payload or DEFAULT_MODELS_PAYLOAD)
        self.cancel_mode = cancel_mode
        self.job_mode = job_mode
        self.fail_sync = fail_sync
        self.fail_models = fail_models
        self.fail_jobs = fail_jobs
        self.error_body_suffix = error_body_suffix
        self.requests: list[HttpRequest] = []
        self.jobs: dict[str, dict[str, Any]] = {}
        self.poll_counts: dict[str, int] = {}
        self._next_job = 0
        self._lock = threading.Lock()

    def _error(self, status: int, message: str) -> HttpResponse:
        body = {"error": {"message": message + self.error_body_suffix}}
        return _json_response(body, status=status)

    def __call__(self, request: HttpRequest) -> HttpResponse:
        with self._lock:
            self.requests.append(request)
        if _header(request, "Authorization") != f"Bearer {self.expected_key}":
            return self._error(401, "bad API key")
        path = _path(request)
        if request.method == "GET" and path == "/v1/models":
            if self.fail_models:
                return _json_response(
                    {"error": {"message": f"models failed {self.error_body_suffix}"}},
                    status=500,
                )
            return _json_response(self.models_payload)
        if request.method == "POST" and path == "/v1/audio/transcriptions":
            fields = _parse_multipart(request)
            assert fields.get("response_format") == b"json"
            if self.fail_sync:
                return _json_response(
                    {"error": {"message": f"sync failed {self.error_body_suffix}"}},
                    status=500,
                )
            return _json_response({"text": "sync transcript"})
        if request.method == "POST" and path == "/v1/jobs":
            if self.fail_jobs:
                return _json_response(
                    {"error": {"message": f"submit failed {self.error_body_suffix}"}},
                    status=500,
                )
            with self._lock:
                self._next_job += 1
                job_id = f"job-{self._next_job}"
                job: dict[str, Any] = {
                    "id": job_id,
                    "object": "job",
                    "status": "queued",
                    "created_at": 100.0,
                    "started_at": None,
                    "finished_at": None,
                    "cancel_requested": False,
                    "result": None,
                    "error": None,
                }
                self.jobs[job_id] = job
                self.poll_counts[job_id] = 0
                return _json_response(job, status=202)
        cancel_match = re.fullmatch(r"/v1/jobs/([^/]+)/cancel", path)
        if request.method == "POST" and cancel_match is not None:
            job_id = urllib.parse.unquote(cancel_match.group(1))
            with self._lock:
                cancel_job = self.jobs.get(job_id)
                if cancel_job is None:
                    return self._error(404, "job not found")
                if self.cancel_mode == "running":
                    cancel_job["started_at"] = 100.1
                    cancel_job["cancel_requested"] = True
                    cancel_job["status"] = "running"
                else:
                    cancel_job["status"] = "cancelled"
                    cancel_job["cancel_requested"] = True
                    cancel_job["finished_at"] = 100.2
                return _json_response(cancel_job)
        job_match = re.fullmatch(r"/v1/jobs/([^/]+)", path)
        if request.method == "GET" and job_match is not None:
            job_id = urllib.parse.unquote(job_match.group(1))
            with self._lock:
                polled_job = self.jobs.get(job_id)
                if polled_job is None:
                    return self._error(404, "job not found")
                if polled_job["status"] == "cancelled":
                    return _json_response(polled_job)
                self.poll_counts[job_id] += 1
                polls = self.poll_counts[job_id]
                if self.job_mode == "failed":
                    polled_job["status"] = "failed"
                    polled_job["started_at"] = 100.1
                    polled_job["finished_at"] = 100.5
                    polled_job["error"] = {"code": "worker_error", "message": "boom"}
                    return _json_response(polled_job)
                if self.job_mode == "never_done":
                    polled_job["status"] = "running"
                    polled_job["started_at"] = 100.1
                    return _json_response(polled_job)
                if self.cancel_mode == "running" and polled_job.get("cancel_requested"):
                    polled_job["status"] = "cancelled"
                    polled_job["started_at"] = 100.1
                    polled_job["finished_at"] = 100.3
                    return _json_response(polled_job)
                if polls == 1:
                    polled_job["status"] = "running"
                    polled_job["started_at"] = 100.1
                    return _json_response(polled_job)
                polled_job["status"] = "succeeded"
                polled_job["started_at"] = 100.1
                polled_job["finished_at"] = 100.5
                polled_job["result"] = {"text": "async transcript"}
                return _json_response(polled_job)
        return self._error(404, f"unexpected path {path}")

    @property
    def recorded_paths(self) -> list[str]:
        return [_path(request) for request in self.requests]


def _write_manifest(tmp_path: Path, models: list[dict[str, Any]] | None = None) -> Path:
    path = tmp_path / "models.toml"
    entries = models or [
        {
            "id": "fihria-asr-0.6b",
            "enabled": True,
            "adapter": "fihria",
            "path": "/models/fihria-asr-0.6b",
            "languages": ["ar", "ary"],
        },
        {
            "id": "moulsot-0.3",
            "enabled": False,
            "adapter": "moulsot",
            "path": "/models/moulsot-0.3",
            "languages": ["ar", "ary"],
        },
        {
            "id": "voxtral-mini-3b",
            "enabled": True,
            "adapter": "voxtral-vllm",
            "path": "/models/voxtral-mini-3b",
            "languages": ["en", "fr"],
        },
    ]
    write_manifest(path, entries)
    return path


# -- fixtures and pure selection logic --------------------------------------


def test_bundled_fixture_catalog_has_license_clear_fixtures_and_provenance() -> None:
    fixtures = load_fixture_catalog(FIXTURES_DIR)
    assert [fixture.id for fixture in fixtures] == ["en", "fr", "ar-ary"]
    assert fixtures[0].languages == ("en",)
    assert fixtures[1].languages == ("fr",)
    assert fixtures[2].languages == ("ar", "ary")
    expected_hashes = {
        "en.wav": "e84ef5de3fed91f5f7b045b8da13d01bfb896a76641ad7d51511c9c7411b7ca8",
        "fr.wav": "e5dabd486e18b07fd8985542b9c1b851ccc058353aeb67561ab67e1cfb9f5924",
        "ar.wav": "fda7588bd7ca73d3aa9541416a40ea23ef625bd4c5195379b2f9ab1ad9400953",
    }
    for fixture in fixtures:
        data = fixture.path.read_bytes()
        assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
        assert len(data) < 200_000
        assert hashlib.sha256(data).hexdigest() == expected_hashes[fixture.path.name]
    provenance = (FIXTURES_DIR / "PROVENANCE.md").read_text(encoding="utf-8")
    for phrase in (
        "MIT license",
        "eSpeak NG",
        "en.wav",
        "fr.wav",
        "ar.wav",
        "Arabic/Darija",
        "English",
        "French",
        "--fixture",
    ):
        assert phrase in provenance


@pytest.mark.parametrize(
    ("manifest", "files", "message"),
    [
        ({"version": 2, "fixtures": []}, {}, "unsupported fixture manifest version"),
        (
            {
                "version": 1,
                "fixtures": [
                    {"id": "en", "file": "en.wav", "languages": ["en"]},
                    {"id": "en", "file": "en.wav", "languages": ["en"]},
                ],
            },
            {"en.wav": b"data"},
            "duplicate id",
        ),
        (
            {
                "version": 1,
                "fixtures": [
                    {"id": "en", "file": "../en.wav", "languages": ["en"]}
                ],
            },
            {},
            "stay inside the fixture directory",
        ),
        (
            {
                "version": 1,
                "fixtures": [
                    {"id": "en", "file": "missing.wav", "languages": ["en"]}
                ],
            },
            {},
            "fixture file is missing",
        ),
        (
            {
                "version": 1,
                "fixtures": [
                    {"id": "en", "file": "empty.wav", "languages": ["en"]}
                ],
            },
            {"empty.wav": b""},
            "fixture file is empty",
        ),
        (
            {
                "version": 1,
                "fixtures": [{"id": "en", "file": "en.wav", "languages": []}],
            },
            {"en.wav": b"data"},
            "languages must not be empty",
        ),
    ],
)
def test_fixture_catalog_rejects_malformed_manifests(
    tmp_path: Path,
    manifest: dict[str, Any],
    files: dict[str, bytes],
    message: str,
) -> None:
    fixture_dir = tmp_path / "audio"
    fixture_dir.mkdir()
    for name, data in files.items():
        (fixture_dir / name).write_bytes(data)
    (fixture_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(AcceptanceError, match=message):
        load_fixture_catalog(fixture_dir)


def test_load_model_manifest_filters_disabled_and_normalizes_languages(
    tmp_path: Path,
) -> None:
    manifest = _write_manifest(tmp_path)
    models = load_model_manifest(manifest)
    assert [model.id for model in models] == ["fihria-asr-0.6b", "voxtral-mini-3b"]
    assert models[0].languages == ("ar", "ary")
    assert models[1].languages == ("en", "fr")

    normalized = tmp_path / "normalized.toml"
    write_manifest(
        normalized,
        [
            {
                "id": "alias-model",
                "enabled": True,
                "aliases": ["alias-one"],
                "languages": ["English", "en", "French"],
            }
        ],
    )
    loaded = load_model_manifest(normalized)
    assert loaded[0].aliases == ("alias-one",)
    assert loaded[0].languages == ("en", "fr")

    empty = tmp_path / "empty.toml"
    write_manifest(empty, [{"id": "disabled", "enabled": False}])
    with pytest.raises(AcceptanceError, match="has no enabled models"):
        load_model_manifest(empty)

    duplicate = tmp_path / "duplicate.toml"
    write_manifest(
        duplicate,
        [
            {"id": "one", "enabled": True, "aliases": ["shared"]},
            {"id": "two", "enabled": True, "aliases": ["shared"]},
        ],
    )
    with pytest.raises(AcceptanceError, match="declares model reference 'shared'"):
        load_model_manifest(duplicate)

    with pytest.raises(AcceptanceError, match="cannot parse model manifest"):
        bad = tmp_path / "bad.toml"
        bad.write_text("[[models]\n", encoding="utf-8")
        load_model_manifest(bad)
    with pytest.raises(AcceptanceError, match="cannot read model manifest"):
        load_model_manifest(tmp_path / "missing.toml")


def test_parse_models_payload_and_model_filter_selection() -> None:
    models = parse_models_payload(DEFAULT_MODELS_PAYLOAD)
    assert [model.id for model in models] == ["fihria-asr-0.6b", "voxtral-mini-3b"]
    assert models[0].aliases == ("fihria",)
    assert models[0].languages == ("ar", "ary")

    assert [model.id for model in select_models(models, [])] == [
        "fihria-asr-0.6b",
        "voxtral-mini-3b",
    ]
    assert [model.id for model in select_models(models, ["voxtral-mini"])] == [
        "voxtral-mini-3b"
    ]
    assert [
        model.id for model in select_models(models, ["voxtral-mini", "fihria-asr-0.6b"])
    ] == ["fihria-asr-0.6b", "voxtral-mini-3b"]
    with pytest.raises(AcceptanceError, match="does not match any enabled model"):
        select_models(models, ["missing"])
    with pytest.raises(AcceptanceError, match="no enabled models"):
        select_models([], [])

    for payload, message in (
        ({}, "missing its data list"),
        ({"data": []}, "no enabled models"),
        ({"data": [{"id": ""}]}, "id must be a non-empty string"),
        (
            {
                "data": [
                    {"id": "one", "aliases": ["shared"]},
                    {"id": "two", "aliases": ["shared"]},
                ]
            },
            "declares model reference 'shared'",
        ),
    ):
        with pytest.raises(AcceptanceError, match=message):
            parse_models_payload(payload)


def test_fixture_selection_matches_declared_languages_and_overrides(
    tmp_path: Path,
) -> None:
    fixtures = load_fixture_catalog(FIXTURES_DIR)
    models = [
        ModelTarget(id="arabic", languages=("ar", "ary")),
        ModelTarget(id="french", languages=("fr",)),
        ModelTarget(id="english", languages=("en",)),
    ]
    selections = resolve_fixture_selections(models, fixtures)
    assert [(item.model.id, item.fixture.id) for item in selections] == [
        ("arabic", "ar-ary"),
        ("french", "fr"),
        ("english", "en"),
    ]
    assert selections[0].language_hint == "ar"
    assert selections[0].allowed_languages == frozenset({"ar", "ary"})
    assert selections[1].language_hint == "fr"
    assert selections[2].language_hint == "en"

    custom = tmp_path / "darija.wav"
    custom.write_bytes(b"custom audio")
    override_spec = f"arabic=ary:{custom}"
    parsed = parse_fixture_override(override_spec)
    assert parsed.reference == "arabic"
    assert parsed.path == custom.resolve()
    assert parsed.language == "ary"
    overrides = resolve_fixture_overrides(models, [override_spec])
    assert overrides["arabic"].is_override
    assert overrides["arabic"].languages == ("ary",)
    selected = resolve_fixture_selections(models[:1], fixtures, [override_spec])[0]
    assert selected.fixture.path == custom.resolve()
    assert selected.language_hint == "ary"
    assert selected.allowed_languages == frozenset({"ary"})

    with pytest.raises(AcceptanceError, match="no bundled fixture is compatible"):
        resolve_fixture_selections([ModelTarget(id="spanish", languages=("es",))], fixtures)
    with pytest.raises(AcceptanceError, match="declares no languages"):
        resolve_fixture_selections([ModelTarget(id="unknown")], fixtures)
    with pytest.raises(AcceptanceError, match="not declared by the model"):
        resolve_fixture_selections(models[:1], fixtures, [f"arabic=en:{custom}"])
    with pytest.raises(AcceptanceError, match="does not match any selected model"):
        resolve_fixture_selections(models[:1], fixtures, [f"missing=fr:{custom}"])
    with pytest.raises(AcceptanceError, match="multiple fixture overrides"):
        resolve_fixture_selections(
            models[:1], fixtures, [f"arabic=ar:{custom}", f"arabic=ary:{custom}"]
        )
    with pytest.raises(AcceptanceError, match="invalid fixture override"):
        parse_fixture_override("missing-equals")
    with pytest.raises(AcceptanceError, match="file does not exist"):
        parse_fixture_override(f"arabic={tmp_path / 'missing.wav'}")


def test_fixture_override_preserves_existing_relative_path_with_colon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    colon_path = tmp_path / "foo:bar.wav"
    colon_path.write_bytes(b"audio")
    parsed = parse_fixture_override("model=foo:bar.wav")
    assert parsed.path == colon_path.resolve()
    assert parsed.language is None


# -- shared acceptance client and validation -------------------------------


def test_api_client_helpers_multipart_and_redaction() -> None:
    assert normalize_base_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"
    assert normalize_base_url("https://host.example/api/") == "https://host.example/api"
    for value in (
        "",
        "host.example",
        "ftp://host.example",
        "http://user:pass@host.example",
        "http://host.example/path?x=1",
        "http://host.example/#frag",
        "http://host.example/bad path",
    ):
        with pytest.raises(AcceptanceError):
            normalize_base_url(value)

    assert resolve_api_key(" cli-key ", env={}) == "cli-key"
    assert resolve_api_key(None, env={"ASR_API_KEY": "env-key"}) == "env-key"
    with pytest.raises(AcceptanceError, match="API key is required"):
        resolve_api_key(None, env={})
    with pytest.raises(AcceptanceError, match="control characters"):
        resolve_api_key("key\ninjected", env={})
    assert redact_secret("error key-123 leaked", "key-123") == "error [REDACTED] leaked"
    assert redact_secret("message", None) == "message"

    audio = AudioUpload(filename="en.wav", data=b"RIFFdata", content_type="audio/wav")
    body, content_type = build_multipart(
        audio,
        model_id="model-id",
        language="en",
        response_format="verbose_json",
    )
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = content_type.split("boundary=", 1)[1]
    assert body == (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="model"\r\n\r\n'
        "model-id\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="language"\r\n\r\n'
        "en\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="response_format"\r\n\r\n'
        "verbose_json\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="en.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + b"RIFFdata\r\n" + f"--{boundary}--\r\n".encode()


def test_api_client_request_contract_and_error_redaction_ready(tmp_path: Path) -> None:
    audio_path = tmp_path / "fixture.wav"
    audio_path.write_bytes(b"RIFFdata")
    requests: list[HttpRequest] = []

    def transport(request: HttpRequest) -> HttpResponse:
        requests.append(request)
        if _path(request) == "/v1/models":
            return _json_response(DEFAULT_MODELS_PAYLOAD)
        if _path(request) == "/v1/audio/transcriptions":
            return _text_response("1\n00:00:00,000 --> 00:00:01,000\nhello\n")
        if _path(request) == "/v1/jobs":
            return _json_response({"id": "job-1", "status": "queued"}, status=202)
        if _path(request) == "/v1/jobs/job-1":
            return _json_response({"id": "job-1", "status": "succeeded"})
        if _path(request) == "/v1/jobs/job-1/cancel":
            return _json_response({"id": "job-1", "status": "cancelled"})
        return _json_response({"error": {"message": "nope"}}, status=404)

    client = ApiClient(
        BASE_URL + "/", API_KEY, timeout=7.5, transport=transport
    )
    assert client.base_url == BASE_URL
    models = client.list_models()
    assert [model.id for model in models] == ["fihria-asr-0.6b", "voxtral-mini-3b"]
    assert requests[0].method == "GET"
    assert requests[0].url == f"{BASE_URL}/v1/models"
    assert requests[0].headers["Authorization"] == f"Bearer {API_KEY}"
    assert requests[0].timeout == 7.5

    upload = AudioUpload.from_path(audio_path)
    response = client.transcribe_sync(
        "fihria-asr-0.6b",
        upload,
        response_format="verbose_json",
        language="ar",
        timeout=3.0,
    )
    assert response.status == 200
    assert requests[1].timeout == 3.0
    assert _parse_multipart(requests[1])["model"] == b"fihria-asr-0.6b"
    job = client.submit_job("voxtral-mini-3b", upload, language="en")
    assert job["id"] == "job-1"
    assert client.get_job("job-1")["status"] == "succeeded"
    assert client.cancel_job("job-1")["status"] == "cancelled"

    def not_found(request: HttpRequest) -> HttpResponse:
        return _json_response({"detail": "missing"}, status=404)

    failing = ApiClient(BASE_URL, API_KEY, transport=not_found)
    with pytest.raises(ApiRequestError, match="HTTP 404") as excinfo:
        failing.list_models()
    assert excinfo.value.status_code == 404

    with pytest.raises(AcceptanceError, match="positive finite"):
        ApiClient(BASE_URL, API_KEY, timeout=0.0)
    with pytest.raises(AcceptanceError, match="API key must not be empty"):
        ApiClient(BASE_URL, "   ")


def test_urllib_transport_round_trip_and_timeout_errors() -> None:
    observed: dict[str, Any] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            observed["path"] = self.path
            observed["authorization"] = self.headers.get("Authorization")
            payload = b'{"object":"list","data":[]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        client = ApiClient(base_url, API_KEY, timeout=2.0, transport=urllib_transport)
        with pytest.raises(AcceptanceError, match="no enabled models"):
            client.list_models()
        assert observed["path"] == "/v1/models"
        assert observed["authorization"] == f"Bearer {API_KEY}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    request = HttpRequest(
        method="GET",
        url="http://127.0.0.1:1/unreachable",
        headers={},
        body=None,
        timeout=0.2,
    )
    with pytest.raises(AcceptanceError, match="failed|timed out"):
        urllib_transport(request)


def test_validate_verbose_json_accepts_valid_and_rejects_invalid_structure() -> None:
    selection = resolve_fixture_selections(
        [ModelTarget(id="fihria-asr-0.6b", languages=("ar", "ary"))],
        load_fixture_catalog(FIXTURES_DIR),
    )[0]
    valid = {
        "task": "transcribe",
        "language": "Darija",
        "duration": 3.2,
        "text": " hello world ",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "hello"},
            {"start": 1.25, "end": 2.5, "text": "world"},
        ],
    }
    transcript = validate_verbose_json(valid, selection=selection)
    assert transcript.text == "hello world"
    assert transcript.language == "ary"
    assert transcript.duration == 3.2
    assert [segment.text for segment in transcript.segments] == ["hello", "world"]

    def mutate(**changes: Any) -> dict[str, Any]:
        payload = cast(dict[str, Any], json.loads(json.dumps(valid)))
        payload.update(changes)
        return payload

    cases: list[tuple[dict[str, Any], str]] = [
        (mutate(text="  "), "text must be a non-empty string"),
        (mutate(language="es"), "returned language"),
        (mutate(duration=0), "duration must be positive"),
        (mutate(duration=math.inf), "finite number"),
        (mutate(segments=[]), "segments must be a non-empty list"),
        (mutate(segments=[{"start": -0.1, "end": 1.0, "text": "x"}]), "non-negative"),
        (mutate(segments=[{"start": 2.0, "end": 1.0, "text": "x"}]), "before start"),
        (mutate(segments=[{"start": 0.0, "end": 3.5, "text": "x"}]), "exceeds reported duration"),
        (
            mutate(
                segments=[
                    {"start": 0.0, "end": 2.0, "text": "one"},
                    {"start": 1.0, "end": 2.5, "text": "two"},
                ]
            ),
            "not monotonic",
        ),
        (mutate(segments=[{"start": 0.0, "end": 1.0, "text": ""}]), "text must be a non-empty"),
    ]
    for payload, message in cases:
        with pytest.raises(AcceptanceError, match=message):
            validate_verbose_json(payload, selection=selection)

    with pytest.raises(AcceptanceError, match="JSON object"):
        validate_verbose_json([], selection=selection)
    with pytest.raises(AcceptanceError, match="empty language"):
        validate_returned_language("", selection=selection)
    with pytest.raises(AcceptanceError, match="invalid language"):
        validate_returned_language("not a language!", selection=selection)


def test_srt_and_vtt_parsers_validate_format_text_and_monotonic_times() -> None:
    srt = (
        "1\n00:00:00,000 --> 00:00:01,250\nhello\n\n"
        "2\n00:00:01,500 --> 00:00:02,000\nworld\n"
    )
    vtt = (
        "WEBVTT\n\n"
        "cue-1\n00:00:00.000 --> 00:00:01.250\nhello\n\n"
        "00:00:01.500 --> 00:00:02.000\nworld\n"
    )
    srt_cues = parse_srt_cues(srt)
    vtt_cues = parse_vtt_cues(vtt)
    assert [(cue.start_ms, cue.end_ms, cue.text) for cue in srt_cues] == [
        (0, 1250, "hello"),
        (1500, 2000, "world"),
    ]
    assert [(cue.start_ms, cue.end_ms, cue.text) for cue in vtt_cues] == [
        (0, 1250, "hello"),
        (1500, 2000, "world"),
    ]

    invalid_srt = [
        ("", "SRT response is empty"),
        ("1\n00:00:00,000 --> 00:00:01,000\n", "missing index, timing, or text"),
        ("2\n00:00:00,000 --> 00:00:01,000\nx\n", "not sequential"),
        ("1\n00:00:00,000 -> 00:00:01,000\nx\n", "invalid timing line"),
        ("1\n00:00:02,000 --> 00:00:01,000\nx\n", "end after it starts"),
        (
            "1\n00:00:00,000 --> 00:00:01,000\nx\n\n"
            "2\n00:00:00,500 --> 00:00:02,000\ny\n",
            "overlaps or moves backwards",
        ),
        ("1\n00:00:00,000 --> 00:00:01,000\n\n", "missing index, timing, or text"),
    ]
    for text, message in invalid_srt:
        with pytest.raises(AcceptanceError, match=message):
            parse_srt_cues(text)

    invalid_vtt = [
        ("", "must start with WEBVTT"),
        ("WEBVTT\n\n", "contains no cues"),
        ("WEBVTT\n\n00:00:00.000 -> 00:00:01.000\nx\n", "invalid timing line"),
        ("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n\n", "empty text"),
        (
            "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nx\n\n"
            "00:00:01.000 --> 00:00:03.000\ny\n",
            "overlaps or moves backwards",
        ),
    ]
    for text, message in invalid_vtt:
        with pytest.raises(AcceptanceError, match=message):
            parse_vtt_cues(text)


# -- smoke script / CLI ----------------------------------------------------


def test_check_model_runs_all_formats_and_reports_timings() -> None:
    selection = resolve_fixture_selections(
        [ModelTarget(id="fihria-asr-0.6b", languages=("ar", "ary"))],
        load_fixture_catalog(FIXTURES_DIR),
    )[0]
    transport = SmokeTransport(returned_languages={"fihria-asr-0.6b": "ary"})
    client = ApiClient(BASE_URL, API_KEY, timeout=9.0, transport=transport)
    clock = ManualClock()
    result = check_model(client, selection, timeout=9.0, clock=clock)
    assert result.passed
    assert result.language_returned == "ary"
    assert set(result.timings_ms) == {"verbose_json", "srt", "vtt"}
    assert len(transport.transcription_requests) == 3
    fields = [_parse_multipart(req) for req in transport.transcription_requests]
    assert {field["response_format"] for field in fields} == {
        b"verbose_json",
        b"srt",
        b"vtt",
    }
    assert all(field["model"] == b"fihria-asr-0.6b" for field in fields)
    assert all(field["language"] == b"ar" for field in fields)
    assert all(request.timeout == 9.0 for request in transport.requests)


def test_smoke_main_discovers_models_filters_by_alias_and_redacts_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport = SmokeTransport(returned_languages={"fihria-asr-0.6b": "ary"})
    lines: list[str] = []
    code = smoke_main(
        [
            "--base-url",
            BASE_URL,
            "--api-key",
            API_KEY,
            "--model",
            "fihria",
            "--timeout",
            "4.5",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=transport,
        printer=lines.append,
        clock=ManualClock(),
        environ={},
    )
    assert code == 0
    assert transport.requests[0].method == "GET"
    assert _path(transport.requests[0]) == "/v1/models"
    assert len(transport.transcription_requests) == 3
    assert {_parse_multipart(req)["model"] for req in transport.transcription_requests} == {
        b"fihria-asr-0.6b"
    }
    assert all(req.timeout == 4.5 for req in transport.requests)
    output = "\n".join(lines)
    assert "[PASS] fihria-asr-0.6b fixture=ar-ary language=ary" in output
    assert "verbose_json=" in output and "srt=" in output and "vtt=" in output
    assert "Smoke summary: 1 passed, 0 failed" in output
    assert API_KEY not in output

    # Setup errors are printed to stderr and still redact the key.
    class LeakingListTransport(SmokeTransport):
        def __call__(self, request: HttpRequest) -> HttpResponse:
            if _path(request) == "/v1/models":
                return _json_response(
                    {"error": {"message": f"leaked {API_KEY}"}}, status=500
                )
            return super().__call__(request)

    leaking = LeakingListTransport(expected_key=API_KEY)
    code = smoke_main(
        ["--base-url", BASE_URL, "--api-key", API_KEY],
        default_fixtures_dir=FIXTURES_DIR,
        transport=leaking,
        printer=lambda _line: None,
        environ={},
    )
    captured = capsys.readouterr()
    assert code == 1
    assert API_KEY not in captured.err
    assert "[REDACTED]" in captured.err

    # Per-model failures redact response bodies and exit non-zero.
    class FailingTranscribe(SmokeTransport):
        def __call__(self, request: HttpRequest) -> HttpResponse:
            if _path(request) == "/v1/audio/transcriptions":
                return _json_response(
                    {"error": {"message": f"transcribe denied for {API_KEY}"}},
                    status=500,
                )
            return super().__call__(request)

    lines = []
    code = smoke_main(
        ["--base-url", BASE_URL, "--api-key", API_KEY, "--model", "fihria"],
        default_fixtures_dir=FIXTURES_DIR,
        transport=FailingTranscribe(returned_languages={"fihria-asr-0.6b": "ar"}),
        printer=lines.append,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 1
    assert "[FAIL] fihria-asr-0.6b fixture=ar-ary" in output
    assert "Smoke summary: 0 passed, 1 failed" in output
    assert API_KEY not in output
    assert "[REDACTED]" in output


def test_smoke_main_manifest_override_and_verbose_failure_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _write_manifest(tmp_path)
    override_file = tmp_path / "darija.wav"
    override_file.write_bytes(b"custom-audio")
    transport = SmokeTransport(
        returned_languages={"fihria-asr-0.6b": "ary", "voxtral-mini-3b": "fr"}
    )
    lines: list[str] = []
    code = smoke_main(
        [
            "--api-key",
            API_KEY,
            "--manifest",
            str(manifest),
            "--fixture",
            f"fihria-asr-0.6b=ary:{override_file}",
            "--model",
            "fihria-asr-0.6b",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=transport,
        printer=lines.append,
        clock=ManualClock(),
        environ={},
    )
    assert code == 0
    fields = [_parse_multipart(req) for req in transport.transcription_requests]
    assert all(field["language"] == b"ary" for field in fields)
    assert all(field["file"] == b"custom-audio" for field in fields)
    assert "fixture=override:fihria-asr-0.6b language=ary" in lines[1]

    # Invalid verbose_json fails the model and exits non-zero.
    invalid_transport = SmokeTransport(
        verbose_payload_override={
            "task": "transcribe",
            "language": "ar",
            "duration": 4.0,
            "text": "",
            "segments": [{"start": 0.0, "end": 1.0, "text": "x"}],
        }
    )
    lines = []
    code = smoke_main(
        [
            "--api-key",
            API_KEY,
            "--manifest",
            str(manifest),
            "--model",
            "fihria-asr-0.6b",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=invalid_transport,
        printer=lines.append,
        environ={},
    )
    assert code == 1
    assert any("[FAIL] fihria-asr-0.6b" in line for line in lines)
    assert any("verbose_json" in line for line in lines)

    # Missing API key and invalid timeout are strict errors.
    code = smoke_main(
        [], default_fixtures_dir=FIXTURES_DIR, transport=transport, environ={}
    )
    assert code == 1
    assert "API key is required" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        smoke_main(
            ["--api-key", API_KEY, "--timeout", "0"],
            default_fixtures_dir=FIXTURES_DIR,
            transport=transport,
            environ={},
        )
    assert excinfo.value.code == 2
    assert "--timeout must be a positive finite number" in capsys.readouterr().err


# -- load test pure logic --------------------------------------------------


def test_percentiles_scheduling_and_latency_summary() -> None:
    assert percentile([], 50) is None
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 99) == 99
    assert percentile(values, 0) == 1
    assert percentile(values, 100) == 100
    with pytest.raises(AcceptanceError, match="percentile must be between"):
        percentile(values, 101)
    with pytest.raises(AcceptanceError, match="percentile must be between"):
        percentile(values, math.nan)

    stats = summarize_latencies([10.0, 20.0, 30.0])
    assert stats == LatencyStats(
        count=3, p50_ms=20.0, p95_ms=30.0, p99_ms=30.0, mean_ms=20.0
    )
    empty = summarize_latencies([])
    assert empty.count == 0 and empty.p50_ms is None and empty.mean_ms is None

    assert sum(is_sync_operation(index, 70.0) for index in range(10)) == 7
    assert sum(is_sync_operation(index, 0.0) for index in range(10)) == 0
    assert sum(is_sync_operation(index, 100.0) for index in range(10)) == 10
    assert sum(should_cancel_job(index, 50.0) for index in range(4)) == 2
    assert sum(should_cancel_job(index, 0.0) for index in range(4)) == 0
    assert sum(should_cancel_job(index, 100.0) for index in range(4)) == 4


def _target(model_id: str = "model") -> LoadTarget:
    return LoadTarget(
        model_id=model_id,
        fixture_id="en",
        audio=AudioUpload(filename="en.wav", data=b"data", content_type="audio/wav"),
        language_hint="en",
    )


def test_validate_options_rejects_unsafe_configuration() -> None:
    valid = LoadOptions(requests=1)
    validate_options(valid)
    invalid = [
        (LoadOptions(concurrency=0), "concurrency must be at least 1"),
        (LoadOptions(requests=0), "requests must be at least 1"),
        (LoadOptions(requests=1, duration_seconds=1.0), "either requests or duration"),
        (LoadOptions(requests=None), "either requests or duration"),
        (LoadOptions(requests=None, duration_seconds=0.0), "duration must be greater"),
        (LoadOptions(requests=1, sync_percent=101.0), "sync percent must be between"),
        (LoadOptions(requests=1, cancel_percent=-1.0), "cancel percent must be between"),
        (LoadOptions(requests=1, timeout_seconds=0.0), "timeout must be greater than 0"),
        (LoadOptions(requests=1, job_timeout_seconds=math.inf), "finite number"),
        (LoadOptions(requests=1, poll_interval_seconds=-1.0), "poll interval must be"),
        (LoadOptions(requests=1, max_error_rate=1.5), "max error rate must be between"),
        (LoadOptions(requests=1, max_p50_ms=-1.0), "max p50 must be non-negative"),
        (LoadOptions(requests=1, min_throughput=math.nan), "finite number"),
    ]
    for options, message in invalid:
        with pytest.raises(AcceptanceError, match=message):
            validate_options(options)


def test_summarize_execution_computes_stats_and_threshold_violations() -> None:
    targets = (_target(),)
    outcomes = (
        OperationOutcome(
            index=0, model_id="model", mode="sync", status="success", latency_ms=10.0
        ),
        OperationOutcome(
            index=1, model_id="model", mode="sync", status="success", latency_ms=30.0
        ),
        OperationOutcome(
            index=2, model_id="model", mode="sync", status="error", error="bad"
        ),
        OperationOutcome(
            index=3,
            model_id="model",
            mode="async",
            status="cancelled",
            planned_cancel=True,
            queue_ms=20.0,
            processing_ms=40.0,
        ),
    )
    options = LoadOptions(
        requests=4,
        max_error_rate=0.25,
        max_p50_ms=9.0,
        max_p95_ms=29.0,
        max_p99_ms=30.0,
        min_throughput=2.1,
    )
    summary = summarize_execution(
        LoadExecution(
            options=options,
            targets=targets,
            outcomes=outcomes,
            started_at=100.0,
            finished_at=102.0,
        )
    )
    assert summary.total_operations == 4
    assert summary.sync_operations == 3
    assert summary.async_operations == 1
    assert (summary.successes, summary.cancelled, summary.errors) == (2, 1, 1)
    assert summary.error_rate == 0.25
    assert summary.elapsed_seconds == 2.0
    assert summary.throughput_ops_per_sec == 2.0
    assert summary.throughput_success_per_sec == 1.0
    assert summary.latency_all == LatencyStats(
        count=2, p50_ms=10.0, p95_ms=30.0, p99_ms=30.0, mean_ms=20.0
    )
    assert summary.job_queue.p50_ms == 20.0
    assert summary.job_processing.p50_ms == 40.0
    assert summary.error_details == ("model (sync): bad",)
    assert not summary.ok
    joined = "\n".join(summary.violations)
    assert "p50 latency 10.0ms exceeds max 9.0ms" in joined
    assert "p95 latency 30.0ms exceeds max 29.0ms" in joined
    assert "throughput 2.00 ops/s is below minimum 2.10 ops/s" in joined
    assert "p99" not in joined and "error rate" not in joined

    ok_options = LoadOptions(
        requests=4,
        max_error_rate=0.25,
        max_p50_ms=10.0,
        max_p95_ms=30.0,
        max_p99_ms=30.0,
        min_throughput=2.0,
    )
    ok_summary = summarize_execution(
        LoadExecution(
            options=ok_options,
            targets=targets,
            outcomes=outcomes,
            started_at=100.0,
            finished_at=102.0,
        )
    )
    assert ok_summary.ok and ok_summary.violations == ()

    no_success = summarize_execution(
        LoadExecution(
            options=LoadOptions(requests=1, max_p50_ms=5.0),
            targets=targets,
            outcomes=(
                OperationOutcome(
                    index=0, model_id="model", mode="sync", status="error", error="bad"
                ),
            ),
            started_at=100.0,
            finished_at=101.0,
        )
    )
    assert "p50 latency threshold set but no successful samples" in no_success.violations
    empty = summarize_execution(
        LoadExecution(
            options=LoadOptions(requests=1),
            targets=targets,
            outcomes=(),
            started_at=100.0,
            finished_at=101.0,
        )
    )
    assert "no load operations completed" in empty.violations


# -- load execution and CLI ------------------------------------------------


def test_loadtest_main_mixes_sync_and_async_and_reports_metrics() -> None:
    transport = LoadTransport()
    clock = ManualClock()
    lines: list[str] = []
    code = loadtest_main(
        [
            "--base-url",
            BASE_URL,
            "--api-key",
            API_KEY,
            "--requests",
            "10",
            "--concurrency",
            "2",
            "--timeout",
            "12.5",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=transport,
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 0
    assert "Load results: success=10 cancelled=0 errors=0 error_rate=0.00%" in output
    assert "Latency ms (all): p50=" in output
    assert "p95=" in output and "p99=" in output and "n=10" in output
    assert "Latency ms (sync):" in output and "n=7" in output
    assert "Latency ms (async):" in output and "n=3" in output
    assert "Job queue ms: p50=100.0" in output and "mean=100.0 n=3" in output
    assert "Job processing ms: p50=400.0" in output and "mean=400.0 n=3" in output
    assert "Throughput: elapsed=" in output and "ops=" in output and "/s" in output
    assert "PASS: load test thresholds satisfied" in output
    assert API_KEY not in output
    assert all(request.timeout > 0 for request in transport.requests)
    assert all("/v1/admin" not in path for path in transport.recorded_paths)
    assert set(transport.recorded_paths) == {
        "/v1/models",
        "/v1/audio/transcriptions",
        "/v1/jobs",
        "/v1/jobs/job-1",
        "/v1/jobs/job-2",
        "/v1/jobs/job-3",
    }
    assert sum(
        path == "/v1/audio/transcriptions" for path in transport.recorded_paths
    ) == 7
    assert sum(path == "/v1/jobs" for path in transport.recorded_paths) == 3
    assert all(request.timeout <= 12.5 for request in transport.requests)


def test_loadtest_cancels_configured_subset_without_counting_errors() -> None:
    transport = LoadTransport(cancel_mode="queued")
    clock = ManualClock()
    lines: list[str] = []
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "4",
            "--concurrency",
            "1",
            "--sync-percent",
            "0",
            "--cancel-percent",
            "50",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=transport,
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 0
    assert "success=2 cancelled=2 errors=0" in output
    assert "PASS: load test thresholds satisfied" in output
    assert sum(path.endswith("/cancel") for path in transport.recorded_paths) == 2
    assert sum(path == "/v1/jobs" for path in transport.recorded_paths) == 4

    running_transport = LoadTransport(cancel_mode="running")
    clock = ManualClock()
    lines = []
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "1",
            "--sync-percent",
            "0",
            "--cancel-percent",
            "100",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=running_transport,
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 0
    assert "success=0 cancelled=1 errors=0" in output
    assert "Job queue ms: p50=100.0" in output
    assert "Job processing ms: p50=200.0" in output


def test_loadtest_failure_job_and_threshold_paths() -> None:
    clock = ManualClock()
    lines: list[str] = []
    transport = LoadTransport(job_mode="failed")
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "1",
            "--sync-percent",
            "0",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=transport,
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 1
    assert "success=0 cancelled=0 errors=1 error_rate=100.00%" in output
    assert "worker_error: boom" in output
    assert "FAIL: threshold violations" in output
    assert "error rate 100.00% exceeds max 0.00%" in output

    lines = []
    clock = ManualClock()
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "1",
            "--sync-percent",
            "0",
            "--max-error-rate",
            "1",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=LoadTransport(job_mode="failed"),
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    assert code == 0
    assert "PASS: load test thresholds satisfied" in "\n".join(lines)

    # A very low latency threshold and high throughput floor fail the run.
    lines = []
    clock = ManualClock()
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "2",
            "--sync-percent",
            "100",
            "--max-p50-ms",
            "0",
            "--max-p95-ms",
            "0",
            "--max-p99-ms",
            "0",
            "--min-throughput",
            "1000000",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=LoadTransport(),
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 1
    assert "FAIL: threshold violations" in output
    assert "p50 latency" in output and "p95 latency" in output
    assert "throughput" in output

    # Job timeout produces a per-operation error instead of hanging.
    clock = ManualClock(step=0.001)
    lines = []
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "1",
            "--sync-percent",
            "0",
            "--job-timeout",
            "0.05",
            "--poll-interval",
            "0.04",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=LoadTransport(job_mode="never_done"),
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 1
    assert "errors=1" in output
    assert "did not finish within 0.05s" in output


def test_loadtest_duration_mode_model_filter_override_and_error_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    override = tmp_path / "custom.wav"
    override.write_bytes(b"custom-bytes")
    transport = LoadTransport()
    clock = ManualClock(start=100.0, step=0.01)
    lines: list[str] = []
    code = loadtest_main(
        [
            "--base-url",
            BASE_URL,
            "--api-key",
            API_KEY,
            "--model",
            "voxtral-mini",
            "--fixture",
            f"voxtral-mini-3b=fr:{override}",
            "--duration",
            "0.05",
            "--concurrency",
            "1",
            "--sync-percent",
            "100",
            "--timeout",
            "3.5",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=transport,
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 0
    assert "Load test targets=1" in output
    assert "duration=0.05s" in output
    assert transport.recorded_paths[0] == "/v1/models"
    transcription_requests = [
        request
        for request in transport.requests
        if _path(request) == "/v1/audio/transcriptions"
    ]
    assert transcription_requests, "duration mode should execute at least one request"
    for request in transcription_requests:
        fields = _parse_multipart(request)
        assert fields["model"] == b"voxtral-mini-3b"
        assert fields["language"] == b"fr"
        assert fields["file"] == b"custom-bytes"
        assert request.timeout == 3.5
    assert all("/v1/admin" not in path for path in transport.recorded_paths)

    # Per-operation errors are reported and redact the key.
    lines = []
    clock = ManualClock()
    code = loadtest_main(
        [
            "--api-key",
            API_KEY,
            "--requests",
            "2",
            "--concurrency",
            "1",
            "--sync-percent",
            "100",
        ],
        default_fixtures_dir=FIXTURES_DIR,
        transport=LoadTransport(
            fail_sync=True, error_body_suffix=API_KEY
        ),
        printer=lines.append,
        clock=clock,
        sleep=clock.sleep,
        environ={},
    )
    output = "\n".join(lines)
    assert code == 1
    assert "errors=2" in output
    assert API_KEY not in output
    assert "[REDACTED]" in output

    # Setup failures print to stderr and redact the key too.
    code = loadtest_main(
        ["--api-key", API_KEY],
        default_fixtures_dir=FIXTURES_DIR,
        transport=LoadTransport(fail_models=True, error_body_suffix=API_KEY),
        printer=lambda _line: None,
        environ={},
    )
    captured = capsys.readouterr()
    assert code == 1
    assert API_KEY not in captured.err
    assert "[REDACTED]" in captured.err


def test_loadtest_strict_cli_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport = LoadTransport()
    code = loadtest_main(
        [], default_fixtures_dir=FIXTURES_DIR, transport=transport, environ={}
    )
    assert code == 1
    assert "API key is required" in capsys.readouterr().err
    assert transport.requests == []

    parser_errors = [
        (["--api-key", API_KEY, "--concurrency", "0"], "--concurrency must be at least 1"),
        (["--api-key", API_KEY, "--requests", "0"], "--requests must be at least 1"),
        (
            ["--api-key", API_KEY, "--requests", "1", "--duration", "1"],
            "not allowed with argument",
        ),
        (["--api-key", API_KEY, "--duration", "0"], "--duration must be a positive"),
        (
            ["--api-key", API_KEY, "--sync-percent", "101"],
            "--sync-percent must be between 0 and 100",
        ),
        (
            ["--api-key", API_KEY, "--cancel-percent", "-1"],
            "--cancel-percent must be between 0 and 100",
        ),
        (["--api-key", API_KEY, "--timeout", "0"], "--timeout must be a positive"),
        (["--api-key", API_KEY, "--job-timeout", "0"], "--job-timeout must be a positive"),
        (
            ["--api-key", API_KEY, "--poll-interval", "0"],
            "--poll-interval must be a positive",
        ),
        (
            ["--api-key", API_KEY, "--max-error-rate", "2"],
            "--max-error-rate must be between 0 and 1",
        ),
        (["--api-key", API_KEY, "--max-p50-ms", "-1"], "--max-p50-ms must be a non-negative"),
        (
            ["--api-key", API_KEY, "--min-throughput", "nan"],
            "--min-throughput must be a non-negative",
        ),
    ]
    for args, message in parser_errors:
        with pytest.raises(SystemExit) as excinfo:
            loadtest_main(
                args,
                default_fixtures_dir=FIXTURES_DIR,
                transport=transport,
                environ={},
            )
        assert excinfo.value.code == 2
        assert message in capsys.readouterr().err


def test_run_load_rejects_missing_targets_and_supports_direct_execution() -> None:
    client = ApiClient(BASE_URL, API_KEY, transport=LoadTransport())
    with pytest.raises(AcceptanceError, match="at least one load-test target"):
        run_load(client, [], LoadOptions(requests=1))
    outcome = execute_operation(
        ApiClient(BASE_URL, API_KEY, transport=LoadTransport()),
        _target(),
        index=4,
        mode="sync",
        cancel_planned=False,
        options=LoadOptions(requests=1),
        clock=ManualClock(),
    )
    assert outcome.status == "success"
    assert outcome.index == 4
    assert outcome.latency_ms is not None and outcome.latency_ms >= 0


def test_both_wrapper_scripts_help_usage_and_strict_syntax() -> None:
    scripts = [
        (
            ROOT / "scripts" / "smoke_models.py",
            ["--help"],
            ["--base-url", "--api-key", "--model", "--manifest", "--fixture", "--timeout"],
        ),
        (
            ROOT / "scripts" / "load_test.py",
            ["--help"],
            [
                "--base-url",
                "--api-key",
                "--model",
                "--concurrency",
                "--requests",
                "--duration",
                "--sync-percent",
                "--cancel-percent",
                "--max-p95-ms",
            ],
        ),
    ]
    for script, args, options in scripts:
        result = subprocess.run(
            [sys.executable, str(script), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout
        for option in options:
            assert option in result.stdout, (script.name, option)
    syntax = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "smoke_models.py"),
            "--timeout",
            "0",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert syntax.returncode == 2
    assert "--timeout must be a positive finite number" in syntax.stderr
