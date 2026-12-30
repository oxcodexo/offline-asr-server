"""Timestamped transcript segments and subtitle formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SUPPORTED_RESPONSE_FORMATS = frozenset({"json", "text", "verbose_json", "srt", "vtt"})
SEGMENT_RESPONSE_FORMATS = frozenset({"verbose_json", "srt", "vtt"})


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    id: int | None = None
    seek: int | None = None
    tokens: tuple[int, ...] = ()
    temperature: float | None = None
    avg_logprob: float = 0.0
    compression_ratio: float = 1.0
    no_speech_prob: float = 0.0


def segment_payload(
    segment: Segment,
    *,
    index: int,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Serialize a segment using the OpenAI verbose_json metadata shape.

    The current worker contract reports chunk-level text and timing only. The
    token/log-probability fields are therefore explicit neutral placeholders so
    the response shape stays stable and callers can rely on the standard keys.
    """

    resolved_temperature = (
        segment.temperature if segment.temperature is not None else temperature
    )
    return {
        "id": segment.id if segment.id is not None else index,
        "seek": (
            segment.seek
            if segment.seek is not None
            else max(0, int(round(segment.start * 100)))
        ),
        "start": segment.start,
        "end": segment.end,
        "text": segment.text,
        "tokens": list(segment.tokens),
        "temperature": (
            0.0 if resolved_temperature is None else resolved_temperature
        ),
        "avg_logprob": segment.avg_logprob,
        "compression_ratio": segment.compression_ratio,
        "no_speech_prob": segment.no_speech_prob,
    }


def _format_timestamp(seconds: float, separator: str) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def format_srt_timestamp(seconds: float) -> str:
    return _format_timestamp(seconds, ",")


def format_vtt_timestamp(seconds: float) -> str:
    return _format_timestamp(seconds, ".")


def render_srt(segments: list[Segment]) -> str:
    if not segments:
        return ""
    blocks: list[str] = []
    for index, segment in enumerate(segments, start=1):
        blocks.append(
            f"{index}\n"
            f"{format_srt_timestamp(segment.start)} --> "
            f"{format_srt_timestamp(segment.end)}\n"
            f"{segment.text}"
        )
    return "\n\n".join(blocks) + "\n"


def render_vtt(segments: list[Segment]) -> str:
    if not segments:
        return ""
    blocks: list[str] = []
    for segment in segments:
        blocks.append(
            f"{format_vtt_timestamp(segment.start)} --> "
            f"{format_vtt_timestamp(segment.end)}\n"
            f"{segment.text}"
        )
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"
