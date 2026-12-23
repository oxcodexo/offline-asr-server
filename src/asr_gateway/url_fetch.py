"""Allowlisted internal URL fetching for async job audio ingestion."""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from asr_gateway.config import UrlFetchSettings
from asr_gateway.errors import ApiError

READ_CHUNK_BYTES = 1024 * 1024
REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def _default_port(scheme: str) -> int:
    return 80 if scheme == "http" else 443


def validate_allowed_url(url: str, settings: UrlFetchSettings) -> str:
    if not settings.allowlist:
        raise ApiError(
            422,
            "URL audio ingestion is disabled because no URL allowlist is configured.",
            code="url_fetch_disabled",
            param="url",
        )
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise _url_not_allowed("The audio URL is malformed.") from None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise _url_not_allowed("Audio URLs must use http or https.")
    if parsed.username is not None or parsed.password is not None:
        raise _url_not_allowed("Audio URLs must not include credentials.")
    if parsed.hostname is None:
        raise _url_not_allowed("The audio URL must include a host.")
    host = parsed.hostname.lower()
    effective_port = port if port is not None else _default_port(scheme)
    for entry in settings.allowlist:
        if (
            entry.scheme == scheme
            and entry.host.lower() == host
            and entry.port == effective_port
        ):
            return url
    raise ApiError(
        422,
        f"Audio URL origin {scheme}://{host}:{effective_port} is not in the allowlist.",
        code="url_not_allowed",
        param="url",
    )


def _url_not_allowed(message: str) -> ApiError:
    return ApiError(422, message, code="url_not_allowed", param="url")


async def fetch_allowed_url(
    url: str,
    destination: Path,
    *,
    settings: UrlFetchSettings,
    max_bytes: int,
) -> None:
    """Download an allowlisted URL to ``destination`` with size/redirect limits."""

    try:
        async with asyncio.timeout(settings.timeout_seconds):
            await _fetch(url, destination, settings=settings, max_bytes=max_bytes)
    except ApiError:
        destination.unlink(missing_ok=True)
        raise
    except (TimeoutError, httpx.TimeoutException):
        destination.unlink(missing_ok=True)
        raise ApiError(
            422,
            "Timed out fetching the audio URL.",
            code="url_fetch_timeout",
            param="url",
        ) from None
    except httpx.HTTPError:
        destination.unlink(missing_ok=True)
        raise ApiError(
            422,
            "Failed to fetch the audio URL.",
            code="url_fetch_failed",
            param="url",
        ) from None


async def _fetch(
    url: str,
    destination: Path,
    *,
    settings: UrlFetchSettings,
    max_bytes: int,
) -> None:
    validate_allowed_url(url, settings)
    timeout = httpx.Timeout(settings.timeout_seconds, connect=min(settings.timeout_seconds, 5.0))
    current_url = url
    redirects = 0
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        trust_env=False,
    ) as client:
        while True:
            current_url = validate_allowed_url(current_url, settings)
            async with client.stream("GET", current_url) as response:
                if response.status_code in REDIRECT_STATUSES:
                    if redirects >= settings.max_redirects:
                        raise ApiError(
                            422,
                            "The audio URL redirected, which is not allowed by the "
                            "configured redirect policy.",
                            code="url_redirect_not_allowed",
                            param="url",
                        )
                    location = response.headers.get("location")
                    if not location:
                        raise ApiError(
                            422,
                            "The audio URL returned a redirect without a Location header.",
                            code="url_redirect_not_allowed",
                            param="url",
                        )
                    redirects += 1
                    current_url = urljoin(current_url, location)
                    continue
                if response.status_code >= 400:
                    raise ApiError(
                        422,
                        f"Audio URL returned HTTP {response.status_code}.",
                        code="url_fetch_failed",
                        param="url",
                    )
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared_size = int(content_length)
                    except ValueError:
                        declared_size = 0
                    if declared_size > max_bytes:
                        raise ApiError(
                            413,
                            f"Audio URL exceeds the maximum size of {max_bytes} bytes.",
                            code="url_too_large",
                            param="url",
                        )
                total = 0
                with destination.open("wb") as output:
                    async for chunk in response.aiter_bytes(READ_CHUNK_BYTES):
                        total += len(chunk)
                        if total > max_bytes:
                            raise ApiError(
                                413,
                                f"Audio URL exceeds the maximum size of {max_bytes} bytes.",
                                code="url_too_large",
                                param="url",
                            )
                        output.write(chunk)
                if total == 0:
                    raise ApiError(
                        422,
                        "The audio URL returned an empty response.",
                        code="empty_file",
                        param="url",
                    )
                return


__all__ = ["fetch_allowed_url", "validate_allowed_url"]
