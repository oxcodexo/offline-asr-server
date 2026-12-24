"""Shared stdlib HTTP and CLI helpers for smoke and load acceptance scripts."""

from __future__ import annotations

import json
import math
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_deploy.fixtures import (
    AcceptanceError,
    ModelTarget,
    parse_models_payload,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_REQUEST_TIMEOUT = 300.0
API_KEY_ENV = "ASR_API_KEY"


@dataclass(frozen=True)
class HttpRequest:
    """One HTTP request sent through an injectable transport."""

    method: str
    url: str
    headers: Mapping[str, str]
    body: bytes | None
    timeout: float


@dataclass(frozen=True)
class HttpResponse:
    """Raw HTTP response returned by a transport."""

    status: int
    headers: Mapping[str, str]
    body: bytes


HttpTransport = Callable[[HttpRequest], HttpResponse]


class ApiRequestError(AcceptanceError):
    """The gateway returned a non-2xx HTTP response."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _body_preview(body: bytes, limit: int = 500) -> str:
    text = body.decode("utf-8", errors="replace").strip().replace("\n", " ")
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def urllib_transport(request: HttpRequest) -> HttpResponse:
    """Perform one HTTP request with timeouts and bounded error details."""

    http_request = urllib.request.Request(
        request.url,
        data=request.body,
        headers=dict(request.headers),
        method=request.method,
    )
    try:
        with urllib.request.urlopen(http_request, timeout=request.timeout) as response:
            try:
                body = response.read()
            except OSError as exc:
                raise AcceptanceError(
                    f"{request.method} {request.url} failed while reading response: {exc}"
                ) from None
            headers = {
                str(name).lower(): str(value)
                for name, value in response.headers.items()
            }
            return HttpResponse(
                status=int(response.status),
                headers=headers,
                body=body,
            )
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except OSError:
            body = b""
        finally:
            exc.close()
        headers = (
            {
                str(name).lower(): str(value)
                for name, value in exc.headers.items()
            }
            if exc.headers is not None
            else {}
        )
        return HttpResponse(status=int(exc.code), headers=headers, body=body)
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, TimeoutError):
            raise AcceptanceError(
                f"{request.method} {request.url} timed out after {request.timeout:g}s"
            ) from None
        raise AcceptanceError(
            f"{request.method} {request.url} failed: {reason}"
        ) from None
    except TimeoutError:
        raise AcceptanceError(
            f"{request.method} {request.url} timed out after {request.timeout:g}s"
        ) from None
    except OSError as exc:
        raise AcceptanceError(
            f"{request.method} {request.url} failed: {exc}"
        ) from None


def normalize_base_url(value: str) -> str:
    """Validate and normalize an HTTP(S) API base URL."""

    cleaned = value.strip()
    if not cleaned:
        raise AcceptanceError("API base URL must not be empty")
    if any(character.isspace() for character in cleaned):
        raise AcceptanceError("API base URL must not contain whitespace")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise AcceptanceError(
            f"API base URL {value!r} must be an http:// or https:// URL"
        )
    if parsed.username is not None or parsed.password is not None:
        raise AcceptanceError("API base URL must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise AcceptanceError("API base URL must not contain a query or fragment")
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _clean_api_key(value: str, *, empty_message: str) -> str:
    if not value.strip():
        raise AcceptanceError(empty_message)
    key = value.strip()
    if any(character in key for character in "\r\n\0"):
        raise AcceptanceError("API key contains invalid control characters")
    return key


def resolve_api_key(
    cli_value: str | None, *, env: Mapping[str, str] | None = None
) -> str:
    """Resolve the bearer API key from the option or ``ASR_API_KEY``."""

    value: str | None
    if cli_value is not None:
        value = cli_value
    else:
        source = os.environ if env is None else env
        value = source.get(API_KEY_ENV)
    required = (
        "API key is required: pass --api-key or set the ASR_API_KEY "
        "environment variable"
    )
    if value is None:
        raise AcceptanceError(required)
    return _clean_api_key(value, empty_message=required)


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any accidental occurrence of the API key before printing."""

    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


@dataclass(frozen=True)
class AudioUpload:
    """Audio fixture bytes ready to attach to multipart requests."""

    filename: str
    data: bytes
    content_type: str

    @classmethod
    def from_path(cls, path: Path) -> AudioUpload:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise AcceptanceError(f"cannot read audio fixture {path}: {exc}") from None
        if not data:
            raise AcceptanceError(f"audio fixture is empty: {path}")
        content_type = (
            "audio/wav"
            if path.suffix.lower() == ".wav"
            else (mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        )
        return cls(filename=path.name, data=data, content_type=content_type)


def _safe_filename(filename: str) -> str:
    return filename.replace('"', "_").replace("\r", "").replace("\n", "")


def build_multipart(
    audio: AudioUpload,
    *,
    model_id: str,
    language: str | None = None,
    response_format: str | None = None,
) -> tuple[bytes, str]:
    """Build a multipart transcription/job submission body."""

    boundary = f"----asr-acceptance-{uuid.uuid4().hex}"
    fields: list[tuple[str, str]] = [("model", model_id)]
    if language is not None:
        fields.append(("language", language))
    if response_format is not None:
        fields.append(("response_format", response_format))
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode(),
                b"\r\n",
            ]
        )
    filename = _safe_filename(audio.filename)
    chunks.extend(
        [
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: {audio.content_type}\r\n\r\n"
            ).encode(),
            audio.data,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def decode_json_object(response: HttpResponse, *, context: str) -> dict[str, Any]:
    """Decode a response body as a JSON object with actionable errors."""

    try:
        text = response.body.decode("utf-8")
    except UnicodeDecodeError:
        raise AcceptanceError(f"{context} returned non-UTF-8 JSON") from None
    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AcceptanceError(f"{context} returned invalid JSON: {exc}") from None
    if not isinstance(payload, dict):
        raise AcceptanceError(f"{context} returned a non-object JSON response")
    return payload


class ApiClient:
    """Small stateless HTTP client for the public gateway API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        transport: HttpTransport | None = None,
    ) -> None:
        cleaned_api_key = _clean_api_key(
            api_key, empty_message="API key must not be empty"
        )
        if timeout <= 0 or not math.isfinite(timeout):
            raise AcceptanceError("request timeout must be a positive finite number")
        self._base_url = normalize_base_url(base_url)
        self._api_key = cleaned_api_key
        self._timeout = timeout
        self._transport: HttpTransport = (
            urllib_transport if transport is None else transport
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        request_timeout = self._timeout if timeout is None else timeout
        if request_timeout <= 0 or not math.isfinite(request_timeout):
            raise AcceptanceError("request timeout must be a positive finite number")
        request_headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        if headers is not None:
            request_headers.update(headers)
        request = HttpRequest(
            method=method,
            url=f"{self._base_url}{path}",
            headers=request_headers,
            body=body,
            timeout=request_timeout,
        )
        response = self._transport(request)
        if response.status < 200 or response.status >= 300:
            detail = _body_preview(response.body)
            message = (
                f"{method} {path} returned HTTP {response.status}: {detail}"
                if detail
                else f"{method} {path} returned HTTP {response.status}"
            )
            raise ApiRequestError(message, status_code=response.status)
        return response

    def list_models(self) -> list[ModelTarget]:
        response = self.request("GET", "/v1/models")
        payload = decode_json_object(response, context="GET /v1/models")
        return parse_models_payload(payload)

    def transcribe_sync(
        self,
        model_id: str,
        audio: AudioUpload,
        *,
        response_format: str = "verbose_json",
        language: str | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        body, content_type = build_multipart(
            audio,
            model_id=model_id,
            language=language,
            response_format=response_format,
        )
        return self.request(
            "POST",
            "/v1/audio/transcriptions",
            body=body,
            headers={"Content-Type": content_type},
            timeout=timeout,
        )

    def submit_job(
        self,
        model_id: str,
        audio: AudioUpload,
        *,
        language: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        body, content_type = build_multipart(
            audio, model_id=model_id, language=language
        )
        response = self.request(
            "POST",
            "/v1/jobs",
            body=body,
            headers={"Content-Type": content_type},
            timeout=timeout,
        )
        payload = decode_json_object(response, context="POST /v1/jobs")
        job_id = payload.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise AcceptanceError("POST /v1/jobs response is missing a job id")
        return payload

    def get_job(
        self, job_id: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        safe_id = urllib.parse.quote(job_id, safe="")
        response = self.request("GET", f"/v1/jobs/{safe_id}", timeout=timeout)
        return decode_json_object(response, context=f"GET /v1/jobs/{job_id}")

    def cancel_job(
        self, job_id: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        safe_id = urllib.parse.quote(job_id, safe="")
        response = self.request(
            "POST", f"/v1/jobs/{safe_id}/cancel", timeout=timeout
        )
        return decode_json_object(
            response, context=f"POST /v1/jobs/{job_id}/cancel"
        )


__all__ = [
    "API_KEY_ENV",
    "DEFAULT_BASE_URL",
    "DEFAULT_REQUEST_TIMEOUT",
    "ApiClient",
    "ApiRequestError",
    "AudioUpload",
    "HttpRequest",
    "HttpResponse",
    "HttpTransport",
    "build_multipart",
    "decode_json_object",
    "normalize_base_url",
    "redact_secret",
    "resolve_api_key",
    "urllib_transport",
]
