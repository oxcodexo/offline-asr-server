from __future__ import annotations

import array
import asyncio
import json
import socket
import struct
import threading
import time
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.responses import Response

from tests.support import free_port


def safetensors_bytes(tensors: Mapping[str, str] | None = None) -> bytes:
    """Build a tiny valid safetensors file with the given tensor dtypes."""

    tensor_dtypes = dict(tensors or {"weight": "BF16"})
    header: dict[str, dict[str, Any]] = {}
    payload = bytearray()
    for name, dtype in tensor_dtypes.items():
        start = len(payload)
        payload.extend(b"\x00\x00")
        end = len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": [1],
            "data_offsets": [start, end],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)


def _default_snapshot_files() -> dict[str, Any]:
    return {
        "config.json": {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "voxtral",
            "torch_dtype": "bfloat16",
            "text_config": {"hidden_size": 4096},
            "audio_config": {"sampling_rate": 16_000},
        },
        "params.json": {
            "max_position_embeddings": 32_768,
            "vocab_size": 131_072,
        },
        "tekken.json": {
            "config": {"pattern": "[^\\r\\n]+"},
            "vocab": [{"rank": 0, "token_bytes": "aGVsbG8="}],
            "audio": {"sampling_rate": 16_000},
        },
        "preprocessor_config.json": {
            "chunk_length": 30,
            "sampling_rate": 16_000,
        },
        "generation_config.json": {
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    }


def write_vllm_snapshot(
    directory: Path,
    *,
    layout: str = "consolidated",
    tensors: Mapping[str, str] | None = None,
    omit: tuple[str, ...] = (),
    files: Mapping[str, Any] | None = None,
) -> Path:
    """Create a synthetic Voxtral snapshot directory for validation tests.

    Layouts cover the real Hugging Face snapshot alternatives vLLM accepts:
    ``consolidated`` (single consolidated safetensors file), ``direct``
    (``model.safetensors``), ``hf_sharded`` (HF shards + index), and
    ``consolidated_sharded`` (multiple ``consolidated*.safetensors`` files).
    """

    directory.mkdir(parents=True, exist_ok=True)
    contents = _default_snapshot_files()
    if files:
        contents.update(files)
    for name, content in contents.items():
        if name in omit:
            continue
        (directory / name).write_text(json.dumps(content), encoding="utf-8")

    if layout == "consolidated":
        if "consolidated.safetensors" not in omit:
            (directory / "consolidated.safetensors").write_bytes(
                safetensors_bytes(tensors)
            )
    elif layout == "direct":
        if "model.safetensors" not in omit:
            (directory / "model.safetensors").write_bytes(
                safetensors_bytes(tensors)
            )
    elif layout == "hf_sharded":
        shards = (
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        )
        if "model.safetensors.index.json" not in omit:
            (directory / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {
                            "a": shards[0],
                            "b": shards[1],
                        },
                    }
                ),
                encoding="utf-8",
            )
        for shard in shards:
            if shard not in omit:
                (directory / shard).write_bytes(safetensors_bytes(tensors))
    elif layout == "consolidated_sharded":
        shards = (
            "consolidated-00001-of-00002.safetensors",
            "consolidated-00002-of-00002.safetensors",
        )
        for shard in shards:
            if shard not in omit:
                (directory / shard).write_bytes(safetensors_bytes(tensors))
    else:
        raise ValueError(f"unknown snapshot layout {layout!r}")
    return directory


def write_chunk_wav(
    path: Path,
    seconds: float,
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
    sample_width: int = 2,
    value: int = 1000,
) -> Path:
    frame_count = round(seconds * sample_rate)
    if sample_width == 2:
        frames = array.array("h", [value] * (frame_count * channels)).tobytes()
    elif sample_width == 1:
        frames = bytes([128]) * (frame_count * channels)
    else:
        raise ValueError("test helper only supports 8-bit and 16-bit WAV")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)
    return path


@dataclass(frozen=True)
class VllmCall:
    model: str | None
    language: str | None
    response_format: str | None
    temperature: str | None
    prompt: str | None
    max_completion_tokens: str | None
    filename: str | None
    content_type: str | None
    audio_bytes: bytes


VllmHandler = Callable[[VllmCall], tuple[int, Any]]


@dataclass
class FakeVllmState:
    health_status: int = 200
    health_sequences: list[int] = field(default_factory=list)
    health_checks: int = 0
    calls: list[VllmCall] = field(default_factory=list)
    active: int = 0
    max_active: int = 0
    delay_seconds: float = 0.0
    delays_by_filename: dict[str, float] = field(default_factory=dict)
    handler: VllmHandler | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def take_health_status(self) -> int:
        with self.lock:
            self.health_checks += 1
            if self.health_sequences:
                return self.health_sequences.pop(0)
            return self.health_status

    def process_call(self, call: VllmCall) -> tuple[int, Any]:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            delay = self.delays_by_filename.get(
                call.filename or "", self.delay_seconds
            )
            if delay > 0:
                time.sleep(delay)
            if self.handler is not None:
                return self.handler(call)
            language = call.language or "English"
            return 200, {
                "text": f" transcript for {call.filename} ",
                "language": language,
            }
        finally:
            with self.lock:
                self.active -= 1


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _create_fake_vllm_app(state: FakeVllmState) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> JSONResponse:
        status = state.take_health_status()
        return JSONResponse(
            status_code=status,
            content={"status": "ok" if status == 200 else "unavailable"},
        )

    @app.post("/v1/audio/transcriptions")
    async def transcribe(request: Request) -> Response:
        form = await request.form()

        async def read_upload() -> tuple[str | None, str | None, bytes]:
            upload = form.get("file")
            if upload is None or isinstance(upload, str):
                return None, None, b""
            filename = getattr(upload, "filename", None)
            content_type = getattr(upload, "content_type", None)
            data = await upload.read()
            return (
                filename if isinstance(filename, str) else None,
                content_type if isinstance(content_type, str) else None,
                data if isinstance(data, bytes) else b"",
            )

        filename, content_type, data = await read_upload()
        call = VllmCall(
            model=_optional_str(form.get("model")),
            language=_optional_str(form.get("language")),
            response_format=_optional_str(form.get("response_format")),
            temperature=_optional_str(form.get("temperature")),
            prompt=_optional_str(form.get("prompt")),
            max_completion_tokens=_optional_str(form.get("max_completion_tokens")),
            filename=filename,
            content_type=content_type,
            audio_bytes=data,
        )
        with state.lock:
            state.calls.append(call)
        status, body = await asyncio.to_thread(state.process_call, call)
        if isinstance(body, str):
            return PlainTextResponse(body, status_code=status)
        return JSONResponse(status_code=status, content=body)

    return app


class FakeVllmServer:
    """Loopback fake vLLM HTTP server used by default tests."""

    def __init__(
        self,
        state: FakeVllmState | None = None,
        *,
        port: int | None = None,
    ) -> None:
        self.state = state if state is not None else FakeVllmState()
        self.port = port if port is not None else free_port()
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> FakeVllmServer:
        app = _create_fake_vllm_app(self.state)
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run,
            daemon=True,
            name="fake-vllm-server",
        )
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started and time.monotonic() < deadline:
            if not self._thread.is_alive():
                raise RuntimeError("fake vLLM server failed to start")
            time.sleep(0.01)
        if not self._server.started:
            raise RuntimeError("fake vLLM server did not start in time")
        return self

    def close(self) -> None:
        server = self._server
        thread = self._thread
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=10)

    def __enter__(self) -> FakeVllmServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def wait_for_calls(self, count: int, *, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.state.lock:
                if len(self.state.calls) >= count:
                    return
            time.sleep(0.01)
        raise AssertionError(f"fake vLLM server did not receive {count} calls")


def wait_for_loopback_port(port: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.01)
    raise AssertionError(f"loopback port {port} did not open")


__all__ = [
    "FakeVllmServer",
    "FakeVllmState",
    "VllmCall",
    "VllmHandler",
    "safetensors_bytes",
    "wait_for_loopback_port",
    "write_chunk_wav",
    "write_vllm_snapshot",
]
