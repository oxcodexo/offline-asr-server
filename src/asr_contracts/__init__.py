"""Shared HTTP contract between the gateway and model workers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class WorkerModel(BaseModel):
    """The model reference a worker has already been asked to serve."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    path: str = Field(min_length=1)


class WorkerChunk(BaseModel):
    """One ordered piece of normalized audio on the shared state volume."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class WorkerTranscribeOptions(BaseModel):
    """Per-request options shared by every worker adapter."""

    model_config = ConfigDict(extra="forbid")

    language: str | None = None
    adapter_options: dict[str, Any] = Field(default_factory=dict)


class WorkerTranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    model: WorkerModel
    chunks: list[WorkerChunk] = Field(min_length=1)
    options: WorkerTranscribeOptions = Field(default_factory=WorkerTranscribeOptions)


class WorkerChunkResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str
    language: str | None = None


class WorkerTranscribeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    model_id: str
    chunks: list[WorkerChunkResult]
    language: str | None = None


class WorkerHealth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    version: str


class WorkerCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker: str
    version: str
    adapters: list[str]
    supports_segments: bool
    supports_language: bool


class WorkerErrorDetail(BaseModel):
    message: str
    type: str = "worker_error"
    code: str | None = None
    retryable: bool | None = None


class WorkerErrorEnvelope(BaseModel):
    error: WorkerErrorDetail
