"""Shared HTTP contract between the gateway and model workers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from asr_gateway.capabilities import default_capabilities, normalize_capabilities
from asr_gateway.languages import canonicalize_languages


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
    prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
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
    capabilities: dict[str, Any] = Field(default_factory=default_capabilities)
    languages: list[str] = Field(default_factory=list)

    @field_validator("capabilities")
    @classmethod
    def _validate_capabilities(cls, value: dict[str, Any]) -> dict[str, Any]:
        return normalize_capabilities(value)

    @field_validator("languages")
    @classmethod
    def _validate_languages(cls, value: list[str]) -> list[str]:
        return canonicalize_languages(value)


class WorkerErrorDetail(BaseModel):
    message: str
    type: str = "worker_error"
    code: str | None = None
    retryable: bool | None = None


class WorkerErrorEnvelope(BaseModel):
    error: WorkerErrorDetail
