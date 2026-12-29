"""Shared HTTP contract between the gateway and the supervisor."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

WorkerState = Literal["stopped", "starting", "running", "unhealthy", "stopping"]
WORKER_STATES: tuple[WorkerState, ...] = (
    "stopped",
    "starting",
    "running",
    "unhealthy",
    "stopping",
)


class SupervisorWorkerStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    worker_id: str
    adapter: str
    runtime: str
    state: WorkerState
    address: str | None = None
    container_id: str | None = None
    gpu_ids: list[int] = Field(default_factory=list)
    preload: bool = False
    active_leases: int = 0
    last_error: str | None = None


class SupervisorWorkerList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workers: list[SupervisorWorkerStatus]


class EnsureWorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1)


class EnsureWorkerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    worker_id: str
    state: WorkerState
    address: str
    container_id: str | None = None
    lease_id: str
    started: bool = False


class ReleaseWorkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lease_id: str = Field(min_length=1)


class ReleaseWorkerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    active_leases: int


class StopWorkerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    state: WorkerState
    stopped: bool


class SupervisorHealth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    service: str
    version: str


class SupervisorReadiness(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    unhealthy_models: list[str] = Field(default_factory=list)


class SupervisorErrorDetail(BaseModel):
    message: str
    type: str = "supervisor_error"
    code: str | None = None


class SupervisorErrorEnvelope(BaseModel):
    error: SupervisorErrorDetail


class CatalogSyncRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation: int = Field(ge=0)
    manifest: dict[str, Any]
    reason: str | None = None


class CatalogSyncResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation: int
    accepted: bool = True
    enabled_models: list[str] = Field(default_factory=list)
