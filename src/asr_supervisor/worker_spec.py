"""Build the Docker container specification for one manifest model."""

from __future__ import annotations

import json
import re
from pathlib import Path

from asr_gateway.manifest import ADAPTERS, ModelEntry
from asr_supervisor.docker import (
    LABEL_ADAPTER,
    LABEL_MANAGED,
    LABEL_MODEL_ID,
    LABEL_RUNTIME,
    LABEL_STACK,
    LABEL_WORKER_ID,
    ContainerDeviceRequest,
    ContainerMount,
    ContainerSpec,
)

OFFLINE_ENVIRONMENT: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_DATASETS_OFFLINE": "1",
    "DO_NOT_TRACK": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
}

_SAFE_NAME = re.compile(r"[^a-zA-Z0-9_.-]+")


def worker_id_for(stack_id: str, model_id: str) -> str:
    raw = f"asr-{stack_id}-{model_id}".lower()
    return _SAFE_NAME.sub("-", raw)


def build_worker_container_spec(
    model: ModelEntry,
    *,
    image: str,
    stack_id: str,
    network: str,
    state_directory: Path,
    worker_port: int,
    worker_host: str,
    internal_token: str,
) -> ContainerSpec:
    if not model.enabled:
        raise ValueError(f"model {model.id!r} is not enabled")
    if model.path is None:
        raise ValueError(f"model {model.id!r} has no snapshot path")
    spec_info = ADAPTERS[model.adapter]
    worker_id = worker_id_for(stack_id, model.id)
    model_path = str(model.path)
    gpu_ids = ",".join(str(gpu_id) for gpu_id in model.gpu_ids)

    env: dict[str, str] = {
        **OFFLINE_ENVIRONMENT,
        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
        "NVIDIA_VISIBLE_DEVICES": gpu_ids or "none",
        "ASR_WORKER_MODEL_ID": model.id,
        "ASR_WORKER_MODEL_PATH": model_path,
        "ASR_WORKER_ADAPTER": model.adapter,
        "ASR_WORKER_INTERNAL_TOKEN": internal_token,
        "ASR_WORKER_GPU_ID": str(model.gpu_ids[0]) if model.gpu_ids else "0",
        "ASR_WORKER_GPU_IDS": gpu_ids,
        "ASR_WORKER_GPU_MEMORY_UTILIZATION": str(model.gpu_memory_utilization),
        "ASR_WORKER_TENSOR_PARALLEL_SIZE": str(model.tensor_parallel_size),
        "ASR_WORKER_CHUNK_MAX_SECONDS": str(model.chunk_max_seconds),
        "ASR_WORKER_ADAPTER_OPTIONS": json.dumps(
            model.adapter_options, sort_keys=True, separators=(",", ":")
        ),
        "ASR_WORKER_HOST": worker_host,
        "ASR_WORKER_PORT": str(worker_port),
        "ASR_WORKER_ID": worker_id,
    }
    batch_size = model.adapter_options.get("batch_size")
    if isinstance(batch_size, int) and not isinstance(batch_size, bool):
        env["ASR_WORKER_BATCH_SIZE"] = str(batch_size)

    labels = {
        LABEL_MANAGED: "true",
        LABEL_STACK: stack_id,
        LABEL_MODEL_ID: model.id,
        LABEL_WORKER_ID: worker_id,
        LABEL_ADAPTER: model.adapter,
        LABEL_RUNTIME: spec_info.runtime,
    }

    mounts: list[ContainerMount] = [
        ContainerMount(source=model_path, target=model_path, read_only=True)
    ]
    state_path = str(state_directory)
    if state_path != model_path:
        mounts.append(ContainerMount(source=state_path, target=state_path, read_only=True))

    device_requests: tuple[ContainerDeviceRequest, ...] = ()
    if model.gpu_ids:
        device_requests = (
            ContainerDeviceRequest(
                driver="nvidia",
                device_ids=tuple(str(gpu_id) for gpu_id in model.gpu_ids),
                capabilities=(("gpu",),),
            ),
        )

    return ContainerSpec(
        name=worker_id,
        image=image,
        labels=labels,
        env=env,
        mounts=tuple(mounts),
        device_requests=device_requests,
        network=network,
        port=worker_port,
        host=worker_host,
    )


__all__ = [
    "OFFLINE_ENVIRONMENT",
    "build_worker_container_spec",
    "worker_id_for",
]
