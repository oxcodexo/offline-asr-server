from __future__ import annotations

from pathlib import Path

import pytest

from asr_worker_qwen_hf.config import (
    WorkerConfig,
    WorkerConfigError,
    parse_worker_config,
)

REQUIRED_ENV = {
    "ASR_WORKER_MODEL_ID": "fihria-asr-0.6b",
    "ASR_WORKER_MODEL_PATH": "/models/fihria-asr-0.6b",
    "ASR_WORKER_ADAPTER": "fihria",
    "ASR_WORKER_INTERNAL_TOKEN": "internal-token",
}


def test_worker_config_reads_environment_with_documented_defaults() -> None:
    config = parse_worker_config([], REQUIRED_ENV)

    assert config.model_id == "fihria-asr-0.6b"
    assert config.model_path == Path("/models/fihria-asr-0.6b")
    assert config.adapter == "fihria"
    assert config.internal_token == "internal-token"
    assert config.gpu_id == 0
    assert config.gpu_memory_utilization == 0.9
    assert config.batch_size == 8
    assert config.host == "0.0.0.0"
    assert config.port == 9002
    assert config.worker_id == "worker-qwen-hf"
    assert config.log_level == "INFO"


def test_worker_config_environment_and_cli_overrides() -> None:
    env = {
        **REQUIRED_ENV,
        "ASR_WORKER_ADAPTER": "moulsot",
        "ASR_WORKER_MODEL_ID": "moulsot-0.3",
        "ASR_WORKER_MODEL_PATH": "/models/moulsot",
        "ASR_WORKER_GPU_ID": "1",
        "ASR_WORKER_GPU_MEMORY_UTILIZATION": "0.2",
        "ASR_WORKER_BATCH_SIZE": "3",
        "ASR_WORKER_HOST": "127.0.0.1",
        "ASR_WORKER_PORT": "9102",
        "ASR_WORKER_ID": "worker-env",
        "ASR_WORKER_LOG_LEVEL": "debug",
    }

    config = parse_worker_config(
        [
            "--gpu-id",
            "0",
            "--gpu-memory-utilization",
            "0.35",
            "--batch-size",
            "2",
            "--token",
            "cli-token",
            "--worker-id",
            "worker-cli",
        ],
        env,
    )

    assert config.adapter == "moulsot"
    assert config.model_id == "moulsot-0.3"
    assert config.model_path == Path("/models/moulsot")
    assert config.internal_token == "cli-token"
    assert config.gpu_id == 0
    assert config.gpu_memory_utilization == 0.35
    assert config.batch_size == 2
    assert config.host == "127.0.0.1"
    assert config.port == 9102
    assert config.worker_id == "worker-cli"
    assert config.log_level == "DEBUG"


@pytest.mark.parametrize(
    "missing",
    [
        "ASR_WORKER_MODEL_ID",
        "ASR_WORKER_MODEL_PATH",
        "ASR_WORKER_ADAPTER",
        "ASR_WORKER_INTERNAL_TOKEN",
    ],
)
def test_worker_config_requires_model_identity_adapter_and_token(missing: str) -> None:
    env = dict(REQUIRED_ENV)
    env.pop(missing)

    with pytest.raises(WorkerConfigError, match=missing):
        parse_worker_config([], env)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ASR_WORKER_ADAPTER", "voxtral-vllm"),
        ("ASR_WORKER_MODEL_PATH", "relative/snapshot"),
        ("ASR_WORKER_GPU_ID", "-1"),
        ("ASR_WORKER_GPU_MEMORY_UTILIZATION", "0"),
        ("ASR_WORKER_GPU_MEMORY_UTILIZATION", "1.1"),
        ("ASR_WORKER_BATCH_SIZE", "0"),
        ("ASR_WORKER_BATCH_SIZE", "129"),
        ("ASR_WORKER_PORT", "70000"),
        ("ASR_WORKER_LOG_LEVEL", "noisy"),
        ("ASR_WORKER_INTERNAL_TOKEN", "   "),
    ],
)
def test_worker_config_rejects_invalid_values(key: str, value: str) -> None:
    env = {**REQUIRED_ENV, key: value}

    with pytest.raises(WorkerConfigError, match=key.removeprefix("ASR_WORKER_")):
        parse_worker_config([], env)


def test_direct_worker_config_validation_matches_parser() -> None:
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        WorkerConfig(
            model_id="m",
            model_path=Path("/models/m"),
            adapter="fihria",
            internal_token="token",
            gpu_memory_utilization=0.0,
        )
