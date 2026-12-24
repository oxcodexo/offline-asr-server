from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr_worker_vllm.config import WorkerConfig, WorkerConfigError, parse_worker_config

REQUIRED_ENV = {
    "ASR_WORKER_MODEL_ID": "voxtral-mini-3b",
    "ASR_WORKER_MODEL_PATH": "/models/voxtral-mini-3b",
    "ASR_WORKER_ADAPTER": "voxtral-vllm",
    "ASR_WORKER_INTERNAL_TOKEN": "internal-token",
}


def test_worker_config_reads_environment_with_documented_defaults() -> None:
    config = parse_worker_config([], REQUIRED_ENV)

    assert config.model_id == "voxtral-mini-3b"
    assert config.model_path == Path("/models/voxtral-mini-3b")
    assert config.adapter == "voxtral-vllm"
    assert config.internal_token == "internal-token"
    assert config.gpu_id == 0
    assert config.gpu_memory_utilization == 0.9
    assert config.tensor_parallel_size == 1
    assert config.batch_size == 8
    assert config.max_model_len is None
    assert config.chunk_max_seconds == 30.0
    assert config.host == "0.0.0.0"
    assert config.port == 9002
    assert config.vllm_port == 8000
    assert config.vllm_base_url == "http://127.0.0.1:8000"
    assert config.vllm_startup_timeout_seconds == 300.0
    assert config.vllm_request_timeout_seconds == 300.0
    assert config.worker_id == "worker-vllm"
    assert config.log_level == "INFO"


def test_worker_config_environment_and_cli_overrides() -> None:
    env = {
        **REQUIRED_ENV,
        "ASR_WORKER_MODEL_ID": "env-model",
        "ASR_WORKER_MODEL_PATH": "/models/env-model",
        "ASR_WORKER_INTERNAL_TOKEN": "env-token",
        "ASR_WORKER_GPU_ID": "1",
        "ASR_WORKER_GPU_MEMORY_UTILIZATION": "0.55",
        "ASR_WORKER_TENSOR_PARALLEL_SIZE": "2",
        "ASR_WORKER_BATCH_SIZE": "4",
        "ASR_WORKER_MAX_MODEL_LEN": "16384",
        "ASR_WORKER_CHUNK_MAX_SECONDS": "45",
        "ASR_WORKER_HOST": "127.0.0.1",
        "ASR_WORKER_PORT": "9102",
        "ASR_VLLM_PORT": "8100",
        "ASR_VLLM_STARTUP_TIMEOUT_SECONDS": "120",
        "ASR_VLLM_REQUEST_TIMEOUT_SECONDS": "90",
        "ASR_WORKER_ID": "worker-env",
        "ASR_WORKER_LOG_LEVEL": "debug",
    }

    from_env = parse_worker_config([], env)
    assert from_env.model_id == "env-model"
    assert from_env.model_path == Path("/models/env-model")
    assert from_env.internal_token == "env-token"
    assert from_env.gpu_id == 1
    assert from_env.gpu_memory_utilization == 0.55
    assert from_env.tensor_parallel_size == 2
    assert from_env.batch_size == 4
    assert from_env.max_model_len == 16384
    assert from_env.chunk_max_seconds == 45.0
    assert from_env.host == "127.0.0.1"
    assert from_env.port == 9102
    assert from_env.vllm_port == 8100
    assert from_env.vllm_base_url == "http://127.0.0.1:8100"
    assert from_env.vllm_startup_timeout_seconds == 120.0
    assert from_env.vllm_request_timeout_seconds == 90.0
    assert from_env.worker_id == "worker-env"
    assert from_env.log_level == "DEBUG"

    from_cli = parse_worker_config(
        [
            "--model-id",
            "cli-model",
            "--model-path",
            "/models/cli-model",
            "--adapter",
            "voxtral-vllm",
            "--token",
            "cli-token",
            "--gpu-id",
            "3",
            "--gpu-memory-utilization",
            "0.25",
            "--tensor-parallel-size",
            "4",
            "--batch-size",
            "2",
            "--max-model-len",
            "8192",
            "--chunk-max-seconds",
            "60",
            "--host",
            "0.0.0.0",
            "--port",
            "9202",
            "--vllm-port",
            "8200",
            "--vllm-startup-timeout",
            "240",
            "--vllm-request-timeout",
            "45",
            "--worker-id",
            "worker-cli",
            "--log-level",
            "warn",
        ],
        env,
    )
    assert from_cli.model_id == "cli-model"
    assert from_cli.model_path == Path("/models/cli-model")
    assert from_cli.internal_token == "cli-token"
    assert from_cli.gpu_id == 3
    assert from_cli.gpu_memory_utilization == 0.25
    assert from_cli.tensor_parallel_size == 4
    assert from_cli.batch_size == 2
    assert from_cli.max_model_len == 8192
    assert from_cli.chunk_max_seconds == 60.0
    assert from_cli.host == "0.0.0.0"
    assert from_cli.port == 9202
    assert from_cli.vllm_port == 8200
    assert from_cli.vllm_startup_timeout_seconds == 240.0
    assert from_cli.vllm_request_timeout_seconds == 45.0
    assert from_cli.worker_id == "worker-cli"
    assert from_cli.log_level == "WARNING"


def test_manifest_adapter_options_supply_max_model_len_and_batch_defaults() -> None:
    config = parse_worker_config(
        [],
        {
            **REQUIRED_ENV,
            "ASR_WORKER_ADAPTER_OPTIONS": json.dumps(
                {"batch_size": 3, "max_model_len": 24576}
            ),
        },
    )

    assert config.batch_size == 3
    assert config.max_model_len == 24576


def test_explicit_max_model_len_and_batch_size_override_manifest_options() -> None:
    env = {
        **REQUIRED_ENV,
        "ASR_WORKER_ADAPTER_OPTIONS": json.dumps(
            {"batch_size": 3, "max_model_len": 24576}
        ),
        "ASR_WORKER_MAX_MODEL_LEN": "12000",
        "ASR_WORKER_BATCH_SIZE": "5",
    }
    config = parse_worker_config([], env)

    assert config.batch_size == 5
    assert config.max_model_len == 12000

    from_cli = parse_worker_config(
        ["--max-model-len", "9000", "--batch-size", "6"], env
    )
    assert from_cli.batch_size == 6
    assert from_cli.max_model_len == 9000


def test_cli_adapter_options_json_overrides_environment_manifest_options() -> None:
    config = parse_worker_config(
        ["--adapter-options", json.dumps({"batch_size": 7})],
        {
            **REQUIRED_ENV,
            "ASR_WORKER_ADAPTER_OPTIONS": json.dumps(
                {"batch_size": 3, "max_model_len": 24576}
            ),
        },
    )

    assert config.batch_size == 7
    assert config.max_model_len is None


@pytest.mark.parametrize(
    "missing",
    [
        "ASR_WORKER_MODEL_ID",
        "ASR_WORKER_MODEL_PATH",
        "ASR_WORKER_ADAPTER",
        "ASR_WORKER_INTERNAL_TOKEN",
    ],
)
def test_missing_required_environment_fails_clearly(missing: str) -> None:
    env = {key: value for key, value in REQUIRED_ENV.items() if key != missing}

    with pytest.raises(WorkerConfigError, match=missing):
        parse_worker_config([], env)


@pytest.mark.parametrize(
    "overrides",
    [
        {"ASR_WORKER_MODEL_ID": "  "},
        {"ASR_WORKER_MODEL_PATH": "relative/path"},
        {"ASR_WORKER_ADAPTER": "fihria"},
        {"ASR_WORKER_INTERNAL_TOKEN": " "},
        {"ASR_WORKER_GPU_ID": "-1"},
        {"ASR_WORKER_GPU_ID": "one"},
        {"ASR_WORKER_GPU_MEMORY_UTILIZATION": "0"},
        {"ASR_WORKER_GPU_MEMORY_UTILIZATION": "1.1"},
        {"ASR_WORKER_GPU_MEMORY_UTILIZATION": "nan"},
        {"ASR_WORKER_GPU_MEMORY_UTILIZATION": "lots"},
        {"ASR_WORKER_TENSOR_PARALLEL_SIZE": "0"},
        {"ASR_WORKER_TENSOR_PARALLEL_SIZE": "65"},
        {"ASR_WORKER_BATCH_SIZE": "0"},
        {"ASR_WORKER_BATCH_SIZE": "129"},
        {"ASR_WORKER_MAX_MODEL_LEN": "0"},
        {"ASR_WORKER_MAX_MODEL_LEN": "1048577"},
        {"ASR_WORKER_CHUNK_MAX_SECONDS": "0"},
        {"ASR_WORKER_CHUNK_MAX_SECONDS": "-5"},
        {"ASR_WORKER_HOST": " "},
        {"ASR_WORKER_PORT": "0"},
        {"ASR_WORKER_PORT": "70000"},
        {"ASR_VLLM_PORT": "0"},
        {"ASR_VLLM_PORT": "70000"},
        {"ASR_VLLM_STARTUP_TIMEOUT_SECONDS": "0"},
        {"ASR_VLLM_REQUEST_TIMEOUT_SECONDS": "0"},
        {"ASR_WORKER_LOG_LEVEL": "verbose"},
    ],
)
def test_invalid_configuration_values_are_rejected(
    overrides: dict[str, str],
) -> None:
    with pytest.raises(WorkerConfigError):
        parse_worker_config([], {**REQUIRED_ENV, **overrides})


@pytest.mark.parametrize(
    "raw_options",
    [
        "{not-json",
        "[]",
        "null",
        json.dumps({"unknown": 1}),
        json.dumps({"batch_size": 0}),
        json.dumps({"batch_size": True}),
        json.dumps({"max_model_len": "large"}),
    ],
)
def test_invalid_adapter_options_json_is_rejected(raw_options: str) -> None:
    env = {**REQUIRED_ENV, "ASR_WORKER_ADAPTER_OPTIONS": raw_options}

    with pytest.raises(WorkerConfigError, match="ASR_WORKER_ADAPTER_OPTIONS"):
        parse_worker_config([], env)


def test_blank_adapter_options_are_treated_as_empty() -> None:
    config = parse_worker_config(
        ["--adapter-options", "  "],
        {**REQUIRED_ENV, "ASR_WORKER_ADAPTER_OPTIONS": ""},
    )

    assert config.batch_size == 8
    assert config.max_model_len is None


def test_worker_config_direct_validation_rejects_unknown_adapter() -> None:
    with pytest.raises(ValueError, match="voxtral-vllm"):
        WorkerConfig(
            model_id="voxtral-mini-3b",
            model_path=Path("/models/voxtral-mini-3b"),
            adapter="other",
            internal_token="token",
        )
