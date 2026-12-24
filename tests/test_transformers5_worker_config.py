from __future__ import annotations

from pathlib import Path

import pytest

from asr_worker_transformers5.config import (
    WorkerConfig,
    WorkerConfigError,
    parse_worker_config,
)
from asr_worker_transformers5.parsing import ManifestAdapterOptions

REQUIRED_ENV = {
    "ASR_WORKER_MODEL_ID": "voxtral-realtime-4b",
    "ASR_WORKER_MODEL_PATH": "/models/voxtral-realtime-4b",
    "ASR_WORKER_ADAPTER": "voxtral-realtime",
    "ASR_WORKER_INTERNAL_TOKEN": "internal-token",
}


def test_worker_config_reads_environment_with_documented_defaults() -> None:
    config = parse_worker_config([], REQUIRED_ENV)

    assert config.model_id == "voxtral-realtime-4b"
    assert config.model_path == Path("/models/voxtral-realtime-4b")
    assert config.adapter == "voxtral-realtime"
    assert config.internal_token == "internal-token"
    assert config.gpu_id == 0
    assert config.gpu_memory_utilization == 0.9
    assert config.batch_size == 8
    assert config.chunk_max_seconds == 30.0
    assert config.adapter_options == ManifestAdapterOptions()
    assert config.host == "0.0.0.0"
    assert config.port == 9002
    assert config.worker_id == "worker-transformers5"
    assert config.log_level == "INFO"


def test_worker_config_environment_and_cli_overrides() -> None:
    env = {
        **REQUIRED_ENV,
        "ASR_WORKER_MODEL_ID": "env-model",
        "ASR_WORKER_MODEL_PATH": "/models/env-model",
        "ASR_WORKER_INTERNAL_TOKEN": "env-token",
        "ASR_WORKER_GPU_ID": "1",
        "ASR_WORKER_GPU_MEMORY_UTILIZATION": "0.55",
        "ASR_WORKER_BATCH_SIZE": "4",
        "ASR_WORKER_CHUNK_MAX_SECONDS": "45",
        "ASR_WORKER_ADAPTER_OPTIONS": '{"max_new_tokens": 256}',
        "ASR_WORKER_HOST": "127.0.0.1",
        "ASR_WORKER_PORT": "9102",
        "ASR_WORKER_ID": "worker-env",
        "ASR_WORKER_LOG_LEVEL": "debug",
    }

    from_env = parse_worker_config([], env)
    assert from_env.model_id == "env-model"
    assert from_env.model_path == Path("/models/env-model")
    assert from_env.internal_token == "env-token"
    assert from_env.gpu_id == 1
    assert from_env.gpu_memory_utilization == 0.55
    assert from_env.batch_size == 4
    assert from_env.chunk_max_seconds == 45.0
    assert from_env.adapter_options.max_new_tokens == 256
    assert from_env.host == "127.0.0.1"
    assert from_env.port == 9102
    assert from_env.worker_id == "worker-env"
    assert from_env.log_level == "DEBUG"

    from_cli = parse_worker_config(
        [
            "--model-id",
            "cli-model",
            "--model-path",
            "/models/cli-model",
            "--adapter",
            "hf-generic",
            "--token",
            "cli-token",
            "--gpu-id",
            "3",
            "--gpu-memory-utilization",
            "0.25",
            "--batch-size",
            "2",
            "--chunk-max-seconds",
            "60",
            "--adapter-options",
            '{"batch_size": 5, "dtype": "float16", "language_mode": "none"}',
            "--host",
            "0.0.0.0",
            "--port",
            "9202",
            "--worker-id",
            "worker-cli",
            "--log-level",
            "warn",
        ],
        env,
    )
    assert from_cli.model_id == "cli-model"
    assert from_cli.model_path == Path("/models/cli-model")
    assert from_cli.adapter == "hf-generic"
    assert from_cli.internal_token == "cli-token"
    assert from_cli.gpu_id == 3
    assert from_cli.gpu_memory_utilization == 0.25
    assert from_cli.batch_size == 2
    assert from_cli.chunk_max_seconds == 60.0
    assert from_cli.adapter_options == ManifestAdapterOptions(
        batch_size=5,
        dtype="float16",
        language_mode="none",
    )
    assert from_cli.host == "0.0.0.0"
    assert from_cli.port == 9202
    assert from_cli.worker_id == "worker-cli"
    assert from_cli.log_level == "WARNING"


def test_manifest_adapter_batch_size_supplies_default_batch_size() -> None:
    env = {
        **REQUIRED_ENV,
        "ASR_WORKER_ADAPTER_OPTIONS": '{"batch_size": 4}',
    }
    config = parse_worker_config([], env)
    assert config.batch_size == 4
    assert config.adapter_options.batch_size == 4

    overridden = parse_worker_config(
        ["--batch-size", "6"],
        {**env, "ASR_WORKER_BATCH_SIZE": "3"},
    )
    assert overridden.batch_size == 6


def test_blank_adapter_options_json_means_empty_options() -> None:
    config = parse_worker_config(
        [], {**REQUIRED_ENV, "ASR_WORKER_ADAPTER_OPTIONS": "   "}
    )

    assert config.adapter_options == ManifestAdapterOptions()
    assert config.batch_size == 8


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("{not json", "expected a JSON object"),
        ("[]", "expected a JSON object"),
        ('"text"', "expected a JSON object"),
        ('{"unknown": 1}', "Unsupported adapter option"),
        ('{"dtype": "float16"}', "Unsupported adapter option"),
        ('{"batch_size": 0}', "batch_size"),
    ],
)
def test_invalid_voxtral_adapter_options_are_rejected(
    raw: str, match: str
) -> None:
    env = {**REQUIRED_ENV, "ASR_WORKER_ADAPTER_OPTIONS": raw}

    with pytest.raises(WorkerConfigError, match=match) as excinfo:
        parse_worker_config([], env)

    assert "ASR_WORKER_ADAPTER_OPTIONS" in str(excinfo.value)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ('{"dtype": "int8"}', "dtype"),
        ('{"model_task": "streaming"}', "model_task"),
        ('{"processor_sampling_rate": 8000}', "processor_sampling_rate"),
        ('{"language_mode": "auto"}', "language_mode"),
        ('{"default_language": "ar", "language_mode": "none"}', "default_language"),
        ('{"supported_languages": ["en"], "default_language": "ar"}', "supported_languages"),
        ('{"trust_local_code": "true"}', "trust_local_code"),
    ],
)
def test_invalid_hf_generic_adapter_options_are_rejected(
    raw: str, match: str
) -> None:
    env = {
        **REQUIRED_ENV,
        "ASR_WORKER_ADAPTER": "hf-generic",
        "ASR_WORKER_ADAPTER_OPTIONS": raw,
    }

    with pytest.raises(WorkerConfigError, match=match):
        parse_worker_config([], env)


def test_cli_adapter_options_override_environment() -> None:
    config = parse_worker_config(
        [
            "--adapter-options",
            '{"model_task": "seq2seq", "dtype": "float32"}',
        ],
        {
            **REQUIRED_ENV,
            "ASR_WORKER_ADAPTER": "hf-generic",
            "ASR_WORKER_ADAPTER_OPTIONS": '{"model_task": "ctc"}',
        },
    )

    assert config.adapter_options.model_task == "seq2seq"
    assert config.adapter_options.dtype == "float32"


@pytest.mark.parametrize(
    "missing",
    [
        "ASR_WORKER_MODEL_ID",
        "ASR_WORKER_MODEL_PATH",
        "ASR_WORKER_ADAPTER",
        "ASR_WORKER_INTERNAL_TOKEN",
    ],
)
def test_worker_config_requires_model_identity_adapter_and_token(
    missing: str,
) -> None:
    env = dict(REQUIRED_ENV)
    env.pop(missing)

    with pytest.raises(WorkerConfigError, match=missing):
        parse_worker_config([], env)


def test_required_env_blank_value_is_missing() -> None:
    with pytest.raises(WorkerConfigError, match="ASR_WORKER_INTERNAL_TOKEN"):
        parse_worker_config(
            [], {**REQUIRED_ENV, "ASR_WORKER_INTERNAL_TOKEN": "   "}
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ASR_WORKER_ADAPTER", "voxtral-vllm"),
        ("ASR_WORKER_MODEL_PATH", "relative/snapshot"),
        ("ASR_WORKER_GPU_ID", "-1"),
        ("ASR_WORKER_GPU_ID", "abc"),
        ("ASR_WORKER_GPU_MEMORY_UTILIZATION", "0"),
        ("ASR_WORKER_GPU_MEMORY_UTILIZATION", "1.1"),
        ("ASR_WORKER_GPU_MEMORY_UTILIZATION", "nan"),
        ("ASR_WORKER_BATCH_SIZE", "0"),
        ("ASR_WORKER_BATCH_SIZE", "129"),
        ("ASR_WORKER_CHUNK_MAX_SECONDS", "0"),
        ("ASR_WORKER_CHUNK_MAX_SECONDS", "nan"),
        ("ASR_WORKER_PORT", "0"),
        ("ASR_WORKER_PORT", "70000"),
        ("ASR_WORKER_LOG_LEVEL", "noisy"),
        ("ASR_WORKER_ID", "   "),
    ],
)
def test_worker_config_rejects_invalid_values(key: str, value: str) -> None:
    env = {**REQUIRED_ENV, key: value}

    with pytest.raises(WorkerConfigError, match=key.removeprefix("ASR_WORKER_")):
        parse_worker_config([], env)


def test_cli_numeric_parse_errors_report_cli_flag() -> None:
    with pytest.raises(WorkerConfigError, match="--port"):
        parse_worker_config(["--port", "not-a-port"], REQUIRED_ENV)

    with pytest.raises(
        WorkerConfigError, match="--gpu-memory-utilization"
    ):
        parse_worker_config(
            ["--gpu-memory-utilization", "not-a-number"], REQUIRED_ENV
        )

    with pytest.raises(WorkerConfigError, match="--port"):
        parse_worker_config(["--port", "70000"], REQUIRED_ENV)


def test_cli_adapter_options_errors_report_cli_flag() -> None:
    with pytest.raises(WorkerConfigError, match="--adapter-options"):
        parse_worker_config(["--adapter-options", "{broken"], REQUIRED_ENV)

    with pytest.raises(WorkerConfigError, match="--adapter-options"):
        parse_worker_config(
            ["--adapter-options", '{"unknown": 1}'], REQUIRED_ENV
        )


def test_direct_worker_config_validation_matches_parser() -> None:
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        WorkerConfig(
            model_id="m",
            model_path=Path("/models/m"),
            adapter="voxtral-realtime",
            internal_token="token",
            gpu_memory_utilization=0.0,
        )

    with pytest.raises(ValueError, match="adapter"):
        WorkerConfig(
            model_id="m",
            model_path=Path("/models/m"),
            adapter="mystery",
            internal_token="token",
        )

    with pytest.raises(ValueError, match="model_path"):
        WorkerConfig(
            model_id="m",
            model_path=Path("relative"),
            adapter="voxtral-realtime",
            internal_token="token",
        )
