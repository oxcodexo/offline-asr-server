from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from asr_gateway.config import (
    ConfigError,
    LimitSettings,
    StreamingSettings,
    load_settings,
)
from tests.support import API_KEY, write_gateway_files, write_secrets_file


def test_loads_file_configuration_and_authenticates_keys(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")

    settings = load_settings(files.config, files.secrets)

    assert settings.state_directory == files.state
    assert [model.id for model in settings.manifest.models] == ["fake-echo"]
    principal = settings.authenticate(API_KEY)
    assert principal is not None
    assert principal.label == "tests"
    assert settings.authenticate("wrong-key") is None
    assert settings.internal_token == "test-internal-token"


def test_limit_defaults_match_the_spec() -> None:
    limits = LimitSettings()

    assert limits.sync_max_duration_seconds == 120.0
    assert limits.sync_max_wait_seconds == 300.0
    assert limits.max_upload_bytes == 200 * 1024 * 1024
    assert limits.max_duration_seconds == 2 * 60 * 60
    assert limits.max_base64_bytes == 10 * 1024 * 1024


def test_streaming_defaults_match_the_spec(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")

    settings = load_settings(files.config, files.secrets)

    defaults = StreamingSettings()
    assert defaults.max_frame_bytes == 64 * 1024
    assert defaults.max_message_bytes == 16 * 1024
    assert defaults.max_session_duration_seconds == 300.0
    assert defaults.max_concurrent_sessions == 16
    assert defaults.max_utterance_seconds == 30.0
    assert defaults.max_pending_utterances == 2
    assert defaults.outgoing_queue_size == 32
    assert defaults.max_buffered_bytes == 32 * 1024 * 1024
    assert settings.gateway.streaming == defaults


def test_streaming_settings_are_configurable(tmp_path: Path) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url="http://127.0.0.1:9001",
        streaming={
            "max_frame_bytes": 4096,
            "max_message_bytes": 2048,
            "max_session_duration_seconds": 60.0,
            "max_concurrent_sessions": 4,
            "max_utterance_seconds": 12.5,
            "max_pending_utterances": 5,
            "outgoing_queue_size": 8,
            "max_buffered_bytes": 1048576,
        },
    )

    settings = load_settings(files.config, files.secrets)

    streaming = settings.gateway.streaming
    assert streaming.max_frame_bytes == 4096
    assert streaming.max_message_bytes == 2048
    assert streaming.max_session_duration_seconds == 60.0
    assert streaming.max_concurrent_sessions == 4
    assert streaming.max_utterance_seconds == 12.5
    assert streaming.max_pending_utterances == 5
    assert streaming.outgoing_queue_size == 8
    assert streaming.max_buffered_bytes == 1048576


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_frame_bytes": 0},
        {"max_message_bytes": 0},
        {"max_session_duration_seconds": 0.0},
        {"max_concurrent_sessions": 0},
        {"max_utterance_seconds": 0.0},
        {"max_pending_utterances": 0},
        {"outgoing_queue_size": 0},
        {"max_buffered_bytes": 0},
    ],
)
def test_invalid_streaming_limits_fail_at_startup(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    key = next(iter(overrides))
    files = write_gateway_files(
        tmp_path,
        worker_url="http://127.0.0.1:9001",
        streaming=overrides,
    )
    with pytest.raises(ConfigError, match=key):
        load_settings(files.config, files.secrets)


def test_job_and_url_fetch_defaults_and_allowlist_parsing(tmp_path: Path) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url="http://127.0.0.1:9001",
        url_allowlist=[
            "HTTP://Media.Internal/",
            {"scheme": "https", "host": "TTS.Example", "port": 8443},
            {"scheme": "http", "host": "default-port.example"},
        ],
    )

    settings = load_settings(files.config, files.secrets)

    assert settings.gateway.jobs.retention_seconds == 7 * 24 * 60 * 60
    assert settings.gateway.jobs.cleanup_interval_seconds == 60.0
    assert settings.gateway.jobs.max_queued_jobs_per_model == 100
    assert settings.gateway.url_fetch.timeout_seconds == 30.0
    assert settings.gateway.url_fetch.max_redirects == 0
    entries = settings.gateway.url_fetch.allowlist
    assert [
        (entry.scheme, entry.host, entry.port) for entry in entries
    ] == [
        ("http", "media.internal", 80),
        ("https", "tts.example", 8443),
        ("http", "default-port.example", 80),
    ]


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("", "must not be empty"),
        ("ftp://media.internal", "must use an http or https scheme"),
        ("http://user:pass@media.internal", "must not include credentials"),
        ("http://media.internal/path", "must be an origin"),
        ("http://media.internal/?q=1", "must be an origin"),
        ({"scheme": "http"}, "requires scheme and host"),
        ({"scheme": "http", "host": "media.internal", "path": "/x"}, "unknown field"),
    ],
)
def test_invalid_url_allowlist_entries_fail_at_startup(
    tmp_path: Path,
    entry: str | dict[str, Any],
    message: str,
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url="http://127.0.0.1:9001",
        url_allowlist=[entry],
    )
    with pytest.raises(ConfigError, match=message):
        load_settings(files.config, files.secrets)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"retention_seconds": 0.0}, "retention_seconds"),
        ({"cleanup_interval_seconds": 0.0}, "cleanup_interval_seconds"),
        ({"max_queued_jobs_per_model": 0}, "max_queued_jobs_per_model"),
        ({"sync_max_wait_seconds": 0.0}, "sync_max_wait_seconds"),
        ({"url_timeout_seconds": 0.0}, "timeout_seconds"),
        ({"url_max_redirects": -1}, "max_redirects"),
        ({"max_duration_seconds": 0.0}, "max_duration_seconds"),
        ({"max_base64_bytes": 0}, "max_base64_bytes"),
    ],
)
def test_invalid_job_url_fetch_and_audio_limits_fail_at_startup(
    tmp_path: Path,
    overrides: dict[str, Any],
    message: str,
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url="http://127.0.0.1:9001",
        **overrides,
    )
    with pytest.raises(ConfigError, match=message):
        load_settings(files.config, files.secrets)


def test_vad_defaults_match_the_bundled_model(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")

    settings = load_settings(files.config, files.secrets)

    vad = settings.gateway.vad
    assert vad.model_path is None
    assert vad.threshold == 0.5
    assert vad.min_speech_duration_ms == 250
    assert vad.min_silence_duration_ms == 100
    assert vad.speech_pad_ms == 30
    parameters = vad.parameters()
    assert parameters.threshold == 0.5
    assert parameters.min_speech_duration_ms == 250
    assert parameters.min_silence_duration_ms == 100
    assert parameters.speech_pad_ms == 30


def test_vad_settings_are_configurable(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    custom_model = tmp_path / "custom_vad.onnx"
    custom_model.write_bytes(b"placeholder")
    files.config.write_text(
        files.config.read_text(encoding="utf-8")
        + "\n[vad]\n"
        'model_path = "custom_vad.onnx"\n'
        "threshold = 0.65\n"
        "min_speech_duration_ms = 300\n"
        "min_silence_duration_ms = 150\n"
        "speech_pad_ms = 50\n",
        encoding="utf-8",
    )

    settings = load_settings(files.config, files.secrets)

    vad = settings.gateway.vad
    assert vad.model_path == custom_model.resolve()
    assert vad.threshold == 0.65
    assert vad.min_speech_duration_ms == 300
    assert vad.min_silence_duration_ms == 150
    assert vad.speech_pad_ms == 50


def test_invalid_vad_threshold_fails_at_startup(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.config.write_text(
        files.config.read_text(encoding="utf-8") + "\n[vad]\nthreshold = 1.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="threshold"):
        load_settings(files.config, files.secrets)


def test_missing_vad_model_path_fails_at_startup(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.config.write_text(
        files.config.read_text(encoding="utf-8")
        + '\n[vad]\nmodel_path = "missing_vad.onnx"\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="VAD model file does not exist"):
        load_settings(files.config, files.secrets)


def test_relative_paths_resolve_against_the_config_directory(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.config.write_text(
        "[state]\n"
        'directory = "state"\n'
        "\n[manifest]\n"
        'path = "models.toml"\n',
        encoding="utf-8",
    )

    settings = load_settings(files.config, files.secrets)

    assert settings.state_directory == (tmp_path / "state").resolve()
    assert settings.gateway.manifest.path == (tmp_path / "models.toml").resolve()


def test_unknown_configuration_field_fails_at_startup(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.config.write_text(
        files.config.read_text(encoding="utf-8") + "\n[unexpected]\nvalue = true\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="unexpected"):
        load_settings(files.config, files.secrets)


def test_enabled_model_requires_an_existing_directory(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(tmp_path / 'missing-model'))}\n"
        f"worker_url = {json.dumps('http://127.0.0.1:9001')}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="not a readable directory"):
        load_settings(files.config, files.secrets)


def test_disabled_model_does_not_require_a_path(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.manifest.write_text(
        "[[models]]\n"
        'id = "disabled-template"\n'
        "enabled = false\n"
        'adapter = "fake"\n',
        encoding="utf-8",
    )

    settings = load_settings(files.config, files.secrets)

    assert [model.id for model in settings.manifest.models] == ["disabled-template"]
    assert settings.manifest.models[0].enabled is False


def test_duplicate_model_references_fail(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.manifest.write_text(
        "[[models]]\n"
        'id = "first"\n'
        "enabled = false\n"
        'adapter = "fake"\n'
        'aliases = ["shared"]\n'
        "\n[[models]]\n"
        'id = "second"\n'
        "enabled = false\n"
        'adapter = "fake"\n'
        'aliases = ["shared"]\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="shared"):
        load_settings(files.config, files.secrets)


def test_duplicate_api_key_values_fail_without_leaking_the_secret(tmp_path: Path) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url="http://127.0.0.1:9001",
        api_keys=[("first", "sk-duplicate-secret"), ("second", "sk-duplicate-secret")],
    )

    with pytest.raises(ConfigError) as error:
        load_settings(files.config, files.secrets)

    message = str(error.value)
    assert "first" in message
    assert "second" in message
    assert "sk-duplicate-secret" not in message


def test_api_key_settings_support_allowlist_and_rate_limit(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "restricted",
                "key": "sk-restricted-secret",
                "allowed_models": ["fake-echo"],
                "rate_limit_per_minute": 30,
            }
        ],
    )

    settings = load_settings(files.config, files.secrets)

    api_key = settings.secrets.api.keys[0]
    assert api_key.allowed_models == ["fake-echo"]
    assert api_key.rate_limit_per_minute == 30
    principal = settings.authenticate("sk-restricted-secret")
    assert principal is not None
    assert principal.label == "restricted"
    assert principal.allowed_models == frozenset({"fake-echo"})
    assert principal.rate_limit_per_minute == 30


def test_api_key_settings_default_rate_limit_is_60(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")

    settings = load_settings(files.config, files.secrets)

    api_key = settings.secrets.api.keys[0]
    assert api_key.allowed_models is None
    assert api_key.rate_limit_per_minute == 60
    principal = settings.authenticate(API_KEY)
    assert principal is not None
    assert principal.allowed_models is None
    assert principal.rate_limit_per_minute == 60


def test_api_key_allowlist_accepts_model_aliases(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = false\n"
        'aliases = ["echo"]\n'
        'adapter = "fake"\n',
        encoding="utf-8",
    )
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "alias-key",
                "key": "sk-alias-secret",
                "allowed_models": ["echo"],
            }
        ],
    )

    settings = load_settings(files.config, files.secrets)

    assert settings.secrets.api.keys[0].allowed_models == ["echo"]


def test_unknown_allowed_model_fails_at_startup_without_leaking_key(
    tmp_path: Path,
) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "restricted",
                "key": "sk-should-not-leak",
                "allowed_models": ["fake-echo", "missing-model"],
            }
        ],
    )

    with pytest.raises(ConfigError) as error:
        load_settings(files.config, files.secrets)

    message = str(error.value)
    assert "restricted" in message
    assert "missing-model" in message
    assert "sk-should-not-leak" not in message


def test_invalid_rate_limit_fails_at_startup_without_leaking_key(
    tmp_path: Path,
) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "restricted",
                "key": "sk-should-not-leak",
                "rate_limit_per_minute": 0,
            }
        ],
    )

    with pytest.raises(ConfigError) as error:
        load_settings(files.config, files.secrets)

    message = str(error.value)
    assert "rate_limit_per_minute" in message
    assert "sk-should-not-leak" not in message


def test_api_key_values_do_not_appear_in_settings_repr(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")

    settings = load_settings(files.config, files.secrets)

    assert API_KEY not in repr(settings)


def test_invalid_secret_value_does_not_leak_into_the_error(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.secrets.write_text(
        "[api]\n"
        'keys = [{ label = "tests", key = ["sk-leaked-secret"] }]\n'
        "\n[worker]\n"
        'internal_token = "test-internal-token"\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as error:
        load_settings(files.config, files.secrets)

    assert "sk-leaked-secret" not in str(error.value)


def test_missing_api_keys_fail_at_startup(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.secrets.write_text(
        "[api]\n"
        "keys = []\n"
        "\n[worker]\n"
        'internal_token = "test-internal-token"\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="keys"):
        load_settings(files.config, files.secrets)


def test_malformed_secrets_file_does_not_leak_the_secret(tmp_path: Path) -> None:
    files = write_gateway_files(tmp_path, worker_url="http://127.0.0.1:9001")
    files.secrets.write_text(
        '[api]\nkeys = [{ label = "tests", key = "sk-broken-secret\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as error:
        load_settings(files.config, files.secrets)

    assert "sk-broken-secret" not in str(error.value)
