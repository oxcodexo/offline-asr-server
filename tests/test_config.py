from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr_gateway.config import ConfigError, LimitSettings, load_settings
from tests.support import API_KEY, write_gateway_files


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
    assert limits.max_upload_bytes == 200 * 1024 * 1024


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
        f"worker_url = {json.dumps('http://127.0.0.1:9001')}\n",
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
