from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from asr_gateway.manifest import ADAPTERS
from asr_supervisor.config import DEFAULT_ADAPTER_IMAGES, ConfigError, load_supervisor_config
from tests.supervisor_support import (
    fake_model_spec,
    write_model_manifest,
    write_supervisor_files,
)
from tests.support import write_secrets_file


def test_supervisor_defaults_match_the_contract(tmp_path: Path) -> None:
    model_path = tmp_path / "models" / "fake-echo"
    model_path.mkdir(parents=True)
    manifest = tmp_path / "models.toml"
    write_model_manifest(manifest, [fake_model_spec(tmp_path)])
    state = tmp_path / "state"
    state.mkdir()
    config_path = tmp_path / "supervisor.toml"
    config_path.write_text(
        "[manifest]\n"
        f'path = "{manifest}"\n'
        "\n[state]\n"
        f'directory = "{state}"\n',
        encoding="utf-8",
    )
    secrets = tmp_path / "secrets.toml"
    write_secrets_file(secrets, keys=[{"label": "tests", "key": "sk-test-key"}])

    config = load_supervisor_config(config_path, secrets)

    assert config.settings.server.host == "0.0.0.0"
    assert config.settings.server.port == 9100
    assert config.settings.docker.socket_path == Path("/var/run/docker.sock")
    assert config.settings.docker.network == "asr_internal"
    assert config.settings.docker.stack_id == "stt-server"
    assert config.settings.docker.worker_port == 9002
    assert config.settings.docker.worker_host == "0.0.0.0"
    assert config.settings.docker.startup_timeout_seconds == 300.0
    assert config.settings.docker.health_poll_interval_seconds == 0.5
    assert config.settings.docker.idle_check_interval_seconds == 5.0
    assert config.settings.docker.stop_timeout_seconds == 10.0
    assert config.settings.docker.images == DEFAULT_ADAPTER_IMAGES
    assert set(config.settings.docker.images) == set(ADAPTERS)
    assert all(":latest" not in image for image in config.settings.docker.images.values())
    assert config.internal_token == "test-internal-token"
    assert [entry.id for entry in config.manifest.models] == ["fake-echo"]


def test_startup_timeout_is_configurable_and_accepts_spec_alias(tmp_path: Path) -> None:
    files = write_supervisor_files(tmp_path)
    files.config.write_text(
        files.config.read_text(encoding="utf-8").replace(
            "startup_timeout_seconds = 2.0",
            "worker_startup_timeout_seconds = 17.5",
        ),
        encoding="utf-8",
    )

    config = files.load()

    assert config.settings.docker.startup_timeout_seconds == 17.5


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            'fake = "asr/worker-fake:0.1.0"',
            'fake = "asr/worker-fake:latest"',
            "pinned",
        ),
        (
            'fake = "asr/worker-fake:0.1.0"',
            'fake = "asr/worker-fake"',
            "tag or digest",
        ),
        (
            'fake = "asr/worker-fake:0.1.0"',
            'bogus = "asr/worker-bogus:1.0.0"',
            "unknown image allowlist adapter",
        ),
        (
            'fake = "asr/worker-fake:0.1.0"',
            'fake = ""',
            "must not be empty",
        ),
        (
            'fake = "asr/worker-fake:0.1.0"',
            'fihria = "asr/worker-qwen-hf:0.1.0"',
            "no image in the supervisor",
        ),
    ],
)
def test_image_allowlist_rejects_unsafe_or_incomplete_mappings(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    files = write_supervisor_files(tmp_path)
    files.config.write_text(
        files.config.read_text(encoding="utf-8").replace(old, new),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match=message):
        files.load()


def test_disabled_models_do_not_require_an_allowlisted_image(tmp_path: Path) -> None:
    models = [
        fake_model_spec(tmp_path, "fake-echo"),
        fake_model_spec(tmp_path, "disabled-moulsot", enabled=False, adapter="moulsot"),
    ]
    files = write_supervisor_files(tmp_path, models=models)

    config = files.load()

    assert [entry.id for entry in config.manifest.models] == [
        "fake-echo",
        "disabled-moulsot",
    ]
    assert config.settings.image_for_adapter("moulsot") is None


def test_unknown_configuration_field_fails_at_startup(tmp_path: Path) -> None:
    files = write_supervisor_files(tmp_path)
    files.config.write_text(
        files.config.read_text(encoding="utf-8") + "\n[unexpected]\nvalue = true\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="unexpected"):
        files.load()


def test_missing_state_directory_fails_at_startup(tmp_path: Path) -> None:
    files = write_supervisor_files(tmp_path)
    files.state.rmdir()

    with pytest.raises(ConfigError, match="state directory does not exist"):
        files.load()


def test_supervisor_rejects_empty_or_missing_internal_token(tmp_path: Path) -> None:
    files = write_supervisor_files(tmp_path)
    secrets = tmp_path / "bad-secrets.toml"
    secrets.write_text('[worker]\ninternal_token = ""\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="internal_token"):
        load_supervisor_config(files.config, secrets)

    secrets.write_text("[other]\nvalue = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="worker"):
        load_supervisor_config(files.config, secrets)


def test_example_supervisor_config_is_valid_and_pins_all_images() -> None:
    root = Path(__file__).resolve().parents[1]
    example = tomllib.loads(
        (root / "config" / "supervisor.example.toml").read_text(encoding="utf-8")
    )

    docker = example["docker"]
    assert docker["network"] == "asr_internal"
    assert docker["stack_id"] == "stt-server"
    assert docker["worker_port"] == 9002
    assert docker["startup_timeout_seconds"] == 300
    assert docker["images"] == DEFAULT_ADAPTER_IMAGES
    assert example["manifest"]["path"] == "/etc/asr/models.toml"
    assert example["state"]["directory"] == "/var/lib/asr"
