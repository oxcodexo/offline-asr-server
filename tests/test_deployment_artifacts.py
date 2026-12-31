from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]


def load_compose() -> dict[str, Any]:
    data = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def service_volumes(service: dict[str, Any]) -> list[str]:
    volumes = service.get("volumes", [])
    assert isinstance(volumes, list)
    return [str(volume) for volume in volumes]


def test_compose_runs_only_gateway_and_supervisor_with_restart_healthchecks() -> None:
    compose = load_compose()
    services = compose["services"]
    assert set(services) == {"gateway", "supervisor"}
    for name, service in services.items():
        assert service["restart"] == "unless-stopped", name
        healthcheck = service["healthcheck"]
        assert healthcheck["test"], name
        joined = " ".join(str(part) for part in healthcheck["test"])
        assert "/healthz" in joined or "/readyz" in joined, name

    assert compose["networks"]["asr_internal"]["name"] == "asr_internal"
    assert compose["networks"]["asr_internal"]["internal"] is True
    assert compose["networks"]["asr_edge"]["name"] == "asr_edge"
    assert compose["networks"]["asr_edge"].get("internal") is not True
    assert services["supervisor"]["networks"] == ["asr_internal"]
    assert services["gateway"]["networks"] == ["asr_internal", "asr_edge"]


def test_compose_publishes_only_gateway_public_and_localhost_ops_ports() -> None:
    services = load_compose()["services"]
    gateway = services["gateway"]
    supervisor = services["supervisor"]

    assert gateway["ports"] == ["8080:8080", "127.0.0.1:9090:9090"]
    assert "ports" not in supervisor
    assert "expose" not in supervisor


def test_compose_mounts_secrets_models_and_state_with_correct_access() -> None:
    services = load_compose()["services"]
    gateway_volumes = service_volumes(services["gateway"])
    supervisor_volumes = service_volumes(services["supervisor"])

    assert "/var/run/docker.sock:/var/run/docker.sock" in supervisor_volumes
    assert all("/var/run/docker.sock" not in volume for volume in gateway_volumes)

    # Secrets are read-only bind mounts, never baked into images.
    assert "./config/secrets.toml:/run/secrets/asr-secrets.toml:ro" in gateway_volumes
    assert "./config/secrets.toml:/run/secrets/asr-secrets.toml:ro" in supervisor_volumes
    for volume in gateway_volumes + supervisor_volumes:
        if "secrets.toml" in volume:
            assert volume.endswith(":ro"), volume

    # Shared state is read-write in gateway and read-only in supervisor; workers
    # receive the same host path read-only through the supervisor container spec.
    assert "/var/lib/asr:/var/lib/asr" in gateway_volumes
    assert "/var/lib/asr:/var/lib/asr:ro" in supervisor_volumes
    assert "/models:/models:ro" in gateway_volumes
    assert "/models:/models:ro" in supervisor_volumes

    assert "./config/gateway.toml:/etc/asr/gateway.toml:ro" in gateway_volumes
    assert "./config/supervisor.toml:/etc/asr/supervisor.toml:ro" in supervisor_volumes
    assert "./config/models.toml:/etc/asr/models.toml:ro" in gateway_volumes
    assert "./config/models.toml:/etc/asr/models.toml:ro" in supervisor_volumes


def test_dockerfiles_do_not_bake_config_or_secrets_and_pin_runtime() -> None:
    gateway = (ROOT / "docker" / "gateway.Dockerfile").read_text(encoding="utf-8")
    supervisor = (ROOT / "docker" / "supervisor.Dockerfile").read_text(encoding="utf-8")

    for dockerfile in (gateway, supervisor):
        assert "FROM python:3.12" in dockerfile
        for line in dockerfile.splitlines():
            stripped = line.strip()
            if stripped.startswith(("COPY ", "ADD ")):
                assert "secrets" not in stripped
                assert "config/" not in stripped
                assert "/models" not in stripped

    assert "ffmpeg" in gateway
    assert "onnxruntime==" in gateway
    assert "USER gateway" in gateway
    assert "docker.sock" not in gateway
    assert "asr-supervisor" in supervisor
    assert "docker.sock" not in supervisor
    assert "secrets.toml" not in supervisor.split("CMD", 1)[0]


def test_example_gateway_config_has_ops_and_supervisor_settings() -> None:
    raw = tomllib.loads(
        (ROOT / "config" / "gateway.example.toml").read_text(encoding="utf-8")
    )
    assert raw["ops"]["host"] == "127.0.0.1"
    assert raw["ops"]["port"] == 9090
    assert raw["supervisor"]["base_url"] == "http://supervisor:9100"
    assert raw["supervisor"]["request_timeout_seconds"] == 310


def test_docker_host_verification_script_help_runs_without_docker() -> None:
    script = ROOT / "scripts" / "verify_docker_stack.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    for option in ("--gateway-url", "--model", "--audio", "--idle-timeout"):
        assert option in result.stdout
