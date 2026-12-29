from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from asr_deploy.bundle import IMAGES

ROOT = Path(__file__).resolve().parents[1]

DOCKERFILES: dict[str, dict[str, Any]] = {
    "gateway": {
        "path": ROOT / "docker" / "gateway.Dockerfile",
        "lockfile": ROOT / "docker" / "lockfiles" / "gateway.txt",
        "python": "3.12",
        "user": "USER gateway",
        "health_url": "http://127.0.0.1:9090/healthz",
    },
    "supervisor": {
        "path": ROOT / "docker" / "supervisor.Dockerfile",
        "lockfile": ROOT / "docker" / "lockfiles" / "supervisor.txt",
        "python": "3.12",
        "user": None,
        "health_url": "http://127.0.0.1:9100/healthz",
    },
    "worker-qwen-hf": {
        "path": ROOT / "docker" / "worker-qwen-hf.Dockerfile",
        "lockfile": ROOT / "docker" / "lockfiles" / "worker-qwen-hf.txt",
        "python": "3.12",
        "user": "USER worker",
        "health_url": "http://127.0.0.1:9002/health",
    },
    "worker-vllm": {
        "path": ROOT / "docker" / "worker-vllm.Dockerfile",
        "lockfile": ROOT / "docker" / "lockfiles" / "worker-vllm.txt",
        "python": "3.14",
        "user": "USER vllm",
        "health_url": "http://127.0.0.1:9002/health",
    },
    "worker-transformers5": {
        "path": ROOT / "docker" / "worker-transformers5.Dockerfile",
        "lockfile": ROOT / "docker" / "lockfiles" / "worker-transformers5.txt",
        "python": "3.12",
        "user": "USER worker",
        "health_url": "http://127.0.0.1:9002/health",
    },
}

DIRECT_PIN_PATTERN = re.compile(
    r'"([A-Za-z0-9_.-]+)(?:\[[^]]+\])?==([^"]+)"'
)
LOCK_LINE_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+==[^=\s]+$")


@pytest.mark.parametrize("image_key", sorted(DOCKERFILES))
def test_production_dockerfiles_are_pinned_offline_and_healthchecked(
    image_key: str,
) -> None:
    spec = DOCKERFILES[image_key]
    dockerfile_path: Path = spec["path"]
    lockfile_path: Path = spec["lockfile"]
    text = dockerfile_path.read_text(encoding="utf-8")

    from_lines = [line for line in text.splitlines() if line.startswith("FROM ")]
    assert len(from_lines) == 1
    assert "@sha256:" in from_lines[0], from_lines[0]
    assert ":latest" not in text
    assert "# syntax=docker/dockerfile:1.7" in text

    assert (
        f"COPY docker/lockfiles/{lockfile_path.name} /tmp/constraints.txt" in text
    )
    assert "-c /tmp/constraints.txt" in text
    lockfile = lockfile_path.read_text(encoding="utf-8")
    assert "uv pip compile" in lockfile
    assert f"Python {spec['python']}" in lockfile
    lock_lines = [
        line for line in lockfile.splitlines() if line and not line.startswith("#")
    ]
    assert lock_lines
    for line in lock_lines:
        assert LOCK_LINE_PATTERN.fullmatch(line), line

    for package, version in DIRECT_PIN_PATTERN.findall(text):
        normalized = package.replace("_", "-").lower()
        assert f"{normalized}=={version}" in lockfile, (package, version)

    assert spec["health_url"] in text
    assert "HEALTHCHECK" in text
    if image_key.startswith("worker-"):
        assert "ASR_WORKER_INTERNAL_TOKEN" in text.split("HEALTHCHECK", 1)[1]
    if spec["user"] is not None:
        assert spec["user"] in text
    if image_key == "supervisor":
        # Supervisor intentionally remains root for the host Docker socket.
        assert "supervisor stays root" in text
        assert "USER " not in text

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("COPY ", "ADD ")):
            assert "secrets" not in stripped
            assert "config/" not in stripped
            assert "/models" not in stripped
            assert "*.safetensors" not in stripped
            assert "state" not in stripped

    assert "HF_HUB_OFFLINE=1" in text or image_key in {"gateway", "supervisor"}
    assert "TRANSFORMERS_OFFLINE=1" in text or image_key in {"gateway", "supervisor"}


def test_worker_images_pin_offline_runtime_versions() -> None:
    qwen = (ROOT / "docker" / "worker-qwen-hf.Dockerfile").read_text(encoding="utf-8")
    vllm = (ROOT / "docker" / "worker-vllm.Dockerfile").read_text(encoding="utf-8")
    transformers5 = (ROOT / "docker" / "worker-transformers5.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert "torch==2.9.1+cu130" in qwen
    assert "qwen-asr==0.0.6" in qwen
    assert "transformers==4.57.6" in qwen
    assert "find_spec('vllm') is None" in qwen

    assert "vllm/vllm-openai:v0.35.0@sha256:" in vllm
    assert "mistral-common[audio]==1.13.1" in vllm
    assert "HF_HUB_OFFLINE=1" in vllm
    assert "TRANSFORMERS_OFFLINE=1" in vllm

    assert "torch==2.9.1+cu130" in transformers5
    assert "transformers==5.27.1" in transformers5
    assert "mistral-common[audio]==1.13.1" in transformers5
    assert "accelerate==1.16.0" in transformers5
    assert "find_spec('vllm') is None" in transformers5


def test_dockerignore_excludes_vcs_state_secrets_and_weights() -> None:
    patterns = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required = {
        ".git",
        ".venv",
        "state",
        "state/",
        "config/gateway.toml",
        "config/supervisor.toml",
        "config/models.toml",
        "config/secrets.toml",
        "models",
        "models/",
        "snapshots/",
        "weights/",
        "*.safetensors",
        "*.gguf",
        "*.pt",
        "*.bin",
        ".env",
        "*.sqlite3",
        "*.db",
        "dist",
        "build",
        ".scratch",
        "tests",
    }
    assert required <= patterns


def load_compose(name: str) -> dict[str, object]:
    data = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_production_compose_is_image_only_and_matches_runtime_contract() -> None:
    dev = load_compose("compose.yaml")
    prod = load_compose("compose.prod.yaml")

    assert prod["name"] == dev["name"] == "stt-server"
    assert prod["networks"] == dev["networks"]
    services = prod["services"]
    assert isinstance(services, dict)
    assert set(services) == {"gateway", "supervisor"}
    dev_services = dev["services"]
    assert isinstance(dev_services, dict)

    for name in ("gateway", "supervisor"):
        service = services[name]
        assert isinstance(service, dict)
        dev_service = dev_services[name]
        assert isinstance(dev_service, dict)
        assert "build" not in service
        assert service["pull_policy"] == "never"
        assert service["image"] == dev_service["image"]
        assert service["image"] in {spec.image for spec in IMAGES}
        assert service["restart"] == "unless-stopped"
        for key in ("command", "volumes", "networks", "healthcheck", "depends_on"):
            assert service.get(key) == dev_service.get(key), (name, key)

    gateway = services["gateway"]
    supervisor = services["supervisor"]
    assert isinstance(gateway, dict)
    assert isinstance(supervisor, dict)
    assert gateway["ports"] == ["8080:8080", "127.0.0.1:9090:9090"]
    assert "ports" not in supervisor
    volumes = [str(item) for item in supervisor["volumes"]]
    assert "/var/run/docker.sock:/var/run/docker.sock" in volumes
    gateway_volumes = [str(item) for item in gateway["volumes"]]
    assert all("/var/run/docker.sock" not in item for item in gateway_volumes)
    assert all(
        item.endswith(":ro") for item in volumes + gateway_volumes if "secrets.toml" in item
    )
    assert "./config/secrets.toml:/run/secrets/asr-secrets.toml:ro" in volumes
    assert "./config/secrets.toml:/run/secrets/asr-secrets.toml:ro" in gateway_volumes
    for service in (gateway, supervisor):
        test = " ".join(str(part) for part in service["healthcheck"]["test"])
        assert "urllib.request" in test


def test_example_configs_offer_disabled_templates_and_placeholder_secrets() -> None:
    manifest = tomllib.loads(
        (ROOT / "config" / "models.example.toml").read_text(encoding="utf-8")
    )
    models = manifest["models"]
    assert len(models) == 8
    by_id = {model["id"]: model for model in models}
    assert set(by_id) == {
        "fake-echo",
        "fihria-asr-0.6b",
        "fihria-asr-1.7b",
        "moulsot-0.3",
        "voxtral-mini-3b",
        "voxtral-small-24b",
        "voxtral-realtime-4b",
        "voxtral-realtime-4b-arabic",
    }
    for model in models:
        assert model["enabled"] is False
        assert Path(model["path"]).is_absolute()

    secrets = tomllib.loads(
        (ROOT / "config" / "secrets.example.toml").read_text(encoding="utf-8")
    )
    assert secrets["api"]["keys"]
    assert all(
        "replace-me" in entry["key"] for entry in secrets["api"]["keys"]
    )
    assert "replace-me" in secrets["worker"]["internal_token"]
    assert "replace-me" in (ROOT / "config" / "secrets.example.toml").read_text(
        encoding="utf-8"
    )

    supervisor = tomllib.loads(
        (ROOT / "config" / "supervisor.example.toml").read_text(encoding="utf-8")
    )
    images = supervisor["docker"]["images"]
    assert images["fihria"] == "asr/worker-qwen-hf:0.1.0"
    assert images["moulsot"] == "asr/worker-qwen-hf:0.1.0"
    assert images["voxtral-vllm"] == "asr/worker-vllm:0.35.0"
    assert images["voxtral-realtime"] == "asr/worker-transformers5:0.1.0"
    assert images["hf-generic"] == "asr/worker-transformers5:0.1.0"
    assert images["fake"] == "asr/worker-fake:0.1.0"
    bundled_images = {spec.image for spec in IMAGES}
    for adapter, image in images.items():
        if adapter != "fake":
            assert image in bundled_images
    assert "asr/worker-fake:0.1.0" not in bundled_images


def test_deployment_docs_cover_required_operational_topics() -> None:
    docs = (ROOT / "docs" / "deployment.md").read_text(encoding="utf-8")
    required_phrases = [
        "scripts/package_stack.py",
        "stack.toml",
        "launch_stack.py",
        "asr-stack-code.tar.gz",
        "config/secrets.toml",
        "scripts/build_offline_bundle.py",
        "scripts/preflight.py",
        "scripts/load_images.py",
        "scripts/start_stack.py",
        "scripts/stop_stack.py",
        "scripts/status_stack.py",
        "scripts/logs_stack.py",
        "scripts/verify_bundle.py",
        "scripts/smoke_models.py",
        "scripts/load_test.py",
        "fixtures/audio/PROVENANCE.md",
        "ASR_API_KEY",
        "--fixture",
        "--max-p95-ms",
        "--cancel-percent",
        "scp ",
        "tar -xzf",
        "params.json",
        "tekken.json",
        "BF16 only",
        "fihria",
        "moulsot",
        "hf-generic",
        "voxtral-vllm",
        "voxtral-realtime",
        "enabled = true",
        "gpu_ids",
        "gpu_memory_utilization",
        "tensor_parallel_size",
        "allow_gpu_oversubscription",
        "secrets.toml",
        "token_urlsafe",
        "chmod 600",
        "chown 10001:10001",
        "R580",
        "CUDA 13",
        "alternate pins",
        "uv pip compile",
        "lockfile",
        "docker compose --project-directory",
        "unless-stopped",
        "retention_seconds",
        "/metrics",
        "/v1/admin",
        "--allow-operator-configs",
        "Backups",
        "Troubleshooting",
        "Release checks",
    ]
    for phrase in required_phrases:
        assert phrase in docs, phrase
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/deployment.md" in readme
    assert "compose.prod.yaml" in readme
    assert "compose.prod.yaml" in (ROOT / "docs" / "supervisor.md").read_text(
        encoding="utf-8"
    )
