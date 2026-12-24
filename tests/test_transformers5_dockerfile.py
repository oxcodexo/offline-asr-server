from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_worker_transformers5_dockerfile_pins_runtime_and_forces_offline_mode() -> None:
    dockerfile = (ROOT / "docker" / "worker-transformers5.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert "FROM python:3.12-slim-bookworm@sha256:" in dockerfile
    assert "pip==26.3.1" in dockerfile
    assert "setuptools==84.2.1" in dockerfile
    assert "wheel==0.48.0" in dockerfile
    assert "transformers==5.27.1" in dockerfile
    assert "mistral-common[audio]==1.13.1" in dockerfile
    assert "accelerate==1.16.0" in dockerfile
    assert "torch==2.9.1+cu130" in dockerfile
    assert "fastapi==0.168.4" in dockerfile
    assert "pydantic==2.14.4" in dockerfile
    assert "uvicorn[standard]==0.58.0" in dockerfile
    assert "numpy==2.3.5" in dockerfile
    for package, version in [
        ("pip", "26.3.1"),
        ("setuptools", "84.2.1"),
        ("wheel", "0.48.0"),
        ("transformers", "5.27.1"),
        ("mistral-common", "1.13.1"),
        ("accelerate", "1.16.0"),
        ("torch", "2.9.1+cu130"),
        ("fastapi", "0.168.4"),
        ("pydantic", "2.14.4"),
        ("uvicorn", "0.58.0"),
        ("numpy", "2.3.5"),
    ]:
        assert f"version({package!r}) == {version!r}" in dockerfile
    assert "VoxtralRealtimeForConditionalGeneration" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "HF_HUB_DISABLE_TELEMETRY=1" in dockerfile
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in dockerfile
    assert "HF_DATASETS_OFFLINE=1" in dockerfile
    assert "DO_NOT_TRACK=1" in dockerfile
    assert "find_spec('vllm') is None" in dockerfile
    assert "qwen-asr" not in dockerfile
    assert "vllm==" not in dockerfile
    assert "USER worker" in dockerfile
    assert "EXPOSE 9002" in dockerfile
    assert 'CMD ["asr-worker-transformers5"]' in dockerfile

    for line in dockerfile.splitlines():
        stripped = line.strip()
        if stripped.startswith(("COPY ", "ADD ")):
            assert "secrets" not in stripped
            assert "config/" not in stripped
            assert "/models" not in stripped


def test_acceptance_check_script_help_runs_without_network() -> None:
    script = ROOT / "scripts" / "check_worker_transformers5.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    for option in (
        "--base-url",
        "--token",
        "--model-id",
        "--model-path",
        "--chunk-path",
        "--adapter-options",
        "--wait-seconds",
    ):
        assert option in result.stdout
