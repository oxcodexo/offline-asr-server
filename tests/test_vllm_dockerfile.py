from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_worker_vllm_dockerfile_pins_runtime_and_forces_offline_mode() -> None:
    dockerfile = (ROOT / "docker" / "worker-vllm.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert (
        "FROM vllm/vllm-openai:v0.35.0@sha256:"
        "626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
        in dockerfile
    )
    assert ":latest" not in dockerfile
    assert "mistral-common[audio]==1.13.1" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "HF_HUB_DISABLE_TELEMETRY=1" in dockerfile
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN=1" in dockerfile
    assert "VLLM_NO_USAGE_STATS=1" in dockerfile
    assert "VLLM_DO_NOT_TRACK=1" in dockerfile
    assert "--ignore-requires-python" in dockerfile
    assert "USER vllm" in dockerfile
    assert 'ENTRYPOINT ["asr-worker-vllm"]' in dockerfile
    assert "EXPOSE 9002" in dockerfile
    assert "EXPOSE 8000" not in dockerfile
    assert "8000" not in dockerfile.split("ENTRYPOINT", 1)[1]

    for line in dockerfile.splitlines():
        stripped = line.strip()
        if stripped.startswith(("COPY ", "ADD ")):
            assert "secrets" not in stripped
            assert "config/" not in stripped
            assert "/models" not in stripped


def test_acceptance_check_script_help_runs_without_network() -> None:
    script = ROOT / "scripts" / "check_worker_vllm.py"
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
        "--wait-seconds",
    ):
        assert option in result.stdout
