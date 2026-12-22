from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_worker_qwen_hf_dockerfile_pins_runtime_and_forces_offline_mode() -> None:
    dockerfile = (ROOT / "docker" / "worker-qwen-hf.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert "FROM python:3.12" in dockerfile
    assert "qwen-asr==0.0.6" in dockerfile
    assert "transformers==4.57.6" in dockerfile
    assert "torch==2.9.1+cu130" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "TRANSFORMERS_OFFLINE=1" in dockerfile
    assert "HF_HUB_DISABLE_TELEMETRY=1" in dockerfile
    assert "DO_NOT_TRACK=1" in dockerfile
    assert "find_spec('vllm') is None" in dockerfile
    assert "qwen-asr[vllm]" not in dockerfile
    assert "\nvllm==" not in dockerfile
    assert "USER worker" in dockerfile
    assert 'CMD ["asr-worker-qwen-hf"]' in dockerfile


def test_acceptance_check_script_help_runs_without_network() -> None:
    script = ROOT / "scripts" / "check_worker_qwen_hf.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "--chunk-path" in result.stdout
    assert "--token" in result.stdout
