from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import uvicorn

import asr_worker_vllm.main as main_module
from asr_worker_vllm.config import WorkerConfig, WorkerConfigError
from asr_worker_vllm.errors import SnapshotValidationError, WorkerStartupError
from asr_worker_vllm.snapshot import SnapshotInfo
from tests.vllm_support import write_vllm_snapshot


def make_config(tmp_path: Path, *, create_snapshot: bool = True) -> WorkerConfig:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    return WorkerConfig(
        model_id="voxtral-mini-3b",
        model_path=snapshot,
        adapter="voxtral-vllm",
        internal_token="internal-token",
        host="127.0.0.1",
        port=9123,
        worker_id="worker-vllm-test",
    )


def test_run_worker_server_config_error_returns_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_parse(_argv: list[str] | None = None) -> WorkerConfig:
        raise WorkerConfigError("bad config")

    def fail_uvicorn(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("uvicorn must not run")

    monkeypatch.setattr(main_module, "parse_worker_config", fail_parse)
    monkeypatch.setattr(uvicorn, "run", fail_uvicorn)

    assert main_module.run_worker_server(["--model-id", "x"]) == 2


def test_run_worker_server_startup_error_returns_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)

    def fail_app(_config: WorkerConfig) -> Any:
        raise SnapshotValidationError("bad snapshot")

    def fail_uvicorn(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("uvicorn must not run")

    monkeypatch.setattr(main_module, "parse_worker_config", lambda _argv=None: config)
    monkeypatch.setattr(main_module, "create_worker_app", fail_app)
    monkeypatch.setattr(uvicorn, "run", fail_uvicorn)

    assert main_module.run_worker_server([]) == 1


def test_run_worker_server_runs_uvicorn_with_worker_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    fake_app = object()
    uvicorn_calls: list[tuple[Any, dict[str, Any]]] = []

    def fake_run(app: Any, **kwargs: Any) -> None:
        uvicorn_calls.append((app, kwargs))

    monkeypatch.setattr(main_module, "parse_worker_config", lambda _argv=None: config)
    monkeypatch.setattr(
        main_module, "create_worker_app", lambda _config: fake_app
    )
    monkeypatch.setattr(uvicorn, "run", fake_run)

    assert main_module.run_worker_server([]) == 0
    assert uvicorn_calls == [
        (
            fake_app,
            {
                "host": "127.0.0.1",
                "port": 9123,
                "log_config": None,
                "access_log": False,
            },
        )
    ]


def test_run_entrypoint_config_error_returns_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_parse(_argv: list[str] | None = None) -> WorkerConfig:
        raise WorkerConfigError("bad config")

    def fail_validate(*_args: Any, **_kwargs: Any) -> SnapshotInfo:
        raise AssertionError("snapshot must not be validated")

    def fail_children(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("children must not run")

    monkeypatch.setattr(main_module, "parse_worker_config", fail_parse)
    monkeypatch.setattr(main_module, "validate_snapshot", fail_validate)
    monkeypatch.setattr(main_module, "run_child_processes", fail_children)

    assert main_module.run_entrypoint([]) == 2


def test_run_entrypoint_rejects_invalid_snapshot_without_launching_children(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = make_config(tmp_path)
    (config.model_path / "params.json").unlink()

    def fail_children(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("children must not run after invalid snapshot")

    monkeypatch.setattr(main_module, "parse_worker_config", lambda _argv=None: config)
    monkeypatch.setattr(main_module, "run_child_processes", fail_children)

    exit_code = main_module.run_entrypoint([])

    assert exit_code == 1
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    invalid = [
        record
        for record in records
        if record.get("event") == "worker.startup.invalid_snapshot"
    ]
    assert len(invalid) == 1
    assert invalid[0]["error_code"] == "invalid_snapshot"
    assert invalid[0]["worker_id"] == "worker-vllm-test"
    assert invalid[0]["component"] == "worker-vllm"


def test_run_entrypoint_launches_children_and_propagates_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = make_config(tmp_path)
    snapshot = SnapshotInfo(
        path=config.model_path.resolve(),
        adapter="voxtral-vllm",
        required_files=("config.json", "params.json", "tekken.json"),
        weight_files=(config.model_path.resolve() / "consolidated.safetensors",),
        max_position_embeddings=32_768,
    )
    calls: list[tuple[WorkerConfig, SnapshotInfo]] = []

    def fake_children(
        worker_config: WorkerConfig, snapshot_info: SnapshotInfo
    ) -> int:
        calls.append((worker_config, snapshot_info))
        return 9

    monkeypatch.setattr(main_module, "parse_worker_config", lambda _argv=None: config)
    monkeypatch.setattr(
        main_module, "validate_snapshot", lambda *_args, **_kwargs: snapshot
    )
    monkeypatch.setattr(main_module, "run_child_processes", fake_children)

    exit_code = main_module.run_entrypoint(["--model-id", "voxtral-mini-3b"])

    assert exit_code == 9
    assert calls == [(config, snapshot)]
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    failed = [
        record
        for record in records
        if record.get("event") == "worker.entrypoint.failed"
    ]
    assert len(failed) == 1
    assert failed[0]["exit_code"] == 9
    assert failed[0]["worker_id"] == "worker-vllm-test"
    assert failed[0]["component"] == "worker-vllm"


def test_run_entrypoint_default_snapshot_validation_accepts_valid_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    captured: list[SnapshotInfo] = []

    def fake_children(
        _worker_config: WorkerConfig, snapshot_info: SnapshotInfo
    ) -> int:
        captured.append(snapshot_info)
        return 0

    monkeypatch.setattr(main_module, "parse_worker_config", lambda _argv=None: config)
    monkeypatch.setattr(main_module, "run_child_processes", fake_children)

    assert main_module.run_entrypoint([]) == 0
    assert len(captured) == 1
    assert captured[0].path == config.model_path.resolve()
    assert captured[0].max_position_embeddings == 32_768


def test_main_dispatches_serve_subcommand_and_default_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker_calls: list[list[str]] = []
    entrypoint_calls: list[list[str]] = []

    def fake_worker(argv: list[str]) -> int:
        worker_calls.append(argv)
        return 7

    def fake_entrypoint(argv: list[str]) -> int:
        entrypoint_calls.append(argv)
        return 8

    monkeypatch.setattr(main_module, "run_worker_server", fake_worker)
    monkeypatch.setattr(main_module, "run_entrypoint", fake_entrypoint)

    assert main_module.main(["serve", "--port", "9002"]) == 7
    assert worker_calls == [["--port", "9002"]]
    assert entrypoint_calls == []

    assert main_module.main(["--model-id", "voxtral-mini-3b"]) == 8
    assert entrypoint_calls == [["--model-id", "voxtral-mini-3b"]]


def test_worker_server_startup_error_logging_includes_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = make_config(tmp_path)

    def fail_app(_config: WorkerConfig) -> Any:
        raise WorkerStartupError("vLLM start timeout")

    monkeypatch.setattr(main_module, "parse_worker_config", lambda _argv=None: config)
    monkeypatch.setattr(main_module, "create_worker_app", fail_app)

    assert main_module.run_worker_server([]) == 1
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    failed = [
        record
        for record in records
        if record.get("event") == "worker.startup.failed"
    ]
    assert len(failed) == 1
    assert failed[0]["worker_id"] == "worker-vllm-test"
    assert failed[0]["model_id"] == "voxtral-mini-3b"
    assert failed[0]["error_code"] == "startup_failed"
    assert failed[0]["component"] == "worker-vllm"
