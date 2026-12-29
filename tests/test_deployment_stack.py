from __future__ import annotations

import ast
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from asr_deploy.common import CommandResult
from asr_deploy.stack import (
    DEFAULT_STATE_MODE,
    REQUIRED_STACK_IMAGES,
    STACK_SERVICES,
    bundle_images,
    compose_command,
    ensure_stack_images_loaded,
    http_status_probe,
    load_images,
    load_images_main,
    load_stack_config,
    logs_stack,
    logs_stack_main,
    prepare_state_directory,
    start_stack,
    start_stack_main,
    status_stack,
    status_stack_main,
    stop_stack,
    stop_stack_main,
    wait_for_ready,
)
from tests.deployment_support import ROOT, ready_bundle


@pytest.fixture()
def bundle(tmp_path: Path) -> Path:
    return ready_bundle(tmp_path)


def test_load_stack_config_and_compose_command(bundle: Path) -> None:
    config = load_stack_config(bundle)
    assert config.state_directory == Path("/var/lib/asr")
    assert config.api_port == 8080
    assert config.ops_port == 9090

    command = compose_command(bundle, "ps", "--all")
    assert command == [
        "docker",
        "compose",
        "--project-directory",
        str(bundle.resolve()),
        "-f",
        str(bundle.resolve() / "compose.yaml"),
        "ps",
        "--all",
    ]

    gateway_path = bundle / "config" / "gateway.toml"
    original = gateway_path.read_text(encoding="utf-8")
    gateway_path.write_text(
        original.replace("port = 8080", "port = 18080").replace(
            "port = 9090", "port = 19090"
        ),
        encoding="utf-8",
    )
    config = load_stack_config(bundle)
    assert (config.api_port, config.ops_port) == (18080, 19090)

    gateway_path.write_text(
        original.replace('directory = "/var/lib/asr"', 'directory = "state/asr"'),
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="must be absolute"):
        load_stack_config(bundle)

    gateway_path.write_text(
        original.replace("[state]\n", "").replace('directory = "/var/lib/asr"', ""),
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="missing \\[state\\]"):
        load_stack_config(bundle)

    gateway_path.write_text(
        original.replace("port = 8080", "port = 99999"), encoding="utf-8"
    )
    with pytest.raises(Exception, match="1\\.\\.65535"):
        load_stack_config(bundle)

    gateway_path.write_text(
        original.replace("port = 8080", 'port = "not-an-int"'), encoding="utf-8"
    )
    with pytest.raises(Exception, match="1\\.\\.65535"):
        load_stack_config(bundle)

    gateway_path.write_text(
        original.replace(
            '[server]\nhost = "0.0.0.0"\nport = 8080', "server = 5"
        ),
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="\\[server\\] must be a table"):
        load_stack_config(bundle)

    gateway_path.write_text(original.replace("[server]\n", ""), encoding="utf-8")
    current = gateway_path.read_text(encoding="utf-8")
    gateway_path.write_text(
        current.replace('host = "0.0.0.0"\n', "")
        + '\n[server]\nhost = "0.0.0.0"\n',
        encoding="utf-8",
    )
    assert load_stack_config(bundle).api_port == 8080

    supervisor_path = bundle / "config" / "supervisor.toml"
    supervisor_original = supervisor_path.read_text(encoding="utf-8")
    supervisor_path.write_text(
        supervisor_original.replace('directory = "/var/lib/asr"', 'directory = "/srv/asr"'),
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="must match"):
        load_stack_config(bundle)
    supervisor_path.write_text(supervisor_original, encoding="utf-8")

    gateway_path.write_text(original, encoding="utf-8")
    supervisor_path.unlink()
    with pytest.raises(Exception, match="Supervisor configuration is missing"):
        load_stack_config(bundle)

    supervisor_path.write_text("bad = [toml", encoding="utf-8")
    with pytest.raises(Exception, match="cannot parse supervisor configuration"):
        load_stack_config(bundle)

    gateway_path.unlink()
    with pytest.raises(Exception, match="Gateway configuration is missing"):
        load_stack_config(bundle)


def test_prepare_state_directory_creates_and_repairs_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid, gid = os.getuid(), os.getgid()
    state = tmp_path / "var" / "asr"
    prepare_state_directory(state, uid=uid, gid=gid)
    assert state.is_dir()
    assert (state.stat().st_uid, state.stat().st_gid) == (uid, gid)
    assert (state.stat().st_mode & 0o777) == DEFAULT_STATE_MODE

    os.chmod(state, 0o700)
    prepare_state_directory(state, uid=uid, gid=gid)
    assert (state.stat().st_mode & 0o777) == DEFAULT_STATE_MODE

    def denied_chown(path: Any, owner: int, group: int) -> None:
        raise PermissionError("operation not permitted")

    monkeypatch.setattr(os, "chown", denied_chown)
    with pytest.raises(Exception) as excinfo:
        prepare_state_directory(state, uid=uid + 1, gid=gid + 1)
    message = str(excinfo.value)
    assert "cannot set state directory" in message
    assert f"sudo chown {uid + 1}:{gid + 1}" in message
    assert "sudo install -d" in message

    def denied_chmod(path: Any, mode: int) -> None:
        raise PermissionError("operation not permitted")

    os.chmod(state, 0o700)
    monkeypatch.setattr(os, "chmod", denied_chmod)
    with pytest.raises(Exception, match="cannot set state directory"):
        prepare_state_directory(state, uid=uid, gid=gid)
    monkeypatch.undo()

    link = tmp_path / "state-link"
    link.symlink_to(state)
    with pytest.raises(Exception, match="must not be a symlink"):
        prepare_state_directory(link, uid=uid, gid=gid)

    file_path = tmp_path / "state-file"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(Exception, match="not a directory"):
        prepare_state_directory(file_path, uid=uid, gid=gid)

    blocked_parent = tmp_path / "not-dir"
    blocked_parent.write_text("x", encoding="utf-8")
    with pytest.raises(Exception, match="sudo install -d"):
        prepare_state_directory(blocked_parent / "state", uid=uid, gid=gid)


def test_bundle_images_and_ensure_stack_images_loaded(bundle: Path) -> None:
    images = bundle_images(bundle)
    assert len(images) == 5
    assert [image.image for image in images] == [
        "asr-gateway:0.1.0",
        "asr-supervisor:0.1.0",
        "asr/worker-qwen-hf:0.1.0",
        "asr/worker-vllm:0.35.0",
        "asr/worker-transformers5:0.1.0",
    ]
    for image in images:
        assert image.path.parent == bundle / "images"
        assert image.path.is_file()

    commands: list[list[str]] = []

    def runner(command: Any) -> CommandResult:
        commands.append(list(command))
        return CommandResult(0, "sha256:image-id\n", "")

    ensure_stack_images_loaded(bundle, runner=runner)
    assert commands == [
        [
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            *REQUIRED_STACK_IMAGES,
        ]
    ]

    def missing(command: Any) -> CommandResult:
        return CommandResult(1, "", f"No such image: {command[-1]}")

    with pytest.raises(Exception) as excinfo:
        ensure_stack_images_loaded(bundle, runner=missing)
    message = str(excinfo.value)
    assert "asr-gateway:0.1.0" in message
    assert "asr-supervisor:0.1.0" in message
    assert "scripts/load_images.py --bundle-dir" in message
    assert "No such image" in message

    with pytest.raises(Exception, match="bundle directory does not exist"):
        bundle_images(bundle.parent / "missing")


def test_load_images_verify_dry_run_and_load_with_runner(bundle: Path) -> None:
    verified_lines: list[str] = []
    images = load_images(bundle, verify_only=True, printer=verified_lines.append)
    assert len(images) == 5
    assert verified_lines[0].startswith("Verified bundle layout and SHA-256 checksums")
    assert verified_lines[-1] == "Verification complete; no Docker commands were run."

    dry_lines: list[str] = []
    calls: list[list[str]] = []

    def unexpected(command: Any) -> CommandResult:
        calls.append(list(command))
        return CommandResult(0)

    load_images(bundle, dry_run=True, runner=unexpected, printer=dry_lines.append)
    assert calls == []
    load_lines = [line for line in dry_lines if line.startswith("docker load -i ")]
    assert len(load_lines) == 5
    assert dry_lines[-1] == "Dry run complete; no images were loaded."

    load_calls: list[list[str]] = []

    def healthy_runner(command: Any) -> CommandResult:
        load_calls.append(list(command))
        return CommandResult(0, "sha256:loaded\n", "")

    lines: list[str] = []
    images = load_images(bundle, runner=healthy_runner, printer=lines.append)
    assert len(images) == 5
    assert len(load_calls) == 10
    assert load_calls[0] == ["docker", "load", "-i", str(images[0].path)]
    assert load_calls[1] == [
        "docker",
        "image",
        "inspect",
        "--format",
        "{{.Id}}",
        "asr-gateway:0.1.0",
    ]
    assert load_calls[2] == ["docker", "load", "-i", str(images[1].path)]
    assert lines[-1] == "Loaded all 5 offline images."
    assert len([line for line in lines if line.startswith("Loaded asr")]) == 5

    def failing_load(command: Any) -> CommandResult:
        return CommandResult(1, "", "invalid tar header")

    with pytest.raises(Exception) as excinfo:
        load_images(bundle, runner=failing_load, printer=lambda _line: None)
    message = str(excinfo.value)
    assert "docker load failed for asr-gateway:0.1.0" in message
    assert "invalid tar header" in message
    assert "scripts/verify_bundle.py" in message

    def failing_inspect(command: Any) -> CommandResult:
        if command[1] == "load":
            return CommandResult(0)
        return CommandResult(1, "", "No such image")

    with pytest.raises(Exception) as excinfo:
        load_images(bundle, runner=failing_inspect, printer=lambda _line: None)
    message = str(excinfo.value)
    assert "loaded but expected image asr-gateway:0.1.0 is not present" in message
    assert "No such image" in message


def test_wait_for_ready_polls_until_success_and_times_out() -> None:
    timeline = {"now": 0.0}
    sleeps: list[float] = []
    responses = iter(
        [
            (503, '{"status":"starting"}'),
            (-1, "connection refused"),
            (200, '{"status":"ready"}'),
        ]
    )

    def clock() -> float:
        return timeline["now"]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        timeline["now"] += seconds

    status, body = wait_for_ready(
        "http://127.0.0.1:9090/readyz",
        timeout=10,
        interval=2,
        probe=lambda _url: next(responses),
        clock=clock,
        sleep=sleep,
    )
    assert (status, body) == (200, '{"status":"ready"}')
    assert sleeps == [2, 2]

    timeline["now"] = 0.0
    attempts = {"count": 0}

    def always_unready(_url: str) -> tuple[int, str]:
        attempts["count"] += 1
        return 503, '{"status":"unready","reason":"worker starting"}'

    def sleep_advance(seconds: float) -> None:
        sleeps.append(seconds)
        timeline["now"] += seconds

    with pytest.raises(Exception) as excinfo:
        wait_for_ready(
            "http://127.0.0.1:9090/readyz",
            timeout=5,
            interval=2,
            probe=always_unready,
            clock=clock,
            sleep=sleep_advance,
        )
    message = str(excinfo.value)
    assert "did not become ready at http://127.0.0.1:9090/readyz within 5s" in message
    assert "last check: HTTP 503" in message
    assert "worker starting" in message
    assert "scripts/status_stack.py" in message
    assert attempts["count"] == 4

    timeline["now"] = 0.0

    def raised_probe(_url: str) -> tuple[int, str]:
        raise OSError("network unreachable")

    with pytest.raises(Exception, match="last check: unreachable: network unreachable"):
        wait_for_ready(
            "http://127.0.0.1:9090/readyz",
            timeout=0,
            probe=raised_probe,
            clock=clock,
            sleep=lambda _seconds: None,
        )

    with pytest.raises(Exception, match="timeout must be non-negative"):
        wait_for_ready("http://x", timeout=-1)
    with pytest.raises(Exception, match="poll interval must be greater than zero"):
        wait_for_ready("http://x", timeout=1, interval=0)


def test_start_stack_prepares_state_checks_images_composes_and_waits(
    bundle: Path, tmp_path: Path
) -> None:
    state_dir = tmp_path / "state"
    gateway_path = bundle / "config" / "gateway.toml"
    supervisor_path = bundle / "config" / "supervisor.toml"
    for path in (gateway_path, supervisor_path):
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "/var/lib/asr", str(state_dir)
            ),
            encoding="utf-8",
        )

    calls: list[list[str]] = []
    readied: list[Path] = []

    def runner(command: Any) -> CommandResult:
        calls.append(list(command))
        return CommandResult(0, "Container started\n", "")

    def preparer(path: Path) -> None:
        readied.append(path)
        path.mkdir(parents=True, exist_ok=True)

    probe_urls: list[str] = []

    def probe(url: str) -> tuple[int, str]:
        probe_urls.append(url)
        return 200, '{"status":"ready"}'

    lines: list[str] = []
    config = start_stack(
        bundle,
        runner=runner,
        printer=lines.append,
        state_preparer=preparer,
        timeout=15,
        poll_interval=1,
        probe=probe,
        clock=lambda: 0.0,
        sleep=lambda _seconds: None,
    )
    assert config.state_directory == state_dir
    assert readied == [state_dir]
    assert len(calls) == 2
    assert calls[0] == [
        "docker",
        "image",
        "inspect",
        "--format",
        "{{.Id}}",
        *REQUIRED_STACK_IMAGES,
    ]
    assert calls[1] == [
        "docker",
        "compose",
        "--project-directory",
        str(bundle.resolve()),
        "-f",
        str(bundle.resolve() / "compose.yaml"),
        "up",
        "-d",
        "--no-build",
        "gateway",
        "supervisor",
    ]
    assert probe_urls == ["http://127.0.0.1:9090/readyz"]
    assert "Stack is ready." in lines
    assert "Public API: http://127.0.0.1:8080/v1" in lines
    assert "Ops readiness/metrics: http://127.0.0.1:9090/readyz" in lines

    with pytest.raises(Exception, match="no diagnostic") as excinfo:
        start_stack(
            bundle,
            runner=lambda command: CommandResult(
                0 if command[1] == "image" else 1, "", ""
            ),
            printer=lambda _line: None,
            state_preparer=lambda _path: None,
            probe=probe,
        )
    assert "docker compose up failed" in str(excinfo.value)
    assert "scripts/logs_stack.py --bundle-dir" in str(excinfo.value)

    with pytest.raises(Exception, match="missing image"):
        start_stack(
            bundle,
            runner=lambda command: CommandResult(
                1 if command[1] == "image" else 0,
                "",
                "missing image" if command[1] == "image" else "",
            ),
            printer=lambda _line: None,
            state_preparer=lambda _path: None,
        )

    (bundle / "compose.yaml").unlink()
    with pytest.raises(Exception, match="Compose file is missing"):
        start_stack(
            bundle,
            runner=runner,
            printer=lambda _line: None,
            state_preparer=preparer,
        )


def test_stop_stack_runs_compose_down_with_timeout_and_reports_failures(
    bundle: Path,
) -> None:
    commands: list[list[str]] = []
    lines: list[str] = []

    def runner(command: Any) -> CommandResult:
        commands.append(list(command))
        return CommandResult(0, "Stopping stt-server ...\n", "")

    stop_stack(bundle, runner=runner, printer=lines.append, timeout_seconds=45)
    assert commands == [
        [
            "docker",
            "compose",
            "--project-directory",
            str(bundle.resolve()),
            "-f",
            str(bundle.resolve() / "compose.yaml"),
            "down",
            "--timeout",
            "45",
        ]
    ]
    assert "Stopping stt-server ..." in lines
    assert "Stack stopped." in lines[-1]

    with pytest.raises(Exception, match="stop timeout must be non-negative"):
        stop_stack(bundle, timeout_seconds=-1)

    with pytest.raises(Exception, match="docker compose down failed") as excinfo:
        stop_stack(
            bundle,
            runner=lambda _command: CommandResult(2, "", "daemon not running"),
            printer=lambda _line: None,
        )
    assert "daemon not running" in str(excinfo.value)
    assert "scripts/status_stack.py" in str(excinfo.value)


def test_status_stack_reports_compose_ps_and_readiness(bundle: Path) -> None:
    commands: list[list[str]] = []

    def runner(command: Any) -> CommandResult:
        commands.append(list(command))
        return CommandResult(0, "NAME      STATUS\nstt-server-gateway-1  running\n", "")

    lines: list[str] = []
    assert status_stack(
        bundle,
        runner=runner,
        printer=lines.append,
        probe=lambda _url: (200, '{"status":"ready"}'),
    )
    assert commands == [
        [
            "docker",
            "compose",
            "--project-directory",
            str(bundle.resolve()),
            "-f",
            str(bundle.resolve() / "compose.yaml"),
            "ps",
            "--all",
        ]
    ]
    assert "NAME      STATUS" in lines[0]
    assert lines[-1] == "Gateway readiness: ready (http://127.0.0.1:9090/readyz)"

    lines = []
    assert not status_stack(
        bundle,
        runner=runner,
        printer=lines.append,
        probe=lambda _url: (503, '{"status":"unready","model":"m"}'),
    )
    assert "Gateway readiness: NOT READY (HTTP 503" in lines[-1]
    assert "unready" in lines[-1]

    lines = []
    assert not status_stack(
        bundle,
        runner=runner,
        printer=lines.append,
        probe=lambda _url: (-1, "connection refused"),
    )
    assert "Gateway readiness: unreachable" in lines[-1]

    with pytest.raises(Exception, match="docker compose ps failed"):
        status_stack(
            bundle,
            runner=lambda _command: CommandResult(1, "", "permission denied"),
            printer=lambda _line: None,
        )


def test_logs_stack_builds_compose_logs_options_and_validates_arguments(
    bundle: Path,
) -> None:
    commands: list[list[str]] = []
    lines: list[str] = []

    def runner(command: Any) -> CommandResult:
        commands.append(list(command))
        return CommandResult(0, "gateway log line\nsupervisor log line\n", "")

    logs_stack(bundle, runner=runner, printer=lines.append)
    assert commands == [
        [
            "docker",
            "compose",
            "--project-directory",
            str(bundle.resolve()),
            "-f",
            str(bundle.resolve() / "compose.yaml"),
            "logs",
            "--tail",
            "200",
            "--no-color",
            "gateway",
            "supervisor",
        ]
    ]
    assert lines == ["gateway log line\nsupervisor log line"]

    commands.clear()
    logs_stack(
        bundle,
        runner=runner,
        printer=lambda _line: None,
        services=("supervisor",),
        tail=50,
        follow=True,
        since="30m",
        timestamps=True,
        no_color=False,
    )
    assert commands[0][-8:] == [
        "logs",
        "--tail",
        "50",
        "--follow",
        "--timestamps",
        "--since",
        "30m",
        "supervisor",
    ]

    with pytest.raises(Exception, match="--tail must be non-negative"):
        logs_stack(bundle, tail=-1)
    with pytest.raises(Exception, match="at least one service"):
        logs_stack(bundle, services=())
    with pytest.raises(Exception, match="unknown stack service"):
        logs_stack(bundle, services=("worker",))
    with pytest.raises(Exception, match="docker compose logs failed"):
        logs_stack(
            bundle,
            runner=lambda _command: CommandResult(1, "", "no such container"),
            printer=lambda _line: None,
        )


def test_http_status_probe_returns_status_and_body_without_leaking_errors() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/readyz":
                payload = b'{"status":"ready"}'
                self.send_response(200)
            elif self.path == "/unready":
                payload = b'{"status":"unready"}'
                self.send_response(503)
            else:
                payload = b"missing"
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        assert http_status_probe(f"http://127.0.0.1:{port}/readyz") == (
            200,
            '{"status":"ready"}',
        )
        assert http_status_probe(f"http://127.0.0.1:{port}/unready") == (
            503,
            '{"status":"unready"}',
        )
        assert http_status_probe(f"http://127.0.0.1:{port}/other") == (
            404,
            "missing",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    status, detail = http_status_probe("http://127.0.0.1:1/readyz")
    assert status == -1
    assert detail


def test_stack_cli_mains_and_script_syntax_help_and_bundle_bootstrap(
    bundle: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    lines: list[str] = []
    assert (
        load_images_main(
            ["--bundle-dir", str(bundle), "--verify-only"],
            default_bundle_dir=bundle,
            printer=lines.append,
        )
        == 0
    )
    assert "Verification complete" in lines[-1]

    lines = []
    assert (
        load_images_main(
            ["--bundle-dir", str(bundle), "--dry-run"],
            default_bundle_dir=bundle,
            printer=lines.append,
        )
        == 0
    )
    assert "Dry run complete" in lines[-1]

    with pytest.raises(SystemExit) as excinfo:
        load_images_main(
            ["--bundle-dir", str(bundle), "--verify-only", "--dry-run"],
            default_bundle_dir=bundle,
        )
    assert excinfo.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        start_stack_main(
            ["--bundle-dir", str(bundle), "--timeout", "-1"],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
    assert excinfo.value.code == 2
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        start_stack_main(
            ["--bundle-dir", str(bundle), "--poll-interval", "0"],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
    assert excinfo.value.code == 2
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        start_stack_main(
            ["--bundle-dir", str(bundle), "--poll-interval", "0"],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
    assert excinfo.value.code == 2
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        stop_stack_main(
            ["--bundle-dir", str(bundle), "--timeout", "-2"],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
    assert excinfo.value.code == 2
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        logs_stack_main(
            ["--bundle-dir", str(bundle), "--tail", "-1"],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
    assert excinfo.value.code == 2
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        logs_stack_main(
            ["--bundle-dir", str(bundle), "worker"],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
    assert excinfo.value.code == 2
    assert "unknown stack service" in capsys.readouterr().err

    missing_bundle = tmp_path / "missing-bundle"
    assert (
        load_images_main(
            ["--bundle-dir", str(missing_bundle)],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
        == 1
    )
    assert "bundle directory does not exist" in capsys.readouterr().err

    assert (
        start_stack_main(
            ["--bundle-dir", str(missing_bundle)],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
        == 1
    )
    assert "bundle directory does not exist" in capsys.readouterr().err

    assert (
        stop_stack_main(
            ["--bundle-dir", str(missing_bundle)],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
        == 1
    )
    assert "bundle directory does not exist" in capsys.readouterr().err

    assert (
        status_stack_main(
            ["--bundle-dir", str(missing_bundle)],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
        == 1
    )
    assert "bundle directory does not exist" in capsys.readouterr().err

    assert (
        logs_stack_main(
            ["--bundle-dir", str(missing_bundle)],
            default_bundle_dir=bundle,
            printer=lambda _line: None,
        )
        == 1
    )
    assert "bundle directory does not exist" in capsys.readouterr().err

    scripts = {
        "build_offline_bundle.py": "--output",
        "package_stack.py": "--output",
        "preflight.py": "--bundle-dir",
        "verify_bundle.py": "--bundle-dir",
        "load_images.py": "--bundle-dir",
        "start_stack.py": "--bundle-dir",
        "stop_stack.py": "--bundle-dir",
        "status_stack.py": "--bundle-dir",
        "logs_stack.py": "--bundle-dir",
        "launch_stack.py": "--stack-root",
        "smoke_models.py": "--base-url",
        "load_test.py": "--base-url",
    }
    for name, expected_option in scripts.items():
        path = ROOT / "scripts" / name
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        result = subprocess.run(
            [sys.executable, str(path), "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, (name, result.stderr)
        assert "usage:" in result.stdout
        assert expected_option in result.stdout

    python_files = list((ROOT / "src" / "asr_deploy").glob("*.py"))
    python_files += list((ROOT / "scripts").glob("*.py"))
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    bundle_script = bundle / "scripts" / "load_images.py"
    result = subprocess.run(
        [sys.executable, str(bundle_script), "--bundle-dir", str(bundle), "--verify-only"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Verification complete" in result.stdout
    result = subprocess.run(
        [sys.executable, str(bundle / "scripts" / "preflight.py"), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout

    # The stack service names, bundle scripts, and docs agree.
    assert set(STACK_SERVICES) == {"gateway", "supervisor"}
    assert set(REQUIRED_STACK_IMAGES) == {
        "asr-gateway:0.1.0",
        "asr-supervisor:0.1.0",
    }
