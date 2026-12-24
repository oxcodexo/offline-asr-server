from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from asr_deploy.common import CommandResult
from asr_deploy.preflight import (
    DEFAULT_EXPECTED_GPUS,
    DEFAULT_MIN_FREE_DISK_GB,
    CheckResult,
    DryRunProbes,
    FileStat,
    PreflightOptions,
    PreflightReport,
    build_parser,
    evaluate_preflight,
    preflight_main,
    run_preflight,
)
from tests.deployment_support import (
    ADMIN_KEY_VALUE,
    API_KEY_VALUE,
    API_KEY_VALUE_2,
    INTERNAL_TOKEN_VALUE,
    ROOT,
    make_snapshot,
    model_spec,
    ready_bundle,
    tree_fingerprint,
    write_manifest,
    write_secrets,
)

CommandOverride = CommandResult | Callable[[Sequence[str]], CommandResult]


class StubProbes(DryRunProbes):
    """Dry-run host probes with targeted overrides for failure testing."""

    def __init__(
        self,
        *,
        expected_gpus: int = DEFAULT_EXPECTED_GPUS,
        os_release: str | None = None,
        read_errors: dict[Path, Exception] | None = None,
        commands: dict[str, CommandOverride] | None = None,
        stat_overrides: dict[Path, FileStat | None] | None = None,
        disk_free: int | None = None,
        ports: dict[tuple[str, int], tuple[bool, str]] | None = None,
    ) -> None:
        super().__init__(expected_gpus=expected_gpus)
        self.os_release = os_release
        self.read_errors = read_errors or {}
        self.commands = commands or {}
        self.stat_overrides = stat_overrides or {}
        self.disk_free = disk_free
        self.ports = ports or {}

    def read_text(self, path: Path) -> str:
        if path in self.read_errors:
            raise self.read_errors[path]
        if path == Path("/etc/os-release") and self.os_release is not None:
            return self.os_release
        return super().read_text(path)

    def stat(self, path: Path) -> FileStat | None:
        if path in self.stat_overrides:
            return self.stat_overrides[path]
        return super().stat(path)

    def run(self, args: Sequence[str], *, timeout: float = 20.0) -> CommandResult:
        key = " ".join(str(arg) for arg in args)
        if key in self.commands:
            override = self.commands[key]
            if isinstance(override, CommandResult):
                return override
            return override(args)
        return super().run(args, timeout=timeout)

    def disk_free_bytes(self, path: Path) -> int:
        if self.disk_free is not None:
            return self.disk_free
        return super().disk_free_bytes(path)

    def port_available(self, host: str, port: int) -> tuple[bool, str]:
        if (host, port) in self.ports:
            return self.ports[(host, port)]
        return super().port_available(host, port)


@pytest.fixture()
def bundle(tmp_path: Path) -> Path:
    return ready_bundle(tmp_path)


def run_checks(
    bundle_dir: Path,
    *,
    probes: StubProbes | None = None,
    **option_kwargs: Any,
) -> PreflightReport:
    options = PreflightOptions(bundle_dir=bundle_dir, **option_kwargs)
    active = probes or StubProbes(expected_gpus=options.expected_gpus)
    return evaluate_preflight(options, probes=active)


def check_named(report: PreflightReport, name: str) -> CheckResult:
    matches = [check for check in report.checks if check.name == name]
    assert len(matches) == 1, (name, [check.name for check in report.checks])
    return matches[0]


def assert_failure(
    report: PreflightReport, name: str, *substrings: str
) -> None:
    assert not report.ok
    check = check_named(report, name)
    assert not check.ok, (check.name, check.message)
    for substring in substrings:
        assert substring in check.message, (substring, check.message)


def test_preflight_dry_run_cli_passes_without_docker_or_gpu_and_is_read_only(
    bundle: Path, tmp_path: Path
) -> None:
    before = tree_fingerprint(bundle)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = os.environ.copy()
    env["PATH"] = str(empty_bin)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "preflight.py"),
            "--bundle-dir",
            str(bundle),
            "--dry-run",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for expected in (
        "[PASS] Ubuntu host",
        "[PASS] NVIDIA driver/CUDA",
        "[PASS] Visible NVIDIA GPUs",
        "[PASS] Docker Engine",
        "[PASS] Docker Compose plugin",
        "[PASS] NVIDIA Container Toolkit/runtime",
        "[PASS] Gateway configuration",
        "[PASS] Supervisor configuration",
        "[PASS] State directories",
        "[PASS] Free disk space",
        "[PASS] Public API port 8080",
        "[PASS] Localhost ops port 9090",
        "[PASS] Model manifest",
        "[PASS] Secrets file",
        "Preflight passed: 15 checks, 0 warning(s).",
    ):
        assert expected in result.stdout, result.stdout
    assert "[FAIL]" not in result.stdout
    assert tree_fingerprint(bundle) == before


def test_preflight_reports_stdout_lines_and_returns_failure(
    bundle: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_secrets(bundle / "config" / "secrets.toml", raw="[api]\nkeys = []\n")
    lines: list[str] = []
    report = run_preflight(
        PreflightOptions(bundle_dir=bundle, dry_run=True), printer=lines.append
    )
    assert not report.ok
    assert any(line.startswith("[FAIL] Secrets file:") for line in lines)
    assert lines[-1].startswith("Preflight failed:")

    cli_lines: list[str] = []
    assert (
        preflight_main(
            ["--bundle-dir", str(bundle), "--dry-run"],
            default_bundle_dir=bundle,
            printer=cli_lines.append,
        )
        == 1
    )
    assert any("Secrets file" in line and "[FAIL]" in line for line in cli_lines)
    assert "Preflight failed" in cli_lines[-1]


def test_preflight_dry_run_still_validates_real_configs_manifest_and_secrets(
    bundle: Path,
) -> None:
    (bundle / "config" / "gateway.toml").unlink()
    report = run_preflight(PreflightOptions(bundle_dir=bundle, dry_run=True))
    assert_failure(report, "Gateway configuration", "cannot read")

    # Restore and break manifest
    (bundle / "config" / "gateway.toml").write_text(
        (bundle / "config" / "gateway.example.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    snapshot = make_snapshot(
        bundle.parent, adapter="voxtral-realtime", name="voxtral-rt"
    )
    (snapshot / "tekken.json").unlink()
    write_manifest(
        bundle / "config" / "models.toml",
        [model_spec("voxtral-realtime-4b", "voxtral-realtime", snapshot)],
    )
    report = run_preflight(PreflightOptions(bundle_dir=bundle, dry_run=True))
    assert_failure(report, "Model manifest", "tekken.json")

    # Restore a valid snapshot and break secrets with example placeholders
    (snapshot / "tekken.json").write_text("{}", encoding="utf-8")
    write_secrets(
        bundle / "config" / "secrets.toml",
        raw=(bundle / "config" / "secrets.example.toml").read_text(encoding="utf-8"),
    )
    report = run_preflight(PreflightOptions(bundle_dir=bundle, dry_run=True))
    assert_failure(report, "Secrets file", "placeholder")


def test_preflight_passes_all_bundled_adapters_and_reports_checks(
    bundle: Path, tmp_path: Path
) -> None:
    adapters = (
        ("fihria", "fihria-asr-0.6b"),
        ("moulsot", "moulsot-0.3"),
        ("voxtral-vllm", "voxtral-mini-3b"),
        ("voxtral-realtime", "voxtral-realtime-4b"),
        ("hf-generic", "generic-asr"),
    )
    models = []
    for adapter, model_id in adapters:
        snapshot = make_snapshot(
            tmp_path / "snapshots", adapter=adapter, name=model_id
        )
        models.append(
            model_spec(
                model_id, adapter, snapshot, utilization=0.1, gpu_ids=[0]
            )
        )
    write_manifest(bundle / "config" / "models.toml", models)
    report = run_checks(bundle)
    assert report.ok, [(c.name, c.message) for c in report.failures]
    assert not report.warnings
    assert "5 enabled" in check_named(report, "Model manifest").message
    assert "asr/worker-qwen-hf:0.1.0" in check_named(
        report, "Supervisor worker image allowlist"
    ).message
    assert "asr/worker-vllm:0.35.0" in check_named(
        report, "Supervisor worker image allowlist"
    ).message
    assert "asr/worker-transformers5:0.1.0" in check_named(
        report, "Supervisor worker image allowlist"
    ).message
    assert check_named(report, "Secrets file").ok


def test_preflight_rejects_non_ubuntu_host_and_unreadable_os_release(
    bundle: Path,
) -> None:
    report = run_checks(
        bundle,
        probes=StubProbes(os_release="ID=debian\nPRETTY_NAME=Debian 12\n"),
    )
    assert_failure(report, "Ubuntu host", "Ubuntu", "Debian 12")

    probes = StubProbes(
        read_errors={Path("/etc/os-release"): PermissionError("denied")}
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(report, "Ubuntu host", "/etc/os-release", "Ubuntu host")


def test_preflight_validates_driver_cuda_and_gpu_count(bundle: Path) -> None:
    query_key = "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"

    probes = StubProbes(
        commands={query_key: CommandResult(127, "", "nvidia-smi: command not found")}
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(
        report,
        "NVIDIA driver/CUDA",
        "nvidia-smi is not installed",
        "R580",
        "CUDA 13.x",
    )
    assert_failure(report, "Visible NVIDIA GPUs", "nvidia-smi failed")

    probes = StubProbes(
        commands={
            query_key: CommandResult(
                0,
                "NVIDIA H200, 570.124.06\nNVIDIA H200, 570.124.06\n",
                "",
            ),
            "nvidia-smi": CommandResult(
                0, "| NVIDIA-SMI 570.124.06 Driver Version: 570.124.06 CUDA Version: 12.8 |\n", ""
            ),
        }
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(
        report,
        "NVIDIA driver/CUDA",
        "570.124.06",
        "older than the required R580+",
        "alternate PyTorch/vLLM CUDA pins",
    )

    probes = StubProbes(
        commands={
            "nvidia-smi": CommandResult(
                0, "| Driver Version: 580.65.06 CUDA Version: 12.9 |\n", ""
            ),
        }
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(report, "NVIDIA driver/CUDA", "CUDA 12.9", "CUDA 13.x")

    probes = StubProbes(commands={query_key: CommandResult(0, "malformed\n", "")})
    report = run_checks(bundle, probes=probes)
    assert_failure(
        report, "NVIDIA driver/CUDA", "unexpected nvidia-smi query output", "line 1"
    )
    assert_failure(report, "Visible NVIDIA GPUs", "cannot list visible GPUs")

    probes = StubProbes(
        commands={"nvidia-smi": CommandResult(0, "no version marker\n", "")}
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(
        report, "NVIDIA driver/CUDA", "did not report a CUDA Version"
    )

    probes = StubProbes(
        commands={
            query_key: CommandResult(0, "", ""),
        }
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(report, "NVIDIA driver/CUDA", "reported no GPUs")
    assert_failure(report, "Visible NVIDIA GPUs", "found 0", "expected at least 2")

    probes = StubProbes(
        expected_gpus=1,
        commands={
            query_key: CommandResult(0, "NVIDIA H200, 580.65.06\n", ""),
        },
    )
    report = run_checks(bundle, probes=probes)
    assert_failure(report, "Visible NVIDIA GPUs", "found 1", "expected at least 2")
    report = run_checks(bundle, probes=probes, expected_gpus=1)
    assert report.ok

    probes = StubProbes(
        expected_gpus=3,
        commands={
            query_key: CommandResult(
                0,
                "NVIDIA H200, 580.65.06\nNVIDIA H200, 580.65.06\nNVIDIA H200, 580.65.06\n",
                "",
            ),
        },
    )
    report = run_checks(bundle, probes=probes, expected_gpus=2)
    assert report.ok
    assert "3 visible NVIDIA GPU(s), expected 2 (more than expected)" in check_named(
        report, "Visible NVIDIA GPUs"
    ).message


def test_preflight_checks_docker_compose_and_nvidia_container_toolkit(
    bundle: Path,
) -> None:
    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "docker version --format {{.Server.Version}}": CommandResult(
                    127, "", "docker: command not found"
                )
            }
        ),
    )
    assert_failure(
        report, "Docker Engine", "not installed", "install Docker Engine", "Compose"
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "docker version --format {{.Server.Version}}": CommandResult(
                    1, "", "Cannot connect to the Docker daemon"
                )
            }
        ),
    )
    assert_failure(
        report,
        "Docker Engine",
        "daemon is not reachable",
        "systemctl start docker",
        "`docker` group",
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "docker compose version --short": CommandResult(
                    1, "", "docker: 'compose' is not a docker command"
                )
            }
        ),
    )
    assert_failure(
        report, "Docker Compose plugin", "docker-compose-plugin", "docker compose version"
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "docker info --format {{json .Runtimes}}": CommandResult(
                    0, '{"runc": {"path": "runc"}}\n', ""
                )
            }
        ),
    )
    assert_failure(
        report,
        "NVIDIA Container Toolkit/runtime",
        "no registered `nvidia` runtime",
        "nvidia-ctk runtime configure",
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "nvidia-ctk --version": CommandResult(
                    127, "", "nvidia-ctk: command not found"
                ),
                "nvidia-container-cli --version": CommandResult(
                    127, "", "nvidia-container-cli: command not found"
                ),
            }
        ),
    )
    assert_failure(
        report,
        "NVIDIA Container Toolkit/runtime",
        "neither `nvidia-ctk` nor `nvidia-container-cli`",
        "nvidia-container-toolkit",
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "docker info --format {{json .Runtimes}}": CommandResult(
                    1, "", "daemon unavailable"
                )
            }
        ),
    )
    assert_failure(
        report, "NVIDIA Container Toolkit/runtime", "cannot inspect Docker runtimes"
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "docker info --format {{json .Runtimes}}": CommandResult(
                    0, "not json\n", ""
                )
            }
        ),
    )
    assert_failure(report, "NVIDIA Container Toolkit/runtime", "could not parse")

    report = run_checks(
        bundle,
        probes=StubProbes(
            commands={
                "nvidia-ctk --version": CommandResult(
                    127, "", "nvidia-ctk: command not found"
                )
            }
        ),
    )
    assert report.ok
    assert "NVIDIA Container CLI" in check_named(
        report, "NVIDIA Container Toolkit/runtime"
    ).message


def test_preflight_checks_disk_space_and_ports(bundle: Path) -> None:
    report = run_checks(
        bundle, probes=StubProbes(disk_free=10 * 1024**3)
    )
    assert_failure(
        report,
        "Free disk space",
        "10.0 GiB free",
        "below the required 50 GiB",
        "docker system df",
    )
    report = run_checks(
        bundle,
        probes=StubProbes(disk_free=10 * 1024**3),
        min_free_disk_gb=5,
    )
    assert report.ok

    report = run_checks(
        bundle,
        probes=StubProbes(
            ports={("0.0.0.0", 8080): (False, "Address already in use")}
        ),
    )
    assert_failure(
        report,
        "Public API port 8080",
        "TCP 0.0.0.0:8080 is unavailable",
        "ss -ltnp",
        "config/gateway.toml",
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            ports={("127.0.0.1", 9090): (False, "Address already in use")}
        ),
    )
    assert_failure(
        report,
        "Localhost ops port 9090",
        "TCP 127.0.0.1:9090 is unavailable",
        "config/gateway.toml",
    )


def test_preflight_uses_configured_gateway_ports_and_reports_config_failures(
    bundle: Path,
) -> None:
    gateway_path = bundle / "config" / "gateway.toml"
    gateway_text = gateway_path.read_text(encoding="utf-8")
    gateway_path.write_text(
        gateway_text.replace("port = 8080", "port = 18080").replace(
            "port = 9090", "port = 19090"
        ),
        encoding="utf-8",
    )
    probes = StubProbes(
        ports={("0.0.0.0", 18080): (False, "occupied")}
    )
    report = run_checks(bundle, probes=probes)
    assert check_named(report, "Gateway configuration").ok
    assert_failure(report, "Public API port 18080", "TCP 0.0.0.0:18080")
    assert check_named(report, "Localhost ops port 19090").ok

    gateway_path.write_text(
        gateway_text.replace(
            'directory = "/var/lib/asr"', 'directory = "relative/asr"'
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(
        report, "Gateway configuration", "must be absolute", "relative/asr"
    )

    gateway_path.write_text(
        gateway_text.replace("[state]\n", "").replace(
            'directory = "/var/lib/asr"', ""
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(report, "Gateway configuration", "missing [state] table")

    gateway_path.write_text(
        gateway_text.replace("port = 8080", "port = 70000"), encoding="utf-8"
    )
    report = run_checks(bundle)
    assert_failure(
        report, "Gateway configuration", "port must be an integer in 1..65535"
    )

    gateway_path.write_text(gateway_text.replace("[manifest]\n", "").replace(
        'path = "models.toml"', ""
    ), encoding="utf-8")
    report = run_checks(bundle)
    assert_failure(report, "Gateway configuration", "missing [manifest]")

    gateway_path.write_text("not = [valid", encoding="utf-8")
    report = run_checks(bundle)
    assert_failure(report, "Gateway configuration", "cannot parse gateway configuration")

    gateway_path.unlink()
    report = run_checks(bundle)
    assert_failure(report, "Gateway configuration", "copy")


def test_preflight_validates_supervisor_config_and_state_directory_consistency(
    bundle: Path,
) -> None:
    supervisor_path = bundle / "config" / "supervisor.toml"
    original = supervisor_path.read_text(encoding="utf-8")

    supervisor_path.write_text(
        original.replace('directory = "/var/lib/asr"', 'directory = "/srv/asr"'),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(
        report, "State directories", "must match", "/var/lib/asr", "/srv/asr"
    )

    supervisor_path.write_text(
        original.replace(
            'fake = "asr/worker-fake:0.1.0"', 'bogus = "asr/worker-bogus:1.0.0"'
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(report, "Supervisor configuration", "unknown adapter")

    supervisor_path.write_text(
        original.replace(
            'fihria = "asr/worker-qwen-hf:0.1.0"', 'fihria = "asr/worker-qwen-hf"'
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(report, "Supervisor configuration", "pinned")

    supervisor_path.write_text(
        original.replace(
            'voxtral-vllm = "asr/worker-vllm:0.35.0"',
            'voxtral-vllm = "asr/worker-vllm:latest"',
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(report, "Supervisor configuration", "pinned")

    supervisor_path.write_text(
        original.replace("[state]\n", "").replace('directory = "/var/lib/asr"', ""),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(report, "Supervisor configuration", "missing [state]")

    supervisor_path.write_text(
        original.replace("[manifest]\n", "").replace(
            'path = "/etc/asr/models.toml"', ""
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(report, "Supervisor configuration", "missing [manifest]")

    supervisor_path.write_text("not = [valid", encoding="utf-8")
    report = run_checks(bundle)
    assert_failure(
        report, "Supervisor configuration", "cannot parse supervisor configuration"
    )

    supervisor_path.unlink()
    report = run_checks(bundle)
    assert_failure(report, "Supervisor configuration", "copy")


def test_preflight_validates_manifest_snapshots_reservations_and_allowlist(
    bundle: Path, tmp_path: Path
) -> None:
    manifest_path = bundle / "config" / "models.toml"
    manifest_path.unlink()
    report = run_checks(bundle)
    assert_failure(report, "Model manifest", "models.example.toml")

    manifest_path.write_text("not = [valid", encoding="utf-8")
    report = run_checks(bundle)
    assert_failure(report, "Model manifest", "cannot parse")

    snapshot = make_snapshot(
        tmp_path / "snapshots", adapter="voxtral-vllm", name="voxtral-mini"
    )
    write_manifest(
        manifest_path,
        [
            model_spec(
                "voxtral-mini-3b",
                "voxtral-vllm",
                snapshot,
                tensor_parallel_size=1,
                gpu_ids=[0, 1],
            )
        ],
    )
    report = run_checks(bundle)
    assert_failure(report, "Model manifest", "tensor_parallel_size")

    write_manifest(
        manifest_path,
        [
            model_spec(
                "voxtral-mini-3b",
                "voxtral-vllm",
                snapshot,
                gpu_ids=[0],
                utilization=0.6,
            ),
            model_spec(
                "voxtral-realtime-4b",
                "voxtral-realtime",
                snapshot,
                gpu_ids=[0],
                utilization=0.5,
            ),
        ],
    )
    report = run_checks(bundle)
    assert_failure(
        report,
        "Model manifest",
        "oversubscribed",
        "1.10",
        "allow_gpu_oversubscription",
    )

    write_manifest(
        manifest_path,
        [
            model_spec(
                "voxtral-mini-3b",
                "voxtral-vllm",
                snapshot,
                gpu_ids=[0],
                utilization=0.6,
            ),
            model_spec(
                "voxtral-realtime-4b",
                "voxtral-realtime",
                snapshot,
                gpu_ids=[0],
                utilization=0.5,
            ),
        ],
        allow_gpu_oversubscription=True,
    )
    report = run_checks(bundle)
    assert report.ok, [(c.name, c.message) for c in report.failures]
    warning = check_named(report, "Model manifest warnings")
    assert warning.ok and warning.warning
    assert "allowed by allow_gpu_oversubscription = true" in warning.message

    second_snapshot = make_snapshot(
        tmp_path / "snapshots", adapter="voxtral-vllm", name="voxtral-mini-2"
    )
    write_manifest(
        manifest_path,
        [
            model_spec(
                "model-a",
                "voxtral-vllm",
                snapshot,
                gpu_ids=[0, 1],
                tensor_parallel_size=2,
                utilization=0.6,
            ),
            model_spec(
                "model-b",
                "voxtral-vllm",
                second_snapshot,
                gpu_ids=[0],
                utilization=0.5,
            ),
        ],
    )
    report = run_checks(bundle)
    assert_failure(report, "Model manifest", "GPU 0 is oversubscribed", "1.10")

    fake_snapshot = make_snapshot(
        tmp_path / "snapshots", adapter="fake", name="fake-echo"
    )
    write_manifest(
        manifest_path,
        [model_spec("fake-echo", "fake", fake_snapshot, gpu_ids=[0])],
    )
    report = run_checks(bundle)
    assert_failure(
        report,
        "Supervisor worker image allowlist",
        "asr/worker-fake:0.1.0",
        "not included in the offline bundle",
        "rebuild the bundle",
    )

    write_manifest(
        manifest_path,
        [
            model_spec(
                "voxtral-mini-3b",
                "voxtral-vllm",
                snapshot,
                gpu_ids=[0],
            )
        ],
    )
    supervisor_path = bundle / "config" / "supervisor.toml"
    supervisor_path.write_text(
        supervisor_path.read_text(encoding="utf-8").replace(
            'voxtral-vllm = "asr/worker-vllm:0.35.0"',
            'voxtral-vllm = "asr/worker-vllm:9.9.9"',
        ),
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(
        report,
        "Supervisor worker image allowlist",
        "asr/worker-vllm:9.9.9",
        "not included in the offline bundle",
        "rebuild the bundle",
    )

    supervisor = tomllib.loads(
        (ROOT / "config" / "supervisor.example.toml").read_text(encoding="utf-8")
    )
    # Replace the allowlist table with only the fake adapter; voxtral-vllm is missing.
    text = (ROOT / "config" / "supervisor.example.toml").read_text(encoding="utf-8")
    start = text.index("[docker.images]")
    supervisor_path.write_text(
        text[:start] + '[docker.images]\nfake = "asr/worker-fake:0.1.0"\n',
        encoding="utf-8",
    )
    report = run_checks(bundle)
    assert_failure(
        report,
        "Supervisor worker image allowlist",
        "has no pinned image for it",
        "config/supervisor.toml",
    )
    assert supervisor["state"]["directory"] == "/var/lib/asr"


def test_preflight_validates_secret_file_permissions(bundle: Path) -> None:
    secrets_path = bundle / "config" / "secrets.toml"

    (bundle / "config" / "secrets.toml").unlink()
    report = run_checks(bundle)
    assert_failure(
        report,
        "Secrets file",
        "secrets.example.toml",
        "chown 10001:10001",
        "chmod 600",
    )

    write_secrets(secrets_path)
    report = run_checks(
        bundle,
        probes=StubProbes(
            stat_overrides={
                secrets_path: FileStat(
                    mode=0o600, uid=10001, gid=10001, is_regular=False
                )
            }
        ),
    )
    assert_failure(report, "Secrets file", "must be a regular file")

    report = run_checks(
        bundle,
        probes=StubProbes(
            stat_overrides={
                secrets_path: FileStat(
                    mode=0o600, uid=0, gid=0, is_regular=True
                )
            }
        ),
    )
    assert_failure(
        report, "Secrets file", "owned by UID 0", "expected 10001", "chown 10001:10001"
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            stat_overrides={
                secrets_path: FileStat(
                    mode=0o640, uid=10001, gid=10001, is_regular=True
                )
            }
        ),
    )
    assert_failure(
        report, "Secrets file", "allows group/other access", "chmod 600"
    )

    report = run_checks(
        bundle,
        probes=StubProbes(
            stat_overrides={
                secrets_path: FileStat(
                    mode=0o200, uid=10001, gid=10001, is_regular=True
                )
            }
        ),
    )
    assert_failure(report, "Secrets file", "not owner-readable", "chmod 600")

    report = run_checks(
        bundle,
        probes=StubProbes(
            stat_overrides={
                secrets_path: FileStat(
                    mode=0o400, uid=10001, gid=10001, is_regular=True
                )
            }
        ),
    )
    assert report.ok
    assert "mode 0400" in check_named(report, "Secrets file").message


def test_preflight_validates_secret_content_and_placeholders(bundle: Path) -> None:
    secrets_path = bundle / "config" / "secrets.toml"

    write_secrets(secrets_path, raw="not = [valid")
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "cannot parse")

    write_secrets(secrets_path, keys=[{"label": "api", "key": "replace-me"}])
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "placeholder", "strong random key")

    write_secrets(
        secrets_path,
        keys=[{"label": "api", "key": API_KEY_VALUE}],
        internal_token="replace-me-internal",
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "placeholder", "internal token")

    write_secrets(secrets_path, keys=[])
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "keys must be a non-empty list")

    write_secrets(
        secrets_path,
        keys=[
            {"label": "same", "key": API_KEY_VALUE},
            {"label": "same", "key": API_KEY_VALUE_2},
        ],
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "duplicate API key label")

    write_secrets(
        secrets_path,
        keys=[
            {"label": "one", "key": API_KEY_VALUE},
            {"label": "two", "key": API_KEY_VALUE},
        ],
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "must not share the same value")

    write_secrets(secrets_path, keys=[{"label": "one", "key": ""}])
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "must be a non-empty string")

    write_secrets(
        secrets_path,
        keys=[{"label": "one", "key": API_KEY_VALUE, "allowed_models": ["missing"]}],
    )
    report = run_checks(bundle)
    assert_failure(
        report, "Secrets file", "unknown model reference(s): missing"
    )

    write_secrets(
        secrets_path,
        keys=[
            {
                "label": "one",
                "key": API_KEY_VALUE,
                "allowed_models": ["Bad Model"],
            }
        ],
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "allowed_models", "allowed model")

    write_secrets(
        secrets_path,
        keys=[
            {
                "label": "one",
                "key": API_KEY_VALUE,
                "allowed_models": ["voxtral-realtime-4b"],
                "rate_limit_per_minute": 0,
            }
        ],
    )
    report = run_checks(bundle)
    assert_failure(
        report, "Secrets file", "rate_limit_per_minute must be an integer >= 1"
    )

    write_secrets(
        secrets_path,
        keys=[
            {
                "label": "one",
                "key": API_KEY_VALUE,
                "unexpected": "field",
            }
        ],
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "unknown field(s): 'unexpected'")

    write_secrets(
        secrets_path,
        keys=[
            {
                "label": "one",
                "key": API_KEY_VALUE,
                "allowed_models": ["voxtral-realtime-4b"],
            }
        ],
        admin={"label": "admin", "key": ADMIN_KEY_VALUE},
    )
    report = run_checks(bundle)
    assert report.ok, [(c.name, c.message) for c in report.failures]

    write_secrets(
        secrets_path,
        keys=[{"label": "one", "key": API_KEY_VALUE}],
        admin={"label": "admin", "key": "replace-me"},
    )
    report = run_checks(bundle)
    assert_failure(
        report, "Secrets file", "[admin] key still uses an example placeholder"
    )

    write_secrets(
        secrets_path,
        keys=[{"label": "one", "key": API_KEY_VALUE}],
        admin={"label": "admin", "key": ""},
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "[admin] key must be a non-empty string")

    write_secrets(
        secrets_path,
        raw=(
            "[api]\nkeys = [{ label = 'one', key = '"
            + API_KEY_VALUE
            + "' }]\n[worker]\ninternal_token = '"
            + INTERNAL_TOKEN_VALUE
            + "'\n[worker.extra]\nvalue = 'x'\n"
        ),
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "unknown field(s) in [worker]")

    write_secrets(
        secrets_path,
        raw=(
            "[api]\nkeys = [{ label = 'one', key = '"
            + API_KEY_VALUE
            + "' }]\n[worker]\ninternal_token = '"
            + INTERNAL_TOKEN_VALUE
            + "'\n[unexpected]\nvalue = 'x'\n"
        ),
    )
    report = run_checks(bundle)
    assert_failure(report, "Secrets file", "unknown top-level secrets field(s)")


def test_preflight_cli_flags_defaults_and_validation(
    bundle: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser(bundle)
    args = parser.parse_args(["--dry-run"])
    assert args.bundle_dir == bundle
    assert args.expected_gpus == 2
    assert args.min_free_disk_gb == DEFAULT_MIN_FREE_DISK_GB == 50.0
    assert args.expected_secrets_uid == 10001
    assert args.dry_run is True

    lines: list[str] = []
    assert (
        preflight_main(
            ["--bundle-dir", str(bundle), "--dry-run"],
            default_bundle_dir=bundle,
            printer=lines.append,
        )
        == 0
    )
    assert "Preflight passed:" in lines[-1]

    with pytest.raises(SystemExit) as excinfo:
        preflight_main(
            ["--bundle-dir", str(bundle), "--expected-gpus", "0"],
            default_bundle_dir=bundle,
        )
    assert excinfo.value.code == 2
    assert "--expected-gpus must be at least 1" in capsys.readouterr().err

    with pytest.raises(SystemExit) as excinfo:
        preflight_main(
            ["--bundle-dir", str(bundle), "--min-free-disk-gb", "-1"],
            default_bundle_dir=bundle,
        )
    assert excinfo.value.code == 2

    with pytest.raises(SystemExit) as excinfo:
        preflight_main(
            ["--bundle-dir", str(bundle), "--expected-secrets-uid", "-1"],
            default_bundle_dir=bundle,
        )
    assert excinfo.value.code == 2


def test_default_dry_run_probes_need_no_docker_or_gpu() -> None:
    probes = DryRunProbes(expected_gpus=2)
    assert "ID=ubuntu" in probes.read_text(Path("/etc/os-release"))
    assert probes.run(["docker", "version", "--format", "{{.Server.Version}}"]).returncode == 0
    gpu_query = probes.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    assert gpu_query.stdout.count("NVIDIA H200") == 2
    assert probes.disk_free_bytes(Path("/var/lib/asr")) == 2 * 1024**4
    assert probes.port_available("0.0.0.0", 8080) == (True, "")
