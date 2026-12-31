from __future__ import annotations

import ast
import importlib.util
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SCRIPT = ROOT / "scripts" / "launch_stack.py"
ENABLED_MODELS = (
    "fihria-asr-1.7b",
    "moulsot-0.3",
    "voxtral-realtime-4b",
    "voxtral-realtime-4b-arabic",
)


def _load_launch_stack() -> Any:
    spec = importlib.util.spec_from_file_location("asr_launch_stack_test", LAUNCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch_stack = _load_launch_stack()


def _toml_scalar(value: int | str | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return str(value)


def _write_stack_toml(
    path: Path,
    *,
    api_port: int | str | bool = 1111,
    ops_port: int | str | bool = 1112,
    models_dir: int | str | bool = "models",
) -> None:
    path.write_text(
        "# Single source of truth for the offline ASR stack.\n"
        "[gateway]\n"
        f"api_port = {_toml_scalar(api_port)}\n"
        f"ops_port = {_toml_scalar(ops_port)}\n\n"
        "[paths]\n"
        f"models_dir = {_toml_scalar(models_dir)}\n",
        encoding="utf-8",
    )


def _make_stack_root(
    base: Path,
    *,
    api_port: int = 1111,
    ops_port: int = 1112,
    models_dir: str = "models",
) -> tuple[Path, str]:
    root = base / "stack"
    templates = root / "templates"
    templates.mkdir(parents=True)
    for name in (
        "gateway.toml",
        "supervisor.toml",
        "models.toml",
        "compose.runtime.yaml",
    ):
        shutil.copyfile(ROOT / "templates" / name, templates / name)
    _write_stack_toml(
        root / "stack.toml",
        api_port=api_port,
        ops_port=ops_port,
        models_dir=models_dir,
    )
    resolved_models = Path(models_dir)
    if not resolved_models.is_absolute():
        resolved_models = root / resolved_models
    for model_id in ENABLED_MODELS:
        (resolved_models / model_id).mkdir(parents=True, exist_ok=True)
    return root, models_dir


def test_load_stack_config_valid_and_invalid(tmp_path: Path) -> None:
    root = tmp_path / "valid"
    root.mkdir()
    _write_stack_toml(root / "stack.toml", models_dir="existing-models")
    config = launch_stack._load_stack_config(root)
    assert config.api_port == 1111
    assert config.ops_port == 1112
    assert config.models_dir == (root / "existing-models").resolve()

    external = tmp_path / "external-models"
    external.mkdir()
    _write_stack_toml(root / "stack.toml", models_dir=str(external))
    assert launch_stack._load_stack_config(root).models_dir == external.resolve()

    cases = [
        ("missing", None, "missing required stack.toml"),
        (
            "malformed",
            "[gateway\napi_port = 1111\n",
            "cannot parse stack.toml",
        ),
        (
            "missing-gateway",
            'api_port = 1111\nops_port = 1112\n[paths]\nmodels_dir = "models"\n',
            "missing the \\[gateway\\] table",
        ),
        (
            "missing-port-key",
            '[gateway]\napi_port = 1111\n[paths]\nmodels_dir = "models"\n',
            "missing ops_port",
        ),
        (
            "string-port",
            '[gateway]\napi_port = "1111"\nops_port = 1112\n[paths]\nmodels_dir = "models"\n',
            "api_port must be an integer",
        ),
        (
            "bool-port",
            "[gateway]\napi_port = true\nops_port = 1112\n[paths]\nmodels_dir = \"models\"\n",
            "api_port must be an integer",
        ),
        (
            "zero-port",
            '[gateway]\napi_port = 0\nops_port = 1112\n[paths]\nmodels_dir = "models"\n',
            "api_port must be between 1 and 65535",
        ),
        (
            "too-high-port",
            '[gateway]\napi_port = 1111\nops_port = 65536\n[paths]\nmodels_dir = "models"\n',
            "ops_port must be between 1 and 65535",
        ),
        (
            "equal-ports",
            '[gateway]\napi_port = 1111\nops_port = 1111\n[paths]\nmodels_dir = "models"\n',
            "must be distinct",
        ),
        (
            "missing-paths",
            "[gateway]\napi_port = 1111\nops_port = 1112\n",
            "missing the \\[paths\\] table",
        ),
        (
            "empty-models-dir",
            '[gateway]\napi_port = 1111\nops_port = 1112\n[paths]\nmodels_dir = " "\n',
            "models_dir must be a non-empty string",
        ),
        (
            "non-string-models-dir",
            "[gateway]\napi_port = 1111\nops_port = 1112\n[paths]\nmodels_dir = 5\n",
            "models_dir must be a non-empty string",
        ),
    ]
    for name, content, expected in cases:
        case_root = tmp_path / name
        case_root.mkdir()
        if content is not None:
            (case_root / "stack.toml").write_text(content, encoding="utf-8")
        with pytest.raises(launch_stack.LaunchError, match=expected):
            launch_stack._load_stack_config(case_root)


def test_changing_only_stack_toml_ports_and_models_dir_changes_rendered_values(
    tmp_path: Path,
) -> None:
    root, _ = _make_stack_root(tmp_path)
    config = launch_stack._load_stack_config(root)
    rendered = launch_stack._verify_template_contents(root, config)

    gateway = tomllib.loads(rendered["gateway.toml"])
    assert gateway["server"]["port"] == 1111
    assert gateway["ops"]["port"] == 1112
    assert gateway["state"]["directory"] == str(root / "state")

    compose = rendered["compose.runtime.yaml"]
    assert "@" not in compose
    assert '--ops-port\n      - "1112"' in compose
    assert '"1111:1111"' in compose
    assert '"127.0.0.1:1112:1112"' in compose
    assert "http://127.0.0.1:1112/readyz" in compose
    # Docker only publishes ports through a non-internal network with a
    # gateway, so the gateway must be attached to asr_edge as well.
    assert "- asr_edge" in compose
    assert "asr_edge:" in compose
    assert f"{root / 'state'}:{root / 'state'}" in compose
    assert f"{root / 'models'}:{root / 'models'}:ro" in compose
    assert (
        f"{root / 'config' / 'gateway.toml'}:/etc/asr/gateway.toml:ro"
    ) in compose
    assert (
        f"{root / 'config' / 'supervisor.toml'}:/etc/asr/supervisor.toml:ro"
    ) in compose
    assert f"{root / 'models' / 'fihria-asr-1.7b'}" in rendered["models.toml"]

    _write_stack_toml(
        root / "stack.toml",
        api_port=2222,
        ops_port=2223,
        models_dir="existing-models",
    )
    existing_models = root / "existing-models"
    for model_id in ENABLED_MODELS:
        (existing_models / model_id).mkdir(parents=True, exist_ok=True)
    config = launch_stack._load_stack_config(root)
    rendered = launch_stack._verify_template_contents(root, config)

    gateway = tomllib.loads(rendered["gateway.toml"])
    assert gateway["server"]["port"] == 2222
    assert gateway["ops"]["port"] == 2223
    compose = rendered["compose.runtime.yaml"]
    assert "@" not in compose
    assert '--ops-port\n      - "2223"' in compose
    assert '"2222:2222"' in compose
    assert '"127.0.0.1:2223:2223"' in compose
    assert "http://127.0.0.1:2223/readyz" in compose
    assert f"{existing_models}:{existing_models}:ro" in compose
    assert f"{existing_models / 'moulsot-0.3'}" in rendered["models.toml"]
    assert '"1111:1111"' not in compose
    assert '"127.0.0.1:1112:1112"' not in compose
    assert "http://127.0.0.1:1112/readyz" not in compose

    launch_stack._verify_models(config, rendered["models.toml"], printer=lambda _line: None)
    launch_stack._render_runtime_files(root, rendered, printer=lambda _line: None)
    assert launch_stack._load_stack_config(root).api_port == 2222
    written_gateway = tomllib.loads(
        (root / "config" / "gateway.toml").read_text(encoding="utf-8")
    )
    assert written_gateway["server"]["port"] == 2222
    assert written_gateway["ops"]["port"] == 2223
    assert '--ops-port\n      - "2223"' in (
        root / "compose.runtime.yaml"
    ).read_text(encoding="utf-8")

    secrets_path = root / "config" / "secrets.toml"
    secrets_document = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
    assert secrets_document["api"]["keys"][0]["label"] == "default"
    assert secrets_document["api"]["keys"][0]["key"]
    assert secrets_document["worker"]["internal_token"]
    assert secrets_document["admin"]["label"] == "admin"
    assert secrets_document["admin"]["key"]
    original_secrets = secrets_path.read_text(encoding="utf-8")
    launch_stack._render_runtime_files(root, rendered, printer=lambda _line: None)
    assert secrets_path.read_text(encoding="utf-8") == original_secrets


def test_generated_secrets_include_private_admin_bootstrap_and_preserve_existing(
    tmp_path: Path,
) -> None:
    import stat

    root, _ = _make_stack_root(tmp_path)
    config = launch_stack._load_stack_config(root)
    rendered = launch_stack._verify_template_contents(root, config)
    lines: list[str] = []
    launch_stack._render_runtime_files(root, rendered, printer=lines.append)
    secrets_path = root / "config" / "secrets.toml"
    assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600
    document = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
    admin_key = document["admin"]["key"]
    assert document["admin"]["label"] == "admin"
    assert len(admin_key) >= 40
    assert all(admin_key not in line for line in lines)
    assert "replace-me" not in secrets_path.read_text(encoding="utf-8")
    assert admin_key != document["api"]["keys"][0]["key"]
    assert admin_key != document["worker"]["internal_token"]

    existing = (
        "[api]\n"
        'keys = [{ label = "default", key = "existing-api-key" }]\n'
        "\n[worker]\n"
        'internal_token = "existing-worker-token"\n'
    )
    secrets_path.write_text(existing, encoding="utf-8")
    launch_stack._render_runtime_files(root, rendered, printer=lines.append)
    assert secrets_path.read_text(encoding="utf-8") == existing
    assert "admin" not in tomllib.loads(secrets_path.read_text(encoding="utf-8"))


def test_rendered_port_mismatch_is_rejected(tmp_path: Path) -> None:
    root, _ = _make_stack_root(tmp_path / "gateway")
    gateway_template = root / "templates" / "gateway.toml"
    gateway_template.write_text(
        gateway_template.read_text(encoding="utf-8").replace(
            "port = @API_PORT@", "port = 9999"
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        launch_stack.LaunchError, match="does not match stack.toml api_port"
    ):
        launch_stack._verify_template_contents(
            root, launch_stack._load_stack_config(root)
        )

    root, _ = _make_stack_root(tmp_path / "compose")
    compose_template = root / "templates" / "compose.runtime.yaml"
    compose_template.write_text(
        compose_template.read_text(encoding="utf-8").replace(
            "127.0.0.1:@OPS_PORT@/readyz", "127.0.0.1:9999/readyz"
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        launch_stack.LaunchError, match="healthcheck URL does not match"
    ):
        launch_stack._verify_template_contents(
            root, launch_stack._load_stack_config(root)
        )


def test_gateway_without_asr_edge_attachment_is_rejected(tmp_path: Path) -> None:
    root, _ = _make_stack_root(tmp_path)
    compose_template = root / "templates" / "compose.runtime.yaml"
    compose_template.write_text(
        compose_template.read_text(encoding="utf-8").replace(
            "      - asr_edge\n", "", 1
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        launch_stack.LaunchError,
        match="missing expected content: .*asr_edge",
    ):
        launch_stack._verify_template_contents(
            root, launch_stack._load_stack_config(root)
        )


def test_missing_published_port_is_reported_before_readiness_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _make_stack_root(tmp_path)
    config = launch_stack._load_stack_config(root)
    results = [
        subprocess.CompletedProcess(
            ["docker", "compose", "port", "gateway", str(config.api_port)],
            0,
            "0.0.0.0:1111\n",
            "",
        ),
        subprocess.CompletedProcess(
            ["docker", "compose", "port", "gateway", str(config.ops_port)],
            1,
            "",
            "no public port published",
        ),
    ]
    monkeypatch.setattr(
        launch_stack.subprocess, "run", lambda *_args, **_kwargs: results.pop(0)
    )
    with pytest.raises(
        launch_stack.LaunchError,
        match=rf"did not publish host port\(s\): {config.ops_port}",
    ):
        launch_stack._verify_published_ports(root, config)


def test_unexpanded_placeholder_is_rejected(tmp_path: Path) -> None:
    root, _ = _make_stack_root(tmp_path)
    models_template = root / "templates" / "models.toml"
    models_template.write_text(
        'path = "@MODELS_DIR@/models"\nunknown = "@OTHER@"\n',
        encoding="utf-8",
    )
    with pytest.raises(
        launch_stack.LaunchError, match="unexpanded placeholder @OTHER@"
    ):
        launch_stack._verify_template_contents(
            root, launch_stack._load_stack_config(root)
        )


def test_missing_existing_model_snapshot_is_rejected(tmp_path: Path) -> None:
    root, _ = _make_stack_root(tmp_path)
    config = launch_stack._load_stack_config(root)
    rendered = launch_stack._verify_template_contents(root, config)
    shutil.rmtree(config.models_dir / "moulsot-0.3")
    with pytest.raises(
        launch_stack.LaunchError, match="existing model snapshot directory missing"
    ):
        launch_stack._verify_models(
            config, rendered["models.toml"], printer=lambda _line: None
        )


def test_required_images_includes_enabled_worker_images(tmp_path: Path) -> None:
    root, _ = _make_stack_root(tmp_path)
    config = launch_stack._load_stack_config(root)
    rendered = launch_stack._verify_template_contents(root, config)
    assert launch_stack._required_images(rendered) == [
        "asr-gateway:0.1.0",
        "asr-supervisor:0.1.0",
        "asr/worker-qwen-hf:0.1.0",
        "asr/worker-transformers5:0.1.0",
    ]


def test_wait_for_ready_polls_and_times_out() -> None:
    attempts = iter(["unreachable: refused", "HTTP 503", None])
    launch_stack._wait_for_ready(
        "http://127.0.0.1:1112/readyz",
        timeout=10,
        probe=lambda _url: next(attempts),
        sleep=lambda _seconds: None,
        clock=iter([0.0, 1.0, 2.0]).__next__,
    )

    with pytest.raises(launch_stack.LaunchError, match="within 5s"):
        launch_stack._wait_for_ready(
            "http://127.0.0.1:1112/readyz",
            timeout=5,
            probe=lambda _url: "unreachable: refused",
            sleep=lambda _seconds: None,
            clock=iter([0.0, 6.0]).__next__,
        )


def test_launch_stack_script_parses_and_help_mentions_stack_toml() -> None:
    source = LAUNCH_SCRIPT.read_text(encoding="utf-8")
    ast.parse(source, filename=str(LAUNCH_SCRIPT))
    result = subprocess.run(
        [sys.executable, str(LAUNCH_SCRIPT), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert "--stack-root" in result.stdout
    assert "stack.toml" in result.stdout
