from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from asr_deploy.bundle import ImageSpec, assemble_bundle

ROOT = Path(__file__).resolve().parents[1]

API_KEY_VALUE = "test-api-key-0123456789abcdef0123456789abcdef"
API_KEY_VALUE_2 = "test-api-key-2-0123456789abcdef0123456789abcdef"
INTERNAL_TOKEN_VALUE = "test-internal-token-0123456789abcdef0123456789abcdef"
ADMIN_KEY_VALUE = "test-admin-key-0123456789abcdef0123456789abcdef"

ADAPTER_SNAPSHOT_FILES: dict[str, tuple[str, ...]] = {
    "fake": (),
    "fihria": (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ),
    "moulsot": (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "added_tokens.json",
        "model.safetensors",
    ),
    "voxtral-vllm": ("config.json", "params.json", "tekken.json", "model.safetensors"),
    "voxtral-realtime": (
        "config.json",
        "params.json",
        "tekken.json",
        "model.safetensors",
    ),
    "hf-generic": (
        "config.json",
        "tokenizer.json",
        "processor_config.json",
        "model.safetensors",
    ),
}


def fake_image_provider(spec: ImageSpec, destination: Path) -> None:
    payload = b"fake compressed image for " + spec.image.encode("utf-8")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(gzip.compress(payload, mtime=0))


def make_bundle(tmp_path: Path, name: str = "bundle") -> Path:
    bundle = tmp_path / name
    assemble_bundle(ROOT, bundle, image_provider=fake_image_provider)
    return bundle


def write_default_configs(bundle: Path) -> None:
    config = bundle / "config"
    for name in ("gateway", "supervisor", "models"):
        source = config / f"{name}.example.toml"
        (config / f"{name}.toml").write_text(
            source.read_text(encoding="utf-8"), encoding="utf-8"
        )
    write_secrets(config / "secrets.toml")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        if not value:
            return "[]"
        if all(isinstance(item, str) for item in value):
            return "[" + ", ".join(json.dumps(item) for item in value) + "]"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in value):
            return "[" + ", ".join(str(item) for item in value) + "]"
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        return (
            "{ "
            + ", ".join(f"{key} = {_toml_value(item)}" for key, item in value.items())
            + " }"
        )
    raise TypeError(f"unsupported TOML test value: {value!r}")


def write_secrets(
    path: Path,
    *,
    keys: list[dict[str, Any]] | None = None,
    internal_token: str = INTERNAL_TOKEN_VALUE,
    admin: dict[str, Any] | None = None,
    raw: str | None = None,
) -> Path:
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
        return path
    if keys is None:
        keys = [{"label": "tests", "key": API_KEY_VALUE}]
    lines = ["[api]", "keys = ["]
    for key in keys:
        fields = ", ".join(f"{name} = {_toml_value(value)}" for name, value in key.items())
        lines.append(f"  {{ {fields} }},")
    lines.extend(["]", "", "[worker]", f"internal_token = {_toml_value(internal_token)}"])
    if admin is not None:
        lines.extend(["", "[admin]"])
        for name, value in admin.items():
            lines.append(f"{name} = {_toml_value(value)}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def ready_bundle(tmp_path: Path, name: str = "bundle") -> Path:
    bundle = make_bundle(tmp_path, name)
    write_default_configs(bundle)
    return bundle


def make_snapshot(
    root: Path,
    *,
    adapter: str = "voxtral-realtime",
    name: str = "snapshot",
) -> Path:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ADAPTER_SNAPSHOT_FILES[adapter]:
        target = directory / filename
        if filename.endswith(".safetensors"):
            target.write_bytes(b"fake-safetensors")
        else:
            target.write_text("{}", encoding="utf-8")
    return directory


def model_spec(
    model_id: str,
    adapter: str,
    path: Path,
    *,
    enabled: bool = True,
    gpu_ids: list[int] | None = None,
    utilization: float = 0.2,
    tensor_parallel_size: int = 1,
    aliases: list[str] | None = None,
    preload: bool = False,
    capabilities: dict[str, bool] | None = None,
    adapter_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "id": model_id,
        "enabled": enabled,
        "adapter": adapter,
        "path": str(path),
        "gpu_ids": [0] if gpu_ids is None else gpu_ids,
        "gpu_memory_utilization": utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "preload": preload,
    }
    if aliases is not None:
        spec["aliases"] = aliases
    if capabilities is not None:
        spec["capabilities"] = capabilities
    if adapter_options is not None:
        spec["adapter_options"] = adapter_options
    return spec


def write_manifest(
    path: Path,
    models: list[dict[str, Any]],
    *,
    allow_gpu_oversubscription: bool = False,
) -> Path:
    lines = [
        "allow_gpu_oversubscription = "
        + ("true" if allow_gpu_oversubscription else "false"),
        "",
    ]
    for model in models:
        lines.append("[[models]]")
        for name, value in model.items():
            lines.append(f"{name} = {_toml_value(value)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def tree_fingerprint(root: Path) -> dict[str, tuple[int, str]]:
    result: dict[str, tuple[int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            data = path.read_bytes()
            result[rel] = (len(data), hashlib.sha256(data).hexdigest())
    return result
