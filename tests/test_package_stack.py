from __future__ import annotations

import hashlib
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SCRIPT = ROOT / "scripts" / "package_stack.py"
LAUNCH_SCRIPT = ROOT / "scripts" / "launch_stack.py"
PACKAGE_NAME = "asr-server"
ENABLED_MODELS = (
    "fihria-asr-1.7b",
    "moulsot-0.3",
    "voxtral-realtime-4b",
    "voxtral-realtime-4b-arabic",
)
EXPECTED_ARCHIVE_NAMES = {
    "asr-server",
    "asr-server/config",
    "asr-server/config/secrets.toml",
    "asr-server/launch_stack.py",
    "asr-server/models",
    "asr-server/stack.toml",
    "asr-server/templates",
    "asr-server/templates/compose.runtime.yaml",
    "asr-server/templates/gateway.toml",
    "asr-server/templates/models.toml",
    "asr-server/templates/supervisor.toml",
}


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PACKAGE_SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _archive_digest(stdout: str) -> str:
    for line in stdout.splitlines():
        if line.startswith("SHA-256: "):
            return line.split(": ", 1)[1].strip()
    raise AssertionError(f"missing SHA-256 output in {stdout!r}")


def test_package_layout_archive_and_deterministic_rebuild(tmp_path: Path) -> None:
    output = tmp_path / "asr-server"
    archive = tmp_path / "asr-stack-code.tar.gz"
    result = _run("--output", str(output), "--archive", str(archive))
    assert result.returncode == 0, result.stderr
    expected_entries = {
        "config",
        "config/secrets.toml",
        "launch_stack.py",
        "models",
        "stack.toml",
        "templates",
        "templates/compose.runtime.yaml",
        "templates/gateway.toml",
        "templates/models.toml",
        "templates/supervisor.toml",
    }
    actual_entries = {
        path.relative_to(output).as_posix() for path in output.rglob("*")
    }
    assert actual_entries == expected_entries
    assert (output / "models").is_dir()
    assert not any((output / "models").iterdir())
    assert (output / "launch_stack.py").read_bytes() == LAUNCH_SCRIPT.read_bytes()
    assert (output / "stack.toml").read_bytes() == (ROOT / "stack.toml").read_bytes()
    for name in (
        "compose.runtime.yaml",
        "gateway.toml",
        "models.toml",
        "supervisor.toml",
    ):
        assert (output / "templates" / name).read_bytes() == (
            ROOT / "templates" / name
        ).read_bytes()

    secrets_path = output / "config" / "secrets.toml"
    assert stat.S_IMODE(secrets_path.stat().st_mode) == 0o600
    secrets_text = secrets_path.read_text(encoding="utf-8")
    secrets = tomllib.loads(secrets_text)
    assert secrets["api"]["keys"][0]["label"] == "default"
    assert secrets["api"]["keys"][0]["key"]
    assert secrets["worker"]["internal_token"]
    assert secrets["admin"]["label"] == "admin"
    assert len(secrets["admin"]["key"]) >= 40
    assert secrets["admin"]["key"] not in result.stdout
    assert secrets["admin"]["key"] != secrets["api"]["keys"][0]["key"]
    assert "replace-me" not in secrets_text
    for rel in ("launch_stack.py", "stack.toml"):
        assert stat.S_IMODE((output / rel).stat().st_mode) == 0o644

    with tarfile.open(archive, "r:gz") as handle:
        members = handle.getmembers()
        assert {member.name for member in members} == EXPECTED_ARCHIVE_NAMES
        for member in members:
            assert member.mtime == 0
            assert (member.uid, member.gid) == (0, 0)
            assert (member.uname, member.gname) == ("", "")
            if member.name.endswith("secrets.toml"):
                assert member.mode == 0o600
            elif member.isdir():
                assert member.mode == 0o755
            else:
                assert member.mode == 0o644
        secrets_member = handle.getmember("asr-server/config/secrets.toml")
        extracted = handle.extractfile(secrets_member)
        assert extracted is not None
        assert extracted.read().decode("utf-8") == secrets_text

    digest = _archive_digest(result.stdout)
    assert digest == hashlib.sha256(archive.read_bytes()).hexdigest()

    rebuilt_archive = tmp_path / "rebuilt.tar.gz"
    result = _run(
        "--output",
        str(output),
        "--force",
        "--archive",
        str(rebuilt_archive),
    )
    assert result.returncode == 0, result.stderr
    assert rebuilt_archive.read_bytes() == archive.read_bytes()
    assert secrets_path.read_text(encoding="utf-8") == secrets_text

    fixed_secrets = tmp_path / "secrets.toml"
    shutil.copyfile(secrets_path, fixed_secrets)
    fresh_output = tmp_path / "fresh" / "asr-server"
    fresh_archive = tmp_path / "fresh.tar.gz"
    result = _run(
        "--output",
        str(fresh_output),
        "--secrets-file",
        str(fixed_secrets),
        "--archive",
        str(fresh_archive),
    )
    assert result.returncode == 0, result.stderr
    assert fresh_archive.read_bytes() == archive.read_bytes()

    for model_id in ENABLED_MODELS:
        (output / "models" / model_id).mkdir()
    verify = subprocess.run(
        [
            sys.executable,
            str(output / "launch_stack.py"),
            "--stack-root",
            str(output),
            "--verify-only",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert verify.returncode == 0, verify.stderr
    assert "Existing model snapshots present: 4 enabled" in verify.stdout


def test_force_preserves_or_overrides_secrets_and_protects_models(
    tmp_path: Path,
) -> None:
    output = tmp_path / PACKAGE_NAME
    result = _run("--output", str(output))
    assert result.returncode == 0, result.stderr
    secrets_path = output / "config" / "secrets.toml"

    preserved = (
        "# operator preserve\n"
        "[api]\n"
        'keys = [{ label = "default", key = "preserved-api-key" }]\n'
        "\n[worker]\n"
        'internal_token = "preserved-worker-token"\n'
    )
    secrets_path.write_text(preserved, encoding="utf-8")
    result = _run("--output", str(output), "--force")
    assert result.returncode == 0, result.stderr
    assert secrets_path.read_text(encoding="utf-8") == preserved

    replacement = tmp_path / "replacement-secrets.toml"
    replacement_text = (
        "[api]\n"
        'keys = [{ label = "default", key = "replacement-api-key" }]\n'
        "\n[worker]\n"
        'internal_token = "replacement-worker-token"\n'
    )
    replacement.write_text(replacement_text, encoding="utf-8")
    result = _run(
        "--output",
        str(output),
        "--force",
        "--secrets-file",
        str(replacement),
    )
    assert result.returncode == 0, result.stderr
    assert secrets_path.read_text(encoding="utf-8") == replacement_text

    invalid = tmp_path / "invalid-secrets.toml"
    invalid.write_text("[api]\nkeys = []\n", encoding="utf-8")
    result = _run(
        "--output",
        str(tmp_path / "invalid-output"),
        "--secrets-file",
        str(invalid),
    )
    assert result.returncode == 1
    assert "at least one [api].keys entry" in result.stderr

    invalid_admin = tmp_path / "invalid-admin-secrets.toml"
    invalid_admin.write_text(
        "[api]\nkeys = [{ label = \"default\", key = \"api-key\" }]\n"
        "[worker]\ninternal_token = \"worker-token\"\n"
        "[admin]\nlabel = \"admin\"\n",
        encoding="utf-8",
    )
    result = _run(
        "--output",
        str(tmp_path / "invalid-admin-output"),
        "--secrets-file",
        str(invalid_admin),
    )
    assert result.returncode == 1
    assert "[admin].key must be a non-empty string" in result.stderr

    (output / "stray.txt").write_text("stray\n", encoding="utf-8")
    result = _run("--output", str(output))
    assert result.returncode == 1
    assert "pass --force" in result.stderr
    result = _run("--output", str(output), "--force")
    assert result.returncode == 0, result.stderr
    assert not (output / "stray.txt").exists()

    (output / "models" / "keep-me").mkdir()
    result = _run("--output", str(output), "--force")
    assert result.returncode == 1
    assert "models/ is not empty" in result.stderr
