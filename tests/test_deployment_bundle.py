from __future__ import annotations

import gzip
import io
import json
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from asr_deploy.bundle import (
    BUNDLE_MANIFEST_NAME,
    CHECKSUM_MANIFEST_NAME,
    IMAGES,
    BundleError,
    ImageSpec,
    assemble_bundle,
    build_images,
    build_offline_bundle_main,
    create_bundle_archive,
    docker_build_commands,
    export_image_archive,
    required_source_files,
    verify_bundle,
    verify_bundle_archive,
    verify_bundle_main,
)
from asr_deploy.common import sha256_file
from tests.deployment_support import ROOT, fake_image_provider, make_bundle


@pytest.fixture()
def bundle(tmp_path: Path) -> Path:
    return make_bundle(tmp_path)


def test_assemble_bundle_layout_manifest_checksums_and_archive(
    tmp_path: Path, bundle: Path
) -> None:
    manifest = verify_bundle(bundle)
    assert manifest["format_version"] == 1
    assert manifest["version"] == "0.1.0"
    assert manifest["python_minimum"] == "3.12"
    assert manifest["compose"] == "compose.yaml"
    assert manifest["checksum_manifest"] == CHECKSUM_MANIFEST_NAME
    assert manifest["name"] == "asr-offline-bundle"

    assert (bundle / "compose.yaml").read_text(encoding="utf-8") == (
        ROOT / "compose.prod.yaml"
    ).read_text(encoding="utf-8")
    assert sorted(path.name for path in (bundle / "config").iterdir()) == [
        "gateway.example.toml",
        "models.example.toml",
        "secrets.example.toml",
        "supervisor.example.toml",
    ]
    assert (bundle / "docs" / "deployment.md").is_file()
    assert (bundle / "docs" / "adr").is_dir()
    assert (bundle / "lib" / "asr_deploy" / "preflight.py").is_file()
    assert (bundle / "lib" / "asr_deploy" / "smoke.py").is_file()
    assert (bundle / "lib" / "asr_deploy" / "loadtest.py").is_file()
    assert (bundle / "lib" / "asr_gateway" / "manifest.py").is_file()
    assert stat.S_IMODE((bundle / "scripts" / "preflight.py").stat().st_mode) == 0o755
    assert stat.S_IMODE((bundle / "scripts" / "smoke_models.py").stat().st_mode) == 0o755
    assert stat.S_IMODE((bundle / "scripts" / "load_test.py").stat().st_mode) == 0o755
    assert stat.S_IMODE((bundle / "compose.yaml").stat().st_mode) == 0o644
    assert (bundle / "fixtures" / "audio" / "manifest.json").is_file()
    assert (bundle / "fixtures" / "audio" / "PROVENANCE.md").is_file()
    for name in ("en.wav", "fr.wav", "ar.wav"):
        assert (bundle / "fixtures" / "audio" / name).read_bytes() == (
            ROOT / "fixtures" / "audio" / name
        ).read_bytes()

    images = manifest["images"]
    assert len(images) == len(IMAGES) == 5
    by_key = {entry["key"]: entry for entry in images}
    for spec in IMAGES:
        entry = by_key[spec.key]
        archive = bundle / "images" / spec.archive_name
        assert entry["image"] == spec.image
        assert entry["file"] == f"images/{spec.archive_name}"
        assert entry["sha256"] == sha256_file(archive)
        assert entry["bytes"] == archive.stat().st_size
        assert archive.read_bytes()[:2] == b"\x1f\x8b"
        assert archive.name.endswith(".tar.gz")

    checksum_lines = (bundle / CHECKSUM_MANIFEST_NAME).read_text(
        encoding="utf-8"
    ).splitlines()
    listed: dict[str, str] = {}
    for line in checksum_lines:
        digest, rel = line.split("  ", 1)
        assert len(digest) == 64
        listed[rel] = digest
    actual_files = {
        path.relative_to(bundle).as_posix()
        for path in bundle.rglob("*")
        if path.is_file()
    }
    assert set(listed) == actual_files - {CHECKSUM_MANIFEST_NAME}
    for rel, digest in listed.items():
        assert sha256_file(bundle / rel) == digest

    archive = tmp_path / "bundle.tar.gz"
    archive_lines: list[str] = []
    create_bundle_archive(bundle, archive, printer=archive_lines.append)
    names = verify_bundle_archive(archive)
    assert archive_lines[0].startswith("Packing bundle archive ")
    assert archive_lines[-1].startswith("Bundle archive created: ")
    assert all(name.startswith("bundle/") for name in names)
    assert f"bundle/{BUNDLE_MANIFEST_NAME}" in names
    assert "bundle/images/asr_worker-vllm_0.35.0.tar.gz" in names
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(extract_dir, filter="data")
    verify_bundle(extract_dir / "bundle")

    plain_archive = tmp_path / "bundle.tar"
    create_bundle_archive(bundle, plain_archive)
    verify_bundle_archive(plain_archive)


def test_bundle_output_path_is_configurable_and_force_replaces(
    tmp_path: Path,
) -> None:
    output = tmp_path / "custom" / "release-bundle"
    result = assemble_bundle(
        ROOT,
        output,
        image_provider=fake_image_provider,
        version="9.9.9",
        build_metadata={"source_repository": "asr-server"},
    )
    assert result.output_dir == output.resolve()
    assert result.image_bytes > 0
    assert result.manifest["version"] == "9.9.9"
    assert result.manifest["build_metadata"] == {"source_repository": "asr-server"}
    verify_bundle(output)

    marker = output / "marker.txt"
    marker.write_text("stale", encoding="utf-8")
    with pytest.raises(BundleError, match="not empty"):
        assemble_bundle(ROOT, output, image_provider=fake_image_provider)
    assemble_bundle(
        ROOT,
        output,
        image_provider=fake_image_provider,
        version="10.0.0",
        force=True,
    )
    assert not marker.exists()
    verify_bundle(output)

    existing_file = tmp_path / "existing-file"
    existing_file.write_text("x", encoding="utf-8")
    with pytest.raises(BundleError, match="not a directory"):
        assemble_bundle(
            ROOT, existing_file, image_provider=fake_image_provider
        )


def test_bundle_builder_rejects_bad_image_provider_outputs(
    tmp_path: Path,
) -> None:
    def missing(spec: ImageSpec, destination: Path) -> None:
        return None

    with pytest.raises(BundleError, match="did not create archive"):
        assemble_bundle(
            ROOT,
            tmp_path / "missing",
            image_provider=missing,
        )
    assert not (tmp_path / "missing").exists()

    def empty(spec: ImageSpec, destination: Path) -> None:
        destination.write_bytes(b"")

    with pytest.raises(BundleError, match="not gzip-compressed"):
        assemble_bundle(
            ROOT,
            tmp_path / "empty",
            image_provider=empty,
        )

    def uncompressed(spec: ImageSpec, destination: Path) -> None:
        destination.write_bytes(b"not gzip")

    with pytest.raises(BundleError, match="not gzip-compressed"):
        assemble_bundle(
            ROOT,
            tmp_path / "plain",
            image_provider=uncompressed,
        )


@pytest.mark.parametrize(
    ("relative_path", "reason"),
    [
        ("config/gateway.toml", "concrete configuration or secrets file"),
        ("config/models.toml", "concrete configuration or secrets file"),
        ("config/secrets.toml", "concrete configuration or secrets file"),
        ("state/jobs.sqlite3", "state/model/weights directory"),
        ("models/model.safetensors", "state/model/weights directory"),
        ("snapshots/model.json", "state/model/weights directory"),
        ("weights/part.bin", "state/model/weights directory"),
        ("model.safetensors", "weight/audio/state artifact"),
        ("model.gguf", "weight/audio/state artifact"),
        ("clip.wav", "weight/audio/state artifact"),
        (".env", "secrets/environment file"),
        (".env.production", "secrets/environment file"),
        ("jobs.sqlite3", "runtime state database"),
        ("jobs.db", "runtime state database"),
    ],
)
def test_bundle_verification_rejects_state_secrets_and_weights(
    bundle: Path, relative_path: str, reason: str
) -> None:
    target = bundle / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"forbidden")
    with pytest.raises(BundleError) as excinfo:
        verify_bundle(bundle)
    assert relative_path in str(excinfo.value)
    assert reason in str(excinfo.value)


def test_bundle_verification_allows_only_bundled_fixture_wavs(
    bundle: Path,
) -> None:
    # Exact bundled fixture paths are allowed (already present in the bundle);
    # any other audio path remains forbidden.
    for allowed in ("fixtures/audio/en.wav", "fixtures/audio/fr.wav", "fixtures/audio/ar.wav"):
        assert (bundle / allowed).is_file()
        verify_bundle(bundle)

    for forbidden in (
        "fixtures/audio/extra.wav",
        "fixtures/audio/nested/en.wav",
        "fixtures/other/en.wav",
        "docs/audio/en.wav",
    ):
        target = bundle / forbidden
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"forbidden")
        with pytest.raises(BundleError) as excinfo:
            verify_bundle(bundle)
        assert forbidden in str(excinfo.value)
        assert "weight/audio/state artifact" in str(excinfo.value)
        target.unlink()


def test_bundle_verification_allows_operator_configs_only_when_requested(
    bundle: Path,
) -> None:
    (bundle / "config" / "gateway.toml").write_text("[server]\n", encoding="utf-8")
    (bundle / "config" / "secrets.toml").write_text(
        "[api]\nkeys = []\n", encoding="utf-8"
    )
    with pytest.raises(BundleError, match="concrete configuration or secrets file"):
        verify_bundle(bundle)

    manifest = verify_bundle(bundle, allow_operator_configs=True)
    assert len(manifest["images"]) == 5

    # Other forbidden paths are still rejected when operator configs are allowed.
    (bundle / "state").mkdir()
    (bundle / "state" / "jobs.sqlite3").write_bytes(b"state")
    with pytest.raises(BundleError) as excinfo:
        verify_bundle(bundle, allow_operator_configs=True)
    assert "state/jobs.sqlite3" in str(excinfo.value)
    (bundle / "state" / "jobs.sqlite3").unlink()
    (bundle / "state").rmdir()

    # Listing an operator config in SHA256SUMS is rejected.
    checksums = bundle / CHECKSUM_MANIFEST_NAME
    original = checksums.read_text(encoding="utf-8")
    checksums.write_text(
        original + f"{sha256_file(bundle / 'config' / 'gateway.toml')}  config/gateway.toml\n",
        encoding="utf-8",
    )
    with pytest.raises(BundleError, match="must not be listed in SHA256SUMS"):
        verify_bundle(bundle, allow_operator_configs=True)
    checksums.write_text(original, encoding="utf-8")

    cli_lines: list[str] = []
    assert (
        verify_bundle_main(
            ["--bundle-dir", str(bundle), "--allow-operator-configs"],
            default_bundle_dir=bundle,
            printer=cli_lines.append,
        )
        == 0
    )
    assert "Bundle OK" in cli_lines[-1]


def test_bundle_verification_rejects_symlinks(bundle: Path) -> None:
    (bundle / "extra-link").symlink_to(bundle / "README.md")
    with pytest.raises(BundleError, match="symlinks"):
        verify_bundle(bundle)


def test_bundle_verification_detects_tampering_and_missing_files(
    bundle: Path,
) -> None:
    (bundle / "README.md").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(BundleError) as excinfo:
        verify_bundle(bundle)
    assert "checksum mismatch for README.md" in str(excinfo.value)
    assert "bundle manifest file checksum mismatch: README.md" in str(excinfo.value)


def test_bundle_verification_reports_missing_required_file(bundle: Path) -> None:
    (bundle / "GLOSSARY.md").unlink()
    with pytest.raises(BundleError, match="missing required file: GLOSSARY.md"):
        verify_bundle(bundle)


def test_bundle_verification_reports_unlisted_file(bundle: Path) -> None:
    (bundle / "docs" / "extra.md").write_text("extra\n", encoding="utf-8")
    with pytest.raises(BundleError) as excinfo:
        verify_bundle(bundle)
    message = str(excinfo.value)
    assert "files not listed in SHA256SUMS: docs/extra.md" in message
    assert "files missing from bundle manifest: docs/extra.md" in message


def test_bundle_verification_rejects_bad_manifest_json(bundle: Path) -> None:
    (bundle / BUNDLE_MANIFEST_NAME).write_text("not json", encoding="utf-8")
    with pytest.raises(BundleError, match="cannot parse bundle-manifest.json"):
        verify_bundle(bundle)


def test_bundle_verification_rejects_unsupported_format_version(
    bundle: Path,
) -> None:
    manifest_path = bundle / BUNDLE_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 99
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleError, match="unsupported bundle format version 99"):
        verify_bundle(bundle)


def test_bundle_verification_rejects_malformed_and_duplicate_checksums(
    bundle: Path,
) -> None:
    checksums_path = bundle / CHECKSUM_MANIFEST_NAME
    original = checksums_path.read_text(encoding="utf-8")
    checksums_path.write_text("bogus line\n" + original, encoding="utf-8")
    with pytest.raises(BundleError, match="malformed SHA256SUMS line 1"):
        verify_bundle(bundle)

    first_line = original.splitlines()[0]
    checksums_path.write_text(original + first_line + "\n", encoding="utf-8")
    with pytest.raises(BundleError, match="duplicate checksum entry"):
        verify_bundle(bundle)


def test_bundle_verification_rejects_non_gzip_or_mismatched_image_archive(
    bundle: Path,
) -> None:
    archive = bundle / "images" / "asr-gateway_0.1.0.tar.gz"
    archive.write_bytes(b"not-gzip")
    with pytest.raises(BundleError) as excinfo:
        verify_bundle(bundle)
    message = str(excinfo.value)
    assert "checksum mismatch for images/asr-gateway_0.1.0.tar.gz" in message
    assert "image archive is not gzip-compressed" in message


def test_build_images_invokes_all_five_docker_build_commands() -> None:
    calls: list[list[str]] = []

    def runner(command: Any) -> int:
        calls.append(list(command))
        return 0

    lines: list[str] = []
    build_images(ROOT, runner=runner, printer=lines.append)
    expected = docker_build_commands(ROOT)
    assert len(expected) == len(IMAGES) == 5
    assert calls == expected
    assert [command[0:2] for command in calls] == [["docker", "build"]] * 5
    for command, spec in zip(calls, IMAGES, strict=True):
        assert command[:4] == ["docker", "build", "--file", spec.dockerfile]
        assert command[4:6] == ["--tag", spec.image]
        assert command[6] == str(ROOT.resolve())
    assert lines[-1] == "Built 5 production images."

    failed_calls: list[list[str]] = []

    def failing_runner(command: Any) -> int:
        failed_calls.append(list(command))
        return 7 if len(failed_calls) == 2 else 0

    with pytest.raises(BundleError, match="docker build failed for asr-supervisor:0.1.0"):
        build_images(ROOT, runner=failing_runner, printer=lambda _line: None)
    assert len(failed_calls) == 2


def test_export_image_archive_streams_docker_save_through_gzip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"docker-saved-image-bytes" * 1000
    captured: dict[str, Any] = {}

    class FakeProcess:
        def __init__(self, stdout: bytes, stderr: bytes, returncode: int) -> None:
            self.stdout = io.BytesIO(stdout)
            self.stderr = io.BytesIO(stderr)
            self._returncode = returncode

        def wait(self) -> int:
            return self._returncode

    def fake_popen(args: list[str], **kwargs: object) -> FakeProcess:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeProcess(payload, b"", 0)

    monkeypatch.setattr("asr_deploy.bundle.subprocess.Popen", fake_popen)
    destination = tmp_path / "images" / "gateway.tar.gz"
    lines: list[str] = []
    export_image_archive(
        IMAGES[0],
        destination,
        repo_root=ROOT,
        printer=lines.append,
        progress_interval_seconds=0,
    )
    assert captured["args"] == ["docker", "save", IMAGES[0].image]
    assert captured["kwargs"]["cwd"] == str(ROOT)
    assert destination.read_bytes()[:2] == b"\x1f\x8b"
    assert gzip.decompress(destination.read_bytes()) == payload
    assert list(destination.parent.iterdir()) == [destination]
    assert lines[0].startswith(f"Exporting {IMAGES[0].image} to ")
    assert any("read," in line and "compressed" in line for line in lines[1:-1])
    assert lines[-1].startswith(f"Exported {IMAGES[0].image}: ")
    assert "compressed in " in lines[-1]

    def failing_popen(args: list[str], **kwargs: object) -> FakeProcess:
        return FakeProcess(b"", b"save failed badly", 3)

    monkeypatch.setattr("asr_deploy.bundle.subprocess.Popen", failing_popen)
    failed_destination = tmp_path / "failed" / "gateway.tar.gz"
    with pytest.raises(BundleError, match="docker save failed for"):
        export_image_archive(IMAGES[0], failed_destination, repo_root=ROOT)
    assert not failed_destination.exists()
    assert list(failed_destination.parent.iterdir()) == []

    def missing_docker(args: list[str], **kwargs: object) -> FakeProcess:
        raise FileNotFoundError("docker")

    monkeypatch.setattr("asr_deploy.bundle.subprocess.Popen", missing_docker)
    with pytest.raises(BundleError, match="docker is not installed"):
        export_image_archive(
            IMAGES[0], tmp_path / "missing-docker.tar.gz", repo_root=ROOT
        )

    def empty_popen(args: list[str], **kwargs: object) -> FakeProcess:
        return FakeProcess(b"", b"", 0)

    monkeypatch.setattr("asr_deploy.bundle.subprocess.Popen", empty_popen)
    with pytest.raises(BundleError, match="empty archive"):
        export_image_archive(IMAGES[0], tmp_path / "empty.tar.gz", repo_root=ROOT)


def test_bundle_cli_dry_run_and_verify(
    tmp_path: Path, bundle: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "dry-run-output"
    archive = tmp_path / "dry-run.tar.gz"
    lines: list[str] = []
    result = build_offline_bundle_main(
        [
            "--output",
            str(output),
            "--archive",
            str(archive),
            "--version",
            "release-1",
            "--dry-run",
        ],
        repo_root=ROOT,
        printer=lines.append,
    )
    assert result == 0
    assert not output.exists()
    assert not archive.exists()
    output_text = "\n".join(lines)
    assert str(output) in output_text
    assert "release-1" in output_text
    assert output_text.count("docker build --file") == 5
    assert "Dry run complete" in output_text
    assert len(required_source_files(ROOT)) > 20

    create_bundle_archive(bundle, archive)
    verify_lines: list[str] = []
    assert (
        verify_bundle_main(
            ["--bundle-dir", str(bundle), "--archive", str(archive)],
            default_bundle_dir=tmp_path,
            printer=verify_lines.append,
        )
        == 0
    )
    assert "Archive OK" in "\n".join(verify_lines)
    assert "Bundle OK" in "\n".join(verify_lines)

    assert (
        verify_bundle_main(
            ["--bundle-dir", str(tmp_path / "missing-bundle")],
            default_bundle_dir=tmp_path,
        )
        == 1
    )
    assert "does not exist" in capsys.readouterr().err


def test_bundle_archive_verification_rejects_unsafe_members(
    tmp_path: Path,
) -> None:
    def write_tar(name: str, members: list[tuple[tarfile.TarInfo, bytes]]) -> Path:
        archive = tmp_path / name
        with tarfile.open(archive, "w") as handle:
            for info, data in members:
                if info.isfile():
                    info.size = len(data)
                    handle.addfile(info, io.BytesIO(data))
                else:
                    handle.addfile(info)
        return archive

    traversal = tarfile.TarInfo("../evil.txt")
    traversal.type = tarfile.REGTYPE
    with pytest.raises(BundleError, match="unsafe archive member"):
        verify_bundle_archive(write_tar("traversal.tar", [(traversal, b"x")]))

    absolute = tarfile.TarInfo("/etc/evil")
    absolute.type = tarfile.REGTYPE
    with pytest.raises(BundleError, match="unsafe archive member"):
        verify_bundle_archive(write_tar("absolute.tar", [(absolute, b"x")]))

    link = tarfile.TarInfo("bundle/link")
    link.type = tarfile.SYMTYPE
    link.linkname = "compose.yaml"
    with pytest.raises(BundleError, match="unsafe archive member type"):
        verify_bundle_archive(write_tar("symlink.tar", [(link, b"")]))

    empty = write_tar("empty.tar", [])
    with pytest.raises(BundleError, match="empty"):
        verify_bundle_archive(empty)

    first = tarfile.TarInfo("one/compose.yaml")
    first.type = tarfile.REGTYPE
    second = tarfile.TarInfo("two/compose.yaml")
    second.type = tarfile.REGTYPE
    multi = write_tar(
        "multi.tar",
        [(first, b"x"), (second, b"x")],
    )
    with pytest.raises(BundleError, match="exactly one top-level directory"):
        verify_bundle_archive(multi)

    with pytest.raises(BundleError, match="does not exist"):
        verify_bundle_archive(tmp_path / "missing.tar.gz")


def test_create_bundle_archive_rejects_unknown_extension(bundle: Path) -> None:
    with pytest.raises(BundleError, match="unsupported archive extension"):
        create_bundle_archive(bundle, bundle.parent / "bundle.zip")


def test_bundle_library_runs_with_stdlib_only(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path)
    script = (
        "import sys; "
        "sys.path.insert(0, 'lib'); "
        "import asr_deploy.acceptance, asr_deploy.fixtures, asr_deploy.loadtest, "
        "asr_deploy.preflight, asr_deploy.smoke, asr_gateway.manifest; "
        "assert 'pydantic' not in sys.modules; "
        "assert 'voxtral-vllm' in asr_gateway.manifest.ADAPTERS; "
        "print('stdlib-only-ok')"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=bundle,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "stdlib-only-ok" in result.stdout

    for rel_source, rel_bundle in (
        ("src/asr_gateway/manifest.py", "lib/asr_gateway/manifest.py"),
        ("src/asr_gateway/toml_io.py", "lib/asr_gateway/toml_io.py"),
        ("src/asr_deploy/preflight.py", "lib/asr_deploy/preflight.py"),
        ("src/asr_deploy/fixtures.py", "lib/asr_deploy/fixtures.py"),
        ("src/asr_deploy/acceptance.py", "lib/asr_deploy/acceptance.py"),
        ("src/asr_deploy/smoke.py", "lib/asr_deploy/smoke.py"),
        ("src/asr_deploy/loadtest.py", "lib/asr_deploy/loadtest.py"),
    ):
        assert (bundle / rel_bundle).read_text(encoding="utf-8") == (
            ROOT / rel_source
        ).read_text(encoding="utf-8")
