"""Offline model directory discovery, validation, catalogue, and sync tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_gateway import create_app
from asr_gateway.model_discovery import SnapshotScan, scan_models_directory
from asr_supervisor.app import create_supervisor_app
from asr_supervisor.health import HttpWorkerHealthProbe
from tests.qwen_hf_support import write_qwen_snapshot
from tests.supervisor_support import (
    FakeDockerClient,
    StaticAddressResolver,
    fake_model_spec,
    serve_app,
    wait_until,
    write_supervisor_files,
)
from tests.support import (
    ADMIN_HEADERS,
    ADMIN_KEY,
    API_KEY,
    GatewayFiles,
    WholeAudioSpeechDetector,
    write_gateway_files,
)
from tests.transformers5_support import (
    write_generic_snapshot,
    write_voxtral_snapshot,
)
from tests.vllm_support import write_vllm_snapshot

ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}
API = {"Authorization": f"Bearer {API_KEY}"}


def _scanned_by_name(models_dir: Path) -> dict[str, SnapshotScan]:
    scan = scan_models_directory(models_dir)
    return {entry.name: entry for entry in scan.snapshots}


def test_scan_detects_supported_adapters_and_runtimes(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    write_qwen_snapshot(models_dir / "fihria-asr-1.7b", adapter="fihria")
    write_qwen_snapshot(models_dir / "moulsot-0.3", adapter="moulsot")
    write_vllm_snapshot(models_dir / "voxtral-mini-3b")
    write_voxtral_snapshot(models_dir / "voxtral-realtime-4b")
    write_generic_snapshot(models_dir / "whisper-tiny")

    entries = _scanned_by_name(models_dir)
    assert set(entries) == {
        "fihria-asr-1.7b",
        "moulsot-0.3",
        "voxtral-mini-3b",
        "voxtral-realtime-4b",
        "whisper-tiny",
    }
    expected = {
        "fihria-asr-1.7b": ("fihria", "worker-qwen-hf"),
        "moulsot-0.3": ("moulsot", "worker-qwen-hf"),
        "voxtral-mini-3b": ("voxtral-vllm", "worker-vllm"),
        "voxtral-realtime-4b": ("voxtral-realtime", "worker-transformers5"),
        "whisper-tiny": ("hf-generic", "worker-transformers5"),
    }
    for name, (adapter, runtime) in expected.items():
        entry = entries[name]
        assert entry.status == "valid", entry
        assert entry.adapter == adapter
        assert entry.runtime == runtime
        assert entry.errors == ()
        assert entry.model_id == name
        assert entry.weight_files

    fihria = entries["fihria-asr-1.7b"]
    assert fihria.languages == ["ar", "ary"]
    assert fihria.tasks == ["transcribe"]
    assert fihria.capabilities["segments"] is True
    assert entries["voxtral-mini-3b"].languages == [
        "en",
        "es",
        "fr",
        "pt",
        "hi",
        "de",
        "nl",
        "it",
    ]


def test_scan_reports_invalid_ambiguous_and_containment_errors(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Missing config.json.
    (models_dir / "empty-snapshot").mkdir()

    # Missing required tokenizer artifact.
    write_qwen_snapshot(
        models_dir / "fihria-broken",
        adapter="fihria",
        omit=("merges.txt",),
    )

    # Wrong dtype.
    write_qwen_snapshot(
        models_dir / "moulsot-fp32",
        adapter="moulsot",
        weight_dtype="F32",
    )

    # Shard path escape.
    vllm = write_vllm_snapshot(models_dir / "voxtral-escape", layout="hf_sharded")
    (vllm / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}),
        encoding="utf-8",
    )

    # Unsupported architecture.
    write_generic_snapshot(
        models_dir / "unsupported-model",
        architecture="NotARealASRArchitecture",
        model_type="custom",
    )

    # Ambiguous signatures in one config.
    ambiguous = models_dir / "ambiguous-model"
    write_vllm_snapshot(ambiguous)
    config = json.loads((ambiguous / "config.json").read_text(encoding="utf-8"))
    config["architectures"] = [
        "VoxtralForConditionalGeneration",
        "VoxtralRealtimeForConditionalGeneration",
    ]
    (ambiguous / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # Invalid model ID.
    write_voxtral_snapshot(models_dir / "Bad Folder")

    # Symlink escaping the canonical models directory.
    outside = tmp_path / "outside-snapshot"
    write_voxtral_snapshot(outside)
    (models_dir / "escaped-snapshot").symlink_to(outside, target_is_directory=True)

    entries = _scanned_by_name(models_dir)
    for name in (
        "empty-snapshot",
        "fihria-broken",
        "moulsot-fp32",
        "voxtral-escape",
        "unsupported-model",
        "ambiguous-model",
        "Bad Folder",
        "escaped-snapshot",
    ):
        entry = entries[name]
        assert entry.status == "invalid", name
        assert entry.errors, name
        assert all(
            isinstance(error.code, str)
            and error.code
            and isinstance(error.message, str)
            and error.message
            for error in entry.errors
        )

    assert entries["fihria-broken"].errors[0].file == "merges.txt"
    assert "BF16" in entries["moulsot-fp32"].errors[0].message
    assert entries["voxtral-escape"].errors[0].code in {
        "invalid_weight_index",
        "path_escape",
    }
    assert entries["unsupported-model"].errors[0].code == "unsupported_model"
    assert entries["ambiguous-model"].errors[0].code == "ambiguous_adapter"
    assert entries["Bad Folder"].errors[0].code == "invalid_model_id"
    assert entries["escaped-snapshot"].errors[0].code == "path_outside_models_dir"

    scan = scan_models_directory(models_dir)
    assert scan.summary["total"] == 8
    assert scan.summary["valid"] == 0
    assert scan.summary["invalid"] == 8


def test_scan_is_read_only_and_offline(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    write_qwen_snapshot(models_dir / "fihria-asr-1.7b", adapter="fihria")
    write_voxtral_snapshot(models_dir / "voxtral-realtime-4b")

    def tree_state() -> dict[str, tuple[bool, bytes | None, int]]:
        return {
            str(path.relative_to(models_dir)): (
                path.is_dir(),
                None if path.is_dir() else path.read_bytes(),
                path.stat().st_mtime_ns,
            )
            for path in sorted(models_dir.rglob("*"))
        }

    before = tree_state()
    scan = scan_models_directory(models_dir)
    assert scan.summary["valid"] == 2
    scan_again = scan_models_directory(models_dir)
    assert [entry.name for entry in scan_again.snapshots] == [
        entry.name for entry in scan.snapshots
    ]
    assert tree_state() == before

    repo_root = Path(__file__).resolve().parents[1]
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root / 'src')!r}); "
        "import asr_gateway.model_discovery; "
        "forbidden = {'requests', 'httpx', 'huggingface_hub', "
        "'urllib.request', 'http.client', 'socket'}; "
        "loaded = forbidden & set(sys.modules); "
        "assert not loaded, sorted(loaded)"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def _discovery_app(
    tmp_path: Path, worker_url: str, models_dir: Path
) -> tuple[GatewayFiles, FastAPI]:
    files = write_gateway_files(
        tmp_path / "gateway",
        worker_url=worker_url,
        admin_key=ADMIN_KEY,
        models_dir=models_dir,
    )
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )
    return files, app


def test_gateway_auto_discovers_catalogues_and_manages_models(
    tmp_path: Path, worker_url: str
) -> None:
    models_dir = tmp_path / "canonical-models"
    write_voxtral_snapshot(models_dir / "voxtral-realtime-4b")
    write_qwen_snapshot(models_dir / "fihria-asr-1.7b", adapter="fihria")
    (models_dir / "broken-snapshot").mkdir()
    files, app = _discovery_app(tmp_path, worker_url, models_dir)

    with TestClient(app) as client:
        catalog = client.get("/v1/admin/models/catalog", headers=ADMIN_HEADERS)
        assert catalog.status_code == 200, catalog.text
        body = catalog.json()
        by_id = {item["id"]: item for item in body["data"]}
        assert by_id["voxtral-realtime-4b"]["enabled"] is True
        assert by_id["voxtral-realtime-4b"]["adapter"] == "voxtral-realtime"
        assert by_id["voxtral-realtime-4b"]["runtime"] == "worker-transformers5"
        assert by_id["voxtral-realtime-4b"]["readiness"] == "ready"
        assert by_id["voxtral-realtime-4b"]["languages"]
        assert by_id["voxtral-realtime-4b"]["tasks"] == ["transcribe"]
        assert by_id["voxtral-realtime-4b"]["capabilities"]["segments"] is True
        assert by_id["fihria-asr-1.7b"]["enabled"] is True
        assert by_id["fihria-asr-1.7b"]["adapter"] == "fihria"
        assert by_id["broken-snapshot"]["status"] == "invalid"
        assert by_id["broken-snapshot"]["enabled"] is False
        assert by_id["broken-snapshot"]["validation_errors"]

        discovery = client.get("/v1/admin/models/discovery", headers=ADMIN_HEADERS)
        assert discovery.status_code == 200, discovery.text
        discovery_body = discovery.json()
        assert discovery_body["models_dir"] == str(models_dir)
        assert discovery_body["summary"]["valid"] >= 2
        assert discovery_body["summary"]["invalid"] == 1

        listed = client.get("/v1/models", headers=API)
        assert listed.status_code == 200
        ids = {item["id"] for item in listed.json()["data"]}
        assert {"voxtral-realtime-4b", "fihria-asr-1.7b", "fake-echo"} <= ids
        assert "broken-snapshot" not in ids

        caps = client.get("/v1/capabilities", headers=API)
        assert caps.status_code == 200
        cap_ids = {item["id"] for item in caps.json()["models"]}
        assert {"voxtral-realtime-4b", "fihria-asr-1.7b"} <= cap_ids

        generation = body["catalog"]["generation"]
        rescan = client.post("/v1/admin/models/rescan", headers=ADMIN_HEADERS)
        assert rescan.status_code == 200, rescan.text
        assert rescan.json()["catalog"]["generation"] == generation
        assert rescan.json()["changes"]["added"] == []
        assert rescan.json()["changes"]["updated"] == []

        # Operator disable survives idempotent re-scan.
        disabled = client.post(
            "/v1/admin/models/fihria-asr-1.7b/disable", headers=ADMIN_HEADERS
        )
        assert disabled.status_code == 200, disabled.text
        assert disabled.json()["enabled"] is False
        rescan = client.post("/v1/admin/models/rescan", headers=ADMIN_HEADERS)
        assert rescan.status_code == 200
        after_disable = {
            item["id"]: item
            for item in client.get(
                "/v1/admin/models/catalog", headers=ADMIN_HEADERS
            ).json()["data"]
        }
        assert after_disable["fihria-asr-1.7b"]["enabled"] is False

        enabled = client.post(
            "/v1/admin/models/fihria-asr-1.7b/enable", headers=ADMIN_HEADERS
        )
        assert enabled.status_code == 200, enabled.text
        assert enabled.json()["enabled"] is True

        # Invalid entries cannot be enabled.
        invalid_enable = client.post(
            "/v1/admin/models/broken-snapshot/enable", headers=ADMIN_HEADERS
        )
        assert invalid_enable.status_code == 404

        removed = client.delete(
            "/v1/admin/models/fihria-asr-1.7b", headers=ADMIN_HEADERS
        )
        assert removed.status_code == 200, removed.text
        assert removed.json()["removed"] is True
        catalog_after = client.get(
            "/v1/admin/models/catalog", headers=ADMIN_HEADERS
        ).json()
        ids_after = {item["id"] for item in catalog_after["data"]}
        assert "fihria-asr-1.7b" not in ids_after
        assert "fihria-asr-1.7b" not in {
            item["id"]
            for item in client.get("/v1/models", headers=API).json()["data"]
        }
        audit = client.get("/v1/admin/audit?action=models.", headers=ADMIN_HEADERS)
        assert "models.rescan" in {
            entry["action"] for entry in audit.json()["data"]
        }
        assert "models.remove" in {
            entry["action"] for entry in audit.json()["data"]
        }

        # The admin UI includes discovery status and controls.
        client.post("/admin/login", data={"key": ADMIN_KEY})
        page = client.get("/admin/models")
        assert page.status_code == 200
        assert "broken-snapshot" in page.text
        assert "Rescan" in page.text
        assert "voxtral-realtime-4b" in page.text


def test_gateway_discovery_syncs_to_supervisor_and_removes(
    tmp_path: Path, worker_url: str
) -> None:
    models_dir = tmp_path / "canonical-models"
    write_qwen_snapshot(models_dir / "fihria-asr-1.7b", adapter="fihria")

    supervisor_root = tmp_path / "supervisor"
    supervisor_files = write_supervisor_files(
        supervisor_root,
        models=[fake_model_spec(supervisor_root, "fake-echo", enabled=False)],
        images={
            "fake": "asr/worker-fake:0.1.0",
            "fihria": "asr/worker-qwen-hf:0.1.0",
        },
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
    )
    docker = FakeDockerClient()
    supervisor_app = create_supervisor_app(
        supervisor_files.load(),
        docker=docker,
        health=HttpWorkerHealthProbe(),
        address_resolver=StaticAddressResolver(worker_url),
    )

    files = write_gateway_files(
        tmp_path / "gateway",
        worker_url=worker_url,
        admin_key=ADMIN_KEY,
        models_dir=models_dir,
    )
    with files.config.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[supervisor]\n"
            f"base_url = {json.dumps('placeholder')}\n"
            "request_timeout_seconds = 5\n"
            "health_timeout_seconds = 0.5\n"
        )
    # Re-write with the actual bound supervisor URL.
    with serve_app(supervisor_app) as supervisor_url:
        text = files.config.read_text(encoding="utf-8").replace(
            json.dumps("placeholder"), json.dumps(supervisor_url)
        )
        files.config.write_text(text, encoding="utf-8")
        app = create_app(
            files.config,
            files.secrets,
            vad_detector=WholeAudioSpeechDetector(),
        )
        with TestClient(app) as client:
            wait_until(
                lambda: client.get(
                    "/v1/admin/models/catalog", headers=ADMIN_HEADERS
                ).json()["catalog"]["sync"]["synchronized"]
                is True,
                message="gateway discovery did not sync with supervisor",
            )
            wait_until(
                lambda: "fihria-asr-1.7b"
                in {
                    worker["model_id"]
                    for worker in httpx.get(
                        f"{supervisor_url}/v1/workers",
                        headers={"Authorization": "Bearer test-internal-token"},
                        timeout=5.0,
                        trust_env=False,
                    ).json()["workers"]
                },
                message="supervisor did not receive discovered model",
            )
            current = client.get(
                "/v1/admin/models/catalog", headers=ADMIN_HEADERS
            ).json()
            assert any(
                model["id"] == "fihria-asr-1.7b"
                for model in current["data"]
            )
            removed = client.delete(
                "/v1/admin/models/fihria-asr-1.7b", headers=ADMIN_HEADERS
            )
            assert removed.status_code == 200, removed.text
            wait_until(
                lambda: all(
                    worker["model_id"] != "fihria-asr-1.7b"
                    for worker in httpx.get(
                        f"{supervisor_url}/v1/workers",
                        headers={"Authorization": "Bearer test-internal-token"},
                        timeout=5.0,
                        trust_env=False,
                    ).json()["workers"]
                ),
                message="supervisor did not remove discovered model",
            )
            assert docker.specs_for_model("fihria-asr-1.7b") == []
