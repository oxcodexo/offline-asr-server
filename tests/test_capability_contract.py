"""Capability vocabulary, worker aggregation, validation, and discovery tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from asr_contracts import WorkerCapabilities
from asr_gateway import create_app
from asr_gateway.errors import ApiError
from asr_gateway.manifest import ManifestError, load_manifest
from asr_gateway.validation import validate_requested_capabilities
from tests.support import (
    ADMIN_HEADERS,
    ADMIN_KEY,
    API_HEADERS,
    GatewayFiles,
    WholeAudioSpeechDetector,
    assert_no_files,
    control_fake_worker,
    fake_worker_headers,
    fake_worker_state,
    generate_audio,
    write_gateway_files,
)

FULL_CAPABILITIES: dict[str, Any] = {
    "segments": True,
    "word_timestamps": True,
    "diarization": True,
    "translation": True,
    "speech_translation_targets": ["en", "fr"],
    "language_detection": True,
    "prompt_support": True,
    "streaming": True,
    "alignment": True,
    "refinement": True,
    "vocal_isolation": True,
    "dictation_readiness": True,
}


def _write_model_manifest(
    files: GatewayFiles,
    *,
    worker_url: str,
    languages: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
) -> None:
    model_languages = ["en", "fr"] if languages is None else languages
    model_capabilities: dict[str, Any] = (
        {"segments": True} if capabilities is None else capabilities
    )
    capability_lines = []
    for name, value in model_capabilities.items():
        rendered = (
            ("true" if value else "false")
            if isinstance(value, bool)
            else json.dumps(value)
        )
        capability_lines.append(f"{name} = {rendered}")
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n"
        f"languages = {json.dumps(model_languages)}\n"
        "capabilities = { " + ", ".join(capability_lines) + " }\n",
        encoding="utf-8",
    )


def _client(
    tmp_path: Path,
    worker_url: str,
    *,
    languages: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
    admin_key: str | None = None,
) -> tuple[TestClient, GatewayFiles]:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=admin_key,
    )
    _write_model_manifest(
        files,
        worker_url=worker_url,
        languages=languages,
        capabilities=capabilities,
    )
    return (
        TestClient(
            create_app(
                files.config,
                files.secrets,
                vad_detector=WholeAudioSpeechDetector(),
            )
        ),
        files,
    )


def _manifest_for_capabilities(
    tmp_path: Path,
    capabilities: dict[str, Any],
) -> Path:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir(exist_ok=True)
    lines = ["[[models]]", 'id = "fake-echo"', "enabled = false", 'adapter = "fake"']
    rendered = ", ".join(
        f"{name} = {json.dumps(value)}" for name, value in capabilities.items()
    )
    lines.append(f"capabilities = {{ {rendered} }}")
    path = tmp_path / "models.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_manifest_accepts_and_exposes_the_expanded_capability_vocabulary(
    tmp_path: Path,
) -> None:
    path = _manifest_for_capabilities(
        tmp_path,
        {
            **FULL_CAPABILITIES,
            "speech_translation_targets": ["English", "fr"],
        },
    )

    entry = load_manifest(path).models[0]
    assert entry.capabilities == {
        **FULL_CAPABILITIES,
        "speech_translation_targets": ["en", "fr"],
    }


def test_manifest_defaults_fill_the_full_capability_vocabulary(tmp_path: Path) -> None:
    path = _manifest_for_capabilities(tmp_path, {})
    entry = load_manifest(path).models[0]
    assert entry.capabilities == {
        "segments": True,
        "word_timestamps": False,
        "diarization": False,
        "translation": False,
        "speech_translation_targets": [],
        "language_detection": False,
        "prompt_support": False,
        "streaming": False,
        "alignment": False,
        "refinement": False,
        "vocal_isolation": False,
        "dictation_readiness": False,
    }


def test_manifest_rejects_unknown_capabilities(tmp_path: Path) -> None:
    path = _manifest_for_capabilities(tmp_path, {"segments": True, "telepathy": True})
    with pytest.raises(ManifestError, match="unknown capability"):
        load_manifest(path)


@pytest.mark.parametrize(
    "capabilities",
    [
        {"segments": False, "word_timestamps": True},
        {"segments": False, "diarization": True},
        {"segments": True, "translation": False, "speech_translation_targets": ["en"]},
        {"segments": True, "translation": True, "speech_translation_targets": []},
    ],
)
def test_manifest_rejects_contradictory_capability_declarations(
    tmp_path: Path, capabilities: dict[str, Any]
) -> None:
    path = _manifest_for_capabilities(tmp_path, capabilities)
    with pytest.raises(ManifestError, match="contradict"):
        load_manifest(path)


@pytest.mark.parametrize(
    "capabilities",
    [
        {"segments": "yes"},
        {"segments": True, "translation": True, "speech_translation_targets": "en"},
        {
            "segments": True,
            "translation": True,
            "speech_translation_targets": ["not a language!!"],
        },
    ],
)
def test_manifest_rejects_invalid_capability_value_shapes(
    tmp_path: Path, capabilities: dict[str, Any]
) -> None:
    path = _manifest_for_capabilities(tmp_path, capabilities)
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_worker_capabilities_contract_reports_expanded_capabilities(
    worker_url: str,
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={
            "segments": True,
            "word_timestamps": True,
            "translation": True,
            "speech_translation_targets": ["en", "fr"],
            "prompt_support": True,
            "streaming": True,
        },
        languages=["en", "fr"],
    )
    response = httpx.get(
        f"{worker_url}/capabilities", headers=fake_worker_headers(), timeout=5.0
    )
    assert response.status_code == 200
    body = response.json()
    assert body["worker"] == "fake"
    assert body["supports_segments"] is True
    assert body["supports_language"] is True
    assert body["capabilities"]["segments"] is True
    assert body["capabilities"]["word_timestamps"] is True
    assert body["capabilities"]["translation"] is True
    assert body["capabilities"]["speech_translation_targets"] == ["en", "fr"]
    assert body["capabilities"]["prompt_support"] is True
    assert body["capabilities"]["streaming"] is True
    assert body["languages"] == ["en", "fr"]
    validated = WorkerCapabilities.model_validate(body)
    assert validated.capabilities["streaming"] is True


def test_worker_capabilities_contract_rejects_unknown_fields_and_capabilities() -> None:
    with pytest.raises(ValidationError):
        WorkerCapabilities.model_validate(
            {
                "worker": "fake",
                "version": "0.1.0",
                "adapters": ["fake"],
                "supports_segments": True,
                "supports_language": True,
                "unexpected": True,
            }
        )
    with pytest.raises(ValidationError, match="unknown capability"):
        WorkerCapabilities.model_validate(
            {
                "worker": "fake",
                "version": "0.1.0",
                "adapters": ["fake"],
                "supports_segments": True,
                "supports_language": True,
                "capabilities": {"segments": True, "telepathy": True},
            }
        )


def test_models_aggregate_manifest_and_worker_capabilities(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={
            "segments": True,
            "word_timestamps": False,
            "translation": True,
            "speech_translation_targets": ["en"],
            "prompt_support": True,
        },
        languages=["en", "de"],
    )
    client, _files = _client(
        tmp_path,
        worker_url,
        languages=["en", "fr"],
        capabilities={
            "segments": True,
            "word_timestamps": True,
            "diarization": True,
            "translation": True,
            "speech_translation_targets": ["en", "fr"],
            "prompt_support": True,
            "streaming": True,
        },
    )
    with client:
        response = client.get("/v1/models", headers=API_HEADERS)

    assert response.status_code == 200, response.text
    model = response.json()["data"][0]
    assert model["capabilities"]["segments"] is True
    assert model["capabilities"]["word_timestamps"] is False
    assert model["capabilities"]["diarization"] is False
    assert model["capabilities"]["translation"] is True
    assert model["capabilities"]["speech_translation_targets"] == ["en"]
    assert model["capabilities"]["prompt_support"] is True
    assert model["capabilities"]["streaming"] is False
    assert model["languages"] == ["en"]
    assert model["tasks"] == ["transcribe", "translate"]


def test_capability_gate_rejects_unavailable_expanded_features_directly(
    tmp_path: Path,
) -> None:
    entry = load_manifest(_manifest_for_capabilities(tmp_path, {"segments": True}))
    model = entry.models[0]
    requests: list[tuple[dict[str, Any], str]] = [
        ({"stream": True}, "stream"),
        ({"alignment": True}, "alignment"),
        ({"refinement": True}, "refinement"),
        ({"vocal_isolation": True}, "vocal_isolation"),
        ({"dictation": True}, "dictation"),
        ({"prompt": "domain terms"}, "prompt"),
        ({"diarize": True}, "diarization"),
        ({"task": "translate", "target_language": "fr"}, "task"),
    ]
    for overrides, expected_param in requests:
        with pytest.raises(ApiError) as excinfo:
            validate_requested_capabilities(
                model,
                timestamp_granularities=[],
                diarization=bool(overrides.get("diarization", False)),
                diarize=bool(overrides.get("diarize", False)),
                task=str(overrides.get("task", "transcribe")),
                translation=bool(overrides.get("translation", False)),
                prompt=cast(str | None, overrides.get("prompt")),
                stream=bool(overrides.get("stream", False)),
                target_language=cast(str | None, overrides.get("target_language")),
                alignment=bool(overrides.get("alignment", False)),
                refinement=bool(overrides.get("refinement", False)),
                vocal_isolation=bool(overrides.get("vocal_isolation", False)),
                dictation=bool(overrides.get("dictation", False)),
            )
        error = excinfo.value
        assert error.code == "unsupported_capability"
        assert error.param == expected_param


def test_capability_gate_validates_translation_target_combinations(
    tmp_path: Path,
) -> None:
    model = load_manifest(
        _manifest_for_capabilities(
            tmp_path,
            {
                "segments": True,
                "translation": True,
                "speech_translation_targets": ["fr", "en"],
            },
        )
    ).models[0]

    validate_requested_capabilities(
        model,
        timestamp_granularities=[],
        diarization=False,
        diarize=False,
        task="translate",
        translation=False,
        target_language="fr",
    )
    with pytest.raises(ApiError) as excinfo:
        validate_requested_capabilities(
            model,
            timestamp_granularities=[],
            diarization=False,
            diarize=False,
            task="translate",
            translation=False,
            target_language="de",
        )
    assert excinfo.value.code == "unsupported_translation_target"
    assert excinfo.value.param == "target_language"


def test_sync_and_jobs_share_capability_gate_before_cold_start(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={
            "segments": True,
            "translation": True,
            "speech_translation_targets": ["fr"],
        },
        languages=["en", "fr"],
    )
    client, files = _client(
        tmp_path,
        worker_url,
        languages=["en", "fr"],
        capabilities={
            "segments": True,
            "diarization": False,
            "translation": True,
            "speech_translation_targets": ["fr"],
            "prompt_support": False,
            "streaming": False,
        },
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    def sync_post(**data: Any) -> httpx.Response:
        payload = {"model": "fake-echo", **data}
        return cast(
            httpx.Response,
            client.post(
                "/v1/audio/transcriptions",
                headers=API_HEADERS,
                files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
                data=payload,
            ),
        )

    def job_post(**data: Any) -> httpx.Response:
        payload = {"model": "fake-echo", **data}
        return cast(
            httpx.Response,
            client.post(
                "/v1/jobs",
                headers=API_HEADERS,
                files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
                data=payload,
            ),
        )

    with client:
        for post in (sync_post, job_post):
            bad_prompt = post(prompt="domain terms")
            assert bad_prompt.status_code == 422
            assert bad_prompt.json()["error"]["code"] == "unsupported_capability"
            assert bad_prompt.json()["error"]["param"] == "prompt"

            diarization = post(diarization="true")
            assert diarization.status_code == 422
            assert diarization.json()["error"]["code"] == "unsupported_capability"
            assert diarization.json()["error"]["param"] == "diarization"

            bad_target = post(task="translate", target_language="de")
            assert bad_target.status_code == 422
            assert (
                bad_target.json()["error"]["code"] == "unsupported_translation_target"
            )
            assert bad_target.json()["error"]["param"] == "target_language"

            source_not_supported = post(
                task="translate", language="de", target_language="fr"
            )
            assert source_not_supported.status_code == 422
            assert (
                source_not_supported.json()["error"]["code"] == "unsupported_language"
            )
            assert source_not_supported.json()["error"]["param"] == "language"

            stream = post(stream="true")
            assert stream.status_code == 422
            assert stream.json()["error"]["code"] == "unsupported_streaming"
            assert stream.json()["error"]["param"] == "stream"
            assert "websocket" in stream.json()["error"]["message"].lower()

        assert fake_worker_state(worker_url)["request_count"] == 0
        assert fake_worker_state(worker_url)["started_count"] == 0
        assert_no_files(files.state)


def test_pre_cold_start_gate_uses_live_worker_capability_narrowing(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={"segments": True, "streaming": False},
        languages=["en"],
    )
    client, files = _client(
        tmp_path,
        worker_url,
        languages=["en", "fr"],
        capabilities={"segments": True, "streaming": True},
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    with client:
        response = cast(
            httpx.Response,
            client.post(
                "/v1/audio/transcriptions",
                headers=API_HEADERS,
                files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo", "stream": "true"},
            ),
        )
        unsupported_worker_language = cast(
            httpx.Response,
            client.post(
                "/v1/audio/transcriptions",
                headers=API_HEADERS,
                files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo", "language": "fr"},
            ),
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_streaming"
    assert unsupported_worker_language.status_code == 422
    assert unsupported_worker_language.json()["error"]["code"] == "unsupported_language"
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert_no_files(files.state)


@pytest.mark.parametrize(
    "capabilities",
    [
        {"segments": False, "word_timestamps": True},
        {"segments": True, "translation": False, "speech_translation_targets": ["en"]},
    ],
)
def test_admin_import_validation_rejects_contradictory_capabilities(
    tmp_path: Path, worker_url: str, capabilities: dict[str, Any]
) -> None:
    files = write_gateway_files(
        tmp_path / "admin", worker_url=worker_url, admin_key="sk-admin-test"
    )
    app = create_app(files.config, files.secrets)
    lines = [
        "[[models]]",
        'id = "invalid-capabilities"',
        "enabled = false",
        'adapter = "fake"',
    ]
    rendered = ", ".join(
        f"{name} = {json.dumps(value)}" for name, value in capabilities.items()
    )
    lines.append(f"capabilities = {{ {rendered} }}")
    toml = "\n".join(lines) + "\n"
    headers = {"Authorization": "Bearer sk-admin-test"}
    with TestClient(app) as client:
        preview = client.post(
            "/v1/admin/models/import/preview",
            headers=headers,
            json={"toml": toml},
        )
        assert preview.status_code == 422
        assert preview.json()["error"]["code"] == "invalid_manifest"
        apply = client.post(
            "/v1/admin/models/import/apply",
            headers=headers,
            json={"toml": toml},
        )
        assert apply.status_code == 422
        assert apply.json()["error"]["code"] == "invalid_manifest"


def test_discovery_endpoints_are_versioned_and_generated_from_live_state(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={
            "segments": True,
            "word_timestamps": False,
            "diarization": True,
            "translation": True,
            "speech_translation_targets": ["fr"],
            "prompt_support": True,
            "streaming": False,
        },
        languages=["en", "fr"],
    )
    client, _files = _client(
        tmp_path,
        worker_url,
        languages=["en", "fr"],
        capabilities={
            "segments": True,
            "word_timestamps": True,
            "diarization": True,
            "translation": True,
            "speech_translation_targets": ["en", "fr"],
            "prompt_support": True,
            "streaming": True,
        },
        admin_key=ADMIN_KEY,
    )
    with client:
        well_known = client.get("/.well-known/asr-capabilities")
        unauthorized = client.get("/v1/capabilities")
        api = client.get("/v1/capabilities", headers=API_HEADERS)
        admin_models = client.get("/v1/admin/models", headers=ADMIN_HEADERS)

    assert well_known.status_code == 200, well_known.text
    body = well_known.json()
    assert body["object"] == "discovery"
    assert body["schema_version"]
    assert body["api_version"] == "v1"
    paths = {endpoint["path"] for endpoint in body["endpoints"]}
    assert "/v1/models" in paths
    assert "/v1/audio/transcriptions" in paths
    assert "/v1/jobs" in paths
    assert "/v1/capabilities" in paths
    assert "/v1/audio/translations" not in paths
    assert "/.well-known/asr-capabilities" not in paths
    assert body["input_formats"]
    assert "wav" in body["input_formats"]
    assert body["events"] == [
        "session.status",
        "partial",
        "final",
        "utterance.summary",
        "error",
    ]
    assert body["control_messages"] == ["end", "pause", "resume", "cancel"]
    assert body["streaming"]["supported"] is True
    assert body["streaming"]["mode"] == "pseudo_streaming"
    assert body["streaming"]["endpoint"] == "/v1/audio/stream"
    assert body["streaming"]["events"] == body["events"]
    assert body["streaming"]["control_messages"] == body["control_messages"]
    assert "pcm_s16le" in body["streaming"]["input_formats"]
    assert "webm" in body["streaming"]["input_formats"]
    assert body["streaming"]["limits"]["max_frame_bytes"] > 0
    assert body["limits"]["streaming"] == body["streaming"]["limits"]
    assert body["features"]["segments"] is True
    assert body["features"]["word_timestamps"] is False
    assert body["features"]["diarization"] is True
    assert body["features"]["translation"] is True
    assert body["features"]["speech_translation_targets"] == ["fr"]
    assert body["features"]["prompt_support"] is True
    assert body["features"]["streaming"] is False
    assert body["limits"]["max_upload_bytes"] > 0
    assert body["models"][0]["id"] == "fake-echo"
    assert body["models"][0]["capabilities"]["word_timestamps"] is False

    assert unauthorized.status_code == 401
    assert api.status_code == 200
    assert api.json()["schema_version"] == body["schema_version"]
    assert admin_models.status_code == 200
    entry = admin_models.json()["data"][0]
    assert entry["capabilities"]["word_timestamps"] is False
    assert entry["capabilities"]["diarization"] is True
    assert entry["languages"] == ["en", "fr"]


def test_discovery_uses_injected_clock_and_handles_no_models(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url, enabled=False)
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
        clock=lambda: 1_700_000_000.0,
    )
    with TestClient(app) as client:
        response = client.get("/.well-known/asr-capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["models"] == []
    assert body["features"]["segments"] is False
    assert body["features"]["translation"] is False
    assert body["features"]["streaming"] is False
    assert body["generated_at"] == 1_700_000_000.0
