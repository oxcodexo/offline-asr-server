from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from asr_gateway.manifest import (
    ADAPTERS,
    Manifest,
    ManifestError,
    load_manifest,
    validate_manifest,
)

EXAMPLE_MANIFEST = (
    Path(__file__).resolve().parents[1] / "config" / "models.example.toml"
)

TEMPLATE_ADAPTERS = {
    "fihria-asr-0.6b": "fihria",
    "fihria-asr-1.7b": "fihria",
    "moulsot-0.3": "moulsot",
    "voxtral-mini-3b": "voxtral-vllm",
    "voxtral-small-24b": "voxtral-vllm",
    "voxtral-realtime-4b": "voxtral-realtime",
    "voxtral-realtime-4b-arabic": "voxtral-realtime",
}

TEMPLATE_LANGUAGES = {
    "fihria-asr-0.6b": ["ar", "ary"],
    "fihria-asr-1.7b": ["ar", "ary"],
    "moulsot-0.3": ["ar", "ary"],
    "voxtral-mini-3b": ["en", "es", "fr", "pt", "hi", "de", "nl", "it"],
    "voxtral-small-24b": ["en", "es", "fr", "pt", "hi", "de", "nl", "it"],
    "voxtral-realtime-4b": [
        "en",
        "fr",
        "es",
        "de",
        "ru",
        "zh",
        "ja",
        "it",
        "pt",
        "nl",
        "ar",
        "hi",
        "ko",
    ],
    "voxtral-realtime-4b-arabic": [
        "en",
        "fr",
        "es",
        "de",
        "ru",
        "zh",
        "ja",
        "it",
        "pt",
        "nl",
        "ar",
        "hi",
        "ko",
    ],
}


def create_snapshot(directory: Path, adapter: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    spec = ADAPTERS[adapter]
    for name in spec.required_files:
        (directory / name).write_text("{}", encoding="utf-8")
    if spec.required_any_files:
        (directory / spec.required_any_files[0]).write_text("{}", encoding="utf-8")
    if spec.weight_suffix is not None:
        (directory / f"model{spec.weight_suffix}").write_bytes(b"")
    return directory


def render_model(**fields: Any) -> str:
    lines = ["[[models]]"]
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, bool):
            rendered = str(value).lower()
        elif isinstance(value, dict):
            rendered = (
                "{ "
                + ", ".join(
                    f"{name} = {json.dumps(item)}" for name, item in value.items()
                )
                + " }"
            )
        else:
            rendered = json.dumps(value)
        lines.append(f"{key} = {rendered}")
    return "\n".join(lines) + "\n"


def write_manifest(tmp_path: Path, *blocks: str, prefix: str = "") -> Path:
    path = tmp_path / "models.toml"
    path.write_text(prefix + "\n".join(blocks), encoding="utf-8")
    return path


def test_example_manifest_ships_disabled_templates() -> None:
    manifest = load_manifest(EXAMPLE_MANIFEST)
    entries = {entry.id: entry for entry in manifest.models}

    assert manifest.allow_gpu_oversubscription is False
    for model_id, adapter in TEMPLATE_ADAPTERS.items():
        assert model_id in entries, f"missing template {model_id}"
        entry = entries[model_id]
        assert entry.enabled is False
        assert entry.adapter == adapter
        assert entry.languages == TEMPLATE_LANGUAGES[model_id]
        assert entry.capabilities["segments"] is True
        assert entry.capabilities["word_timestamps"] is False
        assert entry.capabilities["diarization"] is False
        assert entry.capabilities["translation"] is False
        assert entry.preload is False
        assert entry.idle_ttl_seconds == 900
        assert entry.chunk_max_seconds == 30
        assert entry.worker_concurrency == 1
        assert entry.gpu_ids
        assert entry.tensor_parallel_size == len(entry.gpu_ids)
        assert 0 < entry.gpu_memory_utilization <= 1
        assert entry.adapter in ADAPTERS


def test_manifest_supports_every_model_field(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fihria")
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="fihria-asr-0.6b",
                enabled=True,
                aliases=["darija-small"],
                adapter="fihria",
                path=str(snapshot),
                worker_url="http://127.0.0.1:9001",
                gpu_ids=[0],
                gpu_memory_utilization=0.35,
                tensor_parallel_size=1,
                preload=True,
                idle_ttl_seconds=1200,
                chunk_max_seconds=45,
                languages=["Darija", "AR"],
                capabilities={"segments": True, "translation": False},
                adapter_options={"max_new_tokens": 512, "batch_size": 4},
                worker_concurrency=2,
            ),
        )
    )

    entry = manifest.models[0]
    assert entry.id == "fihria-asr-0.6b"
    assert entry.enabled is True
    assert entry.aliases == ["darija-small"]
    assert entry.adapter == "fihria"
    assert entry.path == snapshot
    assert entry.gpu_ids == [0]
    assert entry.gpu_memory_utilization == 0.35
    assert entry.tensor_parallel_size == 1
    assert entry.preload is True
    assert entry.idle_ttl_seconds == 1200
    assert entry.chunk_max_seconds == 45
    assert entry.languages == ["ary", "ar"]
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
    assert entry.adapter_options == {"max_new_tokens": 512, "batch_size": 4}
    assert entry.worker_concurrency == 2


def test_manifest_defaults_apply_to_minimal_entries(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="fake-echo",
                enabled=True,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
            ),
        )
    )

    entry = manifest.models[0]
    assert entry.aliases == []
    assert entry.gpu_memory_utilization == 0.9
    assert entry.preload is False
    assert entry.idle_ttl_seconds == 900
    assert entry.chunk_max_seconds == 30
    assert entry.languages == []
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
    assert entry.adapter_options == {}
    assert entry.worker_concurrency == 1


def test_disabled_entry_ignores_path_requirements(tmp_path: Path) -> None:
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="voxtral-template",
                enabled=False,
                adapter="voxtral-vllm",
                path="relative/missing/directory",
                gpu_ids=[0],
                tensor_parallel_size=1,
            ),
        )
    )

    assert manifest.models[0].enabled is False


def test_enabled_entry_requires_an_absolute_path(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="must be absolute"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path="relative/model",
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                ),
            )
        )


def test_enabled_entry_requires_an_existing_readable_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(ManifestError, match="not a readable directory"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path=str(missing),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                ),
            )
        )

    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ManifestError, match="not a readable directory"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path=str(not_a_directory),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                ),
            )
        )


def test_enabled_entry_requires_a_readable_directory(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    snapshot.chmod(0o000)
    try:
        with pytest.raises(ManifestError, match="not readable"):
            load_manifest(
                write_manifest(
                    tmp_path,
                    render_model(
                        id="fake-echo",
                        enabled=True,
                        adapter="fake",
                        path=str(snapshot),
                        gpu_ids=[0],
                        tensor_parallel_size=1,
                    ),
                )
            )
    finally:
        snapshot.chmod(0o755)


def test_voxtral_snapshot_requires_params_and_tekken(tmp_path: Path) -> None:
    snapshot = tmp_path / "voxtral"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"")

    with pytest.raises(ManifestError) as error:
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="voxtral-mini-3b",
                    enabled=True,
                    adapter="voxtral-vllm",
                    path=str(snapshot),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                ),
            )
        )

    message = str(error.value)
    assert "voxtral-mini-3b" in message
    assert "params.json" in message
    assert "tekken.json" in message


def test_voxtral_snapshot_with_required_files_is_valid(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "voxtral", "voxtral-vllm")
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="voxtral-mini-3b",
                enabled=True,
                adapter="voxtral-vllm",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
            ),
        )
    )

    assert manifest.models[0].id == "voxtral-mini-3b"


def test_hf_snapshot_requires_tokenizer_and_weights(tmp_path: Path) -> None:
    snapshot = tmp_path / "qwen"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ManifestError) as error:
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fihria-asr-0.6b",
                    enabled=True,
                    adapter="fihria",
                    path=str(snapshot),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                ),
            )
        )

    message = str(error.value)
    assert "fihria-asr-0.6b" in message
    assert "tokenizer.json" in message
    assert "*.safetensors" in message


def test_unknown_adapter_is_rejected_with_known_adapters(tmp_path: Path) -> None:
    with pytest.raises(ManifestError) as error:
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="mystery-model",
                    enabled=False,
                    adapter="mystery",
                ),
            )
        )

    message = str(error.value)
    assert "unknown adapter" in message
    assert "mystery" in message
    assert "fihria" in message
    assert "voxtral-vllm" in message


def test_unknown_capability_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="unknown capability"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=False,
                    adapter="fake",
                    capabilities={"segments": True, "telepathy": True},
                ),
            )
        )


def test_expanded_capabilities_are_accepted_in_manifests(tmp_path: Path) -> None:
    entry = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="fake-echo",
                enabled=False,
                adapter="fake",
                capabilities={
                    "segments": True,
                    "diarization": True,
                    "translation": True,
                    "speech_translation_targets": ["en", "fr"],
                },
            ),
        )
    ).models[0]
    assert entry.capabilities["diarization"] is True
    assert entry.capabilities["speech_translation_targets"] == ["en", "fr"]


@pytest.mark.parametrize("bad_id", ["Uppercase", "-leading", "has space", "bad/name"])
def test_invalid_model_ids_are_rejected(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(ManifestError, match="model id"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(id=bad_id, enabled=False, adapter="fake"),
            )
        )


def test_invalid_alias_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="alias"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=False,
                    adapter="fake",
                    aliases=["Bad Alias"],
                ),
            )
        )


def test_duplicate_ids_and_aliases_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="'fake-echo'"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(id="fake-echo", enabled=False, adapter="fake"),
                render_model(id="fake-echo", enabled=False, adapter="fake"),
            )
        )

    with pytest.raises(ManifestError, match="'shared'"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="first", enabled=False, adapter="fake", aliases=["shared"]
                ),
                render_model(
                    id="second", enabled=False, adapter="fake", aliases=["shared"]
                ),
            )
        )

    with pytest.raises(ManifestError, match="'fake-echo'"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(id="fake-echo", enabled=False, adapter="fake"),
                render_model(
                    id="other", enabled=False, adapter="fake", aliases=["fake-echo"]
                ),
            )
        )


def test_enabled_entry_requires_non_empty_gpu_ids(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    with pytest.raises(ManifestError, match="gpu_ids"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                ),
            )
        )


def test_gpu_ids_must_be_non_negative_and_unique(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="non-negative"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=False,
                    adapter="fake",
                    gpu_ids=[-1],
                    tensor_parallel_size=1,
                ),
            )
        )

    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=False,
                    adapter="fake",
                    gpu_ids=[0, 0],
                    tensor_parallel_size=2,
                ),
            )
        )


def test_tensor_parallel_size_must_equal_the_number_of_listed_gpus(
    tmp_path: Path,
) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    with pytest.raises(ManifestError, match="tensor_parallel_size"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[0, 1],
                    tensor_parallel_size=1,
                ),
            )
        )

    with pytest.raises(ManifestError, match="tensor_parallel_size"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[0],
                    tensor_parallel_size=2,
                ),
            )
        )

    with pytest.raises(ManifestError, match="tensor_parallel_size"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=False,
                    adapter="fake",
                    tensor_parallel_size=2,
                ),
            )
        )


@pytest.mark.parametrize("utilization", [0.0, -0.1, 1.01])
def test_gpu_memory_utilization_must_be_within_range(
    tmp_path: Path, utilization: float
) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    with pytest.raises(ManifestError, match="gpu_memory_utilization"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="fake-echo",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                    gpu_memory_utilization=utilization,
                ),
            )
        )


def test_reservation_sum_exactly_one_is_allowed(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="first",
                enabled=True,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.6,
            ),
            render_model(
                id="second",
                enabled=True,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.4,
            ),
        )
    )

    assert len(manifest.models) == 2


def test_reservation_sum_over_one_fails(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    with pytest.raises(ManifestError) as error:
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="first",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                    gpu_memory_utilization=0.6,
                ),
                render_model(
                    id="second",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[0],
                    tensor_parallel_size=1,
                    gpu_memory_utilization=0.5,
                ),
            )
        )

    message = str(error.value)
    assert "GPU 0" in message
    assert "1.1" in message
    assert "first" in message
    assert "second" in message
    assert "allow_gpu_oversubscription" in message


@pytest.mark.parametrize("second_gpu", [0, 1])
def test_tensor_parallel_model_reserves_every_listed_gpu(
    tmp_path: Path, second_gpu: int
) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    with pytest.raises(ManifestError, match=f"GPU {second_gpu}"):
        load_manifest(
            write_manifest(
                tmp_path,
                render_model(
                    id="tensor-parallel",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[0, 1],
                    tensor_parallel_size=2,
                    gpu_memory_utilization=0.6,
                ),
                render_model(
                    id="single-gpu",
                    enabled=True,
                    adapter="fake",
                    path=str(snapshot),
                    gpu_ids=[second_gpu],
                    tensor_parallel_size=1,
                    gpu_memory_utilization=0.5,
                ),
            )
        )


def test_models_on_separate_gpus_do_not_conflict(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="first",
                enabled=True,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.8,
            ),
            render_model(
                id="second",
                enabled=True,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[1],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.8,
            ),
        )
    )

    assert [model.id for model in manifest.models] == ["first", "second"]


def test_disabled_models_do_not_count_toward_reservations(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    manifest = load_manifest(
        write_manifest(
            tmp_path,
            render_model(
                id="enabled-model",
                enabled=True,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.8,
            ),
            render_model(
                id="disabled-template",
                enabled=False,
                adapter="fake",
                path=str(snapshot),
                gpu_ids=[0],
                tensor_parallel_size=1,
                gpu_memory_utilization=0.8,
            ),
        )
    )

    assert len(manifest.models) == 2


def test_oversubscription_override_converts_error_to_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    path = write_manifest(
        tmp_path,
        render_model(
            id="first",
            enabled=True,
            adapter="fake",
            path=str(snapshot),
            gpu_ids=[0],
            tensor_parallel_size=1,
            gpu_memory_utilization=0.8,
        ),
        render_model(
            id="second",
            enabled=True,
            adapter="fake",
            path=str(snapshot),
            gpu_ids=[0],
            tensor_parallel_size=1,
            gpu_memory_utilization=0.7,
        ),
        prefix="allow_gpu_oversubscription = true\n\n",
    )

    with caplog.at_level(logging.WARNING, logger="asr_gateway.manifest"):
        manifest = load_manifest(path)

    assert manifest.allow_gpu_oversubscription is True
    assert any(
        "GPU 0" in record.getMessage() and "1.5" in record.getMessage()
        for record in caplog.records
    )


def test_validate_manifest_is_reusable_and_returns_warnings(tmp_path: Path) -> None:
    snapshot = create_snapshot(tmp_path / "snapshot", "fake")
    manifest = Manifest.model_validate(
        {
            "allow_gpu_oversubscription": True,
            "models": [
                {
                    "id": "first",
                    "enabled": True,
                    "adapter": "fake",
                    "path": str(snapshot),
                    "gpu_ids": [0],
                    "tensor_parallel_size": 1,
                    "gpu_memory_utilization": 0.7,
                },
                {
                    "id": "second",
                    "enabled": True,
                    "adapter": "fake",
                    "path": str(snapshot),
                    "gpu_ids": [0],
                    "tensor_parallel_size": 1,
                    "gpu_memory_utilization": 0.5,
                },
            ],
        }
    )

    warnings = validate_manifest(manifest)

    assert len(warnings) == 1
    assert "GPU 0" in warnings[0]
    assert "1.2" in warnings[0]
    assert "first" in warnings[0]
    assert "second" in warnings[0]
