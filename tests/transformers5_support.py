from __future__ import annotations

import array
import json
import struct
import wave
from pathlib import Path

from asr_worker_transformers5.snapshot import REQUIRED_FILES_BY_ADAPTER

VOXTRAL_REQUIRED_FILES = REQUIRED_FILES_BY_ADAPTER["voxtral-realtime"]
GENERIC_REQUIRED_FILES = REQUIRED_FILES_BY_ADAPTER["hf-generic"]

GENERIC_MODEL_TYPES = {
    "WhisperForConditionalGeneration": "whisper",
    "Speech2TextForConditionalGeneration": "speech_to_text",
    "Wav2Vec2ForCTC": "wav2vec2",
    "Wav2Vec2ConformerForCTC": "wav2vec2-conformer",
    "HubertForCTC": "hubert",
    "WavLMForCTC": "wavlm",
    "UniSpeechForCTC": "unispeech",
}


def safetensors_bytes(
    *, dtype: str = "BF16", tensor_name: str = "weight"
) -> bytes:
    header = json.dumps(
        {
            tensor_name: {
                "dtype": dtype,
                "shape": [1],
                "data_offsets": [0, 2],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + b"\x00\x00"


def write_weights(
    directory: Path,
    *,
    weight_dtype: str = "BF16",
    omit: tuple[str, ...] = (),
    sharded: bool = False,
) -> None:
    if sharded:
        if "model.safetensors.index.json" not in omit:
            (directory / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {
                            "a": "model-00001-of-00002.safetensors",
                            "b": "model-00002-of-00002.safetensors",
                        },
                    }
                ),
                encoding="utf-8",
            )
        for shard in (
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ):
            if shard not in omit:
                (directory / shard).write_bytes(
                    safetensors_bytes(dtype=weight_dtype)
                )
    elif "model.safetensors" not in omit:
        (directory / "model.safetensors").write_bytes(
            safetensors_bytes(dtype=weight_dtype)
        )


def write_voxtral_snapshot(
    directory: Path,
    *,
    variant: str = "realtime",
    weight_dtype: str = "BF16",
    omit: tuple[str, ...] = (),
    sharded: bool = False,
    include_processor_config: bool = True,
    include_generation_config: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab_size = 131_072 if variant == "realtime" else 130_072
    files: dict[str, str] = {
        "config.json": json.dumps(
            {
                "architectures": ["VoxtralRealtimeForConditionalGeneration"],
                "model_type": "voxtral_realtime",
                "dtype": "bfloat16",
                "audio_config": {
                    "model_type": "voxtral_realtime_encoder",
                    "num_mel_bins": 128,
                },
                "audio_length_per_tok": 8,
                "default_num_delay_tokens": 6,
                "downsample_factor": 4,
                "text_config": {
                    "model_type": "voxtral_realtime_text",
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                    "vocab_size": vocab_size,
                    "max_position_embeddings": 131_072,
                },
            }
        ),
        "params.json": json.dumps(
            {
                "max_model_length": 131_072,
                "vocab_size": vocab_size,
                "dim": 3072,
                "n_layers": 26,
            }
        ),
        "tekken.json": json.dumps(
            {
                "config": {"model_id": "voxtral-realtime-fixture"},
                "vocab": [{"piece": "hello", "rank": 0}],
                "special_tokens": [{"token": "<unk>", "rank": 0}],
                "audio": {
                    "sampling_rate": 16_000,
                    "frame_rate": 12.5,
                    "audio_encoding_config": {
                        "num_mel_bins": 128,
                        "hop_length": 160,
                        "window_size": 400,
                    },
                    "transcription_delay_ms": 480,
                    "transcription_format": "streaming",
                },
            }
        ),
        "generation_config.json": json.dumps(
            {
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 11,
                "transformers_version": "5.2.0",
            }
        ),
        "processor_config.json": json.dumps(
            {
                "feature_extractor": {
                    "feature_extractor_type": "VoxtralRealtimeFeatureExtractor",
                    "feature_size": 128,
                    "hop_length": 160,
                    "sampling_rate": 16_000,
                    "win_length": 400,
                },
                "processor_class": "VoxtralRealtimeProcessor",
            }
        ),
    }
    if not include_processor_config:
        files.pop("processor_config.json")
    if not include_generation_config:
        files.pop("generation_config.json")
    if variant == "arabic":
        files["normalization.py"] = "# local Arabic normalization fixture\n"
    for name, content in files.items():
        if name in omit:
            continue
        (directory / name).write_text(content, encoding="utf-8")
    write_weights(directory, weight_dtype=weight_dtype, omit=omit, sharded=sharded)
    return directory


def write_generic_snapshot(
    directory: Path,
    *,
    architecture: str = "WhisperForConditionalGeneration",
    model_type: str | None = None,
    weight_dtype: str = "BF16",
    omit: tuple[str, ...] = (),
    sharded: bool = False,
    auto_map: dict[str, object] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    resolved_model_type = (
        model_type if model_type is not None else GENERIC_MODEL_TYPES.get(architecture, "custom")
    )
    is_ctc = architecture.endswith("ForCTC")
    config: dict[str, object] = {
        "architectures": [architecture],
        "model_type": resolved_model_type,
        "dtype": "bfloat16",
        "vocab_size": 51865 if is_ctc else 51866,
    }
    if not is_ctc:
        config["eos_token_id"] = 50_257
    if auto_map is not None:
        config["auto_map"] = auto_map

    if architecture == "WhisperForConditionalGeneration":
        processor_class = "WhisperProcessor"
        feature_extractor_type = "WhisperFeatureExtractor"
    elif architecture == "Speech2TextForConditionalGeneration":
        processor_class = "Speech2TextProcessor"
        feature_extractor_type = "Speech2TextFeatureExtractor"
    else:
        processor_class = "Wav2Vec2Processor"
        feature_extractor_type = "Wav2Vec2FeatureExtractor"

    files: dict[str, str] = {
        "config.json": json.dumps(config),
        "generation_config.json": json.dumps({"eos_token_id": 50_257}),
        "preprocessor_config.json": json.dumps(
            {
                "processor_class": processor_class,
                "feature_extractor_type": feature_extractor_type,
                "sampling_rate": 16_000,
                "feature_size": 80,
            }
        ),
        "tokenizer_config.json": json.dumps(
            {"tokenizer_class": "WhisperTokenizer", "eos_token": "<|endoftext|>"}
        ),
        "tokenizer.json": json.dumps(
            {
                "added_tokens": [],
                "model": {"type": "BPE", "vocab": {"hello": 1}},
            }
        ),
    }
    for name, content in files.items():
        if name in omit:
            continue
        (directory / name).write_text(content, encoding="utf-8")
    write_weights(directory, weight_dtype=weight_dtype, omit=omit, sharded=sharded)
    return directory


def write_local_module(
    directory: Path,
    *,
    module_name: str = "modeling_custom",
    class_name: str = "CustomModel",
) -> Path:
    path = directory / f"{module_name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"class {class_name}:\n    pass\n", encoding="utf-8")
    return path


def write_chunk_wav(
    path: Path,
    seconds: float,
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
    sample_width: int = 2,
) -> Path:
    frame_count = round(seconds * sample_rate)
    if sample_width == 2:
        samples = array.array("h", [1000] * (frame_count * channels))
        payload = samples.tobytes()
    else:
        samples = array.array("b", [10] * (frame_count * channels))
        payload = samples.tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(payload)
    return path
