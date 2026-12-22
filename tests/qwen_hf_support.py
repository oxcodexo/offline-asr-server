from __future__ import annotations

import json
import struct
from pathlib import Path

DEFAULT_EOS_IDS = {"fihria": 2, "moulsot": 151645}
DEFAULT_ASR_TEXT_IDS = {"fihria": 61, "moulsot": 151704}

FIHIRIA_REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.json",
)
MOULSOT_REQUIRED_FILES = (
    *FIHIRIA_REQUIRED_FILES,
    "added_tokens.json",
)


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


def write_qwen_snapshot(
    directory: Path,
    *,
    adapter: str = "fihria",
    eos_token_id: int | None = None,
    weight_dtype: str = "BF16",
    omit: tuple[str, ...] = (),
    sharded: bool = False,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    eos_id = eos_token_id if eos_token_id is not None else DEFAULT_EOS_IDS[adapter]
    asr_text_id = DEFAULT_ASR_TEXT_IDS[adapter]
    files: dict[str, str] = {
        "config.json": json.dumps(
            {
                "architectures": ["Qwen3ASRForConditionalGeneration"],
                "model_type": "qwen3_asr",
                "dtype": "bfloat16",
                "eos_token_id": [eos_id, 0],
            }
        ),
        "generation_config.json": json.dumps(
            {"eos_token_id": [eos_id], "pad_token_id": asr_text_id}
        ),
        "preprocessor_config.json": json.dumps(
            {
                "chunk_length": 30,
                "feature_extractor_type": "WhisperFeatureExtractor",
                "feature_size": 128,
                "n_samples": 480000,
                "processor_class": "Qwen3ASRProcessor",
            }
        ),
        "tokenizer_config.json": json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|im_end|>",
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    str(eos_id): {"content": "<|im_end|>", "special": True},
                    str(asr_text_id): {"content": "<asr_text>", "special": True},
                },
            }
        ),
        "tokenizer.json": json.dumps(
            {
                "added_tokens": [
                    {"id": eos_id, "content": "<|im_end|>", "special": True},
                    {"id": asr_text_id, "content": "<asr_text>", "special": True},
                ],
                "model": {"type": "BPE", "vocab": {"hello": 1}},
            }
        ),
        "vocab.json": json.dumps({"<|im_end|>": eos_id, "<asr_text>": asr_text_id}),
        "merges.txt": "#version: 0.2\n",
        "special_tokens_map.json": json.dumps(
            {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}
        ),
        "chat_template.json": json.dumps(
            {"chat_template": "{{ messages }}<|audio_pad|>"}
        ),
    }
    if adapter == "moulsot":
        files["added_tokens.json"] = json.dumps(
            {"<|im_end|>": eos_id, "<asr_text>": asr_text_id}
        )
    for name, content in files.items():
        if name in omit:
            continue
        (directory / name).write_text(content, encoding="utf-8")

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
    return directory
