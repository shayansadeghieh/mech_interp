"""Content identity for complete local Hugging Face Qwen checkpoints."""

import json
from pathlib import Path

from activation_monitor.dataset import file_sha256


def checkpoint_files(directory: Path) -> dict[str, str]:
    """Hash inference files only; never include optimizer state or execute local code."""
    if (directory / "adapter_config.json").exists():
        raise ValueError("Merge the fine-tuning adapter and save a full checkpoint first")
    required = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    # Match Transformers' precedence when a directory contains stale shard files
    # as well as a newer single-file save.
    if (directory / "model.safetensors").is_file():
        required.add("model.safetensors")
    elif (directory / "model.safetensors.index.json").is_file():
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        if not shards or any(
            Path(name).name != name or not name.endswith(".safetensors") for name in shards
        ):
            raise ValueError("Checkpoint contains invalid safetensors shard paths")
        required.update(shards)
        required.add("model.safetensors.index.json")
    else:
        required.add("model.safetensors")
    optional = {
        "generation_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    }
    names = required | {name for name in optional if (directory / name).is_file()}
    for name in names:
        if not (directory / name).is_file():
            raise ValueError(f"Full checkpoint is missing {name}: {directory}")
    config = json.loads((directory / "config.json").read_text())
    if config.get("model_type") != "qwen3" or config.get("quantization_config"):
        raise ValueError("Bundles currently support unquantized, full Qwen3 checkpoints")
    return {name: file_sha256(directory / name) for name in sorted(names)}
