"""Capture only final-prompt activations from a serial, batch-one Qwen3 runtime."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from activation_monitor.checkpoint import checkpoint_files
from activation_monitor.dataset import DatasetWriter, iter_requests
from activation_monitor.memory import MemorySampler
from activation_monitor.runtime import FrozenModel, ModelSpec, synchronize


@dataclass(frozen=True)
class CaptureSpec:
    layers: tuple[int, ...]

    def __post_init__(self):
        if not self.layers or any(type(layer) is not int or layer < 0 for layer in self.layers):
            raise ValueError("layers must be nonempty, zero-based, nonnegative integer indices")
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("Duplicate layer indices are not allowed")

    def validate_model(self, runtime: FrozenModel) -> None:
        if runtime.model.config.model_type != "qwen3":
            raise ValueError("Activation capture currently supports the Qwen3 architecture only")
        count = len(runtime.model.model.layers)
        if max(self.layers) >= count:
            raise ValueError(f"Layer indices must be between 0 and {count - 1}")

    def describe(self) -> dict:
        return {
            "layers": list(self.layers),
            "layer_indexing": "zero_based",
            "hook": "model.layers[i].output",
            "representation": "residual_stream_after_decoder_block_before_final_model_norm",
            "token_selection": "last_prompt_token_including_chat_template_generation_prefix",
            "preprocessing": "none",
            "aggregation": "none",
            "tensor_axes": ["request", "layer", "hidden_dimension"],
        }


@torch.inference_mode()
def capture_request(
    runtime: FrozenModel,
    request: dict,
    spec: CaptureSpec,
    max_input_tokens: int,
    max_new_tokens: int,
) -> tuple[dict, torch.Tensor]:
    """Observe the first forward call during generation; never capture decode tokens.

    This function owns temporary hooks on runtime.model and must be called serially.
    Hooks return None and copy only one vector per layer onto the CPU.
    """
    spec.validate_model(runtime)
    encoded = runtime.encode(request["prompt"], max_input_tokens)
    runtime.validate_context(encoded, max_new_tokens)
    input_length = encoded["input_ids"].shape[-1]
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def hook_for(layer: int):
        def hook(_module, _inputs, output):
            if layer in captured:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            expected = (1, input_length, runtime.model.config.hidden_size)
            if not isinstance(hidden, torch.Tensor) or tuple(hidden.shape) != expected:
                raise ValueError(f"Unexpected prefill activation shape at layer {layer}")
            # copy=True also matters on CPU: a view must not retain the entire prompt tensor.
            vector = hidden[0, -1, :].detach().to(device="cpu", copy=True).contiguous()
            if not torch.isfinite(vector).all():
                raise ValueError(f"Non-finite activations at layer {layer}")
            captured[layer] = vector

        return hook

    synchronize(runtime.device)
    started = perf_counter()
    try:
        for layer in spec.layers:
            handles.append(runtime.model.model.layers[layer].register_forward_hook(hook_for(layer)))
        output = runtime.generate(encoded, max_new_tokens)
        synchronize(runtime.device)
    finally:
        for handle in handles:
            handle.remove()
    elapsed = perf_counter() - started
    if set(captured) != set(spec.layers):
        raise RuntimeError("Generation did not visit every requested layer")
    prompt_ids = encoded["input_ids"][0].tolist()
    generated_ids = output[0, input_length:].tolist()
    eos = runtime.model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    record = {
        **request,
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated_ids,
        "response": runtime.tokenizer.decode(generated_ids, skip_special_tokens=True),
        "input_tokens": input_length,
        "generated_tokens": len(generated_ids),
        "capture_token_position": input_length - 1,
        "capture_token_id": prompt_ids[-1],
        "finish_reason": "eos" if generated_ids and generated_ids[-1] in eos_ids else "length",
        "generation_with_capture_seconds": elapsed,
    }
    return record, torch.stack([captured[layer] for layer in spec.layers])


def capture_dataset(
    input_path: Path,
    output_path: Path,
    model_spec: ModelSpec,
    device: torch.device,
    capture_spec: CaptureSpec,
    max_input_tokens: int,
    max_new_tokens: int,
    shard_size: int,
    environment: dict,
    progress=None,
) -> dict:
    if not input_path.is_file():
        raise ValueError(f"Input file does not exist: {input_path}")
    if max_input_tokens < 1 or max_new_tokens < 1:
        raise ValueError("Token limits must be positive")
    with DatasetWriter(output_path, shard_size) as writer:
        snapshot = writer.snapshot_input(input_path)
        local_path = Path(model_spec.model_id)
        local_files = checkpoint_files(local_path) if local_path.is_dir() else None
        with MemorySampler(device) as memory:
            started = perf_counter()
            runtime = FrozenModel.load(model_spec, device)
            load_seconds = perf_counter() - started
            capture_spec.validate_model(runtime)
            template = runtime.tokenizer.get_chat_template()
            writer.manifest.update(
                model={
                    "id": str(local_path.resolve()) if local_files else model_spec.model_id,
                    "local_files": local_files,
                    "requested_revision": model_spec.revision,
                    "resolved_revision": runtime.revision,
                    "architecture": runtime.model.config.model_type,
                    "config": runtime.model.config.to_dict(),
                    "dtype": str(runtime.model.dtype),
                    "attention_implementation": runtime.model.config._attn_implementation,
                    "device": str(device),
                    "adapter": None,
                    "quantization": None,
                    "parameters_frozen": all(
                        not p.requires_grad for p in runtime.model.parameters()
                    ),
                },
                tokenizer={
                    "class": type(runtime.tokenizer).__name__,
                    "revision": runtime.revision,
                    "chat_template": template,
                    "chat_template_sha256": sha256(template.encode()).hexdigest(),
                    "backend_sha256": sha256(
                        runtime.tokenizer.backend_tokenizer.to_str().encode()
                    ).hexdigest(),
                    "add_generation_prompt": True,
                    "add_special_tokens": False,
                },
                capture=capture_spec.describe(),
                generation={
                    "model_generation_config": runtime.model.generation_config.to_dict(),
                    "do_sample": False,
                    "use_cache": True,
                    "batch_size": 1,
                    "max_input_tokens": max_input_tokens,
                    "max_new_tokens": max_new_tokens,
                },
                environment=environment,
                download_and_load_seconds=load_seconds,
            )
            writer.checkpoint()
            # The snapshot was validated above; do not keep another growing ID set here.
            for index, request in enumerate(iter_requests(snapshot, check_duplicates=False), 1):
                record, vectors = capture_request(
                    runtime, request, capture_spec, max_input_tokens, max_new_tokens
                )
                writer.append(record, vectors)
                if progress:
                    progress(index, writer.manifest["input"]["record_count"])
                del record, vectors
            if local_files is not None and checkpoint_files(local_path) != local_files:
                raise ValueError(
                    "Local checkpoint changed during capture; retry after saving finishes"
                )
        writer.manifest["memory"] = memory.report()
    return {
        "status": writer.manifest["status"],
        "output": str(output_path.resolve()),
        "record_count": writer.manifest["record_count"],
        "shard_count": len(writer.manifest["shards"]),
        "layers": list(capture_spec.layers),
        "memory": writer.manifest["memory"],
    }
