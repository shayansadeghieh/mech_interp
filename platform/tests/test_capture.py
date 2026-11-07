import gc

import pytest
import torch

from activation_monitor.capture import CaptureSpec, capture_request
from activation_monitor.runtime import FrozenModel, ModelSpec


def request(prompt="hello hello"):
    return {"id": "example", "prompt": prompt, "metadata": {"label": 1}}


def hooks(runtime):
    return [len(layer._forward_hooks) for layer in runtime.model.model.layers]


@pytest.mark.parametrize("prompt", ["hello", "hello hello hello"])
def test_prefill_values_match_reference_and_generation_is_unchanged(tiny_runtime, prompt):
    runtime = tiny_runtime
    # Force several decode steps, so overwriting prefill activations would be caught.
    runtime.model.generation_config.eos_token_id = None
    encoded = runtime.encode(prompt, 16)
    before = hooks(runtime)
    baseline = runtime.generate(encoded, 3)
    with torch.inference_mode():
        reference = runtime.model(**encoded, output_hidden_states=True, use_cache=False)
    record, values = capture_request(runtime, request(prompt), CaptureSpec((1, 0)), 16, 3)
    assert hooks(runtime) == before
    assert record["generated_token_ids"] == baseline[0, encoded["input_ids"].shape[-1] :].tolist()
    assert record["capture_token_position"] == encoded["input_ids"].shape[-1] - 1
    assert record["metadata"] == {"label": 1}
    torch.testing.assert_close(values[1], reference.hidden_states[1][0, -1])
    # HF's last hidden state includes final RMSNorm; our last-block output deliberately does not.
    with torch.inference_mode():
        normalized = runtime.model.model.norm(values[0])
    torch.testing.assert_close(normalized, reference.hidden_states[-1][0, -1])
    assert values.shape == (2, 16)
    assert values.device.type == "cpu" and not values.requires_grad
    assert values.untyped_storage().nbytes() == values.numel() * values.element_size()


def test_capture_is_independent_of_later_generation(tiny_runtime):
    runtime = tiny_runtime
    _, short = capture_request(runtime, request(), CaptureSpec((0, 1)), 16, 1)
    _, long = capture_request(runtime, request(), CaptureSpec((0, 1)), 16, 5)
    torch.testing.assert_close(short, long, rtol=0, atol=0)


def test_generation_error_removes_hooks(tiny_runtime, monkeypatch):
    runtime = tiny_runtime
    original = runtime.generate

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("generation failed")

    monkeypatch.setattr(runtime, "generate", fail)
    with pytest.raises(RuntimeError, match="generation failed"):
        capture_request(runtime, request(), CaptureSpec((0, 1)), 16, 3)
    assert hooks(runtime) == [0, 0]


def test_partial_registration_error_removes_earlier_hooks(tiny_runtime, monkeypatch):
    def fail(*_):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(tiny_runtime.model.model.layers[1], "register_forward_hook", fail)
    with pytest.raises(RuntimeError, match="registration failed"):
        capture_request(tiny_runtime, request(), CaptureSpec((0, 1)), 16, 3)
    assert hooks(tiny_runtime) == [0, 0]


def test_nonfinite_values_fail_and_preserve_existing_hooks(tiny_runtime):
    layer = tiny_runtime.model.model.layers[0]
    handle = layer.register_forward_hook(lambda _m, _i, out: torch.full_like(out, float("nan")))
    try:
        with pytest.raises(ValueError, match="Non-finite"):
            capture_request(tiny_runtime, request(), CaptureSpec((0,)), 16, 3)
        assert hooks(tiny_runtime) == [1, 0]
    finally:
        handle.remove()


@pytest.mark.parametrize("layers", [(), (-1,), (0, 0), (True,)])
def test_invalid_layer_spec(layers):
    with pytest.raises(ValueError):
        CaptureSpec(layers)


def test_out_of_range_layer_fails_without_hooks(tiny_runtime):
    with pytest.raises(ValueError, match="between 0 and 1"):
        capture_request(tiny_runtime, request(), CaptureSpec((2,)), 16, 3)
    assert hooks(tiny_runtime) == [0, 0]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Requires an Apple GPU")
def test_repeated_mps_capture_preserves_tokens_and_releases_device_tensors(tiny_runtime):
    runtime = tiny_runtime
    runtime.model.to(device="mps", dtype=torch.float16)
    runtime.device = torch.device("mps")
    encoded = runtime.encode("hello hello", 16)
    baseline = runtime.generate(encoded, 3)[0, 2:].tolist()
    del encoded
    capture_request(runtime, request(), CaptureSpec((0, 1)), 16, 3)
    torch.mps.synchronize()
    gc.collect()
    allocated = torch.mps.current_allocated_memory()
    for _ in range(8):
        record, values = capture_request(runtime, request(), CaptureSpec((0, 1)), 16, 3)
        assert record["generated_token_ids"] == baseline
        assert values.device.type == "cpu"
        assert hooks(runtime) == [0, 0]
        del record, values
    torch.mps.synchronize()
    gc.collect()
    # Compare live tensors, not allocator/driver caches, which may grow legitimately.
    assert torch.mps.current_allocated_memory() <= allocated + 4096


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Requires an Apple GPU")
def test_mps_capture_matches_cpu_across_prompt_lengths(tiny_checkpoint):
    cpu = FrozenModel.load(ModelSpec(str(tiny_checkpoint)), torch.device("cpu"))
    mps = FrozenModel.load(ModelSpec(str(tiny_checkpoint)), torch.device("mps"))
    assert mps.model.config._attn_implementation == "eager"
    cpu.model.set_attn_implementation("eager")
    for runtime in (cpu, mps):
        runtime.model.config.max_position_embeddings = 128
    previous = {}
    # Vary lengths and revisit them: a single tiny forward missed the full-model
    # SDPA corruption observed during the first sentiment capture on macOS 14.3.
    for length in (39, 72, 80, 107, 80, 72, 39):
        row = request(" ".join(["hello", "unknown"] * (length // 2) + ["hello"] * (length % 2)))
        cpu_record, expected = capture_request(cpu, row, CaptureSpec((0, 1)), 128, 1)
        mps_record, actual = capture_request(mps, row, CaptureSpec((0, 1)), 128, 1)
        assert mps_record["generated_token_ids"] == cpu_record["generated_token_ids"]
        torch.testing.assert_close(actual.float(), expected, rtol=0.03, atol=0.01)
        if length in previous:
            torch.testing.assert_close(actual, previous[length], rtol=0, atol=0)
        previous[length] = actual
