"""Post-fine-tuning pipeline: capture -> train/evaluate -> publish a probe bundle."""

from importlib.metadata import version
from pathlib import Path

import torch

from activation_monitor.bundle import package_probe, validate_sentiment_input, write_json
from activation_monitor.capture import CaptureSpec, capture_dataset
from activation_monitor.runtime import ModelSpec


def build_bundle(
    output: Path,
    *,
    input_path: Path | None = None,
    capture_path: Path | None = None,
    model_spec: ModelSpec | None = None,
    device: torch.device | None = None,
    layers: tuple[int, ...] | None = None,
    max_input_tokens: int = 512,
    max_new_tokens: int = 4,
    shard_size: int = 32,
    seed: int = 42,
    min_validation_accuracy: float = 0.8,
    progress=None,
) -> dict:
    """Call after saving a completed checkpoint; never changes or fine-tunes the LLM.

    Exactly one of input_path or capture_path is required. Only output/bundle is
    intended for distribution. Work products stay under output for reproducibility.
    """
    from activation_monitor.probes import train_probes

    if (input_path is None) == (capture_path is None):
        raise ValueError("Supply exactly one of input_path or capture_path")
    if not 0 <= min_validation_accuracy <= 1:
        raise ValueError("Minimum validation accuracy must be between 0 and 1")
    if input_path is not None:
        if model_spec is None or device is None or layers is None:
            raise ValueError("A new capture requires model_spec, device and layers")
        CaptureSpec(layers)
        validate_sentiment_input(input_path)
    elif any(value is not None for value in (model_spec, device, layers)):
        raise ValueError("A reused capture already specifies its model, device and layers")
    output.mkdir(parents=True, exist_ok=False)
    status = {
        "schema_version": 1,
        "status": "running",
        "stage": "preflight",
        "seed": seed,
        "minimum_validation_accuracy": min_validation_accuracy,
    }

    def stage(name):
        status["stage"] = name
        write_json(output / "build.json", status)
        if progress:
            progress(name)

    try:
        if input_path is not None:
            stage("capture")
            capture_path = output / "capture"
            capture_dataset(
                input_path,
                capture_path,
                model_spec,
                device,
                CaptureSpec(layers),
                max_input_tokens,
                max_new_tokens,
                shard_size,
                {name: version(name) for name in ("torch", "transformers")},
                progress=(
                    lambda done, total: (
                        progress(f"capture {done}/{total}")
                        if done == 1 or done % 25 == 0 or done == total
                        else None
                    )
                )
                if progress
                else None,
            )
        else:
            # Packaging checks the same contract again against the hashed capture snapshot.
            validate_sentiment_input(capture_path / "input.jsonl")
        stage("train")
        train_probes(capture_path, output / "probes", seed)
        stage("package")
        bundle = package_probe(
            capture_path, output / "probes", output / "bundle", min_validation_accuracy
        )
        status.update(
            status="complete",
            stage="complete",
            bundle="bundle",
            bundle_id=bundle.manifest["bundle_id"],
            selected_layer=bundle.manifest["probe"]["layer"],
        )
        write_json(output / "build.json", status)
        return {**status, "output": str(output.resolve())}
    except BaseException as error:
        status.update(status="failed", error=str(error) or type(error).__name__)
        write_json(output / "build.json", status)
        raise
