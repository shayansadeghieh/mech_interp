"""Portable, checked model/probe packages. No serving process or training imports on load."""

import json
import re
import shutil
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from activation_monitor.checkpoint import checkpoint_files
from activation_monitor.dataset import file_sha256, iter_requests


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_sentiment_input(path: Path) -> None:
    """Check the supported task contract before loading a model or assigning a metric name."""
    from activation_monitor.sentiment import PROMPT_TEMPLATE, SPLITS, text_fingerprint

    classes = {split: set() for split in SPLITS}
    seen = set()
    for row in iter_requests(path):
        meta = row["metadata"]
        review, split, label = meta.get("review"), meta.get("split"), meta.get("label")
        if split not in SPLITS or type(label) is not int or label not in (0, 1):
            raise ValueError("Sentiment inputs require split and binary integer label metadata")
        if not isinstance(review, str) or not review.strip():
            raise ValueError("Sentiment inputs require nonempty metadata.review")
        if row["prompt"] != PROMPT_TEMPLATE.format(review=review):
            raise ValueError("Input prompt does not match the supported sentiment template")
        fingerprint = text_fingerprint(review)
        if fingerprint in seen:
            raise ValueError("Duplicate review in sentiment input")
        seen.add(fingerprint)
        classes[split].add(label)
    if any(labels != {0, 1} for labels in classes.values()):
        raise ValueError("Both classes are required in train, validation and test")


def _identity(manifest: dict) -> str:
    content = {key: value for key, value in manifest.items() if key != "bundle_id"}
    return sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _safe_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Invalid bundle file path: {name}")
    return path


@dataclass
class ProbeBundle:
    directory: Path
    manifest: dict
    weights: np.ndarray
    bias: float

    @classmethod
    def load(cls, directory: Path):
        try:
            return cls._load(directory)
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("Malformed bundle metadata") from error

    @classmethod
    def _load(cls, directory: Path):
        directory = directory.resolve()
        manifest = json.loads((directory / "bundle.json").read_text())
        if (
            manifest.get("schema_version") != 1
            or manifest.get("status") != "ready"
            or manifest.get("format") != "activation-monitor.bundle"
        ):
            raise ValueError("Expected a ready activation-monitor bundle with schema version 1")
        if manifest.get("bundle_id") != _identity(manifest):
            raise ValueError("Bundle manifest identity mismatch")
        required = {"probe.npz", "probe.json", "evaluation.json", "capture-manifest.json"}
        if not required.issubset(manifest["files"]):
            raise ValueError("Bundle is missing required artifacts")
        for name, digest in manifest["files"].items():
            if file_sha256(_safe_file(directory, name)) != digest:
                raise ValueError(f"Bundle checksum mismatch: {name}")
        probe = json.loads((directory / "probe.json").read_text())
        capture = json.loads((directory / "capture-manifest.json").read_text())
        report = json.loads((directory / "evaluation.json").read_text())
        if capture["status"] != "complete" or report["status"] != "complete":
            raise ValueError("Bundle requires completed capture and evaluation")
        if (
            probe["capture_manifest_sha256"] != manifest["files"]["capture-manifest.json"]
            or report["capture_manifest_sha256"] != probe["capture_manifest_sha256"]
            or probe["weights_sha256"] != manifest["files"]["probe.npz"]
        ):
            raise ValueError("Probe, evaluation and capture provenance do not match")
        for key in ("model", "tokenizer", "capture"):
            if probe[key] != capture[key] or report[key] != capture[key]:
                raise ValueError(f"Inconsistent bundle {key} metadata")
        model = capture["model"]
        layer = probe["layer"]
        if (
            layer != report["selected_layer"]
            or layer != manifest["probe"]["layer"]
            or layer not in capture["capture"]["layers"]
            or type(layer) is not int
            or not 0 <= layer < model["config"]["num_hidden_layers"]
        ):
            raise ValueError("Invalid selected probe layer")
        if (
            probe["classes"] != ["negative", "positive"]
            or manifest["probe"]["classes"] != probe["classes"]
            or manifest["probe"]["weights"] != "probe.npz"
            or probe["weights_file"] != "probe.npz"
        ):
            raise ValueError("Unsupported probe classes")
        selected = next((row for row in report["layers"] if row["layer"] == layer), None)
        gate = manifest["validation_gate"]
        if (
            selected is None
            or not 0 <= gate["minimum_accuracy"] <= 1
            or gate["observed_accuracy"] != selected["validation"]["accuracy"]
            or not gate["minimum_accuracy"] <= gate["observed_accuracy"] <= 1
        ):
            raise ValueError("Bundle does not satisfy its validation gate")
        source = manifest["model_source"]
        if source["kind"] == "local":
            if source["path"] != "model" or not model.get("local_files"):
                raise ValueError("Missing local checkpoint identity")
            actual = checkpoint_files(directory / "model")
            if actual != model["local_files"] or any(
                manifest["files"].get(f"model/{name}") != digest for name, digest in actual.items()
            ):
                raise ValueError("Bundled checkpoint differs from captured model")
        elif source["kind"] == "hub":
            if (
                not re.fullmatch(r"[0-9a-f]{40}", source["revision"])
                or source["id"] != model["id"]
                or source["revision"] != model["resolved_revision"]
                or model.get("local_files")
            ):
                raise ValueError("Hub model must match the exact captured commit")
        else:
            raise ValueError("Unknown model source")
        with np.load(directory / "probe.npz", allow_pickle=False) as arrays:
            weights = arrays["weights"].astype(np.float64)
            bias = arrays["bias"]
            if (
                weights.shape != (model["config"]["hidden_size"],)
                or bias.shape != ()
                or not np.isfinite(weights).all()
                or not np.isfinite(bias).all()
            ):
                raise ValueError("Invalid probe dimensions or non-finite coefficients")
            bias = float(bias)
        return cls(directory, manifest, weights, bias)

    def predict_positive(self, activations: np.ndarray) -> np.ndarray:
        """Reference scoring on raw, unnormalized block-output vectors."""
        activations = np.asarray(activations, dtype=np.float64)
        if (
            activations.ndim < 1
            or activations.shape[-1] != self.weights.size
            or not np.isfinite(activations).all()
        ):
            raise ValueError("Expected finite raw activations with the bundled hidden dimension")
        logits = activations @ self.weights + self.bias
        return np.exp(-np.logaddexp(0, -logits))

    def torch_head(self, device):
        """Frozen FP32 linear head for a future inference worker; returns logits."""
        import torch

        class FrozenHead(torch.nn.Module):
            def __init__(self, weights, bias):
                super().__init__()
                # Buffers avoid random initialization and do not alter the LLM's RNG state.
                self.register_buffer(
                    "weight", torch.tensor(weights[None, :], device=device, dtype=torch.float32)
                )
                self.register_buffer(
                    "bias", torch.tensor([bias], device=device, dtype=torch.float32)
                )

            def forward(self, activations):
                return torch.nn.functional.linear(
                    activations.detach().float(), self.weight, self.bias
                )

        return FrozenHead(self.weights, self.bias).eval()

    def load_runtime(self, device):
        """Load the bound model, refusing unvalidated backend/precision/library changes."""
        from activation_monitor.runtime import FrozenModel, ModelSpec

        capture = json.loads((self.directory / "capture-manifest.json").read_text())
        model = capture["model"]
        dtype = "torch.float32" if device.type == "cpu" else "torch.float16"
        attention = "eager" if device.type == "mps" else "sdpa"
        if (
            model["dtype"] != dtype
            or model["attention_implementation"] != attention
            or model["device"].split(":")[0] != device.type
        ):
            raise ValueError("Backend or precision differs from capture; revalidate on this device")
        for name in ("torch", "transformers"):
            if capture["environment"].get(name) != version(name):
                raise ValueError(f"{name} version differs from capture; rebuild the bundle")
        # Recheck files at the point of use, including the copied local checkpoint.
        checked = ProbeBundle.load(self.directory)
        source = checked.manifest["model_source"]
        if source["kind"] == "hub" and Path(source["id"]).exists():
            raise ValueError("A local path shadows the pinned Hub model ID")
        spec = (
            ModelSpec(str(self.directory / "model"))
            if source["kind"] == "local"
            else ModelSpec(source["id"], source["revision"])
        )
        runtime = FrozenModel.load(spec, device)
        if source["kind"] == "hub" and runtime.revision != source["revision"]:
            raise ValueError("Loaded model revision differs from the bundle")
        tokenizer = capture["tokenizer"]
        if (
            sha256(runtime.tokenizer.get_chat_template().encode()).hexdigest()
            != tokenizer["chat_template_sha256"]
            or sha256(runtime.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
            != tokenizer["backend_sha256"]
        ):
            raise ValueError("Loaded tokenizer differs from capture")
        if (
            runtime.model.config.model_type != model["architecture"]
            or runtime.model.config.hidden_size != self.weights.size
        ):
            raise ValueError("Loaded model architecture differs from capture")
        return runtime


def package_probe(
    capture_path: Path, probes_path: Path, output: Path, min_validation_accuracy: float = 0.8
) -> ProbeBundle:
    """Publish a verified selected probe atomically; do not ship prompts or activations."""
    from activation_monitor.probes import load_probe_data
    from activation_monitor.sentiment import PROMPT_TEMPLATE

    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if not 0 <= min_validation_accuracy <= 1:
        raise ValueError("Minimum validation accuracy must be between 0 and 1")
    data = load_probe_data(capture_path)
    validate_sentiment_input(capture_path / data.manifest["input"]["snapshot"])
    report = json.loads((probes_path / "report.json").read_text())
    if (
        report.get("status") != "complete"
        or report.get("schema_version") != 1
        or report.get("task") != "binary_sentiment_readout"
        or report["capture_manifest_sha256"] != data.manifest_sha256
    ):
        raise ValueError("Probe report does not match the completed capture")
    selected = next(row for row in report["layers"] if row["layer"] == report["selected_layer"])
    if selected["validation"]["accuracy"] < min_validation_accuracy:
        raise ValueError("Selected probe does not meet the minimum validation accuracy")
    model = data.manifest["model"]
    if model.get("architecture") != "qwen3" or model.get("quantization") or model.get("adapter"):
        raise ValueError("Only full, unquantized Qwen3 checkpoints are supported")
    from activation_monitor.capture import CaptureSpec

    expected_capture = CaptureSpec(tuple(data.manifest["capture"]["layers"])).describe()
    if data.manifest["capture"] != expected_capture:
        raise ValueError("Unsupported activation capture specification")
    source = {"kind": "hub", "id": model["id"], "revision": model["resolved_revision"]}
    if model.get("local_files"):
        source = {"kind": "local", "path": "model"}
    elif not re.fullmatch(r"[0-9a-f]{40}", model["resolved_revision"]):
        raise ValueError("Local capture lacks checkpoint hashes; recapture the completed model")
    layer = selected["layer"]
    artifact_path = probes_path / f"probe-layer-{layer:02d}.json"
    artifact = json.loads(artifact_path.read_text())
    weights_path = _safe_file(probes_path, artifact["weights_file"])
    if file_sha256(weights_path) != artifact["weights_sha256"]:
        raise ValueError("Probe weights checksum mismatch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bundle-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        for original, name in (
            (weights_path, "probe.npz"),
            (artifact_path, "probe.json"),
            (probes_path / "report.json", "evaluation.json"),
            (capture_path / "manifest.json", "capture-manifest.json"),
        ):
            shutil.copyfile(original, stage / name)
        write_json(stage / "probe.json", {**artifact, "weights_file": "probe.npz"})
        if source["kind"] == "local":
            local = Path(model["id"])
            if checkpoint_files(local) != model["local_files"]:
                raise ValueError("Local checkpoint changed since capture")
            (stage / "model").mkdir()
            for name in model["local_files"]:
                shutil.copyfile(local / name, stage / "model" / name)
        manifest = {
            "format": "activation-monitor.bundle",
            "schema_version": 1,
            "status": "ready",
            "model_source": source,
            "probe": {
                "name": "sentiment",
                "layer": layer,
                "weights": "probe.npz",
                "classes": ["negative", "positive"],
                "positive_threshold": 0.5,
                "decision_rule": "positive if probability > threshold",
                "preprocessing": "none; standardization is absorbed into weights",
                "torch_head_dtype": "float32",
            },
            "task": {
                "name": "binary_sentiment_readout",
                "prompt_template": PROMPT_TEMPLATE,
                "scope": "Movie review classification with the exact bundled prompt template",
                "calibration": "Not independently calibrated",
            },
            "validation_gate": {
                "minimum_accuracy": min_validation_accuracy,
                "observed_accuracy": selected["validation"]["accuracy"],
                "note": "Configurable build gate, not a production guarantee",
            },
            "files": {
                str(path.relative_to(stage)): file_sha256(path)
                for path in sorted(stage.rglob("*"))
                if path.is_file()
            },
        }
        manifest["bundle_id"] = _identity(manifest)
        write_json(stage / "bundle.json", manifest)
        bundle = ProbeBundle.load(stage)
        # Check both serialized reference scoring and the FP32 serving coefficients
        # against predictions made by the trainer, without using test data for selection.
        position = data.manifest["capture"]["layers"].index(layer)
        features = data.activations[data.mask("test"), position].astype(np.float64)
        predictions = [json.loads(line) for line in (probes_path / "test-predictions.jsonl").open()]
        test_ids = [row["id"] for row in data.records if row["metadata"]["split"] == "test"]
        expected = np.array([row["probe_positive_probability"] for row in predictions])
        if [row["id"] for row in predictions] != test_ids or not np.allclose(
            bundle.predict_positive(features), expected, rtol=1e-10, atol=1e-10
        ):
            raise ValueError("Packaged probe does not reproduce held-out predictions")
        fp32_logits = features.astype(np.float32) @ bundle.weights.astype(np.float32)
        fp32_probs = np.exp(-np.logaddexp(0, -(fp32_logits + np.float32(bundle.bias))))
        if not np.allclose(fp32_probs, expected, atol=1e-5, rtol=1e-5):
            raise ValueError("FP32 serving coefficients do not reproduce probe probabilities")
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    return ProbeBundle.load(output)
