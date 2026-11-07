import json
import shutil

import numpy as np
import pytest
import torch

from activation_monitor.build import build_bundle
from activation_monitor.bundle import ProbeBundle, package_probe
from activation_monitor.capture import CaptureSpec, capture_request
from activation_monitor.checkpoint import checkpoint_files
from activation_monitor.cli import main
from activation_monitor.probes import load_probe_data
from activation_monitor.runtime import ModelSpec
from activation_monitor.sentiment import PROMPT_TEMPLATE


@pytest.fixture
def prepared(tiny_checkpoint, tmp_path):
    config_path = tiny_checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**config, "max_position_embeddings": 256}))
    source = tmp_path / "requests.jsonl"
    rows = []
    for split, count in (("train", 12), ("validation", 4), ("test", 4)):
        for i in range(count):
            review = f"hello {split} review {i} {'positive' if i % 2 else 'negative'}"
            rows.append(
                {
                    "id": f"{split}-{i}",
                    "prompt": PROMPT_TEMPLATE.format(review=review),
                    "metadata": {"split": split, "label": i % 2, "review": review},
                }
            )
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, tiny_checkpoint


def run_build(prepared, output, minimum=0):
    source, model = prepared
    return build_bundle(
        output,
        input_path=source,
        model_spec=ModelSpec(str(model)),
        device=torch.device("cpu"),
        layers=(0, 1),
        max_new_tokens=2,
        min_validation_accuracy=minimum,
    )


@pytest.fixture
def built(prepared, tmp_path):
    output = tmp_path / "build"
    run_build(prepared, output)
    return output


def test_full_pipeline_relocatable_bundle_and_predictions(prepared, built, tmp_path):
    original_files = checkpoint_files(prepared[1])
    status = json.loads((built / "build.json").read_text())
    assert status["status"] == "complete"
    # Loading must not depend on the original checkpoint path or the training artifacts.
    destination = tmp_path / "deployment" / "companion"
    destination.parent.mkdir()
    shutil.move(built / "bundle", destination)
    prepared[1].rename(tmp_path / "original-moved-away")
    bundle = ProbeBundle.load(destination)
    assert bundle.manifest["bundle_id"] == status["bundle_id"]
    assert checkpoint_files(destination / "model") == original_files
    assert not list(destination.glob("*.jsonl"))
    assert not list(destination.glob("activations-*"))
    data = load_probe_data(built / "capture")
    layer = bundle.manifest["probe"]["layer"]
    position = data.manifest["capture"]["layers"].index(layer)
    features = data.activations[data.mask("test"), position]
    reference = [
        json.loads(line)["probe_positive_probability"]
        for line in (built / "probes/test-predictions.jsonl").open()
    ]
    np.testing.assert_allclose(bundle.predict_positive(features), reference, atol=1e-10)
    rng = torch.random.get_rng_state().clone()
    head = bundle.torch_head(torch.device("cpu"))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not list(head.parameters()) and not head.training
    assert not head(torch.ones(bundle.weights.size, requires_grad=True)).requires_grad
    actual = head(torch.from_numpy(features)).sigmoid().squeeze(-1).numpy()
    np.testing.assert_allclose(actual, reference, atol=1e-5)
    runtime = bundle.load_runtime(torch.device("cpu"))
    row = next(row for row in data.records if row["metadata"]["split"] == "test")
    baseline = runtime.generate(runtime.encode(row["prompt"], 256), 2)
    record, values = capture_request(runtime, row, CaptureSpec((layer,)), 256, 2)
    assert record["generated_token_ids"] == baseline[0, record["input_tokens"] :].tolist()
    np.testing.assert_allclose(bundle.predict_positive(values[0].numpy()), reference[0], atol=1e-7)
    with pytest.raises(FileExistsError):
        run_build(prepared, built)


@pytest.mark.parametrize("name", ["probe.npz", "model/model.safetensors", "evaluation.json"])
def test_tampered_artifact_is_rejected(built, name):
    with (built / "bundle" / name).open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        ProbeBundle.load(built / "bundle")


def test_manifest_corruption_and_precision_mismatch_rejected(built):
    bundle = ProbeBundle.load(built / "bundle")
    with pytest.raises(ValueError, match="Backend or precision"):
        bundle.load_runtime(torch.device("mps"))
    path = built / "bundle/bundle.json"
    manifest = json.loads(path.read_text())
    manifest["model_source"]["path"] = "../different-model"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity mismatch"):
        ProbeBundle.load(built / "bundle")


def test_changed_local_checkpoint_cannot_be_packaged(prepared, built, tmp_path):
    path = prepared[1] / "config.json"
    path.write_text(path.read_text() + " ")
    output = tmp_path / "new-bundle"
    with pytest.raises(ValueError, match="changed since capture"):
        package_probe(built / "capture", built / "probes", output, 0)
    assert not output.exists()
    assert not list(tmp_path.glob(".bundle-*"))


def test_failed_quality_gate_publishes_no_bundle(prepared, tmp_path):
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="minimum validation accuracy"):
        run_build(prepared, output, minimum=1)
    assert json.loads((output / "build.json").read_text())["status"] == "failed"
    assert (output / "probes/report.json").is_file()
    assert not (output / "bundle").exists()


def test_reuse_capture_and_cli_inspection(built, tmp_path, capsys):
    output = tmp_path / "reused"
    assert (
        main(
            [
                "build-bundle",
                "--capture",
                str(built / "capture"),
                "--output",
                str(output),
                "--min-validation-accuracy",
                "0",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "complete" and not (output / "capture").exists()
    assert main(["inspect-bundle", str(output / "bundle")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    assert (
        main(
            [
                "build-bundle",
                "--capture",
                str(built / "capture"),
                "--output",
                str(output),
                "--model",
                "something-else",
            ]
        )
        == 1
    )
    assert "overrides" in capsys.readouterr().err


def test_invalid_task_fails_before_loading(prepared, tmp_path, monkeypatch):
    from activation_monitor.runtime import FrozenModel

    monkeypatch.setattr(FrozenModel, "load", lambda *_: pytest.fail("Must not load the model"))
    source, _ = prepared
    rows = [json.loads(line) for line in source.open()]
    rows[0]["prompt"] = "A different task"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="sentiment template"):
        run_build(prepared, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_training_failure_preserves_capture_and_marks_build_failed(prepared, tmp_path, monkeypatch):
    from activation_monitor import probes

    def fail(*_):
        raise RuntimeError("training failed")

    monkeypatch.setattr(probes, "train_probes", fail)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="training failed"):
        run_build(prepared, output)
    assert json.loads((output / "capture/manifest.json").read_text())["status"] == "complete"
    assert json.loads((output / "build.json").read_text())["status"] == "failed"
    assert not (output / "bundle").exists()


def test_export_parity_failure_is_not_published(built, tmp_path):
    path = built / "probes/test-predictions.jsonl"
    rows = [json.loads(line) for line in path.open()]
    rows[0]["probe_positive_probability"] = 2.0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "bad-export"
    with pytest.raises(ValueError, match="held-out predictions"):
        package_probe(built / "capture", built / "probes", output, 0)
    assert not output.exists()
    assert not list(tmp_path.glob(".bundle-*"))


def test_checkpoint_identity_uses_same_weights_as_transformers(tiny_checkpoint):
    # A stale index must not bind the probe to different weights than HF loads.
    index = tiny_checkpoint / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": "stale.safetensors"}}))
    files = checkpoint_files(tiny_checkpoint)
    assert "model.safetensors" in files
    assert index.name not in files


def test_checkpoint_change_during_capture_fails(prepared, tmp_path):
    output = tmp_path / "changed-checkpoint"

    def change_checkpoint(message):
        if message.startswith("capture 1/"):
            path = prepared[1] / "config.json"
            path.write_text(path.read_text() + " ")

    with pytest.raises(ValueError, match="changed during capture"):
        build_bundle(
            output,
            input_path=prepared[0],
            model_spec=ModelSpec(str(prepared[1])),
            device=torch.device("cpu"),
            layers=(0,),
            max_new_tokens=1,
            progress=change_checkpoint,
        )
    assert json.loads((output / "build.json").read_text())["status"] == "failed"
    assert json.loads((output / "capture/manifest.json").read_text())["status"] == "failed"
    assert not (output / "bundle").exists()
