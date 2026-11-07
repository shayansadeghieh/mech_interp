import json

import numpy as np
import pytest
import torch
from scipy.special import expit

from activation_monitor.dataset import DatasetWriter
from activation_monitor.probes import fit_candidates, load_probe_data, train_probes
from activation_monitor.sentiment import text_fingerprint


def fake_capture(tmp_path, name="capture", *, flip_test=False, duplicate=False):
    source = tmp_path / f"{name}.jsonl"
    requests = []
    for split, count in (("train", 20), ("validation", 8), ("test", 8)):
        for index in range(count):
            label = index % 2
            review = f"{'excellent' if label else 'terrible'} {split} unique review {index}"
            if duplicate and split == "test" and index == 0:
                review = "terrible train unique review 0"
            requests.append(
                {
                    "id": f"{split}-{index}",
                    "prompt": f"Classify: {review}",
                    "metadata": {
                        "split": split,
                        "label": 1 - label if flip_test and split == "test" else label,
                        "review": review,
                        "text_sha256": text_fingerprint(review),
                    },
                }
            )
    source.write_text("".join(json.dumps(row) + "\n" for row in requests))
    path = tmp_path / name
    rng = np.random.default_rng(42)
    with DatasetWriter(path, 7) as writer:
        writer.snapshot_input(source)
        writer.manifest.update(
            model={"id": "tiny-qwen", "config": {"hidden_size": 4}},
            tokenizer={},
            capture={"layers": [0, 1]},
        )
        for row in requests:
            label = int(row["id"].split("-")[-1]) % 2
            values = rng.normal(size=(2, 4)).astype(np.float32)
            values[1, 0] = 5 if label else -5
            writer.append(
                {**row, "response": "positive" if label else "negative"}, torch.tensor(values)
            )
    return path


def test_reader_rejects_incomplete_and_corrupt_capture(tmp_path):
    path = fake_capture(tmp_path)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "status": "running"}))
    with pytest.raises(ValueError, match="complete capture"):
        load_probe_data(path)
    manifest_path.write_text(json.dumps(manifest))
    with (path / manifest["shards"][0]["activations"]).open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        load_probe_data(path)


def test_reader_rejects_cross_split_duplicates(tmp_path):
    path = fake_capture(tmp_path, duplicate=True)
    with pytest.raises(ValueError, match="Duplicate review crosses"):
        load_probe_data(path)


def test_training_roundtrip_and_test_labels_do_not_select_hyperparameters(tmp_path):
    capture = fake_capture(tmp_path)
    output = tmp_path / "probes"
    report = train_probes(capture, output)
    assert report["selected_layer"] == 1
    selected = next(row for row in report["layers"] if row["layer"] == 1)
    assert selected["test"]["accuracy"] == 1.0
    assert report["model_answers"]["accuracy"] == 1.0
    assert (output / "accuracy-by-layer.png").is_file()
    assert (output / "accuracy-by-layer.svg").is_file()
    data = load_probe_data(capture)
    with np.load(output / "probe-layer-01.npz", allow_pickle=False) as arrays:
        probabilities = expit(
            data.activations[data.mask("test"), 1] @ arrays["weights"] + arrays["bias"]
        )
    predictions = [
        json.loads(row) for row in (output / "test-predictions.jsonl").read_text().splitlines()
    ]
    np.testing.assert_allclose(
        probabilities, [row["probe_positive_probability"] for row in predictions]
    )

    flipped_capture = fake_capture(tmp_path, "flipped", flip_test=True)
    flipped = train_probes(flipped_capture, tmp_path / "flipped-probes")
    assert flipped["selected_layer"] == report["selected_layer"]
    for original, changed in zip(report["layers"], flipped["layers"], strict=True):
        assert original["selected_C"] == changed["selected_C"]
        assert original["validation"] == changed["validation"]
    assert flipped["text_baseline"]["selected_C"] == report["text_baseline"]["selected_C"]
    assert flipped["layers"][1]["test"]["accuracy"] == 0
    with pytest.raises(FileExistsError):
        train_probes(capture, output)


def test_classifier_fits_only_training_rows():
    train_x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    train_y = np.array([0, 0, 1, 1])
    val_x = np.array([[-10.0], [10.0]])
    model, _, _ = fit_candidates(train_x, train_y, val_x, np.array([1, 0]), 42, c_grid=(0.1,))
    # Opposite validation labels must not reverse the fit's direction.
    assert model.coef_[0, 0] > 0
