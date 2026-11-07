"""Train linear sentiment probes with train-only fitting and validation-only selection."""

import json
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from activation_monitor.dataset import file_sha256, iter_requests
from activation_monitor.sentiment import SPLITS, parse_sentiment, text_fingerprint

C_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass
class ProbeData:
    activations: np.ndarray
    records: list[dict]
    manifest: dict
    manifest_sha256: str

    @property
    def labels(self):
        return np.array([row["metadata"]["label"] for row in self.records], dtype=np.int64)

    def mask(self, split):
        return np.array([row["metadata"]["split"] == split for row in self.records])


def load_probe_data(directory: Path) -> ProbeData:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or manifest.get("schema_version") != 1:
        raise ValueError("Probes require a complete capture dataset with schema version 1")

    def checked_path(name, expected_hash):
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_sha256(path) != expected_hash:
            raise ValueError(f"Invalid capture path or checksum: {name}")
        return path

    snapshot = checked_path(manifest["input"]["snapshot"], manifest["input"]["sha256"])
    requests = iter(iter_requests(snapshot))
    records, arrays = [], []
    fingerprints = {}
    layers = manifest["capture"]["layers"]
    hidden_size = manifest["model"]["config"]["hidden_size"]
    for shard in manifest["shards"]:
        path = checked_path(shard["activations"], shard["activations_sha256"])
        vectors = load_file(str(path))["activations"]
        records_path = checked_path(shard["records"], shard["records_sha256"])
        rows = [json.loads(line) for line in records_path.read_text().splitlines()]
        expected_shape = [len(rows), len(layers), hidden_size]
        if list(vectors.shape) != expected_shape or expected_shape != shard["shape"]:
            raise ValueError("Activation tensor shape does not match capture metadata")
        if len(rows) != shard["record_count"] or not np.isfinite(vectors).all():
            raise ValueError("Invalid activation values or record count")
        for shard_row, record in enumerate(rows):
            source = next(requests, None)
            if source is None or any(record.get(key) != value for key, value in source.items()):
                raise ValueError("Capture records do not match their input snapshot")
            if record["index"] != len(records) or record["shard_row"] != shard_row:
                raise ValueError("Capture record order does not match tensor rows")
            metadata = record["metadata"]
            if metadata.get("split") not in SPLITS:
                raise ValueError("Every record needs metadata.split: train, validation, or test")
            if type(metadata.get("label")) is not int or metadata["label"] not in (0, 1):
                raise ValueError("Every record needs a binary integer metadata.label")
            if not isinstance(metadata.get("review"), str) or not metadata["review"].strip():
                raise ValueError("Every record needs metadata.review for the text baseline")
            fingerprint = text_fingerprint(metadata["review"])
            if metadata.get("text_sha256", fingerprint) != fingerprint:
                raise ValueError("Review fingerprint mismatch")
            if fingerprint in fingerprints and fingerprints[fingerprint] != metadata["split"]:
                raise ValueError("Duplicate review crosses train/validation/test splits")
            fingerprints[fingerprint] = metadata["split"]
            records.append(record)
        arrays.append(vectors)
    if next(requests, None) is not None or len(records) != manifest["record_count"]:
        raise ValueError("Capture dataset is missing records")
    if not records:
        raise ValueError("Capture dataset is empty")
    data = ProbeData(np.concatenate(arrays), records, manifest, file_sha256(manifest_path))
    for split in SPLITS:
        if set(data.labels[data.mask(split)]) != {0, 1}:
            raise ValueError(f"Both sentiment classes must be present in {split}")
    return data


def accuracy_interval(correct: int, count: int) -> list[float]:
    """Wilson 95% interval for a binomial proportion."""
    if count == 0:
        return [0.0, 1.0]
    p, z = correct / count, 1.959963984540054
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    margin = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [float(center - margin), float(center + margin)]


def binary_metrics(labels, probabilities):
    predictions = probabilities > 0.5
    correct = int(np.sum(predictions == labels))
    return {
        "count": len(labels),
        "correct": correct,
        "accuracy": float(accuracy_score(labels, predictions)),
        "accuracy_ci95": accuracy_interval(correct, len(labels)),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
    }


def fit_candidates(train_x, train_y, validation_x, validation_y, seed, c_grid=C_GRID):
    """Deliberately accepts no test data. Ties prefer AUROC, then stronger regularization."""
    candidates, best = [], None
    for c_value in c_grid:
        model = LogisticRegression(C=c_value, solver="liblinear", max_iter=2000, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(train_x, train_y)
        metrics = binary_metrics(validation_y, model.predict_proba(validation_x)[:, 1])
        candidates.append({"C": c_value, **metrics})
        rank = (metrics["accuracy"], metrics["auroc"], -c_value)
        if best is None or rank > best[0]:
            best = (rank, model, metrics)
    return best[1], best[2], candidates


def train_probes(capture_path: Path, output: Path, seed: int = 42) -> dict:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    data = load_probe_data(capture_path)
    masks = {split: data.mask(split) for split in SPLITS}
    labels = {split: data.labels[mask] for split, mask in masks.items()}
    layers = data.manifest["capture"]["layers"]
    fitted = []
    with threadpool_limits(limits=2):
        for position, layer in enumerate(layers):
            features = data.activations[:, position, :].astype(np.float64)
            scaler = StandardScaler().fit(features[masks["train"]])
            train_x = scaler.transform(features[masks["train"]])
            val_x = scaler.transform(features[masks["validation"]])
            model, validation, candidates = fit_candidates(
                train_x, labels["train"], val_x, labels["validation"], seed
            )
            # Absorb affine standardization into a single linear readout on raw activations.
            weights = model.coef_[0] / scaler.scale_
            bias = float(model.intercept_[0] - weights @ scaler.mean_)
            fitted.append(
                {
                    "layer": layer,
                    "position": position,
                    "model": model,
                    "scaler": scaler,
                    "weights": weights,
                    "bias": bias,
                    "validation": validation,
                    "candidates": candidates,
                }
            )
        # Select before evaluating any test labels or making test curves.
        chosen = max(
            fitted,
            key=lambda item: (
                item["validation"]["accuracy"],
                item["validation"]["auroc"],
                -item["layer"],
            ),
        )

        reviews = np.array([record["metadata"]["review"] for record in data.records])
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
        text_train = vectorizer.fit_transform(reviews[masks["train"]])
        text_validation = vectorizer.transform(reviews[masks["validation"]])
        text_model, text_val, text_candidates = fit_candidates(
            text_train, labels["train"], text_validation, labels["validation"], seed
        )

        test_y = labels["test"]
        layer_results, test_probabilities = [], {}
        for item in fitted:
            test_x = data.activations[masks["test"], item["position"], :].astype(np.float64)
            probabilities = expit(test_x @ item["weights"] + item["bias"])
            reference = item["model"].predict_proba(item["scaler"].transform(test_x))[:, 1]
            if not np.allclose(probabilities, reference, atol=1e-10, rtol=1e-10):
                raise RuntimeError("Exported linear readout does not match the fitted pipeline")
            test_probabilities[item["layer"]] = probabilities
            layer_results.append(
                {
                    "layer": item["layer"],
                    "selected_C": item["model"].C,
                    "validation": item["validation"],
                    "validation_candidates": item["candidates"],
                    "test": binary_metrics(test_y, probabilities),
                }
            )
        text_probabilities = text_model.predict_proba(vectorizer.transform(reviews[masks["test"]]))[
            :, 1
        ]

        # One sanity control, using the selected layer/C and a fixed training-label permutation.
        shuffled_y = np.random.default_rng(seed).permutation(labels["train"])
        selected_features = data.activations[:, chosen["position"], :].astype(np.float64)
        control = LogisticRegression(
            C=chosen["model"].C, solver="liblinear", max_iter=2000, random_state=seed
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            control.fit(chosen["scaler"].transform(selected_features[masks["train"]]), shuffled_y)
        control_probabilities = control.predict_proba(
            chosen["scaler"].transform(selected_features[masks["test"]])
        )[:, 1]

    test_records = [
        record for record, selected in zip(data.records, masks["test"], strict=True) if selected
    ]
    answers = [parse_sentiment(record["response"]) for record in test_records]
    model_correct = sum(
        prediction == int(label) for prediction, label in zip(answers, test_y, strict=True)
    )
    model_errors = np.array(
        [
            prediction is not None and prediction != int(label)
            for prediction, label in zip(answers, test_y, strict=True)
        ]
    )
    selected_probabilities = test_probabilities[chosen["layer"]]
    errors_count = int(model_errors.sum())
    recovered = int(np.sum((selected_probabilities[model_errors] > 0.5) == test_y[model_errors]))
    report = {
        "schema_version": 1,
        "status": "complete",
        "task": "binary_sentiment_readout",
        "seed": seed,
        "capture_manifest_sha256": data.manifest_sha256,
        "model": data.manifest["model"],
        "capture": data.manifest["capture"],
        "tokenizer": data.manifest["tokenizer"],
        "split_counts": {
            split: {
                "total": len(y),
                "negative": int((y == 0).sum()),
                "positive": int((y == 1).sum()),
            }
            for split, y in labels.items()
        },
        "selection": (
            "C: validation accuracy, then AUROC, then smaller C; "
            "layer: validation accuracy, then AUROC, then earlier layer"
        ),
        "selected_layer": chosen["layer"],
        "layers": layer_results,
        "text_baseline": {
            "method": "TF-IDF word unigrams/bigrams + logistic regression",
            "max_features": 20000,
            "selected_C": text_model.C,
            "validation": text_val,
            "validation_candidates": text_candidates,
            "test": binary_metrics(test_y, text_probabilities),
        },
        "model_answers": {
            "count": len(test_y),
            "correct": model_correct,
            "invalid_count": sum(answer is None for answer in answers),
            "accuracy": model_correct / len(test_y),
            "accuracy_ci95": accuracy_interval(model_correct, len(test_y)),
            "parsing": (
                "case-insensitive exact positive/negative with optional final period/exclamation; "
                "invalid counts as incorrect"
            ),
        },
        "shuffled_label_control": {
            "layer": chosen["layer"],
            "C": chosen["model"].C,
            "test": binary_metrics(test_y, control_probabilities),
        },
        "probe_on_valid_model_errors": {
            "count": errors_count,
            "correct": recovered,
            "accuracy": recovered / errors_count if errors_count else None,
            "accuracy_ci95": accuracy_interval(recovered, errors_count) if errors_count else None,
        },
        "versions": {
            name: version(name) for name in ("numpy", "scikit-learn", "scipy", "matplotlib")
        },
        "limitations": [
            "Measures linear accessibility of sentiment; does not establish causal use.",
            "One instructed-prompt condition; no comparison with simply presenting a review yet.",
            "Public data may overlap with pretraining; deduplication does not detect paraphrases.",
            "Test curves are descriptive; layer/hyperparameter choices use validation only.",
            "One shuffled-label run is a sanity check, not a statistical null distribution.",
            "Accuracy intervals are Wilson 95% intervals, not adjusted for multiple comparisons.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    for item in fitted:
        path = output / f"probe-layer-{item['layer']:02d}.npz"
        np.savez(path, weights=item["weights"], bias=np.array(item["bias"]))
        artifact = {
            "schema_version": 1,
            "layer": item["layer"],
            "classes": ["negative", "positive"],
            "formula": "P(positive) = sigmoid(raw_activation @ weights + bias)",
            "preprocessing": "train-only StandardScaler absorbed into weights and bias",
            "regularization": "L2",
            "C": item["model"].C,
            "weights_file": path.name,
            "weights_sha256": file_sha256(path),
            "capture_manifest_sha256": data.manifest_sha256,
            "model": data.manifest["model"],
            "tokenizer": data.manifest["tokenizer"],
            "capture": data.manifest["capture"],
            "validation": item["validation"],
        }
        path.with_suffix(".json").write_text(json.dumps(artifact, indent=2) + "\n")
    with (output / "test-predictions.jsonl").open("w") as stream:
        for index, record in enumerate(test_records):
            stream.write(
                json.dumps(
                    {
                        "id": record["id"],
                        "label": int(test_y[index]),
                        "review": record["metadata"]["review"],
                        "model_answer": record["response"],
                        "model_prediction": answers[index],
                        "probe_positive_probability": float(selected_probabilities[index]),
                        "text_positive_probability": float(text_probabilities[index]),
                    }
                )
                + "\n"
            )
    plot_report(report, output)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_summary(report, output)
    return report


def plot_report(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = report["layers"]
    x = [row["layer"] for row in rows]
    test = np.array([row["test"]["accuracy"] for row in rows])
    ci = np.array([row["test"]["accuracy_ci95"] for row in rows])
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    ax.errorbar(
        x,
        test,
        yerr=np.stack([test - ci[:, 0], ci[:, 1] - test]),
        marker="o",
        capsize=3,
        label="Test (95% Wilson CI)",
    )
    ax.plot(x, [row["validation"]["accuracy"] for row in rows], "--", label="Validation")
    ax.axhline(0.5, color="gray", linestyle=":", label="Balanced chance")
    ax.set(
        xlabel="Decoder block (zero-based)",
        ylabel="Accuracy",
        xticks=x,
        ylim=(0.35, 1.02),
        title="Sentiment readout by layer",
    )
    ax.legend(loc="lower right", fontsize=8)
    chosen = next(row for row in rows if row["layer"] == report["selected_layer"])
    scores = [
        chosen["test"],
        report["model_answers"],
        report["text_baseline"]["test"],
        report["shuffled_label_control"]["test"],
    ]
    labels = [
        f"Probe\nlayer {report['selected_layer']}",
        "Qwen\nanswer",
        "TF-IDF",
        "Shuffled\nlabels",
    ]
    bars.bar(
        labels,
        [score["accuracy"] for score in scores],
        color=["#377eb8", "#4daf4a", "#ff7f00", "#999999"],
    )
    for index, score in enumerate(scores):
        bars.text(index, score["accuracy"] + 0.02, f"{score['accuracy']:.1%}", ha="center")
    bars.axhline(0.5, color="gray", linestyle=":")
    bars.set(ylim=(0, 1.12), ylabel="Test accuracy", title="Same held-out reviews")
    fig.suptitle(
        f"Frozen Qwen · {report['split_counts']['test']['total']} test reviews "
        "· validation-selected probe"
    )
    try:
        fig.savefig(output / "accuracy-by-layer.png", dpi=180)
        fig.savefig(output / "accuracy-by-layer.svg")
    finally:
        plt.close(fig)


def write_summary(report, output):
    lines = [
        "# Sentiment probe experiment",
        "",
        "Frozen model; activations captured before the answer. "
        "This measures linear accessibility, not causality.",
        "",
        "| Layer | C (validation-selected) | Validation accuracy | Test accuracy | Test AUROC |",
        "|---|---|---|---|---|",
    ]
    for row in report["layers"]:
        lines.append(
            f"| {row['layer']} | {row['selected_C']} | {row['validation']['accuracy']:.1%} | "
            f"{row['test']['accuracy']:.1%} | {row['test']['auroc']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Selected layer: **{report['selected_layer']}**, chosen using validation only.",
            f"Qwen answer accuracy: {report['model_answers']['accuracy']:.1%}; "
            f"invalid answers: {report['model_answers']['invalid_count']}.",
            f"TF-IDF baseline: {report['text_baseline']['test']['accuracy']:.1%}.",
            f"Shuffled-label control: {report['shuffled_label_control']['test']['accuracy']:.1%}.",
            "",
            "![Accuracy by layer](accuracy-by-layer.png)",
            "",
            "Limitations:",
            "",
        ]
    )
    lines.extend(f"- {note}" for note in report["limitations"])
    (output / "summary.md").write_text("\n".join(lines) + "\n")
