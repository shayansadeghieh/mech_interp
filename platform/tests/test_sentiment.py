import json
from collections import Counter
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from activation_monitor.sentiment import (
    PROMPT_TEMPLATE,
    SPLITS,
    parse_sentiment,
    prepare_sentiment,
    sample_reviews,
    text_fingerprint,
)


def source_reviews():
    return {
        split: [{"text": f"Unique {split} review number {i}", "label": i % 2} for i in range(20)]
        for split in SPLITS
    }


def test_sampling_is_balanced_reproducible_and_preserves_split_boundaries():
    source = source_reviews()
    sizes = {"train": 10, "validation": 4, "test": 4}
    rows, excluded = sample_reviews(source, sizes, 42)
    assert sample_reviews(source, sizes, 42)[0] == rows
    assert sample_reviews(source, sizes, 43)[0] != rows
    assert sum(excluded.values()) == 0
    for split, size in sizes.items():
        selected = [row for row in rows if row["metadata"]["split"] == split]
        assert Counter(row["metadata"]["label"] for row in selected) == {0: size // 2, 1: size // 2}
        for row in selected:
            assert row["metadata"]["review"] == source[split][row["metadata"]["source_row"]]["text"]
            assert row["prompt"] == PROMPT_TEMPLATE.format(review=row["metadata"]["review"])


def test_duplicate_reviews_are_removed_across_splits_even_with_conflicting_labels():
    source = source_reviews()
    source["train"].append({"text": "Repeated REVIEW", "label": 0})
    source["test"].append({"text": " repeated  review ", "label": 1})
    rows, excluded = sample_reviews(source, dict.fromkeys(SPLITS, 4), 42)
    assert excluded["train"] == excluded["test"] == 1
    assert all(
        row["metadata"]["text_sha256"] != text_fingerprint("repeated review") for row in rows
    )


def test_ground_truth_does_not_change_prompt():
    source = source_reviews()
    rows, _ = sample_reviews(source, dict.fromkeys(SPLITS, 20), 42)
    for examples in source.values():
        for row in examples:
            row["label"] = 1 - row["label"]
    flipped, _ = sample_reviews(source, dict.fromkeys(SPLITS, 20), 42)
    assert {row["id"]: row["prompt"] for row in rows} == {
        row["id"]: row["prompt"] for row in flipped
    }


@pytest.mark.parametrize(
    "response,expected",
    [
        ("positive", 1),
        (" Negative.\n", 0),
        ("POSITIVE!", 1),
        ("This is positive", None),
        ("positive or negative", None),
        ("", None),
    ],
)
def test_model_answer_parser(response, expected):
    assert parse_sentiment(response) == expected


def test_preparation_pins_revision_and_records_hashes(tmp_path, monkeypatch):
    from activation_monitor import sentiment

    source = source_reviews()
    for split in SPLITS:
        parquet.write_table(pa.Table.from_pylist(source[split]), tmp_path / f"{split}.parquet")
    monkeypatch.setattr(
        sentiment,
        "HfApi",
        lambda: SimpleNamespace(dataset_info=lambda *a, **kw: SimpleNamespace(sha="pinned-commit")),
    )

    def download(*args, **kwargs):
        assert kwargs["revision"] == "pinned-commit"
        assert kwargs["repo_type"] == "dataset"
        return str(tmp_path / kwargs["filename"])

    monkeypatch.setattr(sentiment, "hf_hub_download", download)
    output = tmp_path / "prepared"
    result = prepare_sentiment(output, dict.fromkeys(SPLITS, 4), seed=42)
    manifest = json.loads((output / "manifest.json").read_text())
    assert result["record_count"] == 12
    assert manifest["resolved_revision"] == "pinned-commit"
    assert len(manifest["requests_sha256"]) == 64
    with pytest.raises(FileExistsError):
        prepare_sentiment(output, dict.fromkeys(SPLITS, 4), seed=42)
