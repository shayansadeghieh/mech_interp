"""Prepare an immutable, balanced sentiment experiment from a public dataset."""

import json
import random
import re
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as parquet
from huggingface_hub import HfApi, hf_hub_download

from activation_monitor.dataset import file_sha256

DATASET_ID = "cornell-movie-review-data/rotten_tomatoes"
SPLITS = ("train", "validation", "test")
PROMPT_TEMPLATE = (
    "Classify the sentiment of the movie review below.\n"
    "Reply with exactly one word: positive or negative.\n\nReview:\n{review}\n\nSentiment:"
)


def text_fingerprint(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return sha256(normalized.encode()).hexdigest()


def sample_reviews(source: dict[str, list[dict]], sizes: dict[str, int], seed: int):
    """Drop all occurrences of duplicate normalized reviews, then sample within splits."""
    if set(source) != set(SPLITS) or set(sizes) != set(SPLITS):
        raise ValueError("Expected train, validation, and test splits")
    for split in SPLITS:
        if sizes[split] < 2 or sizes[split] % 2:
            raise ValueError(f"{split} size must be positive, even, and at least 2")
        for row in source[split]:
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError("Dataset contains an empty review")
            if type(row.get("label")) is not int or row["label"] not in (0, 1):
                raise ValueError("Dataset labels must be integers 0 or 1")
    counts = Counter(text_fingerprint(row["text"]) for rows in source.values() for row in rows)
    selected = []
    excluded = {}
    for split_index, split in enumerate(SPLITS):
        candidates = {0: [], 1: []}
        excluded[split] = 0
        for index, row in enumerate(source[split]):
            fingerprint = text_fingerprint(row["text"])
            if counts[fingerprint] > 1:
                excluded[split] += 1
                continue
            candidates[row["label"]].append(
                {
                    "id": f"rotten_tomatoes:{split}:{index}",
                    "prompt": PROMPT_TEMPLATE.format(review=row["text"]),
                    "metadata": {
                        "split": split,
                        "label": row["label"],
                        "review": row["text"],
                        "text_sha256": fingerprint,
                        "source_row": index,
                    },
                }
            )
        rng = random.Random(seed + split_index)
        per_class = sizes[split] // 2
        if any(len(rows) < per_class for rows in candidates.values()):
            raise ValueError(
                f"Not enough unique reviews in {split} for balanced size {sizes[split]}"
            )
        rows = rng.sample(candidates[0], per_class) + rng.sample(candidates[1], per_class)
        rng.shuffle(rows)
        selected.extend(rows)
    return selected, excluded


def prepare_sentiment(output: Path, sizes: dict[str, int], seed: int, revision: str = "main"):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if any(size < 2 or size % 2 for size in sizes.values()):
        raise ValueError("Split sizes must be even and at least 2")
    resolved = HfApi().dataset_info(DATASET_ID, revision=revision).sha
    source = {}
    files = {}
    for split in SPLITS:
        path = Path(
            hf_hub_download(
                DATASET_ID,
                filename=f"{split}.parquet",
                repo_type="dataset",
                revision=resolved,
                cache_dir=Path(".cache/huggingface/hub"),
            )
        )
        source[split] = parquet.read_table(path).to_pylist()
        files[split] = {"filename": f"{split}.parquet", "sha256": file_sha256(path)}
    rows, excluded = sample_reviews(source, sizes, seed)
    output.mkdir(parents=True, exist_ok=False)
    requests = output / "requests.jsonl"
    with requests.open("w", encoding="utf-8") as stream:
        for row in rows:
            row["metadata"].update(dataset=DATASET_ID, dataset_revision=resolved)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "resolved_revision": resolved,
        "source_url": f"https://huggingface.co/datasets/{DATASET_ID}",
        "source_files": files,
        "seed": seed,
        "split_sizes": sizes,
        "label_mapping": {"0": "negative", "1": "positive"},
        "prompt_template": PROMPT_TEMPLATE,
        "duplicate_policy": "drop all repeated NFKC/casefold/whitespace-normalized reviews",
        "excluded_duplicate_rows": excluded,
        "requests": requests.name,
        "requests_sha256": file_sha256(requests),
        "note": "Public benchmark; unknown overlap with LLM pretraining data. No causal claim.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"output": str(output.resolve()), "record_count": len(rows), **manifest}


def parse_sentiment(response: str) -> int | None:
    match = re.fullmatch(r"\s*(positive|negative)[.!]?\s*", response, flags=re.IGNORECASE)
    return None if match is None else int(match.group(1).casefold() == "positive")
