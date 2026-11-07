"""Streaming JSONL inputs and bounded activation shards on local disk."""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import torch
from safetensors.torch import save_file


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_requests(path: Path, *, check_duplicates: bool = True):
    """Validate one record at a time. Labels, if supplied, belong in metadata."""
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or set(row) - {"id", "prompt", "metadata"}:
                    raise ValueError("expected an object with id, prompt, and optional metadata")
                for key in ("id", "prompt"):
                    if not isinstance(row.get(key), str) or not row[key].strip():
                        raise ValueError(f"{key} must be a nonempty string")
                if not isinstance(row.get("metadata", {}), dict):
                    raise ValueError("metadata must be an object")
                json.dumps(row, allow_nan=False)
                if check_duplicates:
                    if row["id"] in seen:
                        raise ValueError(f"duplicate request id: {row['id']}")
                    seen.add(row["id"])
            except ValueError as error:
                raise ValueError(f"{path.name}:{line_number}: {error}") from error
            yield {"id": row["id"], "prompt": row["prompt"], "metadata": row.get("metadata", {})}


class DatasetWriter:
    """Only shard_size CPU vectors/records are buffered; completed shards survive failure.

    Consumers must require status=complete. A failed run may contain orphaned files;
    only shards listed in the manifest are committed. Existing output paths are refused.
    """

    def __init__(self, directory: Path, shard_size: int):
        if shard_size < 1:
            raise ValueError("shard_size must be positive")
        self.directory = directory
        self.shard_size = shard_size
        self.records: list[dict] = []
        self.vectors: list[torch.Tensor] = []
        self.manifest = {
            "schema_version": 1,
            "status": "running",
            "created_at": datetime.now(UTC).isoformat(),
            "record_count": 0,
            "shard_size": shard_size,
            "shards": [],
        }

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        self.checkpoint()
        return self

    def checkpoint(self) -> None:
        temporary = self.directory / "manifest.json.tmp"
        temporary.write_text(
            json.dumps(self.manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(self.directory / "manifest.json")

    def snapshot_input(self, source: Path) -> Path:
        snapshot = self.directory / "input.jsonl"
        with source.open("rb") as incoming, snapshot.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        # Preflight all records before loading a large model. Only IDs are retained here.
        count = sum(1 for _ in iter_requests(snapshot))
        if count == 0:
            raise ValueError("Input contains no requests")
        self.manifest["input"] = {
            "source": str(source.resolve()),
            "snapshot": snapshot.name,
            "sha256": file_sha256(snapshot),
            "record_count": count,
        }
        self.checkpoint()
        return snapshot

    def append(self, record: dict, vectors: torch.Tensor) -> None:
        if vectors.device.type != "cpu" or vectors.requires_grad or vectors.ndim != 2:
            raise ValueError("Expected detached CPU activations with shape [layers, hidden_size]")
        self.records.append({"index": self.manifest["record_count"] + len(self.records), **record})
        self.vectors.append(vectors)
        if len(self.records) == self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return
        index = len(self.manifest["shards"])
        tensor_path = self.directory / f"activations-{index:05d}.safetensors"
        records_path = self.directory / f"records-{index:05d}.jsonl"
        tensor_temp = tensor_path.with_suffix(".tmp")
        records_temp = records_path.with_suffix(".tmp")
        values = torch.stack(self.vectors)
        save_file({"activations": values}, str(tensor_temp))
        with records_temp.open("w", encoding="utf-8") as stream:
            for row, record in enumerate(self.records):
                stream.write(json.dumps({**record, "shard_row": row}, allow_nan=False) + "\n")
        tensor_temp.replace(tensor_path)
        records_temp.replace(records_path)
        self.manifest["shards"].append(
            {
                "activations": tensor_path.name,
                "records": records_path.name,
                "record_count": len(self.records),
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "activations_sha256": file_sha256(tensor_path),
                "records_sha256": file_sha256(records_path),
            }
        )
        self.manifest["record_count"] += len(self.records)
        self.checkpoint()
        self.records.clear()
        self.vectors.clear()

    def __exit__(self, error_type, error, _traceback):
        try:
            if error_type is None:
                self.flush()
                expected = self.manifest.get("input", {}).get("record_count")
                if expected is not None and self.manifest["record_count"] != expected:
                    raise ValueError("Captured record count does not match the input snapshot")
                self.manifest["status"] = "complete"
            else:
                self.manifest.update(status="failed", error=str(error) or error_type.__name__)
        except BaseException as failure:
            self.manifest.update(status="failed", error=str(failure))
            raise
        finally:
            self.records.clear()
            self.vectors.clear()
            self.manifest["finished_at"] = datetime.now(UTC).isoformat()
            self.checkpoint()
