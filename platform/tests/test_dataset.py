import json

import pytest
import torch
from safetensors.torch import load_file

from activation_monitor.capture import CaptureSpec, capture_dataset
from activation_monitor.cli import main
from activation_monitor.dataset import DatasetWriter, file_sha256, iter_requests
from activation_monitor.runtime import ModelSpec


def write_input(path, count=3):
    path.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"request-{i}",
                    "prompt": "hello hello",
                    "metadata": {"label": i % 2},
                }
            )
            + "\n"
            for i in range(count)
        )
    )
    return path


def test_capture_cli_shards_roundtrip_and_manifest(tiny_checkpoint, tmp_path, capsys):
    source = write_input(tmp_path / "input.jsonl")
    output = tmp_path / "dataset"
    assert (
        main(
            [
                "capture",
                "--input",
                str(source),
                "--output",
                str(output),
                "--model",
                str(tiny_checkpoint),
                "--device",
                "cpu",
                "--layers",
                "1",
                "0",
                "--shard-size",
                "2",
                "--max-new-tokens",
                "3",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["record_count"] == 3 and summary["shard_count"] == 2
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["capture"]["layers"] == [1, 0]
    assert manifest["model"]["parameters_frozen"]
    assert manifest["model"]["attention_implementation"] == "sdpa"
    assert manifest["input"]["sha256"] == file_sha256(source)
    assert manifest["tokenizer"]["chat_template"]
    records = []
    for shard in manifest["shards"]:
        vectors = load_file(str(output / shard["activations"]))["activations"]
        assert list(vectors.shape) == [shard["record_count"], 2, 16]
        assert file_sha256(output / shard["activations"]) == shard["activations_sha256"]
        assert file_sha256(output / shard["records"]) == shard["records_sha256"]
        rows = [json.loads(line) for line in (output / shard["records"]).read_text().splitlines()]
        assert [row["shard_row"] for row in rows] == list(range(len(rows)))
        records.extend(rows)
    assert [record["index"] for record in records] == [0, 1, 2]
    assert [record["id"] for record in records] == [f"request-{i}" for i in range(3)]
    assert records[1]["metadata"] == {"label": 1}
    assert records[0]["capture_token_position"] == 1


@pytest.mark.parametrize(
    "contents",
    [
        "not json\n",
        '{"id":"a","prompt":""}\n',
        '{"id":"a","prompt":"hello","metadata":[]}\n',
        '{"id":"a","prompt":"hello","unexpected":1}\n',
        '{"id":"a","prompt":"hello","metadata":{"label":NaN}}\n',
        '{"id":"a","prompt":"hello"}\n{"id":"a","prompt":"hello"}\n',
    ],
)
def test_invalid_input_is_rejected(contents, tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text(contents)
    with pytest.raises(ValueError, match="input.jsonl:"):
        list(iter_requests(path))


def test_invalid_input_does_not_load_model(tmp_path, monkeypatch):
    from activation_monitor import capture

    def fail(*_):
        pytest.fail("Model must not load for invalid input")

    monkeypatch.setattr(capture.FrozenModel, "load", fail)
    source = tmp_path / "input.jsonl"
    source.write_text("")
    output = tmp_path / "dataset"
    with pytest.raises(ValueError, match="no requests"):
        capture_dataset(
            source, output, ModelSpec(), torch.device("cpu"), CaptureSpec((0,)), 16, 3, 1, {}
        )
    assert json.loads((output / "manifest.json").read_text())["status"] == "failed"


def test_existing_output_is_not_overwritten(tmp_path):
    output = tmp_path / "dataset"
    output.mkdir()
    sentinel = output / "manifest.json"
    sentinel.write_text("existing data")
    with pytest.raises(FileExistsError):
        with DatasetWriter(output, 2):
            pass
    assert sentinel.read_text() == "existing data"


def test_writer_flushes_incrementally_and_marks_interrupted_run(tmp_path):
    output = tmp_path / "dataset"
    with pytest.raises(RuntimeError, match="interrupted"):
        with DatasetWriter(output, 2) as writer:
            for index in range(5):
                writer.append({"id": str(index)}, torch.ones(2, 16) * index)
                assert len(writer.vectors) < 2
            assert writer.manifest["record_count"] == 4
            raise RuntimeError("interrupted")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["record_count"] == 4
    assert len(manifest["shards"]) == 2
    assert not writer.records and not writer.vectors
    for shard in manifest["shards"]:
        assert load_file(str(output / shard["activations"]))["activations"].shape == (2, 2, 16)


def test_shard_write_failure_is_not_reported_as_complete(tmp_path, monkeypatch):
    from activation_monitor import dataset

    def fail(*_):
        raise OSError("disk full")

    output = tmp_path / "dataset"
    monkeypatch.setattr(dataset, "save_file", fail)
    with pytest.raises(OSError, match="disk full"):
        with DatasetWriter(output, 2) as writer:
            writer.append({"id": "a"}, torch.ones(2, 16))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["record_count"] == 0
