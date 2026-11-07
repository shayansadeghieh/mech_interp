"""CLI for environment inspection, generation, and activation datasets."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from activation_monitor.capture import CaptureSpec, capture_dataset
from activation_monitor.memory import MemorySampler
from activation_monitor.runtime import DEFAULT_MODEL, FrozenModel, ModelSpec, resolve_device


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def probability(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "environment": sys.prefix,
        "base_python": sys.base_prefix,
        "torch": version("torch"),
        "transformers": version("transformers"),
        "torch_path": torch.__file__,
        "huggingface_cache": os.environ.get("HF_HUB_CACHE", str(ModelSpec().cache_dir)),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="activation-monitor")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Show interpreter, dependency paths, and available devices")
    build = commands.add_parser("build-bundle", help="Automatically train and package a probe")
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Prepared sentiment request JSONL")
    source.add_argument("--capture", type=Path, help="Reuse a completed activation capture")
    build.add_argument("--output", type=Path, required=True, help="New build directory")
    build.add_argument("--model", help="Hub model ID or full local fine-tuned checkpoint")
    build.add_argument("--revision")
    build.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"])
    build.add_argument("--layers", nargs="+", type=nonnegative_int)
    build.add_argument("--max-input-tokens", type=positive_int, default=512)
    build.add_argument("--max-new-tokens", type=positive_int, default=4)
    build.add_argument("--shard-size", type=positive_int, default=32)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--min-validation-accuracy", type=probability, default=0.8)
    inspect = commands.add_parser("inspect-bundle", help="Verify and describe a serving bundle")
    inspect.add_argument("bundle", type=Path)
    prepare = commands.add_parser("sentiment-prepare", help="Download and sample movie reviews")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--train-size", type=positive_int, default=1000)
    prepare.add_argument("--validation-size", type=positive_int, default=200)
    prepare.add_argument("--test-size", type=positive_int, default=200)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--revision", default="main")
    probe = commands.add_parser("probe-train", help="Train/evaluate sentiment probes by layer")
    probe.add_argument("--capture", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--seed", type=int, default=42)
    generate = commands.add_parser("generate", help="Run and measure one frozen-model request")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--warmup-tokens", type=nonnegative_int, default=8)
    generate.add_argument("--output", type=Path, help="Also write the JSON report to this file")
    capture = commands.add_parser("capture", help="Harvest final-prompt activations from JSONL")
    capture.add_argument(
        "--input", type=Path, required=True, help="JSONL with id, prompt, metadata"
    )
    capture.add_argument("--output", type=Path, required=True, help="New dataset directory")
    capture.add_argument(
        "--layers",
        nargs="+",
        type=nonnegative_int,
        required=True,
        help="Zero-based decoder block indices, in stored order",
    )
    capture.add_argument("--shard-size", type=positive_int, default=32)
    for command in (generate, capture):
        command.add_argument("--model", default=DEFAULT_MODEL)
        command.add_argument("--revision", default="main")
        command.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
        command.add_argument("--max-input-tokens", type=positive_int, default=512)
        command.add_argument("--max-new-tokens", type=positive_int, default=32)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "doctor":
        print(json.dumps(environment(), indent=2))
        return 0
    try:
        if args.command == "inspect-bundle":
            from activation_monitor.bundle import ProbeBundle

            print(json.dumps(ProbeBundle.load(args.bundle).manifest, indent=2))
            return 0
        if args.command == "build-bundle":
            from activation_monitor.build import build_bundle

            if args.capture and any(
                value is not None for value in (args.model, args.revision, args.device, args.layers)
            ):
                raise ValueError("--capture cannot be combined with model/device/layer overrides")
            if args.input and not args.layers:
                raise ValueError("--input requires --layers for the finished model")
            result = build_bundle(
                args.output,
                input_path=args.input,
                capture_path=args.capture,
                model_spec=ModelSpec(args.model or DEFAULT_MODEL, args.revision or "main")
                if args.input
                else None,
                device=resolve_device(args.device or "auto") if args.input else None,
                layers=tuple(args.layers) if args.layers else None,
                max_input_tokens=args.max_input_tokens,
                max_new_tokens=args.max_new_tokens,
                shard_size=args.shard_size,
                seed=args.seed,
                min_validation_accuracy=args.min_validation_accuracy,
                progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "probe-train":
            from activation_monitor.probes import train_probes

            report = train_probes(args.capture, args.output, args.seed)
            print(
                json.dumps(
                    {
                        "output": str(args.output.resolve()),
                        "selected_layer": report["selected_layer"],
                        "layers": [
                            {"layer": row["layer"], "test": row["test"]} for row in report["layers"]
                        ],
                        "model_answers": report["model_answers"],
                        "text_baseline": report["text_baseline"]["test"],
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "sentiment-prepare":
            from activation_monitor.sentiment import prepare_sentiment

            result = prepare_sentiment(
                args.output,
                {
                    "train": args.train_size,
                    "validation": args.validation_size,
                    "test": args.test_size,
                },
                args.seed,
                args.revision,
            )
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "generate" and not args.prompt.strip():
            raise ValueError("Prompt must not be empty.")
        device = resolve_device(args.device)
        if device.type == "cpu":
            print(
                "CPU mode uses FP32 weights; the default 4B model needs ~16 GB for weights alone.",
                file=sys.stderr,
            )
        spec = ModelSpec(args.model, args.revision)
        if args.command == "capture":

            def progress(done, total):
                if done == 1 or done % 25 == 0 or done == total:
                    print(f"Captured {done}/{total} requests", file=sys.stderr, flush=True)

            report = capture_dataset(
                args.input,
                args.output,
                spec,
                device,
                CaptureSpec(tuple(args.layers)),
                args.max_input_tokens,
                args.max_new_tokens,
                args.shard_size,
                environment(),
                progress=progress,
            )
            print(json.dumps(report, indent=2))
            return 0
        print(
            f"Loading {spec.model_id} on {device} (first run downloads model weights)…",
            file=sys.stderr,
            flush=True,
        )
        with MemorySampler(device) as memory:
            started = perf_counter()
            runtime = FrozenModel.load(spec, device)
            load_seconds = perf_counter() - started
            print("Model loaded; warming up and measuring generation…", file=sys.stderr, flush=True)
            result = runtime.benchmark(
                args.prompt, args.max_input_tokens, args.max_new_tokens, args.warmup_tokens
            )
        report = {
            "model": spec.model_id,
            "resolved_revision": runtime.revision,
            "device": str(device),
            "dtype": str(runtime.model.dtype),
            "parameters_frozen": all(not p.requires_grad for p in runtime.model.parameters()),
            "download_and_load_seconds": load_seconds,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
            "prompt": args.prompt,
            **result,
            "memory": memory.report(),
            "environment": environment(),
        }
        serialized = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized + "\n")
        print(serialized)
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
