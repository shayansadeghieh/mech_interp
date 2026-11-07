# Local development

Run commands from `platform/`. The existing `uv` executable is the only prerequisite;
setup does not install or upgrade it.

```sh
./dev setup
./dev doctor
./dev test
./dev lint
./dev generate --prompt "In machine learning, explain a linear probe in two sentences." \
  --device mps --max-new-tokens 96 --output artifacts/mps-smoke.json
```

## Isolation

`./dev setup` downloads a private CPython 3.12.11 into `.python/` and installs the
exact `uv.lock` dependencies into `.venv/`. Package downloads, Hugging Face model
weights, and Torch caches live in `.cache/`. None of these directories are tracked.
The launcher ignores an activated environment and Python import-path overrides,
disables user-site packages, and verifies its interpreter before execution.

No system/Homebrew Python packages, parent-project dependencies, shell startup
files, global Python symlinks, or Poetry configuration are changed. Do not use
bare `pip`, `poetry install`, or `uv sync` for this project; use `./dev setup`.
`./dev lock` is the explicit dependency-resolution command; review and commit the
resulting lockfile when changing requirements. No environment activation is needed.

## Runtime and measurements

PyTorch is pinned to 2.7.1 for this Mac's macOS 14.3: the initially resolved 2.15.0
aborted inside a Metal linear operation. Both a tiny-model MPS test and a full
Qwen generation validate the pinned version. MPS uses explicit (`eager`) attention:
the SDPA path produced intermittent, sequence-length-dependent corruption in both
activations and generated answers during a multi-request sentiment run on this
machine. A clean single-prompt smoke test did not reveal it. CPU/CUDA retain SDPA;
CUDA support has not been exercised on this Mac.

The default model is `Qwen/Qwen3-4B-Instruct-2507`. The first run downloads about
8 GB of weights. MPS/CUDA use FP16; CPU uses FP32 and needs roughly 16 GB for the
default model's weights alone. Start with batch size one and short prompts.
`--device auto` selects CUDA, then MPS, then CPU; use an explicit device to prevent
unexpected CPU execution. Remote NVIDIA runs use `--device cuda` with the same CLI.

Each JSON report records the resolved model commit, package versions, frozen-weight
status, download/load time, warmup time, and generation throughput including prompt
prefill. Pass `--revision <commit>` to reproduce a specific checkpoint. Generation
uses greedy decoding and has a default 32-token output limit. Prompts exceeding
the input limit are rejected rather than silently truncated.

Memory sampling spans loading, warmup, and generation at 20 ms intervals. MPS
reports sampled peaks for tensor allocations and driver allocations (including
allocator caches), alongside sampled process RSS. These are lower bounds and may
miss short spikes. Apple unified-memory figures overlap: do not add them together.
CUDA additionally reports its exact peak allocated tensor memory. Tests use a
tiny locally constructed Qwen model and do not download pretrained weights.

Sentiment probe training is available below; online serving is a later milestone.

## Activation capture

```sh
./dev capture --input examples/capture.jsonl --layers 8 17 26 \
  --device mps --max-new-tokens 24 --shard-size 32 \
  --output artifacts/my-capture
```

Each nonblank input line is a JSON object with a unique, nonempty string `id`, a
nonempty `prompt`, and an optional `metadata` object. Labels or split assignments
can be supplied in metadata; this command does not infer labels. The included
examples are smoke-test inputs, not an evaluation dataset. Malformed input and
duplicate IDs fail preflight before the model loads.

Layer indices are **zero-based**, and vectors retain the requested layer order.
Capture observes the residual stream **after each selected decoder block**, before
the model's final normalization, at the **last token of the templated prompt**.
That token includes the assistant generation prefix and may differ from the final
token of the user's text. The first forward call during generation provides the
vectors; later decode calls cannot overwrite them. No extra model forward pass is
performed. Capture supports the Qwen3 architecture, one request at a time.

The output directory must be new. It contains:

- `input.jsonl`: an input snapshot, validated before inference starts.
- `manifest.json`: run status, input hash, resolved model revision/configuration,
  tokenizer fingerprint/chat template, precision, generation/capture settings,
  environment, memory measurements, and shard paths/checksums.
- `activations-*.safetensors`: an `activations` tensor with shape
  `[requests_in_shard, selected_layers, hidden_size]`, stored in the model's dtype.
- `records-*.jsonl`: corresponding rows with IDs, prompts, responses, supplied
  metadata, exact prompt/generated token IDs, capture positions, and finish reasons.
  `shard_row` selects a tensor row; `index` identifies the record across the run.

Only selected vectors move to CPU. CPU tensor buffering is bounded by `--shard-size`;
input records are streamed during inference, and hooks are removed after every
request, including failures. Input validation briefly keeps the unique IDs in memory;
the manifest grows with the number of shards. Safetensors can be read with
`safetensors.torch.load_file(path)["activations"]` without loading the LLM.

Consumers must require manifest `status: complete`. On an exception, committed
shards remain available and the run is marked `failed`; an abrupt process kill can
leave `running`. Buffered, uncommitted records may be lost. Only manifest-listed
shards count as committed. Resume is not implemented; retry into a new directory.
Model outputs stopped by the token limit have `finish_reason: length` and should
not automatically be treated as completed behavioral outcomes.

## Initial local measurement

On the M3 with 18 GB unified memory and macOS 14.3, the command above produced
79 tokens in 9.11 seconds (~8.7 tokens/second including prefill), after a 7.46-second
cached load and a 1.18-second warmup. Sampled MPS tensor memory peaked at 7.52 GiB;
driver memory peaked at 8.62 GiB. System memory pressure remained normal, although
some swap was used. This is a short-request smoke test, not a long-context capacity
benchmark or a quality evaluation. Detailed local results are in the ignored
`artifacts/mps-smoke.json` file.

## First research experiment: sentiment by layer

The goal is to measure whether sentiment is linearly readable from the frozen
model. There is no prompt-injection detector in this experiment.

```sh
./dev sentiment-prepare --output artifacts/sentiment/data
./dev capture --input artifacts/sentiment/data/requests.jsonl \
  --layers 0 8 17 26 35 --device mps --max-new-tokens 4 \
  --output artifacts/sentiment/capture
./dev probe-train --capture artifacts/sentiment/capture \
  --output artifacts/sentiment/probes
```

Use fresh output directories for a rerun. Preparation defaults to seed 42 and
balanced samples of 1,000 training, 200 validation, and 200 test reviews from
[Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes).
Override `--train-size`, `--validation-size`, and `--test-size` with even counts.
The dataset revision, Parquet checksums, selected source-row IDs, and prompt
template are recorded. `--revision <commit>` reproduces a specific dataset version.
All normalized duplicate reviews are excluded before sampling. Split boundaries
are preserved; labels live in metadata and are never supplied to the model.

`probe-train` validates completed shard checksums, input/record alignment, labels,
and cross-split duplicates before training. Each layer uses train-only
`StandardScaler` and L2 logistic regression, searching C = 0.01, 0.1, 1, 10.
Validation accuracy selects C and the reported layer; ties use AUROC, then smaller
C or an earlier layer. Test labels do not influence these choices. The TF-IDF
baseline fits its vocabulary and classifier on training reviews only and selects
C on validation. A fixed permutation of training labels supplies one sanity control.

The output includes `report.json`, `summary.md`, PNG/SVG accuracy plots, and
`test-predictions.jsonl` for inspecting disagreements. Qwen responses must be exactly
positive/negative (case-insensitive, optional final period/exclamation); malformed
answers count as incorrect and are reported separately. The report also examines
the selected probe on reviews where Qwen gave a valid but incorrect label.

Each `probe-layer-XX.npz` contains `weights` and `bias` for
`sigmoid(raw_activation @ weights + bias)`. Train-only standardization is absorbed
into these coefficients; it must not be applied again. Load with
`numpy.load(path, allow_pickle=False)`. The accompanying JSON records compatibility
metadata, regularization, and the source capture-manifest hash.

This first run uses explicit classification prompts only. Comparing against a
review-only prompt condition and making causal interventions are later experiments.
The public benchmark may overlap with Qwen's pretraining data, and normalized
deduplication does not rule out paraphrases. High probe accuracy is evidence of
readable information under this setup, not a proof of mechanistic understanding.

## Automatic probe training and packaging

After fine-tuning, save a **complete Qwen3 checkpoint and tokenizer** using Hugging
Face `save_pretrained`. Merge adapters first. The build leaves this model frozen:
it trains the companion probes, not the LLM. Supply labeled review examples with
the exact sentiment prompt template from `sentiment-prepare`; both classes must
appear in each train/validation/test split. Duplicate reviews are rejected.

```sh
# Capture, train, evaluate, and package a finished local checkpoint.
./dev build-bundle --model /path/to/finished-qwen-checkpoint \
  --input artifacts/sentiment/data/requests.jsonl \
  --layers 0 8 17 26 35 --device mps --output artifacts/my-build

# Or retrain/package directly from a completed capture, without loading the LLM.
./dev build-bundle --capture artifacts/sentiment/capture \
  --output artifacts/sentiment/build-v1

./dev inspect-bundle artifacts/sentiment/build-v1/bundle
```

Layer indices must exist in the chosen checkpoint. Hub IDs work with `--model` too;
`--revision` pins a commit, and floating revisions resolve once during capture.
The `--capture` mode uses the captured model settings and rejects model/device/layer
overrides. Both modes retrain the probes automatically. They preserve validation-only
selection and use test data only for evaluation and export parity checks.

The default publication gate is **80% validation accuracy**, configurable with
`--min-validation-accuracy`. This is an initial sentiment build policy, not a
general production-quality guarantee. A failed gate leaves capture/training results
for inspection and publishes no bundle. The score is a logistic-regression estimate;
it has not been independently calibrated. Select thresholds before looking at test
results. This companion is validated for movie reviews under the exact task prompt,
not arbitrary conversations.

The build directory contains `build.json`, `capture/` (for new captures), `probes/`,
and `bundle/`. Existing output directories are refused. Failures mark the build as
failed; abrupt termination can leave it running. A bundle appears at its final path
only after all checks pass. Resume is not implemented.

**Distribute only `bundle/`.** It contains:

- `bundle.json`: content identity, selected layer, task template, model source,
  validation gate, and file checksums.
- `probe.npz` and `probe.json`: linear weights, bias, classes, and capture compatibility.
- `evaluation.json` and `capture-manifest.json`: evaluation and training provenance.
- `model/`: inference files for a local checkpoint, including model and tokenizer.
  Local files are hashed before/after capture and checked again when copied.

Hub bundles instead contain an exact model commit reference; the deployment needs
that checkpoint in its cache or network access to download it. The package omits raw
reviews, activations, optimizer state, and training predictions. Hashes detect
corruption and accidental mismatch; they are not signatures establishing authorship.

The Python API can be called directly after a training job saves its checkpoint:

```python
from pathlib import Path
import torch
from activation_monitor.build import build_bundle
from activation_monitor.runtime import ModelSpec

build_bundle(
    Path("artifacts/my-build"),
    input_path=Path("artifacts/sentiment/data/requests.jsonl"),
    model_spec=ModelSpec("/path/to/finished-qwen-checkpoint"),
    device=torch.device("mps"),
    layers=(0, 8, 17, 26, 35),
)
```

A future serving worker can load the package using the existing isolated runtime:

```python
from activation_monitor.bundle import ProbeBundle

bundle = ProbeBundle.load(Path("artifacts/my-build/bundle"))
runtime = bundle.load_runtime(torch.device("mps"))
head = bundle.torch_head(runtime.device)
# Inside an inference-only capture hook at bundle.manifest["probe"]["layer"]:
# probability = head(raw_last_prompt_activation).sigmoid()
```

`torch_head` is a frozen FP32 linear head returning logits. It accepts raw block
outputs; standardization is already absorbed into the weights. It does not initialize
random weights or alter the model's RNG state. `predict_positive` supplies a NumPy
reference scorer, and packaging verifies both reference and FP32-coefficient parity
with the trainer. Runtime loading requires the captured backend, precision, attention
implementation, and Torch/Transformers versions; rebuild on the target backend
before changing those conditions. Relocating a local bundle does not depend on its
original checkpoint path. This milestone supplies packaging and loading APIs; an
HTTP inference server, hooks for live monitoring, and metrics export come next.
