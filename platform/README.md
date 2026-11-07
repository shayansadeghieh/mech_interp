# Activation Probing Platform

**MVP design · Automatic probe training and model companion bundles.**
Commands and environment isolation: [Development guide](DEVELOPMENT.md).

Attach a monitoring companion to a finished, fine-tuned model. Run labeled tasks
through the frozen checkpoint, capture activations, train linear probes, and package
the selected readout with its model identity and evaluation. The first supported
task is movie-review sentiment. Probe accuracy establishes readable information;
causal understanding requires further experiments.

## Workflow

1. **Prepare:** Download a pinned dataset revision. Sample balanced train,
   validation, and test subsets within the original splits; remove normalized
   duplicates and keep ground-truth labels outside model prompts.
2. **Capture:** Run classification prompts through frozen Qwen. Save selected
   decoder-block outputs at the final templated prompt token, before generation,
   with request/response records and exact model/tokenizer/capture settings.
3. **Probe:** Fit a logistic-regression readout per layer. Fit preprocessing on
   training data only; select regularization and the reported layer on validation.
4. **Evaluate:** Compare held-out accuracy and AUROC across layers, Qwen's generated
   labels, and a TF-IDF classifier. Include a shuffled-label sanity control,
   uncertainty intervals, and inspection of model/probe disagreements.
5. **Package:** Check the validation threshold and export a versioned companion
   bundle with weights, evaluation, tokenizer identity, and capture settings.

## Architecture

    Pinned reviews → prompts + separate labels/splits
                              ↓
    Frozen LLM → selected activations + generated answers → local shards
                                                              ↓
                                      per-layer probes + text baseline
                                                              ↓
                                    validation gate → companion bundle

`build-bundle` automates capture, training, evaluation, and atomic bundle publication.
Local checkpoint bundles include model/tokenizer files; Hub bundles reference an
exact commit. The loader verifies checksums and compatibility. Changing the model,
tokenizer, capture convention, or execution backend requires revalidation.

## Initial experiment

- **Model:** Frozen Qwen3-4B-Instruct-2507; Transformers/PyTorch on local MPS,
  with a CUDA execution path for later remote use.
- **Data:** Rotten Tomatoes sentiment; 1,000 train / 200 validation / 200 test
  reviews, fixed sampling seed, short classification outputs.
- **Readouts:** Zero-based layers 0, 8, 17, 26, and 35; train-only standardization
  followed by regularized logistic regression. No LLM fine-tuning.
- **Interface:** CLI and a Python post-fine-tuning function; isolated interpreter,
  environment, caches, and artifacts under platform/.

## Scope and success

Success is a reproducible bundle whose probe predictions survive export and reload,
with no split leakage and an explicit account of what the probe measures. Public-data
pretraining overlap and prompt dependence limit interpretation.

Serving with bounded monitoring overhead and Prometheus/Grafana integration is the
next milestone. The current build supports full, unquantized Qwen3 checkpoints and
one sentiment companion. Additional tasks, adapters, interventions, and distributed
orchestration remain future work.
