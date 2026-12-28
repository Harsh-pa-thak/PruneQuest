# Workflows and Internals

This document traces how PruneQuest's optimization, dataset, recovery, quantization, export, event, and run-management pipelines execute end to end. Consult the referenced source files for exact formulas and edge cases.

## Execution routing

```mermaid
flowchart TD
    Entry["CLI / Python API / Studio JobManager"] --> Opt["UnifiedOptimizer.optimize()"]
    Opt --> Strat["StrategyResolver.resolve()"]
    Opt --> Pre["PreflightChecker.plan()"]
    Strat -->|joint| JIPO["JointIncrementalOptimizer (sweep/)"]
    Strat -->|flap| FLAP["FLAP Optimizer (flap/)"]
    Strat -->|block| Block["SearchController (core/)"]
    JIPO --> Events["EventBus -> EventLogger (events.jsonl)"]
    FLAP --> Events
    Block --> Events
    JIPO --> Export["CheckpointExporter + SubprocessValidator"]
    FLAP --> Export
    Block --> Export
    Export --> Runs["RunManager / UnifiedReportGenerator"]
```

Direct subcommands (`prunequest block run`, `prunequest flap optimize`, `prunequest full-sweep`) bypass `UnifiedOptimizer` and construct their respective engines directly.

## 1. Unified orchestration (`src/prunequest/orchestrator/`)

- **Presets** (`presets.py`, `OptimizationPreset`):

| Preset | `calibration_samples` | `screening_samples` | `acceptance_samples` | `max_iterations` | `max_candidate_evaluations` | `initial_flap_ratio` | `minimum_flap_ratio` | `screening_loss_factor` | `time_budget_sec` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `quick` | 32 | 16 | 64 | 2 | 4 | 0.05 | 0.01 | 3.0 | 600 |
| `balanced` | 128 | 64 | 256 | 6 | 12 | 0.05 | 0.005 | 2.5 | `None` |
| `thorough` | 256 | 128 | 512 | 12 | 24 | 0.03 | 0.002 | 2.0 | `None` |

- **Strategy resolution** (`strategy.py`, `StrategyResolver`):
  - Rejects MoE (`desc.is_moe`), pre-quantized (`desc.quantization_type is not None`), multimodal (`desc.is_multimodal`), and `LEVEL_0_UNSUPPORTED` unknown architectures up front.
  - `FLAP_SUPPORTED_TYPES`: `{"qwen2", "qwen2.5", "qwen3", "llama", "llama2", "llama3", "mistral"}`. Qwen3 dense is Level 2 Experimental.
  - `BLOCK_SUPPORTED_TYPES`: `FLAP_SUPPORTED_TYPES | {"gemma", "gemma2", "phi", "phi3"}`.
  - When `requested_strategy == AUTO`, selects `JOINT` if both FLAP and Block are supported, else `BLOCK`, else `FLAP`.
- **Preflight memory estimation** (`preflight.py`): Builds the model architecture on PyTorch's `meta` device from its Transformers config (zero weight downloads), counts unique parameters once (respecting tied embeddings), estimates `bfloat16` weights at 2 bytes/param, and checks working memory and disk headroom.
- **Baseline caching** (`benchmarks/cache.py`, `BaselineCache`): Keyed by model/tokenizer ID, benchmark, split, scorer, generation params, sample counts, seed, dataset fingerprint, and `eval_params` (including `benchmark_constraints`). Only reused if `baseline_accuracy` is present and (when screening is needed for `JOINT`/`FLAP`) `screening_loss` is finite and non-negative.

## 2. Block-based depth pruning (`core/`, `models/`, `pruning/`)

1. `ModelRegistry` instantiates a `DecoderStackAdapter` subclass (`Qwen2Adapter`, `LlamaAdapter`, `MistralAdapter`, `GemmaAdapter`, `PhiAdapter`).
2. `LayerPruner` computes Block Influence scores via hidden-state cosine distance over calibration prompts.
3. `SearchController` evaluates candidates through two phases: fast screening followed by acceptance evaluation via `ConstraintSuite` (`MetricSpec` supports both higher-is-better and lower-is-better metrics).
   - Positive-score retention reports `100 * candidate / baseline` (higher-is-better) or `100 * baseline / candidate` (lower-is-better).
4. Accepted checkpoints are exported with `CheckpointExporter` and verified by `SubprocessValidator`; failed retention or reload validation triggers transactional rollback and logs rejection status in SQLite (`experiments.db`).
5. On `resume()`, `SearchController` restores the immutable baseline from SQLite rather than re-baselining the pruned model.

## 3. FLAP width pruning (`src/prunequest/flap/`)

1. Self-contained pipeline using the core adapter registry (re-exported from `flap/models/registry.py`), an independent MLP architecture inspector, config (`flap/config.py`), and CLI (`flap/cli.py`).
2. Collects token-level activation statistics with forward hooks (`flap/calibration/`), computes FLAP importance scores (`wifv` / `wifn` in `metrics.py`), standardizes scores across layers (`standardization.py`), allocates channel removals (`allocation.py`), and applies optional bias compensation (`compensation.py`).
3. Physically slices SwiGLU MLP intermediate projections (`flap/pruning/`).
4. Screens with proxy loss before evaluating full acceptance on `evaluation.benchmark`'s `dev` split (requires a higher-is-better metric).
5. On rejection, backs off the step ratio (`backoff_factor`, default `0.5`) down to `minimum_step_ratio` before terminating.

## 4. Joint Incremental Pruning Optimizer / JIPO (`src/prunequest/sweep/`)

1. Configured via `JointSweepConfig` (`configs/full_sweep.yaml`), composing `flap.config`'s `ModelConfig`, `CalibrationConfig`, `FLAPMetricConfig`, `EvaluationConfig`, `HardwareConfig`, plus `JointPruningConfig`.
2. Coordinates `JointIncrementalOptimizer` across multiple structural axes:
   - FLAP MLP width slicing (`initial_flap_ratio`, `minimum_flap_ratio`, `maximum_total_flap_ratio`, `backoff_factor`).
   - Block depth removal (`max_block_removals`, `min_remaining_layers`, `max_consecutive_block_failures` defaulting to `2`; reset on block acceptance; FLAP and attention remain eligible if block pruning locks).
   - Optional GQA attention head / KV-group pruning (`enable_attention_pruning`, `attention_prune_step_ratio`).
3. Tracks accepted/rejected trials and Pareto checkpoints in `JointExperimentTracker` (`experiments.db`) and checkpoint resume state in `JointStateManager`. Rejected fallbacks record full-model parameter counts and stay off the accepted Pareto frontier.

## 5. Universal dataset onboarding (`src/prunequest/datasets/`)

Used by `prunequest datasets {inspect,preview,validate}`, `prunequest optimize --dataset`, and Studio's custom-dataset endpoints:

1. `DatasetSourceResolver.resolve(source, config, revision, split)` classifies registered benchmarks, `lm_eval:` prefixes, local files (`.jsonl`, `.json`, `.csv`, `.parquet`, `.yaml`), local directories, or Hugging Face repo IDs.
2. `DatasetSourceResolver.read_preview_records(resolved, limit, offset)` reads bounded windows (note: pagination beyond `offset=0` is unsupported for registered benchmarks and raises `BenchmarkError`).
3. `FieldDetector.analyze_schema()` infers `input_column` / `target_column` and reports ambiguities.
4. `TaskTypeDetector.detect()` infers task type; `ScorerRegistry.resolve_scorer()` maps it to a scorer.
5. `DatasetInspector.validate()` scans bounded 1,000-row windows until `calibration_size + screening_size + dev_size` unique valid rows are gathered or the source is exhausted, then runs `DatasetPartitioner.partition_records()`. If the scan stops early before exhausting the source, it appends a `"Sampled split counts: ..."` warning.

## 6. Recovery & post-pruning quantization

- **Recovery (`src/prunequest/recovery/trainer.py`)**:
  - `RecoveryConfig` controls training budgets and adapter settings. Standalone `recover` supports `lora`, `distillation`, `dpo` and `grpo`. The optimizer supports `lora` and `distillation`.
  - Standalone LoRA and preference methods require matching PEFT targets and merge the adapter before export. Distillation can also train full model weights.
  - Preference recovery validates native splits before loading weights. `rollouts.py` samples from the student, `verifiers.py` grades completion text, and `preferences.py` compares the sampled token IDs under the student and frozen reference. See [preference recovery](quickstart.md#preference-recovery) for budget and metric semantics.
  - `"distillation"` requires a `teacher_model` and blends cross-entropy loss with masked token-level KL divergence scaled by $T^2$.
- **Quantization (`src/prunequest/export/quantize.py`)**:
  - `QuantizedExporter.export_quantized()` supports `bnb-4bit`, `bnb-8bit` (`[quantization]` extra), `gptq` (`auto-gptq` or `gptqmodel`), `awq` (`autoawq`), and `gguf` (via `convert_hf_to_gguf.py` on `PATH` or `PRUNEQUEST_GGUF_CONVERTER`).
  - All HF loads set `trust_remote_code=False`. Writes `quantization_metadata.json` alongside output artifacts and optionally runs a greedy generation smoke check.

## 7. Events, run persistence & export

- **Events (`src/prunequest/events/`)**: `EventBus` assigns monotonically increasing `sequence` numbers under a lock and swallows listener exceptions so UI/logging errors never abort optimization. `EventLogger` appends JSON lines to `events.jsonl`. Cooperative cancellation raises `KeyboardInterrupt` via `check_cancelled(cancel_check)`.
- **Run locking (`src/prunequest/runs/manager.py`)**: `RunLock` acquires a non-blocking OS `FileLock` on `.run.lock.guard` and writes PID metadata into `.run.lock` (while still respecting legacy PID-only `.run.lock` files).
- **Schema v2 run directory**:
  - `manifest.json` (provenance, `schema_version: 2`, `status`, `resumable`, nested `results`)
  - `results.json` (machine-readable metrics; fallback lookup key if `manifest.json` is absent)
  - `resolved_config.yaml` (reproduction snapshot)
  - `events.jsonl` (sequential event stream for CLI logs & Studio SSE replay)
  - `experiments.db` (SQLite trial history)
  - `best/` (standalone HF `safetensors` checkpoint)
  - `pareto_frontier.json` & `checkpoints/` (used by `FrontierManager` and Studio frontier export)
  - `reports/` (`summary.md`, `detailed_report.md`, `history.csv`, `plots/`)
- **Export safety**: `FrontierManager` exports selected Pareto checkpoints; in Studio, `POST /api/v1/runs/{run_id}/frontier/export` restricts both source checkpoints and output directories to the run directory or `runs_root`.
