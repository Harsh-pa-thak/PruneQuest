# Agent Codebase Map

Quick-reference guide for coding agents working in `PruneQuest`. Every path, symbol, and command below reflects the current repository layout on `main`. When behavior is ambiguous, treat the implementation and tests as authoritative.

## Package map (`src/prunequest/`)

| Path | Key symbols | Responsibility |
| --- | --- | --- |
| `src/prunequest/cli.py` | `app`, `block_app`, `benchmarks_app`, `runs_app`, `datasets_app` | Typer + Rich CLI (`prunequest` script). Mounts `flap_app` as `flap-based` / `flap`. |
| `src/prunequest/api.py` | `optimize()`, `PruneQuest`, `PruneQuestResult`, `inspect_dataset()`, `validate_dataset()`, `preview_dataset()`, `studio()` | Public Python API wrapping `UnifiedOptimizer`, `SearchController`, `DatasetInspector`, and `launch_studio`. |
| `src/prunequest/config.py` | `PruneQuestConfig`, `ModelConfig`, `BenchmarkConfig`, `PruningConfig` | Pydantic V2 config schema for block-based pruning (`configs/default.yaml`). |
| `src/prunequest/exceptions.py` | Framework exceptions | Typed errors (`BenchmarkError`, etc.). |
| `src/prunequest/models/` | `ModelInspector`, `ArchitectureClass`, `CapabilityLevel`, `ModelRegistry`, `BaseModelAdapter`, `DecoderStackAdapter`, `Qwen2Adapter`, `Qwen3Adapter`, `LlamaAdapter`, `MistralAdapter`, `GemmaAdapter`, `PhiAdapter` | Config-only architecture inspection, adapter resolution, and physical decoder-layer surgery. |
| `src/prunequest/pruning/` | `BasePruner`, `PruningCandidate`, `PruningResult`, `PrunerRegistry`, `LayerPruner`, `importance.py` | Block Influence layer-importance scoring and pruner registry. |
| `src/prunequest/core/` | `SearchController`, `search.py`, `ExperimentTracker` | Block-based search loop, candidate evaluation, transactional rollback, and SQLite (`experiments.db`) tracking. |
| `src/prunequest/flap/` | `cli.py` (`flap` script), `config.py`, `metrics.py`, `standardization.py`, `allocation.py`, `compensation.py`, `calibration/`, `models/`, `pruning/`, `evaluation/`, `core/`, `export/`, `reporting/` | Standalone FLAP-based structured MLP intermediate width pruning subsystem (core model registry re-exported under `flap/models/`, with independent MLP discovery). |
| `src/prunequest/sweep/` | `JointSweepConfig`, `JointPruningConfig`, `JointIncrementalOptimizer`, `JointCandidate`, `JointStateManager`, `JointExperimentTracker` | Joint Incremental Pruning Optimizer (JIPO) combining FLAP width pruning, block depth pruning, and optional GQA attention KV-group pruning (`configs/full_sweep.yaml`). |
| `src/prunequest/orchestrator/` | `UnifiedOptimizer`, `OptimizationPreset`, `PRESETS`, `PruningStrategy`, `StrategyResolver`, `PreflightChecker`, `AutoConfigBuilder`, `hardware.py`, `model_size.py` | One-command orchestration, presets (`quick` / `balanced` / `thorough`), strategy auto-selection, and meta-device memory preflight. |
| `src/prunequest/benchmarks/` | `BaseBenchmark`, `BenchmarkRegistry`, `GSM8KBenchmark`, `LMEvalBenchmarkAdapter`, `BenchmarkSpec`, `NativeBenchmark`, `BenchmarkSpecCompiler`, `MetricSpec`, `ConstraintSuite`, `BaselineCache`, `scoring.py` | Native benchmarks, optional `lm-eval` adapter, declarative YAML specs, multi-benchmark constraints, and baseline caching. |
| `src/prunequest/datasets/` | `DatasetInspector`, `DatasetSourceResolver`, `FieldDetector`, `TaskTypeDetector`, `ScorerRegistry`, `DatasetPartitioner`, `DatasetPreviewer`, `spec_builder.py` | Zero-YAML onboarding for local `.json`/`.jsonl`/`.csv`/`.parquet`/`.yaml`, directories, Hugging Face datasets, and registered benchmarks. |
| `src/prunequest/recovery/` | `RecoveryConfig`, `RecoveryResult`, `RecoveryTrainer` | Budget-bounded post-pruning LoRA recovery (`merge_and_unload`) and teacher-student KL logit distillation (`peft` optional extra). |
| `src/prunequest/export/` | `CheckpointExporter`, `SubprocessValidator`, `CheckpointValidator`, `FrontierManager`, `QuantizationConfig`, `QuantizedExporter` | Safetensors export, out-of-process reload verification, Pareto frontier export, and post-pruning quantization (`bnb-4bit`, `bnb-8bit`, `gptq`, `awq`, `gguf`). |
| `src/prunequest/events/` | `EventCategory`, `EventPhase`, `OptimizationEvent`, `EventBus`, `EventLogger`, `check_cancelled`, `emit_event` | Thread-safe pub/sub event bus, JSONL event logger, and cooperative cancellation helper. |
| `src/prunequest/runs/` | `RunManager`, `RunLock`, `RunLockError`, `RunSummary`, `RunDetails`, `RunComparison` | Lightweight run directory discovery, locking (`.run.lock` + OS `.run.lock.guard`), inspection, and comparison without loading model weights. |
| `src/prunequest/reporting/` | `UnifiedReportGenerator`, `ReportGenerator`, `metrics.py`, `perf_benchmark.py` | Markdown summaries, CSV history, Matplotlib Pareto plots, and GPU cleanup helpers (`clean_gpu_memory`). |
| `src/prunequest/ui/` | `progress.py` | Terminal progress display helpers. |
| `src/prunequest/studio/` | `server.py`, `launcher.py`, `api/`, `schemas/`, `security/`, `workers/job_manager.py`, `static/` | Optional local-first FastAPI + SSE backend and compiled React SPA assets (`studio` extra). |
| `frontend/` | `src/App.tsx`, `src/pages/`, `src/components/`, `src/services/api.ts`, `src/types/index.ts`, `tests/` | React + TypeScript + Vite + Tailwind source for Studio UI. Builds into `src/prunequest/studio/static/`. |

## CLI command surface

Two console scripts are registered in `pyproject.toml`: `prunequest` (`prunequest.cli:app`) and `flap` (`prunequest.flap.cli:app`).

| Command | Aliases / subcommands | Source |
| --- | --- | --- |
| `prunequest version` | — | `cli.py:73` |
| `prunequest doctor` | — | `cli.py:79` |
| `prunequest inspect` | `prunequest block inspect` | `cli.py:156` |
| `prunequest optimize` | One-command unified optimization (`--dry-run`, `--json`, `--json-events`, `--preset`, `--retain`, `--dataset`) | `cli.py:461` |
| `prunequest resume` | `prunequest block resume` | `cli.py:868` |
| `prunequest baseline` | `prunequest block baseline` | `cli.py:315` |
| `prunequest run` | `prunequest block run`, `prunequest block-based run` | `cli.py:348` |
| `prunequest report` | `prunequest block report` | `cli.py:934` |
| `prunequest export` | `prunequest block export` | `cli.py:984` |
| `prunequest frontier` | Export / inspect Pareto frontier checkpoints | `cli.py:1021` |
| `prunequest full-sweep` | `prunequest full-pass` (JIPO) | `cli.py:1059` |
| `prunequest studio` | Launch local FastAPI + React web dashboard | `cli.py:1151` |
| `prunequest benchmarks` | `list`, `search`, `info`, `validate`, `preview` | `cli.py:202–282` |
| `prunequest runs` | `list`, `show`, `compare`, `logs` | `cli.py:546–680` |
| `prunequest datasets` | `inspect`, `preview`, `validate` | `cli.py:730–821` |
| `prunequest flap` | `prunequest flap-based`, standalone `flap` (`doctor`, `inspect`, `profile`, `optimize`, `resume`, `test`, `final-eval`) | `src/prunequest/flap/cli.py` |

Run `prunequest <cmd> --help` for exact flags and defaults before quoting them in docs or scripts.

## Repository assets & scripts

- `configs/`: `default.yaml` (block-based), `qwen_math_flap.yaml` (FLAP), `full_sweep.yaml` (JIPO).
- `examples/`: `python-api.py`, `qwen-gsm8k.yaml` (declarative `BenchmarkSpec`).
- `scripts/`: `install_studio.sh`, `install_studio.ps1`, `verify_studio_wheel.py` (verifies installed wheel serves fresh Studio assets).
- `.github/workflows/`: `tests.yml` (lint + 6 pytest suites), `packages.yml` (Node `22.22.2` frontend build + wheel verification across Python 3.10–3.12).

## High-impact invariants & agent gotchas

1. **Shared model registry, separate MLP discovery**: FLAP re-exports the core registry from `src/prunequest/models/`; its independent `flap/models/discovery.py` must also recognize a family for MLP inspection. Qwen3 dense has Level 2 Experimental depth/width support; Qwen3-MoE remains rejected for pruning.
2. **Physical surgery only**: All structural pruning deletes actual modules/channels from `torch.nn.ModuleList` or projection tensors and updates `config.json` metadata. Never describe weight masking or zeroing as structural compression.
3. **Git worktrees vs editable installs**: If an editable install exists in the active Python environment pointing to the primary checkout, run `PYTHONPATH=src pytest ...` inside git worktrees so tests import the worktree's code rather than the main checkout.
4. **Strict Pydantic config validation**: `JointPruningConfig`, `JointSweepConfig`, `RecoveryConfig`, and `QuantizationConfig` set `model_config = ConfigDict(extra="forbid")`. Unknown YAML keys fail loudly.
5. **Packaged Studio assets are checked in**: Editing `frontend/` alone does not update the served UI until `npm run build --prefix frontend` regenerates `src/prunequest/studio/static/`. Always verify with `scripts/verify_studio_wheel.py` for packaging changes.
6. **Do not commit generated artifacts**: Keep `runs/`, downloaded HF weights, checkpoints, and `frontend/node_modules/` out of commits.
7. **Held-out split isolation**: Calibration, screening, and dev acceptance must never read the held-out `test` split for pruning acceptance decisions.
8. **Optional dependencies are optional**: `lm-eval` (`[eval]`), `fastapi`/`uvicorn`/`sse-starlette` (`[studio]`), `peft` (`[recovery]`), `bitsandbytes`/`optimum` (`[quantization]`). Guard imports and keep unit tests runnable under `.[dev]` only (except `tests/studio` and `test_lm_eval.py`).
9. **Studio job persistence & locks**: Studio stores job state in `runs/.studio-jobs/`. Run directories use OS file locks on `.run.lock.guard` (`RunLock`) while keeping backward compatibility with legacy PID-only `.run.lock` files.
10. **Docs stay scoped to evidence**: Architecture inspection (`ModelInspector`) does not prove pruning or export support. See [compatibility.md](compatibility.md) and [workflows-and-internals.md](workflows-and-internals.md).
