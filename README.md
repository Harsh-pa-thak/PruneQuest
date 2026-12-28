<p align="center">
  <img src="docs/assets/banner.png" alt="PruneQuest Banner" width="100%">
</p>

<h1 align="center">
  <img src="docs/assets/logo.svg" alt="PruneQuest Logo" width="38" height="38" align="absmiddle">
  PruneQuest
</h1>

<p align="center">
  <strong>Benchmark-driven structural pruning for LLMs — physically deletes layers and channels while enforcing accuracy retention constraints.</strong>
</p>

<p align="center">
  <a href="https://github.com/kaushikharsh99/PruneQuest/actions/workflows/tests.yml?query=branch%3Amain"><img src="https://github.com/kaushikharsh99/PruneQuest/actions/workflows/tests.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch 2.0+"></a>
  <a href="https://github.com/EleutherAI/lm-evaluation-harness"><img src="https://img.shields.io/badge/LM--Eval-14k+_Tasks-green.svg" alt="LM-Eval 14k+ Tasks"></a>
  <a href="https://colab.research.google.com/github/kaushikharsh99/PruneQuest/blob/main/notebooks/quickstart_prunequest.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

```bash
# Not published on PyPI yet — install directly from GitHub
pip install "prunequest[studio] @ git+https://github.com/kaushikharsh99/PruneQuest.git"

# Launch the local web UI at http://127.0.0.1:8765
prunequest studio

# Or compress a model in one command
prunequest optimize Qwen/Qwen2.5-0.5B-Instruct --benchmark gsm8k --retain 0.99
```

> [!NOTE]
> Available operations vary by model family and workflow. Treat the source code, tests, and [docs/compatibility.md](docs/compatibility.md) as authoritative; inspection support does not guarantee pruning or export support.

## Why PruneQuest

Instead of masking weights in place, PruneQuest **physically removes transformer blocks and SwiGLU MLP channels**, validates candidates on a development split, rolls back any candidate that violates your retention threshold, and exports standalone Hugging Face `safetensors` checkpoints checked by subprocess reload.

| Capability | Details |
| :--- | :--- |
| Physical structural surgery | Deletes layers from `torch.nn.ModuleList` and slices projection tensors so parameter count, VRAM, and disk size drop |
| Multiple pruning strategies | Block Influence depth pruning (`block`), FLAP MLP width pruning (`flap`), and Joint Incremental Pruning / JIPO (`full-sweep`) |
| Retention constraints | Two-phase screening plus dev-split acceptance with directional `MetricSpec` and multi-benchmark `ConstraintSuite` rollback |
| Zero-YAML dataset onboarding | Inspect, preview, and validate local `.json`, `.jsonl`, `.csv`, `.parquet`, `.yaml`, or Hugging Face datasets |
| Optional evaluation & recovery | Native `gsm8k`, optional `lm-eval` (`[eval]`), LoRA/KL recovery (`[recovery]`), and `bnb`/`gptq`/`awq`/`gguf` export (`[quantization]`) |
| Local-first Studio UI | FastAPI + React dashboard with loopback binding, Host/Origin CSRF guards, SSE live progress, and side-by-side run comparison |
| Reproducible run artifacts | Schema v2 run directories (`manifest.json`, `results.json`, `events.jsonl`, `resolved_config.yaml`, `experiments.db`, `reports/`) |

## PruneQuest Studio

Run `prunequest studio` (or `prunequest studio --port 9000 --no-browser`) for a local browser dashboard bound to `127.0.0.1`. Closing the tab never stops an active run, and restarting Studio marks in-flight jobs `interrupted` so you can resume explicitly.

<p align="center">
  <img src="docs/assets/studio-dashboard.png" alt="PruneQuest Studio Dashboard" width="100%">
</p>

<p align="center">
  <sub>PruneQuest Studio running locally — hardware status, compression KPIs, and recent experiments from the verified <code>Qwen/Qwen2.5-Math-1.5B-Instruct</code> JIPO sweep (512-sample GSM8K dev split).</sub>
</p>

## Installation

> [!IMPORTANT]
> `prunequest` is not published on PyPI yet (`pip install prunequest` will fail). Install directly from GitHub or from a local checkout.

**From GitHub (no clone required):**

```bash
pip install "prunequest[studio] @ git+https://github.com/kaushikharsh99/PruneQuest.git"
```

**Or use the Studio bootstrap script (isolated venv in `~/.prunequest/studio-env`):**

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/kaushikharsh99/PruneQuest/main/scripts/install_studio.sh | bash
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/kaushikharsh99/PruneQuest/main/scripts/install_studio.ps1 | iex
```

**From a local checkout:**

```bash
git clone https://github.com/kaushikharsh99/PruneQuest.git
cd PruneQuest

# Core CLI and Python library
pip install -e .

# Optional extras (pick only what you need)
pip install -e ".[studio]"        # FastAPI + Uvicorn + SSE web dashboard
pip install -e ".[eval]"          # EleutherAI lm-eval harness tasks
pip install -e ".[recovery]"      # PEFT LoRA post-pruning recovery
pip install -e ".[quantization]"  # bitsandbytes + optimum export
pip install -e ".[dev]"           # pytest, pytest-cov, ruff
```

Requires **Python 3.10+**.

## Compact Usage

### CLI

```bash
# Environment and model checks (no full weight download for inspect / dry-run)
prunequest doctor
prunequest inspect --model Qwen/Qwen2.5-0.5B-Instruct
prunequest optimize Qwen/Qwen2.5-0.5B-Instruct --dry-run

# Unified one-command optimization (presets: quick | balanced | thorough)
prunequest optimize meta-llama/Llama-3.2-1B-Instruct --benchmark gsm8k --retain 0.98 --preset balanced
prunequest optimize Qwen/Qwen2.5-0.5B-Instruct --dataset ./data/eval.jsonl --retain 0.98 --json-events

# Resume, inspect, compare, and report on runs
prunequest resume runs/<run_id>
prunequest runs list --sort newest
prunequest runs compare <run_a> <run_b>
prunequest runs logs <run_id> --phase validation
prunequest report runs/<run_id>

# Benchmarks and custom datasets
prunequest benchmarks list --limit 20
prunequest benchmarks search math
prunequest datasets inspect ./data/eval.jsonl
prunequest datasets preview ./data/eval.jsonl --limit 3
prunequest datasets validate ./data/eval.jsonl

# Direct algorithm workflows (see configs/ for YAML schemas)
prunequest full-sweep --config configs/full_sweep.yaml
prunequest flap profile --config configs/qwen_math_flap.yaml
prunequest flap optimize --config configs/qwen_math_flap.yaml --batch-size 32
prunequest block run --model Qwen/Qwen2.5-Math-1.5B-Instruct --benchmark gsm8k --retain 0.99 --max-iterations 3
```

### Recover an existing pruned checkpoint

Run recovery independently of pruning search. LoRA requires the existing recovery extra:

```bash
pip install "prunequest[recovery] @ git+https://github.com/kaushikharsh99/PruneQuest.git"
prunequest recover --checkpoint ./pruned --output ./recovered \
  --benchmark gsm8k --method lora --steps 20 --lr 0.0002 --lora-r 8 --lora-alpha 16

# Teacher logit distillation, using a separate training dataset
prunequest recover --checkpoint ./pruned --output ./distilled \
  --dataset ./training.jsonl --method distillation --teacher original/model \
  --distill-temperature 2.0 --steps 20 --device cpu
```

`--output` is the final Hugging Face checkpoint directory and must be new or empty.
It contains model weights, tokenizer files, `provenance.json`, and `prunequest_metadata.json`.
Recovery rejects training prompts that match held-out prompts in a supplied native
benchmark, even when retention evaluation is off.
Use `--eval-retention --benchmark gsm8k` to evaluate after recovery. Retention is
reported only when the checkpoint provenance or its associated pruning run provides
a comparable saved baseline and evaluation configuration; otherwise the benchmark
score and reason for unavailable retention are recorded. See the
[recovery quickstart](docs/quickstart.md#standalone-recovery)
for data selection and distillation behavior. Standalone `recover` also supports
`--method dpo` for ranked pairs and `--method grpo` for group-relative updates.
Both use student completions scored by a native answer verifier.
See [preference recovery](docs/quickstart.md#preference-recovery) for the reference
model, generation budget and memory requirements.

### Python API

```python
from prunequest import optimize

result = optimize(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    benchmark="gsm8k",
    retain=0.99,
    preset="balanced",
    on_progress=lambda ev: print(f"[{ev.phase}] {ev.event_type}"),
)
print(result.status, result.params_pruned, f"{result.accuracy_retention * 100:.2f}%", result.best_checkpoint)
```

For the object-oriented `PruneQuest` controller, see [examples/python-api.py](examples/python-api.py). For declarative YAML benchmarks, see [examples/qwen-gsm8k.yaml](examples/qwen-gsm8k.yaml) and validate with `prunequest benchmarks validate --spec benchmark.yaml`.

### Output Layout (Schema v2)

```text
runs/<run_id>/
├── best/                  # Standalone HF safetensors checkpoint
├── manifest.json          # Schema v2 provenance, status, and metrics
├── results.json           # Machine-readable metrics summary
├── resolved_config.yaml   # Fully resolved configuration snapshot
├── events.jsonl           # Structured event log (CLI + Studio SSE replay)
├── experiments.db         # SQLite trial history
├── pareto_frontier.json   # Accepted non-dominated checkpoints
└── reports/               # summary.md, detailed_report.md, history.csv, plots/
```

## Architecture

```mermaid
flowchart LR
    Entry["CLI / Python API / Studio"] --> Orch["UnifiedOptimizer<br/>(StrategyResolver + Preflight)"]
    Orch -->|"joint"| JIPO["JIPO<br/>(sweep/)"]
    Orch -->|"flap"| FLAP["FLAP<br/>(flap/)"]
    Orch -->|"block"| Block["SearchController<br/>(core/ + pruning/)"]
    JIPO & FLAP & Block --> Eval["ConstraintSuite<br/>(benchmarks/ + datasets/)"]
    Eval -->|"accept"| Export["CheckpointExporter<br/>+ SubprocessValidator"]
    Eval -->|"reject"| Rollback["Rollback / Step-back"]
    Export --> Store["RunManager + EventLogger<br/>+ UnifiedReportGenerator"]
```

## Model Support & Empirical Results

| Family | Adapter Location | Core Block | FLAP / JIPO | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Qwen 2 / 2.5 | `models/qwen2.py` | Verified | Verified | Also tested on 6 GB VRAM RTX 3050 |
| Qwen 3 dense (`qwen3`) | `models/qwen3.py` | Level 2 Experimental | Level 2 Experimental | CPU synthetic depth/MLP pruning, cached decoding, rollback, and checkpoint reload; Transformers ≥ 4.51.0 |
| Llama 2 / 3 / 3.1 / 3.2 | `models/llama.py` | Verified | Verified | Repo access may require HF auth |
| Mistral / Zephyr | `models/mistral.py` | Verified | Verified | Standard dense decoder |
| Gemma / Gemma-2 | `models/gemma.py` | Experimental | — | Norm sync experimental |
| Phi-2 / Phi-3 / 3.5 | `models/phi.py` | Experimental | — | Partial rotary / fused projections |
| MoE / Multimodal / Quantized | Discovery only | Rejected | Rejected | Pre-flight rejects structural pruning |

Qwen3 support covers dense decoder models only. Qwen3-MoE remains evaluation-only
and is rejected for pruning; hybrid variants and attention-head pruning are outside
this support claim. Use uniform MLP allocation and `compensation: none`: native
Qwen3 checkpoints cannot reload added MLP biases. Real-checkpoint and GPU validation
have not established Level 3 support.

Empirical **JIPO sweep** on `Qwen/Qwen2.5-Math-1.5B-Instruct` (RTX 3050 Laptop 6 GB VRAM, 512-sample GSM8K dev split, ≥ 95.0% retention constraint):

| Checkpoint | Active Layers | Intermediate Size | Parameters | Compression | GSM8K Accuracy | Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 28 | 8,960 | 1,543.71M | 0.00% | 94.14% (482/512) | 100.00% |
| `flap_only_iter_1` | 28 | 8,512 | 1,485.91M | -3.74% | 93.95% (481/512) | 99.79% |
| `flap_only_iter_2` | 28 | 8,064 | 1,428.11M | -7.49% | 94.92% (486/512) | 100.83% |
| `flap_only_iter_3` | 28 | 7,616 | 1,370.31M | -11.23% | 93.16% (477/512) | 98.96% |
| `flap_only_iter_4` | 28 | 7,168 | 1,312.50M | -14.98% | 92.77% (475/512) | 98.55% |
| **`flap_only_iter_5` (Best)** | **28** | **6,720** | **1,254.70M** | **-18.72%** | **90.43% (463/512)** | **96.06%** |

## Documentation & Markdown Index

Every Markdown document in this repository is indexed below:

| File | Audience | Summary |
| :--- | :--- | :--- |
| [docs/index.md](docs/index.md) | Everyone | Documentation landing page and task router |
| [docs/quickstart.md](docs/quickstart.md) | Users | Install, diagnostics, first run, custom datasets, and `lm-eval` in Studio |
| [docs/compatibility.md](docs/compatibility.md) | Users & Contributors | Model adapter inventory, capability scopes, and hardware notes |
| [docs/benchmarks.md](docs/benchmarks.md) | Users & Contributors | Split integrity, `lm-eval` calibration separation, and `BenchmarkSpec` |
| [docs/pruning.md](docs/pruning.md) | Users & Contributors | Layer, FLAP, and JIPO pruning paths and correctness constraints |
| [docs/architecture.md](docs/architecture.md) | Contributors & Agents | High-level package boundaries, persistence, and preflight estimation |
| [docs/extending.md](docs/extending.md) | Contributors | Extension contracts for models, benchmarks, strategies, and Studio |
| [AGENTS.md](AGENTS.md) | AI Agents | Working rules, setup commands, change constraints, and handoff checklist |
| [docs/agent-codebase-map.md](docs/agent-codebase-map.md) | AI Agents & Devs | Full module map, CLI/alias table, invariants, and common gotchas |
| [docs/workflows-and-internals.md](docs/workflows-and-internals.md) | AI Agents & Devs | Execution traces for Block, FLAP, JIPO, datasets, recovery, quantization, and runs |
| [docs/studio-architecture.md](docs/studio-architecture.md) | AI Agents & Devs | Studio REST/SSE API table, job recovery, security middleware, frontend, and wheel build |
| [docs/testing-and-ci.md](docs/testing-and-ci.md) | AI Agents & Devs | Test suites, Ruff config, offline fixture rules, and GitHub Actions matrix |
| [docs/releasing.md](docs/releasing.md) | Maintainers | GitHub Releases and PyPI Trusted Publishing workflow |
| [docs/migration-v0.2.md](docs/migration-v0.2.md) | Maintainers | Historical v0.2 evolution notes (not current specification) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contributors | Dev setup, Studio build, release wheel verification, and PR guidelines |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Community | Participation and conduct guidelines |
| [SECURITY.md](SECURITY.md) | Security | Vulnerability disclosure process and local Studio security scope |
| [CHANGELOG.md](CHANGELOG.md) | Users & Maintainers | Release history and unreleased changes |
| [.github/pull_request_template.md](.github/pull_request_template.md) | Contributors | Pull request checklist template |
| [.github/ISSUE_TEMPLATE/bug_report.md](.github/ISSUE_TEMPLATE/bug_report.md) | Users | Bug report issue template |
| [.github/ISSUE_TEMPLATE/feature_request.md](.github/ISSUE_TEMPLATE/feature_request.md) | Users | Feature request issue template |

---

<p align="center">
  Maintained by <a href="https://github.com/kaushikharsh99">@kaushikharsh99</a> · <a href="CONTRIBUTING.md">Contributing</a> · <a href="SECURITY.md">Security</a> · <a href="LICENSE">Apache-2.0 License</a>
</p>
