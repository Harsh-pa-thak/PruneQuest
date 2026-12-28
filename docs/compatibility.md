# Model Compatibility

Compatibility depends on the operation. Successful configuration inspection does not establish that weights load, evaluation works, structural surgery is correct, or exported checkpoints reload. Treat each capability independently and confirm it against the current adapters and tests.

## Adapter inventory

The source currently contains adapters for Qwen2, Qwen3 dense, Llama, Mistral, Gemma, and Phi under `src/prunequest/models/`. FLAP reuses that registry through a compatibility shim and has its own MLP architecture inspector in `flap/models/discovery.py`.

| Family | Adapter present | Guidance |
| --- | --- | --- |
| Qwen2 | Yes | Check adapter, pruning, FLAP, and integration tests for the exact model/version and operation. |
| Qwen3 dense (`qwen3`) | Yes — Level 2 Experimental | CPU synthetic tests cover physical layer pruning, temporary ablation, uniform SwiGLU MLP slicing, rollback, cached decoding, and local checkpoint save/reload. Requires Transformers ≥ 4.51.0. |
| Qwen3-MoE (`qwen3_moe`) | Evaluation-only discovery | Rejected by the pruning registry, strategy resolver, and FLAP architecture inspector. No expert pruning support. |
| Llama | Yes | Check adapter and tests; model repository access may require authentication/acceptance. |
| Mistral | Yes | Check adapter and tests for the target configuration. |
| Gemma | Yes | Treat less-covered configurations as experimental until verified. |
| Phi | Yes | Projection layouts vary; inspect adapter support before attempting width slicing. |
| Other families | Discovery may classify some architectures | Classification is not a promise of pruning support. |

Avoid static “verified” labels unless the evidence names the tested versions, operations, and validation path. Tests in `tests/integration/` may require real model weights; unit tests generally use synthetic fixtures.

Qwen3 tests in `tests/unit/test_qwen3.py` run on native Transformers 4.51.0 and
4.57.6 with tiny randomly initialized CPU models and no downloaded weights.
Transformers 4.51 uses a full/sliding boundary (`max_window_layers`); 4.57.6 uses
per-layer `layer_types` and cached `has_sliding_layers` state. Native mixed-mask
tests run on 4.57.6; 4.51 tests cover its own boundary representation without
injecting newer fields. These tests do not establish real-checkpoint, GPU, or
Level 3 support. Hybrid Qwen3 variants and attention-head pruning remain outside
the supported scope. JIPO rejects attention-head pruning for Qwen3, and FLAP/JIPO
reject `compensation: bias` before tensor mutation because Qwen3 cannot reload
added MLP biases. Use uniform allocation and `compensation: none`.

## Hardware and dependencies

`pyproject.toml` defines Python 3.10+ and core dependencies. PyTorch installation should be selected for the user's platform and accelerator; CUDA availability and usable memory depend on the installed PyTorch build and hardware. No single GPU size guarantees that a model or workflow will fit. Model weights, activations, sequence length, batch size, and candidate lifecycle all affect memory use.

Use `prunequest doctor`, inspect the workflow's options, and start with a small diagnostic budget. Keep adequate disk space for model caches and checkpoints. CPU execution may be possible for some tasks but can be slow or memory intensive.
