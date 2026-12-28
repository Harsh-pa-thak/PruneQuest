# Testing and CI Guide

Use the smallest suite relevant to your change while iterating, then match the CI job(s) covering the subsystems you touched.

## Pytest & Ruff configuration (`pyproject.toml`)

- `pythonpath = ["src"]` and `testpaths = ["tests"]` are configured automatically.
- **Worktree caveat**: If your environment has an editable install pointing at a different checkout, invoke `PYTHONPATH=src pytest ...` so imports resolve to the current worktree.
- Marker `real_model`: reserved for tests that require real LLM weights and substantial CPU/GPU memory. Do **not** run those casually in CI or offline verification.
- Ruff settings: `line-length = 120`, `target-version = "py310"`, `select = ["E", "F", "W"]`, `ignore = ["E501"]`.

## Test suite map

| Directory / file | Extra needed | Covers |
| --- | --- | --- |
| `tests/unit/` | `.[dev]` | Models, pruning, core search controller, datasets, specs, constraints, caching, recovery, quantization, reporting, run management. (`test_lm_eval.py` needs `[eval]`.) |
| `tests/flap/` | `.[dev]` | FLAP metrics, allocation, compensation, channel slicing, config, tracker, export. |
| `tests/sweep/` | `.[dev]` | JIPO config, state manager, candidate tracking, joint optimizer, attention pruning. |
| `tests/studio/` | `.[dev,studio]` | API routes, security middleware, job manager, SSE replay, resume, launcher URL/reload, frontier export path guards. |
| `tests/integration/test_cli.py` | `.[dev]` | CLI command integration tests. |
| `tests/integration/test_packaging.py` | Built wheel + `[studio]` | Installed-wheel Studio asset serving verification. |
| `frontend/tests/*.test.mjs` | Node `22.22.2` + `frontend/node_modules` | Component/behavior tests (`node --test tests/*.test.mjs` from `frontend/`). |

## GitHub Actions workflows

### 1. `.github/workflows/tests.yml` (`Tests & Linting`)

Runs on pushes and PRs to `main`:

| Job | Python | Command |
| --- | --- | --- |
| `lint` | 3.11 | `ruff check .` |
| `core-tests` | 3.10, 3.11, 3.12 | `pytest tests/unit` (minimal `.[dev]`, no `lm-eval`) |
| `qwen3-tests` | 3.11 | Offline `tests/unit/test_qwen3.py` with CPU PyTorch 2.6.0 and native Transformers 4.51.0 and 4.57.6 |
| `recovery-tests` | 3.11 | Offline CPU recovery tests with `.[dev,recovery]`, including LoRA merge and reload |
| `eval-tests` | 3.11 | `pytest tests/unit/test_lm_eval.py` (with `.[dev,eval]`) |
| `flap-tests` | 3.11 | `pytest tests/flap` |
| `sweep-tests` | 3.11 | `pytest tests/sweep` |
| `cli-integration-tests` | 3.11 | `pytest tests/integration/test_cli.py` |
| `studio-tests` | 3.11 | `pytest tests/studio` (with `.[dev,studio]`) |

### 2. `.github/workflows/packages.yml` (`Studio packaging`)

Runs on pushes/PRs to `main` and `v*` tags:

1. `studio-frontend` (Node `22.22.2`): `npm ci && npm run build` inside `frontend/`, uploads `src/prunequest/studio/static/` artifact.
2. `packaging-tests` (Python 3.10, 3.11, 3.12): strips checked-in static files, replaces them with the build artifact, runs `python -m build`, installs the wheel + CPU `torch` + `[studio]` + `httpx` + `pytest` in a clean venv, verifies `prunequest --help`, `flap --help`, `scripts/verify_studio_wheel.py`, and `pytest tests/integration/test_packaging.py`.
3. On `v*` tags (Python 3.11), uploads `prunequest-distributions` (`dist/*.whl`, `dist/*.tar.gz`).

## Local verification commands

```bash
# Lint + core offline suites
ruff check .
pytest tests/unit tests/flap tests/sweep tests/integration/test_cli.py -q

# Studio backend + frontend build/tests
pytest tests/studio -q
npm ci --prefix frontend
npm run build --prefix frontend
node --test frontend/tests/*.test.mjs
```

For full wheel verification commands, see [CONTRIBUTING.md](../CONTRIBUTING.md#preparing-a-release).

## Guidelines for writing new tests

- Keep unit tests deterministic, CPU-only, and offline (no Hugging Face Hub downloads or network calls).
- Use tiny synthetic `nn.Module` fixtures or mocked `AutoConfig`/`load_dataset` hooks rather than pretrained checkpoints.
- Guard optional dependencies (`lm-eval`, `peft`, `bitsandbytes`) cleanly or put tests requiring them in the matching optional-dependency job.
- When changing Studio API payloads, update both `tests/studio/` and `frontend/src/types/index.ts`.
