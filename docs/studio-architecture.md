# Studio Architecture

PruneQuest Studio is an optional, local-first web interface (`pip install "prunequest[studio] @ git+https://github.com/kaushikharsh99/PruneQuest.git"` or `pip install -e ".[studio]"` from a checkout) composed of a FastAPI + SSE backend (`src/prunequest/studio/`) and a React + TypeScript + Vite frontend (`frontend/`). Compiled static assets are checked into `src/prunequest/studio/static/` and shipped inside the Python wheel.

## Backend components (`src/prunequest/studio/`)

| Module | Role |
| --- | --- |
| `launcher.py` | Dependency check, free-port discovery (`8765+`), TCP readiness polling, browser launch, optional Uvicorn `--reload` mode (`PRUNEQUEST_STUDIO_RELOAD_STATIC_DIR` / `PRUNEQUEST_STUDIO_RELOAD_ALLOWED_HOSTS`). |
| `server.py` | `create_app(static_dir, allowed_hosts)` registers `SecurityHeadersMiddleware`, mounts `/api/v1/*`, mounts `/assets`, and serves SPA `index.html` fallback (unmatched `/api/*`, `/docs/*`, `/openapi.json/*` return `404`). Serves built-in fallback HTML if static assets are absent. |
| `security/middleware.py` | `SecurityHeadersMiddleware`, `sanitize_sensitive_data()`, and `validate_safe_path()`. |
| `schemas/__init__.py` | Pydantic request/response contracts shared conceptually with `frontend/src/types/index.ts`. |
| `workers/job_manager.py` | `JobManager` singleton and `StudioJob` state container enforcing single-GPU concurrency, background worker threads, cooperative cancellation, JSON persistence, and SSE listener fan-out. |

## API surface (`/api/v1`)

| Method | Endpoint | Module | Notes |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | `routes_system.py` | Liveness check. |
| `GET` | `/api/v1/system` | `routes_system.py` | OS, Python, PyTorch, CUDA, VRAM/RAM, CPU cores. |
| `GET` | `/api/v1/models/popular` | `routes_models.py` | Curated quick-pick Hugging Face models. |
| `GET` | `/api/v1/models/strategy-support` | `routes_models.py` | Supported model families per strategy. |
| `POST` | `/api/v1/models/inspect` | `routes_models.py` | Config-only inspection (supports optional `revision`). |
| `GET` | `/api/v1/benchmarks` | `routes_benchmarks.py` | Registered benchmarks with `available` / `requires_extra`. |
| `POST` | `/api/v1/datasets/inspect` | `routes_benchmarks.py` | Schema, inferred columns, task type, sample preview. |
| `POST` | `/api/v1/datasets/preview` | `routes_benchmarks.py` | Rendered prompt + target examples. |
| `POST` | `/api/v1/datasets/validate` | `routes_benchmarks.py` | Partitioning, scorer, and data-leakage validation. |
| `POST` | `/api/v1/optimization/preflight` | `routes_optimization.py` | Meta-device memory & disk plan (`validate_safe_path` on `output_dir`). |
| `POST` | `/api/v1/optimization/start` | `routes_optimization.py` | Starts background job (`409` if another job is active). |
| `GET` | `/api/v1/optimization/active` | `routes_optimization.py` | Active job snapshot (sanitized `progress` and `error`). |
| `GET` | `/api/v1/runs` | `routes_runs.py` | Merged list from `RunManager` and `JobManager` (`status`, `model`, `sort`, `limit`). |
| `GET` | `/api/v1/runs/compare` | `routes_runs.py` | Side-by-side comparison and compatibility notes. |
| `GET` | `/api/v1/runs/{run_id}` | `routes_runs.py` | Full `RunDetails` merged with live job state if active. |
| `GET` | `/api/v1/runs/{run_id}/report` | `routes_runs.py` | Markdown summary report. |
| `GET` | `/api/v1/runs/{run_id}/artifacts` | `routes_runs.py` | `resolved_config.yaml`, `history.csv`, `pareto_frontier.json`. |
| `DELETE` | `/api/v1/runs/{run_id}` | `routes_runs.py` | Deletes inactive run (blocked while active). |
| `GET` | `/api/v1/runs/{run_id}/frontier` | `routes_runs.py` | Pareto frontier entries with `artifact_available` flags. |
| `POST` | `/api/v1/runs/{run_id}/frontier/export` | `routes_runs.py` | Exports checkpoint restricted to run dir or `runs_root`. |
| `POST` | `/api/v1/runs/{run_id}/cancel` | `routes_runs.py` | Sets cooperative cancellation event (`status="cancelling"`). |
| `POST` | `/api/v1/runs/{run_id}/resume` | `routes_runs.py` | Starts a new job attempt under original `run_id` / `output_dir`. |
| `GET` | `/api/v1/runs/{run_id}/events` | `routes_runs.py` | SSE stream supporting `last_event_id` replay and terminal `end` event. |

## Job lifecycle & restart recovery

- **Single-GPU lock**: `JobManager.start_job()` raises `JobConflictError` (`409`) if `_active_job` has status in `("pending", "running", "cancelling")`.
- **Persistence**: Atomic write-and-replace JSON records under `runs/.studio-jobs/job_<hex>.json`.
- **Restart recovery**: `_restore_jobs()` loads valid job records; terminal records keep their status, while any previously active (`pending`, `running`, `cancelling`) record is marked `interrupted` with error `"Studio restarted before the job finished."`. Resuming is always an explicit user action.
- **SSE delivery**: `StudioJob.add_event()` pushes events onto listener queues with `loop.call_soon_threadsafe(...)` and drops closed event loops safely. Terminal runs emit an `end` SSE event so the browser closes `EventSource` cleanly instead of reconnecting in a loop.

## Security controls (`src/prunequest/studio/security/middleware.py`)

- **Host validation**: Parses and normalizes IPv4, IPv6, and hostnames against `allowed_hosts` (default loopback set `{"127.0.0.1", "localhost", "::1", "0.0.0.0", "testserver"}`); rejects untrusted `Host` headers with `403`.
- **CSRF / Origin check**: Mutating methods (`POST`, `PUT`, `DELETE`, `PATCH`) with an `Origin` header from a non-allowed host return `403`.
- **Response headers**: Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: same-origin`.
- **Secret redaction**: `sanitize_sensitive_data()` masks keys matching secret tokens (`token`, `secret`, `password`, `api_key`, `auth`, `key`) while preserving benign telemetry keys (`max_new_tokens`, `tokens_per_sec`, `key_value_heads`, `tokenizer`, `cache_key`, etc.), and scrubs `hf_<16+ alnum>` strings.
- **Path traversal**: `validate_safe_path(path, base_dir)` resolves symlinks/relative segments and enforces `is_relative_to(base_dir)`.

## Frontend (`frontend/`)

- `src/App.tsx`: Top-level state (`currentTab`, `activeRunId`, `selectedResultRunId`), polls `/system`, `/runs`, and `/optimization/active` every 4 seconds, keys `<RunningPage>` and `<ResultsPage>` by `runId` so switching runs resets component state.
- `src/pages/`: `HomePage.tsx`, `NewOptimizationPage.tsx`, `RunningPage.tsx`, `ResultsPage.tsx`, `LibraryPage.tsx`.
- `src/components/`: `Navbar.tsx`, `DatasetPreview.tsx`, `StatusBadge.tsx`, `RunDeleteAction.tsx`, `ReportMarkdown.tsx` (lazy-loaded), `ErrorBoundary.tsx`.
- `src/services/api.ts`: Typed fetch wrappers against `/api/v1/*`.
- `src/types/index.ts`: TypeScript mirrors of backend schemas — keep aligned whenever editing `schemas/__init__.py` or route payloads.

## Build & packaging

Pinned CI Node version is `22.22.2`. Run from repository root:

```bash
npm ci --prefix frontend
npm run build --prefix frontend
node --test frontend/tests/*.test.mjs
```

`npm run build` runs `tsc && vite build`, emitting the SPA bundle into `src/prunequest/studio/static/`. When releasing or modifying packaging, `.github/workflows/packages.yml` deletes checked-in assets, rebuilds from `frontend/`, builds the wheel, installs it in a clean venv, and runs `scripts/verify_studio_wheel.py --expected-static src/prunequest/studio/static` to verify byte-for-byte parity.
