"""
Runs management and real-time SSE streaming API routes for PruneQuest Studio.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from prunequest.export.frontier import FrontierManager
from prunequest.runs import RunDetails, RunManager, RunSummary
from prunequest.studio.security import validate_safe_path
from prunequest.studio.workers import JobManager, JobConflictError, StudioJob

router = APIRouter(prefix="/api/v1/runs", tags=["runs"])


def _job_run_dir(job: StudioJob) -> Path:
    return Path(job.request_params["output_dir"]).resolve()


def _job_is_resumable(job: StudioJob, run_dir: Path) -> bool:
    return job.status == "interrupted" and (
        bool(job.request_params.get("model_id")) or (run_dir / "resolved_config.yaml").is_file()
    )


def _job_details(job: StudioJob, run_dir: Path) -> RunDetails:
    params = job.request_params
    result = job.result or {}
    original = result.get("original_params", 0)
    pruned = result.get("params_pruned", 0)
    return RunDetails(
        run_id=job.run_id,
        schema_version=1,
        model_id=params.get("model_id", "unknown"),
        strategy=result.get("strategy_used", params.get("strategy", "auto")),
        benchmark=params.get("benchmark", "gsm8k"),
        preset=params.get("preset", "balanced"),
        device=params.get("device", "auto"),
        status=job.status,
        resumable=False,
        retention_target_pct=float(params.get("retain", 0.99)) * 100,
        original_parameters=original,
        final_parameters=result.get("final_params", original),
        parameters_pruned=pruned,
        compression_pct=round(pruned / original * 100, 2) if original else 0.0,
        baseline_accuracy=result.get("baseline_accuracy", 0.0),
        final_accuracy=result.get("final_accuracy", 0.0),
        accuracy_retention_pct=result.get("accuracy_retention", 0.0) * 100,
        best_checkpoint=result.get("best_checkpoint"),
        reload_verified=result.get("reload_verified", False),
        elapsed_time_sec=result.get("elapsed_time_sec", 0.0),
        created_at=job.created_at,
        run_dir=str(run_dir),
        reports_dir=str(run_dir / "reports"),
    )


def _resolve_run(mgr: JobManager, run_id: str) -> tuple[Optional[Path], Optional[StudioJob]]:
    direct_job = mgr.get_job(run_id)
    if direct_job and direct_job.job_id == run_id:
        return _job_run_dir(direct_job), direct_job

    # A Studio job ID and the optimizer's artifact ID can differ.
    for job in sorted(mgr.list_jobs(), key=lambda item: item.created_at, reverse=True):
        run_dir = _job_run_dir(job)
        if job is direct_job:
            return run_dir, job
        summary = RunManager._parse_run_summary(str(run_dir))
        if summary and run_id in (summary.run_id, run_dir.name):
            return run_dir, job

    # Only resolve request IDs through the run catalog or a direct child
    # of the configured root. Known jobs may have a custom output path.
    root = Path(mgr.runs_root).resolve()
    if run_id and run_id not in (".", "..", ".studio-jobs") and "/" not in run_id and "\\" not in run_id:
        candidate = (root / run_id).resolve()
        if candidate.parent == root and candidate.is_dir():
            return candidate, None
    for summary in RunManager.list_runs(runs_root=str(root)):
        candidate = Path(summary.run_dir).resolve()
        if summary.run_id == run_id and candidate.parent == root:
            return candidate, None
    return None, None


@router.get("")
def list_runs(
    status: Optional[str] = None,
    model: Optional[str] = None,
    sort: str = "newest",
    limit: Optional[int] = None,
):
    """Lists previous and active runs with filtering and sorting."""
    mgr = JobManager()
    root = Path(mgr.runs_root).resolve()
    by_dir = {}
    for summary in RunManager.list_runs(runs_root=str(root), sort=""):
        run_dir = Path(summary.run_dir).resolve()
        if run_dir.parent == root:
            by_dir[run_dir] = summary

    jobs_by_dir = {
        _job_run_dir(job): job
        for job in sorted(mgr.list_jobs(), key=lambda item: item.created_at)
    }
    for run_dir, job in jobs_by_dir.items():
        summary = by_dir.get(run_dir) or RunManager._parse_run_summary(str(run_dir))
        if summary is None:
            details = _job_details(job, run_dir)
            summary = RunSummary(
                run_id=details.run_id,
                model_id=details.model_id,
                strategy=details.strategy,
                benchmark=details.benchmark,
                status=details.status,
                compression_pct=details.compression_pct,
                accuracy_retention_pct=details.accuracy_retention_pct,
                best_checkpoint=details.best_checkpoint,
                created_at=details.created_at,
                resumable=details.resumable,
                run_dir=details.run_dir,
                retention_target_pct=details.retention_target_pct,
            )
        summary.status = job.status
        summary.resumable = _job_is_resumable(job, run_dir)
        by_dir[run_dir] = summary

    runs = RunManager.select_runs(
        list(by_dir.values()), status=status, model=model, sort=sort, limit=limit
    )
    return [r.to_dict() for r in runs]


@router.get("/compare")
def compare_runs(run_a: str = Query(...), run_b: str = Query(...)):
    """Compares metrics, compression, and retention between two runs."""
    mgr = JobManager()
    try:
        path_a, job_a = _resolve_run(mgr, run_a)
        path_b, job_b = _resolve_run(mgr, run_b)
        if path_a is None or path_b is None:
            raise FileNotFoundError("Could not locate both run directories.")
        comp = RunManager.compare_runs(str(path_a), str(path_b))
        for run, job in ((comp.run_a, job_a), (comp.run_b, job_b)):
            if job:
                run.status = job.status
        return comp.to_dict()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{run_id}")
def get_run(run_id: str):
    """Returns detailed metrics, manifest metadata, and execution history for a run."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if job and not RunManager._parse_run_summary(str(run_dir)):
        details = _job_details(job, run_dir)
    else:
        try:
            details = RunManager.get_run(str(run_dir))
        except (OSError, TypeError, ValueError) as e:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found: {e}")
    data = details.to_dict()
    if job:
        with job._lock:
            data.update(
                status=job.status,
                resumable=_job_is_resumable(job, run_dir),
                progress=dict(job.progress),
                error=job.error,
            )
    return data


@router.get("/{run_id}/report")
def get_run_report(run_id: str):
    """Retrieves generated Markdown summary report if present."""
    try:
        run_dir, _ = _resolve_run(JobManager(), run_id)
        if run_dir is None:
            raise FileNotFoundError(f"Could not locate run directory for: '{run_id}'")
        summary_path = run_dir / "reports" / "summary.md"
        if not summary_path.is_file():
            raise HTTPException(status_code=404, detail="Summary report not found for this run.")
        content = summary_path.read_text(encoding="utf-8")
        return {"run_id": run_id, "summary_markdown": content}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{run_id}/artifacts")
def get_run_artifacts(run_id: str):
    """Retrieves inspectable run artifacts (resolved_config.yaml, history.csv, pareto_frontier.json)."""
    run_dir, _ = _resolve_run(JobManager(), run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    def _read_optional(rel_paths: list[str]) -> Optional[str]:
        for rel in rel_paths:
            candidate = run_dir / rel
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8")
        return None

    return {
        "run_id": run_id,
        "resolved_config_yaml": _read_optional(["resolved_config.yaml"]),
        "history_csv": _read_optional(["history.csv", "iterations_summary.csv", "reports/history.csv"]),
        "pareto_frontier_json": _read_optional(["pareto_frontier.json", "reports/pareto_frontier.json"]),
    }


@router.delete("/{run_id}")
def delete_run(run_id: str):
    """Deletes a completed/failed/interrupted run directory from disk."""
    import shutil

    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if job is not None and job.status in ("queued", "running", "cancelling"):
        raise HTTPException(status_code=409, detail=f"Cannot delete active run '{run_id}' (status={job.status}).")
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    shutil.rmtree(run_dir)
    return {"status": "deleted", "run_id": run_id}


class FrontierExportRequest(BaseModel):
    iteration_id: str
    output_dir: Optional[str] = None
    validate_checkpoint: bool = True


@router.get("/{run_id}/frontier")
def get_run_frontier(run_id: str):
    """Lists Pareto frontier checkpoints and their artifact availability (#81)."""
    run_dir, _ = _resolve_run(JobManager(), run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"run_id": run_id, "frontier": FrontierManager.list_frontier(str(run_dir))}


@router.post("/{run_id}/frontier/export")
def export_run_frontier(run_id: str, req: FrontierExportRequest):
    """Exports a chosen checkpoint from the Pareto frontier after verification (#81)."""
    mgr = JobManager()
    run_dir, _ = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    target_dir = req.output_dir or str(run_dir / "exports" / req.iteration_id)

    def _check_path(path: str) -> str:
        # A Studio job can have a custom output path, so its run may be outside runs_root.
        try:
            return validate_safe_path(path, str(run_dir))
        except ValueError:
            return validate_safe_path(path, mgr.runs_root)

    try:
        return FrontierManager.export_frontier_checkpoint(
            str(run_dir),
            iteration_id=req.iteration_id,
            output_dir=target_dir,
            validate=req.validate_checkpoint,
            check_path=_check_path,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{run_id}/cancel")
def cancel_run(run_id: str):
    """Requests safe cancellation of an active optimization run."""
    mgr = JobManager()
    _, job = _resolve_run(mgr, run_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No active job found for '{run_id}'.")
    if mgr.cancel_job(job.job_id):
        return {"status": "cancelling", "run_id": run_id, "message": "Cancellation requested."}
    with job._lock:
        if job.status == "cancelling":
            return {"status": "cancelling", "run_id": run_id, "message": "Cancellation already requested."}
    raise HTTPException(status_code=404, detail=f"No active job found for '{run_id}'.")


@router.post("/{run_id}/resume")
def resume_run(run_id: str):
    """Safely resumes an interrupted run from its last valid checkpoint."""
    mgr = JobManager()
    try:
        run_dir, previous_job = _resolve_run(mgr, run_id)
        if run_dir is None or (previous_job is None and not run_dir.is_dir()):
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        details = RunManager.get_run(str(run_dir)) if run_dir.is_dir() else None
        status = previous_job.status if previous_job else details.status
        if status != "interrupted":
            raise HTTPException(status_code=409, detail=f"Only interrupted runs can be resumed (status: {status}).")

        cfg_path = run_dir / "resolved_config.yaml"
        params = dict(previous_job.request_params) if previous_job else {}
        if not cfg_path.is_file() and not params.get("model_id"):
            raise HTTPException(
                status_code=409,
                detail="Cannot resume this run without resolved_config.yaml or its saved Studio request.",
            )

        metadata = details.metadata if details else {}
        if details and not params:
            params = {
                "model_id": details.model_id,
                "benchmark": details.benchmark,
                "retain": details.retention_target_pct / 100.0,
                "preset": details.preset,
                "strategy": details.strategy,
                "device": details.device,
            }
            dataset = metadata.get("dataset")
            if isinstance(dataset, dict) and dataset.get("source"):
                params["dataset"] = dataset["source"]

        for key in ("strategy", "device", "preset"):
            if metadata.get(key):
                params[key] = metadata[key]
        if metadata.get("retention_target") is not None:
            params["retain"] = metadata["retention_target"]

        summary = RunManager._parse_run_summary(str(run_dir))
        canonical_id = previous_job.run_id if previous_job else details.run_id
        if summary:
            canonical_id = summary.run_id
        params.update(output_dir=str(run_dir), config=str(cfg_path) if cfg_path.is_file() else None)
        job = mgr.start_job(params, resume_run_id=canonical_id)
        return {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "status": job.status,
            "message": f"Successfully resumed run '{run_id}'.",
        }
    except JobConflictError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{run_id}/events")
async def stream_events(
    run_id: str,
    request: Request,
    last_event_id: Optional[int] = Query(None),
):
    """
    Server-Sent Events (SSE) streaming endpoint.
    Streams real-time events and replays missed events based on Last-Event-ID.
    """
    mgr = JobManager()
    run_dir, active_job = _resolve_run(mgr, run_id)
    if run_dir is None and active_job is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    # Resolve starting event ID
    header_last_id = request.headers.get("last-event-id")
    if header_last_id and header_last_id.isdigit():
        start_id = int(header_last_id)
    elif last_event_id is not None:
        start_id = last_event_id
    else:
        start_id = 0

    async def event_generator():
        q: Optional[asyncio.Queue] = None
        if active_job and active_job.status in ("pending", "running", "cancelling"):
            q = asyncio.Queue()
            active_job.add_listener(q)

        try:
            # 1. Replay historical events AFTER subscribing so no live event is missed
            historical_events = []
            if run_dir is not None and (not active_job or active_job.recovered):
                try:
                    historical_events = RunManager.get_run_logs(str(run_dir))
                except OSError:
                    pass
            if not historical_events and active_job:
                with active_job._lock:
                    historical_events = list(active_job.events)

            event_counter = 0
            seen_sequences: set[int] = set()
            for ev in historical_events:
                event_counter += 1
                if getattr(ev, "sequence", None) is not None:
                    seen_sequences.add(ev.sequence)
                if event_counter > start_id:
                    data_str = json.dumps(ev.to_dict())
                    yield f"id: {event_counter}\nevent: message\ndata: {data_str}\n\n"

            # 2. Drain & stream live events, deduplicating anything already replayed
            if q is not None and active_job is not None:
                while active_job.status in ("pending", "running", "cancelling") or not q.empty():
                    if await request.is_disconnected():
                        break

                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=2.0)
                        seq = getattr(ev, "sequence", None)
                        if seq is not None and seq in seen_sequences:
                            continue
                        if seq is not None:
                            seen_sequences.add(seq)
                        event_counter += 1
                        data_str = json.dumps(ev.to_dict())
                        yield f"id: {event_counter}\nevent: message\ndata: {data_str}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"

            # 3. Final completion event
            yield f"id: {event_counter + 1}\nevent: end\ndata: {{\"status\": \"stream_ended\"}}\n\n"
        finally:
            if q is not None and active_job is not None:
                active_job.remove_listener(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
