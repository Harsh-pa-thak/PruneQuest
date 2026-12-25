"""
Durable local job manager for PruneQuest Studio.
Handles single-GPU concurrency, background thread execution,
safe cancellation, event replay for SSE, and job status tracking.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
from typing import Dict, Any, List, Optional
import uuid

from prunequest.events.models import OptimizationEvent, EventCategory, EventPhase
from prunequest.orchestrator.config_builder import AutoConfigBuilder
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.orchestrator.presets import OptimizationPreset
from prunequest.orchestrator.strategy import PruningStrategy
from prunequest.runs import RunManager


logger = logging.getLogger(__name__)
ACTIVE_STATUSES = ("pending", "running", "cancelling")
TERMINAL_STATUSES = ("completed", "failed", "interrupted")


class JobConflictError(Exception):
    """Raised when attempting to start a new job while another job is active on the GPU."""
    pass


@dataclass
class StudioJob:
    job_id: str
    run_id: str
    status: str  # pending, running, cancelling, completed, failed, interrupted
    request_params: Dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    events: List[OptimizationEvent] = field(default_factory=list)
    progress: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    recovered: bool = field(default=False, init=False)

    def __post_init__(self):
        self._cancel_event = threading.Event()
        self._listeners: List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        self._lock = threading.Lock()

    def cancel(self) -> bool:
        with self._lock:
            if self.status not in ACTIVE_STATUSES:
                return False
            self._cancel_event.set()
            self.status = "cancelling"
            return True

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def add_event(self, event: OptimizationEvent) -> bool:
        with self._lock:
            previous_progress = self.progress.copy()
            self.events.append(event)
            # Update fast progress snapshot
            if event.event_type in (EventCategory.VALIDATION_COMPLETED, EventCategory.CANDIDATE_SCREENING_COMPLETED):
                self.progress.update({
                    "current_phase": str(event.phase),
                    "measured_retention": event.payload.get(
                        "accuracy_retention_pct",
                        event.payload.get("accuracy_retention", 0.0),
                    ),
                    "best_compression": event.payload.get(
                        "best_compression",
                        event.payload.get("compression_pct", 0.0),
                    ),
                    "step": event.payload.get(
                        "iteration",
                        event.payload.get("candidate_index", 0),
                    ),
                })
            elif event.event_type == EventCategory.CANDIDATE_ACCEPTED:
                self.progress["last_decision"] = "accepted"
            elif event.event_type == EventCategory.CANDIDATE_REJECTED:
                self.progress["last_decision"] = "rejected"
            elif event.event_type == EventCategory.ROLLBACK_COMPLETED:
                self.progress["last_decision"] = "rollback"

            progress_changed = self.progress != previous_progress

            for loop, queue in tuple(self._listeners):
                if loop.is_closed():
                    self._listeners.remove((loop, queue))
                    continue
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                except RuntimeError:
                    if not loop.is_closed():
                        raise
                    self._listeners.remove((loop, queue))
                    logger.debug("Skipping Studio event delivery to a closed listener loop.")

        return progress_changed

    def add_listener(self, queue: asyncio.Queue):
        loop = asyncio.get_running_loop()
        with self._lock:
            self._listeners.append((loop, queue))

    def remove_listener(self, queue: asyncio.Queue):
        with self._lock:
            self._listeners = [
                (loop, listener_queue)
                for loop, listener_queue in self._listeners
                if listener_queue is not queue
            ]


class JobManager:
    """
    Singleton manager tracking all studio jobs and enforcing single-GPU exclusivity.
    """

    _instance: Optional["JobManager"] = None
    _class_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, runs_root: str = "runs"):
        with self._class_lock:
            if self._initialized:
                return
            self.runs_root = os.path.abspath(runs_root)
            self._jobs_dir = Path(self.runs_root) / ".studio-jobs"
            self._active_job: Optional[StudioJob] = None
            self._jobs: Dict[str, StudioJob] = {}
            self._state_lock = threading.Lock()
            self._restore_jobs()
            self._initialized = True

    def _restore_jobs(self):
        for path in self._jobs_dir.glob("job_*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                job = StudioJob(**data)
                if (
                    path.stem != job.job_id
                    or job.status not in ACTIVE_STATUSES + TERMINAL_STATUSES
                    or not isinstance(job.run_id, str)
                    or not isinstance(job.request_params, dict)
                    or not isinstance(job.request_params.get("output_dir"), str)
                    or not os.path.isabs(job.request_params["output_dir"])
                    or not isinstance(job.progress, dict)
                    or (job.result is not None and not isinstance(job.result, dict))
                    or not isinstance(job.created_at, str)
                ):
                    raise ValueError("Invalid Studio job record")
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Skipping Studio job record %s: %s", path, exc)
                continue

            job.recovered = True
            if job.status in ACTIVE_STATUSES:
                job.status = "interrupted"
                job.finished_at = datetime.now(timezone.utc).isoformat()
                job.error = "Studio restarted before the job finished."
                self._save_job_update(job)
            self._jobs[job.job_id] = job

    def _save_job(self, job: StudioJob):
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        with job._lock:
            record = {
                "job_id": job.job_id,
                "run_id": job.run_id,
                "status": job.status,
                "request_params": job.request_params,
                "created_at": job.created_at,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
                "progress": job.progress,
                "result": job.result,
                "error": job.error,
            }
            temp_path = None
            try:
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=self._jobs_dir, delete=False,
                ) as temp:
                    temp_path = Path(temp.name)
                    json.dump(record, temp)
                    temp.flush()
                    os.fsync(temp.fileno())
                temp_path.replace(self._jobs_dir / f"{job.job_id}.json")
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    def _save_job_update(self, job: StudioJob):
        try:
            self._save_job(job)
        except (OSError, ValueError, TypeError):
            logger.exception("Could not save Studio job %s", job.job_id)

    def get_active_job(self) -> Optional[StudioJob]:
        with self._state_lock:
            if self._active_job and self._active_job.status in ACTIVE_STATUSES:
                return self._active_job
            return None

    def get_job(self, job_id_or_run_id: str) -> Optional[StudioJob]:
        with self._state_lock:
            if job_id_or_run_id in self._jobs:
                return self._jobs[job_id_or_run_id]
            return max(
                (job for job in self._jobs.values() if job.run_id == job_id_or_run_id),
                key=lambda job: job.created_at,
                default=None,
            )

    def list_jobs(self) -> List[StudioJob]:
        with self._state_lock:
            return list(self._jobs.values())

    def reset(self):
        """Resets active job and history for testing and state cleanup."""
        with self._state_lock:
            if self._active_job:
                self._active_job.cancel()
            self._active_job = None
            self._jobs.clear()

    def start_job(self, params: Dict[str, Any], *, resume_run_id: Optional[str] = None) -> StudioJob:
        with self._state_lock:
            # Check single GPU concurrency
            if self._active_job and self._active_job.status in ACTIVE_STATUSES:
                raise JobConflictError(
                    f"An optimization job ('{self._active_job.job_id}') is already active on the device. "
                    "Studio enforces single-GPU exclusivity to prevent out-of-memory crashes."
                )

            job_id = f"job_{uuid.uuid4().hex[:8]}"
            events = []
            output_dir = params.get("output_dir")
            if resume_run_id is None:
                if not output_dir:
                    generated = AutoConfigBuilder.generate_run_dir(params.get("model_id", "model"))
                    output_dir = os.path.join(self.runs_root, os.path.basename(generated))
                    if os.path.exists(output_dir) or any(
                        job.request_params["output_dir"] == output_dir for job in self._jobs.values()
                    ):
                        output_dir = f"{output_dir}_{job_id.removeprefix('job_')}"
                output_dir = os.path.abspath(output_dir)
                run_id = os.path.basename(output_dir)
            else:
                run_id = resume_run_id
                run_dir = Path(params["output_dir"]).resolve()
                newest = max(
                    (job for job in self._jobs.values() if Path(job.request_params["output_dir"]).resolve() == run_dir),
                    key=lambda job: job.created_at,
                    default=None,
                )
                if newest and newest.status != "interrupted":
                    raise JobConflictError(f"Only interrupted runs can be resumed (status: {newest.status}).")
                try:
                    events = RunManager.get_run_logs(str(run_dir))
                except FileNotFoundError:
                    pass  # The previous Studio job may have stopped before it made the run directory.
                params = {**params, "resume": True}

            params = {**params, "output_dir": os.path.abspath(output_dir)}

            job = StudioJob(
                job_id=job_id,
                run_id=run_id,
                status="pending",
                request_params=params,
                events=events,
            )
            self._save_job(job)
            self._jobs[job_id] = job
            self._active_job = job

            # Spawn dedicated execution thread
            thread = threading.Thread(
                target=self._execute_job,
                args=(job,),
                daemon=True,
                name=f"StudioWorker-{job_id}",
            )
            try:
                thread.start()
            except RuntimeError as exc:
                job.status = "failed"
                job.finished_at = datetime.now(timezone.utc).isoformat()
                job.error = str(exc)
                self._save_job_update(job)
                self._active_job = None
                raise
            return job

    def cancel_job(self, job_id_or_run_id: str) -> bool:
        job = self.get_job(job_id_or_run_id)
        if not job or not job.cancel():
            return False
        self._save_job_update(job)
        return True

    def _execute_job(self, job: StudioJob):
        with job._lock:
            job.started_at = datetime.now(timezone.utc).isoformat()
            if job.status == "pending":
                job.status = "running"
        self._save_job_update(job)
        params = job.request_params

        # Progress callback to stream events into the StudioJob
        def _on_event(event: OptimizationEvent):
            if job.add_event(event):
                self._save_job_update(job)

        try:
            resume_options = {}
            if params.get("resume"):
                resume_options = {
                    "config": params.get("config"),
                    "resume": True,
                    "resume_run_id": job.run_id,
                }
            res = UnifiedOptimizer.optimize(
                model=params.get("model_id"),
                benchmark=params.get("benchmark", "gsm8k"),
                retain=float(params.get("retain", 0.99)),
                preset=OptimizationPreset(params.get("preset", "balanced")),
                strategy=PruningStrategy(params.get("strategy", "auto")),
                device=params.get("device", "auto"),
                output=params.get("output_dir"),
                batch_size=params.get("batch_size"),
                max_iterations=params.get("max_iterations"),
                dataset=params.get("dataset"),
                input_column=params.get("input_column"),
                target_column=params.get("target_column"),
                metric=params.get("metric"),
                calibration_dataset=params.get("calibration_dataset"),
                benchmark_constraints=params.get("benchmark_constraints"),
                no_progress=True,
                on_progress=_on_event,
                cancel_check=job.is_cancelled,
                **resume_options,
            )
            result = res.to_dict()
            with job._lock:
                job.finished_at = datetime.now(timezone.utc).isoformat()
                job.result = result
                if job.is_cancelled() or res.status == "interrupted":
                    job.status = "interrupted"
                elif res.status == "failed":
                    job.status = "failed"
                else:
                    job.status = "completed"

        except Exception as e:
            with job._lock:
                job.finished_at = datetime.now(timezone.utc).isoformat()
                job.error = str(e)
                job.status = "interrupted" if job.is_cancelled() else "failed"
            # Emit run failure event
            fail_event = OptimizationEvent.create(
                run_id=job.run_id,
                sequence=len(job.events) + 1,
                event_type=EventCategory.RUN_FAILED,
                phase=EventPhase.INTERRUPTED if job.is_cancelled() else EventPhase.VALIDATION,
                payload={"error": str(e)},
            )
            job.add_event(fail_event)
        finally:
            self._save_job_update(job)
            with self._state_lock:
                if self._active_job is job:
                    self._active_job = None
