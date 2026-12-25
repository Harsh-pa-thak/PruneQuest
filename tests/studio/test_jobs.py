"""
Tests for Studio JobManager: concurrency, cancellation, and execution lifecycle.
"""

import json
from pathlib import Path
import threading
import time
from unittest.mock import patch
from fastapi.testclient import TestClient
from prunequest.events.models import EventCategory, EventPhase, OptimizationEvent
from prunequest.studio.server import create_app
from prunequest.orchestrator.optimizer import OptimizationResult
from prunequest.studio.workers import JobManager, JobConflictError
import pytest


def completed_result(run_dir):
    return OptimizationResult(
        status="completed",
        best_checkpoint=None,
        original_params=1000,
        final_params=800,
        params_pruned=200,
        compression_ratio=1.25,
        baseline_accuracy=0.8,
        final_accuracy=0.8,
        accuracy_retention=1.0,
        strategy_used="joint",
        iterations_completed=1,
        run_dir=str(run_dir),
    )


def test_job_manager_single_gpu_exclusivity(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    mgr = JobManager(runs_root=str(tmp_path))

    # Mock UnifiedOptimizer.optimize to run for a short duration
    with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize") as mock_opt:
        def fake_optimize(*args, **kwargs):
            time.sleep(0.3)
            return completed_result(tmp_path / "test_job_1")

        mock_opt.side_effect = fake_optimize

        job1 = mgr.start_job({"model_id": "test/model", "output_dir": str(tmp_path / "test_job_1")})
        assert job1.status in ("pending", "running")

        # Starting a second concurrent job must raise JobConflictError
        with pytest.raises(JobConflictError):
            mgr.start_job({"model_id": "test/model2", "output_dir": str(tmp_path / "test_job_2")})

        # Wait for job1 to conclude
        time.sleep(0.5)
        assert job1.status == "completed"
        assert mgr.get_active_job() is None


def test_job_manager_cancellation(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    mgr = JobManager(runs_root=str(tmp_path))

    with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize") as mock_opt:
        def fake_optimize(*args, **kwargs):
            cancel_check = kwargs.get("cancel_check")
            # Emulate polling cancel_check
            for _ in range(50):
                if cancel_check and cancel_check():
                    return OptimizationResult(
                        status="interrupted",
                        best_checkpoint="runs/test_cancel/best",
                        original_params=1000,
                        final_params=900,
                        params_pruned=100,
                        compression_ratio=1.1,
                        baseline_accuracy=0.8,
                        final_accuracy=0.8,
                        accuracy_retention=1.0,
                        strategy_used="joint",
                        iterations_completed=1,
                        run_dir="runs/test_cancel",
                    )
                time.sleep(0.02)
            return OptimizationResult(status="completed", best_checkpoint=None, original_params=0, final_params=0, params_pruned=0, compression_ratio=1.0, baseline_accuracy=0.0, final_accuracy=0.0, accuracy_retention=1.0, strategy_used="joint", iterations_completed=0, run_dir="")

        mock_opt.side_effect = fake_optimize

        job = mgr.start_job({"model_id": "test/cancel_model", "output_dir": str(tmp_path / "test_cancel")})
        time.sleep(0.05)
        assert job.status in ("pending", "running")

        # Request cancellation
        success = mgr.cancel_job(job.job_id)
        assert success is True
        assert job.is_cancelled() is True

        time.sleep(0.3)
        assert job.status == "interrupted"
        assert mgr.get_active_job() is None


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_terminal_jobs_survive_restart(monkeypatch, tmp_path, status):
    monkeypatch.setattr(JobManager, "_instance", None)
    mgr = JobManager(runs_root=str(tmp_path))
    with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize") as optimize:
        if status == "failed":
            optimize.side_effect = RuntimeError("optimizer failed before writing artifacts")
        else:
            optimize.return_value = completed_result(tmp_path)

        job = mgr.start_job({"model_id": "test/model", "max_iterations": 7})
        deadline = time.monotonic() + 5
        while mgr._active_job is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert job.status == status

    monkeypatch.setattr(JobManager, "_instance", None)
    restarted = JobManager(runs_root=str(tmp_path))
    restored = restarted.get_job(job.job_id)
    assert restored is not None
    assert restored.recovered
    assert restored.run_id == job.run_id
    assert restored.request_params == job.request_params
    assert restored.status == status
    assert restored.finished_at == job.finished_at
    assert restored.result == job.result
    assert restored.error == job.error
    assert restarted.get_active_job() is None
    assert not restarted.cancel_job(job.job_id)

    client = TestClient(create_app())
    response = client.get(f"/api/v1/runs?status={status}")
    assert response.status_code == 200
    assert [(run["run_id"], run["status"]) for run in response.json()] == [
        (job.run_id, status)
    ]


def test_pending_job_becomes_interrupted_after_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    manager = JobManager(runs_root=str(tmp_path))
    # Leave the persisted job pending by withholding its worker until the simulated shutdown.
    with patch("prunequest.studio.workers.job_manager.threading.Thread"):
        job = manager.start_job({"model_id": "test/pending"})
    assert job.status == "pending"

    monkeypatch.setattr(JobManager, "_instance", None)
    restarted = JobManager(runs_root=str(tmp_path))
    restored = restarted.get_job(job.job_id)
    assert restored is not None
    assert restored.started_at is None
    assert restored.status == "interrupted"
    assert restarted.get_active_job() is None


@pytest.mark.parametrize("prior_status", ["running", "cancelling"])
def test_interrupted_job_visible_with_replayed_events_after_restart(monkeypatch, tmp_path, prior_status):
    monkeypatch.setattr(JobManager, "_instance", None)
    runs_root = tmp_path / "runs"
    output_dir = tmp_path / "custom-output"
    output_dir.mkdir()
    (output_dir / "manifest.json").write_text(
        json.dumps({
            "run_id": "existing-run",
            "status": "running",
            "model_id": "test/model",
            "timestamp": "2025-01-01T12:00:00Z",
        }),
        encoding="utf-8",
    )
    manager = JobManager(runs_root=str(runs_root))
    recorded = threading.Event()
    finish_old_worker = threading.Event()

    def optimize(**kwargs):
        if kwargs["model"] == "test/new-model":
            return completed_result(tmp_path / "new-output")

        event = OptimizationEvent.create(
            run_id="existing-run",
            sequence=1,
            event_type=EventCategory.VALIDATION_COMPLETED,
            phase=EventPhase.VALIDATION,
            payload={"accuracy_retention": 0.97, "iteration": 3},
        )
        (output_dir / "events.jsonl").write_text(event.to_json() + "\n", encoding="utf-8")
        kwargs["on_progress"](event)
        recorded.set()
        finish_old_worker.wait(10)
        return completed_result(output_dir)

    with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize", side_effect=optimize) as mock_opt:
        job = manager.start_job({"model_id": "test/model", "output_dir": str(output_dir)})
        try:
            assert recorded.wait(5)
            if prior_status == "cancelling":
                assert manager.cancel_job(job.job_id)
            assert job.status == prior_status
            monkeypatch.setattr(JobManager, "_instance", None)
            restarted = JobManager(runs_root=str(runs_root))

            restored = restarted.get_job(job.job_id)
            assert restored is not None
            assert restored.run_id == job.run_id
            assert restored.status == "interrupted"
            assert restored.finished_at
            assert restored.error
            assert restored.progress["step"] == 3
            assert restarted.get_active_job() is None

            client = TestClient(create_app())
            listing = client.get("/api/v1/runs?status=interrupted&model=test/model&limit=1")
            assert listing.status_code == 200
            assert [(run["run_id"], run["status"]) for run in listing.json()] == [
                ("existing-run", "interrupted")
            ]
            assert client.get("/api/v1/runs?status=running").json() == []
            for run_id in {job.run_id, "existing-run"}:
                detail = client.get(f"/api/v1/runs/{run_id}")
                assert detail.status_code == 200
                assert detail.json()["status"] == "interrupted"

            stream = client.get("/api/v1/runs/existing-run/events")
            assert stream.status_code == 200
            assert "validation_completed" in stream.text
            assert "event: end" in stream.text
            replay = client.get("/api/v1/runs/existing-run/events", headers={"Last-Event-ID": "1"})
            assert "validation_completed" not in replay.text
            mock_opt.assert_called_once()

            new_job = restarted.start_job({
                "model_id": "test/new-model",
                "output_dir": str(tmp_path / "new-output"),
            })
            deadline = time.monotonic() + 5
            while restarted._active_job is not None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert new_job.status == "completed"
            assert mock_opt.call_count == 2
        finally:
            finish_old_worker.set()
            deadline = time.monotonic() + 5
            while manager._active_job is not None and time.monotonic() < deadline:
                time.sleep(0.01)


def test_studio_start_reports_the_optimizers_output_id(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    manager = JobManager(str(tmp_path / "runs"))
    output = tmp_path / "runs" / "custom-result"

    def optimize(**kwargs):
        run_dir = Path(kwargs["output"])
        assert run_dir == output
        run_dir.mkdir()
        run_id = run_dir.name
        (run_dir / "manifest.json").write_text(
            json.dumps({"run_id": run_id, "model_id": "test/model", "status": "completed"}),
            encoding="utf-8",
        )
        result = completed_result(run_dir)
        result.run_id = run_id
        return result

    with (
        patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize", side_effect=optimize),
        TestClient(create_app()) as client,
    ):
        response = client.post(
            "/api/v1/optimization/start",
            json={"model_id": "test/model", "output_dir": str(output) + "/"},
        )
        assert response.status_code == 200
        job = manager.get_job(response.json()["job_id"])
        assert job is not None
        deadline = time.monotonic() + 5
        while manager._active_job is not None and time.monotonic() < deadline:
            time.sleep(0.01)

        assert job.status == "completed"
        assert job.result["run_id"] == job.run_id == response.json()["run_id"] == output.name
        assert manager.get_job(output.name) is job
        assert client.get(f"/api/v1/runs/{output.name}").json()["run_id"] == output.name


def test_home_retention_target_uses_saved_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    manager = JobManager(str(tmp_path))
    (tmp_path / "past").mkdir()
    (tmp_path / "past" / "manifest.json").write_text(
        json.dumps({"run_id": "past", "status": "completed", "retention_target": 0.976}),
        encoding="utf-8",
    )

    with TestClient(create_app()) as client:
        assert client.get("/api/v1/runs").json()[0]["retention_target_pct"] == 97.6
        with patch("prunequest.studio.workers.job_manager.threading.Thread"):
            job = manager.start_job({"model_id": "test/model", "retain": 0.94})
        active = client.get("/api/v1/optimization/active").json()
        assert active["job"]["run_id"] == job.run_id
        assert active["job"]["retention_target_pct"] == 94


def test_cancel_run_is_idempotent_while_cancelling(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    manager = JobManager(str(tmp_path / "runs"))
    started = threading.Event()
    release = threading.Event()

    def optimize(**kwargs):
        started.set()
        release.wait(5)
        result = completed_result(kwargs["output"])
        result.status = "interrupted"
        return result

    with (
        patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize", side_effect=optimize),
        TestClient(create_app()) as client,
    ):
        start_res = client.post("/api/v1/optimization/start", json={"model_id": "test/cancel"})
        assert start_res.status_code == 200
        run_id = start_res.json()["run_id"]
        assert started.wait(5)

        first = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert first.status_code == 200
        assert first.json()["status"] == "cancelling"

        second = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert second.status_code == 200
        assert second.json()["status"] == "cancelling"

        release.set()
        deadline = time.monotonic() + 5
        while manager._active_job is not None and time.monotonic() < deadline:
            time.sleep(0.01)

        after_finish = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert after_finish.status_code == 404


def test_progress_snapshot_reads_accuracy_retention_pct():
    from prunequest.studio.workers import StudioJob

    job = StudioJob("job_prog", "run_prog", "running", {"output_dir": "/tmp/run_prog"})
    pct_event = OptimizationEvent.create(
        run_id="run_prog",
        sequence=1,
        event_type=EventCategory.VALIDATION_COMPLETED,
        phase=EventPhase.VALIDATION,
        payload={"accuracy_retention_pct": 98.4, "best_compression": 15.2, "iteration": 2},
    )
    assert job.add_event(pct_event) is True
    assert job.progress["measured_retention"] == 98.4
    assert job.progress["best_compression"] == 15.2
    assert job.progress["step"] == 2

    fallback_event = OptimizationEvent.create(
        run_id="run_prog",
        sequence=2,
        event_type=EventCategory.VALIDATION_COMPLETED,
        phase=EventPhase.VALIDATION,
        payload={"accuracy_retention": 0.96, "iteration": 3},
    )
    assert job.add_event(fallback_event) is True
    assert job.progress["measured_retention"] == 0.96
