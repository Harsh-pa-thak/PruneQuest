"""Regression tests for PruneQuest Studio minor backend bugfixes."""

import json
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from prunequest.events.models import EventCategory, EventPhase, OptimizationEvent
from prunequest.studio.api.routes_benchmarks import router as benchmarks_router
from prunequest.studio.launcher import wait_for_server_ready
from prunequest.studio.schemas import OptimizationPreflightRequest, StartOptimizationRequest
from prunequest.studio.workers.job_manager import JobManager, StudioJob


def test_studio_job_add_event_accepts_compression_pct_and_candidate_index():
    job = StudioJob(
        job_id="job_test1",
        run_id="run_test1",
        status="running",
        request_params={"model_id": "test", "output_dir": "/tmp/run_test1"},
    )
    event = OptimizationEvent.create(
        run_id="run_test1",
        sequence=1,
        event_type=EventCategory.VALIDATION_COMPLETED,
        phase=EventPhase.VALIDATION,
        payload={
            "accuracy_retention_pct": 98.5,
            "compression_pct": 22.4,
            "candidate_index": 3,
        },
    )
    changed = job.add_event(event)
    assert changed is True
    assert job.progress["measured_retention"] == 98.5
    assert job.progress["best_compression"] == 22.4
    assert job.progress["step"] == 3


def test_studio_job_add_event_prefers_best_compression_and_iteration():
    job = StudioJob(
        job_id="job_test2",
        run_id="run_test2",
        status="running",
        request_params={"model_id": "test", "output_dir": "/tmp/run_test2"},
    )
    event = OptimizationEvent.create(
        run_id="run_test2",
        sequence=1,
        event_type=EventCategory.VALIDATION_COMPLETED,
        phase=EventPhase.VALIDATION,
        payload={
            "accuracy_retention": 0.99,
            "best_compression": 31.0,
            "compression_pct": 12.0,
            "iteration": 7,
            "candidate_index": 2,
        },
    )
    job.add_event(event)
    assert job.progress["best_compression"] == 31.0
    assert job.progress["step"] == 7


def test_execute_job_forwards_benchmark_constraints(tmp_path):
    mgr = JobManager(runs_root=str(tmp_path))
    mgr.reset()
    original_runs_root = mgr.runs_root
    original_jobs_dir = mgr._jobs_dir
    mgr.runs_root = str(tmp_path)
    mgr._jobs_dir = tmp_path / ".studio-jobs"
    try:
        constraints = [{"benchmark": "arc_challenge", "retention": 0.95}]
        job = StudioJob(
            job_id="job_constraints",
            run_id="run_constraints",
            status="pending",
            request_params={
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "benchmark": "gsm8k",
                "output_dir": str(tmp_path / "run_constraints"),
                "benchmark_constraints": constraints,
            },
        )
        fake_result = SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})
        with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize", return_value=fake_result) as opt:
            mgr._execute_job(job)
        assert opt.called
        assert opt.call_args.kwargs["benchmark_constraints"] == constraints
        assert job.status == "completed"
    finally:
        mgr.runs_root = original_runs_root
        mgr._jobs_dir = original_jobs_dir
        mgr.reset()


def test_validate_endpoint_forwards_split(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(
            {
                "train": [{"question": "q1", "answer": "a1"}],
                "test": [{"prompt": "p1", "completion": "c1"}],
            }
        ),
        encoding="utf-8",
    )
    app = FastAPI()
    app.include_router(benchmarks_router)
    client = TestClient(app)

    res = client.post("/api/v1/datasets/validate", json={"source": str(path), "split": "test"})
    assert res.status_code == 200
    body = res.json()
    assert body["summary"]["task_type"] is not None

    missing = client.post("/api/v1/datasets/validate", json={"source": str(path), "split": "nonexistent"})
    assert missing.status_code == 200
    assert missing.json()["valid"] is False
    assert any("nonexistent" in err for err in missing.json()["errors"])


@pytest.mark.parametrize("schema_cls", [OptimizationPreflightRequest, StartOptimizationRequest])
@pytest.mark.parametrize("bad_retain", [0.0, -0.5, 1.01, 2.0])
def test_retain_schema_rejects_out_of_range(schema_cls, bad_retain):
    with pytest.raises(ValidationError):
        schema_cls(model_id="Qwen/Qwen2.5-0.5B-Instruct", retain=bad_retain)


@pytest.mark.parametrize("schema_cls", [OptimizationPreflightRequest, StartOptimizationRequest])
@pytest.mark.parametrize("good_retain", [0.01, 0.95, 1.0])
def test_retain_schema_accepts_valid_range(schema_cls, good_retain):
    req = schema_cls(model_id="Qwen/Qwen2.5-0.5B-Instruct", retain=good_retain)
    assert req.retain == good_retain


@pytest.mark.parametrize(
    ("host", "expected_connect_host"),
    [
        ("localhost", "localhost"),
        ("0.0.0.0", "127.0.0.1"),
        ("::", "::1"),
        ("[::1]", "::1"),
        ("::1", "::1"),
        ("127.0.0.1", "127.0.0.1"),
    ],
)
def test_wait_for_server_ready_normalizes_hosts(host, expected_connect_host):
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.__exit__.return_value = False
    with patch.object(socket, "create_connection", return_value=conn) as create_conn:
        assert wait_for_server_ready(host, 8765, timeout=1.0) is True
    create_conn.assert_called_once_with((expected_connect_host, 8765), timeout=0.5)
