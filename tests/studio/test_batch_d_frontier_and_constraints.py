"""Tests for Batch D: #81 (Pareto frontier export) and #82 (multiple benchmark constraints)."""

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from prunequest.benchmarks.constraints import ConstraintSuite, MetricSpec
from prunequest.export.frontier import FrontierManager
from prunequest.studio.schemas import StartOptimizationRequest
from prunequest.studio.server import create_app


def test_issue_81_frontier_list_and_export_with_partly_missing_files(tmp_path):
    run_dir = tmp_path / "run_81"
    run_dir.mkdir()
    ckpt_ok = run_dir / "checkpoints" / "iter_1"
    ckpt_ok.mkdir(parents=True)
    (ckpt_ok / "config.json").write_text("{}", encoding="utf-8")

    ckpt_missing = run_dir / "checkpoints" / "iter_2"  # intentionally missing

    frontier = [
        {"iteration_id": "iter_1", "params": 800, "param_retention_pct": 80.0, "accuracy": 0.78, "accuracy_retention_pct": 97.5, "checkpoint_path": str(ckpt_ok)},
        {"iteration_id": "iter_2", "params": 600, "param_retention_pct": 60.0, "accuracy": 0.75, "accuracy_retention_pct": 93.75, "checkpoint_path": str(ckpt_missing)},
    ]
    (run_dir / "pareto_frontier.json").write_text(json.dumps(frontier), encoding="utf-8")

    app = create_app()
    client = TestClient(app)

    with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(run_dir, None)):
        res = client.get("/api/v1/runs/run_81/frontier")
    assert res.status_code == 200
    pts = res.json()["frontier"]
    assert pts[0]["artifact_available"] is True
    assert pts[1]["artifact_available"] is False

    # Missing artifact export returns 404
    with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(run_dir, None)):
        miss_res = client.post("/api/v1/runs/run_81/frontier/export", json={"iteration_id": "iter_2", "validate_checkpoint": False})
    assert miss_res.status_code == 404

    # Available artifact export succeeds
    out_dir = run_dir / "exported_iter_1"
    with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(run_dir, None)), \
         patch.object(FrontierManager, "export_frontier_checkpoint", wraps=FrontierManager.export_frontier_checkpoint), \
         patch("prunequest.export.frontier.CheckpointValidator.validate", return_value=(True, "ok")):
        ok_res = client.post("/api/v1/runs/run_81/frontier/export", json={"iteration_id": "iter_1", "output_dir": str(out_dir), "validate_checkpoint": True})
    assert ok_res.status_code == 200
    assert (out_dir / "config.json").is_file()


def _write_checkpoint(path):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path


def _export(run_dir, runs_root, checkpoint, iteration_id="iter_1", **body):
    """Post an export of a frontier with one checkpoint, for a server that keeps its runs in runs_root."""
    frontier = [{"iteration_id": iteration_id, "params": 800, "checkpoint_path": str(checkpoint)}]
    (run_dir / "pareto_frontier.json").write_text(json.dumps(frontier), encoding="utf-8")
    with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(run_dir, None)), \
         patch("prunequest.studio.api.routes_runs.JobManager", return_value=SimpleNamespace(runs_root=str(runs_root))):
        return TestClient(create_app()).post(
            f"/api/v1/runs/{run_dir.name}/frontier/export",
            json={"iteration_id": iteration_id, "validate_checkpoint": False, **body},
        )


@pytest.mark.parametrize("escape", ["absolute", "traversal"])
def test_frontier_export_rejects_output_dir_outside_the_runs(tmp_path, escape):
    run_dir = tmp_path / "runs" / "run_1"
    checkpoint = _write_checkpoint(run_dir / "checkpoints" / "iter_1")
    outside = tmp_path / "outside"
    output_dir = str(outside) if escape == "absolute" else os.path.join(str(run_dir), "..", "..", "outside")

    res = _export(run_dir, tmp_path / "runs", checkpoint, output_dir=output_dir)

    assert res.status_code == 400
    assert not outside.exists()


def test_frontier_export_rejects_iteration_id_that_leaves_the_runs(tmp_path):
    """Without output_dir, the destination is built from the iteration ID in pareto_frontier.json."""
    run_dir = tmp_path / "runs" / "run_1"
    checkpoint = _write_checkpoint(run_dir / "checkpoints" / "iter_1")

    res = _export(run_dir, tmp_path / "runs", checkpoint, iteration_id="../../../outside")

    assert res.status_code == 400
    assert not (tmp_path / "outside").exists()


def test_frontier_export_rejects_checkpoint_outside_the_runs(tmp_path):
    run_dir = tmp_path / "runs" / "run_1"
    run_dir.mkdir(parents=True)
    checkpoint = _write_checkpoint(tmp_path / "private")

    res = _export(run_dir, tmp_path / "runs", checkpoint)

    assert res.status_code == 400
    assert not (run_dir / "exports").exists()


@pytest.mark.parametrize("output_dir", [None, "run_1/picked", "shared/picked"])
def test_frontier_export_allows_the_run_directory_and_the_runs_root(tmp_path, output_dir):
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "run_1"
    checkpoint = _write_checkpoint(run_dir / "checkpoints" / "iter_1")
    expected = runs_root / output_dir if output_dir else run_dir / "exports" / "iter_1"

    res = _export(run_dir, runs_root, checkpoint, output_dir=str(expected) if output_dir else None)

    assert res.status_code == 200
    assert (expected / "config.json").is_file()


def test_frontier_export_allows_a_run_outside_the_runs_root(tmp_path):
    """Studio jobs can have a custom output path."""
    run_dir = tmp_path / "custom" / "run_1"
    checkpoint = _write_checkpoint(run_dir / "checkpoints" / "iter_1")

    res = _export(run_dir, tmp_path / "runs", checkpoint)

    assert res.status_code == 200
    assert (run_dir / "exports" / "iter_1" / "config.json").is_file()


def test_issue_82_multiple_benchmark_constraints_schema_and_rejection():
    req = StartOptimizationRequest(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        benchmark="gsm8k",
        benchmark_constraints=[
            {"benchmark": "gsm8k", "retention": 0.99},
            {"benchmark": "arc_challenge", "retention": 0.95},
        ],
    )
    assert len(req.benchmark_constraints) == 2

    suite = ConstraintSuite({
        "gsm8k": MetricSpec(name="accuracy", retention=0.99),
        "arc_challenge": MetricSpec(name="accuracy", retention=0.95),
    })
    baselines = {"gsm8k": SimpleNamespace(accuracy=0.80), "arc_challenge": SimpleNamespace(accuracy=0.80)}
    # Candidate passes gsm8k (0.80/0.80 = 100%) but fails arc_challenge (0.70/0.80 = 87.5% < 95%)
    cand_results = {"gsm8k": SimpleNamespace(accuracy=0.80), "arc_challenge": SimpleNamespace(accuracy=0.70)}
    passed, details = suite.check_all(cand_results, baselines)
    assert passed is False
    assert details["gsm8k"]["passed"] is True
    assert details["arc_challenge"]["passed"] is False
