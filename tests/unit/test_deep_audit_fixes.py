"""Regression tests for deep-audit bug fixes across constraints, config_builder, frontier, events, and bias compensation."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from prunequest.benchmarks.constraints import MetricSpec
from prunequest.events.bus import EventLogger
from prunequest.export.frontier import FrontierManager
from prunequest.flap.compensation import BiasCompensator
from prunequest.orchestrator.config_builder import AutoConfigBuilder


def test_metric_spec_rejects_non_finite_scores():
    for bad in (math.nan, math.inf, -math.inf):
        for higher in (True, False):
            spec = MetricSpec(name="acc" if higher else "ppl", higher_is_better=higher, retention=0.95)
            passed, reason = spec.check(bad, 0.8)
            assert passed is False
            assert "non-finite" in reason
            passed2, _ = spec.check(0.8, bad)
            assert passed2 is False


def test_config_benchmark_handles_explicit_null_yaml_values(tmp_path: Path):
    cfg1 = tmp_path / "b1.yaml"
    cfg1.write_text("benchmark:\n  name: null\n", encoding="utf-8")
    assert AutoConfigBuilder.config_benchmark(str(cfg1)) == "gsm8k"

    cfg2 = tmp_path / "b2.yaml"
    cfg2.write_text("evaluation:\n  benchmark: null\n", encoding="utf-8")
    assert AutoConfigBuilder.config_benchmark(str(cfg2)) == "gsm8k"


def test_frontier_export_checks_path_before_artifact_existence_and_blocks_symlinked_files(tmp_path: Path):
    run_dir = tmp_path / "runs" / "run_1"
    run_dir.mkdir(parents=True)
    missing_outside = tmp_path / "secret_dir"
    (run_dir / "pareto_frontier.json").write_text(
        json.dumps([{"iteration_id": "iter_1", "params": 100, "checkpoint_path": str(missing_outside)}]),
        encoding="utf-8",
    )

    def _confine(p: str) -> str:
        resolved = Path(p).resolve()
        if not resolved.is_relative_to(run_dir.resolve()):
            raise ValueError("escapes run_dir")
        return str(resolved)

    with pytest.raises(ValueError, match="escapes run_dir"):
        FrontierManager.export_frontier_checkpoint(
            str(run_dir),
            iteration_id="iter_1",
            output_dir=str(run_dir / "out"),
            validate=False,
            check_path=_confine,
        )

    # Also block symlinked file inside an otherwise valid checkpoint directory.
    ckpt_dir = run_dir / "checkpoints" / "iter_2"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    outside_secret = tmp_path / "outside.txt"
    outside_secret.write_text("secret", encoding="utf-8")
    link = ckpt_dir / "leak.txt"
    try:
        link.symlink_to(outside_secret)
    except (NotImplementedError, OSError):
        pytest.skip("File symlinks unavailable")

    (run_dir / "pareto_frontier.json").write_text(
        json.dumps([{"iteration_id": "iter_2", "params": 100, "checkpoint_path": str(ckpt_dir)}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes run_dir"):
        FrontierManager.export_frontier_checkpoint(
            str(run_dir),
            iteration_id="iter_2",
            output_dir=str(run_dir / "out2"),
            validate=False,
            check_path=_confine,
        )


def test_event_logger_close_safe_after_partial_init():
    logger = object.__new__(EventLogger)
    logger.close()  # Must not raise AttributeError.


def test_bias_compensator_handles_bfloat16_weight_and_float32_mean():
    w_down = torch.ones((4, 6), dtype=torch.bfloat16)
    mean = torch.full((6,), 0.5, dtype=torch.float32)
    with patch.dict("sys.modules", {}):
        delta = BiasCompensator.compute_layer_compensation(w_down, mean, [0, 2, 4])
    assert delta is not None
    assert delta.shape == (4,)
    assert torch.allclose(delta, torch.full((4,), 1.5))
