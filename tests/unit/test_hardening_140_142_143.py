"""Regression tests for #140 (global_adaptive config guard), #142 (JIPO bias/attention state), and #143 (FLAP atomic promotion/resume)."""

import json
import os
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from transformers import LlamaConfig, LlamaForCausalLM

from prunequest.flap.allocation import PruningAllocator
from prunequest.flap.config import FLAPMetricConfig
from prunequest.flap.core.optimizer import FLAPOptimizer
from prunequest.sweep.config import JointSweepConfig
from prunequest.sweep.optimizer import JointIncrementalOptimizer
from prunequest.sweep.state import JointStateManager


def _tiny_llama():
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg)


# ---- #140: Fail fast on non-uniform global_adaptive allocation ----


def test_flap_metric_config_rejects_global_adaptive():
    with pytest.raises(ValidationError, match="global_adaptive"):
        FLAPMetricConfig(allocation="global_adaptive")
    with pytest.raises(ValidationError, match="Unsupported FLAP allocation"):
        FLAPMetricConfig(allocation="random")
    assert FLAPMetricConfig(allocation="uniform").allocation == "uniform"


# ---- #143: FLAPOptimizer atomic best promotion & state persistence ----


def test_flap_promote_best_checkpoint_atomic_swap_and_rollback(tmp_path):
    ckpt1 = tmp_path / "checkpoints" / "accepted_step_001"
    ckpt2 = tmp_path / "checkpoints" / "accepted_step_002"
    best = tmp_path / "checkpoints" / "best"
    ckpt1.mkdir(parents=True)
    ckpt2.mkdir(parents=True)
    (ckpt1 / "marker.txt").write_text("v1", encoding="utf-8")
    (ckpt2 / "marker.txt").write_text("v2", encoding="utf-8")

    FLAPOptimizer._promote_best_checkpoint(str(ckpt1), str(best))
    assert (best / "marker.txt").read_text(encoding="utf-8") == "v1"

    FLAPOptimizer._promote_best_checkpoint(str(ckpt2), str(best))
    assert (best / "marker.txt").read_text(encoding="utf-8") == "v2"
    assert not (tmp_path / "checkpoints" / ".staging_best").exists()
    assert not (tmp_path / "checkpoints" / ".backup_best").exists()

    # If the final rename into best fails, previous best must be restored intact.
    real_rename = os.rename

    def fail_second_rename(src, dst):
        if src.endswith(".staging_best") and dst.endswith("best"):
            raise OSError("simulated disk error")
        return real_rename(src, dst)

    (ckpt1 / "marker.txt").write_text("v3", encoding="utf-8")
    with patch("prunequest.flap.core.optimizer.os.rename", side_effect=fail_second_rename):
        with pytest.raises(OSError, match="simulated disk error"):
            FLAPOptimizer._promote_best_checkpoint(str(ckpt1), str(best))

    assert (best / "marker.txt").read_text(encoding="utf-8") == "v2"
    assert not (tmp_path / "checkpoints" / ".staging_best").exists()


def test_flap_state_save_and_restore(tmp_path):
    ckpt_dir = tmp_path / "accepted_step_002"
    ckpt_dir.mkdir()
    FLAPOptimizer._save_flap_state(
        ckpt_dir=str(ckpt_dir),
        step_index=2,
        current_ratio=0.10,
        step_ratio=0.025,
        active_channels={0: [1, 3, 5], 1: [0, 2, 4]},
    )

    dummy = object.__new__(FLAPOptimizer)
    dummy.active_channels = {}
    loaded = dummy._load_flap_state(str(ckpt_dir))
    assert loaded["step_index"] == 2
    assert loaded["current_ratio"] == pytest.approx(0.10)
    assert loaded["step_ratio"] == pytest.approx(0.025)
    assert dummy.active_channels == {0: [1, 3, 5], 1: [0, 2, 4]}


# ---- #142: JIPO bias compensation wiring & attention geometry state ----


def test_joint_state_forwards_bias_compensation_means():
    model = _tiny_llama()
    scores = {0: torch.linspace(1.0, 2.0, 32), 1: torch.linspace(1.0, 2.0, 32)}
    plan = PruningAllocator.allocate_uniform(scores, prune_ratio=0.25)
    means = {0: torch.ones(32) * 0.5, 1: torch.ones(32) * 0.5}

    assert model.model.layers[0].mlp.down_proj.bias is None
    JointStateManager.apply_joint_candidate(
        model,
        block_idx=None,
        plan=plan,
        active_channels={0: list(range(32)), 1: list(range(32))},
        means=means,
        apply_bias_compensation=True,
    )
    assert model.model.layers[0].mlp.down_proj.bias is not None
    assert model.model.layers[1].mlp.down_proj.bias is not None


def test_joint_optimizer_persists_attention_geometry_and_bias_kwargs(tmp_path):
    cfg = JointSweepConfig()
    cfg.output_dir = str(tmp_path)
    cfg.flap.compensation = "bias"
    opt = JointIncrementalOptimizer(cfg)
    opt.model = _tiny_llama()
    opt.total_attention_prunes = 1
    opt.active_channels = {0: list(range(32)), 1: list(range(32))}
    opt.cached_flap_stats = {0: type("St", (), {"mean": torch.ones(32)})()}

    bias_kw = opt._get_flap_bias_kwargs()
    assert bias_kw["apply_bias_compensation"] is True
    assert 0 in bias_kw["means"]

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    opt._save_joint_state(str(ckpt_dir))

    saved = json.loads((ckpt_dir / "joint_state.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == 2
    assert saved["total_attention_prunes"] == 1
    assert saved["attention_head_geometry"]["0"]["num_key_value_heads"] == 2

    opt2 = JointIncrementalOptimizer(cfg)
    assert opt2._load_joint_state(str(ckpt_dir)) is True
    assert opt2.total_attention_prunes == 1
    assert opt2.attention_head_geometry[0]["num_key_value_heads"] == 2
