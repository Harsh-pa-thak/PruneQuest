"""Offline CPU coverage for experimental dense Qwen3 pruning."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from prunequest.core.controller import SearchController
from prunequest.exceptions import ModelAdapterError
from prunequest.flap.allocation import PruningAllocator
from prunequest.flap.models.discovery import ArchitectureInspector
from prunequest.flap.models.registry import ModelRegistry as FLAPRegistry
from prunequest.flap.pruning.manager import PruningStateManager
from prunequest.flap.pruning.slicer import MLPSlicer
from prunequest.models import Qwen3Adapter
from prunequest.models.discovery import ArchitectureClass, CapabilityLevel, ModelInspector
from prunequest.models.registry import ModelRegistry
from prunequest.orchestrator.strategy import PruningStrategy, StrategyResolver
from prunequest.sweep.state import JointStateManager


@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_adapter(bias=False, pattern="full"):
    config = Qwen3Config(
        vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        attention_bias=bias, max_position_embeddings=64,
        use_sliding_window=pattern != "full", sliding_window=16 if pattern == "legacy_sliding" else 4,
        max_window_layers=3 if pattern == "single_sliding" else 2,
    )
    # Use only native fields. Transformers 4.51 has no layer_types or cached flag.
    if pattern in ("mixed", "single_sliding") and not hasattr(config, "layer_types"):
        pytest.skip("Native mixed-attention masks require later Transformers than 4.51")
    if pattern == "legacy_sliding" and hasattr(config, "layer_types"):
        pytest.skip("Legacy sliding boundary test specifically covers native Transformers 4.51")
    config._attn_implementation = "eager"
    adapter = Qwen3Adapter("synthetic-qwen3", device="cpu", torch_dtype="float32")
    adapter.model = Qwen3ForCausalLM(config).eval()
    return adapter


def assert_consistent(model):
    layers = model.model.layers
    assert model.config.num_hidden_layers == len(layers)
    for idx, layer in enumerate(layers):
        assert layer.self_attn.layer_idx == idx
    if hasattr(model.config, "layer_types"):
        assert len(model.config.layer_types) == len(layers)
        # 4.57 stores the type on the decoder layer; current Transformers
        # stores it on self_attn. Check the native representation in either case.
        assert model.config.layer_types == [
            getattr(layer, "attention_type", getattr(layer.self_attn, "layer_type", None))
            for layer in layers
        ]
        if hasattr(model.model, "has_sliding_layers"):
            assert model.model.has_sliding_layers == ("sliding_attention" in model.config.layer_types)


@torch.no_grad()
def assert_cached_forward(model):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    logits = model(ids, use_cache=False).logits
    assert logits.shape == (1, 6, model.config.vocab_size)
    assert torch.isfinite(logits).all()
    prefix = model(ids[:, :-1], use_cache=True)
    decoded = model(ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
    torch.testing.assert_close(decoded.logits[:, -1], logits[:, -1], rtol=1e-5, atol=1e-6)
    return logits


def snapshot(model):
    return (
        deepcopy(model.config.to_dict()),
        {k: v.clone() for k, v in model.state_dict().items()},
        list(model.model.layers),
        assert_cached_forward(model),
    )


def assert_restored(model, before):
    config, weights, layers, logits = before
    assert model.config.to_dict() == config
    assert list(model.model.layers) == layers
    assert model.state_dict().keys() == weights.keys()
    for key, weight in model.state_dict().items():
        torch.testing.assert_close(weight, weights[key], rtol=0, atol=0)
    assert_consistent(model)
    torch.testing.assert_close(assert_cached_forward(model), logits, rtol=0, atol=0)


def uniform_plan(model):
    scores = {i: torch.arange(layer.mlp.gate_proj.out_features).float()
              for i, layer in enumerate(model.model.layers)}
    return PruningAllocator.allocate_uniform(scores, 0.5)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("pattern", ["full", "mixed", "single_sliding", "legacy_sliding"])
def test_depth_width_checkpoint_reload(tmp_path, bias, pattern):
    adapter = make_adapter(bias, pattern)
    model = adapter.model
    assert adapter.get_metadata().architecture == "Qwen3ForCausalLM"
    assert adapter.get_metadata().num_layers == 4
    original_layers = list(adapter.get_layers())
    removed = sum(p.numel() for p in original_layers[1].parameters())
    before, after = adapter.prune_layer(1)
    assert before - after == removed
    assert list(adapter.get_layers()) == [original_layers[i] for i in (0, 2, 3)]
    assert_consistent(model)
    assert_cached_forward(model)

    attention = {k: v.clone() for k, v in model.state_dict().items() if ".self_attn." in k}
    mlp_weights = [(layer.mlp.gate_proj.weight.clone(), layer.mlp.up_proj.weight.clone(),
                    layer.mlp.down_proj.weight.clone()) for layer in adapter.get_layers()]
    plan = uniform_plan(model)
    result = MLPSlicer.apply_plan(model, plan)
    assert result["total_params_removed"] == 3 * 3 * 32 * 32
    assert model.config.intermediate_size == 32
    for i, layer in enumerate(adapter.get_layers()):
        keep = plan.keep_indices[i]
        for projection, expected in zip(
            (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj),
            (mlp_weights[i][0][keep], mlp_weights[i][1][keep], mlp_weights[i][2][:, keep]),
        ):
            torch.testing.assert_close(projection.weight, expected, rtol=0, atol=0)
            assert projection.bias is None
        attn = layer.self_attn
        assert attn.head_dim == 16 != model.config.hidden_size // model.config.num_attention_heads
        assert attn.q_norm.weight.shape == attn.k_norm.weight.shape == (16,)
        for projection in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
            assert (projection.bias is not None) == bias
    for key, weight in attention.items():
        torch.testing.assert_close(model.state_dict()[key], weight, rtol=0, atol=0)
    expected_logits = assert_cached_forward(model)
    assert adapter.validate_architecture() == (True, None)
    adapter.save_checkpoint(str(tmp_path))
    reloaded, info = AutoModelForCausalLM.from_pretrained(
        tmp_path, local_files_only=True, attn_implementation="eager", output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info[key]
    assert_consistent(reloaded)
    assert reloaded.config.intermediate_size == 32
    for key, weight in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], weight, rtol=0, atol=0)
    torch.testing.assert_close(assert_cached_forward(reloaded), expected_logits, rtol=0, atol=0)


@pytest.mark.parametrize("pattern", ["full", "mixed", "single_sliding", "legacy_sliding"])
@pytest.mark.parametrize("rollback", ["ablation", "exception", "controller", "joint", "mlp"])
def test_exact_rollback(pattern, rollback):
    adapter = make_adapter(bias=True, pattern=pattern)
    model = adapter.model
    before = snapshot(model)
    idx = 3  # Includes removing the last sliding layer.
    if rollback in ("ablation", "exception"):
        try:
            with adapter.temporary_ablation("layer", idx):
                assert_consistent(model)
                assert_cached_forward(model)
                if pattern == "single_sliding":
                    assert model.model.has_sliding_layers is False
                if rollback == "exception":
                    raise RuntimeError("synthetic evaluation failure")
        except RuntimeError as exc:
            assert rollback == "exception" and str(exc) == "synthetic evaluation failure"
    elif rollback == "controller":
        layer_type = model.config.layer_types[idx] if hasattr(model.config, "layer_types") else None
        layer = adapter.get_layers()[idx]
        adapter.prune_layer(idx)
        assert_consistent(model)
        assert_cached_forward(model)
        # Exercise the same method used by every SearchController rejection path.
        SearchController._rollback_layer(SimpleNamespace(adapter=adapter), idx, layer, layer_type)
    else:
        active = {i: list(range(64)) for i in range(4)}
        if rollback == "joint":
            backup = JointStateManager.backup_state(model, active)
            JointStateManager.apply_joint_candidate(model, idx, uniform_plan(model), active)
            assert_consistent(model)
            assert_cached_forward(model)
            JointStateManager.restore_state(model, backup, active)
        else:
            backup = PruningStateManager.backup_mlp_weights(model, active)
            MLPSlicer.apply_plan(model, uniform_plan(model), active)
            assert_cached_forward(model)
            PruningStateManager.restore_mlp_weights(model, backup, active)
        assert active == {i: list(range(64)) for i in range(4)}
    assert_restored(model, before)


@pytest.mark.parametrize("max_window_layers", [2, 8])
def test_native_451_sliding_boundary_restore_and_reload(tmp_path, max_window_layers):
    config = Qwen3Config(
        vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        use_sliding_window=True, sliding_window=16, max_window_layers=max_window_layers,
    )
    if hasattr(config, "layer_types"):
        pytest.skip("Legacy sliding boundary test specifically covers native Transformers 4.51")
    config._attn_implementation = "eager"
    adapter = Qwen3Adapter("synthetic-qwen3", device="cpu", torch_dtype="float32")
    adapter.model = Qwen3ForCausalLM(config).eval()
    before = snapshot(adapter.model)
    with adapter.temporary_ablation("layer", 0):
        assert config.max_window_layers == (1 if max_window_layers == 2 else 8)
        assert_cached_forward(adapter.model)
    assert_restored(adapter.model, before)
    adapter.prune_layer(0)
    assert config.max_window_layers == (1 if max_window_layers == 2 else 8)
    adapter.save_checkpoint(str(tmp_path))
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True, attn_implementation="eager")
    assert [layer.self_attn.sliding_window for layer in reloaded.model.layers] == (
        [None, 16, 16] if max_window_layers == 2 else [None, None, None]
    )
    torch.testing.assert_close(assert_cached_forward(reloaded), assert_cached_forward(adapter.model), rtol=0, atol=0)


@pytest.mark.parametrize("strategy", list(PruningStrategy))
def test_dense_discovery_registry_and_strategy(strategy):
    config = Qwen3Config()
    with patch("transformers.AutoConfig.from_pretrained", return_value=config):
        report = ModelInspector.inspect("org/arbitrary-name")
        assert report.descriptor.architecture_class == ArchitectureClass.DECODER_ONLY_DENSE
        assert report.capability_level == CapabilityLevel.LEVEL_2_EXPERIMENTAL_PRUNING
        assert report.adapter_name == "qwen3"
        assert set(report.supported_operations) == {"layer_pruning", "block_influence_scoring", "mlp_width_pruning"}
        for registry in (ModelRegistry, FLAPRegistry):
            assert registry.resolve_adapter_class("org/arbitrary-name") is Qwen3Adapter
            adapter = registry.create_adapter("org/arbitrary-name", device="cpu", torch_dtype="float32",
                                              trust_remote_code=True)
            assert isinstance(adapter, Qwen3Adapter)
            assert adapter.model is None and adapter.trust_remote_code is True
        info = ArchitectureInspector.inspect("org/arbitrary-name")
        assert info.is_supported and info.mlp_type == "swiglu"
        assert (info.gate_proj_name, info.up_proj_name, info.down_proj_name) == ("gate_proj", "up_proj", "down_proj")
        assert info.has_down_proj_bias is False
        selected, reason, _ = StrategyResolver.resolve("org/arbitrary-name", strategy)
        assert selected == (PruningStrategy.JOINT if strategy == PruningStrategy.AUTO else strategy)
        assert "experimental" in reason.lower()


@pytest.mark.parametrize("architectures", [[], ["Qwen3ForCausalLM"], ["Qwen3MoeForCausalLM"]])
def test_moe_rejected_before_dense_fallback_and_loading(architectures, tmp_path):
    # No expert counts: model_type alone must win over misleading dense names.
    config = SimpleNamespace(model_type="qwen3_moe", architectures=architectures)
    model_id = "Qwen/Qwen3-dense-looking-name"
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=config),
        patch("transformers.AutoModelForCausalLM.from_pretrained") as load,
        patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
        patch.object(Qwen3Adapter, "__init__", side_effect=AssertionError("dense fallback reached")),
    ):
        report = ModelInspector.inspect(model_id)
        assert report.descriptor.is_moe
        assert report.descriptor.architecture_class == ArchitectureClass.DECODER_ONLY_MOE
        assert report.capability_level == CapabilityLevel.LEVEL_1_EVALUATION
        assert report.adapter_name is None and report.supported_operations == []
        assert ArchitectureInspector.inspect(model_id).is_supported is False
        for registry in (ModelRegistry, FLAPRegistry):
            for method in (registry.get_adapter, registry.create_adapter, registry.resolve_adapter_class):
                with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
                    method(model_id)
        for strategy in PruningStrategy:
            with pytest.raises(ValueError, match="Mixture-of-Experts"):
                StrategyResolver.resolve(model_id, strategy)
        from prunequest.flap.config import FLAPConfig
        from prunequest.flap.core.optimizer import FLAPOptimizer
        from prunequest.sweep.config import JointSweepConfig
        from prunequest.sweep.optimizer import JointIncrementalOptimizer

        for config_cls, optimizer_cls in ((FLAPConfig, FLAPOptimizer), (JointSweepConfig, JointIncrementalOptimizer)):
            cfg = config_cls(output_dir=str(tmp_path / optimizer_cls.__name__))
            cfg.model.model_id = model_id
            cfg.model.device = "cpu"
            with pytest.raises(ModelAdapterError, match="unsupported or non-prunable"):
                optimizer_cls(cfg).initialize()
        load.assert_not_called()
        tokenizer.assert_not_called()


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-dense", "Qwen/Qwen3-moe", "Qwen/Qwen3-Next"])
def test_unreadable_qwen3_config_rejected_before_fallback_and_loading(model_id, tmp_path):
    from prunequest.flap.config import FLAPConfig
    from prunequest.flap.core.optimizer import FLAPOptimizer
    from prunequest.sweep.config import JointSweepConfig
    from prunequest.sweep.optimizer import JointIncrementalOptimizer

    with (
        patch("transformers.AutoConfig.from_pretrained", side_effect=OSError("configuration unavailable")),
        patch("transformers.AutoModelForCausalLM.from_pretrained") as load,
        patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
        patch.object(Qwen3Adapter, "__init__", side_effect=AssertionError("dense fallback reached")),
    ):
        for registry in (ModelRegistry, FLAPRegistry):
            for method in (registry.get_adapter, registry.create_adapter, registry.resolve_adapter_class):
                with pytest.raises(ModelAdapterError, match="successfully inspected dense qwen3 configuration"):
                    method(model_id)
        with pytest.raises(ValueError, match="configuration unavailable"):
            ArchitectureInspector.inspect(model_id)
        for strategy in PruningStrategy:
            with pytest.raises(ValueError, match="configuration unavailable"):
                StrategyResolver.resolve(model_id, strategy)
        for config_cls, optimizer_cls in ((FLAPConfig, FLAPOptimizer), (JointSweepConfig, JointIncrementalOptimizer)):
            cfg = config_cls(output_dir=str(tmp_path / optimizer_cls.__name__))
            cfg.model.model_id = model_id
            cfg.model.device = "cpu"
            with pytest.raises(ModelAdapterError, match="successfully inspected dense qwen3 configuration"):
                optimizer_cls(cfg).initialize()
        load.assert_not_called()
        tokenizer.assert_not_called()


@pytest.mark.parametrize("pattern", ["full", "mixed", "single_sliding"])
def test_pruning_preserves_native_attention_types(pattern):
    adapter = make_adapter(pattern=pattern)
    original_types = list(adapter.model.config.layer_types) if hasattr(adapter.model.config, "layer_types") else None
    with adapter.temporary_ablation("layer", 0):
        assert_consistent(adapter.model)
        assert_cached_forward(adapter.model)
        if original_types is not None:
            assert adapter.model.config.layer_types == original_types[1:]
    assert_consistent(adapter.model)
    if original_types is not None:
        assert adapter.model.config.layer_types == original_types


def prepare_optimizer(tmp_path, monkeypatch, engine):
    from prunequest.flap.config import FLAPConfig
    from prunequest.flap.core.optimizer import FLAPOptimizer
    from prunequest.sweep.config import JointSweepConfig
    from prunequest.sweep.optimizer import JointIncrementalOptimizer

    cfg_cls, opt_cls = (FLAPConfig, FLAPOptimizer) if engine == "flap" else (JointSweepConfig, JointIncrementalOptimizer)
    cfg = cfg_cls(output_dir=str(tmp_path))
    cfg.model.model_id = "synthetic-qwen3"
    cfg.model.device = "cpu"
    cfg.model.torch_dtype = "float32"
    if engine == "flap":
        cfg.pruning.initial_step_ratio = cfg.pruning.maximum_total_ratio = 0.5
        cfg.pruning.max_candidate_evaluations = 1
    else:
        cfg.pruning.initial_flap_ratio = cfg.pruning.maximum_total_flap_ratio = 0.5
        cfg.pruning.min_remaining_layers = 2
        cfg.pruning.max_iterations = 1
    optimizer = opt_cls(cfg)
    pattern = "single_sliding" if hasattr(Qwen3Config(), "layer_types") else "full"
    optimizer.adapter = make_adapter(bias=True, pattern=pattern)
    optimizer.model = optimizer.adapter.model
    optimizer.tokenizer = None
    optimizer.baseline_params = optimizer.adapter.count_parameters()
    optimizer.baseline_accuracy = optimizer.baseline_loss = 1.0
    optimizer.active_channels = {i: list(range(64)) for i in range(4)}
    scores = {i: torch.arange(64).float() for i in range(4)}
    means = {i: torch.ones(64) for i in range(4)}
    if engine == "flap":
        optimizer.importance_scores = scores
        optimizer.activation_means = means
        optimizer.splits = {"screening": [object()], "acceptance": [object()]}
        monkeypatch.setattr(optimizer, "initialize", lambda: None)
        monkeypatch.setattr(optimizer, "establish_baseline", lambda: None)
        monkeypatch.setattr(optimizer, "run_profiling", lambda: None)
    else:
        optimizer.cached_flap_scores = {} if engine == "joint_block" else scores
        optimizer.cached_flap_stats = {i: SimpleNamespace(mean=m) for i, m in means.items()}
        optimizer.cached_block_scores = [{"layer_idx": 3, "score": 0.1}]
        optimizer.screening_samples = optimizer.acceptance_samples = [object()]
        optimizer.profiles_valid = True
        monkeypatch.setattr(optimizer, "_refresh_profiles", lambda: None)
    return optimizer


@pytest.mark.parametrize("engine,stage", [
    ("flap", "accept"), ("flap", "screen"), ("flap", "retention"), ("flap", "reload"),
    ("joint", "accept"), ("joint", "screen"), ("joint", "retention"),
    ("joint_block", "accept"), ("joint_block", "screen"), ("joint_block", "retention"),
])
def test_execution_paths_and_rollback(tmp_path, monkeypatch, engine, stage):
    from prunequest.benchmarks.base import EvaluationResult
    from prunequest.flap.evaluation.base import EvaluationResult as ScreeningResult

    opt = prepare_optimizer(tmp_path, monkeypatch, engine)
    before = snapshot(opt.model)
    original_active = deepcopy(opt.active_channels)
    weights_by_layer = {id(layer): {k: v.clone() for k, v in layer.self_attn.state_dict().items()}
                        for layer in before[2]}
    checked_checkpoints = []

    def validate(path, **kwargs):
        if path == "unpruned_baseline":
            return True, "synthetic baseline"
        reloaded, info = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="eager", output_loading_info=True,
        )
        assert not any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
        assert_consistent(reloaded)
        assert_cached_forward(reloaded)
        assert all(layer.mlp.down_proj.bias is None for layer in reloaded.model.layers)
        checked_checkpoints.append(path)
        return stage != "reload", "synthetic reload rejection" if stage == "reload" else "OK"

    monkeypatch.setattr("prunequest.export.validation.CheckpointValidator.validate", validate)

    def screening(*args, **kwargs):
        assert_consistent(opt.model)
        assert_cached_forward(opt.model)
        assert all(layer.mlp.down_proj.bias is None for layer in opt.model.model.layers)
        return ScreeningResult(total=1, correct=1, accuracy=1.0, loss=10.0 if stage == "screen" else 1.0)

    monkeypatch.setattr("prunequest.flap.evaluation.screening.ProxyScreeningEvaluator.evaluate_loss", screening)
    monkeypatch.setattr(opt, "_evaluate_benchmark", lambda: EvaluationResult(
        total=1, correct=0 if stage == "retention" else 1, accuracy=0.0 if stage == "retention" else 1.0,
    ))
    with patch("prunequest.flap.pruning.attention_slicer.AttentionHeadScorer.score_kv_groups") as score_heads:
        opt.optimize(resume=False)
        score_heads.assert_not_called()
    records = opt.tracker.get_all_records() if engine == "flap" else opt.tracker.records
    expected_status = {
        "accept": "accepted", "screen": "rejected_screening" if engine == "flap" else "rejected_screen",
        "retention": "rejected_retention", "reload": "rejected_reload",
    }[stage]
    assert any(record["status"] == expected_status for record in records)
    if engine == "joint" and stage != "accept":
        assert {record["action_type"] for record in records if record["status"] == expected_status} == {
            "joint", "flap_only",
        }
    if engine == "joint_block" and stage != "accept":
        assert {record["action_type"] for record in records if record["status"] == expected_status} == {"block_only"}
    if stage == "reload":
        assert checked_checkpoints
    if stage == "accept":
        assert checked_checkpoints
        assert len(opt.model.model.layers) == (4 if engine == "flap" else 3)
        assert opt.model.config.intermediate_size == (64 if engine == "joint_block" else 32)
        assert_consistent(opt.model)
        assert_cached_forward(opt.model)
    else:
        assert_restored(opt.model, before)
        assert opt.active_channels == original_active
    # Depth and width pruning must leave every surviving attention tensor intact.
    for layer in opt.model.model.layers:
        for key, weight in layer.self_attn.state_dict().items():
            torch.testing.assert_close(weight, weights_by_layer[id(layer)][key], rtol=0, atol=0)
    assert opt.model.config.num_attention_heads == 4 and opt.model.config.num_key_value_heads == 2


@pytest.mark.parametrize("engine", ["flap", "joint"])
def test_execution_rejects_unreloadable_mlp_bias(tmp_path, monkeypatch, engine):
    opt = prepare_optimizer(tmp_path, monkeypatch, engine)
    opt.config.flap.compensation = "bias"
    before = snapshot(opt.model)
    active = deepcopy(opt.active_channels)
    with pytest.raises(ValueError, match="Qwen3 dense MLP bias compensation is unsupported"):
        opt.optimize(resume=False)
    assert_restored(opt.model, before)
    assert opt.active_channels == active


def test_execution_rejects_attention_opt_in(tmp_path, monkeypatch):
    opt = prepare_optimizer(tmp_path, monkeypatch, "joint")
    opt.config.pruning.enable_attention_pruning = True
    before = snapshot(opt.model)
    with patch("prunequest.flap.pruning.attention_slicer.AttentionHeadScorer.score_kv_groups") as score_heads:
        with pytest.raises(ValueError, match="Qwen3 dense Level 2 support excludes attention-head pruning"):
            opt.optimize(resume=False)
        score_heads.assert_not_called()
    assert_restored(opt.model, before)


@pytest.mark.parametrize("stage", ["architecture", "retention", "reload"])
def test_controller_rejection_restores_native_state(tmp_path, monkeypatch, stage):
    from prunequest.benchmarks.base import EvaluationResult
    from prunequest.config import PruneQuestConfig

    pattern = "single_sliding" if hasattr(Qwen3Config(), "layer_types") else "full"
    adapter = make_adapter(bias=True, pattern=pattern)
    before = snapshot(adapter.model)
    cfg = PruneQuestConfig(output_dir=str(tmp_path))
    cfg.pruning.max_iterations = cfg.pruning.max_candidates = 1
    cfg.benchmark.split = "dev"
    benchmark = MagicMock()
    benchmark.name = "gsm8k"
    benchmark.metric_name = "accuracy"
    benchmark.metric_direction = "higher"
    benchmark.data_splits = {"calibration": [], "screening": [], "dev": []}

    def evaluate(**kwargs):
        assert_consistent(adapter.model)
        assert_cached_forward(adapter.model)
        accuracy = 0.0 if stage == "retention" and kwargs["split_name"] == "dev" else 1.0
        return EvaluationResult(total=1, correct=int(accuracy), accuracy=accuracy)

    benchmark.evaluate.side_effect = evaluate
    controller = SearchController(cfg, adapter=adapter, benchmarks=[benchmark])
    controller.baseline_accuracy = 1.0
    controller.baseline_params = adapter.count_parameters()
    monkeypatch.setattr(controller.pruner, "analyze", lambda **kwargs: {
        "layer_rankings": [{"layer_idx": 3, "score": 0.1}],
    })
    if stage == "architecture":
        monkeypatch.setattr(adapter, "validate_architecture", lambda: (False, "synthetic rejection"))
    else:
        def validate_checkpoint(path, **kwargs):
            reloaded = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, attn_implementation="eager")
            assert_consistent(reloaded)
            assert_cached_forward(reloaded)
            return False, "synthetic reload rejection"

        monkeypatch.setattr("prunequest.export.validation.SubprocessValidator.validate_checkpoint", validate_checkpoint)
    result = controller.run()
    expected_status = {
        "architecture": "all_candidates_failed_validation", "retention": "retention_constraint_failed",
        "reload": "checkpoint_validation_failed",
    }[stage]
    assert expected_status in result["status"]
    assert_restored(adapter.model, before)
