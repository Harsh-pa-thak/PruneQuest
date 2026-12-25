"""Regression tests for #131 (recovery distillation), #132 (quantization export), and #133 (baseline cache reuse)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from pydantic import ValidationError
from transformers import LlamaConfig, LlamaForCausalLM

from prunequest.benchmarks.cache import BaselineCache
from prunequest.export.quantize import QuantizationConfig, QuantizedExporter
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.recovery import RecoveryConfig, RecoveryTrainer


class _PaddedTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self, real_len: int = 3, total_len: int = 6):
        self.real_len = real_len
        self.total_len = total_len

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=32):
        batch = [texts] if isinstance(texts, str) else list(texts)
        input_ids = torch.full((len(batch), self.total_len), 5, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        attention_mask[:, : self.real_len] = 1
        return SimpleNamespace(
            input_ids=input_ids,
            attention_mask=attention_mask,
            to=lambda dev: {"input_ids": input_ids, "attention_mask": attention_mask},
        )


class _ConstantShiftTeacher(torch.nn.Module):
    """Returns logits identical to student except on padded positions (where logits diverge sharply)."""

    def __init__(self, vocab_size: int, pad_start: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_start = pad_start
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask=None):
        bsz, seqlen = input_ids.shape
        logits = torch.zeros(bsz, seqlen, self.vocab_size, device=input_ids.device)
        # Huge spike on padded positions only.
        if self.pad_start < seqlen:
            logits[:, self.pad_start :, 0] = 50.0
        return SimpleNamespace(logits=logits)


def _tiny_llama():
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg)


# ---- #131: Recovery distillation ----


def test_recovery_config_rejects_invalid_method():
    with pytest.raises(ValidationError, match="Unsupported recovery method"):
        RecoveryConfig(enabled=True, method="sft_invalid")


def test_distillation_requires_teacher_model():
    student = _tiny_llama()
    tok = _PaddedTokenizer()
    cfg = RecoveryConfig(enabled=True, method="distillation", max_steps=1)
    with pytest.raises(ValueError, match="requires a teacher_model"):
        RecoveryTrainer.recover(student, tok, ["hello"], cfg, teacher_model=None, device="cpu")


def test_distillation_masks_padded_tokens_from_kl():
    # Two runs with identical valid tokens (real_len=3), one with 0 padding and one with 12 padding tokens
    # carrying huge teacher logits spikes. Masked per-token KL must produce matching loss.
    torch.manual_seed(0)
    s1 = _tiny_llama()
    torch.manual_seed(0)
    s2 = _tiny_llama()

    tok_short = _PaddedTokenizer(real_len=3, total_len=3)
    tok_padded = _PaddedTokenizer(real_len=3, total_len=15)
    t_short = _ConstantShiftTeacher(vocab_size=32, pad_start=3)
    t_padded = _ConstantShiftTeacher(vocab_size=32, pad_start=3)

    cfg = RecoveryConfig(enabled=True, method="distillation", max_steps=1, distill_alpha=1.0, lora_dropout=0.0)
    with patch("prunequest.recovery.trainer.PEFT_AVAILABLE", False):
        r1 = RecoveryTrainer.recover(s1, tok_short, ["abc"], cfg, teacher_model=t_short, device="cpu")
        r2 = RecoveryTrainer.recover(s2, tok_padded, ["abc"], cfg, teacher_model=t_padded, device="cpu")

    assert r1.initial_loss == pytest.approx(r2.initial_loss, rel=1e-4, abs=1e-4)


def test_unified_optimizer_passes_teacher_for_distillation(tmp_path):
    run_dir = tmp_path / "run_distill"
    best_dir = run_dir / "best"
    best_dir.mkdir(parents=True)
    (best_dir / "config.json").write_text("{}", encoding="utf-8")

    mock_student = _tiny_llama()
    mock_teacher = _tiny_llama()
    mock_tok = MagicMock()

    mock_bench = MagicMock()
    mock_bench.load_data.return_value = {"recovery_reserved": ["sample"], "dev": ["sample"]}
    mock_bench.evaluate.return_value = SimpleNamespace(accuracy=0.8)

    mock_plan = SimpleNamespace(
        parameter_count=100,
        disk_sufficient=True,
        free_disk_gb=50.0,
        disk_needed_gb=1.0,
        output_dir=str(run_dir),
        strategy=MagicMock(value="block"),
        dataset_format=None,
        dataset_task_type=None,
        dataset_row_count=0,
        dataset_scorer=None,
        dataset_input_col=None,
        dataset_target_col=None,
        dataset_warnings=[],
    )
    mock_cfg = SimpleNamespace(
        output_dir=str(run_dir),
        reports_dir=str(run_dir / "reports"),
        model=SimpleNamespace(model_id="org/base", device="cpu", trust_remote_code=False),
        benchmark=SimpleNamespace(name="gsm8k", seed=42, split="dev", max_new_tokens=64, dev_size=8, screening_size=4),
        pruning=SimpleNamespace(retain=0.95),
        to_yaml=lambda path: Path(path).write_text("model: {}\n", encoding="utf-8"),
    )

    mock_controller = MagicMock()
    mock_controller.tracker.get_baseline.return_value = None
    mock_controller.baseline_accuracy = 0.8
    mock_controller.baseline_params = 100
    mock_controller.run.return_value = {
        "status": "completed",
        "best_checkpoint": str(best_dir),
        "original_params": 100,
        "final_params": 80,
        "baseline_accuracy": 0.8,
        "final_accuracy": 0.75,
        "iterations_completed": 1,
    }

    from prunequest.orchestrator.strategy import PruningStrategy
    from prunequest.orchestrator.presets import get_preset_config

    captured = {}

    def fake_recover(model, tokenizer, samples, config, teacher_model=None, device="cpu"):
        captured["teacher_model"] = teacher_model
        captured["method"] = config.method
        return SimpleNamespace(
            model=model,
            steps_completed=1,
            initial_loss=1.0,
            final_loss=0.8,
            method=config.method,
            merged=False,
        )

    def fake_from_pretrained(path, trust_remote_code=False):
        return mock_teacher if path == "org/base" else mock_student

    with patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=mock_plan), \
         patch("prunequest.orchestrator.optimizer.AutoConfigBuilder.build", return_value=(mock_cfg, PruningStrategy.BLOCK, get_preset_config("quick"), "cpu", str(run_dir))), \
         patch("prunequest.core.controller.SearchController", return_value=mock_controller), \
         patch("prunequest.orchestrator.optimizer.CheckpointValidator.validate", return_value=(True, "ok")), \
         patch("prunequest.benchmarks.registry.BenchmarkRegistry.get_benchmark", return_value=mock_bench), \
         patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok), \
         patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=fake_from_pretrained), \
         patch("prunequest.recovery.RecoveryTrainer.recover", side_effect=fake_recover), \
         patch("prunequest.export.checkpoint.CheckpointExporter.export_model"), \
         patch("prunequest.orchestrator.optimizer.UnifiedReportGenerator.generate_all_reports", return_value={}):
        res = UnifiedOptimizer.optimize(
            model="org/base",
            output=str(run_dir),
            device="cpu",
            strategy="block",
            preset="quick",
            recover=True,
            recover_method="distillation",
            recover_steps=1,
            no_progress=True,
        )

    assert captured["method"] == "distillation"
    assert captured["teacher_model"] is mock_teacher
    assert res.status == "completed"


# ---- #132: Quantization export ----


def test_quantization_config_rejects_invalid_compute_dtype():
    with pytest.raises(ValidationError, match="Unsupported compute_dtype"):
        QuantizationConfig(method="bnb-4bit", compute_dtype="fp16")


def test_export_quantized_bnb_8bit_records_effective_bits(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "out_8bit"

    mock_model = MagicMock()
    mock_tok = MagicMock()

    with patch.object(QuantizedExporter, "_has_module", return_value=True), \
         patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model), \
         patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok):
        QuantizedExporter.export_quantized(
            str(ckpt_dir),
            str(out_dir),
            QuantizationConfig(method="bnb-8bit", bits=4, verify_smoke=False),
            device="cpu",
        )

    meta = json.loads((out_dir / "quantization_metadata.json").read_text(encoding="utf-8"))
    assert meta["method"] == "bnb-8bit"
    assert meta["bits"] == 8
    assert meta["compute_dtype"] is None


def test_export_quantized_gptq_requires_and_passes_calibration(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "out_gptq"

    with patch.object(QuantizedExporter, "_has_module", return_value=True):
        with pytest.raises(ValueError, match="GPTQ quantization requires calibration"):
            QuantizedExporter.export_quantized(
                str(ckpt_dir),
                str(out_dir),
                QuantizationConfig(method="gptq", verify_smoke=False),
                device="cpu",
            )

    captured_cfg = {}

    def fake_gptq_cfg(**kwargs):
        captured_cfg.update(kwargs)
        return SimpleNamespace(**kwargs)

    with patch.object(QuantizedExporter, "_has_module", return_value=True), \
         patch("transformers.GPTQConfig", side_effect=fake_gptq_cfg), \
         patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MagicMock()), \
         patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()):
        QuantizedExporter.export_quantized(
            str(ckpt_dir),
            str(out_dir),
            QuantizationConfig(method="gptq", bits=4, group_size=64, verify_smoke=False),
            device="cpu",
            calibration_samples=["calib one", "calib two"],
        )

    assert captured_cfg["dataset"] == ["calib one", "calib two"]
    assert captured_cfg["group_size"] == 64


def test_export_quantized_awq_uses_autoawq_quantize_flow(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "out_awq"

    with patch.object(QuantizedExporter, "_has_module", return_value=True):
        with pytest.raises(ValueError, match="AWQ quantization requires calibration"):
            QuantizedExporter.export_quantized(
                str(ckpt_dir),
                str(out_dir),
                QuantizationConfig(method="awq", verify_smoke=False),
                device="cpu",
            )

    mock_awq_model = MagicMock()
    fake_awq_mod = SimpleNamespace(
        AutoAWQForCausalLM=SimpleNamespace(from_pretrained=MagicMock(return_value=mock_awq_model))
    )
    mock_tok = MagicMock()

    with patch.object(QuantizedExporter, "_has_module", return_value=True), \
         patch.dict("sys.modules", {"awq": fake_awq_mod}), \
         patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok):
        res = QuantizedExporter.export_quantized(
            str(ckpt_dir),
            str(out_dir),
            QuantizationConfig(method="awq", bits=4, group_size=128, verify_smoke=False),
            device="cpu",
            calibration_samples=["hello awq"],
        )

    assert res.method == "awq"
    mock_awq_model.quantize.assert_called_once()
    assert mock_awq_model.quantize.call_args.kwargs["calib_data"] == ["hello awq"]
    mock_awq_model.save_quantized.assert_called_once_with(str(out_dir))
    mock_tok.save_pretrained.assert_called_once_with(str(out_dir))


# ---- #133: BaselineCache reuse ----


def test_baseline_cache_local_revision_and_dataset_fingerprint(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cfg_file = model_dir / "config.json"
    cfg_file.write_text('{"hidden_size": 16}', encoding="utf-8")
    rev1 = BaselineCache.resolve_model_revision(str(model_dir))
    cfg_file.write_text('{"hidden_size": 32}', encoding="utf-8")
    rev2 = BaselineCache.resolve_model_revision(str(model_dir))
    assert rev1 != rev2

    ds = tmp_path / "data.jsonl"
    ds.write_text('{"q":"a","a":"b"}\n', encoding="utf-8")
    fp1 = BaselineCache.fingerprint_file_or_value(str(ds))
    ds.write_text('{"q":"c","a":"d"}\n', encoding="utf-8")
    fp2 = BaselineCache.fingerprint_file_or_value(str(ds))
    assert fp1 != fp2

    k1 = BaselineCache.build_key("m", rev1, "m", "gsm8k", "dev", "default", 64, False, 0.0, 16, 42, dataset_fingerprint=fp1)
    k2 = BaselineCache.build_key("m", rev1, "m", "gsm8k", "dev", "default", 64, False, 0.0, 16, 42, dataset_fingerprint=fp2)
    assert k1 != k2


def test_unified_optimizer_reuses_cached_baseline_on_second_run(tmp_path, monkeypatch):
    cache_dir = tmp_path / "bcache"
    eval_calls = {"count": 0}
    orig_init = BaselineCache.__init__

    def _redirect_init(self, cache_dir_arg=None):
        orig_init(self, cache_dir=str(cache_dir))

    monkeypatch.setattr(BaselineCache, "__init__", _redirect_init)

    def _make_controller(run_dir):
        ctrl = MagicMock()
        ctrl.tracker.get_baseline.return_value = None
        ctrl.baseline_accuracy = None
        ctrl.baseline_params = 0

        def fake_run_baseline(cached_baseline=None):
            if cached_baseline is not None:
                ctrl.baseline_accuracy = cached_baseline["baseline_accuracy"]
                ctrl.baseline_params = cached_baseline["original_parameters"]
                return {"accuracy": ctrl.baseline_accuracy, "params_after": ctrl.baseline_params}
            eval_calls["count"] += 1
            ctrl.baseline_accuracy = 0.75
            ctrl.baseline_params = 1234
            return {"accuracy": 0.75, "params_after": 1234, "sample_size": 16, "num_correct": 12}

        ctrl.run_baseline.side_effect = fake_run_baseline
        ctrl.run.return_value = {
            "status": "completed",
            "best_checkpoint": None,
            "original_params": 1234,
            "final_params": 1234,
            "baseline_accuracy": 0.75,
            "final_accuracy": 0.75,
            "iterations_completed": 0,
        }
        return ctrl

    from prunequest.orchestrator.strategy import PruningStrategy
    from prunequest.orchestrator.presets import get_preset_config

    results = []
    for idx, seed in ((1, 42), (2, 42), (3, 99)):
        run_dir = tmp_path / f"run_{idx}"
        mock_plan = SimpleNamespace(
            parameter_count=1234,
            disk_sufficient=True,
            free_disk_gb=50.0,
            disk_needed_gb=1.0,
            output_dir=str(run_dir),
            strategy=PruningStrategy.BLOCK,
            dataset_format=None,
            dataset_task_type=None,
            dataset_row_count=0,
            dataset_scorer=None,
            dataset_input_col=None,
            dataset_target_col=None,
            dataset_warnings=[],
        )
        mock_cfg = SimpleNamespace(
            output_dir=str(run_dir),
            reports_dir=str(run_dir / "reports"),
            model=SimpleNamespace(model_id="org/m", device="cpu", trust_remote_code=False),
            benchmark=SimpleNamespace(name="gsm8k", seed=seed, split="dev", max_new_tokens=64, dev_size=16, screening_size=4),
            pruning=SimpleNamespace(retain=0.95),
            to_yaml=lambda path: Path(path).write_text("model: {}\n", encoding="utf-8"),
        )
        with patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=mock_plan), \
             patch("prunequest.orchestrator.optimizer.AutoConfigBuilder.build", return_value=(mock_cfg, PruningStrategy.BLOCK, get_preset_config("quick"), "cpu", str(run_dir))), \
             patch("prunequest.core.controller.SearchController", return_value=_make_controller(run_dir)), \
             patch("prunequest.orchestrator.optimizer.UnifiedReportGenerator.generate_all_reports", return_value={}):
            UnifiedOptimizer.optimize(
                model="org/m",
                output=str(run_dir),
                device="cpu",
                strategy="block",
                preset="quick",
                cache_baseline=True,
                no_progress=True,
            )
        results.append(json.loads((run_dir / "results.json").read_text(encoding="utf-8")))

    assert eval_calls["count"] == 2
    assert results[0]["baseline_cache"]["cache_hit"] is False
    assert results[1]["baseline_cache"]["cache_hit"] is True
    assert results[1]["baseline_accuracy"] == 0.75
    assert results[2]["baseline_cache"]["cache_hit"] is False
    assert results[2]["baseline_cache"]["cache_key"] != results[0]["baseline_cache"]["cache_key"]
