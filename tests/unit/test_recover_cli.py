"""Standalone recovery CLI coverage without pretrained weights or network access."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from typer.testing import CliRunner

from prunequest.benchmarks.base import BaseBenchmark, BenchmarkSample, EvaluationResult
from prunequest.cli import app
from prunequest.config import PruneQuestConfig
from prunequest.recovery import RecoveryResult
from prunequest.recovery import standalone as recovery


runner = CliRunner()


class TinyModel(torch.nn.Module):
    def __init__(self, vocab_size=4, target=True):
        super().__init__()
        self.embeddings = torch.nn.Embedding(vocab_size, 2)
        if target:
            self.q_proj = torch.nn.Linear(2, 2)

    def get_input_embeddings(self):
        return self.embeddings

    def get_output_embeddings(self):
        return self.embeddings

    def save_pretrained(self, path, safe_serialization=True):
        from safetensors.torch import save_file
        assert safe_serialization
        save_file(self.state_dict(), str(recovery.Path(path) / "model.safetensors"))
        (recovery.Path(path) / "config.json").write_text('{"model_type": "synthetic"}')


class TinyTokenizer:
    all_special_ids = [0]
    is_fast = False

    def get_vocab(self):
        return {"<pad>": 0, "hello": 1, "world": 2, "answer": 3}

    def save_pretrained(self, path):
        (recovery.Path(path) / "tokenizer.json").write_text(json.dumps(self.get_vocab()))


class RecoveryBenchmark(BaseBenchmark):
    def __init__(self):
        super().__init__(name="gsm8k")
        self.splits = {
            "recovery_reserved": [BenchmarkSample("r", "recovery question", "answer")],
            "calibration": [BenchmarkSample("c", "calibration question", "answer")],
            "dev": [BenchmarkSample("d", "dev question", "answer")],
        }
        self.evaluations = []

    def load_data(self):
        return self.splits

    def evaluate(self, **kwargs):
        self.evaluations.append(kwargs)
        return EvaluationResult(total=1, correct=1, accuracy=0.9)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


@pytest.fixture
def harness(tmp_path, monkeypatch):
    source = tmp_path / "student"
    source.mkdir()
    (source / "config.json").write_text("{}")
    model, tokenizer = TinyModel(), TinyTokenizer()
    benchmark = RecoveryBenchmark()
    loader = Mock(return_value=(model, tokenizer))
    recover = Mock(return_value=RecoveryResult(model, 2, 2.5, 1.5, "lora", True))
    registry = Mock(return_value=benchmark)
    monkeypatch.setattr(recovery, "_load_model", loader)
    monkeypatch.setattr(recovery.trainer, "PEFT_AVAILABLE", True)
    monkeypatch.setattr(recovery.RecoveryTrainer, "recover", recover)
    monkeypatch.setattr(recovery.BenchmarkRegistry, "get_benchmark", registry)
    return SimpleNamespace(
        source=source, output=tmp_path / "recovered", model=model, tokenizer=tokenizer,
        benchmark=benchmark, loader=loader, recover=recover, registry=registry,
    )


def invoke(harness, *args):
    return runner.invoke(app, [
        "recover", "--checkpoint", str(harness.source), "--output", str(harness.output),
        "--device", "cpu", *args,
    ], env={"COLUMNS": "180"})


def metadata(harness):
    provenance = json.loads((harness.output / "provenance.json").read_text())
    assert provenance == json.loads((harness.output / "prunequest_metadata.json").read_text())
    return provenance


def write_dataset(path, count=3):
    path.write_text("\n".join(json.dumps({"question": f"question {i}", "answer": str(i)}) for i in range(count)))
    return str(path)


def saved_run(harness, tmp_path, score=0.8, benchmark="gsm8k"):
    run_dir = tmp_path / "run"
    source = run_dir / "checkpoints" / "pareto_1"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    harness.source = source
    cfg = PruneQuestConfig()
    cfg.model.device = "cpu"
    cfg.benchmark.name = benchmark
    cfg.benchmark.seed = 7
    cfg.benchmark.sample_limit = 1
    cfg.benchmark.max_new_tokens = 24
    cfg.to_yaml(str(run_dir / "resolved_config.yaml"))
    (run_dir / "results.json").write_text(json.dumps({
        "model_id": "synthetic", "benchmark": benchmark, "baseline_accuracy": score,
        "benchmark_metric": "accuracy", "best_checkpoint": str(source),
    }))
    return run_dir


def test_recover_help():
    result = runner.invoke(app, ["recover", "--help"], env={"COLUMNS": "220"})
    assert result.exit_code == 0
    for option in (
        "checkpoint", "output", "teacher", "dataset", "benchmark", "method", "steps", "lr",
        "lora-r", "lora-alpha", "device", "distill-temperature", "eval-retention",
    ):
        assert f"--{option}" in result.stdout
    assert "recover" in runner.invoke(app, ["--help"]).stdout


def test_lora_options_export_and_source_provenance(harness):
    pruning = {"pruning_metadata": {"baseline_accuracy": 0.8, "removed_layers": [2]}}
    provenance = {"original_model": "original/model"}
    (harness.source / "prunequest_metadata.json").write_text(json.dumps(pruning))
    (harness.source / "provenance.json").write_text(json.dumps(provenance))
    result = invoke(harness, "--benchmark", "gsm8k", "--steps", "2", "--lr", "0.001", "--lora-r", "2", "--lora-alpha", "4")
    assert result.exit_code == 0, result.output
    harness.loader.assert_called_once_with(str(harness.source), local_only=True)
    call = harness.recover.call_args.kwargs
    assert call["samples"] == harness.benchmark.splits["recovery_reserved"]
    assert call["device"] == "cpu"
    assert call["teacher_model"] is None
    assert call["config"].max_steps == 2
    assert call["config"].learning_rate == 0.001
    assert call["config"].lora_r == 2
    assert call["config"].lora_alpha == 4
    payload = metadata(harness)
    assert payload["source_metadata"] == {"prunequest_metadata.json": pruning, "provenance.json": provenance}
    rec = payload["recovery"]
    assert rec["source_checkpoint"] == str(harness.source)
    assert rec["merged"] is True
    assert rec["steps_completed"] == 2
    assert rec["initial_loss"] == 2.5
    assert rec["final_loss"] == 1.5
    assert rec["training_backend"] == "lora"
    assert rec["config"]["batch_size"] == 1
    assert rec["dataset"]["split"] == "recovery_reserved"
    assert rec["prunequest_version"]
    assert rec["timestamp"]
    assert rec["evaluation"] is None
    assert (harness.output / "model.safetensors").is_file()
    assert (harness.output / "tokenizer.json").is_file()
    assert not (harness.output / "checkpoints").exists()
    assert json.loads((harness.source / "prunequest_metadata.json").read_text()) == pruning


def test_calibration_fallback(harness):
    harness.benchmark.splits["recovery_reserved"] = []
    assert invoke(harness, "--benchmark", "gsm8k").exit_code == 0
    assert metadata(harness)["recovery"]["dataset"]["split"] == "calibration"


def test_distillation_teacher_and_temperature(harness, monkeypatch):
    teacher = TinyModel()
    harness.loader.side_effect = [(harness.model, harness.tokenizer), (teacher, TinyTokenizer())]
    harness.recover.return_value = RecoveryResult(harness.model, 2, 2.5, 1.5, "distillation", False)
    monkeypatch.setattr(recovery.trainer, "PEFT_AVAILABLE", False)
    result = invoke(harness, "--benchmark", "gsm8k", "--method", "distillation", "--teacher", "teacher/model", "--distill-temperature", "3")
    assert result.exit_code == 0, result.output
    assert harness.recover.call_args.kwargs["teacher_model"] is teacher
    assert harness.recover.call_args.kwargs["config"].distill_temperature == 3
    harness.loader.assert_any_call("teacher/model")
    rec = metadata(harness)["recovery"]
    assert rec["training_backend"] == "full_fine_tuning"
    assert rec["teacher_model"] == "teacher/model"
    assert rec["merged"] is False
    assert "full_fine_tuning" in result.output


@pytest.mark.parametrize("mismatch", ["token_ids", "special_ids", "output_size"])
def test_incompatible_teacher_stops_before_training(harness, mismatch):
    teacher, tokenizer = TinyModel(5 if mismatch == "output_size" else 4), TinyTokenizer()
    if mismatch == "token_ids":
        tokenizer.get_vocab = lambda: {"<pad>": 0, "hello": 2, "world": 1, "answer": 3}
    if mismatch == "special_ids":
        tokenizer.all_special_ids = [1]
    harness.loader.side_effect = [(harness.model, harness.tokenizer), (teacher, tokenizer)]
    result = invoke(harness, "--benchmark", "gsm8k", "--method", "distillation", "--teacher", "teacher/model")
    assert result.exit_code != 0
    assert "Teacher" in result.output
    harness.recover.assert_not_called()
    assert not harness.output.exists()


def test_small_custom_dataset_uses_existing_normalization(harness, tmp_path):
    data = write_dataset(tmp_path / "training.jsonl")
    result = invoke(harness, "--dataset", data)
    assert result.exit_code == 0, result.output
    samples = harness.recover.call_args.kwargs["samples"]
    assert len(samples) == 3
    assert {sample.gold_answer for sample in samples} == {"0", "1", "2"}
    rec = metadata(harness)["recovery"]
    assert rec["dataset"]["num_samples"] == 3
    assert rec["dataset"]["fingerprint"]["seed"] == 42
    assert rec["dataset"]["fingerprint"]["partition_counts"]["dev"] == 0


def test_split_json_never_trains_on_test_rows(harness, tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({
        "train": [{"question": "training", "answer": "yes"}],
        "test": [{"question": "held-out", "answer": "no"}],
    }))
    result = invoke(harness, "--dataset", str(path))
    assert result.exit_code == 0, result.output
    assert [s.question for s in harness.recover.call_args.kwargs["samples"]] == ["training"]
    assert metadata(harness)["recovery"]["dataset"]["split"] == "train"


def test_huggingface_dataset_explicitly_selects_train(harness, monkeypatch):
    from prunequest.datasets.inspector import DatasetInspector
    inspection = DatasetInspector.inspect(write_dataset(harness.source.parent / "schema.jsonl"))
    inspector = Mock(return_value=inspection)
    reader = Mock(return_value=([{"question": "training", "answer": "yes"}], 1, ["test", "train"]))
    monkeypatch.setattr(recovery.DatasetInspector, "inspect", inspector)
    monkeypatch.setattr(recovery.DatasetSourceResolver, "read_preview_records", reader)
    result = invoke(harness, "--dataset", "org/training-data")
    assert result.exit_code == 0, result.output
    inspector.assert_called_once_with("org/training-data", split="train")
    assert all(call.args[0].split == "train" for call in reader.call_args_list)


def test_dataset_benchmark_alias_uses_calibration_not_preview(harness):
    result = invoke(harness, "--dataset", "gsm8k")
    assert result.exit_code == 0, result.output
    assert harness.recover.call_args.kwargs["samples"] == harness.benchmark.splits["recovery_reserved"]


@pytest.mark.parametrize("args, message", [
    ([], "Provide --dataset or --benchmark"),
    (["--benchmark", "gsm8k", "--method", "other"], "Unsupported recovery method"),
    (["--benchmark", "gsm8k", "--method", "distillation"], "--teacher is required"),
    (["--benchmark", "gsm8k", "--teacher", "teacher/model"], "only valid"),
    (["--dataset", "unused", "--eval-retention"], "requires --benchmark"),
    (["--benchmark", "gsm8k", "--steps", "0"], "Invalid value"),
    (["--benchmark", "gsm8k", "--lr", "0"], "greater than 0"),
    (["--benchmark", "gsm8k", "--lr", "inf"], "must be finite"),
    (["--benchmark", "gsm8k", "--lora-r", "0"], "Invalid value"),
    (["--benchmark", "gsm8k", "--lora-alpha", "0"], "Invalid value"),
    (["--benchmark", "gsm8k", "--distill-temperature", "0"], "greater than 0"),
])
def test_invalid_arguments_do_not_load_weights(harness, args, message):
    result = invoke(harness, *args)
    assert result.exit_code != 0
    assert message in result.output
    harness.loader.assert_not_called()
    harness.recover.assert_not_called()


def test_missing_peft_does_not_silently_full_fine_tune(harness, monkeypatch):
    monkeypatch.setattr(recovery.trainer, "PEFT_AVAILABLE", False)
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "prunequest[recovery]" in result.output
    harness.loader.assert_not_called()


def test_no_matching_lora_modules(harness):
    harness.loader.return_value = TinyModel(target=False), harness.tokenizer
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "No matching LoRA" in result.output
    harness.recover.assert_not_called()


@pytest.mark.parametrize("output", ["same", "child", "parent", "symlink", "populated", "file"])
def test_output_cannot_overwrite_checkpoint(harness, tmp_path, output):
    if output == "same":
        harness.output = harness.source
    elif output == "child":
        harness.output = harness.source / "recovered"
    elif output == "parent":
        harness.output = harness.source.parent
    elif output == "symlink":
        harness.output.symlink_to(harness.source, target_is_directory=True)
    elif output == "file":
        harness.output.write_text("existing")
    else:
        harness.output.mkdir()
        (harness.output / "keep").write_text("existing")
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "--output" in result.output
    harness.loader.assert_not_called()


def test_missing_checkpoint(harness):
    harness.source = harness.source / "missing"
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "existing Hugging Face checkpoint" in result.output
    harness.loader.assert_not_called()


def test_empty_training_split(harness):
    harness.benchmark.splits["recovery_reserved"] = []
    harness.benchmark.splits["calibration"] = []
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "no recovery_reserved or calibration" in result.output
    harness.loader.assert_not_called()


def test_optional_evaluation_without_baseline_still_records_score(harness, tmp_path):
    dataset = write_dataset(tmp_path / "training.jsonl")
    result = invoke(harness, "--dataset", dataset, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    evaluation = metadata(harness)["recovery"]["evaluation"]
    assert evaluation["score"] == 0.9
    assert evaluation["retention_pct"] is None
    assert evaluation["baseline_score"] is None
    assert "Retention unavailable" in result.output
    assert harness.benchmark.evaluations[0]["split_name"] == "dev"


def test_retention_restores_saved_baseline_protocol(harness, tmp_path):
    saved_run(harness, tmp_path)
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    harness.registry.assert_called_once_with("gsm8k", seed=7, max_new_tokens=24, batch_size=1, primary_metric=None)
    evaluation = metadata(harness)["recovery"]["evaluation"]
    assert evaluation["baseline_score"] == 0.8
    assert evaluation["retention_pct"] == pytest.approx(112.5)
    assert harness.benchmark.evaluations[0]["max_samples"] == 1


def test_acceptance_baseline_uses_controllers_sample_budget(harness, tmp_path):
    run = saved_run(harness, tmp_path)
    cfg = PruneQuestConfig.from_yaml(str(run / "resolved_config.yaml"))
    cfg.benchmark.split = "acceptance"
    cfg.benchmark.sample_limit = None
    cfg.benchmark.smoke_size = 3
    cfg.benchmark.dev_size = 512
    cfg.to_yaml(str(run / "resolved_config.yaml"))
    harness.benchmark.splits["acceptance"] = harness.benchmark.splits["dev"]
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    assert harness.benchmark.evaluations[0]["split_name"] == "acceptance"
    assert harness.benchmark.evaluations[0]["max_samples"] == 3


def test_flap_partition_settings_are_restored(harness, tmp_path):
    from prunequest.flap.config import FLAPConfig
    run = saved_run(harness, tmp_path)
    cfg = FLAPConfig()
    cfg.model.device = "cpu"
    cfg.calibration.num_samples = 8
    cfg.calibration.screening_samples = 4
    cfg.calibration.acceptance_samples = 6
    cfg.to_yaml(str(run / "resolved_config.yaml"))
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    assert harness.benchmark.partition_sizes == {"calibration": 8, "screening": 4, "dev": 6}
    assert harness.benchmark.evaluations[0]["max_samples"] == 6
    assert metadata(harness)["recovery"]["dataset"]["partitions"] == harness.benchmark.partition_sizes


def test_benchmark_dataset_alias_restores_training_partitions(harness, tmp_path):
    saved_run(harness, tmp_path)
    result = invoke(harness, "--dataset", "gsm8k")
    assert result.exit_code == 0, result.output
    harness.registry.assert_called_once_with("gsm8k", seed=7, max_new_tokens=24, batch_size=1, primary_metric=None)


def test_lower_is_better_retention_uses_metric_direction(harness, tmp_path):
    run = saved_run(harness, tmp_path, score=10)
    raw = json.loads((run / "results.json").read_text())
    raw["benchmark_metric"] = "perplexity"
    (run / "results.json").write_text(json.dumps(raw))
    harness.benchmark.metric_name = "perplexity"
    harness.benchmark.metric_direction = "lower"
    harness.benchmark.evaluate = Mock(return_value=EvaluationResult(total=1, correct=0, accuracy=8))
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    assert metadata(harness)["recovery"]["evaluation"]["retention_pct"] == 125


@pytest.mark.parametrize("problem", ["benchmark", "metric", "zero_baseline"])
def test_incomparable_baseline_never_produces_retention(harness, tmp_path, problem):
    run = saved_run(harness, tmp_path, score=0 if problem == "zero_baseline" else 0.8,
                    benchmark="other" if problem == "benchmark" else "gsm8k")
    if problem == "metric":
        data = json.loads((run / "results.json").read_text())
        data["benchmark_metric"] = "perplexity"
        (run / "results.json").write_text(json.dumps(data))
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    evaluation = metadata(harness)["recovery"]["evaluation"]
    assert evaluation["retention_pct"] is None
    assert evaluation["retention_unavailable_reason"]


def test_training_evaluation_overlap_rejected(harness):
    harness.benchmark.splits["dev"] = harness.benchmark.splits["recovery_reserved"]
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code != 0
    assert "overlap" in result.output
    harness.loader.assert_not_called()


def test_overlap_is_rejected_even_with_different_answers(harness):
    harness.benchmark.splits["dev"] = [BenchmarkSample("other", "RECOVERY   question", "different answer")]
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code != 0
    assert "overlap" in result.output
    harness.loader.assert_not_called()


def test_detached_recovered_checkpoint_keeps_original_baseline(harness, tmp_path):
    saved_run(harness, tmp_path)
    assert invoke(harness, "--benchmark", "gsm8k", "--eval-retention").exit_code == 0
    harness.source = harness.output
    harness.output = tmp_path / "recovered_again"
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    assert metadata(harness)["recovery"]["evaluation"]["baseline_score"] == 0.8


def test_manifest_embedded_results_are_usable(harness, tmp_path):
    run = saved_run(harness, tmp_path)
    results = json.loads((run / "results.json").read_text())
    (run / "manifest.json").write_text(json.dumps({"results": results}))
    (run / "results.json").unlink()
    result = invoke(harness, "--benchmark", "gsm8k", "--eval-retention")
    assert result.exit_code == 0, result.output
    evaluation = metadata(harness)["recovery"]["evaluation"]
    assert evaluation["retention_pct"] == pytest.approx(112.5)
    assert evaluation["protocol"]["baseline_source"].endswith("manifest.json")


def test_split_source_without_train_is_not_used(harness, tmp_path):
    path = tmp_path / "test_only.json"
    path.write_text(json.dumps({"test": [{"question": "held-out", "answer": "no"}]}))
    result = invoke(harness, "--dataset", str(path))
    assert result.exit_code != 0
    assert "train" in result.output
    harness.loader.assert_not_called()


def test_export_can_fill_an_empty_output_directory(harness):
    harness.output.mkdir()
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code == 0, result.output
    assert (harness.output / "config.json").is_file()


def test_custom_dataset_scans_past_duplicate_windows(harness, tmp_path):
    data = tmp_path / "duplicates.jsonl"
    duplicate = json.dumps({"question": "duplicate", "answer": "one"})
    data.write_text("\n".join([duplicate] * 1100 + [json.dumps({"question": "late valid row", "answer": "two"})]))
    result = invoke(harness, "--dataset", str(data))
    assert result.exit_code == 0, result.output
    samples = harness.recover.call_args.kwargs["samples"]
    assert {s.question for s in samples} == {"duplicate", "late valid row"}


def test_custom_training_pool_is_bounded_and_deterministic(harness, tmp_path):
    dataset = write_dataset(tmp_path / "training.jsonl", count=150)
    result = invoke(harness, "--dataset", dataset)
    assert result.exit_code == 0, result.output
    first = harness.recover.call_args.kwargs["samples"]
    assert len(first) == 128
    harness.output = tmp_path / "second"
    result = invoke(harness, "--dataset", dataset)
    assert result.exit_code == 0, result.output
    assert first == harness.recover.call_args.kwargs["samples"]


def test_lm_eval_requires_separate_training_data(harness):
    from prunequest.benchmarks.lm_eval import LMEvalBenchmarkAdapter
    harness.registry.return_value = Mock(spec=LMEvalBenchmarkAdapter)
    result = invoke(harness, "--benchmark", "lm_eval:arc_easy")
    assert result.exit_code != 0
    assert "separate training --dataset" in result.output
    harness.loader.assert_not_called()


def test_lm_eval_evaluates_with_separate_training_dataset(harness, tmp_path):
    from prunequest.benchmarks.lm_eval import LMEvalBenchmarkAdapter
    benchmark = Mock(spec=LMEvalBenchmarkAdapter)
    benchmark.metric_name = "acc,none"
    benchmark.metric_direction = "higher"
    benchmark.seed, benchmark.max_new_tokens, benchmark.batch_size, benchmark.partition_sizes = 42, 512, 1, {}
    benchmark.evaluate.return_value = EvaluationResult(total=1, correct=1, accuracy=0.9)
    harness.registry.return_value = benchmark
    result = invoke(harness, "--dataset", write_dataset(tmp_path / "training.jsonl"),
                    "--benchmark", "lm_eval:arc_easy", "--eval-retention")
    assert result.exit_code == 0, result.output
    benchmark.load_data.assert_not_called()
    benchmark.validate_calibration.assert_called_once()
    assert metadata(harness)["recovery"]["evaluation"]["score"] == 0.9


def test_failed_export_does_not_publish_partial_checkpoint(harness, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(recovery.CheckpointExporter, "export_model", fail)
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "disk full" in result.output
    assert not harness.output.exists()
    assert not list(harness.source.parent.glob(".prunequest-recovery-*"))


@pytest.mark.parametrize("loss_field", ["initial_loss", "final_loss"])
@pytest.mark.parametrize("loss", [float("nan"), float("inf")])
def test_non_finite_training_loss_is_not_exported(harness, loss_field, loss):
    setattr(harness.recover.return_value, loss_field, loss)
    result = invoke(harness, "--benchmark", "gsm8k")
    assert result.exit_code != 0
    assert "non-finite losses" in result.output
    assert not harness.output.exists()


@pytest.mark.parametrize("method", ["lora", "distillation"])
def test_real_local_recovery_exports_reloadable_checkpoint(tmp_path, monkeypatch, method):
    """Exercise real loading, one training step, serialization and reload on CPU."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "hello": 2, "world": 3, "0": 4, "1": 5}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>")
    for name in ("student", "teacher"):
        path = tmp_path / name
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=6, hidden_size=8, intermediate_size=16,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        ))
        if name == "student":
            # A physically pruned checkpoint, with its saved configuration synced.
            model.model.layers = torch.nn.ModuleList([model.model.layers[0]])
            model.config.num_hidden_layers = 1
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
    data = tmp_path / "training.jsonl"
    data.write_text(json.dumps({"question": "hello", "answer": "world"}) + "\n")
    if method == "lora":
        pytest.importorskip("peft")
    else:
        monkeypatch.setattr(recovery.trainer, "PEFT_AVAILABLE", False)
    teacher_args = ["--teacher", str(tmp_path / "teacher")] if method == "distillation" else []
    result = runner.invoke(app, [
        "recover", "--checkpoint", str(tmp_path / "student"), "--output", str(tmp_path / "recovered"),
        "--method", method, "--dataset", str(data), "--lora-r", "2", "--lora-alpha", "4",
        "--steps", "1", "--device", "cpu", *teacher_args,
    ])
    assert result.exit_code == 0, result.output
    exported = AutoModelForCausalLM.from_pretrained(tmp_path / "recovered", local_files_only=True)
    assert exported.config.num_hidden_layers == 1
    with torch.no_grad():
        assert torch.isfinite(exported(input_ids=torch.tensor([[2, 3]])).logits).all()
    rec = json.loads((tmp_path / "recovered" / "provenance.json").read_text())["recovery"]
    assert rec["steps_completed"] == 1
    assert rec["training_backend"] == ("lora" if method == "lora" else "full_fine_tuning")
    assert rec["merged"] is (method == "lora")
    assert rec["initial_loss"] > 0
    original = AutoModelForCausalLM.from_pretrained(tmp_path / "student", local_files_only=True).state_dict()
    assert original.keys() == exported.state_dict().keys()
    assert any(not torch.equal(weight, exported.state_dict()[name]) for name, weight in original.items())
