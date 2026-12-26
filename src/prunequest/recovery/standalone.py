"""Standalone recovery helpers; training remains owned by RecoveryTrainer."""

import json
import math
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer

from prunequest import __version__
from prunequest.benchmarks.lm_eval import LMEvalBenchmarkAdapter
from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.datasets.inspector import DatasetInspector
from prunequest.datasets.models import DatasetSourceType
from prunequest.datasets.partitioning import DatasetPartitioner
from prunequest.datasets.resolver import DatasetSourceResolver
from prunequest.datasets.scorers import ScorerRegistry
from prunequest.export.checkpoint import CheckpointExporter
from prunequest.orchestrator.config_builder import AutoConfigBuilder
from prunequest.orchestrator.hardware import HardwareInspector
from prunequest.recovery import trainer
from prunequest.recovery.trainer import RecoveryConfig, RecoveryTrainer
from prunequest.reporting.metrics import clean_gpu_memory
from prunequest.runs import RunManager


def _read_metadata(directory: Path) -> dict:
    documents = {}
    for name in ("prunequest_metadata.json", "provenance.json"):
        path = directory / name
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                payload = json.load(stream)
            if not isinstance(payload, dict):
                raise ValueError(f"Checkpoint metadata must be a JSON object: {path}")
            documents[name] = payload
    return documents


def _baseline_context(checkpoint: Path, benchmark: str | None, metadata: dict) -> tuple[float | None, dict | None, str]:
    """Recover a comparable baseline only from an associated run and saved config.

    A detached checkpoint's baseline_accuracy alone cannot identify its protocol.
    Limit discovery to the existing best/ and checkpoints/<name>/ layouts.
    """
    reason = "No associated run with a saved baseline and evaluation configuration."
    if not benchmark:
        return None, None, reason
    # An earlier standalone recovery can carry the original baseline protocol
    # after its checkpoint has been moved out of the pruning run.
    for document in metadata.values():
        previous_recovery = document.get("recovery")
        if not isinstance(previous_recovery, dict):
            continue
        evaluation = previous_recovery.get("evaluation")
        if not isinstance(evaluation, dict):
            continue
        protocol = evaluation.get("protocol")
        score = evaluation.get("baseline_score")
        if (evaluation.get("benchmark") == benchmark and isinstance(protocol, dict)
                and {"seed", "max_new_tokens", "batch_size", "primary_metric", "partitions", "max_samples", "split", "metric"} <= protocol.keys()
                and protocol["split"] in ("dev", "acceptance", "smoke")
                and isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score) and score > 0):
            return float(score), protocol, ""
    run_dir = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    if not (run_dir / "resolved_config.yaml").is_file():
        return None, None, reason
    if not any((run_dir / name).is_file() for name in ("results.json", "manifest.json")):
        return None, None, reason
    run = RunManager.get_run(str(run_dir))
    if checkpoint.parent.name != "checkpoints" and (
        not run.best_checkpoint or Path(run.best_checkpoint).resolve() != checkpoint
    ):
        return None, None, reason
    cfg, strategy = AutoConfigBuilder.load_resolved_config(run.resolved_config_path)
    if strategy.value == "block":
        b = cfg.benchmark
        name = b.name
        protocol = {
            "seed": b.seed, "max_new_tokens": b.max_new_tokens, "batch_size": 1,
            # Mirror SearchController._get_split_samples, including the
            # acceptance alias, which currently uses the smoke sample budget.
            "split": b.split, "max_samples": b.sample_limit or (b.dev_size if b.split == "dev" else b.smoke_size),
            # Block SearchController leaves the benchmark's partition defaults intact.
            "partitions": {}, "primary_metric": None,
        }
    else:
        b, c = cfg.evaluation, cfg.calibration
        name = b.benchmark
        protocol = {
            "seed": c.seed, "max_new_tokens": b.max_new_tokens, "batch_size": b.batch_size or 1,
            "split": "dev", "max_samples": c.acceptance_samples, "primary_metric": b.primary_metric,
            "partitions": {
                "calibration_samples": c.num_samples,
                "screening_samples": c.screening_samples,
                "acceptance_samples": c.acceptance_samples,
            },
        }
    if name != benchmark:
        return None, None, "The requested benchmark differs from the original baseline benchmark."
    if protocol["split"] not in ("dev", "acceptance", "smoke"):
        return None, None, "The saved baseline was not evaluated on a development/acceptance split."
    # RunManager uses 0.0 for absent scores; check the raw record before accepting it.
    if (run_dir / "results.json").is_file():
        with (run_dir / "results.json").open(encoding="utf-8") as stream:
            results = json.load(stream)
    else:
        results = run.metadata.get("results", {})
    score = results.get("baseline_accuracy")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score <= 0:
        return None, protocol, "The original baseline score is missing, non-finite, or non-positive."
    protocol["benchmark"] = name
    protocol["baseline_source"] = str(run_dir / ("results.json" if (run_dir / "results.json").is_file() else "manifest.json"))
    protocol["metric"] = results.get("benchmark_metric") or protocol["primary_metric"] or (
        "accuracy" if name == "gsm8k" else None
    )
    if not protocol["metric"]:
        return None, protocol, "The original baseline metric was not recorded."
    return float(score), protocol, ""


def _make_benchmark(name: str, protocol: dict | None):
    kwargs = {}
    if protocol:
        kwargs = {key: protocol[key] for key in ("seed", "max_new_tokens", "batch_size", "primary_metric")}
    benchmark = BenchmarkRegistry.get_benchmark(name, **kwargs)
    if protocol:
        benchmark.configure_partitions(**protocol["partitions"])
    return benchmark


def _benchmark_samples(benchmark) -> tuple[list, dict]:
    if isinstance(benchmark, LMEvalBenchmarkAdapter):
        raise ValueError("LM-Eval supplies evaluation only. Provide a separate training --dataset.")
    splits = benchmark.load_data()
    split = "recovery_reserved" if splits.get("recovery_reserved") else "calibration"
    samples = splits.get(split) or []
    if not samples:
        raise ValueError("Benchmark has no recovery_reserved or calibration samples for recovery.")
    return samples, {
        "source": benchmark.name, "split": split, "num_samples": len(samples),
        "seed": benchmark.seed, "partitions": dict(benchmark.partition_sizes),
    }


def _dataset_samples(source: str, benchmark=None) -> tuple[list, dict]:
    resolved = DatasetSourceResolver.resolve(source)
    if resolved.source_type in (DatasetSourceType.REGISTERED_BENCHMARK, DatasetSourceType.BENCHMARK_SPEC):
        return _benchmark_samples(benchmark or _make_benchmark(source, None))
    if resolved.source_type == DatasetSourceType.LM_EVAL:
        raise ValueError("LM-Eval cannot be used as a recovery training dataset.")
    # Preview defaults can prefer test/validation. Split-aware sources must use train.
    if resolved.source_type == DatasetSourceType.HUGGINGFACE or resolved.file_format == "directory":
        resolved = replace(resolved, split="train")
    elif resolved.file_format == "json":
        _, _, splits = DatasetSourceResolver.read_preview_records(resolved, limit=1)
        if splits != ["all"]:
            resolved = replace(resolved, split="train")
    inspection = DatasetInspector.inspect(source, split=resolved.split)
    if not inspection.input_column or not inspection.target_column or inspection.ambiguities:
        raise ValueError("Recovery dataset requires unambiguous input and target columns (e.g. question/answer).")
    # Keep a bounded training pool, scanning past malformed/duplicate rows. No
    # pruning screening/dev quota is needed for a user-supplied training dataset.
    records, seen, offset = [], set(), 0
    while len(records) < 128:
        window, total, _ = DatasetSourceResolver.read_preview_records(resolved, limit=1024, offset=offset)
        records.extend(row for _, row in DatasetPartitioner._iter_valid_unique_rows(
            window, inspection.input_column, inspection.target_column, seen_hashes=seen
        ))
        offset += len(window)
        if not window or (total is not None and offset >= total):
            break
    if not records:
        raise ValueError("No valid non-empty training samples in the recovery dataset.")
    partitions, fingerprint = DatasetPartitioner.partition_records(
        resolved, records, inspection.input_column, inspection.target_column,
        inspection.task_type, inspection.proposed_scorer,
        calibration_size=min(128, len(records)), screening_size=0, dev_size=0, seed=42,
    )
    samples = partitions["calibration"]
    return samples, {
        "source": source, "split": resolved.split or "all", "partition": "calibration",
        "num_samples": len(samples), "fingerprint": fingerprint.to_dict(),
    }


def _load_model(source: str, local_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        source, trust_remote_code=False, local_files_only=local_only, torch_dtype="auto",
    )
    return model, tokenizer


def _validate_teacher(student, tokenizer, teacher, teacher_tokenizer):
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab() or tokenizer.all_special_ids != teacher_tokenizer.all_special_ids:
        raise ValueError("Teacher and student must have the same tokenizer vocabulary and special token IDs.")
    # Identical vocabulary sizes do not ensure identical segmentation rules.
    if getattr(tokenizer, "is_fast", False) and getattr(teacher_tokenizer, "is_fast", False):
        left = json.loads(tokenizer.backend_tokenizer.to_str())
        right = json.loads(teacher_tokenizer.backend_tokenizer.to_str())
        if any(left.get(key) != right.get(key) for key in ("model", "normalizer", "pre_tokenizer", "post_processor")):
            raise ValueError("Teacher and student tokenization rules must match for logit distillation.")
    student_vocab = student.get_output_embeddings().weight.shape[0]
    teacher_vocab = teacher.get_output_embeddings().weight.shape[0]
    max_id = max(tokenizer.get_vocab().values())
    if student_vocab != teacher_vocab or max_id >= min(
        student.get_input_embeddings().weight.shape[0], teacher.get_input_embeddings().weight.shape[0], student_vocab
    ):
        raise ValueError("Teacher/student embedding and output vocabulary dimensions are incompatible.")


def _sample_input(sample) -> str:
    if isinstance(sample, dict):
        text = sample.get("question") or sample.get("prompt") or sample.get("text") or ""
    else:
        text = getattr(sample, "question", sample)
    return " ".join(str(text).split()).casefold()


def recover_checkpoint(
    checkpoint: str, output: str, config: RecoveryConfig, *, teacher: str | None = None,
    dataset: str | None = None, benchmark: str | None = None, device: str = "auto",
    eval_retention: bool = False, console: Console | None = None,
) -> dict:
    """Run recovery independently of pruning and export into exactly ``output``."""
    console = console or Console()
    source, destination = Path(checkpoint).expanduser().resolve(), Path(output).expanduser().resolve()
    if not source.is_dir() or not (source / "config.json").is_file():
        raise ValueError("--checkpoint must be an existing Hugging Face checkpoint directory with config.json.")
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("--output must not overlap the source checkpoint.")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("--output must be a new or empty directory.")
    if config.method not in ("lora", "distillation"):
        raise ValueError("--method must be lora or distillation.")
    if not math.isfinite(config.learning_rate) or not math.isfinite(config.distill_temperature):
        raise ValueError("Learning rate and distillation temperature must be finite.")
    if (config.method == "distillation") != bool(teacher):
        raise ValueError("--teacher is required for distillation and is only valid with --method distillation.")
    if not dataset and not benchmark:
        raise ValueError("Provide --dataset or --benchmark for recovery samples.")
    if eval_retention and not benchmark:
        raise ValueError("--eval-retention requires --benchmark.")
    if config.method == "lora" and not trainer.PEFT_AVAILABLE:
        raise ValueError(
            'LoRA recovery requires PEFT. Install with pip install '
            '"prunequest[recovery] @ git+https://github.com/kaushikharsh99/PruneQuest.git".'
        )
    resolved_device = HardwareInspector.resolve_device(device)
    if resolved_device != "cpu" and not resolved_device.startswith("cuda"):
        raise ValueError("Recovery --device must be auto, cpu, cuda, or cuda:N.")
    source_metadata = _read_metadata(source)
    baseline, protocol, baseline_reason = _baseline_context(source, benchmark, source_metadata)
    bench = _make_benchmark(benchmark, protocol) if benchmark else None
    if dataset:
        training_bench = bench if dataset == benchmark else None
        resolved = DatasetSourceResolver.resolve(dataset)
        if training_bench is None and resolved.source_type in (
            DatasetSourceType.REGISTERED_BENCHMARK, DatasetSourceType.BENCHMARK_SPEC,
        ):
            _, training_protocol, _ = _baseline_context(source, dataset, source_metadata)
            training_bench = _make_benchmark(dataset, training_protocol)
        samples, data_metadata = _dataset_samples(dataset, training_bench)
    else:
        samples, data_metadata = _benchmark_samples(bench)
    data_metadata["source"] = dataset or benchmark
    if eval_retention and isinstance(bench, LMEvalBenchmarkAdapter):
        resolved = DatasetSourceResolver.resolve(dataset)
        bench.validate_calibration(resolved.path_or_id, "train")
    if eval_retention and not isinstance(bench, LMEvalBenchmarkAdapter):
        splits = bench.load_data()
        split = protocol["split"] if protocol else "dev"
        if not splits.get(split):
            raise ValueError(f"Benchmark has no non-empty {split} split for recovery evaluation.")
        training_inputs = {_sample_input(sample) for sample in samples}
        if any(_sample_input(sample) in training_inputs for sample in splits[split]):
            raise ValueError("Recovery training samples overlap the benchmark evaluation split.")

    model = tokenizer = teacher_model = result = None
    try:
        model, tokenizer = _load_model(str(source), local_only=True)
        targets = RecoveryTrainer._matching_target_modules(model, config.target_modules) if trainer.PEFT_AVAILABLE else []
        if config.method == "lora" and not targets:
            raise ValueError("No matching LoRA target modules in the checkpoint; recovery was not started.")
        backend = "lora" if targets else "full_fine_tuning"
        console.print(f"Recovery method: {config.method}; training backend: {backend}; device: {resolved_device}")
        if teacher:
            if Path(teacher).expanduser().is_dir():
                teacher = str(Path(teacher).expanduser().resolve())
            teacher_model, teacher_tokenizer = _load_model(teacher)
            _validate_teacher(model, tokenizer, teacher_model, teacher_tokenizer)
        result = RecoveryTrainer.recover(
            model=model, tokenizer=tokenizer, samples=samples, config=config,
            teacher_model=teacher_model, device=resolved_device,
        )
        if backend == "lora" and not result.merged:
            raise RuntimeError("Recovery did not merge its LoRA adapters; refusing to export an adapter-only checkpoint.")
        if not math.isfinite(result.initial_loss) or not math.isfinite(result.final_loss):
            raise RuntimeError("Recovery produced non-finite losses; refusing to export the checkpoint.")
        teacher_model = None
        clean_gpu_memory(resolved_device)
        evaluation = None
        if eval_retention:
            split = protocol["split"] if protocol else "dev"
            score = bench.evaluate(
                model=result.model, tokenizer=tokenizer, split_name=split,
                max_samples=protocol["max_samples"] if protocol else None, device=resolved_device,
            )
            expected_metric = protocol.get("metric") if protocol else None
            if expected_metric and expected_metric not in (bench.metric_name, bench.metric_name.split(",", 1)[0]):
                baseline, baseline_reason = None, "The evaluated metric differs from the saved baseline metric."
            if score.total <= 0 or not math.isfinite(score.accuracy):
                raise ValueError("Recovery evaluation returned no samples or a non-finite score.")
            retention = None
            if baseline is not None:
                retention = ScorerRegistry.compute_retention_pct(baseline, score.accuracy, bench.metric_direction != "lower")
            evaluation = {
                "benchmark": benchmark, "metric": bench.metric_name, "metric_direction": bench.metric_direction,
                "split": split, "num_samples": score.total, "score": score.accuracy,
                "baseline_score": baseline, "retention_pct": retention,
                "retention_unavailable_reason": baseline_reason if retention is None else None,
                "protocol": protocol,
                "effective_settings": {
                    "seed": bench.seed, "max_new_tokens": bench.max_new_tokens,
                    "batch_size": bench.batch_size, "partitions": bench.partition_sizes,
                    "max_samples": protocol["max_samples"] if protocol else None,
                },
            }
            if retention is None:
                console.print(f"Retention unavailable: {baseline_reason}")
        metadata = {
            "source_metadata": source_metadata,
            "recovery": {
                "source_checkpoint": str(source), "teacher_model": teacher, "method": config.method,
                "training_backend": backend, "config": config.model_dump(), "dataset": data_metadata,
                "steps_completed": result.steps_completed, "initial_loss": result.initial_loss,
                "final_loss": result.final_loss, "merged": result.merged, "device": resolved_device,
                "target_modules": targets, "evaluation": evaluation,
                "timestamp": datetime.now(timezone.utc).isoformat(), "prunequest_version": __version__,
            },
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prunequest-recovery-", dir=destination.parent) as staging:
            exported = CheckpointExporter.export_model(result.model, tokenizer, staging, "recovered", metadata)
            # Recheck after training so an existing checkpoint is never overwritten.
            if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
                raise ValueError("--output became non-empty during recovery; refusing to overwrite it.")
            os.replace(exported, destination)
        return {"output": str(destination), **metadata["recovery"]}
    finally:
        model = tokenizer = teacher_model = result = None
        clean_gpu_memory(resolved_device)
