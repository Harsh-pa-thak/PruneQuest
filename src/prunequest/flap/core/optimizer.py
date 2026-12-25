"""
Incremental FLAP-based structured pruning optimizer with transactional rollback.
"""

from typing import Dict, Any, Optional, Callable
import json
import os
import math
import time
import shutil
import gc
import torch

from prunequest.events import EventBus, EventCategory, EventPhase, check_cancelled, emit_event
from prunequest.flap.config import FLAPConfig
from prunequest.models.registry import ModelRegistry
from prunequest.flap.calibration.dataset import DatasetManager
from prunequest.flap.calibration.collector import FLAPActivationCollector
from prunequest.flap.metrics import FLAPMetricCalculator
from prunequest.flap.standardization import ScoreStandardizer
from prunequest.flap.allocation import PruningAllocator
from prunequest.flap.pruning.slicer import MLPSlicer
from prunequest.flap.pruning.manager import PruningStateManager
from prunequest.flap.evaluation.screening import ProxyScreeningEvaluator
from prunequest.export.checkpoint import CheckpointExporter
from prunequest.export.validation import CheckpointValidator
from prunequest.flap.core.tracker import ExperimentTracker
from prunequest.benchmarks.base import EvaluationResult
from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.benchmarks.lm_eval import LMEvalBenchmarkAdapter
from prunequest.exceptions import BenchmarkError


class FLAPOptimizer:
    """
    Orchestrates the complete incremental FLAP pruning optimization loop.
    """

    def __init__(
        self,
        config: FLAPConfig,
        event_bus: Optional[EventBus] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ):
        self.config = config
        self.event_bus = event_bus
        self.cancel_check = cancel_check
        self.benchmark = BenchmarkRegistry.get_benchmark(
            config.evaluation.benchmark,
            primary_metric=config.evaluation.primary_metric,
            seed=config.calibration.seed,
            max_new_tokens=config.evaluation.max_new_tokens,
            batch_size=config.evaluation.batch_size or 1,
        )
        self.benchmark_name = self.benchmark.name
        if self.benchmark.metric_direction != "higher":
            raise BenchmarkError(
                f"FLAP requires a higher-is-better benchmark; '{self.benchmark.name}' uses "
                f"the lower-is-better metric '{self.benchmark.metric_name}'."
            )
        self._external_calibration = isinstance(self.benchmark, LMEvalBenchmarkAdapter)
        if self._external_calibration:
            self.benchmark.validate_calibration(config.calibration.dataset_name, config.calibration.split)
        self.tracker = ExperimentTracker(
            config.output_dir,
            benchmark_name=self.benchmark_name,
            metric_name=self.benchmark.metric_name,
        )
        self.adapter = None
        self.model = None
        self.tokenizer = None
        self.dataset_manager = DatasetManager(
            dataset_name=config.calibration.dataset_name,
            dataset_config=config.calibration.dataset_config,
            seed=config.calibration.seed,
        )
        self.splits = None
        self.importance_scores: Dict[int, torch.Tensor] = {}
        self.activation_means: Dict[int, torch.Tensor] = {}
        self.baseline_accuracy: float = 0.0
        self.baseline_loss: float = 0.0
        self.baseline_params: int = 0
        self.active_channels: Dict[int, list] = {}

    def _evaluate_benchmark(self) -> EvaluationResult:
        # Keep the benchmark partitions identical to the calibration partitions
        # (same seed, same sizes) so acceptance cannot score calibration/screening rows.
        self.benchmark.configure_partitions(
            calibration_samples=self.config.calibration.num_samples,
            screening_samples=self.config.calibration.screening_samples,
            acceptance_samples=self.config.calibration.acceptance_samples,
        )
        result = self.benchmark.evaluate(
            model=self.model,
            tokenizer=self.tokenizer,
            split_name="dev",
            max_samples=self.config.calibration.acceptance_samples,
            device=self.config.model.device,
        )
        self.tracker.set_benchmark(self.benchmark.name, self.benchmark.metric_name)
        if self.benchmark.metric_direction != "higher":
            raise BenchmarkError(
                f"FLAP requires a higher-is-better benchmark; '{self.benchmark.name}' uses "
                f"the lower-is-better metric '{self.benchmark.metric_name}'."
            )
        return result

    def initialize(self):
        """Load model, tokenizer, and dataset partitions."""
        self.adapter = ModelRegistry.create_adapter(
            model_id_or_path=self.config.model.model_id,
            device=self.config.model.device,
            torch_dtype=self.config.model.torch_dtype,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        self.model, self.tokenizer = self.adapter.load()
        self.baseline_params = self.adapter.count_parameters()

        # Initialize active channels to full intermediate width per layer
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            layers = self.model.model.layers
        elif hasattr(self.model, "layers"):
            layers = self.model.layers
        else:
            layers = []

        self.active_channels = {
            l_idx: list(range(layer.mlp.gate_proj.out_features))
            for l_idx, layer in enumerate(layers)
        }

        # Load disjoint data partitions
        self.splits = self.dataset_manager.load_and_partition(
            calibration_samples=self.config.calibration.num_samples,
            screening_samples=self.config.calibration.screening_samples,
            # Harness acceptance uses the task's validation data, not local rows.
            acceptance_samples=0 if self._external_calibration else self.config.calibration.acceptance_samples,
            split=self.config.calibration.split if self._external_calibration else None,
            tokenizer=self.tokenizer,
        )

    def run_profiling(self) -> Dict[int, torch.Tensor]:
        """
        Runs calibration and computes FLAP importance scores across all layers.
        """
        calib_dir = os.path.join(self.config.output_dir, "calibration")
        os.makedirs(calib_dir, exist_ok=True)
        scores_file = os.path.join(calib_dir, "importance_scores.pt")

        means_file = os.path.join(calib_dir, "activation_means.pt")
        if os.path.exists(scores_file):
            self.importance_scores = torch.load(scores_file, map_location="cpu", weights_only=False)
            if os.path.exists(means_file):
                self.activation_means = torch.load(means_file, map_location="cpu", weights_only=False)
            return self.importance_scores

        collector = FLAPActivationCollector(device=self.config.model.device)
        stats = collector.collect(
            model=self.model,
            tokenizer=self.tokenizer,
            samples=self.splits["calibration"],
            max_length=self.config.calibration.max_length,
            batch_size=self.config.calibration.batch_size,
        )
        self.activation_means = {
            l_idx: s.mean.detach().cpu() for l_idx, s in stats.items() if getattr(s, "mean", None) is not None
        }

        raw_scores = FLAPMetricCalculator.compute_all_scores(stats, metric=self.config.flap.metric)
        self.importance_scores = ScoreStandardizer.standardize_all(raw_scores, method=self.config.flap.standardization)

        # Save profiling artifacts
        torch.save(self.importance_scores, scores_file)
        if self.activation_means:
            torch.save(self.activation_means, means_file)
        manifest = {
            "dataset": self.config.calibration.dataset_name,
            "samples": len(self.splits["calibration"]),
            "metric": self.config.flap.metric,
            "standardization": self.config.flap.standardization,
            "layers": len(self.importance_scores),
        }
        with open(os.path.join(calib_dir, "dataset_manifest.json"), "w", encoding="utf-8") as f:
            import json
            json.dump(manifest, f, indent=2)

        return self.importance_scores

    def establish_baseline(self, cached_baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Evaluates unpruned model baseline on screening and acceptance splits.
        Reuses a compatible cached_baseline dict when provided to skip redundant eval.
        """
        existing = self.tracker.get_baseline()
        if existing:
            self.baseline_accuracy = existing["accuracy"]
            self.baseline_loss = existing.get("screening_loss")
            if self.baseline_loss is None or not math.isfinite(self.baseline_loss):
                raise ValueError("Stored baseline screening loss must be finite; establish a new baseline")
            self.baseline_params = existing["params_after"]
            return existing

        if cached_baseline is not None:
            cached_loss = cached_baseline.get("screening_loss")
            cached_acc = cached_baseline.get("baseline_accuracy", cached_baseline.get("accuracy"))
            if (
                cached_loss is not None
                and isinstance(cached_loss, (int, float))
                and math.isfinite(cached_loss)
                and cached_acc is not None
            ):
                self.baseline_loss = float(cached_loss)
                self.baseline_accuracy = float(cached_acc)
                self.baseline_params = int(cached_baseline.get("original_parameters", self.baseline_params))
                baseline_record = {
                    "candidate_id": "baseline",
                    "step_index": 0,
                    "prune_ratio": 0.0,
                    "params_before": self.baseline_params,
                    "params_after": self.baseline_params,
                    "params_removed": 0,
                    "screening_loss": self.baseline_loss,
                    "screening_ppl": cached_baseline.get("screening_ppl"),
                    "accuracy": self.baseline_accuracy,
                    "num_correct": cached_baseline.get("num_correct", 0),
                    "sample_size": cached_baseline.get("sample_size", 0),
                    "retention_pct": 100.0,
                    "tokens_per_sec": 0.0,
                    "peak_vram_gb": 0.0,
                    "elapsed_sec": 0.0,
                    "status": "accepted",
                    "rejection_reason": "",
                    "checkpoint_path": self.config.model.model_id,
                }
                self.tracker.log_candidate(baseline_record)
                return baseline_record

        # Proxy screening baseline
        screen_res = ProxyScreeningEvaluator.evaluate_loss(
            model=self.model,
            tokenizer=self.tokenizer,
            samples=self.splits["screening"],
            device=self.config.model.device,
        )
        if screen_res.loss is None or not math.isfinite(screen_res.loss):
            raise ValueError(
                f"Baseline screening loss is invalid: {screen_res.valid_samples}/{screen_res.total} valid samples"
            )
        self.baseline_loss = screen_res.loss

        # Evaluate the configured development benchmark for the acceptance baseline.
        accept_res = self._evaluate_benchmark()
        self.baseline_accuracy = accept_res.accuracy
        print(f"\n✔ Baseline Established: Score = {accept_res.correct}/{accept_res.total} ({accept_res.accuracy*100:.2f}%) | Screening Loss = {screen_res.loss:.3f}\n")

        baseline_record = {
            "candidate_id": "baseline",
            "step_index": 0,
            "prune_ratio": 0.0,
            "params_before": self.baseline_params,
            "params_after": self.baseline_params,
            "params_removed": 0,
            "screening_loss": screen_res.loss,
            "screening_ppl": screen_res.perplexity,
            "accuracy": accept_res.accuracy,
            "num_correct": accept_res.correct,
            "sample_size": accept_res.total,
            "retention_pct": 100.0,
            "tokens_per_sec": accept_res.tokens_per_sec,
            "peak_vram_gb": accept_res.peak_vram_gb,
            "elapsed_sec": accept_res.total_time_sec + screen_res.total_time_sec,
            "status": "accepted",
            "rejection_reason": "",
            "checkpoint_path": self.config.model.model_id,
        }
        self.tracker.log_candidate(baseline_record)
        return baseline_record

    @staticmethod
    def _promote_best_checkpoint(ckpt_dir: str, best_dir: str) -> None:
        """Atomically replace best_dir with a copy of ckpt_dir via sibling staging + backup swap."""
        parent = os.path.dirname(best_dir)
        os.makedirs(parent, exist_ok=True)
        staging_dir = os.path.join(parent, ".staging_best")
        backup_dir = os.path.join(parent, ".backup_best")
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        shutil.copytree(ckpt_dir, staging_dir)
        had_existing = os.path.exists(best_dir)
        if had_existing:
            if os.path.exists(backup_dir):
                shutil.rmtree(backup_dir, ignore_errors=True)
            os.rename(best_dir, backup_dir)
        try:
            os.rename(staging_dir, best_dir)
        except Exception:
            if had_existing and os.path.exists(backup_dir) and not os.path.exists(best_dir):
                os.rename(backup_dir, best_dir)
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        else:
            if os.path.exists(backup_dir):
                shutil.rmtree(backup_dir, ignore_errors=True)

    @staticmethod
    def _save_flap_state(
        ckpt_dir: str,
        step_index: int,
        current_ratio: float,
        step_ratio: float,
        active_channels: Dict[int, list],
    ) -> None:
        payload = {
            "schema_version": 1,
            "step_index": int(step_index),
            "current_ratio": float(current_ratio),
            "step_ratio": float(step_ratio),
            "active_channels": {str(k): list(v) for k, v in active_channels.items()},
        }
        state_path = os.path.join(ckpt_dir, "flap_state.json")
        tmp_path = f"{state_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, state_path)

    def _load_flap_state(self, ckpt_dir: str) -> Optional[Dict[str, Any]]:
        state_path = os.path.join(ckpt_dir, "flap_state.json")
        if not os.path.isfile(state_path):
            return None
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        raw_channels = state.get("active_channels") or {}
        if raw_channels:
            self.active_channels = {int(k): list(v) for k, v in raw_channels.items()}
        return state

    def optimize(self, resume: bool = True) -> Dict[str, Any]:
        """
        Executes incremental adaptive pruning loop with rollback and acceptance checks.
        """
        self.initialize()
        self.establish_baseline()
        self.run_profiling()

        min_required_acc = self.baseline_accuracy * self.config.pruning.retention
        current_ratio = 0.0
        step_ratio = self.config.pruning.initial_step_ratio
        evaluations_count = 0
        step_index = 0
        search_start_time = time.time()
        stopping_reason = "completed"

        if resume:
            prior_records = [r for r in self.tracker.get_all_records() if r.get("candidate_id") != "baseline"]
            evaluations_count = len(prior_records)
            latest_acc = self.tracker.get_latest_accepted()
            if latest_acc and latest_acc["candidate_id"] != "baseline":
                ckpt_path = latest_acc.get("checkpoint_path")
                if ckpt_path and not os.path.exists(ckpt_path):
                    alt_path = os.path.join(self.config.output_dir, "checkpoints", os.path.basename(ckpt_path))
                    if os.path.exists(alt_path):
                        ckpt_path = alt_path

                if ckpt_path and os.path.exists(ckpt_path):
                    print(f"\n🔄 Resuming from accepted checkpoint: {ckpt_path}")
                    print(f"   Pruned: {latest_acc['prune_ratio']*100:.2f}% | Score: {latest_acc['num_correct']}/{latest_acc['sample_size']} ({latest_acc['accuracy']*100:.2f}%) | Retention: {latest_acc['retention_pct']:.2f}%\n")
                    del self.model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    self.adapter = ModelRegistry.create_adapter(
                        model_id_or_path=ckpt_path,
                        device=self.config.model.device,
                        torch_dtype=self.config.model.torch_dtype,
                        trust_remote_code=self.config.model.trust_remote_code,
                    )
                    self.model, _ = self.adapter.load()
                    current_ratio = latest_acc["prune_ratio"]
                    step_index = latest_acc["step_index"]

                    saved_state = self._load_flap_state(ckpt_path)
                    if saved_state is not None:
                        if "current_ratio" in saved_state:
                            current_ratio = float(saved_state["current_ratio"])
                        if "step_index" in saved_state:
                            step_index = int(saved_state["step_index"])
                        if "step_ratio" in saved_state:
                            step_ratio = float(saved_state["step_ratio"])
                    else:
                        plan = (
                            PruningAllocator.allocate_uniform(self.importance_scores, current_ratio)
                            if self.config.flap.allocation == "uniform"
                            else PruningAllocator.allocate_global_adaptive(self.importance_scores, current_ratio)
                        )
                        self.active_channels = {k: list(v) for k, v in plan.keep_indices.items()}

        while current_ratio < self.config.pruning.maximum_total_ratio:
            check_cancelled(self.cancel_check)
            if evaluations_count >= self.config.pruning.max_candidate_evaluations:
                stopping_reason = "max_evaluations_reached"
                break

            if step_ratio < self.config.pruning.minimum_step_ratio:
                stopping_reason = "fully_pruned (minimum_step_reached)"
                break

            if self.config.pruning.time_budget_sec:
                if (time.time() - search_start_time) >= self.config.pruning.time_budget_sec:
                    stopping_reason = "time_budget_exhausted"
                    break

            target_ratio = min(current_ratio + step_ratio, self.config.pruning.maximum_total_ratio)
            evaluations_count += 1
            cand_id = f"cand_step_{step_index+1}_ratio_{target_ratio:.4f}"
            cand_desc = f"FLAP MLP width prune to {target_ratio * 100:.2f}%"
            emit_event(
                self.event_bus,
                EventCategory.CANDIDATE_PROPOSED,
                EventPhase.SCREENING,
                {
                    "candidate_index": evaluations_count,
                    "max_candidates": self.config.pruning.max_candidate_evaluations,
                    "candidate_id": cand_id,
                    "operation_description": cand_desc,
                },
                cancel_check=self.cancel_check,
            )
            emit_event(
                self.event_bus,
                EventCategory.CANDIDATE_SCREENING_STARTED,
                EventPhase.SCREENING,
                {
                    "candidate_index": evaluations_count,
                    "candidate_id": cand_id,
                    "operation_description": cand_desc,
                },
                cancel_check=self.cancel_check,
            )

            # 1. Allocate pruning channels
            if self.config.flap.allocation == "uniform":
                plan = PruningAllocator.allocate_uniform(self.importance_scores, target_ratio)
            else:
                plan = PruningAllocator.allocate_global_adaptive(self.importance_scores, target_ratio)

            # 2. Transactional backup
            backup = PruningStateManager.backup_mlp_weights(self.model, active_channels=self.active_channels)

            # 3. Physical slicing
            _ = MLPSlicer.apply_plan(
                self.model,
                plan,
                active_channels=self.active_channels,
                means=self.activation_means,
                apply_bias_compensation=(self.config.flap.compensation == "bias"),
            )
            new_params = self.adapter.count_parameters()

            # 4. Stage A: Proxy loss screening
            screen_res = ProxyScreeningEvaluator.evaluate_loss(
                model=self.model,
                tokenizer=self.tokenizer,
                samples=self.splits["screening"],
                device=self.config.model.device,
            )

            # Check if loss exploded
            loss_threshold = (self.baseline_loss * self.config.evaluation.screening_loss_factor) + self.config.evaluation.screening_loss_margin
            loss_is_finite = screen_res.loss is not None and math.isfinite(screen_res.loss)
            safe_loss = screen_res.loss if loss_is_finite else None
            screen_passed = loss_is_finite and screen_res.loss <= loss_threshold
            emit_event(
                self.event_bus,
                EventCategory.CANDIDATE_SCREENING_COMPLETED,
                EventPhase.SCREENING,
                {
                    "candidate_index": evaluations_count,
                    "candidate_id": cand_id,
                    "passed": screen_passed,
                    "loss": safe_loss,
                },
                cancel_check=self.cancel_check,
            )
            if not screen_passed:
                # Screening failed
                PruningStateManager.restore_mlp_weights(self.model, backup, active_channels=self.active_channels)
                del backup
                gc.collect()
                reason = (
                    f"Invalid screening loss ({screen_res.valid_samples}/{screen_res.total} valid samples)"
                    if not loss_is_finite
                    else f"Screening loss ({screen_res.loss:.3f}) exceeded threshold ({loss_threshold:.3f})"
                )
                emit_event(
                    self.event_bus,
                    EventCategory.CANDIDATE_REJECTED,
                    EventPhase.SCREENING,
                    {
                        "candidate_index": evaluations_count,
                        "candidate_id": cand_id,
                        "reason": reason,
                        "operation_description": cand_desc,
                    },
                    cancel_check=self.cancel_check,
                )
                emit_event(
                    self.event_bus,
                    EventCategory.ROLLBACK_COMPLETED,
                    EventPhase.SCREENING,
                    {
                        "candidate_index": evaluations_count,
                        "candidate_id": cand_id,
                        "operation_description": cand_desc,
                    },
                    cancel_check=self.cancel_check,
                )
                rej_rec = {
                    "candidate_id": cand_id,
                    "step_index": step_index + 1,
                    "prune_ratio": target_ratio,
                    "params_before": self.baseline_params,
                    "params_after": new_params,
                    "params_removed": self.baseline_params - new_params,
                    "screening_loss": screen_res.loss if screen_res.loss is not None and math.isfinite(screen_res.loss) else None,
                    "screening_ppl": screen_res.perplexity if screen_res.perplexity is not None and math.isfinite(screen_res.perplexity) else None,
                    "accuracy": 0.0,
                    "num_correct": 0,
                    "sample_size": len(self.splits["screening"]),
                    "retention_pct": 0.0,
                    "elapsed_sec": screen_res.total_time_sec,
                    "status": "rejected_screening",
                    "rejection_reason": (
                        f"Invalid screening loss ({screen_res.valid_samples}/{screen_res.total} valid samples)"
                        if screen_res.loss is None or not math.isfinite(screen_res.loss)
                        else f"Screening loss ({screen_res.loss:.3f}) exceeded threshold ({loss_threshold:.3f})"
                    ),
                    "checkpoint_path": "",
                }
                self.tracker.log_candidate(rej_rec)
                step_ratio *= self.config.pruning.backoff_factor
                continue

            # 5. Stage B: Configured benchmark evaluation
            check_cancelled(self.cancel_check)
            emit_event(
                self.event_bus,
                EventCategory.VALIDATION_STARTED,
                EventPhase.VALIDATION,
                {
                    "candidate_index": evaluations_count,
                    "candidate_id": cand_id,
                    "operation_description": cand_desc,
                },
                cancel_check=self.cancel_check,
            )
            accept_res = self._evaluate_benchmark()
            retention_pct = (accept_res.accuracy / self.baseline_accuracy * 100.0) if self.baseline_accuracy > 0 else 0.0
            compression_pct = (
                ((self.baseline_params - new_params) / self.baseline_params) * 100.0
                if self.baseline_params
                else 0.0
            )
            emit_event(
                self.event_bus,
                EventCategory.VALIDATION_COMPLETED,
                EventPhase.VALIDATION,
                {
                    "candidate_index": evaluations_count,
                    "candidate_id": cand_id,
                    "accuracy": accept_res.accuracy,
                    "accuracy_retention_pct": retention_pct,
                    "compression_pct": compression_pct,
                    "passed": accept_res.accuracy >= min_required_acc,
                    "peak_vram_gb": accept_res.peak_vram_gb,
                },
                cancel_check=self.cancel_check,
            )
            print(f"\n[Candidate {cand_id}] Pruned: {target_ratio*100:.2f}% | Score: {accept_res.correct}/{accept_res.total} ({accept_res.accuracy*100:.2f}%) | Retention: {retention_pct:.2f}%\n")

            if accept_res.accuracy < min_required_acc:
                # Retention failed
                PruningStateManager.restore_mlp_weights(self.model, backup, active_channels=self.active_channels)
                del backup
                gc.collect()
                reason = f"Accuracy {accept_res.accuracy*100:.2f}% below retention threshold {min_required_acc*100:.2f}%"
                emit_event(
                    self.event_bus,
                    EventCategory.CANDIDATE_REJECTED,
                    EventPhase.VALIDATION,
                    {
                        "candidate_index": evaluations_count,
                        "candidate_id": cand_id,
                        "reason": reason,
                        "operation_description": cand_desc,
                    },
                    cancel_check=self.cancel_check,
                )
                emit_event(
                    self.event_bus,
                    EventCategory.ROLLBACK_COMPLETED,
                    EventPhase.VALIDATION,
                    {
                        "candidate_index": evaluations_count,
                        "candidate_id": cand_id,
                        "operation_description": cand_desc,
                    },
                    cancel_check=self.cancel_check,
                )
                rej_rec = {
                    "candidate_id": cand_id,
                    "step_index": step_index + 1,
                    "prune_ratio": target_ratio,
                    "params_before": self.baseline_params,
                    "params_after": new_params,
                    "params_removed": self.baseline_params - new_params,
                    "screening_loss": screen_res.loss,
                    "screening_ppl": screen_res.perplexity,
                    "accuracy": accept_res.accuracy,
                    "num_correct": accept_res.correct,
                    "sample_size": accept_res.total,
                    "retention_pct": retention_pct,
                    "tokens_per_sec": accept_res.tokens_per_sec,
                    "peak_vram_gb": accept_res.peak_vram_gb,
                    "elapsed_sec": accept_res.total_time_sec + screen_res.total_time_sec,
                    "status": "rejected_retention",
                    "rejection_reason": f"Accuracy {accept_res.accuracy*100:.2f}% below retention threshold {min_required_acc*100:.2f}%",
                    "checkpoint_path": "",
                }
                self.tracker.log_candidate(rej_rec)
                step_ratio *= self.config.pruning.backoff_factor
                continue

            # 6. Stage C: Export to candidate dir and run subprocess reload validation before promoting
            next_step_index = step_index + 1
            ckpt_name = f"accepted_step_{next_step_index:03d}"
            staging_ckpt_name = f".candidate_step_{next_step_index:03d}"
            metadata = {
                "step_index": next_step_index,
                "candidate_id": cand_id,
                "prune_ratio": target_ratio,
                "accuracy": accept_res.accuracy,
                "baseline_accuracy": self.baseline_accuracy,
                "retention_pct": retention_pct,
                "params": new_params,
                "params_pruned": self.baseline_params - new_params,
                "method": "flap",
            }
            gc.collect()
            emit_event(
                self.event_bus,
                EventCategory.CHECKPOINT_EXPORT_STARTED,
                EventPhase.CHECKPOINT,
                {"candidate_index": evaluations_count, "checkpoint_name": ckpt_name},
                cancel_check=self.cancel_check,
            )
            staging_ckpt_dir = CheckpointExporter.export_model(
                model=self.model,
                tokenizer=self.tokenizer,
                output_dir=self.config.output_dir,
                checkpoint_name=staging_ckpt_name,
                metadata=metadata,
            )
            gc.collect()

            if self.config.hardware.cpu_offload_validation:
                reload_ok, reload_msg = CheckpointValidator.validate(
                    staging_ckpt_dir,
                    max_new_tokens=self.config.evaluation.validation_max_tokens,
                    prompt=self.config.evaluation.validation_prompt,
                )
            else:
                reload_ok, reload_msg = True, "skipped"

            if not reload_ok:
                # Reload validation failed: clean up invalid staging export and leave step_index unchanged
                shutil.rmtree(staging_ckpt_dir, ignore_errors=True)
                PruningStateManager.restore_mlp_weights(self.model, backup, active_channels=self.active_channels)
                del backup
                gc.collect()
                emit_event(
                    self.event_bus,
                    EventCategory.CHECKPOINT_REJECTED,
                    EventPhase.CHECKPOINT,
                    {"candidate_index": evaluations_count, "checkpoint_path": "", "reason": reload_msg},
                    cancel_check=self.cancel_check,
                )
                emit_event(
                    self.event_bus,
                    EventCategory.CANDIDATE_REJECTED,
                    EventPhase.CHECKPOINT,
                    {
                        "candidate_index": evaluations_count,
                        "candidate_id": cand_id,
                        "reason": f"Reload validation failed: {reload_msg}",
                        "operation_description": cand_desc,
                    },
                    cancel_check=self.cancel_check,
                )
                emit_event(
                    self.event_bus,
                    EventCategory.ROLLBACK_COMPLETED,
                    EventPhase.CHECKPOINT,
                    {
                        "candidate_index": evaluations_count,
                        "candidate_id": cand_id,
                        "operation_description": cand_desc,
                    },
                    cancel_check=self.cancel_check,
                )
                rej_rec = {
                    "candidate_id": cand_id,
                    "step_index": next_step_index,
                    "prune_ratio": target_ratio,
                    "params_before": self.baseline_params,
                    "params_after": new_params,
                    "params_removed": self.baseline_params - new_params,
                    "accuracy": accept_res.accuracy,
                    "retention_pct": retention_pct,
                    "status": "rejected_reload",
                    "rejection_reason": f"Reload validation failed: {reload_msg}",
                    "checkpoint_path": "",
                }
                self.tracker.log_candidate(rej_rec)
                step_ratio *= self.config.pruning.backoff_factor
                continue

            # 7. Candidate ACCEPTED! Promote staging checkpoint to accepted_step_XXX
            ckpt_dir = os.path.join(os.path.dirname(staging_ckpt_dir), ckpt_name)
            if os.path.exists(ckpt_dir):
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            os.rename(staging_ckpt_dir, ckpt_dir)
            step_index = next_step_index
            del backup
            gc.collect()
            current_ratio = target_ratio

            next_step_ratio = (
                self.config.pruning.initial_step_ratio
                if self.config.pruning.adaptive_step and retention_pct >= (self.config.pruning.retention * 100.0)
                else step_ratio
            )
            self._save_flap_state(
                ckpt_dir=ckpt_dir,
                step_index=step_index,
                current_ratio=current_ratio,
                step_ratio=next_step_ratio,
                active_channels=self.active_channels,
            )

            acc_rec = {
                "candidate_id": cand_id,
                "step_index": step_index,
                "prune_ratio": current_ratio,
                "params_before": self.baseline_params,
                "params_after": new_params,
                "params_removed": self.baseline_params - new_params,
                "screening_loss": screen_res.loss,
                "screening_ppl": screen_res.perplexity,
                "accuracy": accept_res.accuracy,
                "num_correct": accept_res.correct,
                "sample_size": accept_res.total,
                "retention_pct": retention_pct,
                "tokens_per_sec": accept_res.tokens_per_sec,
                "peak_vram_gb": accept_res.peak_vram_gb,
                "elapsed_sec": accept_res.total_time_sec + screen_res.total_time_sec,
                "status": "accepted",
                "rejection_reason": "",
                "checkpoint_path": ckpt_dir,
            }
            self.tracker.log_candidate(acc_rec)
            emit_event(
                self.event_bus,
                EventCategory.CHECKPOINT_VERIFIED,
                EventPhase.CHECKPOINT,
                {"candidate_index": evaluations_count, "checkpoint_path": ckpt_dir},
                cancel_check=self.cancel_check,
            )
            emit_event(
                self.event_bus,
                EventCategory.CANDIDATE_ACCEPTED,
                EventPhase.VALIDATION,
                {
                    "candidate_index": evaluations_count,
                    "candidate_id": cand_id,
                    "operation_description": cand_desc,
                    "params_after": new_params,
                    "compression_pct": compression_pct,
                    "accuracy": accept_res.accuracy,
                    "accuracy_retention_pct": retention_pct,
                    "checkpoint_path": ckpt_dir,
                    "peak_vram_gb": accept_res.peak_vram_gb,
                },
                cancel_check=self.cancel_check,
            )

            # Atomically promote to 'best'
            best_dir = os.path.join(self.config.output_dir, "checkpoints", "best")
            self._promote_best_checkpoint(ckpt_dir, best_dir)

            # On success with retention >= threshold, continue with configured increment
            step_ratio = next_step_ratio

        best_checkpoint = self.tracker.get_best_accepted()
        return {
            "stopping_reason": stopping_reason,
            "baseline_accuracy": self.baseline_accuracy,
            "baseline_params": self.baseline_params,
            "best_checkpoint": best_checkpoint,
            "total_evaluations": evaluations_count,
            "model_id": self.config.model.model_id,
            "metric": self.config.flap.metric.upper(),
            "target": self.config.pruning.target,
            "benchmark": self.benchmark_name,
            "benchmark_metric": self.benchmark.metric_name,
        }
