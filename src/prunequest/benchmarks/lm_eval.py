"""
Integration adapter for EleutherAI LM Evaluation Harness (lm-eval).
Allows evaluating in-memory PyTorch models across thousands of standard benchmarks
without duplicating GPU memory.
"""

from typing import Dict, Any, List, Optional
import math
import time
from numbers import Real
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from prunequest.benchmarks.base import BaseBenchmark, BenchmarkSample, EvaluationResult
from prunequest.exceptions import BenchmarkError
from prunequest.reporting.metrics import get_gpu_vram_allocated_gb, clean_gpu_memory

try:
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager
    from lm_eval.models.huggingface import HFLM
    LM_EVAL_AVAILABLE = True
except ImportError:
    LM_EVAL_AVAILABLE = False
    simple_evaluate = None
    TaskManager = None
    HFLM = None


class LMEvalBenchmarkAdapter(BaseBenchmark):
    """
    Adapter bridging EleutherAI LM Evaluation Harness to PruneQuest's BaseBenchmark interface.
    Provides robust metric extraction, explicit sample accounting, and directional constraint support.
    """

    HIGHER_IS_BETTER_METRICS = {
        "acc", "acc_norm", "exact_match", "f1", "pass@1", "bleu", "rouge", "matthews_correlation", "mcc",
    }
    LOWER_IS_BETTER_METRICS = {
        "word_perplexity", "byte_perplexity", "bits_per_byte", "perplexity", "loss", "loglikelihood",
    }

    def __init__(
        self,
        task_name: str,
        primary_metric: Optional[str] = None,
        num_fewshot: int = 0,
        batch_size: int = 1,
        seed: int = 42,
    ):
        super().__init__(name=task_name, seed=seed)
        if not LM_EVAL_AVAILABLE:
            raise BenchmarkError(
                "lm-evaluation-harness is not installed. Install via `pip install 'prunequest[eval] @ git+https://github.com/kaushikharsh99/PruneQuest.git'` (or `pip install -e '.[eval]'` from a checkout)."
            )
        self.task_name = task_name
        self.num_fewshot = num_fewshot
        self.batch_size = batch_size
        self._task_manager = None
        self._config = self._task_config()
        self._directions = {
            spec["metric"]: spec.get("higher_is_better")
            for spec in self._config.get("metric_list") or []
            if isinstance(spec, dict) and isinstance(spec.get("metric"), str)
        }
        self._explicit_metric = primary_metric is not None
        self.primary_metric = primary_metric or self._preferred_metric(list(self._directions))
        self.metric_name = self.primary_metric or "accuracy"
        self.metric_direction = self._direction(self.metric_name)

    def _task_config(self) -> Dict[str, Any]:
        """Read the task index without constructing a task or downloading its dataset."""
        if TaskManager is None:
            return {}
        manager = self.task_manager
        entry = getattr(manager, "task_index", {}).get(self.task_name)
        config = getattr(entry, "cfg", None)
        if isinstance(config, dict):
            return config
        # Older 0.4.x versions index YAML paths instead of parsed configs.
        if isinstance(entry, dict) and hasattr(manager, "_get_config"):
            return manager._get_config(self.task_name) or {}
        return {}

    @staticmethod
    def _preferred_metric(names: List[str]) -> Optional[str]:
        for base in ("acc", "acc_norm", "exact_match", "f1", "pass@1", "word_perplexity",
                     "byte_perplexity", "bits_per_byte", "perplexity", "loss"):
            for candidate in (f"{base},none", base):
                if candidate in names:
                    return candidate
        return names[0] if names else None

    def _direction(self, name: str) -> str:
        base = name.split(",", 1)[0]
        higher = self._directions.get(base)
        if isinstance(higher, bool):
            return "higher" if higher else "lower"
        return "lower" if base.lower() in self.LOWER_IS_BETTER_METRICS else "higher"

    def validate_calibration(self, dataset_name: str, split: str) -> None:
        """Pruning uses external rows for profiling and the harness for acceptance."""
        source = dataset_name.strip().lower()
        task_sources = {self.task_name.lower(), str(self._config.get("dataset_path") or "").lower()}
        if source.startswith(("lm_eval:", "lm-eval:")) or source in task_sources:
            raise BenchmarkError(f"Use a separate calibration dataset for LM-Eval task '{self.task_name}'.")
        if split.strip().lower() == "test":
            raise BenchmarkError("Held-out test rows cannot be used for calibration.")
        self._check_validation_split()

    def _check_validation_split(self) -> None:
        validation = self._config.get("validation_split")
        if not validation or validation in ("test", self._config.get("test_split")):
            raise BenchmarkError(
                f"Task '{self.task_name}' needs a separate validation split for dev evaluation."
            )

    def _evaluation_task(self, split: str) -> Any:
        if split in ("test", "full"):
            if split == "test" and self._config and not self._config.get("test_split"):
                raise BenchmarkError(f"Task '{self.task_name}' has no test split.")
            return self.task_name
        if split not in ("dev", "smoke", "screening"):
            raise BenchmarkError(f"Unsupported LM-Eval split '{split}'.")
        if split == "smoke" and not self._config:
            return self.task_name
        self._check_validation_split()
        if not self._config.get("test_split"):
            return self.task_name
        # The harness prefers test_docs over validation_docs. Override only this
        # evaluation's task instance, leaving the registered task unchanged.
        manager = self.task_manager
        if hasattr(manager, "load"):
            task = manager.load([self.task_name])["tasks"][self.task_name]
        else:
            task = manager.load_task_or_group([self.task_name])[self.task_name]
        task.set_config("test_split", None)
        if task.has_test_docs() or not task.has_validation_docs():
            raise BenchmarkError(f"Cannot select validation data for '{self.task_name}'.")
        return task

    @property
    def task_manager(self) -> Any:
        if not LM_EVAL_AVAILABLE or TaskManager is None:
            raise BenchmarkError(
                "lm-evaluation-harness is not installed. Install via `pip install 'prunequest[eval] @ git+https://github.com/kaushikharsh99/PruneQuest.git'` (or `pip install -e '.[eval]'` from a checkout)."
            )
        if self._task_manager is None:
            self._task_manager = TaskManager()
        return self._task_manager

    def load_data(
        self,
        calibration_size: int = 256,
        dev_size: int = 512,
        smoke_size: int = 16,
        screening_size: int = 64,
    ) -> Dict[str, List[BenchmarkSample]]:
        """
        LM Evaluation Harness is an evaluation engine and does not provide training/calibration samples.
        To calibrate pruning on an LM-Eval task, a compatible dataset must be supplied.
        """
        raise BenchmarkError(
            f"LM Evaluation Harness task '{self.task_name}' does not provide automatic calibration data. "
            "Pruning requires valid calibration prompts: please configure a separate calibration dataset "
            "(e.g. gsm8k, a YAML BenchmarkSpec, or a local jsonl/csv dataset) for importance profiling."
        )

    def evaluate(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        split_name: str = "smoke",
        max_samples: Optional[int] = None,
        device: str = "cuda:0",
        progress_callback: Optional[Any] = None,
    ) -> EvaluationResult:
        if not LM_EVAL_AVAILABLE or HFLM is None or simple_evaluate is None:
            raise BenchmarkError(
                "lm-evaluation-harness is not installed. Install via `pip install 'prunequest[eval] @ git+https://github.com/kaushikharsh99/PruneQuest.git'` (or `pip install -e '.[eval]'` from a checkout)."
            )

        limit = self.partition_sizes.get(split_name)
        if max_samples is not None:
            limit = min(limit, max_samples) if limit is not None else max_samples
        elif limit is None and split_name == "smoke":
            limit = 16
        if limit is not None and limit <= 0:
            raise BenchmarkError("LM-Eval sample limit must be positive.")

        clean_gpu_memory(device)
        start_time = time.time()
        try:
            task = self._evaluation_task(split_name)
            hflm = HFLM(
                pretrained=model,
                tokenizer=tokenizer,
                batch_size=self.batch_size,
                device=device if torch.cuda.is_available() else "cpu",
            )
            output = simple_evaluate(
                model=hflm,
                tasks=[task],
                num_fewshot=self.num_fewshot,
                limit=limit,
                task_manager=self.task_manager,
                random_seed=self.seed,
                numpy_random_seed=self.seed,
                torch_random_seed=self.seed,
                log_samples=True,
            )
            return self._result(output, tokenizer, time.time() - start_time, get_gpu_vram_allocated_gb(device))
        except BenchmarkError:
            raise
        except Exception as e:
            raise BenchmarkError(f"LM Evaluation Harness failed for task '{self.task_name}': {e}") from e
        finally:
            clean_gpu_memory(device)

    def _resolve_metric(self, task_res: Dict[str, Any]) -> tuple[float, str, str]:
        metrics = [
            key for key, value in task_res.items()
            if key not in ("alias", "samples", "sample_count", "sample_len")
            and "_stderr" not in key.lower()
            and isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        ]
        name = self.primary_metric or self._preferred_metric(metrics)
        if name and name not in metrics and "," not in name:
            matches = [key for key in metrics if key.split(",", 1)[0] == name]
            if len(matches) > 1 and self._explicit_metric:
                raise BenchmarkError(f"Metric '{name}' is ambiguous for '{self.task_name}'. Choose one of {matches}.")
            if matches:
                name = f"{name},none" if f"{name},none" in matches else matches[0]
        if not name or name not in metrics:
            raise BenchmarkError(f"No valid result for metric '{name}' on '{self.task_name}'. Available metrics: {metrics}.")
        return float(task_res[name]), name, self._direction(name)

    def _result(self, output: Dict[str, Any], tokenizer: Any, elapsed: float, peak_vram: float) -> EvaluationResult:
        results = output.get("results", {})
        task = self.task_name
        if task not in results and len(results) == 1:
            task = next(iter(results))  # unambiguous alias
        score, metric, direction = self._resolve_metric(results.get(task, {}))
        base, _, selected_filter = metric.partition(",")
        higher = output.get("higher_is_better", {}).get(task, {}).get(base)
        if isinstance(higher, bool):
            direction = "higher" if higher else "lower"
        self.metric_name, self.metric_direction = metric, direction
        binary = base in ("acc", "acc_norm", "exact_match")
        records = []
        tokens = 0
        for sample in output.get("samples", {}).get(task, []):
            if selected_filter and sample.get("filter", selected_filter) != selected_filter:
                continue
            value = sample.get(base)
            correct = bool(value) if binary and value in (0, 1) else None
            responses = sample.get("resps") or []
            # A likelihood request returns (logprob, is_greedy), not generated text.
            texts = [
                text for group in responses
                for text in (group if isinstance(group, list) else [group])
                if isinstance(text, str)
            ]
            count = sample.get("num_tokens")
            if count is None:
                count = sum(len(tokenizer.encode(text, add_special_tokens=False)) for text in texts)
            tokens += count
            records.append({
                "sample_id": str(sample.get("doc_id", len(records))),
                "prompt": str(sample.get("arguments", sample.get("prompt", ""))),
                "gold_answer": str(sample.get("target", "")),
                "generated_text": texts[0] if texts else "",
                "is_correct": correct,
                "num_tokens": count,
            })

        # A requested limit can exceed the dataset length, and one document may
        # be logged once per filter. Never report the limit as an observed count.
        effective = output.get("n-samples", {}).get(task, {}).get("effective")
        total = int(effective) if effective is not None else len(records) or int(results[task].get("sample_len", 0))
        outcomes = [row["is_correct"] for row in records if row["is_correct"] is not None]
        correct = sum(outcomes) if len(outcomes) == total else 0
        if binary and len(outcomes) < total and 0 <= score <= 1:
            correct = round(score * total)
        return EvaluationResult(
            total=total,
            correct=correct,
            accuracy=score,
            records=records,
            total_tokens=tokens,
            total_time_sec=elapsed,
            tokens_per_sec=tokens / elapsed if elapsed > 0 else 0.0,
            peak_vram_gb=peak_vram,
        )

    @classmethod
    def list_available_tasks(cls, search_term: Optional[str] = None) -> List[str]:
        """Discover available LM Evaluation Harness tasks."""
        if not LM_EVAL_AVAILABLE or TaskManager is None:
            return []
        tm = TaskManager()
        all_tasks = tm.all_tasks
        if search_term:
            s = search_term.lower()
            return [t for t in all_tasks if s in t.lower()]
        return sorted(all_tasks)

    @classmethod
    def get_task_info(cls, task_name: str) -> Dict[str, Any]:
        """Retrieve task configuration metadata from Harness."""
        if not LM_EVAL_AVAILABLE or TaskManager is None:
            return {
                "task_name": task_name,
                "error": "lm-evaluation-harness is not installed. Install via `pip install 'prunequest[eval] @ git+https://github.com/kaushikharsh99/PruneQuest.git'` (or `pip install -e '.[eval]'` from a checkout).",
            }
        tm = TaskManager()
        try:
            task_dict = tm.load_task_or_group([task_name])
            if task_name in task_dict:
                task_obj = task_dict[task_name]
                cfg = getattr(task_obj, "config", {})
                if hasattr(cfg, "to_dict"):
                    cfg = cfg.to_dict()
                return {
                    "task_name": task_name,
                    "dataset_path": cfg.get("dataset_path", "unknown"),
                    "output_type": cfg.get("output_type", "unknown"),
                    "metric_list": [m.get("metric") for m in cfg.get("metric_list", []) if isinstance(m, dict)],
                    "num_fewshot": cfg.get("num_fewshot", 0),
                }
        except Exception as e:
            return {"task_name": task_name, "error": str(e)}
        return {"task_name": task_name, "status": "available"}
