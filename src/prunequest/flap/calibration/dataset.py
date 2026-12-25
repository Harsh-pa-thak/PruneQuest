"""
Calibration and evaluation dataset loading with strict disjoint partitioning.
"""

from typing import Dict, List, Any, Optional
import random
import os
import json
from dataclasses import dataclass
from datasets import load_dataset
from transformers import PreTrainedTokenizer


@dataclass
class DatasetSample:
    id: str
    question: str
    gold_answer: str
    full_text: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class DatasetManager:
    """
    Manages loading, formatting, and partitioning of datasets for FLAP calibration
    and multi-stage evaluation.
    """

    SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

    @staticmethod
    def _safe_text(value: Any) -> str:
        if value is None:
            return ""
        # Handle pandas/float NaN cleanly without importing pandas eagerly.
        if isinstance(value, float) and value != value:
            return ""
        return str(value).strip()

    @classmethod
    def _format_full_text(
        cls,
        q: str,
        a: str,
        tokenizer: Optional[PreTrainedTokenizer],
    ) -> Optional[str]:
        if tokenizer is None:
            return None
        messages = [
            {"role": "system", "content": cls.SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(messages, tokenize=False)
        return (
            f"<|im_start|>system\n{cls.SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n{a}<|im_end|>\n"
        )

    def __init__(
        self,
        dataset_name: str = "openai/gsm8k",
        dataset_config: str = "main",
        seed: int = 42,
    ):
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.seed = seed
        self.splits: Dict[str, List[DatasetSample]] = {}

    def load_and_partition(
        self,
        calibration_samples: int = 128,
        screening_samples: int = 64,
        acceptance_samples: int = 512,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        split: Optional[str] = None,
    ) -> Dict[str, List[DatasetSample]]:
        """
        Loads the dataset and deterministically partitions into disjoint sets.
        """
        # Support local files (json, jsonl, csv, parquet)
        if os.path.exists(self.dataset_name):
            return self._load_local_file(
                self.dataset_name,
                calibration_samples,
                screening_samples,
                acceptance_samples,
                tokenizer,
            )

        # Standard Hugging Face datasets (e.g. openai/gsm8k)
        if split is not None:
            # External calibration only needs its source split. In particular, a
            # training-only dataset need not provide a test set for LM-Eval.
            if split.strip().lower() == "test":
                raise ValueError("Held-out test rows cannot be used for calibration.")
            train_data = list(load_dataset(self.dataset_name, self.dataset_config, split=split))
            test_data = []
        else:
            ds = load_dataset(self.dataset_name, self.dataset_config)
            train_data = list(ds["train"])
            test_data = list(ds["test"])

        total_requested = calibration_samples + screening_samples + acceptance_samples
        if len(train_data) < total_requested:
            raise ValueError(
                f"Dataset '{self.dataset_name}' {split or 'train'} split contains {len(train_data)} items, "
                f"which is insufficient for requested partitions (calibration={calibration_samples}, "
                f"screening={screening_samples}, acceptance={acceptance_samples}, total={total_requested})."
            )

        rng = random.Random(self.seed)
        indices = list(range(len(train_data)))
        rng.shuffle(indices)

        idx_calib = indices[:calibration_samples]
        idx_screen = indices[calibration_samples : calibration_samples + screening_samples]
        idx_accept = indices[calibration_samples + screening_samples : calibration_samples + screening_samples + acceptance_samples]

        def format_sample(item: Dict[str, Any], split: str, idx: int) -> DatasetSample:
            q = self._safe_text(item.get("question"))
            a = self._safe_text(item.get("answer"))
            full_text = self._format_full_text(q, a, tokenizer)
            return DatasetSample(
                id=f"{split}_{idx}",
                question=q,
                gold_answer=a,
                full_text=full_text,
                metadata={"split": split, "original_index": idx},
            )

        self.splits = {
            "calibration": [format_sample(train_data[i], "calibration", i) for i in idx_calib],
            "screening": [format_sample(train_data[i], "screening", i) for i in idx_screen],
            "acceptance": [format_sample(train_data[i], "acceptance", i) for i in idx_accept],
            "test": [format_sample(test_data[i], "test", i) for i in range(len(test_data))],
        }
        return self.splits

    def _load_local_file(
        self,
        file_path: str,
        calibration_samples: int,
        screening_samples: int,
        acceptance_samples: int,
        tokenizer: Optional[PreTrainedTokenizer],
    ) -> Dict[str, List[DatasetSample]]:
        items: List[Dict[str, Any]] = []
        lower_path = file_path.lower()
        if lower_path.endswith(".jsonl"):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        items.append(json.loads(line))
        elif lower_path.endswith(".json"):
            with open(file_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                items = loaded if isinstance(loaded, list) else [loaded]
        elif lower_path.endswith(".csv"):
            import pandas as pd
            items = pd.read_csv(file_path).to_dict(orient="records")
        elif lower_path.endswith(".parquet"):
            import pandas as pd
            items = pd.read_parquet(file_path).to_dict(orient="records")
        else:
            raise ValueError(
                f"Unsupported local dataset file format '{file_path}'. "
                "Supported formats: .jsonl, .json, .csv, .parquet."
            )

        rng = random.Random(self.seed)
        total_requested = calibration_samples + screening_samples + acceptance_samples
        if len(items) < total_requested:
            raise ValueError(
                f"Local file '{file_path}' contains {len(items)} items, "
                f"which is insufficient for requested partitions (calibration={calibration_samples}, "
                f"screening={screening_samples}, acceptance={acceptance_samples}, total={total_requested})."
            )
        indices = list(range(len(items)))
        rng.shuffle(indices)

        idx_calib = indices[:calibration_samples]
        idx_screen = indices[calibration_samples : calibration_samples + screening_samples]
        idx_accept = indices[calibration_samples + screening_samples : calibration_samples + screening_samples + acceptance_samples]
        idx_test = indices[calibration_samples + screening_samples + acceptance_samples :]

        def to_sample(item: Dict[str, Any], split: str, idx: int) -> DatasetSample:
            q_raw = item.get("question")
            if q_raw is None:
                q_raw = item.get("prompt")
            a_raw = item.get("answer")
            if a_raw is None:
                a_raw = item.get("target")
            q = self._safe_text(q_raw)
            a = self._safe_text(a_raw)
            full_text = self._format_full_text(q, a, tokenizer)
            return DatasetSample(
                id=f"{split}_{idx}",
                question=q,
                gold_answer=a,
                full_text=full_text,
                metadata={"split": split, "original_index": idx},
            )

        self.splits = {
            "calibration": [to_sample(items[i], "calibration", i) for i in idx_calib],
            "screening": [to_sample(items[i], "screening", i) for i in idx_screen],
            "acceptance": [to_sample(items[i], "acceptance", i) for i in idx_accept],
            "test": [to_sample(items[i], "test", i) for i in idx_test],
        }
        return self.splits
