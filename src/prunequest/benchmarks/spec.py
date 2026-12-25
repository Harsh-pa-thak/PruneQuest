"""
Declarative PruneQuest Benchmark Specification schema (BenchmarkSpec) and native execution engine.
Enables custom datasets (Hugging Face, JSON, JSONL, CSV, Parquet) with configurable prompts and scorers.
"""

import os
import re
import json
import math
import random
import pandas as pd
import yaml
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator, model_validator
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from prunequest.benchmarks.base import (
    BaseBenchmark,
    BenchmarkSample,
    EvaluationResult,
    batched_generate_texts,
)
from prunequest.exceptions import BenchmarkError
from prunequest.reporting.metrics import get_gpu_vram_allocated_gb, clean_gpu_memory

try:
    from math_verify import parse, verify
    MATH_VERIFY_AVAILABLE = True
except ImportError:
    MATH_VERIFY_AVAILABLE = False


class DatasetFields(BaseModel):
    input: str = "question"
    target: str = "answer"
    choices: Optional[str] = None


SUPPORTED_SOURCES = frozenset({"huggingface", "json", "jsonl", "csv", "parquet"})
VALID_SPLIT_ROLES = frozenset({"calibration", "screening", "dev", "smoke", "final_test"})


def _validate_source(v: str) -> str:
    if not isinstance(v, str):
        raise ValueError(f"Dataset source must be a string, got {type(v).__name__}")
    if v.lower() not in SUPPORTED_SOURCES:
        raise ValueError(f"Unsupported dataset source '{v}'. Valid: {sorted(SUPPORTED_SOURCES)}")
    return v.lower()


def _validate_split_mapping(v: Dict[str, str]) -> Dict[str, str]:
    if not isinstance(v, dict):
        raise ValueError(f"split_mapping must be a dict, got {type(v).__name__}")
    for role, split_name in v.items():
        if not isinstance(role, str):
            raise ValueError(f"split_mapping role must be a string, got {type(role).__name__}")
        if role not in VALID_SPLIT_ROLES:
            raise ValueError(f"Unknown split_mapping role '{role}'. Valid: {sorted(VALID_SPLIT_ROLES)}")
        if not isinstance(split_name, str) or not split_name.strip():
            raise ValueError(f"split_mapping['{role}'] must be a non-empty string")
    return v


class DatasetConfig(BaseModel):
    source: str = "huggingface"
    path: str
    config_name: Optional[str] = None
    revision: Optional[str] = "main"
    fields: DatasetFields = Field(default_factory=DatasetFields)
    split_mapping: Dict[str, str] = Field(default_factory=lambda: {
        "calibration": "train",
        "screening": "train",
        "dev": "validation",
        "smoke": "validation",
        "final_test": "test",
    })

    _validate_source = field_validator("source", mode="after")(_validate_source)
    _validate_split_mapping = field_validator("split_mapping", mode="after")(_validate_split_mapping)


SUPPORTED_TASK_TYPES = frozenset({
    "generation",
    "multiple_choice",
    "exact_answer",
    "math_equivalence",
    "perplexity",
})


def _validate_task_type(v: str) -> str:
    if not isinstance(v, str):
        raise ValueError(f"Task type must be a string, got {type(v).__name__}")
    if v.lower() not in SUPPORTED_TASK_TYPES:
        raise ValueError(f"Unsupported task type '{v}'. Valid: {sorted(SUPPORTED_TASK_TYPES)}")
    return v.lower()


class TaskConfig(BaseModel):
    type: str = "generation"
    prompt_template: str = "{{ input }}"
    use_chat_template: bool = False
    system_prompt: Optional[str] = None

    _validate_task_type = field_validator("type", mode="after")(_validate_task_type)


class GenerationConfig(BaseModel):
    max_new_tokens: int = 512
    temperature: float = 0.0
    do_sample: bool = False


SUPPORTED_METRICS = frozenset({
    "exact_match", "normalized_match", "numeric_exact_match",
    "math_verify", "multiple_choice", "regex", "perplexity"
})


def _validate_metric(v: str) -> str:
    if not isinstance(v, str):
        raise ValueError(f"Scoring metric must be a string, got {type(v).__name__}")
    if v.lower() not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported scoring metric '{v}'. Valid: {sorted(SUPPORTED_METRICS)}")
    return v.lower()


class ScoringConfig(BaseModel):
    metric: str = "exact_match"
    higher_is_better: bool = True
    regex_pattern: Optional[str] = None

    _validate_metric = field_validator("metric", mode="after")(_validate_metric)

    @model_validator(mode="after")
    def _validate_regex_pattern(self) -> "ScoringConfig":
        if self.metric.lower() == "regex":
            v = self.regex_pattern
            if not v or not isinstance(v, str) or not v.strip():
                raise ValueError("scoring.regex_pattern required and must be non-empty when metric='regex'")
            try:
                re.compile(v)
            except re.error as e:
                raise ValueError(f"Invalid regex pattern: {e}")
        return self


class OptimizationConfig(BaseModel):
    metric: str = "exact_match"
    retention: float = 0.99


class BenchmarkSpec(BaseModel):
    version: int = 1
    name: str
    dataset: DatasetConfig
    task: TaskConfig = Field(default_factory=TaskConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "BenchmarkSpec":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)


class NativeBenchmark(BaseBenchmark):
    """
    Executes a declarative BenchmarkSpec natively.
    """

    def __init__(self, spec: BenchmarkSpec, seed: int = 42, batch_size: int = 1):
        super().__init__(name=spec.name, seed=seed, batch_size=batch_size)
        self.spec = spec
        self.metric_name = spec.scoring.metric
        if spec.scoring.metric.lower() == "perplexity":
            self.metric_direction = "lower"
            self.requires_generation = False
        else:
            self.metric_direction = "higher" if spec.scoring.higher_is_better else "lower"
        self._loaded_samples: Optional[Dict[str, List[BenchmarkSample]]] = None
        self._loaded_cache_key: Optional[Tuple[int, int, int, int]] = None

    @staticmethod
    def _normalize_chat_messages(raw_messages: Any) -> List[Dict[str, str]]:
        normalized: List[Dict[str, str]] = []
        if not isinstance(raw_messages, list):
            return normalized
        role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            raw_role = str(msg.get("role") or msg.get("from") or "user").lower()
            role = role_map.get(raw_role, raw_role)
            content = str(msg.get("content") if msg.get("content") is not None else msg.get("value", "")).strip()
            if content:
                normalized.append({"role": role, "content": content})
        return normalized

    def _extract_row_record(self, row: Dict[str, Any], idx: int, input_col: str, target_col: str) -> Dict[str, Any]:
        if input_col not in row:
            raise BenchmarkError(
                f"Required input field '{input_col}' missing in dataset row {idx}. Available fields: {list(row.keys())}"
            )
        raw_in = row[input_col]
        metadata: Dict[str, Any] = {}

        # Nested chat (messages / conversations) support
        if isinstance(raw_in, list) and raw_in and isinstance(raw_in[0], dict):
            messages = self._normalize_chat_messages(raw_in)
            if not messages:
                raise BenchmarkError(f"Dataset row {idx} has empty chat messages in '{input_col}'.")
            prompt_msgs = list(messages)
            extracted_tgt = ""
            if prompt_msgs and prompt_msgs[-1]["role"] == "assistant":
                extracted_tgt = prompt_msgs.pop()["content"]
            metadata["messages"] = prompt_msgs
            val_in = "\n".join(f"{m['role']}: {m['content']}" for m in prompt_msgs).strip()
            if target_col in row and row[target_col] is not None and target_col != input_col:
                val_tgt = str(row[target_col]).strip()
            else:
                val_tgt = extracted_tgt
        else:
            if target_col not in row:
                raise BenchmarkError(
                    f"Required target field '{target_col}' missing in dataset row {idx}. Available fields: {list(row.keys())}"
                )
            val_in = str(raw_in).strip() if raw_in is not None else ""
            raw_tgt = row[target_col]
            val_tgt = str(raw_tgt).strip() if raw_tgt is not None else ""

        # Multiple-choice (choices / options) support
        choices_col = self.spec.dataset.fields.choices
        for candidate_col in ([choices_col] if choices_col else []) + ["choices", "options"]:
            if candidate_col and candidate_col in row and row[candidate_col] is not None:
                raw_choices = row[candidate_col]
                if isinstance(raw_choices, dict) and "text" in raw_choices:
                    choices_list = [str(c) for c in raw_choices["text"]]
                elif isinstance(raw_choices, (list, tuple)):
                    choices_list = [str(c) for c in raw_choices]
                else:
                    choices_list = []
                if choices_list:
                    metadata["choices"] = choices_list
                    if val_tgt.isdigit() and 0 <= int(val_tgt) < len(choices_list):
                        val_tgt = chr(ord("A") + int(val_tgt))
                break

        if not val_in:
            raise BenchmarkError(f"Dataset row {idx} has empty input field '{input_col}'. Malformed samples cannot be used.")
        if not val_tgt and self.spec.scoring.metric.lower() != "perplexity":
            raise BenchmarkError(f"Dataset row {idx} has empty target field '{target_col}'. Malformed samples cannot be used.")
        return {"id": str(idx), "input": val_in, "target": val_tgt, "metadata": metadata}

    def load_data(
        self,
        calibration_size: Optional[int] = None,
        dev_size: Optional[int] = None,
        smoke_size: Optional[int] = None,
        screening_size: Optional[int] = None,
    ) -> Dict[str, List[BenchmarkSample]]:
        # Detect explicit request: any non-None Optional OR explicit smoke_size (not None)
        explicit_request = any(v is not None for v in [calibration_size, screening_size, dev_size]) or smoke_size is not None

        # Resolve sizes (uses partition_sizes from configure_partitions)
        calibration_size, screening_size, dev_size = self._resolve_partition_sizes(
            calibration_size, screening_size, dev_size, defaults=(256, 64, 512)
        )
        # Effective smoke_size: explicit value or default 16
        effective_smoke_size = smoke_size if smoke_size is not None else 16

        # Cache key from RESOLVED sizes before clamping
        cache_key = (calibration_size, screening_size, dev_size, effective_smoke_size)

        # Cache hit: explicit request with matching key, OR parameterless call (returns active cache)
        if self._loaded_samples is not None:
            if explicit_request:
                if self._loaded_cache_key == cache_key:
                    self.data_splits = self._loaded_samples
                    return self._loaded_samples
            else:
                # Parameterless call: return active cache regardless of key
                self.data_splits = self._loaded_samples
                return self._loaded_samples

        source = self.spec.dataset.source.lower()
        path = self.spec.dataset.path
        input_col = self.spec.dataset.fields.input
        target_col = self.spec.dataset.fields.target

        if source == "huggingface":
            from datasets import load_dataset
            try:
                load_kwargs: Dict[str, Any] = {"revision": self.spec.dataset.revision}
                if self.spec.dataset.config_name:
                    load_kwargs["name"] = self.spec.dataset.config_name
                ds = load_dataset(path, **load_kwargs)
            except Exception as e:
                raise BenchmarkError(f"Failed to load Hugging Face dataset '{path}': {e}") from e

            # Multi-split dataset handling
            if hasattr(ds, "keys") and callable(ds.keys):
                available_splits = list(ds.keys())
                mapping = self.spec.dataset.split_mapping

                def resolve_split(role: str, candidates: List[str]) -> Optional[str]:
                    target = mapping.get(role)
                    if target and target in available_splits:
                        return target
                    for c in candidates:
                        if c in available_splits:
                            return c
                    return None

                train_sp = resolve_split("calibration", ["train", "training"])
                val_sp = resolve_split("dev", ["validation", "valid", "val", "dev"])
                test_sp = resolve_split("final_test", ["test", "testing", "eval"])

                if train_sp and val_sp:
                    train_records = [self._extract_row_record(r, i, input_col, target_col) for i, r in enumerate(ds[train_sp])]
                    val_records = [self._extract_row_record(r, i, input_col, target_col) for i, r in enumerate(ds[val_sp])]
                    test_records = [self._extract_row_record(r, i, input_col, target_col) for i, r in enumerate(ds[test_sp])] if test_sp else []

                    total_train = len(train_records)
                    min_train_needed = calibration_size + screening_size
                    if total_train < min_train_needed:
                        raise BenchmarkError(
                            f"Insufficient samples in training split '{train_sp}' ({total_train}) for disjoint "
                            f"calibration ({calibration_size}) + screening ({screening_size}) partitions."
                        )

                    calib_samples = [BenchmarkSample(id=f"train_{r['id']}", question=r["input"], gold_answer=r["target"], metadata=r.get("metadata", {})) for r in train_records[:calibration_size]]
                    screen_samples = [BenchmarkSample(id=f"train_{r['id']}", question=r["input"], gold_answer=r["target"], metadata=r.get("metadata", {})) for r in train_records[calibration_size:min_train_needed]]

                    dev_len = min(len(val_records), dev_size)
                    if dev_len == 0:
                        raise BenchmarkError(f"Validation split '{val_sp}' is empty.")
                    dev_samples = [BenchmarkSample(id=f"val_{r['id']}", question=r["input"], gold_answer=r["target"], metadata=r.get("metadata", {})) for r in val_records[:dev_len]]
                    smoke_samples = dev_samples[:min(dev_len, effective_smoke_size)]
                    test_samples = [BenchmarkSample(id=f"test_{r['id']}", question=r["input"], gold_answer=r["target"], metadata=r.get("metadata", {})) for r in test_records]

                    self._loaded_samples = {
                        "calibration": calib_samples,
                        "screening": screen_samples,
                        "dev": dev_samples,
                        "smoke": smoke_samples,
                        "test": test_samples,
                        "full": calib_samples + screen_samples + dev_samples,
                    }
                    self.data_splits = self._loaded_samples
                    self._loaded_cache_key = cache_key
                    return self._loaded_samples

                # Single split in DatasetDict
                single_sp = train_sp or val_sp or available_splits[0]
                raw_records = [self._extract_row_record(r, i, input_col, target_col) for i, r in enumerate(ds[single_sp])]
            else:
                raw_records = [self._extract_row_record(r, i, input_col, target_col) for i, r in enumerate(ds)]
        elif source in ("json", "jsonl"):
            raw_records = []
            with open(path, "r", encoding="utf-8") as f:
                if source == "jsonl" or path.endswith(".jsonl"):
                    for idx, line in enumerate(f):
                        if line.strip():
                            r = json.loads(line)
                            raw_records.append(self._extract_row_record(r, idx, input_col, target_col))
                else:
                    data = json.load(f)
                    for idx, r in enumerate(data):
                        raw_records.append(self._extract_row_record(r, idx, input_col, target_col))
        elif source in ("csv", "parquet"):
            df = pd.read_csv(path) if source == "csv" else pd.read_parquet(path)
            raw_records = []
            for idx, r in df.iterrows():
                raw_records.append(self._extract_row_record(r.to_dict(), idx, input_col, target_col))
        else:
            raise BenchmarkError(f"Unsupported dataset source '{source}'")

        samples = [
            BenchmarkSample(id=r["id"], question=r["input"], gold_answer=r["target"], metadata=r.get("metadata", {}))
            for r in raw_records
        ]

        # Deterministic shuffle for single-split datasets (matching DatasetPartitioner)
        rng = random.Random(self.seed)
        rng.shuffle(samples)

        # Disjoint deterministic slicing to strictly prevent data leakage between calibration and evaluation
        total_len = len(samples)
        min_needed = calibration_size + screening_size
        if total_len < min_needed:
            raise BenchmarkError(
                f"Insufficient data in dataset for disjoint partitions: available={total_len}, "
                f"required={min_needed} (calibration={calibration_size} + screening={screening_size}). "
                f"Data leakage between calibration and development is strictly prevented."
            )
        # Clamp the dev slice instead of rejecting small datasets outright; calibration and
        # screening rows are never re-used for development.
        dev_size = min(dev_size, total_len - min_needed)
        if dev_size <= 0:
            raise BenchmarkError(
                f"Insufficient data in dataset for disjoint partitions: available={total_len}, "
                f"calibration={calibration_size} + screening={screening_size} leaves no evaluation rows."
            )

        calib_end = calibration_size
        screen_end = calib_end + screening_size
        dev_end = screen_end + dev_size

        dev_samples = samples[screen_end:dev_end]
        smoke_samples = dev_samples[:min(len(dev_samples), effective_smoke_size)]

        self._loaded_samples = {
            "calibration": samples[:calib_end],
            "screening": samples[calib_end:screen_end],
            "dev": dev_samples,
            "smoke": smoke_samples,
            "test": samples[dev_end:],
            "full": samples,
        }
        self.data_splits = self._loaded_samples
        self._loaded_cache_key = cache_key
        return self._loaded_samples

    def format_prompt(self, tokenizer: PreTrainedTokenizer, sample: BenchmarkSample) -> str:
        meta = sample.metadata or {}
        if "messages" in meta and meta["messages"]:
            messages = list(meta["messages"])
            if self.spec.task.system_prompt and messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": self.spec.task.system_prompt})
            if self.spec.task.use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        prompt_text = self.spec.task.prompt_template.replace("{{ input }}", sample.question)
        choices = meta.get("choices")
        if choices:
            formatted_choices = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices))
            if "{{ choices }}" in prompt_text:
                prompt_text = prompt_text.replace("{{ choices }}", formatted_choices)
            else:
                prompt_text = f"{prompt_text}\n\nChoices:\n{formatted_choices}\nAnswer:"

        if self.spec.task.use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            messages = []
            if self.spec.task.system_prompt:
                messages.append({"role": "system", "content": self.spec.task.system_prompt})
            messages.append({"role": "user", "content": prompt_text})
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt_text

    def _evaluate_perplexity(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        samples: List[BenchmarkSample],
        device: str,
        progress_callback: Optional[Any] = None,
    ) -> EvaluationResult:
        import time
        import torch.nn.functional as F

        start_time = time.time()
        prompts = [self.format_prompt(tokenizer, s) for s in samples]
        curr_bs = max(1, int(getattr(self, "batch_size", 1) or 1))
        tok_max_len = getattr(tokenizer, "model_max_length", 2048)
        if not isinstance(tok_max_len, int) or tok_max_len <= 0 or tok_max_len > 16384:
            tok_max_len = 2048
        max_length = int(getattr(self.spec.generation, "max_length", None) or min(tok_max_len, 2048))
        total_nll = 0.0
        total_tokens = 0
        records: List[Dict[str, Any]] = []

        pad_token = getattr(tokenizer, "pad_token", None) or getattr(tokenizer, "eos_token", None)
        original_pad = getattr(tokenizer, "pad_token", None)
        if pad_token is not None and original_pad is None:
            tokenizer.pad_token = pad_token

        try:
            idx = 0
            while idx < len(prompts):
                chunk_prompts = prompts[idx:idx + curr_bs]
                chunk_samples = samples[idx:idx + curr_bs]
                full_texts = [
                    f"{p}\n{s.gold_answer}" if s.gold_answer else p
                    for p, s in zip(chunk_prompts, chunk_samples)
                ]
                try:
                    enc = tokenizer(
                        full_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    ).to(device)
                    input_ids = enc["input_ids"]
                    attention_mask = enc["attention_mask"]
                    labels = input_ids.clone()
                    labels[attention_mask == 0] = -100

                    # Mask prompt tokens when a gold target continuation is provided.
                    for row_i, (p, s) in enumerate(zip(chunk_prompts, chunk_samples)):
                        if s.gold_answer:
                            p_enc = tokenizer(
                                p,
                                return_tensors="pt",
                                truncation=True,
                                max_length=max_length,
                            )
                            p_len = min(int(p_enc["input_ids"].shape[1]), int(labels.shape[1]))
                            if p_len > 0:
                                labels[row_i, :p_len] = -100

                    with torch.inference_mode():
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    if input_ids.shape[1] > 1:
                        shift_logits = logits[:, :-1, :].contiguous()
                        shift_labels = labels[:, 1:].contiguous()
                        token_losses = F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).view(shift_labels.shape)
                        valid_mask = shift_labels != -100
                    else:
                        token_losses = None
                        valid_mask = None

                    for row_i, (s, p) in enumerate(zip(chunk_samples, chunk_prompts)):
                        if token_losses is not None and valid_mask is not None:
                            row_valid = int(valid_mask[row_i].sum().item())
                            row_nll = float((token_losses[row_i] * valid_mask[row_i]).sum().item())
                        else:
                            row_valid = 0
                            row_nll = 0.0
                        if row_valid > 0:
                            sample_loss = row_nll / row_valid
                            sample_ppl = math.exp(min(sample_loss, 50.0))
                            total_nll += row_nll
                            total_tokens += row_valid
                        else:
                            sample_ppl = 0.0
                        records.append({
                            "sample_id": s.id,
                            "prompt": p,
                            "gold_answer": s.gold_answer,
                            "perplexity": sample_ppl,
                            "valid_tokens": row_valid,
                            "is_correct": True,
                        })
                    idx += len(chunk_prompts)
                    if progress_callback is not None:
                        progress_callback({"completed": idx, "total": len(samples)})
                except RuntimeError as exc:
                    if curr_bs > 1 and "out of memory" in str(exc).lower():
                        clean_gpu_memory(device)
                        curr_bs = max(1, curr_bs // 2)
                        continue
                    raise
        finally:
            if original_pad is None and pad_token is not None:
                tokenizer.pad_token = None

        avg_nll = (total_nll / total_tokens) if total_tokens > 0 else 0.0
        ppl = math.exp(min(avg_nll, 50.0)) if total_tokens > 0 else 0.0
        elapsed = time.time() - start_time
        peak_vram = get_gpu_vram_allocated_gb(device)
        return EvaluationResult(
            total=len(samples),
            correct=0,
            accuracy=ppl,
            records=records,
            total_tokens=total_tokens,
            total_time_sec=elapsed,
            tokens_per_sec=(total_tokens / elapsed) if elapsed > 0 else 0.0,
            peak_vram_gb=peak_vram,
        )

    def evaluate(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        split_name: str = "smoke",
        max_samples: Optional[int] = 16,
        device: str = "cuda:0",
        progress_callback: Optional[Any] = None,
    ) -> EvaluationResult:
        data = self.load_data()
        if split_name not in data or not data[split_name]:
            available = [k for k, v in data.items() if v]
            raise BenchmarkError(
                f"Requested evaluation split '{split_name}' is not available or empty in dataset '{self.spec.name}'. "
                f"Available populated splits: {available}. Please specify a valid split."
            )
        samples = data[split_name]
        if max_samples:
            samples = samples[:max_samples]

        clean_gpu_memory(device)
        model.eval()

        if self.spec.scoring.metric.lower() == "perplexity" or self.spec.task.type.lower() == "perplexity":
            return self._evaluate_perplexity(model, tokenizer, samples, device, progress_callback=progress_callback)

        correct = 0
        records = []
        import time
        start_time = time.time()

        prompts = [self.format_prompt(tokenizer, s) for s in samples]
        gen_outputs = batched_generate_texts(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            device=device,
            batch_size=self.batch_size,
            max_new_tokens=self.spec.generation.max_new_tokens,
            do_sample=self.spec.generation.do_sample,
            temperature=self.spec.generation.temperature if self.spec.generation.do_sample else None,
            oom_backoff=True,
        )
        total_tokens = 0
        for completed_idx, (s, prompt, (gen_text, num_toks, _)) in enumerate(
            zip(samples, prompts, gen_outputs), start=1
        ):
            total_tokens += num_toks
            is_corr = self._score(gen_text, s.gold_answer)
            if is_corr:
                correct += 1

            records.append({
                "sample_id": s.id,
                "prompt": prompt,
                "gold_answer": s.gold_answer,
                "generated_text": gen_text,
                "is_correct": is_corr,
            })
            if progress_callback is not None:
                progress_callback({"completed": completed_idx, "total": len(samples), "correct": correct})

        total = len(samples)
        acc = (correct / total) if total > 0 else 0.0
        elapsed = time.time() - start_time
        peak_vram = get_gpu_vram_allocated_gb(device)

        return EvaluationResult(
            total=total,
            correct=correct,
            accuracy=acc,
            records=records,
            total_tokens=total_tokens,
            total_time_sec=elapsed,
            tokens_per_sec=(total_tokens / elapsed) if elapsed > 0 else 0.0,
            peak_vram_gb=peak_vram,
        )

    def _score(self, prediction: str, gold: str) -> bool:
        metric = self.spec.scoring.metric.lower()
        if metric == "exact_match":
            return prediction.strip() == gold.strip()
        elif metric == "normalized_match":
            return prediction.strip().lower() == gold.strip().lower()
        elif metric == "numeric_exact_match":
            nums_pred = re.findall(r"-?\d+(?:\.\d+)?", prediction.replace(",", ""))
            nums_gold = re.findall(r"-?\d+(?:\.\d+)?", gold.replace(",", ""))
            if nums_pred and nums_gold:
                try:
                    return math.isclose(float(nums_pred[-1]), float(nums_gold[-1]), rel_tol=1e-5)
                except ValueError:
                    return False
            return False
        elif metric == "math_verify":
            if not MATH_VERIFY_AVAILABLE:
                raise BenchmarkError(
                    "Scorer 'math_verify' requires the 'math_verify' library, which is not installed. "
                    "Install it via 'pip install math-verify' or specify an alternative metric with --metric (e.g., numeric_exact_match, exact_match)."
                )
            try:
                from prunequest.benchmarks.scoring import verify_gsm8k_answer
                is_corr, _, _ = verify_gsm8k_answer(prediction, gold)
                return is_corr
            except Exception:
                try:
                    pred_p = parse(prediction)
                    gold_p = parse(gold)
                    return bool(verify(gold_p, pred_p))
                except Exception:
                    return False
        elif metric == "multiple_choice":
            pred_c = prediction.strip().upper()
            gold_c = gold.strip().upper()
            if pred_c == gold_c:
                return True
            if len(gold_c) == 1 and gold_c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                explicit_patterns = (
                    r"(?:FINAL\s+ANSWER|ANSWER|OPTION|CHOICE)\s*(?:IS|:)\s*\(?([A-Z])\)?(?:\b|$)",
                    r"(?:CHOOSE|SELECT|PICK)\s+(?:OPTION\s+|CHOICE\s+)?\(?([A-Z])\)?(?:\b|$)",
                )
                for pat in explicit_patterns:
                    matches = re.findall(pat, pred_c)
                    if matches:
                        return matches[-1] == gold_c
                lead_match = re.match(r"^\(?([A-Z])\)?(?:[.):\s]|$)", pred_c)
                if lead_match:
                    return lead_match.group(1) == gold_c
                matches = re.findall(r"\b([A-Z])\b", pred_c)
                if len(matches) == 1:
                    return matches[0] == gold_c
            return False
        elif metric == "regex":
            if not self.spec.scoring.regex_pattern:
                raise BenchmarkError("Scorer 'regex' requires a non-empty scoring.regex_pattern.")
            m = re.search(self.spec.scoring.regex_pattern, prediction)
            if m:
                extracted = m.group(1) if m.groups() else m.group(0)
                return extracted.strip() == gold.strip()
            return False
        return prediction.strip() == gold.strip()


class BenchmarkSpecCompiler:
    """
    Validates BenchmarkSpec files and provides compilation helpers.
    """

    @classmethod
    def validate_spec(cls, spec_path: str) -> Tuple[bool, List[str]]:
        errors = []
        if not os.path.exists(spec_path):
            return False, [f"Spec file not found: {spec_path}"]
        try:
            spec = BenchmarkSpec.from_yaml(spec_path)
            if not spec.name:
                errors.append("Spec 'name' is required.")
            if not spec.dataset.path:
                errors.append("Dataset 'path' is required.")
        except Exception as e:
            errors.append(f"YAML validation error: {str(e)}")

        return len(errors) == 0, errors

    @classmethod
    def preview_spec(cls, spec_path: str, count: int = 3) -> List[Dict[str, Any]]:
        spec = BenchmarkSpec.from_yaml(spec_path)
        bench = NativeBenchmark(spec)
        data = bench.load_data(smoke_size=count)
        samples = data.get("smoke", [])[:count]
        previews = []
        for s in samples:
            prompt = spec.task.prompt_template.replace("{{ input }}", s.question)
            previews.append({
                "id": s.id,
                "question": s.question[:100] + ("..." if len(s.question) > 100 else ""),
                "rendered_prompt": prompt[:150] + ("..." if len(prompt) > 150 else ""),
                "gold_answer": s.gold_answer,
            })
        return previews
