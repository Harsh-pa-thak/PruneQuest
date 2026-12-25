"""Tests for Issue #111: batched benchmark eval, OOM backoff, perplexity, MC/chat, config_name."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from prunequest.benchmarks.spec import (
    BenchmarkSpec,
    DatasetConfig,
    DatasetFields,
    NativeBenchmark,
    ScoringConfig,
    TaskConfig,
)
from prunequest.datasets.spec_builder import BenchmarkSpecBuilder


class _DummyTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"
    chat_template = None

    def __call__(self, text_or_list, return_tensors="pt", padding=False, truncation=False, max_length=None):
        if isinstance(text_or_list, str):
            batch = [text_or_list]
        else:
            batch = list(text_or_list)
        max_len = max(max(2, len(t.split())) for t in batch)
        if max_length is not None:
            max_len = min(max_len, max_length)
        input_ids = torch.ones((len(batch), max_len), dtype=torch.long)
        attention_mask = torch.ones((len(batch), max_len), dtype=torch.long)
        class _Batch(dict):
            input_ids = None
            attention_mask = None

            def to(self, dev):
                return self

        batch_obj = _Batch({"input_ids": input_ids, "attention_mask": attention_mask})
        batch_obj.input_ids = input_ids
        batch_obj.attention_mask = attention_mask
        return batch_obj

    def decode(self, ids, skip_special_tokens=True):
        return "A"


def test_native_benchmark_mc_and_batched_oom_backoff(tmp_path):
    ds_file = tmp_path / "mc.json"
    import json
    rows = [
        {"question": f"Q{i}?", "choices": ["alpha", "beta", "gamma"], "answer": 0}
        for i in range(6)
    ]
    ds_file.write_text(json.dumps(rows), encoding="utf-8")

    spec = BenchmarkSpec(
        name="mc_test",
        dataset=DatasetConfig(source="json", path=str(ds_file)),
        task=TaskConfig(type="multiple_choice"),
        scoring=ScoringConfig(metric="multiple_choice"),
    )
    bench = NativeBenchmark(spec, batch_size=2)
    bench.load_data(calibration_size=2, screening_size=2, dev_size=2)

    calls = []

    def fake_generate(input_ids=None, attention_mask=None, **kwargs):
        calls.append(input_ids.shape[0])
        if input_ids.shape[0] > 1:
            raise RuntimeError("CUDA out of memory")
        return torch.cat([input_ids, torch.tensor([[2]])], dim=1)

    model = MagicMock()
    model.generate.side_effect = fake_generate

    res = bench.evaluate(model, _DummyTokenizer(), split_name="dev", max_samples=2, device="cpu")
    assert res.total == 2
    assert res.correct == 2
    assert res.accuracy == 1.0
    assert 2 in calls and 1 in calls
    assert "A. alpha" in res.records[0]["prompt"]


def test_native_benchmark_perplexity_and_chat(tmp_path):
    import json
    ds_file = tmp_path / "chat.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": f"Hi {i}"}, {"role": "assistant", "content": f"Hello {i}"}]}
        for i in range(6)
    ]
    ds_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    spec = BenchmarkSpec(
        name="ppl_test",
        dataset=DatasetConfig(source="jsonl", path=str(ds_file), fields=DatasetFields(input="messages", target="messages")),
        task=TaskConfig(type="perplexity"),
        scoring=ScoringConfig(metric="perplexity", higher_is_better=False),
    )
    bench = NativeBenchmark(spec, batch_size=2)
    assert bench.metric_direction == "lower"
    bench.load_data(calibration_size=2, screening_size=2, dev_size=2)

    import math
    other_logit = math.log((math.e - 1.0) / 3.0)

    def fake_forward(input_ids=None, attention_mask=None, **kwargs):
        bsz, seqlen = input_ids.shape
        logits = torch.full((bsz, seqlen, 4), other_logit, dtype=torch.float32)
        logits[:, :, 1] = 0.0
        return SimpleNamespace(logits=logits)

    model = MagicMock(side_effect=fake_forward)

    res = bench.evaluate(model, _DummyTokenizer(), split_name="dev", max_samples=2, device="cpu")
    assert res.total == 2
    assert abs(res.accuracy - 2.7182818) < 1e-3


def test_spec_builder_config_name():
    spec = BenchmarkSpecBuilder.build(
        name="mmlu_en",
        source="huggingface",
        path="cais/mmlu",
        input_col="question",
        target_col="answer",
        config_name="all",
    )
    assert spec.dataset.config_name == "all"
