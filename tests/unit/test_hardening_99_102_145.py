"""Regression tests for #99 (NativeBenchmark data_splits/progress), #102 (FLAP calibration), and #145 (scoring/perplexity)."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from prunequest.benchmarks.scoring import extract_gsm8k_gold_answer, verify_gsm8k_answer
from prunequest.benchmarks.spec import BenchmarkSpec, NativeBenchmark
from prunequest.exceptions import BenchmarkError
from prunequest.flap.calibration.collector import FLAPActivationCollector
from prunequest.flap.calibration.dataset import DatasetManager, DatasetSample


# ---- #145: math_verify & fraction & multiple_choice & perplexity ----


def test_verify_gsm8k_rejects_intermediate_number_distractor():
    # Gold 42 appears in intermediate reasoning, final prose answer is 52.
    pred = "Step 1: We compute 42 + 10.\nStep 2: That gives 52.\nThe final answer is 52."
    ok, extracted, gold = verify_gsm8k_answer(pred, "42")
    assert ok is False
    assert extracted == "52"
    assert gold == "42"


def test_verify_gsm8k_rejects_unmarked_multiline_distractor():
    pred = "First count 42 apples.\nThen lose some.\nSo there are 19 left."
    ok, _, _ = verify_gsm8k_answer(pred, "42")
    assert ok is False


def test_extract_gsm8k_gold_preserves_fraction():
    assert extract_gsm8k_gold_answer("The ratio is 3/4") == "3/4"


def test_native_benchmark_multiple_choice_handles_prose_negation():
    spec = BenchmarkSpec(
        name="mc_test",
        dataset={"source": "jsonl", "path": "dummy.jsonl"},
        task={"type": "multiple_choice", "prompt_template": "{{ input }}"},
        scoring={"metric": "multiple_choice"},
    )
    bench = NativeBenchmark(spec, seed=42)
    assert bench._score("I choose B, not A.", "B") is True
    assert bench._score("I choose B, not A.", "A") is False
    assert bench._score("Not A, the answer is C.", "C") is True
    assert bench._score("Not A, the answer is C.", "A") is False
    assert bench._score("B) explanation follows", "B") is True
    assert bench._score("B or maybe A", "A") is False


def test_native_benchmark_regex_requires_pattern_at_score_time():
    spec = BenchmarkSpec(
        name="rx_test",
        dataset={"source": "jsonl", "path": "dummy.jsonl"},
        task={"type": "exact_answer", "prompt_template": "{{ input }}"},
        scoring={"metric": "regex", "regex_pattern": r"(\d+)"},
    )
    bench = NativeBenchmark(spec, seed=42)
    bench.spec.scoring.regex_pattern = None
    with pytest.raises(BenchmarkError, match="regex_pattern"):
        bench._score("42", "42")


def test_native_benchmark_math_verify_rejects_intermediate_distractor():
    spec = BenchmarkSpec(
        name="mv_test",
        dataset={"source": "jsonl", "path": "dummy.jsonl"},
        task={"type": "math_equivalence", "prompt_template": "{{ input }}"},
        scoring={"metric": "math_verify"},
    )
    bench = NativeBenchmark(spec, seed=42)
    assert bench._score("Start with 42, add 8.\nThe final answer is 50.", "42") is False
    assert bench._score("Start with 42, add 8.\nThe final answer is 50.", "50") is True


def test_native_benchmark_per_sample_perplexity_and_max_length():
    class _StubTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        pad_token_id = 0
        eos_token_id = 1
        model_max_length = 128

        def __init__(self):
            self.seen_max_lengths = []

        def __call__(self, texts, return_tensors="pt", padding=False, truncation=True, max_length=None):
            self.seen_max_lengths.append(max_length)
            batch = [texts] if isinstance(texts, str) else list(texts)
            seqs = [[min(max(ord(c) % 30, 1), 30) for c in t] or [1] for t in batch]
            if max_length:
                seqs = [s[:max_length] for s in seqs]
            width = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), width), dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask[i, : len(s)] = 1
            return SimpleNamespace(
                input_ids=ids,
                attention_mask=mask,
                to=lambda dev: {"input_ids": ids, "attention_mask": mask},
                __getitem__=lambda self_or_k, k=None: (ids if k == "input_ids" else mask) if k else None,
            )

    class _SeqTokenizer(_StubTokenizer):
        def __call__(self, texts, return_tensors="pt", padding=False, truncation=True, max_length=None):
            self.seen_max_lengths.append(max_length)
            batch = [texts] if isinstance(texts, str) else list(texts)
            seqs = [[min(max(ord(c) % 30, 1), 30) for c in t] or [1] for t in batch]
            if max_length:
                seqs = [s[:max_length] for s in seqs]
            width = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), width), dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask[i, : len(s)] = 1

            class _Batch(dict):
                def to(self, dev):
                    return _Batch({k: v.to(dev) for k, v in self.items()})

            return _Batch({"input_ids": ids, "attention_mask": mask})

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg)
    tok = _SeqTokenizer()
    spec = BenchmarkSpec(
        name="ppl_test",
        dataset={"source": "jsonl", "path": "dummy.jsonl"},
        task={"type": "perplexity", "prompt_template": "{{ input }}"},
        scoring={"metric": "perplexity"},
    )
    bench = NativeBenchmark(spec, seed=42, batch_size=2)
    from prunequest.benchmarks.base import BenchmarkSample
    samples = [
        BenchmarkSample(id="0", question="aaa", gold_answer="bbbbbb"),
        BenchmarkSample(id="1", question="zzz", gold_answer="yyyyyyyyyy"),
    ]
    progress = []
    res = bench._evaluate_perplexity(model, tok, samples, device="cpu", progress_callback=progress.append)
    assert res.total == 2
    assert res.total_tokens > 0
    assert all(m == 128 for m in tok.seen_max_lengths)
    assert res.records[0]["perplexity"] != pytest.approx(res.records[1]["perplexity"], rel=1e-6)
    assert progress == [{"completed": 2, "total": 2}]


# ---- #99: NativeBenchmark populates data_splits & progress_callback ----


def test_native_benchmark_populates_data_splits_and_progress(tmp_path):
    data_file = tmp_path / "items.jsonl"
    rows = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(10)]
    data_file.write_text("\n".join(pd.Series(rows).apply(lambda r: f'{{"question":"{r["question"]}","answer":"{r["answer"]}"}}')), encoding="utf-8")

    spec = BenchmarkSpec(
        name="splits_test",
        dataset={"source": "jsonl", "path": str(data_file)},
        task={"type": "exact_answer", "prompt_template": "{{ input }}"},
        scoring={"metric": "exact_match"},
    )
    bench = NativeBenchmark(spec, seed=7)
    splits = bench.load_data(calibration_size=3, screening_size=2, dev_size=3, smoke_size=2)
    assert bench.data_splits is splits
    assert len(bench.data_splits["calibration"]) == 3
    assert len(bench.data_splits["screening"]) == 2
    assert len(bench.data_splits["dev"]) == 3

    # Cache hit also preserves data_splits
    bench.data_splits = {}
    splits_cached = bench.load_data()
    assert bench.data_splits is splits_cached


# ---- #102: FLAP calibration csv/parquet, None-safe formatting, full_text, batch_size ----


def test_flap_dataset_manager_csv_parquet_and_none_safe(tmp_path):
    rows = [
        {"question": f"q{i}", "answer": None if i == 0 else f"a{i}"}
        for i in range(6)
    ]
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "cal.csv"
    pq_path = tmp_path / "cal.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)

    fake_tok = SimpleNamespace(chat_template=None)

    for path in (str(csv_path), str(pq_path)):
        mgr = DatasetManager(dataset_name=path, seed=42)
        splits = mgr.load_and_partition(calibration_samples=2, screening_samples=2, acceptance_samples=2, tokenizer=fake_tok)
        assert len(splits["calibration"]) == 2
        assert len(splits["screening"]) == 2
        assert len(splits["acceptance"]) == 2
        for s in splits["calibration"]:
            assert s.full_text is not None
            assert isinstance(s.gold_answer, str)


def test_flap_dataset_manager_rejects_unknown_extension(tmp_path):
    bad = tmp_path / "cal.txt"
    bad.write_text("nope", encoding="utf-8")
    mgr = DatasetManager(dataset_name=str(bad))
    with pytest.raises(ValueError, match="Unsupported local dataset file format"):
        mgr.load_and_partition(1, 1, 1)


def test_flap_activation_collector_batches_and_masks_padding():
    class _BatchAwareTokenizer:
        pad_token = None
        eos_token = "<eos>"

        def __call__(self, texts, return_tensors="pt", padding=False, truncation=True, max_length=32):
            batch = [texts] if isinstance(texts, str) else list(texts)
            lens = [len(t.split()) for t in batch]
            width = max(lens) if padding else lens[0]
            ids = torch.zeros((len(batch), width), dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for i, n in enumerate(lens):
                ids[i, :n] = torch.arange(1, n + 1)
                mask[i, :n] = 1

            class _Batch(dict):
                def to(self, dev):
                    return _Batch({k: v.to(dev) for k, v in self.items()})

            return _Batch({"input_ids": ids, "attention_mask": mask})

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg)
    tok = _BatchAwareTokenizer()
    samples = [
        DatasetSample(id="0", question="one two", gold_answer=""),
        DatasetSample(id="1", question="one two three four five six", gold_answer=""),
    ]
    c1 = FLAPActivationCollector(device="cpu")
    s1 = c1.collect(model, tok, samples, max_length=32, batch_size=1)
    c2 = FLAPActivationCollector(device="cpu")
    s2 = c2.collect(model, tok, samples, max_length=32, batch_size=2)

    assert s2[0].token_count == s1[0].token_count == 8
    assert torch.allclose(s2[0].mean, s1[0].mean, atol=1e-4, rtol=1e-4)
    assert tok.pad_token is None
