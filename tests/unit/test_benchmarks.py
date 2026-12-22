"""
Unit tests for benchmark parsing, mathematical normalization, and answer extraction.
"""

from unittest.mock import MagicMock, patch
import pytest
import torch
from prunequest.benchmarks.base import BenchmarkSample
from prunequest.benchmarks.gsm8k import (
    GSM8KBenchmark,
    extract_boxed_content,
    clean_math_answer,
    extract_gsm8k_gold_answer,
)
from prunequest.benchmarks.scoring import parse_numeric_value, verify_gsm8k_answer
from prunequest.exceptions import BenchmarkError


@pytest.mark.parametrize(
    ("prediction", "gold", "expected"),
    [
        ("The answer is 12.\n#### 7", "#### 12", False),
        (r"\boxed{12}" + "\n#### 7", "#### 12", False),
        ("The answer is 12.\n#### 7", "#### 7", True),
        (r"\boxed{12}" + "\n#### 7", "#### 7", True),
        ("#### 12\n" + r"\boxed{7}", "#### 7", True),
        (r"\boxed{12}" + "\n####", "#### 12", False),
    ],
)
def test_verify_gsm8k_uses_last_explicit_answer(prediction, gold, expected):
    correct, _, _ = verify_gsm8k_answer(prediction, gold)
    assert correct is expected


def test_boxed_parsing():
    assert extract_boxed_content(r"The answer is \boxed{42}.") == "42"
    assert extract_boxed_content(r"First \boxed{10} then \boxed{20}") == "20"
    assert extract_boxed_content(r"\boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert extract_boxed_content(r"\boxed{\text{42}}") == r"\text{42}"
    assert extract_boxed_content("No boxed number") is None
    # Truncated generation with unclosed brace
    assert extract_boxed_content(r"Final result: \boxed{15") == "15"


def test_clean_math_answer():
    assert clean_math_answer("$1,250") == "1250"
    assert clean_math_answer("50%") == "50"
    assert clean_math_answer("12.5 kg") == "12.5"
    assert clean_math_answer(r"\text{10 dollars}") == "10"
    assert clean_math_answer("-15.0") == "-15.0"


def test_parse_numeric_value():
    assert parse_numeric_value("42") == 42.0
    assert parse_numeric_value("-15.5") == -15.5
    assert parse_numeric_value(r"\frac{3}{4}") == 0.75
    assert parse_numeric_value("1/2") == 0.5
    assert parse_numeric_value("invalid") is None


def test_extract_gold_answer():
    ans = "Natalia sold 48/2 = 24 clips.\n#### 72"
    assert extract_gsm8k_gold_answer(ans) == "72"
    ans_neg = "Net balance is negative.\n#### -15"
    assert extract_gsm8k_gold_answer(ans_neg) == "-15"
    ans_commas = "Population grew.\n#### 1,250"
    assert extract_gsm8k_gold_answer(ans_commas) == "1250"


@pytest.mark.parametrize(
    ("fraction", "expected", "correct", "wrong"),
    [
        ("3/4", "3/4", "0.75", "4"),
        ("−3/4", "-3/4", "-0.75", "0.75"),
        ("-.5/2", "-0.5/2", "-0.25", "2.5"),
        ("- 3 / 4", "-3 / 4", "-0.75", "0.75"),
        (r"\frac{3}{4}", r"\frac{3}{4}", "0.75", "4"),
        (r"-\frac{3}{4}", r"\frac{-3}{4}", "-0.75", "0.75"),
        (r"-\frac{-3}{4}", r"\frac{3}{4}", "0.75", "-0.75"),
    ],
)
def test_gsm8k_unmarked_fraction(fraction, expected, correct, wrong):
    gold = f"After 2 steps the answer is {fraction}."
    assert extract_gsm8k_gold_answer(gold) == expected
    assert verify_gsm8k_answer(rf"\boxed{{{correct}}}", gold)[0]
    assert not verify_gsm8k_answer(rf"\boxed{{{wrong}}}", gold)[0]


def test_gsm8k_verification_logic():
    bench = GSM8KBenchmark()

    # Exact boxed match
    corr, pred, gold = bench.verify_answer(r"Reasoning... \boxed{72}", "#### 72")
    assert corr is True
    assert gold == "72"

    # Currency format
    corr, pred, gold = bench.verify_answer(r"\boxed{\$42}", "#### 42")
    assert corr is True

    # Decimal
    corr, pred, gold = bench.verify_answer(r"\boxed{3.5}", "#### 3.5")
    assert corr is True

    # Negative number
    corr, pred, gold = bench.verify_answer(r"\boxed{-15}", "#### -15")
    assert corr is True

    # Fraction equivalence
    corr, pred, gold = bench.verify_answer(r"\boxed{\frac{1}{2}}", "#### 0.5")
    assert corr is True
    corr, pred, gold = bench.verify_answer(r"\boxed{3/4}", "#### 0.75")
    assert corr is True

    # Wrong answer
    corr, pred, gold = bench.verify_answer(r"\boxed{73}", "#### 72")
    assert corr is False

    # Mentioning number in text but wrong final box
    corr, pred, gold = bench.verify_answer(r"We had 72 earlier but final is \boxed{10}", "#### 72")
    assert corr is False

    # Direct verify_gsm8k_answer tests
    corr, pred, gold = verify_gsm8k_answer("The result is 42.", "#### 42")
    assert corr is True
    assert gold == "42"


def test_gsm8k_unknown_split_raises():
    bench = GSM8KBenchmark()
    bench.data_splits = {"smoke": [], "dev": [], "calibration": []}
    dummy_model = None
    dummy_tok = None
    with pytest.raises(BenchmarkError, match="Unknown split 'invalid_split'"):
        bench.evaluate(dummy_model, dummy_tok, split_name="invalid_split")


def test_gsm8k_cpu_eval_skips_cuda_and_respects_zero_max_samples():
    bench = GSM8KBenchmark(max_new_tokens=16)
    bench.data_splits = {
        "smoke": [BenchmarkSample(id="s0", question="What is 2+2?", gold_answer="#### 4")]
    }

    mock_model = MagicMock()
    mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
    mock_tok = MagicMock()
    mock_tok.chat_template = None
    mock_tok.pad_token_id = 0
    mock_tok.eos_token_id = 2
    mock_enc = MagicMock()
    mock_enc.__getitem__.return_value = torch.tensor([[1, 2]])
    mock_enc.keys.return_value = ["input_ids"]
    mock_enc.to.return_value = mock_enc
    mock_tok.return_value = mock_enc
    mock_tok.decode.return_value = r"\boxed{4}"

    with (
        patch("prunequest.benchmarks.gsm8k.torch.cuda.is_available", return_value=True),
        patch("prunequest.benchmarks.gsm8k.torch.cuda.reset_peak_memory_stats") as mock_reset,
        patch("prunequest.benchmarks.gsm8k.torch.cuda.max_memory_allocated") as mock_max_mem,
    ):
        res_zero = bench.evaluate(mock_model, mock_tok, split_name="smoke", max_samples=0, device="cpu")
        assert res_zero.total == 0
        assert mock_model.generate.call_count == 0
        mock_reset.assert_not_called()
        mock_max_mem.assert_not_called()

        res_one = bench.evaluate(mock_model, mock_tok, split_name="smoke", max_samples=1, device="cpu")
        assert res_one.total == 1
        assert res_one.correct == 1
        assert res_one.peak_vram_gb == 0.0
        mock_reset.assert_not_called()
        mock_max_mem.assert_not_called()

        gen_kwargs = mock_model.generate.call_args.kwargs
        assert gen_kwargs["do_sample"] is False
        assert "temperature" not in gen_kwargs
        assert gen_kwargs["pad_token_id"] == 0
