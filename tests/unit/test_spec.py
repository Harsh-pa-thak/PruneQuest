"""
Unit tests for declarative BenchmarkSpec schema, YAML compilation, and native scoring.
"""

import tempfile
import yaml
import json
import pandas as pd
from unittest.mock import patch
import random
import pytest
from prunequest.benchmarks.spec import (
    BenchmarkSpec,
    NativeBenchmark,
    BenchmarkSpecCompiler,
)


def test_spec_yaml_validation_and_scoring():
    spec_dict = {
        "version": 1,
        "name": "custom_test_bench",
        "dataset": {
            "source": "json",
            "path": "dummy.json",
            "fields": {"input": "question", "target": "answer"},
        },
        "task": {
            "type": "generation",
            "prompt_template": "Solve: {{ input }}",
        },
        "scoring": {
            "metric": "numeric_exact_match",
            "higher_is_better": True,
        },
        "optimization": {
            "metric": "numeric_exact_match",
            "retention": 0.95,
        },
    }

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.dump(spec_dict, f)
        yaml_path = f.name

    valid, errors = BenchmarkSpecCompiler.validate_spec(yaml_path)
    assert valid is True
    assert len(errors) == 0

    spec = BenchmarkSpec.from_yaml(yaml_path)
    assert spec.name == "custom_test_bench"
    assert spec.scoring.metric == "numeric_exact_match"

    bench = NativeBenchmark(spec)
    # Test numeric scoring logic
    assert bench._score("The answer is 42", "42") is True
    assert bench._score("Result: 42.0", "42") is True
    assert bench._score("Result: 100", "42") is False


def test_spec_disjoint_partitions():
    import json

    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        json_path = f.name

    spec = BenchmarkSpec(
        name="test_partitions",
        dataset={"source": "json", "path": json_path, "fields": {"input": "question", "target": "answer"}},
        task={"type": "generation"},
        scoring={"metric": "exact_match"},
        optimization={"metric": "exact_match", "retention": 0.99},
    )
    bench = NativeBenchmark(spec)
    partitions = bench.load_data(calibration_size=20, screening_size=10, dev_size=30)

    calib_ids = {s.id for s in partitions["calibration"]}
    screen_ids = {s.id for s in partitions["screening"]}
    dev_ids = {s.id for s in partitions["dev"]}
    test_ids = {s.id for s in partitions["test"]}

    assert len(calib_ids) == 20
    assert len(screen_ids) == 10
    assert len(dev_ids) == 30
    assert len(test_ids) == 40  # 100 - 20 - 10 - 30

    # Ensure zero overlap between partitions
    assert calib_ids.isdisjoint(screen_ids)
    assert calib_ids.isdisjoint(dev_ids)
    assert screen_ids.isdisjoint(dev_ids)
    assert test_ids.isdisjoint(calib_ids)
    assert test_ids.isdisjoint(screen_ids)
    assert test_ids.isdisjoint(dev_ids)


def test_spec_insufficient_samples_raises_leakage_error():
    import json
    import pytest
    from prunequest.exceptions import BenchmarkError

    # Only 30 samples, but we request 20 calib + 10 screen + 30 dev = 60 needed
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(30)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        json_path = f.name

    spec = BenchmarkSpec(
        name="test_insufficient",
        dataset={"source": "json", "path": json_path, "fields": {"input": "question", "target": "answer"}},
        task={"type": "generation"},
        scoring={"metric": "exact_match"},
        optimization={"metric": "exact_match", "retention": 0.99},
    )
    bench = NativeBenchmark(spec)
    with pytest.raises(BenchmarkError, match="Insufficient data in dataset for disjoint partitions"):
        bench.load_data(calibration_size=20, screening_size=10, dev_size=30)


def test_spec_missing_fields_raises_error():
    import json
    import pytest
    from prunequest.exceptions import BenchmarkError

    # Missing 'answer' column
    data = [{"question": "What is 2+2?"}]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        json_path = f.name

    spec = BenchmarkSpec(
        name="test_missing_col",
        dataset={"source": "json", "path": json_path, "fields": {"input": "question", "target": "answer"}},
        task={"type": "generation"},
        scoring={"metric": "exact_match"},
        optimization={"metric": "exact_match", "retention": 0.99},
    )
    bench = NativeBenchmark(spec)
    with pytest.raises(BenchmarkError, match="Required target field 'answer' missing"):
        bench.load_data()


def test_spec_unknown_split_raises_error():
    import json
    import pytest
    from unittest.mock import MagicMock
    from prunequest.exceptions import BenchmarkError

    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        json_path = f.name

    spec = BenchmarkSpec(
        name="test_unknown_split",
        dataset={"source": "json", "path": json_path, "fields": {"input": "question", "target": "answer"}},
        task={"type": "generation"},
        scoring={"metric": "exact_match"},
        optimization={"metric": "exact_match", "retention": 0.99},
    )
    bench = NativeBenchmark(spec)
    bench.load_data(calibration_size=20, screening_size=10, dev_size=30)
    mock_model = MagicMock()
    mock_tok = MagicMock()

    with pytest.raises(BenchmarkError, match="Requested evaluation split 'non_existent_split' is not available"):
        bench.evaluate(mock_model, mock_tok, split_name="non_existent_split")


def test_spec_multiple_choice_and_math_verify():
    import pytest
    from unittest.mock import patch
    from prunequest.exceptions import BenchmarkError

    spec = BenchmarkSpec(
        name="test_mc",
        dataset={"source": "json", "path": "dummy.json", "fields": {"input": "question", "target": "answer"}},
        task={"type": "multiple_choice"},
        scoring={"metric": "multiple_choice"},
        optimization={"metric": "multiple_choice", "retention": 0.99},
    )
    bench = NativeBenchmark(spec)
    assert bench._score("A", "A") is True
    assert bench._score("The correct answer is B.", "B") is True
    assert bench._score("Choice C", "C") is True
    assert bench._score("D", "A") is False

    # math_verify error when library unavailable
    spec_mv = BenchmarkSpec(
        name="test_mv",
        dataset={"source": "json", "path": "dummy.json", "fields": {"input": "question", "target": "answer"}},
        task={"type": "generation"},
        scoring={"metric": "math_verify"},
        optimization={"metric": "math_verify", "retention": 0.99},
    )
    bench_mv = NativeBenchmark(spec_mv)
    with patch("prunequest.benchmarks.spec.MATH_VERIFY_AVAILABLE", False):
        with pytest.raises(BenchmarkError, match="Scorer 'math_verify' requires the 'math_verify' library"):
            bench_mv._score("42", "42")


def _reference_shuffle(samples, seed):
    """Independent reference shuffle using random.Random for verification."""
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def _make_benchmark(source, path, seed=42):
    spec = BenchmarkSpec(
        name=f"test_shuffle_{source}",
        dataset={"source": source, "path": path, "fields": {"input": "question", "target": "answer"}},
        task={"type": "generation"},
        scoring={"metric": "exact_match"},
        optimization={"metric": "exact_match", "retention": 0.99},
    )
    return NativeBenchmark(spec, seed=seed)


def _verify_partitions(bench, seed, calibration_size, screening_size, dev_size, total_samples):
    """Verify shuffled partitions match independent reference and all four are pairwise disjoint."""
    partitions = bench.load_data(calibration_size=calibration_size, screening_size=screening_size, dev_size=dev_size)
    calib_ids = [s.id for s in partitions["calibration"]]
    screen_ids = [s.id for s in partitions["screening"]]
    dev_ids = [s.id for s in partitions["dev"]]
    test_ids = [s.id for s in partitions["test"]]

    # Reference shuffled IDs
    all_ids = [str(i) for i in range(total_samples)]
    ref_shuffled = _reference_shuffle(all_ids, seed)

    expected_calib = ref_shuffled[:calibration_size]
    expected_screen = ref_shuffled[calibration_size : calibration_size + screening_size]
    expected_dev = ref_shuffled[calibration_size + screening_size : calibration_size + screening_size + dev_size]
    expected_test = ref_shuffled[calibration_size + screening_size + dev_size :]

    assert calib_ids == expected_calib, f"Calibration IDs mismatch for seed {seed}"
    assert screen_ids == expected_screen, f"Screening IDs mismatch for seed {seed}"
    assert dev_ids == expected_dev, f"Dev IDs mismatch for seed {seed}"
    assert test_ids == expected_test, f"Test IDs mismatch for seed {seed}"

    # Pairwise disjoint
    for name_a, ids_a in [("calibration", calib_ids), ("screening", screen_ids), ("dev", dev_ids), ("test", test_ids)]:
        for name_b, ids_b in [
            ("calibration", calib_ids),
            ("screening", screen_ids),
            ("dev", dev_ids),
            ("test", test_ids),
        ]:
            if name_a < name_b:
                assert set(ids_a).isdisjoint(ids_b), f"{name_a} and {name_b} overlap"

    # Lengths
    assert len(calib_ids) == calibration_size
    assert len(screen_ids) == screening_size
    assert len(dev_ids) == dev_size


def _write_json(tmp, data):
    path = tmp / "data.json"
    path.write_text(json.dumps(data))
    return str(path)


def _write_jsonl(tmp, data):
    path = tmp / "data.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in data))
    return str(path)


def _write_csv(tmp, data):
    path = tmp / "data.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    return str(path)


def _write_parquet(tmp, data):
    path = tmp / "data.parquet"
    pd.DataFrame(data).to_parquet(path, index=False)
    return str(path)


@pytest.mark.parametrize(
    "source,writer",
    [
        ("json", _write_json),
        ("jsonl", _write_jsonl),
        ("csv", _write_csv),
        ("parquet", _write_parquet),
    ],
)
def test_seeded_shuffle_local_formats(tmp_path, source, writer):
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
    path = writer(tmp_path, data)

    bench1 = _make_benchmark(source, path, seed=42)
    bench2 = _make_benchmark(source, path, seed=123)

    _verify_partitions(bench1, 42, 10, 5, 10, 100)
    _verify_partitions(bench2, 123, 10, 5, 10, 100)

    # Different seeds produce different partitions
    p1 = bench1.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p2 = bench2.load_data(calibration_size=10, screening_size=5, dev_size=10)
    assert [s.id for s in p1["calibration"]] != [s.id for s in p2["calibration"]]


def test_seeded_shuffle_hf_singlesplit():
    class MockDataset:
        def __init__(self):
            self.data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]

        def __iter__(self):
            return iter(self.data)

        def __len__(self):
            return len(self.data)

    mock_ds = MockDataset()

    with patch("datasets.load_dataset", return_value=mock_ds):
        bench1 = _make_benchmark("huggingface", "dummy", seed=42)
        bench2 = _make_benchmark("huggingface", "dummy", seed=123)

        _verify_partitions(bench1, 42, 10, 5, 10, 100)
        _verify_partitions(bench2, 123, 10, 5, 10, 100)


def test_seeded_shuffle_hf_datasetdict_single_split():
    class MockDatasetDict:
        def __init__(self):
            self.train = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]

        def keys(self):
            return ["train"]

        def __getitem__(self, key):
            return getattr(self, key)

    mock_ds = MockDatasetDict()

    with patch("datasets.load_dataset", return_value=mock_ds):
        bench1 = _make_benchmark("huggingface", "dummy", seed=42)
        bench2 = _make_benchmark("huggingface", "dummy", seed=123)

        _verify_partitions(bench1, 42, 10, 5, 10, 100)
        _verify_partitions(bench2, 123, 10, 5, 10, 100)


def test_same_seed_reproducibility_across_instances(tmp_path):
    """Fresh benchmark instances with same seed produce identical partitions."""
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))

    bench_a = _make_benchmark("json", str(path), seed=999)
    bench_b = _make_benchmark("json", str(path), seed=999)

    p_a = bench_a.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p_b = bench_b.load_data(calibration_size=10, screening_size=5, dev_size=10)

    for split in ["calibration", "screening", "dev", "test", "full", "smoke"]:
        ids_a = [s.id for s in p_a[split]]
        ids_b = [s.id for s in p_b[split]]
        assert ids_a == ids_b, f"Split {split} differs across fresh instances"


def test_seeded_shuffle_preserves_question_answer_association(tmp_path):
    """Question, answer, metadata stay associated with correct shuffled ID."""
    data = [
        {"question": f"Q{i}", "answer": f"A{i}", "choices": [f"opt{i}a", f"opt{i}b", f"opt{i}c"]}
        for i in range(20)
    ]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))

    bench = _make_benchmark("json", str(path), seed=42)
    partitions = bench.load_data(calibration_size=5, screening_size=3, dev_size=4)

    for split_name in ["calibration", "screening", "dev"]:
        for sample in partitions[split_name]:
            idx = int(sample.id)
            assert sample.question == f"Q{idx}"
            assert sample.gold_answer == f"A{idx}"
            # choices column is extracted into metadata["choices"] by _extract_row_record
            assert sample.metadata.get("choices") == [f"opt{idx}a", f"opt{idx}b", f"opt{idx}c"]


def test_seeded_shuffle_clamping_unchanged(tmp_path):
    """Dev clamping behavior unchanged after shuffle."""
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(30)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))

    bench = _make_benchmark("json", str(path), seed=42)
    partitions = bench.load_data(calibration_size=10, screening_size=5, dev_size=50)

    assert len(partitions["calibration"]) == 10
    assert len(partitions["screening"]) == 5
    assert len(partitions["dev"]) == 15  # Clamped to 30 - 10 - 5


def test_multi_split_hf_ordering_unchanged():
    """Multi-split HF datasets must NOT be shuffled (use predefined splits)."""

    class MockDatasetDict:
        def __init__(self):
            self.train = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
            self.validation = [{"question": f"V{i}", "answer": f"VA{i}"} for i in range(50)]
            self.test = [{"question": f"T{i}", "answer": f"TA{i}"} for i in range(30)]

        def keys(self):
            return ["train", "validation", "test"]

        def __getitem__(self, key):
            return getattr(self, key)

    mock_ds = MockDatasetDict()
    spec = BenchmarkSpec(
        name="test_hf_multisplit",
        dataset={
            "source": "huggingface",
            "path": "dummy",
            "fields": {"input": "question", "target": "answer"},
            "split_mapping": {"calibration": "train", "dev": "validation", "smoke": "validation", "final_test": "test"},
        },
        task={"type": "generation"},
        scoring={"metric": "exact_match"},
        optimization={"metric": "exact_match", "retention": 0.99},
    )

    with patch("datasets.load_dataset", return_value=mock_ds):
        bench = NativeBenchmark(spec, seed=42)
        partitions = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)

        # Multi-split uses sequential order from each split, NOT shuffled
        calib_ids = [s.id for s in partitions["calibration"]]
        assert calib_ids == [f"train_{i}" for i in range(10)]

        dev_ids = [s.id for s in partitions["dev"]]
        assert dev_ids == [f"val_{i}" for i in range(10)]

        # Same seed, different seed - multi-split should be identical (no shuffle)
        bench2 = NativeBenchmark(spec, seed=999)
        partitions2 = bench2.load_data(calibration_size=10, screening_size=5, dev_size=10)
        assert [s.id for s in partitions2["calibration"]] == calib_ids


def test_seeded_shuffle_smoke_and_full_partitions(tmp_path):
    """Smoke and full partitions derived correctly from shuffled data."""
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))

    bench = _make_benchmark("json", str(path), seed=42)
    partitions = bench.load_data(calibration_size=10, screening_size=5, dev_size=20, smoke_size=7)

    # Smoke is first 7 of dev
    dev_ids = [s.id for s in partitions["dev"]]
    smoke_ids = [s.id for s in partitions["smoke"]]
    assert smoke_ids == dev_ids[:7]

    # Full is all samples in shuffled order
    all_ids = [s.id for s in partitions["full"]]
    expected_all = _reference_shuffle([str(i) for i in range(100)], 42)
    assert all_ids == expected_all
