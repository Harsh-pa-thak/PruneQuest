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
from typing import Dict, Any, List, Tuple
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
        {"question": f"Q{i}", "answer": f"A{i}", "choices": [f"opt{i}a", f"opt{i}b", f"opt{i}c"]} for i in range(20)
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


# ===== Cache Behavior Regression Tests =====


def _make_bench_json(tmp_path, seed=42):
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(100)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))
    return _make_benchmark("json", str(path), seed=seed)


def test_cache_parameterless_returns_active_partitions(tmp_path):
    """Parameterless load_data() returns active cached partitions."""
    bench = _make_bench_json(tmp_path, seed=42)
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p2 = bench.load_data()  # parameterless
    assert len(p2["calibration"]) == 10
    assert len(p2["screening"]) == 5
    assert len(p2["dev"]) == 10
    assert p1["calibration"] is p2["calibration"]


def test_cache_invalidated_on_calibration_size_change(tmp_path):
    """Explicit load_data() with different calibration_size invalidates cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p2 = bench.load_data(calibration_size=20, screening_size=5, dev_size=10)
    assert len(p2["calibration"]) == 20


def test_cache_invalidated_on_screening_size_change(tmp_path):
    """Explicit load_data() with different screening_size invalidates cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p2 = bench.load_data(calibration_size=10, screening_size=10, dev_size=10)
    assert len(p2["screening"]) == 10


def test_cache_invalidated_on_dev_size_change(tmp_path):
    """Explicit load_data() with different dev_size invalidates cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p2 = bench.load_data(calibration_size=10, screening_size=5, dev_size=20)
    assert len(p2["dev"]) == 20


def test_cache_invalidated_on_smoke_size_change(tmp_path):
    """Explicit load_data() with different smoke_size invalidates cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    bench.load_data(calibration_size=10, screening_size=5, dev_size=20, smoke_size=5)
    p2 = bench.load_data(calibration_size=10, screening_size=5, dev_size=20, smoke_size=15)
    assert len(p2["smoke"]) == 15


def test_cache_preserved_on_identical_request(tmp_path):
    """Identical explicit load_data() calls preserve cache (same object)."""
    bench = _make_bench_json(tmp_path, seed=42)
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    p2 = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    assert p1["calibration"] is p2["calibration"]


def test_cache_equivalent_resolved_sizes_reuse_cache(tmp_path):
    """Explicit smoke_size=16 and omitted (default 16) produce same cache key and reuse cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    # First load with explicit smoke_size=16
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=20, smoke_size=16)
    # Second load with omitted smoke_size (defaults to 16) - same resolved sizes
    p2 = bench.load_data(calibration_size=10, screening_size=5, dev_size=20)
    # Should reuse cache (same object) because resolved cache key is identical
    assert p1["calibration"] is p2["calibration"]
    assert p1["smoke"] is p2["smoke"]
    assert len(p1["smoke"]) == 16
    assert len(p2["smoke"]) == 16


def test_cache_smoke_only_change_from_nondefault_to_16(tmp_path):
    """Smoke size change from non-default to explicit 16 with configured partition sizes."""
    bench = _make_bench_json(tmp_path, seed=42)
    # Configure partition sizes
    bench.configure_partitions(calibration_samples=10, screening_samples=5, acceptance_samples=20)
    # Load with smoke_size=7 (explicit)
    p1 = bench.load_data(smoke_size=7)
    assert len(p1["smoke"]) == 7
    assert p1["calibration"] is not None

    # Load with smoke_size=16 (explicit) - different smoke size should trigger reload
    p2 = bench.load_data(smoke_size=16)
    assert len(p2["smoke"]) == 16
    # Should be different object since smoke_size changed
    assert p2["smoke"] is not p1["smoke"]


def test_configure_partitions_invalidates_cache(tmp_path):
    """configure_partitions() change invalidates cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    bench.configure_partitions(calibration_samples=10, screening_samples=5, acceptance_samples=10)
    p1 = bench.load_data()
    assert len(p1["calibration"]) == 10

    bench.configure_partitions(calibration_samples=20, screening_samples=10, acceptance_samples=20)
    p2 = bench.load_data()
    assert len(p2["calibration"]) == 20


def test_partial_argument_resolution_uses_configured_defaults(tmp_path):
    """Partial load_data() arguments: configured values take precedence over explicit args."""
    bench = _make_bench_json(tmp_path, seed=42)
    bench.configure_partitions(calibration_samples=30, screening_samples=15, acceptance_samples=30)
    # Explicit calibration_size is ignored when configure_partitions already set it
    p = bench.load_data(calibration_size=40)
    assert len(p["calibration"]) == 30  # from configure_partitions (takes precedence)
    assert len(p["screening"]) == 15  # from configure_partitions
    assert len(p["dev"]) == 30  # from configure_partitions


def test_cache_multi_split_hf_invalidated_on_size_change(tmp_path):
    """Multi-split HF cache invalidated on size change."""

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
        name="test_hf_multisplit_cache",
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
        p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
        assert len(p1["calibration"]) == 10

        # Different calibration_size should trigger reload
        p2 = bench.load_data(calibration_size=20, screening_size=5, dev_size=10)
        assert len(p2["calibration"]) == 20


def test_failed_reload_preserves_previous_cache(tmp_path):
    """Failed reload (error) on same benchmark preserves previous valid cache state."""
    from prunequest.exceptions import BenchmarkError

    bench = _make_bench_json(tmp_path, seed=42)
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    assert len(p1["calibration"]) == 10
    original_calib = p1["calibration"]

    # Request sizes that would fail (insufficient data for disjoint partitions)
    # Need calibration + screening > total_samples (100)
    with pytest.raises(BenchmarkError, match="Insufficient data in dataset for disjoint partitions"):
        bench.load_data(calibration_size=60, screening_size=50, dev_size=10)

    # Parameterless call should return original cached object
    p_paramless = bench.load_data()
    assert p_paramless["calibration"] is original_calib
    assert len(p_paramless["calibration"]) == 10

    # Original explicit request should also return original cached object
    p_explicit = bench.load_data(calibration_size=10, screening_size=5, dev_size=10)
    assert p_explicit["calibration"] is original_calib


def test_evaluate_uses_active_cached_partitions(tmp_path):
    """evaluate() calls parameterless load_data() and uses active cached partitions."""
    from unittest.mock import MagicMock

    bench = _make_bench_json(tmp_path, seed=42)
    # Load with explicit sizes
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=20)
    assert len(p1["dev"]) == 20
    cached_dev_ids = [s.id for s in p1["dev"]]

    # evaluate() calls load_data() without parameters
    mock_model = MagicMock()
    mock_tok = MagicMock()
    mock_model.eval.return_value = mock_model
    mock_model.generate.return_value = None
    mock_tok.decode.return_value = "test"

    with patch("prunequest.benchmarks.spec.batched_generate_texts", return_value=[("test", 5, 0.1)]):
        result = bench.evaluate(mock_model, mock_tok, split_name="dev", max_samples=5, device="cpu")
    # Should use the cached 20 dev samples (first 5), not defaults
    assert result.total == 5
    # Verify the samples evaluated are from the cached dev partition
    assert result.records[0]["sample_id"] in cached_dev_ids[:5]


def test_preclamping_cache_key_identical_oversized_requests_reuse_cache(tmp_path):
    """Identical oversized dev requests that clamp to same actual size reuse cache."""
    bench = _make_bench_json(tmp_path, seed=42)
    # First load with dev_size=1000 (will clamp to 85 = 100 - 10 - 5)
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=1000)
    assert len(p1["dev"]) == 85  # Clamped

    # Second load with same oversized dev_size=1000 - same requested sizes
    p2 = bench.load_data(calibration_size=10, screening_size=5, dev_size=1000)
    assert len(p2["dev"]) == 85
    # Should reuse cache (same object) because requested cache key is identical
    assert p1["calibration"] is p2["calibration"]
    assert p1["dev"] is p2["dev"]


def test_preclamping_cache_key_different_requested_sizes_trigger_reload(tmp_path):
    """Different requested dev sizes that clamp to same actual size trigger reloads."""
    bench = _make_bench_json(tmp_path, seed=42)
    # First load with dev_size=1000 (clamps to 85)
    p1 = bench.load_data(calibration_size=10, screening_size=5, dev_size=1000)
    assert len(p1["dev"]) == 85

    # Second load with dev_size=200 (also clamps to 85) - different REQUESTED size
    p2 = bench.load_data(calibration_size=10, screening_size=5, dev_size=200)
    assert len(p2["dev"]) == 85
    # Should be DIFFERENT objects because requested cache key differs (1000 vs 200)
    assert p1["dev"] is not p2["dev"]
    assert p1["calibration"] is not p2["calibration"]


def test_partial_argument_resolution_after_explicit_load_unconfigured(tmp_path):
    """Partial args after explicit load on unconfigured bench use resolved defaults."""
    bench = _make_bench_json(tmp_path, seed=42)
    # No configure_partitions() called - unconfigured benchmark
    # First explicit load with specific sizes
    p1 = bench.load_data(calibration_size=20, screening_size=10, dev_size=30)
    assert len(p1["calibration"]) == 20
    assert len(p1["screening"]) == 10
    assert len(p1["dev"]) == 30

    # Second load with only calibration_size specified - others should use defaults (256, 64, 512)
    # but since we have 100 samples, dev will be clamped
    p2 = bench.load_data(calibration_size=15)
    assert len(p2["calibration"]) == 15
    assert len(p2["screening"]) == 64  # Default from _resolve_partition_sizes
    # dev_size defaults to 512 but will be clamped to 100 - 15 - 64 = 21
    assert len(p2["dev"]) == 21


# ===== Validation Regression Tests =====


def _valid_spec_dict(tmp_path):
    """Create a minimal valid spec dict."""
    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(20)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))
    return {
        "version": 1,
        "name": "valid_test",
        "dataset": {"source": "json", "path": str(path), "fields": {"input": "question", "target": "answer"}},
        "task": {"type": "generation"},
        "scoring": {"metric": "exact_match"},
        "optimization": {"metric": "exact_match", "retention": 0.99},
    }


def _validate_spec_dict(spec_dict: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a BenchmarkSpec dict using Pydantic model_validate."""
    errors = []
    try:
        spec = BenchmarkSpec.model_validate(spec_dict)
        if not spec.name:
            errors.append("Spec 'name' is required.")
        if not spec.dataset.path:
            errors.append("Dataset 'path' is required.")
    except Exception as e:
        errors.append(f"Validation error: {str(e)}")
    return len(errors) == 0, errors


@pytest.mark.parametrize("source", ["huggingface", "json", "jsonl", "csv", "parquet"])
def test_valid_dataset_sources(tmp_path, source):
    """All supported dataset sources accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["source"] = source
    if source == "huggingface":
        spec_dict["dataset"]["path"] = "dummy/dataset"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Source {source} rejected: {errors}"


def test_invalid_dataset_source_rejected(tmp_path):
    """Unknown dataset source rejected."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["source"] = "invalid_source"
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("Unsupported dataset source" in e for e in errors)


@pytest.mark.parametrize(
    "task_type", ["generation", "perplexity", "multiple_choice", "exact_answer", "math_equivalence"]
)
def test_valid_task_types(tmp_path, task_type):
    """All legitimate task types from TaskType enum accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["task"]["type"] = task_type
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Task type {task_type} rejected: {errors}"


def test_invalid_task_type_rejected(tmp_path):
    """Unknown task types rejected (e.g., log_likelihood, unsupported)."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["task"]["type"] = "log_likelihood"
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("Unsupported task type" in e for e in errors)

    spec_dict["task"]["type"] = "unsupported"
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("Unsupported task type" in e for e in errors)


@pytest.mark.parametrize(
    "metric",
    ["exact_match", "normalized_match", "numeric_exact_match", "math_verify", "multiple_choice", "regex", "perplexity"],
)
def test_valid_scoring_metrics(tmp_path, metric):
    """All seven supported scoring metrics accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = metric
    if metric == "regex":
        spec_dict["scoring"]["regex_pattern"] = "Answer: (\\d+)"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Metric {metric} rejected: {errors}"


def test_invalid_scoring_metric_rejected(tmp_path):
    """Unknown scoring metric rejected."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "unknown_metric"
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("Unsupported scoring metric" in e for e in errors)


def test_regex_requires_non_empty_pattern(tmp_path):
    """regex metric requires non-empty, compilable regex_pattern."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = ""
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("regex_pattern required" in e for e in errors)


def test_regex_rejects_invalid_pattern(tmp_path):
    """Invalid regex pattern rejected."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = "[invalid"
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("Invalid regex pattern" in e for e in errors)


def test_regex_accepts_valid_pattern(tmp_path):
    """Valid regex pattern accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = "Answer: (\\d+)"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Valid regex rejected: {errors}"


@pytest.mark.parametrize("role", ["calibration", "screening", "dev", "smoke", "final_test"])
def test_valid_split_mapping_roles(tmp_path, role):
    """All standard split_mapping roles accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["split_mapping"] = {role: "train"}
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Role {role} rejected: {errors}"


def test_unknown_split_mapping_role_rejected(tmp_path):
    """Unknown split_mapping role rejected."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["split_mapping"] = {"unknown_role": "train"}
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("Unknown split_mapping role" in e for e in errors)


def test_split_mapping_rejects_blank_value(tmp_path):
    """split_mapping with blank value rejected."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["split_mapping"] = {"calibration": ""}
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("non-empty string" in e for e in errors)


def test_partial_split_mapping_accepted(tmp_path):
    """Partial split_mapping (only some roles) accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["split_mapping"] = {"calibration": "train", "dev": "validation"}
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Partial mapping rejected: {errors}"


def test_custom_split_names_accepted(tmp_path):
    """Custom split names in split_mapping accepted."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["split_mapping"] = {"calibration": "my_train", "dev": "my_val", "final_test": "my_test"}
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Custom split names rejected: {errors}"


def test_shared_splits_accepted(tmp_path):
    """Shared split names in split_mapping accepted (e.g., calibration and screening both use train)."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["split_mapping"] = {
        "calibration": "train",
        "screening": "train",
        "dev": "validation",
        "smoke": "validation",
    }
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Shared splits rejected: {errors}"


def test_case_insensitive_source(tmp_path):
    """Dataset source is case-insensitive."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["source"] = "JSON"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Case-insensitive source rejected: {errors}"


def test_case_insensitive_task_type(tmp_path):
    """Task type is case-insensitive."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["task"]["type"] = "GENERATION"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Case-insensitive task type rejected: {errors}"


def test_case_insensitive_metric(tmp_path):
    """Scoring metric is case-insensitive."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "EXACT_MATCH"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Case-insensitive metric rejected: {errors}"


def test_validation_on_direct_construction(tmp_path):
    """Pydantic validators catch invalid configs on direct BenchmarkSpec construction."""
    from pydantic import ValidationError

    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(20)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match="Unsupported dataset source"):
        BenchmarkSpec(
            version=1,
            name="test",
            dataset={"source": "invalid", "path": str(path), "fields": {"input": "question", "target": "answer"}},
            task={"type": "generation"},
            scoring={"metric": "exact_match"},
            optimization={"metric": "exact_match", "retention": 0.99},
        )


def test_validation_on_yaml_loading(tmp_path):
    """YAML loading validates via Pydantic."""
    from pydantic import ValidationError

    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["source"] = "invalid"
    import yaml

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.dump(spec_dict))
    with pytest.raises(ValidationError, match="Unsupported dataset source"):
        BenchmarkSpec.from_yaml(str(yaml_path))


def test_validation_on_compiler_yaml(tmp_path):
    """Compiler validate_spec catches invalid YAML."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["source"] = "invalid"
    import yaml

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.dump(spec_dict))
    valid, errors = BenchmarkSpecCompiler.validate_spec(str(yaml_path))
    assert not valid
    assert any("Unsupported dataset source" in e for e in errors)


def test_preview_spec_rejects_invalid_spec(tmp_path):
    """preview_spec rejects invalid spec via compiler."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["dataset"]["source"] = "invalid"
    import yaml

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.dump(spec_dict))
    with pytest.raises(Exception, match="Unsupported dataset source"):
        BenchmarkSpecCompiler.preview_spec(str(yaml_path))


def test_valid_existing_spec_still_works(tmp_path):
    """Existing valid spec from test_spec_yaml_validation_and_scoring still passes."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "numeric_exact_match"
    spec_dict["task"]["prompt_template"] = "Solve: {{ input }}"
    valid, errors = _validate_spec_dict(spec_dict)
    assert valid, f"Previously valid spec rejected: {errors}"


# ===== Malformed type tests =====


@pytest.mark.parametrize(
    "field,value,error_substr",
    [
        ("dataset.source", 123, "Input should be a valid string"),
        ("dataset.source", ["json"], "Input should be a valid string"),
        ("task.type", 456, "Input should be a valid string"),
        ("scoring.metric", 789, "Input should be a valid string"),
        ("dataset.split_mapping", "not_a_dict", "Input should be a valid dictionary"),
        ("dataset.split_mapping", {"calibration": 123}, "Input should be a valid string"),
        ("dataset.split_mapping", {123: "train"}, "Input should be a valid string"),
    ],
)
def test_malformed_types_rejected(tmp_path, field, value, error_substr):
    """Malformed types for validated fields are rejected with ValidationError."""
    spec_dict = _valid_spec_dict(tmp_path)
    # Navigate to nested field
    parts = field.split(".")
    target = spec_dict
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = value
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid, f"Expected rejection for {field}={value}, got valid"
    assert any(error_substr in e for e in errors), f"Expected '{error_substr}' in errors: {errors}"


def test_missing_regex_pattern_direct_construction(tmp_path):
    """Missing regex_pattern on direct construction with metric=regex raises ValidationError."""
    from pydantic import ValidationError

    data = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(20)]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match="regex_pattern required"):
        BenchmarkSpec(
            version=1,
            name="test",
            dataset={"source": "json", "path": str(path), "fields": {"input": "question", "target": "answer"}},
            task={"type": "generation"},
            scoring={"metric": "regex"},  # No regex_pattern
            optimization={"metric": "regex", "retention": 0.99},
        )


def test_missing_regex_pattern_yaml_loading(tmp_path):
    """Missing regex_pattern on YAML loading raises ValidationError."""
    from pydantic import ValidationError

    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = None
    import yaml

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.dump(spec_dict))
    with pytest.raises(ValidationError, match="regex_pattern required"):
        BenchmarkSpec.from_yaml(str(yaml_path))


def test_missing_regex_pattern_compiler_validate(tmp_path):
    """Missing regex_pattern caught by compiler validate_spec."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = None
    import yaml

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.dump(spec_dict))
    valid, errors = BenchmarkSpecCompiler.validate_spec(str(yaml_path))
    assert not valid
    assert any("regex_pattern required" in e for e in errors)


def test_missing_regex_pattern_preview_spec(tmp_path):
    """Missing regex_pattern caught by preview_spec."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = None
    import yaml

    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.dump(spec_dict))
    with pytest.raises(Exception, match="regex_pattern required"):
        BenchmarkSpecCompiler.preview_spec(str(yaml_path))


def test_empty_whitespace_regex_pattern_rejected(tmp_path):
    """Whitespace-only regex_pattern rejected."""
    spec_dict = _valid_spec_dict(tmp_path)
    spec_dict["scoring"]["metric"] = "regex"
    spec_dict["scoring"]["regex_pattern"] = "   "
    valid, errors = _validate_spec_dict(spec_dict)
    assert not valid
    assert any("regex_pattern required" in e for e in errors)
