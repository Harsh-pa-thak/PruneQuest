"""
Regression tests for PruneQuest issue #146:
Prompt-level deduplication and fingerprint verification.

These tests are written to fail against the original code and pass after the fix.
"""

import json
from tempfile import NamedTemporaryFile

import pytest

from prunequest.datasets import DatasetInspector, DatasetPartitioner, DatasetSourceResolver
from prunequest.datasets.models import DatasetFingerprint, DatasetSourceType, ResolvedDatasetSource
from prunequest.exceptions import BenchmarkError


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------------------
# 1. Prompt-level deduplication
# ---------------------------------------------------------------------------


def test_identical_prompts_different_targets_single_retention():
    """Identical prompts with different targets should retain only first valid occurrence."""
    records = [
        {"id": "0", "question": "What is 2+2?", "answer": "4"},
        {"id": "1", "question": "What is 2+2?", "answer": "Four"},
        {"id": "2", "question": "What is 2+2?", "answer": "  4  "},
        {"id": "3", "question": "What is 3+3?", "answer": "6"},
        {"id": "4", "question": "What is 4+4?", "answer": "8"},
        {"id": "5", "question": "What is 5+5?", "answer": "10"},
    ]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, fingerprint = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=2,
        screening_size=1,
        dev_size=1,
        seed=42,
    )

    # 4 unique prompts: "What is 2+2?" (3 variants -> 1), "What is 3+3?", "What is 4+4?", "What is 5+5?"
    assert fingerprint.total_samples == 4, f"Expected 4 unique prompts, got {fingerprint.total_samples}"

    # Collect all prompts across partitions
    all_prompts = []
    for part_name in ("calibration", "screening", "dev", "final_test"):
        for s in partitions[part_name]:
            all_prompts.append(s.question.strip().lower())

    # Each prompt should appear at most once across calibration/screening/dev/final_test
    # (smoke and full are allowed to overlap)
    from collections import Counter

    prompt_counts = Counter(all_prompts)
    for prompt, count in prompt_counts.items():
        assert count == 1, f"Prompt '{prompt}' appears {count} times across disjoint partitions"

    # The retained "What is 2+2?" should have the first valid target ("4")
    what_is_2_plus_2 = [s for s in partitions["full"] if s.question.strip().lower() == "what is 2+2?"]
    assert len(what_is_2_plus_2) == 1
    assert what_is_2_plus_2[0].gold_answer == "4"
    assert what_is_2_plus_2[0].id == "0"


def test_case_whitespace_variants_normalized():
    """Case and surrounding whitespace variants should be normalized to same prompt."""
    records = [
        {"id": "0", "question": "What is 2+2?", "answer": "4"},
        {"id": "1", "question": "WHAT IS 2+2?", "answer": "Four"},
        {"id": "2", "question": "  What is 2+2?  ", "answer": "  4  "},
        {"id": "3", "question": "what is 2+2?", "answer": "four"},
        {"id": "4", "question": "What is 3+3?", "answer": "6"},
        {"id": "5", "question": "What is 4+4?", "answer": "8"},
    ]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, fingerprint = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=1,
        screening_size=1,
        dev_size=1,
        seed=42,
    )

    # Only 3 unique prompts after normalization
    assert fingerprint.total_samples == 3, f"Expected 3 unique prompts, got {fingerprint.total_samples}"

    # The retained "what is 2+2?" should have the first valid target ("4")
    what_is_2_plus_2 = [s for s in partitions["full"] if s.question.strip().lower() == "what is 2+2?"]
    assert len(what_is_2_plus_2) == 1
    assert what_is_2_plus_2[0].gold_answer == "4"
    assert what_is_2_plus_2[0].id == "0"


def test_first_valid_occurrence_retained_across_seeds():
    """First valid occurrence should be retained regardless of shuffle seed."""
    records = [
        {"id": "0", "question": "Same prompt", "answer": "First target"},
        {"id": "1", "question": "Same prompt", "answer": "Second target"},
        {"id": "2", "question": "Same prompt", "answer": "Third target"},
        {"id": "3", "question": "Other prompt", "answer": "Target"},
        {"id": "4", "question": "Third prompt", "answer": "Target"},
    ]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    # Test with different seeds - first valid occurrence (id=0) should always be the one retained
    for seed in (42, 123, 999):
        partitions, _ = DatasetPartitioner.partition_records(
            resolved_source=resolved,
            raw_records=records,
            input_col="question",
            target_col="answer",
            task_type="generation",
            scorer="normalized_match",
            calibration_size=1,
            screening_size=1,
            dev_size=1,
            seed=seed,
        )

        # Find the sample with "Same prompt" in full partition
        same_prompt_samples = [s for s in partitions["full"] if s.question == "Same prompt"]
        assert len(same_prompt_samples) == 1, f"Seed {seed}: Expected 1 'Same prompt', got {len(same_prompt_samples)}"
        # The retained one should be the first valid occurrence (id=0)
        assert same_prompt_samples[0].id == "0", f"Seed {seed}: Expected id=0, got id={same_prompt_samples[0].id}"
        assert same_prompt_samples[0].gold_answer == "First target", (
            f"Seed {seed}: Expected 'First target', got '{same_prompt_samples[0].gold_answer}'"
        )


def test_invalid_first_target_then_valid_retained():
    """Invalid first occurrence (missing target) should not prevent later valid occurrence."""
    records = [
        {"id": "0", "question": "Prompt A", "answer": None},  # Invalid - missing target
        {"id": "1", "question": "Prompt A", "answer": "Valid target"},  # Valid - should be retained
        {"id": "2", "question": "Prompt B", "answer": "Target B"},
    ]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, fingerprint = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=1,
        screening_size=1,
        dev_size=0,
        seed=42,
    )

    # Should have 2 unique prompts: "Prompt A" (with valid target) and "Prompt B"
    assert fingerprint.total_samples == 2, f"Expected 2 unique prompts, got {fingerprint.total_samples}"

    # The retained "Prompt A" should have the valid target
    prompt_a_samples = [s for s in partitions["full"] if s.question == "Prompt A"]
    assert len(prompt_a_samples) == 1
    assert prompt_a_samples[0].gold_answer == "Valid target"
    assert prompt_a_samples[0].id == "1"  # Original index preserved


def test_explicit_and_implicit_sample_id_preservation():
    """Sample IDs should preserve original row indices, using source index when no explicit ID."""
    records = [
        {"id": "explicit_0", "question": "Q0", "answer": "A0"},
        {"question": "Q1", "answer": None},  # Missing target - skipped, no explicit ID
        {"id": "explicit_2", "question": "Q2", "answer": "A2"},
        {"id": "explicit_3", "question": "Q0", "answer": "A0"},  # Duplicate - skipped
        {"question": "Q4", "answer": "A4"},  # No explicit ID - should use source index 4
    ]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, _ = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=1,
        screening_size=1,
        dev_size=1,
        seed=42,
    )

    full_ids = {s.id for s in partitions["full"]}
    # Should preserve explicit IDs for valid unique samples
    # Q0 (id=explicit_0), Q2 (id=explicit_2), Q4 (id=4 - source index used)
    assert full_ids == {"explicit_0", "explicit_2", "4"}, f"Got {full_ids}"


def test_unique_prompt_counting():
    """count_valid_unique_samples should count unique prompts, not prompt-target pairs."""
    records = [
        {"id": "0", "question": "Prompt A", "answer": "Target 1"},
        {"id": "1", "question": "Prompt A", "answer": "Target 2"},
        {"id": "2", "question": "Prompt A", "answer": "Target 3"},
        {"id": "3", "question": "Prompt B", "answer": "Target 1"},
        {"id": "4", "question": "Prompt B", "answer": "Target 2"},
        {"id": "5", "question": "Prompt C", "answer": "Target 1"},
    ]

    count = DatasetPartitioner.count_valid_unique_samples(records, "question", "answer")
    assert count == 3, f"Expected 3 unique prompts, got {count}"


def test_prompt_disjointness_across_partitions():
    """Prompts should be disjoint across calibration, screening, dev, and final_test."""
    records = [{"id": str(i), "question": f"Prompt {i}", "answer": f"Answer {i}"} for i in range(20)]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, _ = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=5,
        screening_size=5,
        dev_size=5,
        seed=42,
    )

    # Collect prompts from disjoint partitions
    disjoint_partitions = ["calibration", "screening", "dev", "final_test"]
    all_prompts = {}
    for part_name in disjoint_partitions:
        for s in partitions[part_name]:
            prompt = s.question.strip().lower()
            if prompt in all_prompts:
                all_prompts[prompt].append(part_name)
            else:
                all_prompts[prompt] = [part_name]

    # No prompt should appear in more than one disjoint partition
    for prompt, parts in all_prompts.items():
        assert len(parts) == 1, f"Prompt '{prompt}' appears in partitions: {parts}"


def test_smoke_full_overlap_semantics_unchanged():
    """Smoke and full partition overlap behavior should remain unchanged."""
    records = [{"id": str(i), "question": f"Prompt {i}", "answer": f"Answer {i}"} for i in range(10)]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, _ = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=2,
        screening_size=2,
        dev_size=2,
        seed=42,
    )

    # full should contain all samples
    assert len(partitions["full"]) == 10

    # smoke should be subset of dev + final_test (up to 16 samples from screen_end onwards)
    smoke_ids = {s.id for s in partitions["smoke"]}
    dev_final_ids = {s.id for s in partitions["dev"]} | {s.id for s in partitions["final_test"]}
    assert smoke_ids.issubset(dev_final_ids), "Smoke should be subset of dev+final_test"


def test_insufficient_unique_prompts_rejected():
    """Insufficient unique prompts should raise BenchmarkError without clamping.

    Under original implementation, 5 unique (prompt, target) pairs would pass.
    Under fixed implementation, only 3 unique prompts -> should be rejected.
    """
    records = [
        {"id": "0", "question": "Prompt A", "answer": "Target 1"},
        {"id": "1", "question": "Prompt A", "answer": "Target 2"},  # Same prompt
        {"id": "2", "question": "Prompt A", "answer": "Target 3"},  # Same prompt
        {"id": "3", "question": "Prompt B", "answer": "Target 1"},
        {"id": "4", "question": "Prompt B", "answer": "Target 2"},  # Same prompt
        {"id": "5", "question": "Prompt C", "answer": "Target 1"},
    ]
    # 6 records, 5 unique (prompt, target) pairs, but only 3 unique prompts

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    with pytest.raises(BenchmarkError, match="Insufficient valid unique samples"):
        DatasetPartitioner.partition_records(
            resolved_source=resolved,
            raw_records=records,
            input_col="question",
            target_col="answer",
            task_type="generation",
            scorer="normalized_match",
            calibration_size=2,
            screening_size=1,
            dev_size=1,
            seed=42,
        )


# ---------------------------------------------------------------------------
# 2. Pagination and validation
# ---------------------------------------------------------------------------


def test_duplicate_prompts_across_pagination_windows():
    """Duplicate prompts with different targets spanning 1000-row boundary should be deduplicated.

    Identical normalized prompts with different targets placed in both windows.
    Case and whitespace variants across the boundary.
    Uses shared seen_hashes with correct start_index values.
    """
    # Window 0 (indices 0-999): Prompt A with 3 different targets, case variants
    # Window 1 (indices 1000-1999): Prompt A with 2 more targets, Prompt B with 2 targets, plus unique prompts
    records = []
    # Window 0
    records.append({"id": "0", "question": "Prompt A", "answer": "Target 0"})
    records.append({"id": "1", "question": "PROMPT A", "answer": "Target 1"})  # Case variant
    records.append({"id": "2", "question": "  Prompt A  ", "answer": "Target 2"})  # Whitespace variant
    records.append({"id": "3", "question": "Prompt B", "answer": "Target 3"})
    records.append({"id": "4", "question": "Prompt B", "answer": "Target 4"})  # Duplicate Prompt B in window 0
    for i in range(5, 1000):
        records.append({"id": str(i), "question": f"Unique W0 {i}", "answer": f"Target {i}"})
    # Window 1
    records.append({"id": "1000", "question": "Prompt A", "answer": "Target 1000"})  # Prompt A again
    records.append({"id": "1001", "question": "prompt a", "answer": "Target 1001"})  # Case variant
    records.append({"id": "1002", "question": "Prompt B", "answer": "Target 1002"})  # Prompt B again
    records.append({"id": "1003", "question": "  Prompt B  ", "answer": "Target 1003"})  # Whitespace variant
    for i in range(1004, 2000):
        records.append({"id": str(i), "question": f"Unique W1 {i}", "answer": f"Target {i}"})

    with NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        path = f.name

    try:
        resolved = DatasetSourceResolver.resolve(path)

        # Read first window
        rows0, total0, _ = DatasetSourceResolver.read_preview_records(resolved, limit=1000, offset=0)
        # Read second window
        rows1, total1, _ = DatasetSourceResolver.read_preview_records(resolved, limit=1000, offset=1000)

        # Process with shared seen_hashes
        seen_hashes = set()
        valid_0 = list(
            DatasetPartitioner._iter_valid_unique_rows(
                rows0, "question", "answer", seen_hashes=seen_hashes, start_index=0
            )
        )
        valid_1 = list(
            DatasetPartitioner._iter_valid_unique_rows(
                rows1, "question", "answer", seen_hashes=seen_hashes, start_index=1000
            )
        )

        # Total yielded records
        total_yielded = len(valid_0) + len(valid_1)
        # Should have: Prompt A (1), Prompt B (1), 995 unique from W0, 996 unique from W1 = 1993
        assert total_yielded == 1993, f"Expected 1993 yielded records, got {total_yielded}"

        # No normalized prompt should appear more than once across both windows
        all_prompts = {}
        for idx, r in valid_0 + valid_1:
            prompt = r["question"].strip().lower()
            if prompt in all_prompts:
                all_prompts[prompt].append((idx, r["answer"]))
            else:
                all_prompts[prompt] = [(idx, r["answer"])]

        for prompt, occurrences in all_prompts.items():
            assert len(occurrences) == 1, f"Prompt '{prompt}' appears {len(occurrences)} times: {occurrences}"

        # First valid target and original absolute index retained for Prompt A
        prompt_a_occurrences = all_prompts["prompt a"]
        assert len(prompt_a_occurrences) == 1
        idx, target = prompt_a_occurrences[0]
        assert idx == 0, f"Expected original index 0 for Prompt A, got {idx}"
        assert target == "Target 0", f"Expected first target 'Target 0', got '{target}'"

        # First valid target and original absolute index retained for Prompt B
        prompt_b_occurrences = all_prompts["prompt b"]
        assert len(prompt_b_occurrences) == 1
        idx, target = prompt_b_occurrences[0]
        assert idx == 3, f"Expected original index 3 for Prompt B, got {idx}"
        assert target == "Target 3", f"Expected first target 'Target 3', got '{target}'"

    finally:
        import os

        os.unlink(path)


def test_validation_continues_scanning_until_sufficient_unique_prompts():
    """Validation should read additional windows until enough unique prompts found.

    Verifies that validation actually reads the second window by spying on read_preview_records.
    """
    # Need 10 unique prompts (calibration=3, screening=2, dev=5)
    # First 1000 rows: only 5 unique prompts (rest duplicates)
    # Second window: 1000 rows with 10 unique prompts + 990 duplicates
    # Third window: more data so source not exhausted
    records = []
    for i in range(5):
        records.append({"id": str(i), "question": f"Prompt {i}", "answer": f"Target {i}"})
    for i in range(995):
        records.append({"id": str(5 + i), "question": "Duplicate", "answer": f"Target {i}"})
    for i in range(10):
        records.append({"id": str(1000 + i), "question": f"NewPrompt {i}", "answer": f"NewTarget {i}"})
    for i in range(990):
        records.append({"id": str(1010 + i), "question": "Duplicate2", "answer": f"Target {i}"})
    # Add more data so source not exhausted after second window
    for i in range(100):
        records.append({"id": str(2000 + i), "question": f"Extra {i}", "answer": f"Target {i}"})

    with NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        path = f.name

    try:
        DatasetSourceResolver.resolve(path)
        original_read = DatasetSourceResolver.read_preview_records
        call_log = []

        def spy_read(resolved, limit=50, offset=0):
            call_log.append(offset)
            return original_read(resolved, limit=limit, offset=offset)

        # Monkey-patch for this test
        import prunequest.datasets.inspector as inspector_module

        original_inspector_read = inspector_module.DatasetSourceResolver.read_preview_records
        inspector_module.DatasetSourceResolver.read_preview_records = staticmethod(spy_read)

        try:
            report = DatasetInspector.validate(path, calibration_size=3, screening_size=2, dev_size=5)
            assert report.is_valid is True
            assert report.partition_counts["calibration"] == 3
            assert report.partition_counts["screening"] == 2
            assert report.partition_counts["dev"] == 5

            # Should have read window 0 (offset=0) and window 1 (offset=1000)
            assert 0 in call_log, f"Expected offset 0 in call log: {call_log}"
            assert 1000 in call_log, f"Expected offset 1000 in call log: {call_log}"

            # Should have warning about sampled rows (read beyond initial 1000, source not exhausted)
            sampled_warnings = [w for w in report.warnings if "Sampled split counts" in w]
            assert len(sampled_warnings) > 0
        finally:
            inspector_module.DatasetSourceResolver.read_preview_records = original_inspector_read

    finally:
        import os

        os.unlink(path)


def test_exhausted_dataset_insufficient_unique_prompts_rejected():
    """Exhausted dataset with insufficient unique prompts should be rejected."""
    # Only 5 unique prompts total, need 10
    records = []
    for i in range(5):
        records.append({"id": str(i), "question": f"Prompt {i}", "answer": f"Target {i}"})
    for i in range(100):
        records.append({"id": str(5 + i), "question": "Duplicate", "answer": f"Target {i}"})

    with NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        path = f.name

    try:
        report = DatasetInspector.validate(path, calibration_size=3, screening_size=3, dev_size=4)
        assert report.is_valid is False
        assert any("Insufficient" in e or "insufficient" in e for e in report.errors)

    finally:
        import os

        os.unlink(path)


def test_original_ids_preserved_across_pagination_windows():
    """Original sample IDs should be preserved across pagination windows with nonzero start_index."""
    # Window 0: indices 0-4, Window 1: indices 5-9
    records = [
        {"id": "0", "question": "Q0", "answer": "A0"},
        {"question": "Q1", "answer": None},  # Skipped
        {"id": "2", "question": "Q2", "answer": "A2"},
        {"id": "3", "question": "Q0", "answer": "A0"},  # Duplicate
        {"id": "4", "question": "Q4", "answer": "A4"},
        {"id": "5", "question": "Q5", "answer": "A5"},
        {"question": "Q6", "answer": None},  # Skipped
        {"id": "7", "question": "Q7", "answer": "A7"},
        {"id": "8", "question": "Q5", "answer": "A5"},  # Duplicate
        {"id": "9", "question": "Q9", "answer": "A9"},
    ]

    ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    # Process as two separate windows with correct start_index
    seen_hashes = set()
    window0 = records[:5]
    window1 = records[5:]

    valid_0 = list(
        DatasetPartitioner._iter_valid_unique_rows(
            window0, "question", "answer", seen_hashes=seen_hashes, start_index=0
        )
    )
    valid_1 = list(
        DatasetPartitioner._iter_valid_unique_rows(
            window1, "question", "answer", seen_hashes=seen_hashes, start_index=5
        )
    )

    # Collect all valid records
    all_valid = valid_0 + valid_1

    # Should have: Q0 (idx 0), Q2 (idx 2), Q4 (idx 4), Q5 (idx 5), Q7 (idx 7), Q9 (idx 9)
    # Q1, Q3, Q6, Q8 skipped (missing target or duplicate)
    expected_ids = {"0", "2", "4", "5", "7", "9"}
    actual_ids = set()
    for idx, r in all_valid:
        # The yielded record should have id from original record or source index
        actual_ids.add(r.get("id", str(idx)))

    assert actual_ids == expected_ids, f"Expected {expected_ids}, got {actual_ids}"


def test_sampled_count_warnings_accurate():
    """Sampled-count warnings should report actual inspected rows."""
    # 2000 rows: first 1000 duplicates (1 unique), then 704 unique, then more
    # Need 704 unique prompts
    records = []
    for i in range(1000):
        records.append({"id": str(i), "question": "Duplicate", "answer": f"Target {i}"})
    for i in range(704):
        records.append({"id": str(1000 + i), "question": f"Unique {i}", "answer": f"Target {i}"})
    for i in range(296):
        records.append({"id": str(1704 + i), "question": f"Extra {i}", "answer": f"Target {i}"})
    # Add more data so source is not exhausted after second window
    for i in range(100):
        records.append({"id": str(2000 + i), "question": f"More {i}", "answer": f"Target {i}"})

    with NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        path = f.name

    try:
        report = DatasetInspector.validate(path, calibration_size=128, screening_size=64, dev_size=512)
        assert report.is_valid is True

        sampled_warnings = [w for w in report.warnings if "Sampled split counts" in w]
        assert len(sampled_warnings) > 0
        # Should report 2000 inspected rows (two windows of 1000)
        assert any("2,000" in w or "2000" in w for w in sampled_warnings)

    finally:
        import os

        os.unlink(path)


# ---------------------------------------------------------------------------
# 3. Fingerprint verification
# ---------------------------------------------------------------------------


def _make_fingerprint(**overrides):
    base = {
        "source_hash": "abcdef" * 8,
        "source_path_or_id": "/data/test.jsonl",
        "total_samples": 1000,
        "partition_counts": {"calibration": 128, "screening": 64, "dev": 512, "smoke": 16, "final_test": 296},
        "partition_hashes": {
            "calibration": "cal_hash_" + "a" * 56,
            "screening": "scr_hash_" + "b" * 56,
            "dev": "dev_hash_" + "c" * 56,
            "final_test": "fin_hash_" + "d" * 56,
        },
        "seed": 42,
        "input_column": "question",
        "target_column": "answer",
        "task_type": "generation",
        "scorer": "normalized_match",
    }
    base.update(overrides)
    return DatasetFingerprint(**base)


def test_identical_fingerprints_accepted():
    fp = _make_fingerprint()
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(fp.to_dict(), fp)
    assert ok is True
    assert mismatches == []


@pytest.mark.parametrize(
    "field,value,expected_msg",
    [
        (
            "partition_hashes",
            {
                "calibration": "diff",
                "screening": "scr_hash_" + "b" * 56,
                "dev": "dev_hash_" + "c" * 56,
                "final_test": "fin_hash_" + "d" * 56,
            },
            "Partition hashes",
        ),
        (
            "partition_counts",
            {"calibration": 100, "screening": 64, "dev": 512, "smoke": 16, "final_test": 296},
            "Partition counts",
        ),
        ("task_type", "multiple_choice", "Task type"),
        ("scorer", "exact_match", "Scorer"),
    ],
)
def test_new_field_mismatch_detected(field, value, expected_msg):
    fp1 = _make_fingerprint()
    fp2 = _make_fingerprint(**{field: value})
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(fp1.to_dict(), fp2)
    assert ok is False
    assert any(expected_msg in m for m in mismatches)


@pytest.mark.parametrize(
    "field,expected_msg",
    [
        ("partition_hashes", "Partition hashes"),
        ("partition_counts", "Partition counts"),
        ("task_type", "Task type"),
        ("scorer", "Scorer"),
    ],
)
def test_missing_new_field_rejected(field, expected_msg):
    fp = _make_fingerprint()
    d = fp.to_dict()
    del d[field]
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, fp)
    assert ok is False
    assert any(expected_msg in m for m in mismatches)


@pytest.mark.parametrize(
    "field,expected_msg",
    [
        ("partition_hashes", "Partition hashes"),
        ("partition_counts", "Partition counts"),
        ("task_type", "Task type"),
        ("scorer", "Scorer"),
    ],
)
def test_none_new_field_rejected(field, expected_msg):
    fp = _make_fingerprint()
    d = fp.to_dict()
    d[field] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, fp)
    assert ok is False
    assert any(expected_msg in m for m in mismatches)


def test_multiple_simultaneous_mismatches_all_reported():
    fp1 = _make_fingerprint()
    fp2 = _make_fingerprint(
        partition_counts={"calibration": 100, "screening": 64, "dev": 512, "smoke": 16, "final_test": 296},
        task_type="multiple_choice",
        scorer="exact_match",
        partition_hashes={
            "calibration": "diff",
            "screening": "scr_hash_" + "b" * 56,
            "dev": "dev_hash_" + "c" * 56,
            "final_test": "fin_hash_" + "d" * 56,
        },
    )
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(fp1.to_dict(), fp2)
    assert ok is False
    assert len(mismatches) == 4  # All four new fields
    mismatch_types = set()
    for m in mismatches:
        if "Partition counts" in m:
            mismatch_types.add("counts")
        elif "Partition hashes" in m:
            mismatch_types.add("hashes")
        elif "Task type" in m:
            mismatch_types.add("task_type")
        elif "Scorer" in m:
            mismatch_types.add("scorer")
    assert mismatch_types == {"counts", "hashes", "task_type", "scorer"}


def test_different_insertion_order_accepted():
    """Equivalent dictionaries with different key insertion order should be accepted.

    Tests partition_hashes and partition_counts with reversed key order.
    """
    fp = _make_fingerprint()
    fp.to_dict()

    # Reverse order for partition_hashes and partition_counts
    d2 = {
        "scorer": "normalized_match",
        "task_type": "generation",
        "target_column": "answer",
        "input_column": "question",
        "seed": 42,
        "partition_hashes": {
            "final_test": fp.partition_hashes["final_test"],
            "dev": fp.partition_hashes["dev"],
            "screening": fp.partition_hashes["screening"],
            "calibration": fp.partition_hashes["calibration"],
        },
        "partition_counts": {
            "final_test": fp.partition_counts["final_test"],
            "smoke": fp.partition_counts["smoke"],
            "dev": fp.partition_counts["dev"],
            "screening": fp.partition_counts["screening"],
            "calibration": fp.partition_counts["calibration"],
        },
        "total_samples": 1000,
        "source_path_or_id": "/data/test.jsonl",
        "source_hash": "abcdef" * 8,
    }

    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d2, fp)
    assert ok is True
    assert mismatches == []


def test_source_hash_none_and_missing_behavior_preserved():
    """PR #158 fix for source_hash None/missing should remain functional."""
    fp = _make_fingerprint()

    # Missing source_hash
    d = fp.to_dict()
    del d["source_hash"]
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, fp)
    assert ok is False
    assert any("hash" in m.lower() for m in mismatches)

    # None source_hash
    d = fp.to_dict()
    d["source_hash"] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, fp)
    assert ok is False
    assert any("hash" in m.lower() for m in mismatches)

    # None vs None
    d = fp.to_dict()
    d["source_hash"] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, _make_fingerprint(source_hash=None))
    assert ok is True
    assert mismatches == []


def test_existing_fields_still_checked():
    """Existing field checks (input_column, target_column, seed) should still work."""
    fp = _make_fingerprint()

    fp2 = _make_fingerprint(input_column="different")
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(fp.to_dict(), fp2)
    assert ok is False
    assert any("Input column" in m for m in mismatches)

    fp2 = _make_fingerprint(target_column="different")
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(fp.to_dict(), fp2)
    assert ok is False
    assert any("Target column" in m for m in mismatches)

    fp2 = _make_fingerprint(seed=123)
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(fp.to_dict(), fp2)
    assert ok is False
    assert any("seed" in m.lower() for m in mismatches)


# ---------------------------------------------------------------------------
# 4. PR #158 regression preservation
# ---------------------------------------------------------------------------


def test_pr158_missing_value_normalization_preserved():
    """PR #158: missing value normalization and falsy preservation."""
    records = [
        {"question": "Q0", "answer": None},  # missing
        {"question": "Q1", "answer": float("nan")},  # missing
        {"question": "Q2", "answer": 0},  # valid falsy
        {"question": "Q3", "answer": False},  # valid falsy
        {"question": "Q4", "answer": "nan"},  # valid literal string
        {"question": "Q5", "answer": "real"},  # valid
    ]

    valid = DatasetPartitioner.count_valid_unique_samples(records, input_col="question", target_col="answer")
    # Q2 (0), Q3 (False), Q4 ("nan"), Q5 ("real") = 4 valid unique prompts
    assert valid == 4, f"Expected 4, got {valid}"


def test_pr158_exact_partition_sizes_no_clamping():
    """PR #158: exact requested partition sizes honored."""
    records = [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(1000)]

    resolved = ResolvedDatasetSource(
        source_type=DatasetSourceType.LOCAL_FILE,
        path_or_id="/tmp/test.jsonl",
        is_local=True,
        file_format="jsonl",
    )

    partitions, fp = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=records,
        input_col="question",
        target_col="answer",
        task_type="generation",
        scorer="normalized_match",
        calibration_size=128,
        screening_size=64,
        dev_size=512,
        seed=42,
    )

    assert fp.partition_counts["calibration"] == 128
    assert fp.partition_counts["screening"] == 64
    assert fp.partition_counts["dev"] == 512
    # final_test = total - calibration - screening - dev = 1000 - 128 - 64 - 512 = 296
    # smoke (16) overlaps with dev, not additional
    assert fp.partition_counts["final_test"] == 1000 - 128 - 64 - 512  # 296


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
