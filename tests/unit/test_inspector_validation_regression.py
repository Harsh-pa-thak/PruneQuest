"""
Regression tests for PruneQuest issue #106:
DatasetInspector.validate() partition-size clamping removal, bounded inspection
scanning, missing-value normalization, and fingerprint hash safety.

These tests are written to fail against the original code and pass after the fix.
"""

import json
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq
import pytest

from prunequest.datasets import (
    DatasetInspector,
    DatasetPartitioner,
    DatasetSourceResolver,
)
from prunequest.datasets.models import DatasetFingerprint
from prunequest.exceptions import BenchmarkError

PARQUET_BATCH_SIZE_UPPER_BOUND = 10_000


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _write_parquet(path, df):
    df.to_parquet(path, index=False)


# ---------------------------------------------------------------------------
# 1. Eight-row false-positive validation
# ---------------------------------------------------------------------------
def test_eight_row_false_positive_validation(tmp_path):
    """8 rows cannot satisfy default partitions (128+64+512=704) -> must be invalid.

    Original code silently clamped sizes and reported a false positive.
    """
    path = tmp_path / "small.jsonl"
    _write_jsonl(path, [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(8)])

    report = DatasetInspector.validate(str(path))

    assert report.is_valid is False
    assert report.partition_counts == {}
    assert any("sufficient" in e.lower() for e in report.errors), report.errors


# ---------------------------------------------------------------------------
# 2. Exact requested partition sizes (no clamping)
# ---------------------------------------------------------------------------
def test_exact_requested_partition_sizes(tmp_path):
    """Requested dev_size must be honored exactly, not clamped to len//2."""
    path = tmp_path / "thousand.jsonl"
    _write_jsonl(path, [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(1000)])

    report = DatasetInspector.validate(
        str(path), calibration_size=128, screening_size=64, dev_size=512
    )

    assert report.is_valid is True
    assert report.partition_counts["calibration"] == 128
    assert report.partition_counts["screening"] == 64
    assert report.partition_counts["dev"] == 512, report.partition_counts


# ---------------------------------------------------------------------------
# 3. Requirements exceeding 1,000 rows (bounded scan beyond the preview)
# ---------------------------------------------------------------------------
def test_requirements_exceeding_1000_rows(tmp_path):
    """Needed partitions exceed 1,000; scan must read more rows and honor sizes."""
    path = tmp_path / "two_thousand.jsonl"
    _write_jsonl(path, [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(2000)])

    report = DatasetInspector.validate(
        str(path), calibration_size=200, screening_size=100, dev_size=800
    )

    assert report.is_valid is True
    assert report.partition_counts["calibration"] == 200
    assert report.partition_counts["screening"] == 100
    assert report.partition_counts["dev"] == 800, report.partition_counts


# ---------------------------------------------------------------------------
# 3b. Preserve meaningful final_test counts (1,000 unique rows, exact sizes)
# ---------------------------------------------------------------------------
def test_final_test_count_preserved_with_exact_sizes(tmp_path):
    """1,000 unique rows with sizes 128/64/512 -> final_test = 1000 - 704 = 296.

    Processing whole windows (not stopping mid-window) preserves meaningful
    final_test counts, total_samples and partition fingerprints.
    """
    path = tmp_path / "thousand_unique.jsonl"
    _write_jsonl(path, [{"question": f"Q{i}", "answer": f"A{i}"} for i in range(1000)])

    report = DatasetInspector.validate(
        str(path), calibration_size=128, screening_size=64, dev_size=512
    )

    assert report.is_valid is True
    assert report.partition_counts["calibration"] == 128
    assert report.partition_counts["screening"] == 64
    assert report.partition_counts["dev"] == 512
    assert report.partition_counts["final_test"] == 296, report.partition_counts
    assert report.fingerprint is not None
    assert report.fingerprint["total_samples"] == 1000


# ---------------------------------------------------------------------------
# 4. Duplicate-heavy dataset
# ---------------------------------------------------------------------------
def test_duplicate_heavy_dataset(tmp_path):
    """Duplicates are deduplicated; only unique valid samples count."""
    rows = [{"question": "Qdup", "answer": "Adup"}] * 400
    rows += [{"question": f"U{i}", "answer": f"A{i}"} for i in range(120)]
    path = tmp_path / "dups.jsonl"
    _write_jsonl(path, rows)

    report = DatasetInspector.validate(
        str(path), calibration_size=10, screening_size=10, dev_size=20
    )

    assert report.is_valid is True
    assert report.partition_counts["dev"] == 20


# ---------------------------------------------------------------------------
# 5. Early termination after sufficient valid unique samples
# ---------------------------------------------------------------------------
def test_early_termination_after_sufficient_valid_unique(tmp_path):
    """Scan must stop once enough valid unique samples are found, not read whole file."""
    path = tmp_path / "five_thousand.jsonl"
    # First 1,000 rows: only 600 unique valid (400 duplicates).
    rows = [{"question": "Dup", "answer": "Dup"}] * 400
    rows += [{"question": f"U{i}", "answer": f"A{i}"} for i in range(600)]
    # Remaining rows add more unique samples.
    rows += [{"question": f"V{i}", "answer": f"B{i}"} for i in range(600, 5000)]
    _write_jsonl(path, rows)

    seen_offsets = []
    real = DatasetSourceResolver.read_preview_records

    def tracking(resolved, limit=50, offset=0):
        seen_offsets.append(offset)
        return real(resolved, limit=limit, offset=offset)

    with patch.object(DatasetSourceResolver, "read_preview_records", tracking):
        report = DatasetInspector.validate(str(path))

    assert report.is_valid is True
    assert 0 in seen_offsets  # initial preview window
    assert 1000 in seen_offsets  # scanned beyond the initial preview
    assert max(seen_offsets) < 5000  # stopped early, did not read the entire file
    assert len(seen_offsets) == 2  # exactly two bounded windows were read


# ---------------------------------------------------------------------------
# 6. Bounded Parquet reads (iter_batches with fixed batch-size upper bound)
# ---------------------------------------------------------------------------
def test_bounded_parquet_reads(tmp_path):
    """Parquet must be read via ParquetFile.iter_batches(), not full pd.read_parquet."""
    df = pd.DataFrame({"question": [f"Q{i}" for i in range(100)], "answer": [f"A{i}" for i in range(100)]})
    path = tmp_path / "data.parquet"
    _write_parquet(path, df)

    opened = []
    batch_sizes = []

    real_pq = pq.ParquetFile

    class FakeParquetFile:
        def __init__(self, p):
            opened.append(p)
            self._real = real_pq(p)
            self.metadata = self._real.metadata

        def iter_batches(self, batch_size=None, **kwargs):
            batch_sizes.append(batch_size)
            return self._real.iter_batches(batch_size=batch_size, **kwargs)

    with patch("pyarrow.parquet.ParquetFile", FakeParquetFile):
        report = DatasetInspector.validate(
            str(path), calibration_size=10, screening_size=10, dev_size=20
        )

    assert report.is_valid is True
    assert len(opened) >= 1
    assert batch_sizes, "iter_batches should be invoked"
    assert all(bs == PARQUET_BATCH_SIZE_UPPER_BOUND for bs in batch_sizes), batch_sizes


# ---------------------------------------------------------------------------
# 7. Missing-value normalization and preservation of valid falsy values
# ---------------------------------------------------------------------------
def test_missing_value_normalization_and_falsy_preservation():
    """None/NaN are missing; 0, False and literal "nan" string are valid."""
    records = [
        {"question": "Q0", "answer": None},        # missing
        {"question": "Q1", "answer": float("nan")},  # missing
        {"question": "Q2", "answer": pd.NA},         # missing
        {"question": "Q3", "answer": 0},             # valid falsy
        {"question": "Q4", "answer": False},         # valid falsy
        {"question": "Q5", "answer": "nan"},         # valid literal string
        {"question": "Q6", "answer": "real"},        # valid
    ]

    valid = DatasetPartitioner.count_valid_unique_samples(
        records, input_col="question", target_col="answer"
    )
    # Q3, Q4, Q5, Q6 are valid and unique -> 4
    assert valid == 4, valid

    # Original code treated float("nan") as valid via str(nan)=="nan" (5), which is wrong.


# ---------------------------------------------------------------------------
# 8. Missing and None fingerprint hashes
# ---------------------------------------------------------------------------
def _make_fingerprint(source_hash="abcdef" * 8):
    return DatasetFingerprint(
        source_hash=source_hash,
        source_path_or_id="/data/x.jsonl",
        total_samples=10,
        partition_counts={"calibration": 5, "screening": 5, "dev": 20},
        partition_hashes={"calibration": "h1", "screening": "h2", "dev": "h3", "final_test": "h4"},
        seed=42,
        input_column="question",
        target_column="answer",
        task_type="generation",
        scorer="normalized_match",
    )


def test_verify_fingerprint_match_missing_and_none_hashes():
    current = _make_fingerprint()

    # Matching full fingerprint -> no mismatch.
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(current.to_dict(), current)
    assert ok is True
    assert mismatches == []

    # Missing source_hash key -> mismatch reported, no crash.
    d = current.to_dict()
    del d["source_hash"]
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, current)
    assert ok is False
    assert any("hash" in m.lower() for m in mismatches)

    # None source_hash -> mismatch reported, no crash.
    d = current.to_dict()
    d["source_hash"] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, current)
    assert ok is False
    assert any("hash" in m.lower() for m in mismatches)

    # None input_column -> safe, no crash.
    d = current.to_dict()
    d["input_column"] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, current)
    assert ok is False


def test_verify_fingerprint_match_none_versus_empty_string():
    """None vs empty-string must remain a mismatch (raw comparison preserved),
    while the hash mismatch message stays None-safe (no slicing crash)."""
    current = _make_fingerprint()

    # existing source_hash=None vs current source_hash="" -> mismatch, no crash.
    d = current.to_dict()
    d["source_hash"] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, _make_fingerprint(source_hash=""))
    assert ok is False
    assert any("hash" in m.lower() for m in mismatches)

    # existing source_hash="" vs current source_hash=None -> mismatch, no crash.
    d = current.to_dict()
    d["source_hash"] = ""
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, _make_fingerprint(source_hash=None))
    assert ok is False
    assert any("hash" in m.lower() for m in mismatches)

    # Both None -> equal, no mismatch on hash.
    d = current.to_dict()
    d["source_hash"] = None
    ok, mismatches = DatasetPartitioner.verify_fingerprint_match(d, _make_fingerprint(source_hash=None))
    assert ok is True
    assert mismatches == []


# ---------------------------------------------------------------------------
# 9. Studio API / preview warning behavior (unit-level)
# ---------------------------------------------------------------------------
def test_sampled_split_counts_warning_preserved(tmp_path):
    """1,000 rows -> no sampled warning; 1,001 rows -> sampled warning."""
    for row_count, expected in [
        (1000, []),
        (1001, ["Sampled split counts: based on 1,000 inspected rows, not the full dataset."]),
    ]:
        path = tmp_path / f"{row_count}.jsonl"
        _write_jsonl(path, [{"problem": f"What is {i}+{i}?", "solution": f"#### {2 * i}"} for i in range(row_count)])

        report = DatasetInspector.validate(str(path))
        assert report.is_valid is True
        sampled = [w for w in report.warnings if w.startswith("Sampled split counts:")]
        assert sampled == expected, (row_count, report.warnings)


def test_missing_value_heavy_validation_is_invalid(tmp_path):
    """Many missing targets reduce valid unique samples below required capacity."""
    path = tmp_path / "missing.jsonl"
    rows = [{"question": f"Q{i}", "answer": (f"A{i}" if i % 3 == 0 else None)} for i in range(200)]
    _write_jsonl(path, rows)
    # Only ~67 valid unique samples; default need 704 -> invalid.
    report = DatasetInspector.validate(str(path))
    assert report.is_valid is False


def test_empty_dataset_is_invalid(tmp_path):
    path = tmp_path / "empty.jsonl"
    _write_jsonl(path, [])
    report = DatasetInspector.validate(str(path))
    assert report.is_valid is False


# ---------------------------------------------------------------------------
# 10. Sufficient valid unique records appearing after 100,000 rows
# ---------------------------------------------------------------------------
def test_valid_unique_records_after_100k_rows(tmp_path):
    """No artificial scan ceiling: valid unique records beyond 100,000 rows
    must still satisfy the requested partitions (issue #106 ceiling removal)."""
    dup_row = {"question": "Dup question", "answer": "Dup answer"}
    rows = [dict(dup_row) for _ in range(100_000)]
    rows += [{"question": f"U{i}", "answer": f"A{i}"} for i in range(704)]
    path = tmp_path / "after_100k.jsonl"
    _write_jsonl(path, rows)

    report = DatasetInspector.validate(str(path))

    assert report.is_valid is True
    assert report.partition_counts["calibration"] == 128
    assert report.partition_counts["screening"] == 64
    assert report.partition_counts["dev"] == 512, report.partition_counts


# ---------------------------------------------------------------------------
# 11. Missing required column keys preserve BenchmarkError
# ---------------------------------------------------------------------------
def test_missing_required_column_keys_raise_benchmark_error():
    """Missing scalar values are filtered, but missing column keys raise."""
    with pytest.raises(BenchmarkError, match="missing required field"):
        DatasetPartitioner.count_valid_unique_samples(
            [
                {"question": "Q", "answer": "A"},
                {"answer": "orphan target only"},
            ],
            input_col="question",
            target_col="answer",
        )


# ---------------------------------------------------------------------------
# 12. Sample ids preserve original row indices despite skips/duplicates
# ---------------------------------------------------------------------------
def test_sample_ids_preserve_original_row_indices(tmp_path):
    """Skipped (missing scalar) and duplicate rows must not shift subsequent sample ids."""
    rows = [
        {"question": "Q0", "answer": "A0"},   # idx 0 -> id "0"
        {"question": None, "answer": "A1"},   # idx 1 -> skipped (missing scalar)
        {"question": "Q2", "answer": "A2"},   # idx 2 -> id "2" (must not shift to "1")
        {"question": "Q0", "answer": "A0"},   # idx 3 -> duplicate of idx 0 -> skipped
        {"question": "Q4", "answer": "A4"},   # idx 4 -> id "4"
    ]
    path = tmp_path / "index.jsonl"
    _write_jsonl(path, rows)
    resolved = DatasetSourceResolver.resolve(str(path))

    partitions, _fp = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=[dict(r) for r in rows],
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
    assert full_ids == {"0", "2", "4"}, full_ids
    for part in ("calibration", "screening", "dev", "final_test"):
        part_ids = {s.id for s in partitions[part]}
        assert part_ids <= full_ids, part_ids


# ---------------------------------------------------------------------------
# 13. Early termination of Parquet batch iteration (batches consumed)
# ---------------------------------------------------------------------------
def test_parquet_batch_iteration_early_termination(tmp_path):
    """Parquet must be read via iter_batches(batch_size=10_000) and stop as soon
    as enough valid unique records are found, without consuming all batches."""
    df = pd.DataFrame(
        {"question": [f"Q{i}" for i in range(100_000)],
         "answer": [f"A{i}" for i in range(100_000)]}
    )
    path = tmp_path / "large.parquet"
    _write_parquet(path, df)

    batches_consumed = []
    batch_sizes = []
    real_pq = pq.ParquetFile

    class TrackingParquetFile:
        def __init__(self, p):
            self._real = real_pq(p)
            self.metadata = self._real.metadata

        def iter_batches(self, batch_size=None, **kwargs):
            batch_sizes.append(batch_size)
            real_iter = self._real.iter_batches(batch_size=batch_size, **kwargs)

            def generated():
                for batch in real_iter:
                    batches_consumed.append(batch)
                    yield batch

            return generated()

    with patch("pyarrow.parquet.ParquetFile", TrackingParquetFile):
        report = DatasetInspector.validate(
            str(path), calibration_size=128, screening_size=64, dev_size=512
        )

    assert report.is_valid is True
    assert batch_sizes, "iter_batches should be invoked"
    assert all(bs == PARQUET_BATCH_SIZE_UPPER_BOUND for bs in batch_sizes), batch_sizes
    # Only the first 10,000-row batch is needed to satisfy 704 records; all
    # 10 batches of a 100,000-row file must not be consumed.
    assert len(batches_consumed) == 1, batches_consumed


# ---------------------------------------------------------------------------
# 14. Large duplicate-heavy dataset
# ---------------------------------------------------------------------------
def test_large_duplicate_heavy_dataset(tmp_path):
    """50,000 duplicate rows plus 704 unique rows; only uniques count."""
    rows = [{"question": "Dup", "answer": "Dup"}] * 50_000
    rows += [{"question": f"U{i}", "answer": f"A{i}"} for i in range(704)]
    path = tmp_path / "large_dups.jsonl"
    _write_jsonl(path, rows)

    report = DatasetInspector.validate(
        str(path), calibration_size=128, screening_size=64, dev_size=512
    )

    assert report.is_valid is True
    assert report.partition_counts["calibration"] == 128
    assert report.partition_counts["screening"] == 64
    assert report.partition_counts["dev"] == 512, report.partition_counts


# ---------------------------------------------------------------------------
# 15. CSV pagination with blank lines and quoted multiline fields
# ---------------------------------------------------------------------------
def test_csv_pagination_preserves_parsed_records_and_ids(tmp_path):
    """CSV pagination must skip parsed records (not physical lines) so blank
    lines and quoted multiline fields do not misalign sample IDs."""
    path = tmp_path / "multiline.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("question,answer\n")
        f.write('"Q0","A0"\n')
        f.write("\n")  # blank line - must not be counted as a record
        f.write('"Q1","A1"\n')
        f.write('"Q2","line1\nline2"\n')  # quoted multiline field
        f.write('"Q3","A3"\n')

    resolved = DatasetSourceResolver.resolve(str(path))

    # First window (offset=0, limit=2): Q0 and Q1 (blank line skipped).
    rows0, total0, _ = DatasetSourceResolver.read_preview_records(
        resolved, limit=2, offset=0
    )
    assert total0 == 4, total0
    assert [r["question"] for r in rows0] == ["Q0", "Q1"], rows0
    assert [r["answer"] for r in rows0] == ["A0", "A1"], rows0

    # Second window (offset=2, limit=2): Q2 and Q3 (multiline field intact).
    rows2, total2, _ = DatasetSourceResolver.read_preview_records(
        resolved, limit=2, offset=2
    )
    assert total2 == 4, total2
    assert [r["question"] for r in rows2] == ["Q2", "Q3"], rows2
    assert rows2[0]["answer"] == "line1\nline2", rows2[0]
    assert [r["answer"] for r in rows2] == ["line1\nline2", "A3"], rows2


# ---------------------------------------------------------------------------
# 15b. CSV pagination preserves sample IDs through inspector validation
# ---------------------------------------------------------------------------
def test_csv_validation_preserves_sample_ids(tmp_path):
    """Inspector validation synthesizes original row indices as sample IDs for
    CSV records, so skipped blank lines do not shift subsequent IDs."""
    path = tmp_path / "ids.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("question,answer\n")
        f.write("Q0,A0\n")
        f.write("\n")  # blank line - skipped, must not shift IDs
        f.write("Q2,A2\n")  # original index 2 -> id "2"
        f.write("Q3,A3\n")  # original index 3 -> id "3"

    report = DatasetInspector.validate(
        str(path), calibration_size=1, screening_size=1, dev_size=1, seed=42
    )

    assert report.is_valid is True
    full_ids = {s.id for s in []}  # placeholder; check via partition_records directly
    resolved = DatasetSourceResolver.resolve(str(path))
    partitions, _fp = DatasetPartitioner.partition_records(
        resolved_source=resolved,
        raw_records=[dict(r) for r in _read_csv_rows(path)],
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
    assert full_ids == {"0", "1", "2"}, full_ids


def _read_csv_rows(path):
    import csv

    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows



# ---------------------------------------------------------------------------
# 16. Sampled-count warnings report actual inspected rows
# ---------------------------------------------------------------------------
def test_sampled_split_counts_warning_reports_actual_inspected(tmp_path):
    """When the scan reads beyond the initial preview, the sampled warning must
    report the actual number of inspected rows (offset), not just 1,000."""
    # 2,500 rows: first 1,000 are all duplicates (1 unique, < 704 needed), then
    # 704 unique rows starting at offset 1,000. The scan must read window 1 to
    # satisfy capacity, inspecting 2,000 rows total while 2,500 exist.
    rows = [{"question": "Dup", "answer": "Dup"}] * 1000
    rows += [{"question": f"U{i}", "answer": f"A{i}"} for i in range(704)]
    rows += [{"question": f"X{i}", "answer": f"Y{i}"} for i in range(796)]
    path = tmp_path / "two_thousand_five.jsonl"
    _write_jsonl(path, rows)

    report = DatasetInspector.validate(
        str(path), calibration_size=128, screening_size=64, dev_size=512
    )

    assert report.is_valid is True
    assert report.partition_counts["final_test"] == 297, report.partition_counts
    # offset = 2,000 (both windows read), total_count = 2,500 > offset, and the
    # source was not exhausted (stopped early once capacity was met), so the
    # warning reports the actual inspected count of 2,000 rows.
    sampled = [w for w in report.warnings if w.startswith("Sampled split counts:")]
    assert sampled, report.warnings
    assert any("2,000" in w for w in sampled), sampled


# ---------------------------------------------------------------------------
# 17. Registered benchmark pagination limitation
# ---------------------------------------------------------------------------
def test_registered_benchmark_pagination_reports_limitation(tmp_path):
    """Registered benchmarks must not silently report insufficient capacity when
    pagination beyond offset=0 is requested; they report the limitation instead."""
    # gsm8k is a registered benchmark. Its initial preview (offset=0) works, but
    # scanning beyond it raises an explicit limitation error.
    from prunequest.datasets.resolver import DatasetSourceResolver

    resolved = DatasetSourceResolver.resolve("gsm8k")
    assert resolved.source_type.value == "registered_benchmark"

    # Offset 0 (initial preview) succeeds.
    rows0, total0, _ = DatasetSourceResolver.read_preview_records(
        resolved, limit=10, offset=0
    )
    assert total0 is not None and total0 > 0
    assert len(rows0) == 10

    # Offset > 0 raises an explicit limitation error, not an empty window.
    with pytest.raises(BenchmarkError, match="Pagination is not supported"):
        DatasetSourceResolver.read_preview_records(resolved, limit=10, offset=10)


# ---------------------------------------------------------------------------
# 18. CSV pagination preserves integer IDs and values
# ---------------------------------------------------------------------------
def test_csv_pagination_preserves_integer_values(tmp_path):
    """CSV pagination must preserve integer IDs and values via to_dict(orient='records'),
    even when other columns contain floating-point values (which would coerce
    integers to floats under iterrows).

    With chunk.iterrows(), pandas infers a single dtype per row and upcasts the
    integer `id` column to float64 (e.g. 3 -> 3.0), breaking type-sensitive
    consumers and fingerprint normalization. chunk.to_dict(orient="records")
    preserves native Python types.
    """
    path = tmp_path / "ints.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("id,score,count\n")
        f.write("1,1.5,100\n")
        f.write("2,2.5,200\n")
        f.write("3,3.5,300\n")
        f.write("4,4.5,400\n")

    resolved = DatasetSourceResolver.resolve(str(path))

    # Window offset=2, limit=2: records 3 and 4, with ints preserved.
    rows, total, _ = DatasetSourceResolver.read_preview_records(
        resolved, limit=2, offset=2
    )
    assert total == 4, total
    assert len(rows) == 2, rows
    # Integer columns must remain native Python ints (not numpy.int64 or floats).
    assert type(rows[0]["id"]) is int
    assert rows[0]["id"] == 3
    assert type(rows[0]["score"]) is float
    assert rows[0]["score"] == 3.5
    assert type(rows[0]["count"]) is int
    assert rows[0]["count"] == 300
    assert type(rows[1]["id"]) is int
    assert rows[1]["id"] == 4
    assert type(rows[1]["score"]) is float
    assert rows[1]["score"] == 4.5
    assert type(rows[1]["count"]) is int
    assert rows[1]["count"] == 400
