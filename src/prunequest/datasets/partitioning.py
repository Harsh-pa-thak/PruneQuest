"""
Deterministic, Disjoint Dataset Partitioning & Leakage Prevention for PruneQuest.
"""

import hashlib
import random
from typing import List, Dict, Any, Optional, Tuple
from prunequest.exceptions import BenchmarkError
from prunequest.benchmarks.base import BenchmarkSample
from prunequest.datasets.models import DatasetFingerprint, ResolvedDatasetSource


class DatasetPartitioner:
    """
    Enforces strict disjoint partitions between calibration, screening, and development evaluation.
    Protects official test splits from iterative pruning contamination.
    """

    @classmethod
    def partition_records(
        cls,
        resolved_source: ResolvedDatasetSource,
        raw_records: List[Dict[str, Any]],
        input_col: str,
        target_col: str,
        task_type: str,
        scorer: str,
        calibration_size: int = 128,
        screening_size: int = 64,
        dev_size: int = 512,
        seed: int = 42,
    ) -> Tuple[Dict[str, List[BenchmarkSample]], DatasetFingerprint]:
        """
        Partitions records into disjoint sets and computes dataset fingerprint.
        """
        # Validate required columns and filter malformed records, reusing the
        # shared normalization/deduplication semantics.
        valid_samples = list(cls._iter_valid_unique(raw_records, input_col, target_col))
        total_valid = len(valid_samples)
        needed = calibration_size + screening_size + dev_size

        if total_valid < needed:
            raise BenchmarkError(
                f"Insufficient valid unique samples in dataset ({total_valid}) for disjoint partitions. "
                f"Required: {needed} (calibration={calibration_size} + screening={screening_size} + dev={dev_size}). "
                f"Data leakage between calibration and development is strictly prevented."
            )

        # Deterministic shuffle
        rng = random.Random(seed)
        shuffled = list(valid_samples)
        rng.shuffle(shuffled)

        calib_end = calibration_size
        screen_end = calib_end + screening_size
        dev_end = screen_end + dev_size

        partitions = {
            "calibration": shuffled[:calib_end],
            "screening": shuffled[calib_end:screen_end],
            "dev": shuffled[screen_end:dev_end],
            "smoke": shuffled[screen_end : screen_end + min(len(shuffled) - screen_end, 16)],
            "final_test": shuffled[dev_end:],
            "full": shuffled,
        }

        # Compute partition ID hashes for fingerprinting
        def hash_ids(s_list: List[BenchmarkSample]) -> str:
            concat = ",".join(s.id for s in s_list)
            return hashlib.sha256(concat.encode("utf-8")).hexdigest()

        partition_hashes = {
            "calibration": hash_ids(partitions["calibration"]),
            "screening": hash_ids(partitions["screening"]),
            "dev": hash_ids(partitions["dev"]),
            "final_test": hash_ids(partitions["final_test"]),
        }

        partition_counts = {k: len(v) for k, v in partitions.items() if k != "full"}

        # Source hash
        from prunequest.datasets.resolver import DatasetSourceResolver

        source_hash = DatasetSourceResolver.compute_source_hash(resolved_source)

        fingerprint = DatasetFingerprint(
            source_hash=source_hash,
            source_path_or_id=resolved_source.path_or_id,
            total_samples=total_valid,
            partition_counts=partition_counts,
            partition_hashes=partition_hashes,
            seed=seed,
            input_column=input_col,
            target_column=target_col,
            task_type=task_type,
            scorer=scorer,
        )

        return partitions, fingerprint

    @classmethod
    def _iter_valid_unique_rows(
        cls,
        raw_records: List[Dict[str, Any]],
        input_col: str,
        target_col: str,
        seen_hashes: Optional[set] = None,
        start_index: int = 0,
    ):
        """Yield (absolute_index, valid_unique_raw_record) using prompt-level deduplication.

        Deduplication is based on the normalized input prompt only (lowercased and stripped).
        The first valid occurrence in source order is retained with its original target and sample ID.
        An invalid first occurrence (missing target) does not prevent a later valid occurrence
        from being retained.

        Missing scalars (None, NaN, pandas NA, NaT) are skipped. Valid falsy
        values such as 0, False and the literal string "nan" are preserved.
        Missing required column keys raise BenchmarkError (original behavior).
        """
        from prunequest.datasets.resolver import is_missing_scalar

        if seen_hashes is None:
            seen_hashes = set()
        for offset, r in enumerate(raw_records):
            idx = start_index + offset
            if input_col not in r or target_col not in r:
                raise BenchmarkError(
                    f"Sample at index {idx} is missing required field '{input_col}' or '{target_col}'."
                )
            val_in = r[input_col]
            val_tgt = r[target_col]
            if is_missing_scalar(val_in) or is_missing_scalar(val_tgt):
                continue
            val_in = str(val_in).strip()
            val_tgt = str(val_tgt).strip()
            if not val_in or not val_tgt:
                continue

            # Prompt-level deduplication: hash only the normalized input prompt
            prompt_hash = hashlib.md5(val_in.lower().encode("utf-8")).hexdigest()
            if prompt_hash in seen_hashes:
                continue
            seen_hashes.add(prompt_hash)

            yield idx, r

    @classmethod
    def _iter_valid_unique(
        cls,
        raw_records: List[Dict[str, Any]],
        input_col: str,
        target_col: str,
        seen_hashes: Optional[set] = None,
    ):
        """Yield valid unique BenchmarkSamples reusing partition normalization/dedup semantics.

        Missing scalars (None, NaN, pandas NA, NaT) are skipped. Valid falsy
        values such as 0, False and the literal string "nan" are preserved.
        Missing required column keys raise BenchmarkError (original behavior).
        """
        for idx, r in cls._iter_valid_unique_rows(raw_records, input_col, target_col, seen_hashes=seen_hashes):
            val_in = str(r[input_col]).strip()
            val_tgt = str(r[target_col]).strip()
            sample_id = str(r.get("id", idx))
            yield BenchmarkSample(id=sample_id, question=val_in, gold_answer=val_tgt)

    @classmethod
    def count_valid_unique_samples(cls, raw_records: List[Dict[str, Any]], input_col: str, target_col: str) -> int:
        """Count valid unique samples using the same normalization/dedup logic as partitioning."""
        return sum(1 for _ in cls._iter_valid_unique_rows(raw_records, input_col, target_col))

    @classmethod
    def verify_fingerprint_match(
        cls,
        existing_fp: Dict[str, Any],
        current_fp: DatasetFingerprint,
    ) -> Tuple[bool, List[str]]:
        """
        Verifies that an experiment being resumed uses the exact same dataset provenance.
        Safe for missing or None hashes without changing mismatch semantics.
        """
        mismatches = []
        if existing_fp.get("source_hash") != current_fp.source_hash:
            mismatches.append(
                f"Dataset content hash mismatch: original={(existing_fp.get('source_hash') or '')[:12]}..., current={(current_fp.source_hash or '')[:12]}..."
            )
        if existing_fp.get("input_column") != current_fp.input_column:
            mismatches.append(
                f"Input column mismatch: original={existing_fp.get('input_column')}, current={current_fp.input_column}"
            )
        if existing_fp.get("target_column") != current_fp.target_column:
            mismatches.append(
                f"Target column mismatch: original={existing_fp.get('target_column')}, current={current_fp.target_column}"
            )
        if existing_fp.get("seed") != current_fp.seed:
            mismatches.append(
                f"Partition random seed mismatch: original={existing_fp.get('seed')}, current={current_fp.seed}"
            )
        if existing_fp.get("partition_hashes") != current_fp.partition_hashes:
            mismatches.append("Partition hashes mismatch: split membership differs")
        if existing_fp.get("partition_counts") != current_fp.partition_counts:
            mismatches.append("Partition counts mismatch: split sizes differ")
        if existing_fp.get("task_type") != current_fp.task_type:
            mismatches.append(
                f"Task type mismatch: original={existing_fp.get('task_type')}, current={current_fp.task_type}"
            )
        if existing_fp.get("scorer") != current_fp.scorer:
            mismatches.append(f"Scorer mismatch: original={existing_fp.get('scorer')}, current={current_fp.scorer}")

        return len(mismatches) == 0, mismatches
