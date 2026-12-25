"""
Opt-in baseline evaluation cache keyed by model/tokenizer revisions, dataset/split identity,
scorer, generation settings, and sample selection (#80).
"""

import hashlib
import json
import os
from typing import Any, Dict, Optional


class BaselineCache:
    """Deterministic file-backed cache for baseline benchmark evaluations."""

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(
            os.path.expanduser("~"), ".cache", "prunequest", "baselines"
        )
        os.makedirs(self.cache_dir, exist_ok=True)

    @staticmethod
    def resolve_model_revision(model_id: str, explicit_revision: Optional[str] = None) -> str:
        """
        Return explicit revision when provided, or a lightweight fingerprint for local model
        directories so modified local checkpoints do not collide in the cache.
        """
        if explicit_revision:
            return explicit_revision
        if os.path.isdir(model_id):
            hasher = hashlib.sha256()
            cfg_path = os.path.join(model_id, "config.json")
            if os.path.isfile(cfg_path):
                with open(cfg_path, "rb") as f:
                    hasher.update(f.read())
            for name in sorted(os.listdir(model_id)):
                full = os.path.join(model_id, name)
                try:
                    st = os.stat(full)
                    hasher.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
                except OSError:
                    continue
            return f"local:{hasher.hexdigest()[:16]}"
        return "main"

    @staticmethod
    def fingerprint_file_or_value(value: Optional[str]) -> Optional[str]:
        """Hash a local file if value points to one; otherwise return the normalized value."""
        if not value:
            return None
        if os.path.isfile(value):
            hasher = hashlib.sha256()
            with open(value, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)
            return f"file:{hasher.hexdigest()[:16]}"
        return str(value)

    @staticmethod
    def build_key(
        model_id: str,
        model_revision: Optional[str],
        tokenizer_id: Optional[str],
        benchmark: str,
        split: str,
        scorer: str,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        max_samples: Optional[int],
        seed: int,
        *,
        dataset_fingerprint: Optional[str] = None,
        eval_params: Optional[Dict[str, Any]] = None,
    ) -> str:
        identity: Dict[str, Any] = {
            "model_id": model_id,
            "model_revision": model_revision or "main",
            "tokenizer_id": tokenizer_id or model_id,
            "benchmark": benchmark,
            "split": split,
            "scorer": scorer,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "temperature": float(temperature),
            "max_samples": max_samples,
            "seed": int(seed),
        }
        if dataset_fingerprint is not None:
            identity["dataset_fingerprint"] = dataset_fingerprint
        if eval_params:
            identity["eval_params"] = eval_params
        raw = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        path = os.path.join(self.cache_dir, f"{key}.json")
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def set(self, key: str, payload: Dict[str, Any]) -> str:
        path = os.path.join(self.cache_dir, f"{key}.json")
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)
        return path
