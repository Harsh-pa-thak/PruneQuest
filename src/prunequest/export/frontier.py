"""
Inspect and export a chosen checkpoint from a run's Pareto frontier (#81).
"""

import json
import os
import shutil
import sqlite3
from typing import Any, Callable, Dict, List, Optional

from prunequest.export.validation import CheckpointValidator


class FrontierManager:
    """Lists Pareto frontier checkpoints with availability checks and exports a selected one."""

    @staticmethod
    def _resolve_checkpoint_path(run_dir: str, raw_path: str) -> str:
        if not raw_path:
            return ""
        if os.path.exists(raw_path):
            return raw_path
        alt = os.path.join(run_dir, "checkpoints", os.path.basename(raw_path))
        return alt if os.path.exists(alt) else raw_path

    @staticmethod
    def _is_artifact_available(ckpt_path: str) -> bool:
        if not ckpt_path or not os.path.isdir(ckpt_path):
            return False
        return os.path.isfile(os.path.join(ckpt_path, "config.json")) or any(
            f.endswith((".safetensors", ".bin")) for f in os.listdir(ckpt_path)
        )

    @classmethod
    def list_frontier(cls, run_dir: str) -> List[Dict[str, Any]]:
        points: List[Dict[str, Any]] = []
        for rel in ("pareto_frontier.json", os.path.join("reports", "pareto_frontier.json")):
            p = os.path.join(run_dir, rel)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, list):
                    points = raw
                    break

        if not points:
            db_path = os.path.join(run_dir, "experiments.db")
            if os.path.isfile(db_path):
                with sqlite3.connect(db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    try:
                        rows = conn.execute("SELECT * FROM pareto_frontier ORDER BY params ASC").fetchall()
                        points = [dict(r) for r in rows]
                    except Exception:
                        points = []

        enriched: List[Dict[str, Any]] = []
        for idx, pt in enumerate(points):
            ckpt = cls._resolve_checkpoint_path(run_dir, str(pt.get("checkpoint_path", "")))
            enriched.append({
                "iteration_id": pt.get("iteration_id") or f"frontier_{idx}",
                "params": pt.get("params") or pt.get("params_after") or 0,
                "param_retention_pct": pt.get("param_retention_pct", 100.0),
                "accuracy": pt.get("accuracy", 0.0),
                "accuracy_retention_pct": pt.get("accuracy_retention_pct", 100.0),
                "checkpoint_path": ckpt,
                "artifact_available": cls._is_artifact_available(ckpt),
            })
        return enriched

    @classmethod
    def export_frontier_checkpoint(
        cls,
        run_dir: str,
        iteration_id: str,
        output_dir: str,
        validate: bool = True,
        check_path: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        """
        Copies a frontier checkpoint to output_dir.

        check_path is called with the source and the destination. It returns the path to use,
        or raises ValueError if the path is not allowed.
        """
        frontier = cls.list_frontier(run_dir)
        target = next((pt for pt in frontier if pt["iteration_id"] == iteration_id), None)
        if target is None:
            raise KeyError(f"Frontier checkpoint '{iteration_id}' not found in '{run_dir}'.")

        ckpt_path = target["checkpoint_path"]
        if check_path is not None:
            ckpt_path = check_path(ckpt_path)
            output_dir = check_path(output_dir)

        if not cls._is_artifact_available(ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint artifact for '{iteration_id}' is missing on disk: '{ckpt_path}'."
            )

        if validate:
            ok, msg = CheckpointValidator.validate(ckpt_path)
            if not ok:
                raise RuntimeError(f"Selected frontier checkpoint failed validation: {msg}")

        os.makedirs(output_dir, exist_ok=True)
        for name in os.listdir(ckpt_path):
            src = os.path.join(ckpt_path, name)
            if os.path.isfile(src):
                if check_path is not None:
                    src = check_path(src)
                dst = os.path.join(output_dir, name)
                shutil.copy2(src, dst)

        return {
            "status": "exported",
            "iteration_id": iteration_id,
            "source_checkpoint": ckpt_path,
            "output_dir": output_dir,
            "validated": validate,
        }
