"""Structured training metrics: ViamLogger in the training process, file conversion in the parent."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path

logger = logging.getLogger("lerobot-training")

METRICS_FILE = "model_metrics.json"  # Viam reads it from the output dir and charts each key
# Key names verified against MetricsTracker.to_dict() / lerobot_train.py train_metrics at 02655292c.
CHARTED = ("loss", "eval_loss", "grad_norm", "lr", "epochs", "samples_per_s")


def _num(v) -> int | float | None:
    """Python number for ints/floats and numpy/torch scalars; None for anything else (incl. bool)."""
    if hasattr(v, "item"):
        try:
            v = v.item()
        except (ValueError, RuntimeError):  # non-scalar array/tensor
            return None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class ViamLogger:
    """Stands in for lerobot's TrackioLogger (lerobot_train.py:568): same methods, no network.

    lerobot builds it on the main process only, so no rank check is needed here.
    """

    def __init__(self, cfg) -> None:
        self.path = Path(os.environ["VIAM_METRICS_PATH"])

    def log_dict(self, d: dict, step: int | None = None, mode: str = "train", **_) -> None:
        nums = {k: n for k, v in d.items() if (n := _num(v)) is not None}
        row = {"step": step, "mode": mode, **nums}
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        logger.info("%s step %s: %s", mode, step, " ".join(f"{k}={v:.4g}" for k, v in nums.items()))

    def log_policy(self, *_, **__) -> None:
        pass

    def log_video(self, *_, **__) -> None:
        pass

    def finish(self) -> None:
        pass


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # blank line or last line truncated by a kill
            continue
    return rows


def model_metrics(rows: list[dict]) -> dict[str, list[float]]:
    """Viam drops values that aren't lists, and its JSON parse fails on NaN."""
    out: dict[str, list[float]] = {}
    for row in rows:
        for key in CHARTED:
            v = _num(row.get(key))
            if v is not None and math.isfinite(v):
                out.setdefault(key, []).append(float(v))
    return out


def _finite(rows: list[dict], mode: str, key: str) -> list[float]:
    vals = (_num(r.get(key)) for r in rows if r["mode"] == mode)
    return [v for v in vals if v is not None and math.isfinite(v)]


def summarize(rows: list[dict]) -> dict:
    """NaN losses are ignored so train_metadata.json stays valid JSON."""
    train = _finite(rows, "train", "loss")
    evals = _finite(rows, "eval", "eval_loss")
    epochs = [r["epochs"] for r in rows if r["mode"] == "train" and "epochs" in r]
    s = {"steps": max(((r["step"] or 0) for r in rows), default=0),
         "epochs": epochs[-1] if epochs else None,
         "final_loss": train[-1] if train else None,
         "best_loss": min(train, default=None)}
    if any(r["mode"] == "eval" and "eval_loss" in r for r in rows):
        s |= {"final_eval_loss": evals[-1] if evals else None, "best_eval_loss": min(evals, default=None)}
    return s
