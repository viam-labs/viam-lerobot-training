"""Watch a running lerobot-train: early stopping by eval loss, and pruning of old checkpoints.

At the pinned LeRobot (02655292c, lerobot_train.py) a step evaluates first, then saves, so the
checkpoint at step S holds the weights whose eval_loss is logged at step S, and its dir appears
a little after that row. `checkpoints/last` is re-pointed only after a save completes.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from model.metrics import read_rows

logger = logging.getLogger("lerobot-training")


class EarlyStop:
    """Feed it metrics rows; update() returns True once `patience` evals in a row failed to improve."""

    def __init__(self, patience: int = 0, min_delta: float = 0.0) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best_step: int | None = None
        self.best_loss = math.inf
        self.stale = 0
        self.last_step: int | None = None  # the newest eval step seen
        self.losses: dict[int, float] = {}  # finite eval losses by step

    def update(self, rows: list[dict]) -> bool:
        for r in rows:
            loss = r.get("eval_loss")
            if r.get("mode") != "eval" or not isinstance(loss, (int, float)):
                continue
            self.last_step = r.get("step")
            if math.isfinite(loss) and isinstance(self.last_step, int):
                self.losses[self.last_step] = loss
            if math.isfinite(loss) and loss < self.best_loss - self.min_delta:
                self.best_step, self.best_loss, self.stale = self.last_step, loss, 0
            else:
                self.stale += 1
        return self.patience > 0 and self.stale >= self.patience


def checkpoint_dirs(ckpts: Path) -> dict[int, Path]:
    """Step -> dir. Padding varies with the run's total steps, so parse the name."""
    if not ckpts.is_dir():
        return {}
    return {int(d.name): d for d in ckpts.iterdir() if d.name.isdigit() and d.is_dir() and not d.is_symlink()}


def is_complete(d: Path) -> bool:
    return (d / "pretrained_model").is_dir() and (d / "training_state").is_dir()


def best_saved(es: EarlyStop, ckpts: Path) -> int | None:
    """The best eval step if it has a complete checkpoint, else the lowest-loss step that does."""
    dirs = checkpoint_dirs(ckpts)
    saved = {s: l for s, l in es.losses.items() if s in dirs and is_complete(dirs[s])}
    if es.best_step in saved:
        return es.best_step
    return min(saved, key=lambda s: (saved[s], s), default=None)


def prune(ckpts: Path, keep: set[int | None]) -> None:
    """Delete complete checkpoint dirs older than the one `last` points to, except those in `keep`.

    Never touches the last target or anything newer (the one being written), or incomplete dirs.
    """
    try:  # lerobot re-points `last` by unlink then symlink; a missing link means "not now"
        newest = int(Path(os.readlink(ckpts / "last")).name)
    except (OSError, ValueError):
        return
    for step, d in checkpoint_dirs(ckpts).items():
        if step < newest and step not in keep and is_complete(d):
            shutil.rmtree(d, ignore_errors=True)


def _sweep(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def stop_group(proc: subprocess.Popen, grace: float) -> None:
    """Stop the child's process group: SIGTERM, then SIGKILL after `grace` seconds.

    SIGTERM is the real stop: torch elastic starts each DDP rank in its own session, so the group
    holds only accelerate and the elastic agent, and the agent forwards SIGTERM to the ranks. A
    SIGKILL reaches only those two and would orphan the ranks, so it is the last resort. Ends with
    one best-effort SIGKILL sweep for anything still in the group.
    """
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        _sweep(proc)
        proc.wait()
    _sweep(proc)


def watch(proc: subprocess.Popen, metrics_path: Path, ckpts: Path, es: EarlyStop, *,
          prune_old: bool = True, poll: float = 5.0, grace: float = 60.0) -> tuple[int | None, int | None]:
    """Block until `proc` exits. Returns (stop_step, saved_best_step).

    stop_step is set when we stopped the run. saved_best_step is the best eval step if its
    checkpoint is complete, else the lowest-loss step that has one (the best step can lack a save
    if --save_freq does not line up with --eval_steps), else None.
    A poll that fails is logged and skipped: a watcher bug must never take down training.
    """
    seen = 0

    def saved():
        try:
            return best_saved(es, ckpts)
        except Exception:
            logger.warning("watcher: could not scan checkpoints", exc_info=True)

    while True:
        done = proc.poll() is not None
        stop = False
        try:
            rows = read_rows(metrics_path)
            stop = es.update(rows[seen:])
            seen = len(rows)
            if prune_old:
                prune(ckpts, {es.best_step, best_saved(es, ckpts)})
        except Exception:
            logger.warning("watcher: poll failed; continuing", exc_info=True)
        if done:
            return None, saved()
        if stop:
            if es.best_step is None:
                logger.info("early stop: %d evals in a row without a finite eval_loss; stopping at step %s",
                            es.patience, es.last_step)
            else:
                logger.info("early stop: %d evals without improvement; best eval_loss %.5g at step %s; "
                            "stopping at step %s", es.patience, es.best_loss, es.best_step, es.last_step)
            stop_group(proc, grace)
            return es.last_step, saved()
        time.sleep(poll)
