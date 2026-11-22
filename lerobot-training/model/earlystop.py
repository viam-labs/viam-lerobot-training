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

    def update(self, rows: list[dict]) -> bool:
        for r in rows:
            loss = r.get("eval_loss")
            if r.get("mode") != "eval" or not isinstance(loss, (int, float)):
                continue
            self.last_step = r.get("step")
            if math.isfinite(loss) and loss < self.best_loss - self.min_delta:
                self.best_step, self.best_loss, self.stale = self.last_step, loss, 0
            else:
                self.stale += 1
        return self.patience > 0 and self.stale >= self.patience


def checkpoint_dirs(ckpts: Path) -> dict[int, Path]:
    """Step -> dir. Padding varies with the run's total steps, so parse the name."""
    return {int(d.name): d for d in ckpts.iterdir() if d.name.isdigit() and d.is_dir() and not d.is_symlink()} \
        if ckpts.is_dir() else {}


def is_complete(d: Path) -> bool:
    return (d / "pretrained_model").is_dir() and (d / "training_state").is_dir()


def prune(ckpts: Path, keep: set[int | None]) -> None:
    """Delete complete checkpoint dirs older than the one `last` points to, except those in `keep`.

    Never touches the last target or anything newer (the one being written), or incomplete dirs.
    """
    last = ckpts / "last"
    if not last.exists():  # also briefly true while lerobot re-points the link
        return
    newest = int(last.resolve().name)
    for step, d in checkpoint_dirs(ckpts).items():
        if step < newest and step not in keep and is_complete(d):
            shutil.rmtree(d, ignore_errors=True)


def stop_group(proc: subprocess.Popen, grace: float) -> None:
    """SIGTERM the child's process group (accelerate + workers), SIGKILL after `grace` seconds."""
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, None)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def watch(proc: subprocess.Popen, metrics_path: Path, ckpts: Path, es: EarlyStop, *,
          prune_old: bool = True, poll: float = 5.0, grace: float = 60.0) -> tuple[int | None, int | None]:
    """Block until `proc` exits. Returns (stop_step, best_ckpt_step).

    stop_step is set when we stopped the run; best_ckpt_step is the newest best eval step whose
    checkpoint was seen complete (the best step itself can lack one if --save_freq is not a
    multiple of --eval_steps).
    """
    seen, stop_step, best_ckpt = 0, None, None
    while True:
        done = proc.poll() is not None
        rows = read_rows(metrics_path)
        stop = es.update(rows[seen:])
        seen = len(rows)
        best_dir = checkpoint_dirs(ckpts).get(es.best_step)
        if best_dir is not None and is_complete(best_dir):
            best_ckpt = es.best_step
        if prune_old:
            prune(ckpts, {es.best_step, best_ckpt})
        if done:
            return stop_step, best_ckpt
        if stop:
            stop_step = es.last_step
            logger.info("early stop: %d evals without improvement; best eval_loss %.5g at step %s; stopping at step %s",
                        es.patience, es.best_loss, es.best_step, stop_step)
            stop_group(proc, grace)
            return stop_step, best_ckpt
        time.sleep(poll)
