"""Cook-off labels (diff-ik spec 2026-11-23 §3-4): critic values -> RA-BC progress (rabc) or RECAP task labels (recap).

Frames come from the converter's ConversionSummary.episode_frames (written order = LeRobot episode order)."""

from __future__ import annotations

import glob
import json
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("lerobot-training")
POLICY_TAG = "segment:policy"
MAX_GAP_S = 0.5


def frame_table(episode_frames) -> pd.DataFrame:
    rows = [(e, seq, POLICY_TAG in tags, t) for e, (seq, tags, ticks) in enumerate(episode_frames) for t in ticks]
    f = pd.DataFrame(rows, columns=["episode_index", "sequence_id", "policy", "tick_s"])
    f.insert(0, "index", np.arange(len(f)))
    return f


def progress(f: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """Adds p to policy frames: interpolated value; after t_stop and on the last frame, the outcome."""
    for col in ("sequence_id", "time_s", "value", "t_stop", "outcome"):
        if lab[col].isna().any():
            raise SystemExit(f"labels: column {col!r} has NaN values")
    if not lab["outcome"].isin([0, 1]).all():
        raise SystemExit("labels: outcome must be 0 or 1")
    for col in ("t_stop", "outcome"):
        if (lab.groupby("sequence_id")[col].nunique() > 1).any():
            raise SystemExit(f"labels: {col!r} differs between rows of one sequence")
    f = f.copy()
    f["p"] = np.nan
    missing = sorted(set(f.loc[f.policy, "sequence_id"]) - set(lab["sequence_id"]))
    if missing:
        raise SystemExit(f"policy segments without labels (must never default to positive): {missing[:5]}")
    for seq, g in lab.sort_values("time_s").groupby("sequence_id"):
        rows = f.index[f.sequence_id == seq]
        if not len(rows):
            continue
        t = f.loc[rows, "tick_s"].to_numpy()
        ts, vs = g["time_s"].to_numpy(), g["value"].to_numpy()
        t_stop, outcome = float(g["t_stop"].iloc[0]), float(g["outcome"].iloc[0])
        live = t <= t_stop
        near = np.min(np.abs(t[live, None] - ts[None, :]), axis=1) if live.any() else np.array([])
        if (near > MAX_GAP_S).any():
            raise SystemExit(f"sequence {seq}: a frame is more than {MAX_GAP_S} s from any critic sample")
        p = np.where(live, np.interp(t, ts, vs), outcome)
        p[-1] = outcome
        f.loc[rows, "p"] = p
    return f


def deltas(f: pd.DataFrame, chunk: int) -> pd.DataFrame:
    """delta = p[min(t+chunk, last)] - p[t] within each episode: RA-BC's definition (rabc.py)."""
    f = f.copy()
    f["delta"] = np.nan
    for _, g in f[f.policy].groupby("episode_index"):
        p = g["p"].to_numpy()
        fut = np.minimum(np.arange(len(p)) + chunk, len(p) - 1)
        f.loc[g.index, "delta"] = p[fut] - p
    return f


def epsilon(f: pd.DataFrame) -> float:
    return float(np.percentile(f.loc[f.policy, "delta"], 60))


def write_rabc(f: pd.DataFrame, out_dir, chunk: int, eps: float):
    """LeRobot RA-BC progress parquet; demo/correction frames ramp frame_index/chunk so their chunks weigh 1."""
    f = f.copy()
    fi = f.groupby("episode_index").cumcount()
    f.loc[~f.policy, "p"] = (fi[~f.policy] / chunk).astype(float)
    ramp = f[~f.policy]
    last = ramp.groupby("episode_index")["index"].transform("max")
    ramp_delta = (np.minimum(ramp["index"] + chunk, last) - ramp["index"]) / chunk
    stats = {"ramp_frames_below_full_weight": float((ramp_delta <= eps).mean()), "epsilon": eps,
             "policy_positive_share": float((f.loc[f.policy, "delta"] > eps).mean())}
    path = out_dir / "rabc_progress.parquet"
    f[["index", "episode_index"]].assign(progress_sparse=f["p"].astype(float)).to_parquet(path, index=False)
    flags = ["--sample_weighting.type=rabc", f"--sample_weighting.progress_path={path}",
             f"--sample_weighting.kappa={eps}"]
    return path, flags, stats
