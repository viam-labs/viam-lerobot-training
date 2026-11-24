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
    if not f.policy.any():
        raise SystemExit("no policy frames to label")
    return float(np.percentile(f.loc[f.policy, "delta"], 60))


def _check_episodes(f: pd.DataFrame, d: pd.DataFrame) -> None:
    """The frame table must describe the written dataset: same episode_index at each frame index."""
    want = f.set_index("index")["episode_index"]
    if not d["index"].isin(want.index).all() or (want.loc[d["index"]].to_numpy() != d["episode_index"].to_numpy()).any():
        raise SystemExit("the frame table doesn't match the written dataset (episode_index differs)")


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
    path = out_dir.resolve() / "rabc_progress.parquet"  # absolute: LeRobot uses it relative to the trainer cwd
    f[["index", "episode_index"]].assign(progress_sparse=f["p"].astype(float)).to_parquet(path, index=False)
    flags = ["--sample_weighting.type=rabc", f"--sample_weighting.progress_path={path}",
             f"--sample_weighting.kappa={eps}"]
    return path, flags, stats


def write_recap(f: pd.DataFrame, root, eps: float, dropout: float = 0.3, seed: int = 0) -> dict:
    """Rewrite each frame's task to '<task> Advantage: positive|negative' in place; dropout keeps the plain task.
    Demo and correction frames are positive. The dropout is drawn once per frame here (the paper draws per sample)."""
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    if len(tasks) != 1:
        raise SystemExit(f"recap labels need a single-task dataset, found {len(tasks)} tasks")
    base = tasks.index[0]
    pos, neg = f"{base} Advantage: positive", f"{base} Advantage: negative"
    tasks = pd.concat([tasks, pd.DataFrame({"task_index": [1, 2]}, index=pd.Index([pos, neg], name=tasks.index.name))])
    positive = ~f["policy"] | (f["delta"] > eps)
    drop = np.random.default_rng(seed).random(len(f)) < dropout
    new_ti = np.where(drop, 0, np.where(positive, 1, 2))
    by_index = pd.Series(new_ti, index=f["index"].to_numpy())
    for path in sorted(glob.glob(str(root / "data/*/*.parquet"))):
        d = pd.read_parquet(path)
        _check_episodes(f, d)
        d["task_index"] = by_index.loc[d["index"]].to_numpy()
        d.to_parquet(path, index=False)
    names = np.array([base, pos, neg])
    ep_tasks = pd.Series(new_ti).groupby(f["episode_index"].to_numpy()).agg(lambda s: sorted(set(names[s.to_numpy()])))
    for path in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))):
        e = pd.read_parquet(path)
        e["tasks"] = [ep_tasks[i] for i in e["episode_index"]]
        e.to_parquet(path, index=False)
    tasks.to_parquet(root / "meta/tasks.parquet")
    info = json.loads((root / "meta/info.json").read_text())
    info["total_tasks"] = 3
    (root / "meta/info.json").write_text(json.dumps(info, indent=4))
    return {"epsilon": eps, "policy_positive_share": float(positive[f["policy"]].mean()) if f["policy"].any() else 0.0,
            "dropped_share": float(drop.mean())}


def apply(mode, pkg_dir, episode_frames, dataset_root, out_dir, chunk: int):
    """Join the labels to the written frames and apply the mode. Returns (extra lerobot-train flags, stats)."""
    found = next(pkg_dir.rglob("labels.parquet"), None)
    if found is None:
        raise SystemExit("labels package has no labels.parquet")
    lab = pd.read_parquet(found)
    f = deltas(progress(frame_table(episode_frames), lab), chunk)
    eps = epsilon(f)
    data = [pd.read_parquet(x, columns=["index", "episode_index"]) for x in sorted(glob.glob(str(dataset_root / "data/*/*.parquet")))]
    d = pd.concat(data)
    if len(d) != len(f):
        raise SystemExit(f"the frame table doesn't match the written dataset ({len(f)} frames vs {len(d)})")
    _check_episodes(f, d)
    if mode == "rabc":
        _, flags, stats = write_rabc(f, out_dir, chunk, eps)
    else:
        flags, stats = [], write_recap(f, dataset_root, eps)
        stats["task_changed_share"] = 1.0 - stats["dropped_share"]  # frames whose task string is no longer the plain one
    logger.info("labels %s: %s", mode, json.dumps(stats))
    return flags, stats
