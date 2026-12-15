"""Synthetic Viam sequence export (the three parquets plus jpegs), adapted from the reference's test helper."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ARM, LEADER = "follower-arm", "leader-arm"
N_JOINTS, TICKS = 6, 20  # the converter drops sequences under min_frames=10
BASE = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
ARG_FOR_FILE = {
    "sequences_file": "sequences.parquet",
    "tabular_data_file": "tabular_data.parquet",
    "binary_data_file": "binary_data.parquet",
}


def _row(table: dict, seq: str, ts: datetime, component: str, method: str, **data) -> None:
    table["sequence_id"].append(seq)
    table["timestamp"].append(ts)
    table["part_id"].append("part-1")
    table["component_name"].append(component)
    table["method_name"].append(method)
    for key, value in data.items():
        table[key].append(value)


def build_export(root: Path, cameras: list[str], *, n_sequences=2, gripper=None, leader=False,
                 absolute=False, tasks=None, sensor=None) -> Path:
    """Write an n-sequence Viam export (follower arm, 10 Hz; optional leader arm and DoCommand
    gripper, or a list of them) under root/export and return that dir. tasks: one task per sequence, default all alike.
    sensor: also a push-state-like sensor's Readings, one decision per three ticks: 6 decision frames a sequence."""
    export = root / "export"
    seqs = [f"seq-{i}" for i in range(n_sequences)]
    starts = [BASE + timedelta(minutes=i) for i in range(n_sequences)]
    tasks = tasks or ["pick the cube"] * n_sequences
    sequences = {
        "sequence_id": seqs,
        "tags": [[f"cmd:{task}"] for task in tasks],
        "start_at": starts,
        "end_at": [s + timedelta(seconds=0.1 * TICKS) for s in starts],
    }
    binary: dict = defaultdict(list)
    tabular: dict = defaultdict(list)
    rng = np.random.default_rng(0)
    arms = [(ARM, 0.0)] + ([(LEADER, 0.5)] if leader else [])
    for seq, start in zip(seqs, starts):
        for tick in range(TICKS):
            ts = start + timedelta(seconds=0.1 * tick)
            for cam in cameras:
                rel = f"binary_data/{seq}/{cam}/{tick:04d}.jpeg"
                (export / rel).parent.mkdir(parents=True, exist_ok=True)
                pixels = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(export / rel)
                _row(binary, seq, ts, cam, "GetImages", path=str(export / rel) if absolute else rel)
            for arm, offset in arms:
                payload = json.dumps({"positions": {"values": [tick + offset + j for j in range(N_JOINTS)]}})
                _row(tabular, seq, ts + timedelta(milliseconds=2), arm, "JointPositions", payload=payload)
            if sensor:  # decision d is made at tick 3d (moving) and kept through the settle at ticks 3d+1, 3d+2
                reading = {"pusher": [0.01 * ((tick + 2) // 3), 0.0], "goal": [0.2, 0.0],
                           "decision": [0.0, 0.01, float(tick // 3)], "settled": tick % 3 > 0}
                _row(tabular, seq, ts + timedelta(milliseconds=4), sensor, "Readings",
                     payload=json.dumps({"readings": reading}))
            for g in [gripper] if isinstance(gripper, str) else gripper or []:
                payload = json.dumps({"docommand_output": {"position": float(tick)}})
                _row(tabular, seq, ts + timedelta(milliseconds=3), g, "DoCommand", payload=payload)
    pq.write_table(pa.table(sequences), export / "sequences.parquet")
    pq.write_table(pa.table(dict(tabular)), export / "tabular_data.parquet")
    pq.write_table(pa.table(dict(binary)), export / "binary_data.parquet")
    return export


def local_files(export: Path) -> dict[str, Path]:
    """Files as a local `viam dataset export` lays them out: together, canonical names."""
    return {arg: export / name for arg, name in ARG_FOR_FILE.items()}


def cloud_files(export: Path) -> dict[str, Path]:
    """Files as a cloud job may pass them: separate dirs, arbitrary names."""
    files = {}
    for arg, name in ARG_FOR_FILE.items():
        dest = export.parent / arg / "data.parquet"
        dest.parent.mkdir()
        (export / name).rename(dest)
        files[arg] = dest
    return files
