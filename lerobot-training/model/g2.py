"""Convert G2 sequence parquet into three aligned views and the 26-channel state."""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

logger = logging.getLogger(__name__)
VIEWS = ("head", "left_wrist", "right_wrist")
CHANNELS = [
    *[f"left_arm.joint{i+1}" for i in range(7)], "left_gripper.pos",
    *[f"right_arm.joint{i+1}" for i in range(7)], "right_gripper.pos",
    *[f"body.joint{i+1}" for i in range(5)], *[f"head.joint{i+1}" for i in range(3)],
    "base.vx", "base.wz",
]


def sensors(args):
    return [
        *((name, "JointPositions") for name in [*args.arms, "body", "head"]),
        *((name, "IsHoldingSomething") for name in args.grippers),
        ("odometry", "LinearVelocity"), ("odometry", "AngularVelocity"),
    ]


def measured(row):
    def joints(i, n):
        q = row[i]["positions"]["values"]
        if len(q) != n:
            raise ValueError(f"G2 expected {n} joints in stream {i}, got {len(q)}")
        return np.deg2rad(q)

    def grip(i):
        meta = row[i]["meta"]
        return np.clip(meta["jaw"] / meta["closed"], 0, 1)

    # The base moves forward along Viam +Y. Angular velocity is reported in degrees/s.
    return np.array([
        *joints(0, 7), grip(4), *joints(1, 7), grip(5), *joints(2, 5), *joints(3, 3),
        row[6]["linear_velocity"]["y"], np.deg2rad(row[7]["angular_velocity"]["z"]),
    ], dtype=np.float32)


def align(sequence, streams, keys, fps, task):
    """Choose nearest readings over the shared interval. Never cross episode boundaries."""
    sid = sequence["sequence_id"]
    times = []
    for key in keys:
        if not streams.get(key):
            raise ValueError(f"{sid}: missing {key}")
        streams[key].sort(key=lambda r: r[0])
        times.append(np.array([(t - sequence["start_at"]).total_seconds() for t, _ in streams[key]]))
    first = np.ceil(max(t[0] for t in times) * fps)
    last = np.floor(min(t[-1] for t in times) * fps)
    clock = np.arange(first, last + 1) / fps
    if len(clock) < 3:
        raise ValueError(f"{sid}: too little overlap")
    aligned = []
    for key, t in zip(keys, times):
        right = np.searchsorted(t, clock).clip(1, len(t) - 1)
        indices = np.where(clock - t[right-1] <= t[right] - clock, right-1, right)
        if np.max(abs(t[indices] - clock)) > .15:
            raise ValueError(f"{sid}: missing {key} reading within 150 ms")
        aligned.append([streams[key][i][1] for i in indices])
    states = np.stack([measured(row) for row in zip(*aligned[:8])])
    if not np.isfinite(states).all():
        raise ValueError(f"{sid}: non-finite state")
    tags = sequence["tags"] or []
    default = next((s.split(":", 1)[1] for s in tags if s.startswith(("cmd:", "task:"))), task)
    stages = sorted((int(ms), label) for _, ms, label in
                    (s.split(":", 2) for s in tags if s.startswith("stage_ms:")))
    for i, t in enumerate(clock[:-1]):
        label = next((label for ms, label in reversed(stages) if ms <= round(t * 1000)), default)
        if not label:
            raise ValueError(f"{sid}: missing task at {t}s")
        yield states[i], states[i + 1], label, [col[i] for col in aligned[8:]]


def image(path, size):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size))
        canvas.paste(rgb, (size-rgb.width, size-rgb.height))
        return np.asarray(canvas).copy()


def convert(args, export_dir, root, repo_id):
    try:
        from lerobot.configs.video import RGBEncoderConfig
    except ModuleNotFoundError:  # local LeRobot 0.4.4
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        encoder = {"vcodec": args.vcodec}
    else:  # training container pinned to 02655292c
        from viam_sequence_to_lerobot.streaming import BlockingDataset as LeRobotDataset
        encoder = {"rgb_encoder": RGBEncoderConfig(vcodec=args.vcodec)}

    keys = sensors(args) + [(name, "GetImages") for name in args.cameras]
    grouped = defaultdict(lambda: defaultdict(list))
    for kind in ("binary", "tabular"):
        for r in pq.read_table(export_dir / f"{kind}_data.parquet").to_pylist():
            key = (r["component_name"], r["method_name"])
            if key in keys:
                value = export_dir / r["path"] if kind == "binary" else json.loads(r["payload"])
                grouped[r["sequence_id"]][key].append((r["timestamp"], value))
    size = args.image_size or 224
    features = {k: {"dtype": "float32", "shape": (26,), "names": CHANNELS}
                for k in ("observation.state", "action")}
    views = ["observation.images." + name for name in VIEWS]
    features.update({k: {"dtype": "video", "shape": (size, size, 3),
                         "names": ["height", "width", "channels"]} for k in views})
    sequences = sorted(pq.read_table(export_dir / "sequences.parquet").to_pylist(), key=lambda x: x["start_at"])
    if not sequences:
        raise ValueError("Empty G2 sequence dataset")
    ds = LeRobotDataset.create(repo_id=repo_id, root=root, robot_type="agibot_g2", fps=args.fps,
                               features=features, streaming_encoding=True, encoder_queue_maxsize=64, encoder_threads=2, **encoder)
    tasks, count = set(), 0
    try:
        for seq in sequences:
            rows = grouped[seq["sequence_id"]]
            for state, action, task, paths in align(seq, rows, keys, args.fps, args.task):
                frame = {key: image(path, size) for key, path in zip(views, paths)}
                ds.add_frame({**frame, "observation.state": state, "action": action, "task": task})
                tasks.add(task)
                count += 1
            ds.save_episode()
    finally:
        ds.finalize()
    logger.info("G2: %d episodes, %d frames, %d tasks, 26 channels", len(sequences), count, len(tasks))
    return SimpleNamespace(episodes_written=len(sequences), frames_written=count, tasks_written=tasks, skipped=[])
