"""Convert G2 sequence parquet into three aligned views and the 26-channel state."""
from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

logger = logging.getLogger(__name__)
VIEWS = ("head", "left_wrist", "right_wrist")
POSE = ("base", "DoCommand")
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
    ] + ([POSE] if args.base_target == "relative_pose" else [])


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
    poses = None
    if POSE in keys:
        # MuJoCo world mm, degrees -> forward-X, left-Y meters and CCW radians.
        raw = [r["docommand_output"]["pose"] for r in aligned[8]]
        poses = np.array([[p["y"]/1000, -p["x"]/1000, np.deg2rad(p["theta"])] for p in raw],
                         dtype=np.float32)
        if not np.isfinite(poses).all():
            raise ValueError(f"{sid}: non-finite pose")
    tags = sequence["tags"] or []
    default = next((s.split(":", 1)[1] for s in tags if s.startswith(("cmd:", "task:"))), task)
    stages = sorted((int(ms), label) for _, ms, label in
                    (s.split(":", 2) for s in tags if s.startswith("stage_ms:")))
    for i, t in enumerate(clock[:-1]):
        label = next((label for ms, label in reversed(stages) if ms <= round(t * 1000)), default)
        if not label:
            raise ValueError(f"{sid}: missing task at {t}s")
        action = states[i + 1] if poses is None else np.r_[states[i + 1, :24], poses[i + 1]]
        yield states[i], action, label, [col[i] for col in aligned[-3:]], None if poses is None else poses[i]


def relative(origin, targets):
    """Transform future world poses to the same observation frame for every step."""
    dx, dy, yaw = np.moveaxis(targets - origin, -1, 0)
    c, s = np.cos(origin[..., 2]), np.sin(origin[..., 2])
    return np.stack([dx*c + dy*s, dy*c - dx*s, np.arctan2(np.sin(yaw), np.cos(yaw))], axis=-1)


def transform_window(item):
    # LeRobot repeats the final target for padding. Its relative pose stays fixed.
    import torch
    origin = item.pop("base_origin").numpy()
    action = item["action"].clone()
    if action.ndim != 2 or action.shape[1] != 27:
        raise ValueError(f"Expected a G2 action window, got {action.shape}")
    action[:, 24:] = torch.from_numpy(relative(origin, action[:, 24:].numpy()))
    item["action"] = action


def install():
    # In the pinned LeRobot reader, get_item and batched __getitems__ both use get_items.
    from lerobot.datasets.dataset_reader import DatasetReader
    read = DatasetReader.get_items

    def get_items(self, indices):
        items = read(self, indices)
        for item in items:
            transform_window(item)
        return items

    DatasetReader.get_items = get_items


def limit_starts(sampler, count):
    """Balance training by episode. Keep the full future trajectory in the reader."""
    def limited(starts, ends, **kwargs):
        return sampler(starts, np.minimum(ends, np.asarray(starts) + count), **kwargs)
    return limited


def pose_stats(root, episodes, args):
    """Match the reader's sliding windows and LeRobot's per-task split. Ignore padding."""
    from model.policies import train_flags
    flags = dict(f.partition("=")[::2] for f in train_flags(args, dataset_root=root, output_dir="-", warn=False))
    horizon = int(flags["--policy.chunk_size"])
    split = float(flags["--dataset.eval_split"])
    if flags.get("--policy.use_relative_actions", "false").lower() != "false":
        raise ValueError("G2 already transforms base actions")
    samples = []
    for group in episodes.values():
        for poses in group[:len(group) - math.ceil(len(group)*split)]:
            for k in range(1, min(horizon + 1, len(poses))):
                samples.append(relative(poses[:-k], poses[k:])[:args.start_frames or None])
    if not samples:
        raise ValueError("No G2 training episodes left after the per-task split")
    values = np.concatenate(samples)
    path = root / "meta" / "stats.json"
    stats = json.loads(path.read_text())
    for name, vector in stats["action"].items():
        if name == "count":
            continue
        val = (np.quantile(values, int(name[1:])/100, axis=0) if name.startswith("q")
               else getattr(values, name)(axis=0))
        vector[24:] = val.tolist()
    path.write_text(json.dumps(stats))
    logger.info("G2: %d relative pose targets, horizon %d, range %s to %s",
                len(values), horizon, values.min(0), values.max(0))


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
    episodes = defaultdict(list)
    if POSE in keys:
        features["base_origin"] = {"dtype": "float32", "shape": (3,), "names": ["x", "y", "yaw"]}
        features["action"] = {"dtype": "float32", "shape": (27,),
                              "names": CHANNELS[:24] + ["base.dx", "base.dy", "base.dyaw"]}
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
            poses = []
            for state, action, task, paths, origin in align(seq, rows, keys, args.fps, args.task):
                frame = {key: image(path, size) for key, path in zip(views, paths)}
                if origin is not None:
                    if not poses:
                        poses.append(origin)
                        first_task = task
                    poses.append(action[24:])
                    frame["base_origin"] = origin
                ds.add_frame({**frame, "observation.state": state, "action": action, "task": task})
                tasks.add(task)
                count += 1
            if poses:
                episodes[first_task].append(np.stack(poses))
            ds.save_episode()
    finally:
        ds.finalize()
    if episodes:
        pose_stats(root, episodes, args)
    logger.info("G2: %d episodes, %d frames, %d tasks, %s base", len(sequences), count, len(tasks), args.base_target)
    return SimpleNamespace(episodes_written=len(sequences), frames_written=count, tasks_written=tasks, skipped=[])
