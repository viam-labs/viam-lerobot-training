"""The frame's current command (its `subtask` label) as the instruction, for policies that read a plain `task`.

A fraction of frames train on the command instead of the full task, and every frame of a command-only
episode does: its task is a placeholder, listed in the labels package's command_tasks.json. Steps past the
command's end are marked in `action_is_pad`: the next command's motion says nothing about this one.
model.command_loss keeps them out of training.
"""

import hashlib
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from model.labels import Row, episode_name

logger = logging.getLogger("lerobot-training")
ENV = "VIAM_COMMANDS"  # path to the table save() writes
MIN_FRAMES = 500  # a command seen on fewer frames than this isn't learned


def episode_tasks(dataset_root: Path, episode_frames: list[tuple[str, list[str], list[float]]]) -> list[str]:
    """Each episode's task in LeRobot episode order, from the converted dataset's own metadata.

    The table is placed by dataset index, so the dataset must hold exactly the frames the labels were joined on.
    """
    episodes = {}
    for path in sorted((dataset_root / "meta" / "episodes").glob("*/*.parquet")):
        for row in pq.read_table(path, columns=["episode_index", "tasks", "length"]).to_pylist():
            episodes[row["episode_index"]] = row
    if len(episodes) != len(episode_frames):
        raise SystemExit(f"labels: the dataset has {len(episodes)} episodes, but the converter recorded "
                         f"{len(episode_frames)}")
    tasks = []
    for index, (sequence_id, tags, ticks) in enumerate(episode_frames):
        name = f"{episode_name(sequence_id, tags)} (episode {index})"
        if episodes[index]["length"] != len(ticks):
            raise SystemExit(f"{name}: the dataset has {episodes[index]['length']} frames, but the labels were "
                             f"joined on {len(ticks)}")
        if len(episodes[index]["tasks"]) != 1:
            raise SystemExit(f"{name}: needs exactly one task, has {episodes[index]['tasks']}")
        tasks.append(episodes[index]["tasks"][0])
    return tasks


def table(rows: dict[int, list[Row]], episode_frames: list[tuple[str, list[str], list[float]]],
          command_tasks: set[str], episode_tasks: list[str], reworded: set[str] = frozenset()) -> dict:
    """Per dataset index: `text`, the frame's command as an index into `texts`; `left`, the frames to that
    command's end, itself included; `only`, whether the episode is command-only. `rows` is what join() made.

    A command ends at its span's end_time, or where the next one starts if that is sooner. Frames between the
    two keep the command, as LeRobot's labels do, with `left` 1: only the current step counts.

    A package may serve a subset of its episodes, so a placeholder of no episode only warns, as long as every
    other task has a rewording (`reworded`). A task without one may be that placeholder, misspelt: stop.
    """
    unknown = sorted(command_tasks - set(episode_tasks))
    if unknown:
        named = f"labels package: command_tasks.json names {', '.join(map(repr, unknown))}, the task of no episode"
        unaccounted = sorted(set(episode_tasks) - command_tasks - reworded)
        if unaccounted:
            raise SystemExit(f"{named}, and {', '.join(map(repr, unaccounted))} has no rewording, so it may be that "
                             f"placeholder, misspelt; the dataset's tasks are {sorted(set(episode_tasks))}")
        logger.warning("%s; every other task has a rewording, so the job goes on", named)
    texts, text, left, only = {}, [], [], []
    for index, ((sequence_id, tags, ticks), task) in enumerate(zip(episode_frames, episode_tasks, strict=True)):
        spans = sorted((r for r in rows[index] if r.kind == "subtask"), key=lambda r: r.frame)
        nexts = [r.frame for r in spans[1:]] + [len(ticks)]
        for span, following in zip(spans, nexts):  # join() put the first span on frame 0
            if span.text in command_tasks:
                raise SystemExit(f"{episode_name(sequence_id, tags)} (sequence {sequence_id}): the placeholder "
                                 f"task {span.text!r} is also a subtask, so it would reach the policy as text")
            frames = following - span.frame
            end = following if span.end is None else min(span.end, following)
            text += [texts.setdefault(span.text, len(texts))] * frames
            left += [max(end - frame, 1) for frame in range(span.frame, following)]
        only += [task in command_tasks] * len(ticks)
    return {"texts": list(texts), "text": np.array(text, np.int64), "left": np.array(left, np.int64),
            "only": np.array(only, bool)}


def use(index: int, only: bool, fraction: float) -> bool:
    """Whether frame `index` trains on its command: fixed per frame, as paraphrase.pick's wording is."""
    digest = hashlib.blake2b(f"command:{index}".encode(), digest_size=8).digest()
    return only or int.from_bytes(digest, "big") < fraction * 2 ** 64


def _plain(text: str) -> str:
    """A command without its point, colour and bin, so that its forms are counted together."""
    text = re.sub(r" at \[\s*\d+\s*,\s*\d+\s*\]", "", text)
    text = re.sub(r"\b(red|green|blue)(?= block\b)", "<colour>", text)
    return re.sub(r"\b(grey|yellow)(?= bin\b)", "<bin>", text)


def trained(episode_frames: list[tuple[str, list[str], list[float]]], episode_tasks: list[str],
            eval_split: float) -> np.ndarray:
    """Per dataset index, whether LeRobot trains on the frame: make_train_eval_datasets holds out the last
    ceil(eval_split) of each task's episodes."""
    by_task = {}
    for index, task in enumerate(episode_tasks):
        by_task.setdefault(task, []).append(index)
    held_out = {i for mine in by_task.values() for i in mine[len(mine) - math.ceil(len(mine) * eval_split):]}
    return np.repeat([i not in held_out for i in range(len(episode_tasks))],
                     [len(ticks) for _, _, ticks in episode_frames])


def counts(table: dict, fraction: float, trained: np.ndarray) -> dict[str, int]:
    """Frames that train on each command; stops if one has fewer than MIN_FRAMES."""
    names = [_plain(t) for t in table["texts"]]
    seen = Counter(dict.fromkeys(names, 0))
    present = Counter()  # its training frames, on the command or not
    for index in np.flatnonzero(trained).tolist():
        name = names[table["text"][index]]
        present[name] += 1
        seen[name] += use(index, bool(table["only"][index]), fraction)
    few = sorted(name for name, n in seen.items() if n < MIN_FRAMES)
    if few:
        # A higher fraction only moves full-task frames to the command: it needs enough frames to move.
        raisable = [name for name in few if fraction < 1 and present[name] >= MIN_FRAMES]
        advice = [f"{verb} {', '.join(map(repr, which))}" for verb, which in (
            ("raise --label_command_fraction for", raisable),
            ("record more episodes with", [name for name in few if name not in raisable])) if which]
        listed = ", ".join(f"{name!r} ({seen[name]})" for name in few)
        raise SystemExit(f"labels: command(s) with fewer than {MIN_FRAMES} frames to train on: {listed}; "
                         f"{'; '.join(advice)}")
    return dict(sorted(seen.items()))


def save(path: Path, table: dict, fraction: float, policy: str) -> None:
    # model.command_loss makes pi0 and pi05 honour action_is_pad. Their full-task frames never did, so it is
    # cleared for those; smolvla already did.
    np.savez(path, fraction=fraction, clear_full_task_pad=policy != "smolvla", **table)


def install() -> None:
    """Wrap LeRobotDataset's item access when the env var is set. Call after paraphrase.install(): the command
    replaces the wording that put in."""
    path = os.environ.get(ENV)
    if not path:
        return
    with np.load(path) as saved:
        texts, fraction = saved["texts"].tolist(), float(saved["fraction"])
        clear_full_task_pad = bool(saved["clear_full_task_pad"])
        text, left, only = (saved[k].tolist() for k in ("text", "left", "only"))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def apply(item: dict) -> dict:
        index = int(item["index"])
        if use(index, only[index], fraction):
            item["task"] = texts[text[index]]
            pad = item["action_is_pad"]
            item["action_is_pad"] = pad | (torch.arange(len(pad)) >= left[index])
        elif clear_full_task_pad:
            item["action_is_pad"] = torch.zeros_like(item["action_is_pad"])
        return item

    get, get_many = LeRobotDataset.__getitem__, LeRobotDataset.__getitems__

    def __getitem__(self, idx):
        item = get(self, idx)
        # A slice comes back as a list whose items already came through here one by one.
        return apply(item) if isinstance(item, dict) else item

    # Torch's batched loading calls this instead of __getitem__.
    def __getitems__(self, indices):
        return [apply(item) for item in get_many(self, indices)]

    LeRobotDataset.__getitem__ = __getitem__
    LeRobotDataset.__getitems__ = __getitems__
