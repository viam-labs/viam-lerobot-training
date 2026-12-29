"""Timed subtask and motion labels, plus task paraphrases, matched to a converted dataset's frames.

The labels package holds two parquet files. A label holds until the next one of its kind,
so a missing or misplaced span silently trains on the wrong text: every mismatch stops the job here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger("lerobot-training")
SPANS_FILE, PARAPHRASES_FILE = "sequence_annotations.parquet", "task_paraphrases.parquet"
COMMAND_TASKS_FILE = "command_tasks.json"
MAX_GAP_S = 0.5
KINDS = ("subtask", "motion")
# Times are compared in whole microseconds, the labels' resolution: float epoch seconds are too coarse for equality.
MAX_GAP_US = round(MAX_GAP_S * 1e6)
MAX_OVERLAP_US = 1000


@dataclass(frozen=True)
class Row:
    kind: str
    frame: int  # within the episode
    text: str
    end: int | None = field(default=None, compare=False)  # join(): the first frame at or past the span's end_time


def _blank(text) -> bool:
    return not (isinstance(text, str) and text.strip())


def _find(pkg_dir: Path, name: str) -> Path | None:
    hits = sorted(pkg_dir.rglob(name))
    if len(hits) > 1:
        raise SystemExit(f"labels package: more than one {name}: {', '.join(map(str, hits))}")
    return hits[0] if hits else None


def _read(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SystemExit(f"labels package: {path.name} lacks column(s) {', '.join(missing)}")
    return df


def load_package(pkg_dir: Path) -> tuple[pd.DataFrame, dict[str, list[str]] | None]:
    """(spans, paraphrases per task, or None without a paraphrase file)."""
    path = _find(pkg_dir, SPANS_FILE)
    if path is None:
        raise SystemExit(f"labels package: no {SPANS_FILE}")
    spans = _read(path, ("episode", "kind", "text", "start_time", "end_time", "camera"))
    for col in ("start_time", "end_time"):
        # A naive time could be local time, which would shift every label.
        if not isinstance(spans[col].dtype, pd.DatetimeTZDtype):
            raise SystemExit(f"labels package: {col} must be a UTC timestamp, not {spans[col].dtype}")
    # join groups by episode, which would drop these without a word.
    unnamed = int(spans["episode"].isna().sum())
    if unnamed:
        raise SystemExit(f"labels package: {unnamed} row(s) have no episode")

    path = _find(pkg_dir, PARAPHRASES_FILE)
    if path is None:
        return spans, None
    paraphrases: dict[str, list[str]] = {}
    for task, text in _read(path, ("task", "text"))[["task", "text"]].itertuples(index=False):
        if _blank(task) or _blank(text):
            raise SystemExit(f"labels package: blank paraphrase {text!r} for task {task!r}")
        paraphrases.setdefault(task, []).append(text)
    return spans, paraphrases


def load_command_tasks(pkg_dir: Path) -> set[str]:
    """The placeholder tasks of command-only episodes; none without the file."""
    path = _find(pkg_dir, COMMAND_TASKS_FILE)
    if path is None:
        return set()
    try:
        tasks = json.loads(path.read_text())
    except ValueError as exc:
        raise SystemExit(f"labels package: {path.name} is not JSON: {exc}") from exc
    if not isinstance(tasks, list) or any(_blank(t) for t in tasks):
        raise SystemExit(f"labels package: {path.name} must be a list of task strings")
    return set(tasks)


def _us(times: pd.Series) -> np.ndarray:
    return times.dt.as_unit("us").astype("int64").to_numpy()


def _rows(kind: str, spans: pd.DataFrame, ticks: np.ndarray, where: str) -> list[Row]:
    """Check one episode's spans of one kind and snap each to the first frame at or after its start."""
    spans = spans.sort_values("start_time", kind="stable")
    start, end = _us(spans["start_time"]), _us(spans["end_time"])
    if (start[1:] < np.maximum.accumulate(end)[:-1] - MAX_OVERLAP_US).any():
        raise SystemExit(f"{where}: {kind} spans overlap")
    frames = np.searchsorted(ticks, start)
    if (frames == len(ticks)).any():
        raise SystemExit(f"{where}: a {kind} span starts after the last frame")
    if len(np.unique(frames)) < len(frames):
        raise SystemExit(f"{where}: two {kind} spans start on the same frame")
    # Coverage looks at the nearest span, but a frame trains on the last one started, however long ago it ended.
    late = ticks[frames] - end
    worst = int(late.argmax())
    if late[worst] > MAX_GAP_US:
        raise SystemExit(f"{where}: {kind} {spans['text'].iloc[worst]!r} ended {late[worst] / 1e6:.2f}s before "
                         f"the first frame it would label (limit {MAX_GAP_S}s)")
    t = ticks[:, None]
    gap = np.maximum(np.maximum(start - t, t - end), 0).min(axis=1)
    worst = int(gap.argmax())
    if gap[worst] > MAX_GAP_US:
        raise SystemExit(f"{where}: frame {worst} is {gap[worst] / 1e6:.2f}s from any {kind} span "
                         f"(limit {MAX_GAP_S}s)")
    if kind == "subtask":
        # Every frame has a subtask: the first one also covers the frames before it.
        frames[0] = 0
    ends = np.searchsorted(ticks, end)
    return [Row(kind, int(frame), text, int(last)) for frame, text, last in zip(frames, spans["text"], ends)]


def _episode_tags(tags: Iterable[str]) -> list[str]:
    return [t for t in tags if t.startswith("episode:")]


def episode_name(sequence_id: str, tags: Iterable[str]) -> str:
    """The sequence's one `episode:` tag, which is how the labels name it."""
    names = _episode_tags(tags)
    if len(names) != 1:
        raise SystemExit(f"sequence {sequence_id}: needs exactly one episode: tag, has {names}")
    return names[0]


def _check_tags(sequences_file: Path, spans: pd.DataFrame) -> None:
    columns = ["sequence_id", "tags"]
    if not sequences_file.is_file() or not set(columns) <= set(pq.read_schema(sequences_file).names):
        return
    labelled, found, problems = set(spans["episode"]), {}, []
    for row in pq.read_table(sequences_file, columns=columns).to_pylist():
        sequence_id, names = row["sequence_id"], _episode_tags(row["tags"] or [])
        if len(names) != 1:
            problems.append(f"{sequence_id} has " + ("several episode: tags" if names else "no episode: tag"))
            continue
        found.setdefault(names[0], []).append(sequence_id)
    for name, sequences in found.items():
        if len(sequences) > 1:
            problems.append(f"{name} is on {', '.join(map(str, sequences))}")
        if name not in labelled:
            problems.append(f"no labels for {name} ({', '.join(map(str, sequences))})")
    if problems:
        logger.warning("labels: the job will stop after conversion if these sequences convert: %s",
                       "; ".join(problems))


def warn_tags(sequences_file: Path, spans: pd.DataFrame) -> None:
    """Warn before the slow conversion about sequences join() would refuse. Never stops the job: the converter
    may skip them."""
    try:
        _check_tags(sequences_file, spans)
    except Exception as exc:
        logger.warning("labels: could not check the episode tags: %s", exc)


def join(spans: pd.DataFrame, episode_frames: list[tuple[str, list[str], list[float]]]) -> dict[int, list[Row]]:
    """Label rows per episode index; `episode_frames` is ConversionSummary's, in LeRobot episode order."""
    by_episode = dict(tuple(spans.groupby("episode")))
    out, seen = {}, set()
    for index, (sequence_id, tags, times) in enumerate(episode_frames):
        name = episode_name(sequence_id, tags)
        where = f"{name} (sequence {sequence_id})"
        if name in seen:
            raise SystemExit(f"{where}: another sequence has the same episode: tag")
        seen.add(name)
        if name not in by_episode:
            raise SystemExit(f"{where}: no labels")
        mine = by_episode[name]

        for kind, text, camera, start, end in mine[["kind", "text", "camera", "start_time", "end_time"]].itertuples(
                index=False):
            if kind not in KINDS:
                raise SystemExit(f"{where}: unknown label kind {kind!r}")
            if _blank(text):
                raise SystemExit(f"{where}: empty {kind} text")
            if pd.notna(camera):
                raise SystemExit(f"{where}: {kind} labels must have no camera, got {camera!r}")
            if pd.isna(start) or pd.isna(end) or end <= start:
                raise SystemExit(f"{where}: {kind} {text!r} has a bad time range {start} to {end}")

        ticks = np.round(np.asarray(times) * 1e6).astype("int64")
        out[index] = []
        for kind in KINDS:
            of_kind = mine[mine["kind"] == kind]
            if len(of_kind):
                out[index] += _rows(kind, of_kind, ticks, where)
            elif kind == "subtask":
                raise SystemExit(f"{where}: no subtask labels")

    ignored = len(by_episode.keys() - seen)
    if ignored:
        logger.info("labels: ignored %d episode(s) that aren't in the dataset", ignored)
    return out


def wordings(paraphrases: dict[str, list[str]] | None, tasks: Iterable[str],
             command_tasks: set[str] = frozenset()) -> dict[str, list[str]]:
    """Each task's wordings, the canonical task first (LeRobot's rotation leaves it out unless listed).

    A command-only task is a placeholder: it needs no rewording, and only itself stands for it until
    model.commands puts the frame's command in its place.
    """
    out = {}
    for task in tasks:
        if task in command_tasks:
            out[task] = [task]
            continue
        if paraphrases is not None and task not in paraphrases:
            raise SystemExit(f"labels package: no paraphrases for task {task!r}; it has them for {sorted(paraphrases)}")
        out[task] = list(dict.fromkeys([task, *(paraphrases[task] if paraphrases else [])]))
        for text in out[task]:
            if text in command_tasks:
                raise SystemExit(f"labels package: the placeholder task {text!r} is also a wording of {task!r}, so "
                                 "it would reach the policy as text")
    return out
