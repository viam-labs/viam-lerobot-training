"""--relative_actions: give the dataset the action statistics of what the policy then trains on.

With use_relative_actions on, lerobot-train subtracts the current state from each action but normalizes with the
dataset's `action` statistics as they are, which describe absolute positions.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger("lerobot-training")


def write_action_stats(dataset_root: Path, flags: list[str]) -> None:
    """Replace `action` in meta/stats.json with the statistics of the offsets, for the exclusion and the chunk size
    lerobot-train gets in `flags`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.compute_stats import compute_relative_action_stats
    from lerobot.datasets.io_utils import load_info, load_stats, write_stats
    from lerobot.policies import factory  # noqa: F401 - registers the policy configs
    from lerobot.processor import RelativeActionsProcessorStep
    from lerobot.utils.constants import ACTION, OBS_STATE

    flag = dict(f.partition("=")[::2] for f in flags)
    exclude = json.loads(flag["--policy.relative_exclude_joints"])
    chunk = int(flag.get("--policy.chunk_size")
                or PreTrainedConfig.get_choice_class(flag["--policy.type"]).chunk_size)
    features = load_info(dataset_root).features

    # LeRobot excludes by substring, ignoring case, so make sure that catches the grippers and nothing else.
    names = features[ACTION]["names"]
    mask = RelativeActionsProcessorStep(exclude_joints=exclude, action_names=names)._build_mask(len(names))
    absolute = [name for name, relative in zip(names, mask) if not relative]
    if sorted(absolute) != sorted(exclude):
        raise SystemExit(f"--relative_actions: the grippers {exclude} should be the only absolute action channels, "
                         f"but LeRobot would keep {absolute} absolute: rename the gripper component")

    # Not LeRobot's recompute_stats, which also recomputes every other feature's statistics.
    columns = [ACTION, OBS_STATE, "episode_index"]
    data = pa.concat_tables(pq.read_table(path, columns=columns)
                            for path in sorted((dataset_root / "data").glob("*/*.parquet")))
    try:
        action = compute_relative_action_stats({c: data[c].to_pylist() for c in columns}, features, chunk, exclude)
    except RuntimeError as exc:  # no episode holds a whole chunk
        raise SystemExit(f"--relative_actions: every episode is shorter than the chunk size of {chunk}") from exc
    write_stats({**load_stats(dataset_root), ACTION: action}, dataset_root)
    logger.info("relative actions: action stats over chunks of %d, absolute channels %s", chunk, absolute)
