"""Express future base poses in the observation frame before policy normalization."""

from dataclasses import dataclass

import numpy as np


def relative(origin, targets):
    """Forward, left (meters), and wrapped counterclockwise yaw (radians)."""
    dx, dy, yaw = np.moveaxis(targets - origin, -1, 0)
    c, s = np.cos(origin[..., 2]), np.sin(origin[..., 2])
    return np.stack([dx*c + dy*s, dy*c - dx*s, np.arctan2(np.sin(yaw), np.cos(yaw))], axis=-1)


def transform_window(item):
    """One fixed origin per window. Repeated targets at the episode end stay fixed."""
    import torch

    origin = item.pop("base_origin").numpy()
    action = item["action"].clone()
    if action.ndim != 2 or action.shape[1] < 3:
        raise ValueError(f"Expected an action window with a trailing planar pose, got {action.shape}")
    action[:, -3:] = torch.from_numpy(relative(origin, action[:, -3:].numpy()))
    item["action"] = action
    return item


@dataclass
class RelativePoseDataset:
    """Wrap only this run's datasets, including the batched path used by DataLoader."""

    dataset: object

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "dataset"), name)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [transform_window(item) for item in self.dataset[idx]]
        return transform_window(self.dataset[idx])

    def __getitems__(self, indices):
        return [transform_window(item) for item in self.dataset.__getitems__(indices)]


def update_stats(train, policy):
    """Use the actual training split. Exclude padding and GR00T's dropped window starts."""
    rows = train.hf_dataset.with_format("numpy", columns=["episode_index", "base_origin", "action"])[:]
    episodes = rows["episode_index"]
    origins, targets = rows["base_origin"], rows["action"][:, -3:]
    drop_last = getattr(policy, "drop_n_last_frames", 0)
    samples = []
    for offset in policy.action_delta_indices:
        last = max(offset, drop_last)
        starts = np.arange(len(episodes) - last)
        starts = starts[episodes[starts] == episodes[starts + last]]
        if len(starts):
            samples.append(relative(origins[starts], targets[starts + offset]))
    if not samples:
        raise ValueError("No relative base targets in the training split for this action horizon")
    values = np.concatenate(samples)
    for name, vector in train.meta.stats["action"].items():
        if name == "count":
            continue
        vector[-3:] = (np.percentile(values, int(name[1:]), axis=0) if name.startswith("q")
                       else getattr(values, name)(axis=0))


def make_train_eval_datasets(cfg):
    """Let LeRobot split the episodes first, then fit one set of stats for both splits."""
    from lerobot.datasets.factory import make_train_eval_datasets as make_datasets

    if cfg.dataset.streaming or cfg.trainable_config.use_relative_actions:
        raise ValueError("Relative base targets require a map-style dataset and policy.use_relative_actions=false")
    train, evaluation = make_datasets(cfg)
    update_stats(train, cfg.trainable_config)
    if evaluation is not None:
        evaluation.meta.stats["action"] = train.meta.stats["action"]
        evaluation = RelativePoseDataset(evaluation)
    return RelativePoseDataset(train), evaluation
