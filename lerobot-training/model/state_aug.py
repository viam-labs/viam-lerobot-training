"""Noise and dropout on observation.state, so a policy can't lean on proprioception alone.

A VLA that reads its position and task phase off the state (pi05 puts it in the prompt) can ignore
the cameras: in closed loop it then acts where the state says, not where the block is. Training on a
noisy, sometimes missing state pushes it to the images. Raw units, before normalization. The actions
are untouched as long as they are absolute: relative actions are computed later, from the state this
returns, so their targets would move with it (args.py refuses the combination).

Known bug: only __getitem__ is wrapped, and torch's batched loading calls __getitems__, so neither setting has
any effect in training. training.py warns when one is set.
"""

import os

import torch

NOISE_ENV, DROPOUT_ENV = "VIAM_STATE_NOISE_STD", "VIAM_STATE_DROPOUT"


def perturb(state: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, noise_std: float, dropout: float,
            gen: torch.Generator | None = None) -> torch.Tensor:
    """With probability `dropout` the dataset mean; otherwise Gaussian noise of `noise_std` × each dimension's std."""
    if dropout and torch.rand((), generator=gen) < dropout:
        return mean.to(state.dtype).expand_as(state).clone()
    if noise_std:
        return state + torch.randn(state.shape, generator=gen, dtype=state.dtype) * std.to(state.dtype) * noise_std
    return state


def install() -> None:
    """Wrap LeRobotDataset.__getitem__ when either env var is set (training.py sets them from the args)."""
    noise_std, dropout = float(os.environ.get(NOISE_ENV) or 0), float(os.environ.get(DROPOUT_ENV) or 0)
    if not (noise_std or dropout):
        return
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    get = LeRobotDataset.__getitem__

    def __getitem__(self, idx):
        item = get(self, idx)
        if isinstance(item, dict) and "observation.state" in item:
            st = self.meta.stats["observation.state"]
            item["observation.state"] = perturb(item["observation.state"], torch.as_tensor(st["mean"]),
                                                torch.as_tensor(st["std"]), noise_std, dropout)
        return item

    LeRobotDataset.__getitem__ = __getitem__
