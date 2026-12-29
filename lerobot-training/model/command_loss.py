"""Keep the steps past a command's end, marked in `action_is_pad` by model.commands, out of training.

The target actions are also the model's input (the noised x_t) and all steps attend to each other, so a masked
loss isn't enough: each masked step's action is first replaced by the last counted one, as LeRobot fills the
steps past an episode's end. smolvla masks its own loss; π0 and π0.5 ignore `action_is_pad`, so their per-step
loss is masked here.

With "mean", counted steps are scaled by total over counted steps in the batch, which turns LeRobot's mean over
all steps into the mean over counted ones. With "none", each sample is scaled by its own, so its value stays the
mean over its steps. Each process scales by its own batch.
"""

import functools
import inspect
import os

import torch

from model import commands


def _without_masked_targets(batch: dict) -> tuple[dict, torch.Tensor]:
    """A copy of `batch` with every masked step holding its sample's last counted action, and which steps count."""
    action = batch["action"]
    counted = ~batch["action_is_pad"].to(action.device).bool()
    last = (torch.arange(counted.shape[1], device=action.device) * counted).amax(dim=1)
    held = action[torch.arange(len(last), device=action.device), last].unsqueeze(1)
    return {**batch, "action": torch.where(counted.unsqueeze(-1), action, held)}, counted


def _overwrite_only(forward):
    @functools.wraps(forward)
    def wrapped(self, batch, *args, **kwargs):
        return forward(self, _without_masked_targets(batch)[0], *args, **kwargs)

    return wrapped


def _overwrite_and_mask(forward):
    @functools.wraps(forward)
    def wrapped(self, batch, reduction="mean"):
        if self.config.compile_model:  # it sets model.forward, which the swap below would delete
            raise RuntimeError("commands can't be masked with compile_model=true")
        if getattr(self.config, "rtc_training_max_delay", 0) > 0:  # its loss divides by its own count of steps
            raise RuntimeError("commands can't be masked with rtc_training_max_delay above 0")
        batch, counted = _without_masked_targets(batch)
        inner = self.model.forward

        def masked(*args, **kwargs):
            losses = inner(*args, **kwargs)
            if losses.ndim != 3 or losses.shape[:2] != counted.shape:
                raise RuntimeError(f"commands: expected a loss per step, got {tuple(losses.shape)}")
            if reduction == "none":
                scale = counted.shape[1] / counted.sum(dim=1, keepdim=True).clamp(min=1)
            else:
                scale = counted.numel() / counted.sum().clamp(min=1)
            return losses * (counted * scale).unsqueeze(-1)

        self.model.forward = masked
        try:
            return forward(self, batch, reduction)
        finally:
            del self.model.forward

    return wrapped


def _wrap(cls, wrapper, *parts: str, absent: tuple[str, ...] = ()) -> None:
    source = inspect.getsource(cls.forward)
    missing = [part for part in parts if part not in source]
    if missing:
        raise AttributeError(f"{cls.__name__}.forward no longer has {', '.join(map(repr, missing))}: "
                             "update model.command_loss")
    found = [part for part in absent if part in source]
    if found:  # LeRobot masking by itself would have the loss scaled twice
        raise AttributeError(f"{cls.__name__}.forward now reads {', '.join(map(repr, found))}: "
                             "update model.command_loss")
    cls.forward = wrapper(cls.forward)


def install() -> None:
    """Wrap the policies' forward when the job trains on commands."""
    if not os.environ.get(commands.ENV):
        return
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    for cls in (PI05Policy, PI0Policy):
        _wrap(cls, _overwrite_and_mask, "self.model.forward(", "self.prepare_action(batch)", "reduction: str",
              absent=("action_is_pad",))
    _wrap(SmolVLAPolicy, _overwrite_only, "self.model.forward(", "self.prepare_action(batch)", "action_is_pad")
