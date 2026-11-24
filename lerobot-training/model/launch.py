"""lerobot-train with ViamLogger in place of TrackioLogger.

Run as `python -m model.launch <lerobot-train flags>` (or under `accelerate launch -m`).
lerobot_train.py builds the logger once, on the main process, when trackio is enabled
(l.568). Every structured metric goes through it, so replacing the class captures them
all without parsing logs. If upstream renames it, the AttributeError below fails the run
before training starts.
"""

from lerobot.scripts import lerobot_train
from lerobot.utils import sample_weighting

from model import state_aug
from model.metrics import ViamLogger

if not hasattr(lerobot_train, "TrackioLogger"):
    raise AttributeError("lerobot_train.TrackioLogger is gone: update model.launch for the new logger seam")
lerobot_train.TrackioLogger = ViamLogger
state_aug.install()

# ponytail: LeRobot passes the accelerate-prepared policy, which under DDP (gpus > 1) has no .config, so
# RA-BC's weighter fails reading chunk_size. Unwrap it; drop once upstream unwraps before the call
# (https://github.com/huggingface/lerobot/pull/5499).
_make_sample_weighter = sample_weighting.make_sample_weighter  # lerobot_train imports it at call time


def make_sample_weighter(config, policy, *args, **kwargs):
    return _make_sample_weighter(config, getattr(policy, "module", policy), *args, **kwargs)


sample_weighting.make_sample_weighter = make_sample_weighter

if __name__ == "__main__":
    lerobot_train.main()
