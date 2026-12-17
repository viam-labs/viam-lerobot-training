"""lerobot-train with ViamLogger in place of TrackioLogger.

Run as `python -m model.launch <lerobot-train flags>` (or under `accelerate launch -m`).
lerobot_train.py builds the logger once, on the main process, when trackio is enabled
(l.568). Every structured metric goes through it, so replacing the class captures them
all without parsing logs. If upstream renames it, the AttributeError below fails the run
before training starts.
"""

import os

from lerobot.scripts import lerobot_train

from model import state_aug
from model.metrics import ViamLogger

if not hasattr(lerobot_train, "TrackioLogger"):
    raise AttributeError("lerobot_train.TrackioLogger is gone: update model.launch for the new logger seam")
lerobot_train.TrackioLogger = ViamLogger
state_aug.install()
if os.getenv("VIAM_G2_BASE_TARGET") == "relative_pose":
    from model import g2
    g2.install()
    starts = int(os.environ["VIAM_G2_START_FRAMES"])
    if starts:
        lerobot_train.EpisodeAwareSampler = g2.limit_starts(lerobot_train.EpisodeAwareSampler, starts)

if __name__ == "__main__":
    lerobot_train.main()
