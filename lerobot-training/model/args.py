"""Viam's arguments for the LeRobot training script. Strict: a typo exits 2."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path


RABC_POLICIES = ("pi0", "pi05")


def unquote(value: str) -> str:
    """Viam passes `--args=cameras="'a b'"` values through with the shell quotes still on."""
    value = value.strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    return value


def words(value: str) -> list[str]:
    return unquote(value).split()


def shell_words(value: str) -> list[str]:
    return shlex.split(unquote(value))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="model.training", allow_abbrev=False)
    for name in ("binary_data_file", "tabular_data_file", "sequences_file", "model_output_directory"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--arm", type=unquote, required=True, help="the one follower arm component")
    p.add_argument("--grippers", type=words, default=[], help="zero or one gripper captured with DoCommand")
    p.add_argument("--gripper_key", default="position")
    p.add_argument("--action_space", default="joints", choices=["joints", "ee"],
                   help="joints, or ee: absolute end-effector pose (from EndPosition) plus gripper")
    p.add_argument("--cameras", type=words, required=True, help="camera components; the first is the frame clock")
    p.add_argument("--action_source", default="next_state", help="next_state, or a leader arm component")
    p.add_argument("--fps", type=int, default=10, help="must match the capture frequency_hz")
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--vcodec", default="auto")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--task", type=unquote, default=None)
    p.add_argument("--policy", type=unquote, default="act", help="curated name or any lerobot policy type")
    p.add_argument("--pretrained", type=unquote, default=None, help="override the curated base checkpoint: a hub id, a local path, or viam:<org_id>/<model>@<version> "
                   "(a Viam registry ML model, downloaded with the job's API key)")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--checkpoint", default=None, choices=["best", "last"],
                   help="package the lowest-eval-loss checkpoint, or the final one; "
                        "default best for act (L1 eval loss tracks action quality), else last")
    p.add_argument("--early_stop_patience", type=int, default=0,
                   help="stop after this many consecutive evals without improvement; 0 is off")
    p.add_argument("--early_stop_min_delta", type=float, default=0.0,
                   help="an eval improves only if eval_loss < best - min_delta")
    p.add_argument("--state_noise_std", type=float, default=0.0,
                   help="Gaussian noise on observation.state, as a fraction of each dimension's std")
    p.add_argument("--state_dropout", type=float, default=0.0,
                   help="probability a sample's observation.state is replaced by the dataset mean")
    p.add_argument("--labels", type=unquote, default=None,
                   help="viam:<org>/<name>@<version> package holding labels.parquet (cook-off critic values)")
    p.add_argument("--label_mode", choices=["rabc", "recap"], default=None,
                   help="rabc: RA-BC sample weights from the labels; recap: Advantage: positive/negative task labels")
    p.add_argument("--extra", type=shell_words, default=[], help="raw lerobot-train flags; applied last")
    a = p.parse_args(argv)
    if a.checkpoint is None:
        a.checkpoint = "best" if a.policy == "act" else "last"
    if a.early_stop_patience < 0:
        p.error("--early_stop_patience must be >= 0 (0 turns early stopping off)")
    if " " in a.arm or not a.arm:
        p.error("--arm takes exactly one arm: this controller drives one arm")
    if len(a.grippers) > 1:
        p.error("--grippers takes at most one gripper")
    if not a.cameras:
        p.error("--cameras must name at least one camera")
    if a.action_source == a.arm:
        p.error("--action_source must differ from --arm (use next_state for the follower's next pose)")
    if a.action_source != "next_state" and a.grippers:
        p.error("--action_source: leader actions are arm-only; use next_state with a gripper")
    if a.action_space == "ee" and a.action_source != "next_state":
        p.error("--action_space ee uses the follower's next pose: leave --action_source as next_state")
    if any(f == "--save_checkpoint" or f.startswith("--save_checkpoint=") for f in a.extra):
        p.error("--extra may not set --save_checkpoint: packaging needs the final checkpoint")
    if a.labels and any(f.split("=")[0].startswith("--sample_weighting") for f in a.extra):
        p.error("--extra may not set --sample_weighting when --labels is set: the labels add those flags")
    if a.label_mode == "rabc" and a.policy not in RABC_POLICIES:  # RA-BC calls policy.forward(batch, reduction="none")
        p.error(f"--label_mode rabc needs a policy whose forward takes `reduction` (LeRobot 0.6.2): "
                f"{', '.join(RABC_POLICIES)}; got {a.policy}")
    if (a.labels is None) != (a.label_mode is None):
        p.error("--labels and --label_mode go together")
    return a
