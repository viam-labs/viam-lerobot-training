"""Viam's arguments for the LeRobot training script. Strict: a typo exits 2."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path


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
    p.add_argument("--arms", "--arm", dest="arms", type=words, default=[],
                   help="follower arm components, space-separated; concatenated in order (required without --sensor)")
    p.add_argument("--sensor", type=unquote, default=None,
                   help="a sensor whose Readings give state and action instead of an arm, one frame per decision")
    p.add_argument("--state_keys", type=words, default=[], help="with --sensor: Readings keys for observation.state")
    p.add_argument("--state_names", type=words, default=[], help="with --sensor: one name per state value")
    p.add_argument("--action_key", type=unquote, default=None, help="with --sensor: the Readings key of each decision")
    p.add_argument("--action_names", type=words, default=[], help="with --sensor: one name per action value")
    p.add_argument("--min_frames", type=int, default=10, help="skip episodes with fewer frames")
    p.add_argument("--grippers", type=words, default=[],
                   help="grippers captured with DoCommand: none, or one per arm in the same order")
    p.add_argument("--gripper_key", default="position")
    p.add_argument("--gripper_open", type=float, default=None,
                   help="the gripper's raw reading fully open; with --gripper_closed, normalizes it to 0 = open, 1 = closed")
    p.add_argument("--gripper_closed", type=float, default=None, help="the gripper's raw reading fully closed")
    p.add_argument("--action_space", default="joints", choices=["joints", "ee"],
                   help="joints, or ee: absolute end-effector pose (from EndPosition) plus gripper")
    p.add_argument("--cameras", type=words, required=True, help="camera components; the first is the frame clock")
    p.add_argument("--action_source", default="next_state", help="next_state, or a leader arm component")
    p.add_argument("--fps", type=int, default=10,
                   help="must match the capture frequency_hz; with --sensor (decision frames) only a label")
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
    p.add_argument("--extra", type=shell_words, default=[], help="raw lerobot-train flags; applied last")
    a = p.parse_args(argv)
    if a.checkpoint is None:
        a.checkpoint = "best" if a.policy == "act" else "last"
    if a.early_stop_patience < 0:
        p.error("--early_stop_patience must be >= 0 (0 turns early stopping off)")
    if a.sensor:
        if a.arms or a.grippers or a.action_source != "next_state" or a.action_space != "joints":
            p.error("--sensor replaces the arm: no --arms, --grippers, --action_source or --action_space")
        if not (a.state_keys and a.state_names and a.action_key and a.action_names):
            p.error("--sensor needs --state_keys, --state_names, --action_key and --action_names")
        if len(a.cameras) != 1:
            p.error("--sensor takes one camera")
    elif a.state_keys or a.state_names or a.action_key or a.action_names:
        p.error("--state_keys, --state_names, --action_key and --action_names need --sensor")
    elif not a.arms:
        p.error("--arms must name at least one arm")
    names = [*a.cameras, *a.arms, *a.grippers, *([a.sensor] if a.sensor else [])]
    if len(set(names)) != len(names):
        p.error(f"camera, arm, gripper and sensor names must be distinct: {names}")
    if a.grippers and len(a.grippers) != len(a.arms):
        p.error(f"--grippers takes one per arm: got {len(a.grippers)} for {len(a.arms)} arms")
    if (a.gripper_open is None) != (a.gripper_closed is None):
        p.error("--gripper_open and --gripper_closed go together: give both or neither")
    if a.gripper_open is not None:
        if a.gripper_open == a.gripper_closed:
            p.error("--gripper_open and --gripper_closed must differ")
        if not a.grippers:
            p.error("--gripper_open/--gripper_closed need --grippers")
    if not a.cameras:
        p.error("--cameras must name at least one camera")
    if a.action_source in a.arms:
        p.error("--action_source must differ from the arms (use next_state for the follower's next pose)")
    if a.action_source != "next_state" and len(a.arms) > 1:
        p.error("--action_source: a leader drives one arm; use next_state with several")
    if a.action_source != "next_state" and a.grippers:
        p.error("--action_source: leader actions are arm-only; use next_state with a gripper")
    if a.action_space == "ee" and a.action_source != "next_state":
        p.error("--action_space ee uses the follower's next pose: leave --action_source as next_state")
    if any(f == "--save_checkpoint" or f.startswith("--save_checkpoint=") for f in a.extra):
        p.error("--extra may not set --save_checkpoint: packaging needs the final checkpoint")
    return a
