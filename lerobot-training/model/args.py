"""Viam's arguments for the LeRobot training script. Strict: a typo exits 2."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from model.policies import as_dict
from model.viam_package import parse_ref

LABEL_POLICIES = ("pi05", "pi0", "smolvla")  # read a plain task string
RELATIVE_POLICIES = ("pi0", "pi05")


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


def true_false(value: str) -> bool:
    word = unquote(value).lower()
    if word not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"takes true or false, not {value!r}")
    return word == "true"


def fraction(value: str) -> float:
    try:
        number = float(unquote(value))
    except ValueError:
        number = -1.0
    if not 0 <= number <= 1:  # nan too
        raise argparse.ArgumentTypeError(f"takes a number from 0 to 1, not {value!r}")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="model.training", allow_abbrev=False)
    for name in ("binary_data_file", "tabular_data_file", "sequences_file", "model_output_directory"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--arms", "--arm", dest="arms", type=words, required=True,
                   help="follower arm components, space-separated; concatenated in order")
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
                   help="viam:<org_id>/<name>@<version>: a package of timed labels and task paraphrases")
    p.add_argument("--label_mode", type=unquote, default=None, choices=["language"],
                   help="what to do with --labels; they go together")
    p.add_argument("--label_command_fraction", type=fraction, default=0.0,
                   help="pi05, pi0, smolvla with --label_mode=language: the share of frames whose instruction is "
                        "the current subtask label instead of the task")
    p.add_argument("--relative_actions", type=true_false, default=False,
                   help="pi0, pi05: learn each joint's offset from the current state; grippers stay absolute")
    p.add_argument("--extra", type=shell_words, default=[], help="raw lerobot-train flags; applied last")
    a = p.parse_args(argv)
    if "--policy.path" in as_dict(a.extra):  # --policy.type is always sent, and LeRobot refuses both
        p.error("--extra may not set --policy.path: name the base checkpoint with --pretrained")
    if a.checkpoint is None:
        a.checkpoint = "best" if a.policy == "act" else "last"
    if a.early_stop_patience < 0:
        p.error("--early_stop_patience must be >= 0 (0 turns early stopping off)")
    if not a.arms:
        p.error("--arms must name at least one arm")
    names = [*a.cameras, *a.arms, *a.grippers]
    if len(set(names)) != len(names):
        p.error(f"camera, arm and gripper names must be distinct: {names}")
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
    check_relative(p, a)
    if (a.labels is None) != (a.label_mode is None):
        p.error("--labels and --label_mode go together: give both or neither")
    if a.labels is not None:
        check_labels(p, a)
    if a.label_command_fraction and (a.label_mode != "language" or a.policy not in LABEL_POLICIES):
        p.error(f"--label_command_fraction needs --label_mode=language and one of {', '.join(LABEL_POLICIES)}")
    if a.label_command_fraction:
        check_command_mask(p, a)
    return a


def check_command_mask(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """model.command_loss can't mask steps under these."""
    extra = as_dict(a.extra)
    for key, off in (("--policy.compile_model", "false"), ("--policy.rtc_training_max_delay", "0")):
        if str(extra.get(key, off)).lower() != off:
            p.error(f"--extra may not set {key} with --label_command_fraction above 0")


def check_relative(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    extra = as_dict(a.extra)
    if not a.relative_actions:
        # LeRobot would train offsets normalized with the statistics of absolute positions, without a word.
        if str(extra.get("--policy.use_relative_actions", "false")).lower() != "false":
            p.error("--extra may not turn relative actions on: use --relative_actions=true, which also computes "
                    "the statistics they need")
        return
    if a.policy not in RELATIVE_POLICIES:
        p.error(f"--relative_actions is for {', '.join(RELATIVE_POLICIES)}, not {a.policy}")
    if a.action_space != "joints":
        p.error("--relative_actions needs --action_space=joints: subtracting one 6D rotation from another does not "
                "give the rotation between them")
    if a.state_noise_std or a.state_dropout:
        p.error("--relative_actions can't be used with --state_noise_std or --state_dropout: each target is the "
                "action minus observation.state, so changing the state changes what the policy learns to do")
    for key in ("--policy.use_relative_actions", "--policy.relative_exclude_joints"):
        if key in extra:
            p.error(f"--extra may not set {key} with --relative_actions, which sets it and computes the statistics "
                    "to match")


def check_labels(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    try:
        parse_ref(a.labels)
    except SystemExit as exc:
        p.error(f"--labels: {exc}")
    if a.policy not in LABEL_POLICIES:
        p.error(f"--label_mode=language is for {', '.join(LABEL_POLICIES)}, not {a.policy}")
    # The wording swap doesn't cover streaming datasets: they would train on the unswapped tasks without a word.
    if str(as_dict(a.extra).get("--dataset.streaming", "false")).lower() != "false":
        p.error("--labels can't be used with --extra's dataset.streaming")
    if a.action_space == "ee" and len(a.arms) > 1:  # the converter --labels needs can't write this yet
        p.error("--labels can't be used with several --arms and --action_space=ee")
