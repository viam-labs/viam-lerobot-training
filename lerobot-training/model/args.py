"""Viam's arguments for the LeRobot training script. Strict: a typo exits 2."""

from __future__ import annotations

import argparse
import base64
import math
import shlex
import tempfile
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


def load_layout(path: Path | None, encoded: str | None):
    """Use the converter's parser for both local files and Viam string arguments."""
    try:
        from viam_sequence_to_lerobot.layout import Layout
    except ModuleNotFoundError as exc:
        if exc.name != "viam_sequence_to_lerobot.layout":
            raise
        raise ValueError("use a training image with configurable viam-sequence-to-lerobot layouts") from exc

    if path is not None:
        return Layout.load(path)
    # Viam CLI arguments are comma-separated key=value pairs. Avoid both separators.
    if not encoded:
        raise ValueError("empty --layout_b64")
    data = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "layout.json"
        path.write_bytes(data)
        return Layout.load(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="model.training", allow_abbrev=False)
    for name in ("binary_data_file", "tabular_data_file", "sequences_file", "model_output_directory"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--arms", "--arm", dest="arms", type=words,
                   help="follower arm components, space-separated; concatenated in order")
    layouts = p.add_mutually_exclusive_group()
    layouts.add_argument("--layout", type=Path, help="local converter layout JSON file")
    layouts.add_argument("--layout_b64", type=unquote, help="layout JSON as unpadded URL-safe Base64")
    p.add_argument("--base_target", choices=["as_recorded", "relative_pose"], default="as_recorded")
    p.add_argument("--tolerance_s", type=float, default=0.05, help="maximum sensor timestamp offset in seconds")
    p.add_argument("--image_pad", choices=["true", "false"], default="false", help="pad views to a square")
    p.add_argument("--grippers", type=words, default=[],
                   help="one DoCommand gripper per arm in the same order")
    p.add_argument("--gripper_key", default="position")
    p.add_argument("--gripper_open", type=float, default=None,
                   help="the gripper's raw reading fully open; with --gripper_closed, normalizes it to 0 = open, 1 = closed")
    p.add_argument("--gripper_closed", type=float, default=None, help="the gripper's raw reading fully closed")
    p.add_argument("--action_space", default="joints", choices=["joints", "ee"],
                   help="joints, or ee: absolute end-effector pose (from EndPosition) plus gripper")
    p.add_argument("--cameras", type=words, help="camera components; the first is the standard layout frame clock")
    p.add_argument("--action_source", default="next_state", help="next_state, or a leader arm component")
    p.add_argument("--fps", type=int, default=10, help="capture frequency_hz for standard, resampling rate for custom layouts")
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
    if any(f == "--save_checkpoint" or f.startswith("--save_checkpoint=") for f in a.extra):
        p.error("--extra may not set --save_checkpoint: packaging needs the final checkpoint")
    if a.fps <= 0 or not math.isfinite(a.tolerance_s) or a.tolerance_s < 0:
        p.error("--fps must be positive and --tolerance_s finite and nonnegative")
    a.image_pad = a.image_pad == "true"
    if (a.image_pad or a.policy == "groot") and a.image_size is not None and (a.image_size < 2 or a.image_size % 2):
        p.error("padded views need a positive even --image_size")
    if a.layout is not None or a.layout_b64 is not None:
        if (a.arms is not None or a.cameras is not None or a.grippers or a.gripper_key != "position"
                or a.gripper_open is not None or a.gripper_closed is not None
                or a.action_source != "next_state" or a.action_space != "joints"):
            p.error("layout supplies cameras, arms, grippers and actions. Omit the standard component options")
        try:
            a.layout = load_layout(a.layout, a.layout_b64)
        except (OSError, ValueError) as exc:
            p.error(f"cannot load layout: {exc}")
        if a.base_target == "relative_pose":
            if a.policy not in ("pi05", "groot"):
                p.error("relative_pose requires pi05 or groot")
            if ("base_origin" not in a.layout.extra or a.layout.names("base_origin") != ["x", "y", "yaw"]
                    or a.layout.names("action")[-3:] != ["base.dx", "base.dy", "base.dyaw"]):
                p.error("relative_pose requires base_origin [x, y, yaw] and trailing base.dx, base.dy, base.dyaw")
        return a

    if a.base_target == "relative_pose":
        p.error("relative_pose requires a custom layout")
    if not a.cameras:
        p.error("--cameras must name at least one camera")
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
    if a.action_source in a.arms:
        p.error("--action_source must differ from the arms (use next_state for the follower's next pose)")
    if a.action_source != "next_state" and len(a.arms) > 1:
        p.error("--action_source: a leader drives one arm; use next_state with several")
    if a.action_source != "next_state" and a.grippers:
        p.error("--action_source: leader actions are arm-only; use next_state with a gripper")
    if a.action_space == "ee" and a.action_source != "next_state":
        p.error("--action_space ee uses the follower's next pose: leave --action_source as next_state")
    return a
