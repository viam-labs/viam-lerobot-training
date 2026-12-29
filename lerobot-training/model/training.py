"""Viam custom training script: sequence dataset -> LeRobot dataset -> lerobot-train -> checkpoint.

Viam runs `python3 -m model.training` with the dataset file args plus custom --key=value args.
Everything in --model_output_directory is published as the model version.
"""

from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from model import cloud, commands, labels, paraphrase, relative
from model.args import parse_args
from model.earlystop import EarlyStop, stop_group, watch
from model.metrics import METRICS_FILE, model_metrics, read_rows, summarize
from model.package import package
from model.policies import DATASET_REPO_ID, as_dict, train_flags
from model.viam_package import download_package, resolve_pretrained

logger = logging.getLogger("lerobot-training")
PACKAGE_DIR = Path(__file__).resolve().parents[1]  # the dir holding `model/`
CONVERTER = ("viam-sequence-to-lerobot @ git+https://github.com/viam-labs/viam-sequence-to-lerobot"
             "@fcb96ff60e8e5f6e8d6b905392d62d90322ef822")


def ensure_converter() -> None:
    """--labels needs ConversionSummary.episode_frames, which the container's converter lacks: install one
    that has it. Temporary, remove once the container ships the field."""
    # In a subprocess: an import here would keep the old converter loaded.
    check = ("from viam_sequence_to_lerobot.convert import ConversionSummary as S; "
             "print('episode_frames' in S.__dataclass_fields__)")
    found = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    if found.returncode:
        raise SystemExit(f"--labels: cannot import the converter:\n{found.stderr[-2000:]}")
    if found.stdout.split()[-1] == "True":
        return
    logger.info("--labels: installing %s", CONVERTER)
    if subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", CONVERTER]).returncode:
        raise SystemExit("--labels: cannot install the converter; see pip's output above")
    importlib.invalidate_caches()


def check_rewordings(policy: str, paraphrases, command_tasks: set[str], fraction: float,
                     tasks: set[str] | None = None) -> None:
    """Stop if the policy would get nothing from the labels for its full tasks. No frame reads a full task
    at a command fraction of 1. Command-only tasks need no rewording; `tasks`, the dataset's, are unknown before
    conversion, when command_tasks may be all of them."""
    if fraction == 1 or command_tasks and (tasks is None or tasks <= command_tasks):
        return
    if not any(text != task for task, texts in (paraphrases or {}).items() if task not in command_tasks
               for text in texts):
        raise SystemExit(f"labels package: {labels.PARAPHRASES_FILE} has no rewording; {policy} needs one unless "
                         "every task is command-only")


def apply_labels(args: argparse.Namespace, summary, work: Path, spans, paraphrases, command_tasks: set[str],
                 eval_split: float) -> tuple[dict, dict]:
    """Match the labels to work/dataset; returns (their metadata, the trainer's extra environment)."""
    rows = labels.join(spans, summary.episode_frames)  # checked even if no frame trains on a command
    words = labels.wordings(paraphrases, sorted(summary.tasks_written), command_tasks)
    check_rewordings(args.policy, paraphrases, command_tasks, args.label_command_fraction, set(words))
    path = work / "paraphrases.json"  # model.launch swaps the wording as samples load
    path.write_text(json.dumps(words))
    env = {paraphrase.ENV: str(path)}
    meta = {"package": args.labels, "paraphrases": {task: len(wordings) - 1 for task, wordings in words.items()}}
    logger.info("labels: paraphrases per task %s", meta["paraphrases"])
    if args.label_command_fraction:  # the command replaces the wording
        reworded = {task for task, wordings in words.items() if len(wordings) > 1}
        command_meta, command_env = apply_commands(args, summary, work, rows, command_tasks, reworded, eval_split)
        meta, env = {**meta, **command_meta}, {**env, **command_env}
    return meta, env


def apply_commands(args: argparse.Namespace, summary, work: Path, rows: dict, command_tasks: set[str],
                   reworded: set[str], eval_split: float) -> tuple[dict, dict]:
    """The table model.launch needs to train frames on their current command; returns (metadata, environment)."""
    tasks = commands.episode_tasks(work / "dataset", summary.episode_frames)
    table = commands.table(rows, summary.episode_frames, command_tasks, tasks, reworded)
    trained = commands.trained(summary.episode_frames, tasks, eval_split)
    per_command = commands.counts(table, args.label_command_fraction, trained)
    total, used = int(trained.sum()), sum(per_command.values())
    only = int((table["only"] & trained).sum())
    logger.info("commands: %d of %d training frames use the current command (%d command-only), %d the full task "
                "(%d frames held out for eval); per command %s", used, total, only, total - used,
                len(trained) - total, per_command)
    path = work / "commands.npz"
    commands.save(path, table, args.label_command_fraction, args.policy)
    meta = {"command_fraction": args.label_command_fraction, "command_frames": per_command,
            "command_share": used / total}
    return meta, {commands.ENV: str(path)}


def versions() -> dict[str, str]:
    out = {}
    for name in ("lerobot", "viam-sequence-to-lerobot", "torch"):
        dist = metadata.distribution(name)
        commit = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id")
        out[name] = f"{dist.version}+{commit[:12]}" if commit else dist.version
    return out


def launch_cmd(gpus: int) -> list[str]:
    if gpus > 1:
        return ["accelerate", "launch", f"--num_processes={gpus}", "-m", "model.launch"]
    return [sys.executable, "-m", "model.launch"]


def gripper_normalizer(open_value: float, closed_value: float):
    """Raw gripper reading -> vla:controller's scale: 0 = open, 1 = closed, clamped."""
    span = closed_value - open_value
    return lambda v: min(1.0, max(0.0, (float(v) - open_value) / span))


def install_gripper_normalizer(open_value: float, closed_value: float) -> None:
    """Wrap the converter's gripper_value (looked up as a module global), so state and action both normalize."""
    import viam_sequence_to_lerobot.convert as conv

    raw = conv.gripper_value
    norm = gripper_normalizer(open_value, closed_value)
    conv.gripper_value = lambda *a, **kw: norm(raw(*a, **kw))


def convert(args: argparse.Namespace, export_dir: Path, dataset_root: Path):
    """Convert the Viam export into a LeRobot v3 dataset at dataset_root (must not exist)."""
    # Imported here: lerobot must not load before logging is configured (converter's streaming.py).
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert as run

    if args.gripper_open is not None:
        install_gripper_normalizer(args.gripper_open, args.gripper_closed)
    return run(ConversionConfig(
        export_dir=export_dir, output_root=dataset_root, repo_id=DATASET_REPO_ID,
        task=args.task or None, camera_components=tuple(args.cameras), arm_components=tuple(args.arms),
        grippers=tuple(args.grippers), gripper_key=args.gripper_key,
        action_space=args.action_space,
        action_arm=None if args.action_source == "next_state" else args.action_source,
        fps=args.fps, vcodec=args.vcodec, workers=args.workers, **image_args(args),
    ))


def image_args(args: argparse.Namespace) -> dict:
    """GR00T stacks its cameras into one array, so every camera must share one shape: pad each to
    image_size x image_size (224 unless set). Deploy it with the controller's image_fit "pad"."""
    if args.policy != "groot":
        return {"image_size": args.image_size}
    return {"image_size": args.image_size or 224, "image_pad": True}


def checkpoint_config(base: str, revision: str | None = None) -> dict:
    """A checkpoint's parsed config.json, from a local directory or the Hub."""
    try:
        local = Path(base)
        if local.is_dir():
            config = local / "config.json"
        else:
            from huggingface_hub import hf_hub_download

            config = Path(hf_hub_download(base, "config.json", revision=revision))
        return json.loads(config.read_text())
    except Exception as exc:
        raise SystemExit(f"Cannot read config.json for the base checkpoint {base}: {exc}") from exc


def saved_relative_actions(base: str, revision: str | None = None) -> bool:
    """Whether the base checkpoint's saved preprocessor turns actions into offsets; False without one."""
    name = "policy_preprocessor.json"
    try:
        path = Path(base) / name
        if not Path(base).is_dir():
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import RemoteEntryNotFoundError

            try:  # only the Hub's own "no such file": offline or failing must not pass for it
                path = Path(hf_hub_download(base, name, revision=revision))
            except RemoteEntryNotFoundError:
                return False
        if not path.is_file():
            return False
        steps = json.loads(path.read_text())["steps"]
        return any(step.get("registry_name") == "relative_actions_processor" and step["config"].get("enabled")
                   for step in steps)
    except Exception as exc:
        raise SystemExit(f"Cannot read {name} for the base checkpoint {base}: {exc}") from exc


def check_checkpoint(args: argparse.Namespace) -> None:
    """Fail before the slow conversion if the base checkpoint or n_action_steps is unusable."""
    flags = dict(f.partition("=")[::2] for f in train_flags(args, dataset_root="-", output_dir="-", warn=False))
    base = flags.get("--policy.pretrained_path") or flags.get("--policy.path")
    if not base:
        return
    config = checkpoint_config(base, flags.get("--policy.pretrained_revision"))
    kind, want = config.get("type"), flags.get("--policy.type")
    if kind and want and kind != want:
        raise SystemExit(f"base checkpoint {base} is a {kind} checkpoint, but the policy is {want}")
    steps = flags.get("--policy.n_action_steps")
    chunk = flags.get("--policy.chunk_size") or config.get("chunk_size")  # the run's flags win over the base's
    if steps and isinstance(chunk, (int, str)) and int(steps) > int(chunk):
        raise SystemExit(f"--policy.n_action_steps={steps} exceeds the chunk size ({chunk}) of the run on {base}")
    # lerobot-train loads pi0's and pi05's processors from the base, and overrides the relative step only to turn it
    # on: left on, it would train offsets with the statistics of positions.
    if (want in ("pi0", "pi05") and not args.relative_actions
            and saved_relative_actions(base, flags.get("--policy.pretrained_revision"))):
        raise SystemExit(f"base checkpoint {base} was trained with relative actions: add --relative_actions=true")


def child_env(policy: str) -> dict:
    """GR00T trains offline: the container caches all it needs (base model, Cosmos-Reason2 processor
    files), and online its processor asks the gated Cosmos-Reason2 repo for optional files it lacks,
    while jobs have no token. Only the child is offline, so the pre-flight can still fetch a Hub base."""
    return {"HF_HUB_OFFLINE": "1"} if policy == "groot" else {}


def local_base(pretrained: str | None, policy: str) -> str | None:
    """A Hub base for an offline child is downloaded now, while this process is online."""
    if not pretrained or not child_env(policy) or Path(pretrained).is_dir():
        return pretrained
    from huggingface_hub import snapshot_download

    return snapshot_download(pretrained)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a cancelled job unwinds through the child cleanup
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    faulthandler.enable()
    if args.state_noise_std or args.state_dropout:
        logger.warning("--state_noise_std and --state_dropout currently have no effect: batched loading bypasses "
                       "them, so this run trains on the unchanged state (a known bug)")
    start = time.monotonic()
    gpus = cloud.gpu_count_and_diagnostics()
    args.vcodec = cloud.choose_vcodec(args.vcodec)
    if args.workers is None and image_args(args)["image_size"]:
        args.workers = max(1, (os.cpu_count() or 2) // 2)
    if args.labels:
        ensure_converter()  # before versions(), so the metadata records the converter used
    pkg_versions = versions()  # up front: a missing package must not throw away a finished run
    out = args.model_output_directory
    out.mkdir(parents=True, exist_ok=True)
    cloud.check_components(args)  # pre-flight: reads only the Parquet files
    # A registry checkpoint is downloaded first, so the flags and the pre-flight see a local path.
    # The base-* dir must outlive the run (PEFT merge loads the base from it at package time): no early cleanup.
    args.pretrained_ref = args.pretrained
    args.pretrained = resolve_pretrained(args.pretrained, Path(tempfile.mkdtemp(prefix="base-")))
    args.pretrained = local_base(args.pretrained, args.policy)
    check_checkpoint(args)        # pre-flight: before the slow conversion
    package_labels = None
    if args.labels:  # also before conversion, so a bad package fails early
        with tempfile.TemporaryDirectory(prefix="labels-") as dest:
            pkg_dir = download_package(args.labels, Path(dest))
            package_labels = (*labels.load_package(pkg_dir), labels.load_command_tasks(pkg_dir))
        spans, paraphrases, command_tasks = package_labels
        if command_tasks and not args.label_command_fraction:
            raise SystemExit(f"labels package: {labels.COMMAND_TASKS_FILE} lists command-only tasks "
                             f"{sorted(command_tasks)}, whose placeholder would reach the policy: set "
                             "--label_command_fraction above 0")
        check_rewordings(args.policy, paraphrases, command_tasks, args.label_command_fraction)
        labels.warn_tags(args.sequences_file, spans)
    with tempfile.TemporaryDirectory(prefix="lerobot-") as tmp:
        work = Path(tmp)
        export_dir = cloud.resolve_export_dir(args, work)
        try:
            summary = convert(args, export_dir, work / "dataset")
        except ValueError as exc:
            # load_export silently drops images whose files are missing, so a misplaced
            # binary_data/ only shows up here, as every sequence lacking camera frames.
            if not str(exc).startswith("No convertible episodes"):
                raise
            raise SystemExit(f"{exc}\nIf every sequence reports 'no frames from camera', check that "
                             "binary_data/ sits next to the Parquet files.") from exc
        labels_meta, labels_env = None, {}
        run_dir = work / "run"  # must not exist: lerobot-train refuses an existing output_dir
        flags = train_flags(args, dataset_root=work / "dataset", output_dir=run_dir) + cloud.shm_workers()
        if package_labels:
            eval_split = float(as_dict(flags)["--dataset.eval_split"])  # --extra included
            labels_meta, labels_env = apply_labels(args, summary, work, *package_labels, eval_split)
        if args.relative_actions:
            relative.write_action_stats(work / "dataset", flags)
        metrics_path = work / "metrics.jsonl"
        # The child runs `-m model.launch`; make `model` importable even when run from a checkout.
        # Skipped when installed (production): a site-packages copy must not be shadowed.
        installed = "site-packages" in PACKAGE_DIR.parts
        pythonpath = os.pathsep.join(
            p for p in (None if installed else str(PACKAGE_DIR), os.environ.get("PYTHONPATH")) if p)
        logger.info("lerobot-train %s", " ".join(flags))
        es = EarlyStop(args.early_stop_patience, args.early_stop_min_delta)
        # A new session makes the child (accelerate and its workers) a process group we can signal.
        proc = subprocess.Popen(launch_cmd(gpus) + flags, start_new_session=True,
                                env={**os.environ, "VIAM_METRICS_PATH": str(metrics_path), "PYTHONPATH": pythonpath,
                                     "VIAM_STATE_NOISE_STD": str(args.state_noise_std),
                                     "VIAM_STATE_DROPOUT": str(args.state_dropout), **child_env(args.policy),
                                     **labels_env})
        try:
            stop_step, saved_best = watch(proc, metrics_path, run_dir / "checkpoints", es,
                                         prune_old=args.checkpoint == "best" or args.early_stop_patience > 0)
        except BaseException:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second SIGTERM must not interrupt cleanup
            stop_group(proc, 60)  # SIGTERM first: the ranks sit in their own sessions
            raise
        if proc.returncode != 0 and stop_step is None:  # a non-zero exit after our own stop is expected
            raise SystemExit(f"lerobot-train exited {proc.returncode}; see its output above")
        rows = read_rows(metrics_path)
        if not rows:
            raise SystemExit("training finished but logged no metrics: the ViamLogger seam is broken")
        step, which, note = None, "last", None
        if args.checkpoint == "best":
            if es.best_step is None:
                note = "no finite eval_loss was logged; packaged the last checkpoint"
            elif saved_best is None:
                note = f"no complete checkpoint at any eval step (best {es.best_step}); packaged the last checkpoint"
            else:
                step, which = saved_best, "best"
                if saved_best != es.best_step:
                    note = (f"no checkpoint at best eval step {es.best_step} (--save_freq vs --eval_steps); "
                            f"packaged step {saved_best}, the lowest eval_loss with a checkpoint")
            if note:
                logger.info("--checkpoint best: %s", note)
        packaged = package(run_dir, work / "dataset", out, step)
    (out / METRICS_FILE).write_text(json.dumps(model_metrics(rows)))
    meta = {
        "policy": args.policy, "pretrained": args.pretrained_ref, "flags": flags, **summarize(rows),
        "episodes": summary.episodes_written, "frames": summary.frames_written,
        "skipped_sequences": len(summary.skipped), "tasks": sorted(summary.tasks_written),
        "device": "cuda" if gpus else "cpu", "gpus": gpus,
        "checkpoint": which, "checkpoint_note": note, "packaged_step": packaged, "best_eval_step": es.best_step,
        "stopped_early": stop_step is not None, "stop_step": stop_step,
        "early_stop_patience": args.early_stop_patience,
        "gripper_normalized": None if args.gripper_open is None
        else {"open": args.gripper_open, "closed": args.gripper_closed},
        "labels": labels_meta,
        "relative_actions": args.relative_actions,
        "wall_time_s": round(time.monotonic() - start), "versions": pkg_versions,
    }
    (out / "train_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    logger.info("Done: %s", json.dumps({k: v for k, v in meta.items() if k not in ("flags", "versions")}))


if __name__ == "__main__":
    main()
