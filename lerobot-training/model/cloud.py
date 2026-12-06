"""Cloud-job fixes for the Viam training script: images are staged on local disk, misspelled
components are caught early and Docker's small /dev/shm is worked around. The generic parts
live in viam-training-kit.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pyarrow.parquet as pq
from viam_training_kit import env
from viam_training_kit.env import VCODEC_CANDIDATES, choose_vcodec  # noqa: F401 - re-exported for callers
from viam_training_kit.env import gpu_count as gpu_count_and_diagnostics  # noqa: F401
from viam_training_kit.gcs import download_images

logger = logging.getLogger("lerobot-training")

# Names the converter's load_export() requires, in Viam's argument order below.
PARQUET_FILES = ("sequences.parquet", "tabular_data.parquet", "binary_data.parquet")


def resolve_export_dir(args: argparse.Namespace, work: Path) -> Path:
    """Return a directory holding the three Parquet files under the converter's names.

    A local `viam dataset export` already has them together, next to binary_data/,
    and its relative image paths only resolve against that directory, so it is
    used as-is. Otherwise the files are staged in work/export, which is only safe
    because cloud image paths are absolute (/gcs/...). Images under /gcs/ are first
    copied to local disk, even when a cloud job hands over the three files together:
    the converter checks and reads each one in turn, a network round trip apiece
    through the mount, which took hours for 70k images.
    """
    given = (args.sequences_file, args.tabular_data_file, args.binary_data_file)
    files = dict(zip(PARQUET_FILES, given))
    parents = {path.resolve().parent for path in files.values()}
    together = len(parents) == 1 and all(path.name == name for name, path in files.items())
    logger.info("Reading image paths from %s", args.binary_data_file)
    image_paths = pq.read_table(args.binary_data_file, columns=["path"]).column("path").to_pylist()
    if together and not any(p.startswith("/gcs/") for p in image_paths):
        return parents.pop()
    if any(not path.startswith("/") for path in image_paths):
        raise SystemExit(
            "binary_data paths are relative, so the three Parquet files must sit together in the "
            f"export directory, next to binary_data/, named {', '.join(PARQUET_FILES)}"
        )
    stage = work / "export"
    stage.mkdir()
    for name, path in files.items():
        if name == "binary_data.parquet" and any(p.startswith("/gcs/") for p in image_paths):
            table = pq.read_table(path)
            local = download_images(image_paths, work / "images")
            pq.write_table(table.set_column(table.schema.get_field_index("path"), "path", [local]), stage / name)
        else:
            (stage / name).symlink_to(path.resolve())
    return stage


def check_components(args: argparse.Namespace) -> None:
    """Exit early when a named component never appears in the export (most likely a typo).

    Reads the Parquet files named by the args, so it can run before resolve_export_dir
    copies any images. Without it, the converter skips every sequence and fails vaguely.
    """
    cameras = set(
        pq.read_table(args.binary_data_file, columns=["component_name"])
        .column("component_name").to_pylist()
    )
    readings = {
        (row["component_name"], row["method_name"])
        for row in pq.read_table(
            args.tabular_data_file, columns=["component_name", "method_name"]
        ).to_pylist()
    }
    expected = [(args.arm, "EndPosition" if args.action_space == "ee" else "JointPositions")] + [(g, "DoCommand") for g in args.grippers]
    if args.action_source != "next_state":
        expected.append((args.action_source, "JointPositions"))
    missing = [c for c in args.cameras if c not in cameras]
    missing += [component for component, method in expected if (component, method) not in readings]
    if missing:
        present = sorted({f"{c} (GetImages)" for c in cameras} | {f"{c} ({m})" for c, m in readings})
        raise SystemExit(
            f"Components not found in the export: {', '.join(missing)}. Present: {', '.join(present)}"
        )


def shm_workers() -> list[str]:
    """lerobot-train flags for a small /dev/shm: Docker's 64 MB default kills DataLoader workers."""
    return ["--num_workers=0", "--persistent_workers=false"] if env.small_shm() else []
