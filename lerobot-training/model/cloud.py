"""Cloud-job fixes for the Viam training script.

Viam cloud jobs read images through a slow /gcs mount, so they are copied to local disk;
the video codec is picked by testing which one encodes; misspelled components are caught
early; Docker's small /dev/shm is worked around; the GPU is logged up front.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import io
import json
import logging
import os
import shutil
import time
from pathlib import Path

import pyarrow.parquet as pq

logger = logging.getLogger("lerobot-training")

# Names the converter's load_export() requires, in Viam's argument order below.
PARQUET_FILES = ("sequences.parquet", "tabular_data.parquet", "binary_data.parquet")
# --vcodec auto tries these in order and uses the first that can actually encode here:
# lerobot's own auto picks NVENC whenever FFmpeg lists it, even where opening it fails.
VCODEC_CANDIDATES = ("h264_nvenc", "h264", "libsvtav1")
# Cloud Storage transfer-manager threads for copying /gcs/ images to local disk. A process pool
# hung on Viam, likely from forking after av, torch and google-auth had started threads.
DOWNLOAD_WORKERS = 24
DOWNLOAD_BATCH = 1000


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


def download_images(paths: list[str], dest: Path) -> list[str]:
    """Copy /gcs/<bucket>/<object> images to dest with the Cloud Storage transfer manager."""
    from google.cloud import storage
    from google.cloud.storage import transfer_manager

    try:
        client = storage.Client()
    except OSError:  # no project in the environment; downloads don't need one
        client = storage.Client(project="unused")
    logger.info("Copying %d images from /gcs as %s (project %s)",
                len(paths), type(client._credentials).__name__, client.project)
    dest.mkdir()
    local = [str(dest / f"{i:07d}{Path(p).suffix}") for i, p in enumerate(paths)]
    # One download without retries first: an auth or permission problem otherwise hides
    # behind per-file retries until a whole batch finishes, which can take an hour.
    _, _, bucket, name = paths[0].split("/", 3)
    probe = time.monotonic()
    client.bucket(bucket).blob(name).download_to_filename(local[0], timeout=30, retry=None)
    logger.info("Copied the first image in %.1fs", time.monotonic() - probe)
    buckets = {}
    start = time.monotonic()
    for k in range(0, len(paths), DOWNLOAD_BATCH):
        pairs = []
        for src, dst in zip(paths[k:k + DOWNLOAD_BATCH], local[k:k + DOWNLOAD_BATCH]):
            _, _, bucket, name = src.split("/", 3)
            if bucket not in buckets:
                buckets[bucket] = client.bucket(bucket)
            pairs.append((buckets[bucket].blob(name), dst))
        transfer_manager.download_many(
            pairs, max_workers=DOWNLOAD_WORKERS, worker_type=transfer_manager.THREAD, raise_exception=True
        )
        logger.info("Copied %d/%d images from /gcs in %ds", k + len(pairs), len(paths), time.monotonic() - start)
    return local


def choose_vcodec(requested: str) -> str:
    """Resolve auto to the first candidate codec that can encode a few frames here."""
    if requested != "auto":
        return requested
    import av
    import numpy as np

    for codec in VCODEC_CANDIDATES:
        try:
            with av.open(io.BytesIO(), mode="w", format="mp4") as out:
                stream = out.add_stream(codec, rate=10)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
                for _ in range(3):
                    out.mux(stream.encode(frame))
                out.mux(stream.encode())
        except Exception as exc:  # any failure means "not usable here"
            logger.info("Video codec %s unusable here: %s", codec, exc)
            continue
        logger.info("Video codec: %s", codec)
        return codec
    raise SystemExit("No usable video codec among " + ", ".join(VCODEC_CANDIDATES))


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
    method = "EndPosition" if args.action_space == "ee" else "JointPositions"
    expected = [(arm, method) for arm in args.arms] + [(g, "DoCommand") for g in args.grippers]
    if args.sensor:
        expected.append((args.sensor, "Readings"))
    if args.action_source != "next_state":
        expected.append((args.action_source, "JointPositions"))
    missing = [c for c in args.cameras if c not in cameras]
    missing += [component for component, method in expected if (component, method) not in readings]
    keys = None
    if args.sensor and (args.sensor, "Readings") in readings:
        keys = sensor_keys_seen(args)
        missing += [f"{args.sensor}.{k}" for k in [*args.state_keys, args.action_key] if k not in keys]
    if missing:
        present = sorted({f"{c} (GetImages)" for c in cameras} | {f"{c} ({m})" for c, m in readings})
        if keys is not None:
            present.append(f"{args.sensor} keys: {', '.join(sorted(keys))}")
        raise SystemExit(
            f"Components not found in the export: {', '.join(missing)}. Present: {', '.join(present)}"
        )


def sensor_keys_seen(args: argparse.Namespace) -> set[str]:
    """The keys the sensor's Readings carry; rows that aren't JSON or hold no dict are skipped, as the converter does."""
    table = pq.read_table(args.tabular_data_file, columns=["component_name", "method_name", "payload"])
    seen: set[str] = set()
    for row in table.to_pylist():
        if (row["component_name"], row["method_name"]) == (args.sensor, "Readings"):
            try:
                payload = json.loads(row["payload"])
            except (TypeError, ValueError):
                continue
            readings = payload.get("readings", payload) if isinstance(payload, dict) else None
            if isinstance(readings, dict):
                seen |= set(readings)
    return seen


SHM = Path("/dev/shm")


def shm_workers() -> list[str]:
    """lerobot-train flags for a small /dev/shm: Docker's 64 MB default kills DataLoader workers."""
    shm = shutil.disk_usage(SHM).total if SHM.exists() else 1 << 40  # macOS has no /dev/shm
    if shm >= 1 << 30:
        return []
    logger.warning("/dev/shm is only %d MiB: loading data in the main process (num_workers=0)", shm >> 20)
    os.environ.setdefault("NCCL_SHM_DISABLE", "1")  # multi-GPU: NCCL's buffers live in /dev/shm too
    return ["--num_workers=0", "--persistent_workers=false"]


def gpu_count_and_diagnostics() -> int:
    """Log the GPU (or why there is none) before the long conversion; return the count."""
    import torch

    # Logged first so a cloud job's device is visible before the long conversion step.
    if torch.cuda.is_available():
        logger.info("GPU available: %s", torch.cuda.get_device_name(0))
    else:
        logger.warning("No GPU available: training will run on CPU")
        try:
            ctypes.CDLL("libcuda.so.1")
            libcuda = "loads"
        except OSError as exc:
            libcuda = str(exc)
        logger.warning(
            "GPU diagnostics: torch CUDA %s, /dev/nvidia* %s, /usr/local/nvidia %s, LD_LIBRARY_PATH %s, libcuda.so.1 %s",
            torch.version.cuda,
            sorted(glob.glob("/dev/nvidia*")),
            sorted(str(p) for p in Path("/usr/local/nvidia").glob("*/*"))[:20],
            os.environ.get("LD_LIBRARY_PATH"),
            libcuda,
        )
    return torch.cuda.device_count()
