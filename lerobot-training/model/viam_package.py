"""viam:<org_id>/<model_name>@<version>: a Viam registry ML model package, used by --pretrained (the base checkpoint).

Viam training jobs set API_KEY / API_KEY_ID: an org-scoped key with the submitter's permissions."""

from __future__ import annotations

import logging
from pathlib import Path

from viam_training_kit.registry import PREFIX, download_package, package_url, parse_ref  # noqa: F401

logger = logging.getLogger("lerobot-training")


def checkpoint_dir(root: Path) -> Path:
    """The shallowest folder holding config.json (a tokenizer/ folder can hold its own)."""
    hits = sorted(root.rglob("config.json"), key=lambda p: len(p.relative_to(root).parts))
    if not hits:
        raise SystemExit(f"the package has no config.json under {root}")
    return hits[0].parent


def resolve_pretrained(value: str | None, dest: Path, url_for=package_url) -> str | None:
    """A viam: reference becomes a local checkpoint folder; any other value is returned unchanged."""
    if not value or not value.startswith(PREFIX):
        return value
    path = checkpoint_dir(download_package(value, dest, url_for))
    logger.info("base checkpoint %s from %s", path, value)
    return str(path)
