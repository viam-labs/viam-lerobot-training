"""viam:<org_id>/<model_name>@<version>: a Viam registry ML model package, used by --pretrained (base checkpoint) and --labels.

Viam training jobs set API_KEY / API_KEY_ID: an org-scoped key with the submitter's permissions."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

logger = logging.getLogger("lerobot-training")
PREFIX = "viam:"


def parse_ref(value: str) -> tuple[str, str, str]:
    if not value.startswith(PREFIX):
        raise SystemExit(f"{value!r}: expected viam:<org_id>/<model_name>@<version>")
    org, slash, rest = value[len(PREFIX):].partition("/")
    name, at, version = rest.partition("@")
    if not (org and slash and name and at and version):
        raise SystemExit(f"{value!r}: expected viam:<org_id>/<model_name>@<version>")
    return org, name, version


async def _package_url(org: str, name: str, version: str, key: str, key_id: str) -> tuple[str, dict]:
    from viam.app.viam_client import ViamClient
    from viam.proto.app.packages import GetPackageRequest, PackageServiceStub, PackageType
    from viam.rpc.dial import DialOptions

    client = await ViamClient.create_from_dial_options(DialOptions.with_api_key(key, key_id))
    try:
        stub = PackageServiceStub(client._channel)  # private attrs, as of viam-sdk 0.85 (no packages client)
        r = await stub.GetPackage(GetPackageRequest(id=f"{org}/{name}", version=version,
                                                    type=PackageType.PACKAGE_TYPE_ML_MODEL, include_url=True),
                                  metadata=client._metadata)
        # The URL is on app.viam.com and needs the same bearer token: without it the download is a 403.
        return r.package.url, {"Authorization": client._metadata["authorization"]}
    finally:
        client.close()


def package_url(org: str, name: str, version: str) -> tuple[str, dict]:
    """(download URL, request headers) for a registry ML model package. Neither may be logged."""
    key, key_id = os.environ.get("API_KEY"), os.environ.get("API_KEY_ID")
    if not (key and key_id):
        raise SystemExit("a viam:... package reference needs API_KEY and API_KEY_ID (Viam training jobs set them)")
    try:
        return asyncio.run(_package_url(org, name, version, key, key_id))
    except Exception as exc:  # noqa: BLE001 - any lookup failure stops the job before conversion
        raise SystemExit(f"cannot look up package {org}/{name}@{version}: {exc}") from exc


def checkpoint_dir(root: Path) -> Path:
    """The shallowest folder holding config.json (a tokenizer/ folder can hold its own)."""
    hits = sorted(root.rglob("config.json"), key=lambda p: len(p.relative_to(root).parts))
    if not hits:
        raise SystemExit(f"the package has no config.json under {root}")
    return hits[0].parent


def download_package(value: str, dest: Path, url_for=package_url) -> Path:
    """Download and unpack a viam:<org>/<name>@<version> ML model package; returns the unpack folder."""
    org, name, version = parse_ref(value)
    url, headers = url_for(org, name, version)
    if not url:
        raise SystemExit(f"package {org}/{name}@{version} returned no download URL")
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "package.tar.gz"
    try:  # messages never carry the URL or the headers: they hold credentials
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        with tarfile.open(archive) as tf:
            tf.extractall(dest / "pkg", filter="data")
    except (OSError, tarfile.TarError) as exc:
        raise SystemExit(f"cannot download or unpack {value}: {exc}") from exc
    archive.unlink()
    return dest / "pkg"


def resolve_pretrained(value: str | None, dest: Path, url_for=package_url) -> str | None:
    """A viam: reference becomes a local checkpoint folder; any other value is returned unchanged."""
    if not value or not value.startswith(PREFIX):
        return value
    path = checkpoint_dir(download_package(value, dest, url_for))
    logger.info("base checkpoint %s from %s", path, value)
    return str(path)
