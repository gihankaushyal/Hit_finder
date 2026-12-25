#!/usr/bin/env python
"""Keep a persistent copy of the frame cache on a node's local NVMe.

Copies `cache.root` (the permanent cache) to `cache.nvme_root`, only the files
whose size or modification time differ. The local manifest is removed before
files are replaced and written back last, so an interrupted copy is never read.

The destination directory is never cleaned: when it holds something this script
did not put there, or a copy of another cache or other preprocessing parameters,
it refuses and the directory has to be deleted by hand.

Usage:
    python -m scripts.sync_frame_cache --config configs/ssl/mae_finetune.yaml
    sbatch scripts/sync_frame_cache.sh
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from src.data.frame_cache import MANIFEST_NAME, local_cache_root
from src.utils.config import load_config

MARKER_NAME = ".sfx_cache_sync.json"
LOCK_NAME = ".sync.lock"
COPY_JOBS = 8
RESERVE_BYTES = 20 * 1024**3
# What a sync that has not finished writing its marker leaves behind.
_OWN_FILES = {LOCK_NAME, MARKER_NAME + ".tmp"}


class SyncError(RuntimeError):
    """The local copy was not brought up to date."""


@dataclass
class SyncResult:
    copied: int
    copied_bytes: int


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _source_files(src: Path) -> list[Path]:
    """Relative paths of every cache file, without half-built `.tmp` entries."""
    files = []
    for directory, subdirs, names in os.walk(src):
        subdirs[:] = sorted(d for d in subdirs if not d.endswith(".tmp"))
        for name in sorted(names):
            if name == MANIFEST_NAME or name.startswith(".") or name.endswith(".tmp"):
                continue
            files.append((Path(directory) / name).relative_to(src))
    return files


def _is_current(source: Path, target: Path) -> bool:
    try:
        have = target.stat()
    except FileNotFoundError:
        return False
    want = source.stat()
    return (want.st_size, int(want.st_mtime)) == (have.st_size, int(have.st_mtime))


def _check_marker(dst: Path, marker: dict) -> None:
    """Refuse a destination holding anything other than a copy of this cache."""
    remedy = f"Delete {dst} by hand and rerun."
    path = dst / MARKER_NAME
    if not path.is_file():
        if any(p.name not in _OWN_FILES for p in dst.iterdir()):
            raise SyncError(
                f"{dst} is not empty and was not made by this script. {remedy}"
            )
        return
    have = json.loads(path.read_text())
    if have.get("source") != marker["source"]:
        raise SyncError(f"{dst} is a copy of {have.get('source')}. {remedy}")
    if have.get("params") != marker["params"]:
        raise SyncError(
            f"{dst} holds a cache built with other preprocessing parameters. {remedy}"
        )


def _copy_one(src: Path, dst: Path, rel: Path) -> None:
    target = dst / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copy2(src / rel, tmp)
    os.replace(tmp, target)


def _sync_locked(src: Path, dst: Path, manifest: bytes, marker: dict) -> SyncResult:
    _check_marker(dst, marker)
    if not (dst / MARKER_NAME).is_file():
        _write_atomic(dst / MARKER_NAME, json.dumps(marker).encode())

    stale = [r for r in _source_files(src) if not _is_current(src / r, dst / r)]
    local_manifest = dst / MANIFEST_NAME
    if (
        not stale
        and local_manifest.is_file()
        and local_manifest.read_bytes() == manifest
    ):
        return SyncResult(0, 0)

    need = sum((src / r).stat().st_size for r in stale)
    free = shutil.disk_usage(dst).free
    if stale and free < need + RESERVE_BYTES:
        raise SyncError(
            f"{dst} has {free / 1e9:.0f} GB free; {need / 1e9:.0f} GB plus a "
            f"{RESERVE_BYTES / 1e9:.0f} GB reserve are needed"
        )

    local_manifest.unlink(missing_ok=True)
    print(f"[sync] copying {len(stale)} files, {need / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=COPY_JOBS) as pool:
        # list() re-raises the first failed copy
        list(pool.map(lambda rel: _copy_one(src, dst, rel), stale))

    if (src / MANIFEST_NAME).read_bytes() != manifest:
        raise SyncError(f"{src / MANIFEST_NAME} changed during the copy; run again")
    _write_atomic(local_manifest, manifest)
    return SyncResult(len(stale), need)


def sync(src: Path, dst: Path) -> SyncResult:
    """Bring `dst` up to date with the cache at `src`, or raise SyncError."""
    src, dst = Path(src), Path(dst)
    if not (src / MANIFEST_NAME).is_file():
        raise SyncError(f"no {MANIFEST_NAME} in {src}; build the cache first")
    if "$" in str(dst):
        raise SyncError(f"unexpanded variable in destination {dst}")
    if dst.exists() and dst.stat().st_uid != os.getuid():
        raise SyncError(f"{dst} is owned by another user")

    old_umask = os.umask(0o027)  # group members can read the copy, not change it
    try:
        manifest = (src / MANIFEST_NAME).read_bytes()
        marker = {
            "source": str(src.resolve()),
            "params": json.loads(manifest)["params"],
        }
        dst.mkdir(parents=True, exist_ok=True)
        # checked before the lock file so a foreign directory is left untouched
        _check_marker(dst, marker)
        with open(dst / LOCK_NAME, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _sync_locked(src, dst, manifest, marker)
    except OSError as exc:
        raise SyncError(str(exc)) from exc
    finally:
        os.umask(old_umask)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dst", help="destination, instead of cache.nvme_root")
    args = parser.parse_args(argv)

    cache_cfg = load_config(args.config).get("cache") or {}
    dst = Path(args.dst) if args.dst else local_cache_root(cache_cfg)
    if not cache_cfg.get("root") or dst is None:
        print(
            "[sync] ABORT: cache.root and cache.nvme_root are needed", file=sys.stderr
        )
        return 1
    try:
        result = sync(Path(cache_cfg["root"]), dst)
    except SyncError as exc:
        print(f"[sync] ABORT: {exc}", file=sys.stderr)
        return 1
    if result.copied:
        print(f"[sync] copied {result.copied} files to {dst}")
    else:
        print(f"[sync] {dst} is current, no files copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
