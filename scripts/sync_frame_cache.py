#!/usr/bin/env python
"""Keep a persistent copy of the frame cache on a node's local NVMe.

Copies `cache.root` (the permanent cache) into a folder of `cache.nvme_root`
named after the manifest, so each build of the cache gets its own folder and the
sync of a new build leaves what running jobs read alone. Only files whose size or
modification time differ are copied. The local manifest is removed before files
are replaced and written back last, after the files have reached the disk, so an
interrupted copy is never read. A copy holding a file that `cache.root` no longer
has is refused and loses its manifest, so jobs stop reading it.

A `cache.root` holding a file newer than its manifest is refused before the copy
is touched: the builder writes the manifest last, so a rebuild is running or did
not finish.

Cache files and old version folders are never deleted: remove them by hand once
no job uses them. The destination and its parent must be real directories of this
user that nobody else can write to, given by a path without symlinks; the copy is
private to this user.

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
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from src.data.frame_cache import (
    MANIFEST_NAME,
    local_cache_root,
    local_copy_dir,
    private_dir_problem,
    private_dir_remedy,
)
from src.utils.config import load_config

MARKER_NAME = ".sfx_cache_sync.json"
LOCK_NAME = ".sync.lock"
COPY_JOBS = 8
COPY_CHUNK_BYTES = 16 * 1024**2
RESERVE_BYTES = 20 * 1024**3
# What a sync that has not finished writing its marker leaves behind.
_OWN_FILES = {LOCK_NAME, MARKER_NAME + ".tmp"}


class SyncError(RuntimeError):
    """The local copy was not brought up to date."""


@dataclass
class SyncResult:
    path: Path
    copied: int
    copied_bytes: int


def _new_file(path: Path) -> BinaryIO:
    """Open `path` as a new file, never through an existing link."""
    path.unlink(missing_ok=True)
    return open(path, "xb")


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with _new_file(tmp) as handle:
        handle.write(data)
    os.replace(tmp, path)


def _require_private(
    info: os.stat_result, path: Path, holds_frames: bool = False
) -> None:
    problem = private_dir_problem(info)
    if problem:
        remedy = private_dir_remedy(problem, path, holds_frames)
        raise SyncError(f"{path} {problem}. {remedy} and rerun.")


def _check_manifest(src: Path) -> None:
    path = src / MANIFEST_NAME
    if not path.is_file():
        raise SyncError(f"no {MANIFEST_NAME} in {src}; build the cache first")
    try:
        json.loads(path.read_bytes())["params"]
    except (ValueError, KeyError, TypeError) as exc:
        raise SyncError(f"{path} is not a cache manifest") from exc


def _fail(exc: OSError) -> None:
    raise exc


def _walk_cache(top: Path) -> Iterator[tuple[Path, list[str], list[str]]]:
    """os.walk over the cache files under `top`, without half-built ones."""
    # without onerror a directory that cannot be listed is silently left out
    for directory, subdirs, names in os.walk(top, onerror=_fail):
        subdirs[:] = sorted(d for d in subdirs if not d.endswith(".tmp"))
        yield Path(directory), subdirs, sorted(
            n
            for n in names
            if n != MANIFEST_NAME and not n.startswith(".")
            # the builder writes the mask through a `.tmp.npy` name
            and not n.endswith((".tmp", ".tmp.npy"))
        )


def _source_files(src: Path) -> list[Path]:
    """Relative paths of every cache file."""
    files: list[Path] = []
    for directory, subdirs, names in _walk_cache(src):
        for name in subdirs + names:
            path = directory / name
            if path.is_symlink():
                raise SyncError(f"{path} is a symlink; only plain files are copied")
        files.extend((directory / n).relative_to(src) for n in names)
    if not files:
        raise SyncError(f"no cache files in {src}")
    return files


def _is_current(source: Path, target: Path) -> bool:
    try:
        have = target.lstat()
    except FileNotFoundError:
        return False
    want = source.stat()
    return (want.st_size, int(want.st_mtime)) == (have.st_size, int(have.st_mtime))


def _check_marker(root: Path, dst: Path, marker: dict) -> None:
    """Refuse a destination holding anything other than a copy of this cache."""
    remedy = f"Delete {dst} by hand and rerun."
    path = root / MARKER_NAME
    # listed first: a marker written in between is then seen by the test below
    names = {p.name for p in root.iterdir()}
    if not path.is_file():
        if names - _OWN_FILES:
            raise SyncError(
                f"{dst} is not empty and was not made by this script. {remedy}"
            )
        return
    try:
        source = json.loads(path.read_text())["source"]
    except (ValueError, KeyError, TypeError) as exc:
        raise SyncError(f"{dst / MARKER_NAME} is damaged. {remedy}") from exc
    if source != marker["source"]:
        raise SyncError(f"{dst} is a copy of {source}. {remedy}")


def _copy_one(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    try:
        with open(source, "rb") as reader:
            before = os.fstat(reader.fileno())
            with _new_file(tmp) as writer:
                shutil.copyfileobj(reader, writer, COPY_CHUNK_BYTES)
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise SyncError(f"{source} changed during the copy; run again")
        # the source's time from before the copy is what the next sync compares with
        os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(tmp, target)
    except BaseException:
        # a leftover would count against the space check of the next run
        tmp.unlink(missing_ok=True)
        raise


def _require_finished_build(src: Path, files: list[Path]) -> None:
    """Refuse a source whose manifest does not cover all of its files."""
    written = (src / MANIFEST_NAME).stat().st_mtime_ns
    newer = [r for r in files if (src / r).stat().st_mtime_ns > written]
    if newer:
        raise SyncError(
            f"{len(newer)} file(s), e.g. {src / newer[0]}, are newer than "
            f"{src / MANIFEST_NAME}: a rebuild is running or did not finish. "
            "If it is still running, let it finish. If it stopped, re-run the same "
            "build command (keeping --overwrite if it had it). Then run the sync "
            "again."
        )


def _sync_locked(src: Path, root: Path, dst: Path, marker: dict) -> SyncResult:
    _check_marker(root, dst, marker)
    if not (root / MARKER_NAME).is_file():
        _write_atomic(root / MARKER_NAME, json.dumps(marker).encode())

    # read under the lock: a rebuild may have finished while waiting for it
    manifest = (src / MANIFEST_NAME).read_bytes()
    files = _source_files(src)
    _require_finished_build(src, files)
    copy, shown = local_copy_dir(root, manifest), local_copy_dir(dst, manifest)
    copy.mkdir(exist_ok=True)
    _require_private(copy.lstat(), shown, holds_frames=True)

    local_manifest = copy / MANIFEST_NAME
    gone = sorted(
        {(d / n).relative_to(copy) for d, _, names in _walk_cache(copy) for n in names}
        - set(files)
    )
    if gone:
        # not deleted here: without its manifest the copy is simply not read
        local_manifest.unlink(missing_ok=True)
        raise SyncError(
            f"{shown} has {len(gone)} file(s) that are no longer in {src}, e.g. "
            f"{gone[0]}. If the cache is being rebuilt, rerun afterwards; otherwise "
            f"delete {shown} by hand and rerun."
        )

    stale = [r for r in files if not _is_current(src / r, copy / r)]
    if stale:
        # before anything that can fail: these files must not pass as current
        local_manifest.unlink(missing_ok=True)
    elif local_manifest.is_file() and local_manifest.read_bytes() == manifest:
        return SyncResult(shown, 0, 0)

    need = sum((src / r).stat().st_size for r in stale)
    free = shutil.disk_usage(copy).free
    if stale and free < need + RESERVE_BYTES:
        raise SyncError(
            f"{dst} has {free / 1e9:.0f} GB free; {need / 1e9:.0f} GB plus a "
            f"{RESERVE_BYTES / 1e9:.0f} GB reserve are needed. Old version folders "
            "there can be deleted by hand."
        )

    print(f"[sync] copying {len(stale)} files, {need / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=COPY_JOBS) as pool:
        # list() re-raises the first failed copy
        list(pool.map(lambda rel: _copy_one(src / rel, copy / rel), stale))

    # the manifest must not reach the disk ahead of the files it vouches for
    os.sync()
    # a builder may have replaced an entry while it was being copied
    _require_finished_build(src, files)
    # last: a rebuild that finished before the check above has a new manifest
    if (src / MANIFEST_NAME).read_bytes() != manifest:
        raise SyncError(f"{src / MANIFEST_NAME} changed during the copy; run again")
    _write_atomic(local_manifest, manifest)
    return SyncResult(shown, len(stale), need)


def _open_destination(dst: Path) -> int:
    """Create `dst` if needed, inside its checked parent, and return it open."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(dst.parent, flags)
    try:
        _require_private(os.fstat(parent), dst.parent)
        try:
            os.mkdir(dst.name, dir_fd=parent)
        except FileExistsError:
            found = os.stat(dst.name, dir_fd=parent, follow_symlinks=False)
            _require_private(found, dst)
        return os.open(dst.name, flags, dir_fd=parent)
    finally:
        os.close(parent)


def sync(src: Path, dst: Path) -> SyncResult:
    """Bring the copy of the cache at `src` up to date under `dst`, or raise SyncError."""
    src, dst = Path(src), Path(dst)
    if "$" in str(dst):
        raise SyncError(f"unexpanded variable in destination {dst}")

    old_umask = os.umask(0o077)  # nobody else may read or change the copy
    try:
        _check_manifest(src)
        marker = {"source": str(src.resolve())}
        # the volume is group-writable: a link higher up would let its owner
        # choose where the copy lands
        if os.path.realpath(dst.parent) != os.path.abspath(dst.parent):
            raise SyncError(f"{dst.parent} goes through a symlink; give the real path")
        dst.parent.mkdir(parents=True, exist_ok=True)
        # held open and reached through /proc, so a directory swapped in under
        # the same name is never written to
        fd = _open_destination(dst)
        try:
            _require_private(os.fstat(fd), dst)
            root = Path(f"/proc/self/fd/{fd}")
            # before the lock file, so a foreign directory is left untouched
            _check_marker(root, dst, marker)
            os.fchmod(fd, 0o700)
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
            lock = os.open(root / LOCK_NAME, flags, 0o600)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
                return _sync_locked(src, root, dst, marker)
            finally:
                os.close(lock)
        finally:
            os.close(fd)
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
        print(f"[sync] copied {result.copied} files to {result.path}")
    else:
        print(f"[sync] {result.path} is current, no files copied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
