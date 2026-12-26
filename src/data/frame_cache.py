"""Two-tier on-disk cache for the deterministic preprocessing prefix.

Stores the result of read → assemble → hitfinder → GCN so it runs once per
frame instead of once per frame per epoch. See
docs/superpowers/specs/2026-09-14-frame-cache-design.md.

Layout::

    <cache_root>/
    ├── cache_manifest.json
    └── <detector_dir_name>/
        ├── valid_mask.npy          # (H, W) bool, once per detector
        └── <cxi_stem>/
            ├── frames.npy          # (N, H, W) float16, read via mmap
            └── centroids.npz       # c_00000 ... c_0NNNN, each (Ni, 2) float32

Entries are keyed by ``(detector_dir_name, cxi_stem)`` rather than by absolute
path: the ``--stage-dir`` flag rewrites CXI paths to an NVMe copy, and
absolute-path keys would silently stop resolving.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import subprocess
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.preprocessing.normalize import GCN_EPSILON, LCN_EPSILON, LCN_WINDOW_DEFAULT
from src.preprocessing.pipeline import EDGE_EROSION_PX

CACHE_DTYPE = np.float16
MANIFEST_NAME = "cache_manifest.json"

# Bump whenever assembly *selection* logic changes (e.g. which detector uses
# which assembler) without changing any of the numeric params tracked below.
# The staleness keys hash geometry files and hitfinder/GCN/LCN constants, but
# not the code path that picks an assembler for a given detector_desc — a
# change there (like Jungfrau's _to_2d -> PADAssembler switch) would
# otherwise go undetected and old caches would keep serving frames built
# under the old selection logic.
PIPELINE_VERSION = 2
FRAMES_NAME = "frames.npy"
CENTROIDS_NAME = "centroids.npz"
VALID_MASK_NAME = "valid_mask.npy"
_OUT_OF_RESOURCES = (errno.EMFILE, errno.ENFILE, errno.ENOMEM)

# Geometry files whose contents change the assembled output. Hashed into the
# manifest so editing a .geom invalidates the cache.
GEOMETRY_DIR = Path(__file__).resolve().parents[1] / "preprocessing" / "data"

# PF8 settings that change centroid output. backend is included because
# different backends can produce different peak sets for the same parameters.
_HITFINDER_KEYS = (
    "backend",
    "pf8_threshold",
    "pf8_min_snr",
    "pf8_min_pix_count",
    "pf8_max_pix_count",
    "pf8_local_bg_radius",
    "pf8_min_res",
    "pf8_max_res",
    "pf8_use_saturated",
    # gpu_script_path is NOT listed here: its *contents*, not its path string,
    # determine the centroids it produces. build_manifest() hashes the file
    # instead (gpu_script_digest below), so in-place edits at the same path
    # are caught too.
    "gpu_device",
)


class CacheStaleError(RuntimeError):
    """The on-disk cache was built with different parameters than the caller uses."""


class CacheMissError(KeyError):
    """The requested frame is not present in any cache root."""


def centroid_key(frame_idx: int) -> str:
    """Name of the per-frame array inside centroids.npz."""
    return f"c_{frame_idx:05d}"


def cache_key(cxi_path: Path) -> tuple[str, str]:
    """(detector_dir_name, cxi_stem) — stable across NFS and NVMe-staged paths."""
    p = Path(cxi_path)
    return p.parent.name, p.stem


def entry_dir(root: Path, cxi_path: Path) -> Path:
    """Directory holding one CXI file's cached frames and centroids."""
    det, stem = cache_key(cxi_path)
    return Path(root) / det / stem


def _geometry_digest() -> dict[str, str]:
    """sha256 of every detector geometry file, keyed by filename.

    Content hashing rather than mtime: staging and rsync perturb mtimes without
    changing the geometry, and a false-positive stale error on a 469 GB cache is
    expensive.

    Only hashes files under GEOMETRY_DIR. Detectors whose geometry now comes
    from reborn's bundled loaders (e.g. Eiger4M's eiger4m_64_pad_geometry_list(),
    Jungfrau's jungfrau_8_pad_geometry_list()) are invisible to this digest —
    an update to reborn's bundled geometry data will not invalidate an
    existing cache. Bump PIPELINE_VERSION by hand if a reborn geometry update
    ever needs to force a rebuild.
    """
    digest: dict[str, str] = {}
    if not GEOMETRY_DIR.is_dir():
        return digest
    for f in sorted(GEOMETRY_DIR.iterdir()):
        if f.suffix in (".geom", ".json") and f.is_file():
            digest[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    return digest


def _git_sha() -> str:
    """Current commit, or 'unknown' outside a git checkout. Recorded, never compared."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def build_manifest(cfg: dict) -> dict:
    """Describe every input that changes cached bytes.

    Only manifest["params"] participates in staleness comparison. git_sha and
    created are provenance only — a new commit must not invalidate the cache.
    """
    hf = cfg.get("hitfinder", {})
    gpu_script_path = hf.get("gpu_script_path")
    gpu_script_digest = (
        hashlib.sha256(Path(gpu_script_path).read_bytes()).hexdigest()
        if gpu_script_path
        else None
    )
    params = {
        "hitfinder": {
            **{k: hf.get(k) for k in _HITFINDER_KEYS},
            "gpu_script_digest": gpu_script_digest,
        },
        "gcn_eps": GCN_EPSILON,
        "lcn_eps": LCN_EPSILON,
        "lcn_window": LCN_WINDOW_DEFAULT,
        "edge_erosion_px": EDGE_EROSION_PX,
        "cache_dtype": np.dtype(CACHE_DTYPE).name,
        "geometry": _geometry_digest(),
        "pipeline_version": PIPELINE_VERSION,
    }
    return {
        "params": params,
        "git_sha": _git_sha(),
        "created": datetime.now(timezone.utc).isoformat(),
    }


def write_manifest(cache_root: Path, cfg: dict) -> None:
    """Write the manifest. Call LAST so an interrupted build looks unbuilt."""
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root / MANIFEST_NAME).write_text(json.dumps(build_manifest(cfg), indent=2))


def _first_difference(want: dict, have: dict, prefix: str = "") -> str | None:
    """Name of the first differing key, depth-first. None when equal."""
    for key in sorted(set(want) | set(have)):
        path = f"{prefix}{key}"
        a, b = want.get(key), have.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            nested = _first_difference(a, b, prefix=f"{path}.")
            if nested is not None:
                return nested
        elif a != b:
            return f"{path} (cache={b!r}, config={a!r})"
    return None


def manifest_diff(cache_root: Path, cfg: dict) -> str | None:
    """First differing param key between cache_root's on-disk manifest and cfg.

    None when the manifest is missing (nothing to compare against) or every
    tracked param matches. Covers the full params dict — geometry, GCN/LCN
    constants, pipeline_version, and every hitfinder param including
    gpu_script_digest — so a hitfinder config change (not just a
    pipeline_version bump) is caught the same way. Shared by verify_manifest
    (training-time hard stop) and scripts/build_frame_cache.py (build-time
    abort on a would-be partial rebuild).
    """
    manifest_path = Path(cache_root) / MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    on_disk = json.loads(manifest_path.read_text()).get("params", {})
    return _first_difference(build_manifest(cfg)["params"], on_disk)


def verify_manifest(cache_root: Path, cfg: dict, shown: Path | None = None) -> None:
    """Raise CacheStaleError naming the first differing key.

    Fails loudly and early rather than letting a stale cache silently corrupt
    an experiment. `shown` names the cache in messages when `cache_root` is a
    descriptor path.
    """
    manifest_path = Path(cache_root) / MANIFEST_NAME
    shown = Path(cache_root) if shown is None else shown
    if not manifest_path.is_file():
        raise CacheStaleError(
            f"no manifest at {shown / MANIFEST_NAME}; build the cache with "
            "`python -m scripts.build_frame_cache` or pass --no-cache."
        )
    diff = manifest_diff(cache_root, cfg)
    if diff is not None:
        raise CacheStaleError(
            f"frame cache at {shown} is stale: {diff}. "
            "Rebuild the cache or pass --no-cache."
        )


#: Max distinct (root, det, stem) entries held open at once. Each entry owns a
#: memmap and an open NpzFile (real file descriptor). A long LODO fold touches
#: far more entries than this over its lifetime, so without a cap a single
#: worker's open-FD count grows unbounded and can hit the OS ulimit.
MAX_OPEN_CACHE_ENTRIES = 64


class FrameCache:
    """Resolve cached frames against an ordered list of roots (NVMe, then NFS).

    Handles are opened lazily inside get() and never in __init__, because
    DataLoader workers fork after construction (CLAUDE.md rule #4). A pid guard
    drops any handle inherited across a fork. Frame/centroid handles are kept
    in bounded LRU dicts (see MAX_OPEN_CACHE_ENTRIES) and explicitly closed on
    eviction so long runs don't exhaust file descriptors.

    `held` maps a root to an open descriptor of it: that root is then read through
    the descriptor, so a directory swapped in under its name is not read. Forked
    workers inherit the descriptor, which is closed with the cache.
    """

    def __init__(
        self,
        roots: Sequence[Path],
        max_open_entries: int = MAX_OPEN_CACHE_ENTRIES,
        held: dict[Path, int] | None = None,
    ) -> None:
        self._roots = [Path(r) for r in roots]
        self._held = dict(held or {})
        for fd in self._held.values():
            weakref.finalize(self, os.close, fd)
        self._pid = os.getpid()
        self._max_open_entries = max_open_entries
        self._frames: OrderedDict[tuple[str, str, str], np.ndarray] = OrderedDict()
        self._masks: dict[tuple[str, str], np.ndarray] = {}
        self._centroids: OrderedDict[tuple[str, str, str], np.lib.npyio.NpzFile] = (
            OrderedDict()
        )

    @property
    def roots(self) -> list[Path]:
        return list(self._roots)

    def _reset_if_forked(self) -> None:
        if os.getpid() != self._pid:
            # Handles inherited across a fork are not safely shared (and the
            # parent still owns/will close them) — drop references without
            # closing here.
            self._frames.clear()
            self._masks.clear()
            self._centroids.clear()
            self._pid = os.getpid()

    def _evict_lru(self) -> None:
        while len(self._frames) > self._max_open_entries:
            key, _ = self._frames.popitem(last=False)
            npz = self._centroids.pop(key, None)
            if npz is not None:
                npz.close()

    def _read_dir(self, root: Path) -> Path:
        fd = self._held.get(root)
        return root if fd is None else Path(f"/proc/self/fd/{fd}")

    def _mask(self, root: Path, det: str) -> np.ndarray:
        key = (str(root), det)
        mask = self._masks.get(key)
        if mask is None:
            mask = np.load(self._read_dir(root) / det / VALID_MASK_NAME)
            mask.setflags(write=False)  # shared across every frame of this detector
            self._masks[key] = mask
        return mask

    def get(
        self, cxi_path: Path, frame_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (gcn_frame float32, valid_mask bool read-only, centroids (N,2) float32).

        Raises:
            CacheMissError: The entry is absent from every root, or the entry
                exists but does not contain frame_idx (truncated build).
        """
        self._reset_if_forked()
        det, stem = cache_key(cxi_path)
        found_out_of_range = False
        for root in self._roots:
            entry = self._read_dir(root) / det / stem
            try:
                frames_path = entry / FRAMES_NAME
                if not frames_path.is_file():
                    continue

                key = (str(root), det, stem)
                cached_memmap = self._frames.get(key)
                memmap = (
                    cached_memmap
                    if cached_memmap is not None
                    else np.load(frames_path, mmap_mode="r")
                )
                if not 0 <= frame_idx < memmap.shape[0]:
                    # This root's copy is truncated/partial; a later root may have
                    # a complete copy of the same entry, so keep searching instead
                    # of failing on the first (possibly stale) match. Nothing was
                    # registered into self._frames/_centroids yet, so there is
                    # nothing to roll back.
                    found_out_of_range = True
                    continue

                # Load centroids before registering the memmap into self._frames
                # — if this raises, self._frames/_centroids are left untouched
                # instead of holding a frames entry with no matching centroids.
                cached_npz = self._centroids.get(key)
                npz = (
                    cached_npz
                    if cached_npz is not None
                    else np.load(entry / CENTROIDS_NAME)
                )

                if cached_memmap is None:
                    self._frames[key] = memmap
                    self._evict_lru()
                else:
                    self._frames.move_to_end(key)
                if cached_npz is None:
                    self._centroids[key] = npz
                else:
                    self._centroids.move_to_end(key)

                # Slicing a memmap and casting produces a fresh writable array, so
                # downstream in-place ops (fill_gaps_after_gcn) cannot touch the file.
                frame = np.asarray(memmap[frame_idx], dtype=np.float32)
                centroids = np.asarray(npz[centroid_key(frame_idx)], dtype=np.float32)
                return frame, self._mask(root, det), centroids
            # a damaged file can raise almost anything, e.g. TokenError
            except Exception as exc:
                if root == self._roots[-1]:
                    raise
                # the sync compares size and time, so it cannot see the damage
                delete_advice = (
                    "once no job uses the copy, "
                    f"delete {root / det / stem} and "
                    f"{root / det / VALID_MASK_NAME} by hand, then run "
                    "sbatch scripts/sync_frame_cache.sh."
                )
                if isinstance(exc, MemoryError):
                    # also raised for a damaged header that asks for a huge array
                    advice = (
                        "This job may be out of memory, which needs no action on "
                        "the files. If it repeats for the same files with memory "
                        f"to spare, treat them as damaged: {delete_advice}"
                    )
                elif getattr(exc, "errno", None) in _OUT_OF_RESOURCES:
                    advice = (
                        "This job is out of memory or file handles; the files "
                        "need no action."
                    )
                else:
                    advice = f"If these files are damaged, {delete_advice}"
                warnings.warn(
                    f"cannot read {det}/{stem} from {root} "
                    f"({type(exc).__name__}: {exc}); trying the next root. {advice}",
                    stacklevel=2,
                )

        if found_out_of_range:
            # Distinct from a normal "not staged yet" miss below: every root
            # that HAS this entry has an incomplete frames.npy. That means a
            # previously-successful build is now corrupt/truncated (aborted
            # write, disk-full, etc.), not an unstaged NVMe tier — callers
            # silently fall back to live compute on CacheMissError, so warn
            # here or this goes unnoticed.
            msg = (
                f"{det}/{stem} frame {frame_idx} out of range in every root "
                "that has this entry (all copies truncated/partial) — this "
                "indicates a corrupt/incomplete cache build, not an unstaged "
                "tier; consider rebuilding this entry: "
                + ", ".join(str(r) for r in self._roots)
            )
            warnings.warn(msg, stacklevel=2)
            raise CacheMissError(msg)
        raise CacheMissError(
            f"{det}/{stem} frame {frame_idx} not found in any of: "
            + ", ".join(str(r) for r in self._roots)
        )


def verify_cache_or_raise(frame_cache: FrameCache | None, cfg: dict) -> None:
    """Fail fast if the configured frame cache does not match this run's config.

    A tier with no manifest is skipped, not an error. But if *no* tier carries a
    manifest, the caller has pointed at a cache that was never built.
    """
    if frame_cache is None:
        return
    verified = 0
    for root in frame_cache.roots:
        # a held folder is checked through its descriptor, as it is read
        read_dir = frame_cache._read_dir(root)
        if (read_dir / MANIFEST_NAME).exists():
            verify_manifest(read_dir, cfg, shown=root)
            verified += 1
    if verified == 0:
        roots_desc = ", ".join(str(r) for r in frame_cache.roots)
        raise CacheStaleError(
            f"no cache manifest found in any configured root: {roots_desc} — "
            "each configured root exists as a directory but contains no "
            f"{MANIFEST_NAME} (e.g. an empty or stray directory). Has "
            "scripts/build_frame_cache.py been run for this root? Build the cache "
            "with scripts/build_frame_cache.py, or pass --no-cache to run without it."
        )


def local_cache_root(cache_cfg: dict) -> Path | None:
    """`cache.nvme_root` with environment variables (``$USER``) expanded."""
    value = cache_cfg.get("nvme_root")
    return Path(os.path.expandvars(value)) if value else None


def local_copy_dir(nvme_root: Path, manifest: bytes) -> Path:
    """The folder under `nvme_root` that holds the copy of this cache version."""
    return nvme_root / hashlib.sha256(manifest).hexdigest()[:12]


def private_dir_problem(info: os.stat_result) -> str | None:
    """Why a directory with this lstat result cannot be trusted, or None."""
    if not stat.S_ISDIR(info.st_mode):
        return "is not a directory"
    if info.st_uid != os.getuid():
        return "is owned by another user"
    if info.st_mode & 0o022:
        return "is writable by others"
    return None


def private_dir_remedy(problem: str, path: Path, holds_frames: bool = False) -> str:
    """What to do about a `private_dir_problem` of `path`.

    `holds_frames`: what others may have written there would be read as frames,
    so restoring the permissions is not enough.
    """
    if problem == "is writable by others" and not holds_frames:
        return f"Run: chmod go-w {path}"
    if problem in ("is not a directory", "is writable by others"):
        return f"Delete {path} by hand"
    return f"Have its owner remove {path}, or set another cache.nvme_root"


_RUN_SYNC = "Run scripts/sync_frame_cache.sh."


def _dir_refusal(
    info: os.stat_result, path: Path, holds_frames: bool = False
) -> str | None:
    """Why `path` must not be read and what to do about it, or None."""
    problem = private_dir_problem(info)
    if problem is None:
        return None
    remedy = private_dir_remedy(problem, path, holds_frames)
    text = f"{path} {problem}. {remedy}"
    # after a removal there is nothing to read until the next sync
    if remedy.startswith("Delete "):
        return f"{text}, then run scripts/sync_frame_cache.sh."
    return f"{text}."


def _held_copy_refusal(fd: int, copy: Path, manifest: bytes) -> str | None:
    """Why the opened version folder `copy` must not be read, or None."""
    refusal = _dir_refusal(os.fstat(fd), copy, holds_frames=True)
    if refusal:
        return refusal
    local = Path(f"/proc/self/fd/{fd}") / MANIFEST_NAME
    if not local.is_file():
        return f"no manifest (a sync is running or was interrupted). {_RUN_SYNC}"
    if local.read_bytes() != manifest:
        return f"its manifest differs from the one in cache.root. {_RUN_SYNC}"
    return None


def _open_local_copy(
    nvme_root: Path, root: Path | None
) -> tuple[Path | None, int | None, str | None]:
    """(folder to read, its open descriptor, None), or (None, None, why not)."""
    if "$" in str(nvme_root):
        return None, None, "unexpanded variable in cache.nvme_root. Set the variable."
    try:
        if not nvme_root.exists():
            return None, None, f"directory missing. {_RUN_SYNC}"
        # the volume is shared: anyone in its group could have put these there
        for directory in (nvme_root.parent, nvme_root):
            refusal = _dir_refusal(directory.lstat(), directory)
            if refusal:
                return None, None, refusal
        if root is None or not (root / MANIFEST_NAME).is_file():
            return (
                None,
                None,
                (
                    "cannot be checked: cache.root has no manifest. Check cache.root, "
                    "or build the cache with scripts/build_frame_cache.py."
                ),
            )
        manifest = (root / MANIFEST_NAME).read_bytes()
        copy = local_copy_dir(nvme_root, manifest)
        if not copy.exists():
            return (
                None,
                None,
                (
                    "no copy of this cache version "
                    f"(never synced, or rebuilt since the last sync). {_RUN_SYNC}"
                ),
            )
        refusal = _dir_refusal(copy.lstat(), copy, holds_frames=True)
        if refusal:
            return None, None, refusal
        # held open, so a directory swapped in under the same name is not read
        fd = os.open(copy, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            refusal = _held_copy_refusal(fd, copy, manifest)
        except OSError:
            os.close(fd)
            raise
    except OSError as exc:
        return None, None, f"cannot be read: {exc}. Check its permissions."
    if refusal:
        os.close(fd)
        return None, None, refusal
    return copy, fd, None


def frame_cache_from_cfg(cfg: dict) -> FrameCache | None:
    """Build a two-tier FrameCache from the `cache:` block of a run config.

    The local tier is the folder of `cache.nvme_root` made for the current
    manifest of `cache.root`. It is used only when it and the two directories
    above it can be trusted; otherwise a warning says why.

    Returns None when caching is disabled or no configured root exists on this
    node — callers treat None as "compute everything live", which is exactly the
    behaviour the pipeline had before the cache existed.
    """
    cache_cfg = cfg.get("cache") or {}
    if not cache_cfg.get("enabled", False):
        return None
    value = cache_cfg.get("root")
    root = Path(value) if value else None
    roots: list[Path] = []
    held: dict[Path, int] = {}
    local = local_cache_root(cache_cfg)
    if local is not None:
        copy, fd, refusal = _open_local_copy(local, root)
        if copy is not None and fd is not None:
            roots.append(copy)
            held[copy] = fd
        else:
            after = (
                "Reading from cache.root."
                if root is not None and root.is_dir()
                else "cache.root is not available either; frames are computed live."
            )
            warnings.warn(
                f"local frame cache {local} not used: {refusal} {after}",
                stacklevel=2,
            )
    if root is not None and root.is_dir():
        roots.append(root)
    if not roots:
        return None
    return FrameCache(roots, held=held)
