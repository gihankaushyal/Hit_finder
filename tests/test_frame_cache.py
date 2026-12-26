"""Tests for the _compute_gcn_frame / _load_gcn_frame split (Task 1 of frame-cache plan).

Uses a synthetic CXI fixture (h5py) — no real detector data required. Same
fixture style as tests/test_asymmetric_dataset.py.
"""

from __future__ import annotations

import errno
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from src.data.dataset import _compute_gcn_frame, _load_gcn_frame
from src.hitfinders import MockHitfinder

H, W = 512, 512
N_FRAMES = 4
LABEL_KEY = "entry_1/labels/hit"
DATA_KEY = "entry_1/data_1/data"
needs_non_root = pytest.mark.skipif(os.getuid() == 0, reason="root ignores chmod 0")


@pytest.fixture(scope="module")
def synthetic_cxi(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a tiny 4-frame CXI file with detector/geometry metadata."""
    tmp = tmp_path_factory.mktemp("data")
    path = tmp / "synthetic.cxi"
    rng = np.random.default_rng(0)
    frames = rng.random((N_FRAMES, H, W)).astype(np.float32)
    labels = np.array([1, 1, 0, 0], dtype=np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset(DATA_KEY, data=frames)
        f.create_dataset(LABEL_KEY, data=labels)
        det_grp = f.require_group("entry_1/instrument_1/detector_1")
        det_grp.create_dataset("description", data=np.bytes_(b"Jungfrau 4M"))
        det_grp.create_dataset("distance", data=np.float64(0.1))
        det_grp.create_dataset("x_pixel_size", data=np.float64(1e-4))
        src_grp = f.require_group("entry_1/instrument_1/source_1")
        src_grp.create_dataset("wavelength", data=np.float64(1.3e-10))
    return path


def test_compute_gcn_frame_exists_and_is_callable() -> None:
    """_compute_gcn_frame must be importable from src.data.dataset (no ImportError)."""
    assert callable(_compute_gcn_frame)


def test_load_gcn_frame_delegates_to_compute_gcn_frame(synthetic_cxi: Path) -> None:
    """_load_gcn_frame must now be a thin wrapper producing identical output to
    calling _compute_gcn_frame directly with the same arguments."""
    hitfinder = MockHitfinder()

    args_load = (synthetic_cxi, 0, "Jungfrau 4M", {}, hitfinder, [None])
    args_compute = (synthetic_cxi, 0, "Jungfrau 4M", {}, hitfinder, [None])

    frame_load, mask_load, centroids_load = _load_gcn_frame(*args_load)
    frame_compute, mask_compute, centroids_compute = _compute_gcn_frame(*args_compute)

    np.testing.assert_array_equal(frame_load, frame_compute)
    np.testing.assert_array_equal(mask_load, mask_compute)
    np.testing.assert_array_equal(centroids_load, centroids_compute)


# ---------------------------------------------------------------------------
# FrameCache + manifest
# ---------------------------------------------------------------------------

from src.data.frame_cache import (  # noqa: E402
    CACHE_DTYPE,
    CENTROIDS_NAME,
    MANIFEST_NAME,
    VALID_MASK_NAME,
    CacheMissError,
    CacheStaleError,
    FrameCache,
    build_manifest,
    cache_key,
    entry_dir,
    frame_cache_from_cfg,
    local_copy_dir,
    verify_cache_or_raise,
    verify_manifest,
    write_manifest,
)

CFG = {
    "hitfinder": {
        "backend": "pf8",
        "pf8_threshold": 800.0,
        "pf8_min_snr": 5.0,
        "pf8_min_pix_count": 2,
        "pf8_max_pix_count": 200,
        "pf8_local_bg_radius": 3,
        "pf8_min_res": 0,
        "pf8_max_res": 0,
        "pf8_use_saturated": False,
    }
}


def _write_cache_entry(
    root: Path, det: str, stem: str, frames: np.ndarray, centroids: list[np.ndarray]
) -> None:
    """Write one detector's mask and one CXI entry into a cache root."""
    (root / det).mkdir(parents=True, exist_ok=True)
    np.save(root / det / "valid_mask.npy", np.ones(frames.shape[1:], dtype=bool))
    d = root / det / stem
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "frames.npy", frames.astype(CACHE_DTYPE))
    np.savez(
        d / "centroids.npz",
        **{f"c_{i:05d}": c.astype(np.float32) for i, c in enumerate(centroids)},
    )


def test_cache_key_uses_parent_dir_and_stem(tmp_path: Path) -> None:
    """Keys are (detector_dir_name, cxi_stem) so NFS and NVMe paths collide."""
    nfs = tmp_path / "production" / "agipd_20k" / "compressed_000.cxi"
    nvme = tmp_path / "stage" / "agipd_20k" / "compressed_000.cxi"
    assert cache_key(nfs) == ("agipd_20k", "compressed_000")
    assert cache_key(nfs) == cache_key(nvme)


def test_entry_dir_layout(tmp_path: Path) -> None:
    p = tmp_path / "agipd_20k" / "compressed_007.cxi"
    assert entry_dir(tmp_path / "cache", p) == (
        tmp_path / "cache" / "agipd_20k" / "compressed_007"
    )


def test_get_returns_frame_mask_centroids(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    frames = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    cents = [np.array([[1.0, 2.0]], np.float32) for _ in range(3)]
    _write_cache_entry(root, "agipd_20k", "compressed_000", frames, cents)

    fc = FrameCache([root])
    frame, mask, cent = fc.get(tmp_path / "agipd_20k" / "compressed_000.cxi", 1)
    assert frame.dtype == np.float32
    np.testing.assert_allclose(frame, frames[1].astype(CACHE_DTYPE), rtol=0, atol=0.5)
    assert mask.shape == (4, 5) and mask.all()
    np.testing.assert_array_equal(cent, cents[1])


def test_first_root_wins(tmp_path: Path) -> None:
    """NVMe tier shadows the NFS tier for the same entry."""
    nvme, nfs = tmp_path / "nvme", tmp_path / "nfs"
    a = np.full((2, 4, 4), 1.0, np.float32)
    b = np.full((2, 4, 4), 9.0, np.float32)
    cents = [np.zeros((0, 2), np.float32)] * 2
    _write_cache_entry(nvme, "agipd_20k", "c0", a, cents)
    _write_cache_entry(nfs, "agipd_20k", "c0", b, cents)

    fc = FrameCache([nvme, nfs])
    frame, _, _ = fc.get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    assert frame[0, 0] == pytest.approx(1.0)


def test_falls_through_to_second_root(tmp_path: Path) -> None:
    """A partially staged NVMe tier is normal — missing entries resolve on NFS."""
    nvme, nfs = tmp_path / "nvme", tmp_path / "nfs"
    nvme.mkdir()
    frames = np.full((2, 4, 4), 7.0, np.float32)
    _write_cache_entry(
        nfs, "agipd_20k", "c0", frames, [np.zeros((0, 2), np.float32)] * 2
    )

    fc = FrameCache([nvme, nfs])
    frame, _, _ = fc.get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    assert frame[0, 0] == pytest.approx(7.0)


def test_total_miss_raises_cache_miss_error(tmp_path: Path) -> None:
    fc = FrameCache([tmp_path / "nvme", tmp_path / "nfs"])
    with pytest.raises(CacheMissError):
        fc.get(tmp_path / "agipd_20k" / "nope.cxi", 0)


def test_frame_index_out_of_range_raises_cache_miss_error(tmp_path: Path) -> None:
    """A truncated entry must miss loudly, not return the wrong frame."""
    root = tmp_path / "cache"
    _write_cache_entry(
        root,
        "agipd_20k",
        "c0",
        np.zeros((2, 4, 4), np.float32),
        [np.zeros((0, 2), np.float32)] * 2,
    )
    fc = FrameCache([root])
    with pytest.raises(CacheMissError):
        fc.get(tmp_path / "agipd_20k" / "c0.cxi", 5)


def test_returned_mask_is_read_only(tmp_path: Path) -> None:
    """The per-detector mask is shared across calls, so callers must not mutate it."""
    root = tmp_path / "cache"
    _write_cache_entry(
        root,
        "agipd_20k",
        "c0",
        np.zeros((1, 4, 4), np.float32),
        [np.zeros((0, 2), np.float32)],
    )
    fc = FrameCache([root])
    _, mask, _ = fc.get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    with pytest.raises(ValueError):
        mask[0, 0] = False


def test_manifest_roundtrip_verifies(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    write_manifest(root, CFG)
    verify_manifest(root, CFG)  # must not raise


def test_manifest_detects_changed_pf8_param(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    write_manifest(root, CFG)
    changed = {"hitfinder": dict(CFG["hitfinder"], pf8_threshold=900.0)}
    with pytest.raises(CacheStaleError, match="pf8_threshold"):
        verify_manifest(root, changed)


def test_manifest_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CacheStaleError, match="no manifest"):
        verify_manifest(tmp_path / "empty", CFG)


def test_manifest_git_sha_is_recorded_but_not_compared(tmp_path: Path) -> None:
    """A new commit must not invalidate a 469 GB cache."""
    root = tmp_path / "cache"
    root.mkdir()
    write_manifest(root, CFG)
    import json

    m = json.loads((root / "cache_manifest.json").read_text())
    assert "git_sha" in m
    m["git_sha"] = "deadbeef"
    (root / "cache_manifest.json").write_text(json.dumps(m))
    verify_manifest(root, CFG)  # must not raise


def test_build_manifest_includes_pipeline_constants() -> None:
    params = build_manifest(CFG)["params"]
    assert params["lcn_window"] == 9
    assert params["lcn_eps"] == pytest.approx(1e-2)
    assert params["edge_erosion_px"] == 2
    assert params["cache_dtype"] == "float16"


class TestPipelineVersion:
    """PIPELINE_VERSION covers assembler-*selection* logic, which the other
    staleness keys (geometry hashes, hitfinder/GCN/LCN constants) don't —
    e.g. Jungfrau's _to_2d -> PADAssembler switch changed no hashed param."""

    def test_manifest_includes_pipeline_version(self) -> None:
        from src.data.frame_cache import PIPELINE_VERSION

        params = build_manifest(CFG)["params"]
        assert params["pipeline_version"] == PIPELINE_VERSION

    def test_pipeline_version_bump_triggers_staleness(self, tmp_path: Path) -> None:
        root = tmp_path / "cache"
        root.mkdir()
        write_manifest(root, CFG)

        import json

        m = json.loads((root / "cache_manifest.json").read_text())
        m["params"]["pipeline_version"] += 1
        (root / "cache_manifest.json").write_text(json.dumps(m))

        with pytest.raises(CacheStaleError, match="pipeline_version"):
            verify_manifest(root, CFG)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def test_builder_writes_readable_entry(synthetic_cxi: Path, tmp_path: Path) -> None:
    """Building one CXI produces an entry FrameCache.get() can read back."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.build_frame_cache import build_one_cxi

    root = tmp_path / "cache"
    n = build_one_cxi(synthetic_cxi, root, CFG, backend="mock")
    assert n == N_FRAMES

    fc = FrameCache([root])
    frame, mask, cent = fc.get(synthetic_cxi, 0)
    assert frame.shape == (H, W)
    assert mask.shape == (H, W)
    assert cent.ndim == 2 and cent.shape[1] == 2


def test_builder_is_atomic_no_tmp_left_behind(
    synthetic_cxi: Path, tmp_path: Path
) -> None:
    """No .tmp directory survives a successful build."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.build_frame_cache import build_one_cxi

    root = tmp_path / "cache"
    build_one_cxi(synthetic_cxi, root, CFG, backend="mock")
    assert not list(root.rglob("*.tmp"))


def test_builder_matches_live_pipeline(synthetic_cxi: Path, tmp_path: Path) -> None:
    """Cached frame equals _compute_gcn_frame output within fp16 tolerance.

    This is the bit-exactness gate for the builder: mask and centroids must
    match exactly; the frame only loses fp16 precision.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.build_frame_cache import build_one_cxi

    root = tmp_path / "cache"
    build_one_cxi(synthetic_cxi, root, CFG, backend="mock")
    fc = FrameCache([root])

    for idx in range(N_FRAMES):
        want_f, want_m, want_c = _compute_gcn_frame(
            synthetic_cxi, idx, "Jungfrau 4M", {}, MockHitfinder(), [None]
        )
        got_f, got_m, got_c = fc.get(synthetic_cxi, idx)
        np.testing.assert_array_equal(got_m, want_m)
        np.testing.assert_array_equal(got_c, want_c)
        scale = max(float(np.abs(want_f).max()), 1e-6)
        assert np.abs(got_f - want_f).max() / scale < 1e-3


# ---------------------------------------------------------------------------
# Dataset integration
# ---------------------------------------------------------------------------


def test_load_gcn_frame_uses_cache_when_present(
    synthetic_cxi: Path, tmp_path: Path
) -> None:
    """A cache hit returns the cached bytes, not a recomputed frame."""
    root = tmp_path / "cache"
    sentinel = np.full((H, W), 3.5, dtype=np.float32)
    det, stem = cache_key(synthetic_cxi)
    _write_cache_entry(
        root,
        det,
        stem,
        np.repeat(sentinel[None], N_FRAMES, axis=0),
        [np.array([[7.0, 8.0]], np.float32)] * N_FRAMES,
    )

    fc = FrameCache([root])
    frame, _, cent = _load_gcn_frame(
        synthetic_cxi, 0, "Jungfrau 4M", {}, MockHitfinder(), [None], frame_cache=fc
    )
    assert frame[0, 0] == pytest.approx(3.5)
    np.testing.assert_array_equal(cent, np.array([[7.0, 8.0]], np.float32))


def test_load_gcn_frame_falls_back_on_miss(synthetic_cxi: Path, tmp_path: Path) -> None:
    """An empty cache must not raise — it recomputes."""
    fc = FrameCache([tmp_path / "empty"])
    cached = _load_gcn_frame(
        synthetic_cxi, 0, "Jungfrau 4M", {}, MockHitfinder(), [None], frame_cache=fc
    )
    live = _compute_gcn_frame(
        synthetic_cxi, 0, "Jungfrau 4M", {}, MockHitfinder(), [None]
    )
    np.testing.assert_array_equal(cached[0], live[0])


def test_cache_centroids_discarded_when_hitfinder_is_none(
    synthetic_cxi: Path, tmp_path: Path
) -> None:
    """MAE pretraining passes hitfinder=None and must still see zero centroids.

    The cache always stores real centroids; returning them here would silently
    change pretraining behaviour.
    """
    root = tmp_path / "cache"
    det, stem = cache_key(synthetic_cxi)
    _write_cache_entry(
        root,
        det,
        stem,
        np.zeros((N_FRAMES, H, W), np.float32),
        [np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)] * N_FRAMES,
    )
    fc = FrameCache([root])
    _, _, cent = _load_gcn_frame(
        synthetic_cxi, 0, "Jungfrau 4M", {}, None, [None], frame_cache=fc
    )
    assert cent.shape == (0, 2)


def test_asymmetric_dataset_getitem_equivalent_with_cache(
    synthetic_cxi: Path, tmp_path: Path
) -> None:
    """Full __getitem__ output is identical cached vs uncached for a fixed seed.

    This is the gate that catches centroid indexing or mask alignment errors
    that a frame-level comparison would miss.
    """
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.build_frame_cache import build_one_cxi
    from src.data.dataset import AsymmetricCXIDataset

    root = tmp_path / "cache"
    build_one_cxi(synthetic_cxi, root, CFG, backend="mock")

    session_map = {"s0": synthetic_cxi}
    plain = AsymmetricCXIDataset(["s0"], session_map, MockHitfinder(), seed=7)
    cached = AsymmetricCXIDataset(
        ["s0"], session_map, MockHitfinder(), seed=7, frame_cache=FrameCache([root])
    )

    for idx in range(len(plain)):
        a, b = plain[idx], cached[idx]
        assert (a is None) == (b is None)
        if a is None:
            continue
        assert a[1] == b[1], f"label differs at idx {idx}"
        assert torch.allclose(a[0], b[0], atol=0.05), f"crop differs at idx {idx}"


# ---------------------------------------------------------------------------
# LODO wiring
# ---------------------------------------------------------------------------


class TestLodoWiring:
    def test_verify_cache_or_raise_accepts_none(self) -> None:
        from src.data.frame_cache import verify_cache_or_raise

        # No cache configured — must be a silent no-op, not an error.
        verify_cache_or_raise(None, {})

    def test_verify_cache_or_raise_passes_on_matching_manifest(
        self, tmp_path: Path
    ) -> None:
        from src.data.frame_cache import (
            FrameCache,
            verify_cache_or_raise,
            write_manifest,
        )

        root = tmp_path / "nfs"
        root.mkdir()
        write_manifest(root, CFG)
        verify_cache_or_raise(FrameCache([root]), CFG)

    def test_verify_cache_or_raise_rejects_stale_manifest(self, tmp_path: Path) -> None:
        from src.data.frame_cache import (
            CacheStaleError,
            FrameCache,
            verify_cache_or_raise,
            write_manifest,
        )

        root = tmp_path / "nfs"
        root.mkdir()
        write_manifest(root, CFG)

        changed = {"hitfinder": dict(CFG["hitfinder"], pf8_min_snr=9.0)}
        with pytest.raises(CacheStaleError, match="pf8_min_snr"):
            verify_cache_or_raise(FrameCache([root]), changed)

    def test_verify_cache_or_raise_rejects_root_without_manifest(
        self, tmp_path: Path
    ) -> None:
        from src.data.frame_cache import (
            CacheStaleError,
            FrameCache,
            verify_cache_or_raise,
        )

        empty = tmp_path / "never_built"
        empty.mkdir()
        with pytest.raises(CacheStaleError, match="no cache manifest"):
            verify_cache_or_raise(FrameCache([empty]), CFG)

    def test_verify_cache_or_raise_tolerates_unbuilt_nvme_tier(
        self, tmp_path: Path
    ) -> None:
        """A partially staged NVMe tier is normal: it may hold no manifest yet."""
        from src.data.frame_cache import (
            FrameCache,
            verify_cache_or_raise,
            write_manifest,
        )

        nvme = tmp_path / "nvme"
        nvme.mkdir()
        nfs = tmp_path / "nfs"
        nfs.mkdir()
        write_manifest(nfs, CFG)
        verify_cache_or_raise(FrameCache([nvme, nfs]), CFG)

    def test_train_fold_forwards_cache_to_every_call_site(self) -> None:
        """One loader + three run_patch_agg calls must all receive the cache.

        Structural rather than behavioural: exercising _train_fold needs wandb,
        a GPU and real CXI files, but 'somebody added a fifth call site and
        forgot the cache' is exactly the regression worth catching cheaply.
        """
        import inspect

        from src.training import lodo

        src = inspect.getsource(lodo._train_fold)
        assert src.count("frame_cache=frame_cache") == 4
        assert "verify_cache_or_raise(frame_cache, cfg)" in src
        assert "frame_cache" in inspect.signature(lodo._train_fold).parameters


# ---------------------------------------------------------------------------
# Cache construction from config
# ---------------------------------------------------------------------------


class TestCacheFromConfig:
    def test_disabled_returns_none(self, tmp_path: Path) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        cfg = {"cache": {"enabled": False, "root": str(tmp_path)}}
        assert frame_cache_from_cfg(cfg) is None

    def test_missing_cache_block_returns_none(self) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        assert frame_cache_from_cfg({}) is None

    @staticmethod
    def _tiers(tmp_path: Path) -> tuple[Path, Path, dict]:
        """A permanent cache, its current local copy, and their config."""
        nfs, nvme = tmp_path / "nfs", tmp_path / "nvme"
        nfs.mkdir()
        write_manifest(nfs, CFG)
        manifest = (nfs / MANIFEST_NAME).read_bytes()
        copy = local_copy_dir(nvme, manifest)
        nvme.mkdir(mode=0o700)
        copy.mkdir(mode=0o700)
        (copy / MANIFEST_NAME).write_bytes(manifest)
        cfg = {"cache": {"enabled": True, "root": str(nfs), "nvme_root": str(nvme)}}
        return nfs, copy, cfg

    def test_current_local_copy_comes_first(self, tmp_path: Path) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, copy, cfg = self._tiers(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cache = frame_cache_from_cfg(cfg)
        assert cache is not None
        assert cache.roots == [copy, nfs]

    @pytest.mark.parametrize(
        "damage, reason",
        [
            (lambda nfs, copy: shutil.rmtree(copy.parent), "directory missing"),
            (lambda nfs, copy: shutil.rmtree(copy), "rebuilt since the last sync"),
            (lambda nfs, copy: (copy / MANIFEST_NAME).unlink(), "no manifest"),
            (
                # same length, one digit different
                lambda nfs, copy: _bump_last_digit(copy / MANIFEST_NAME),
                "manifest differs",
            ),
            (
                lambda nfs, copy: _bump_last_digit(nfs / MANIFEST_NAME),
                "rebuilt since the last sync",
            ),
            (lambda nfs, copy: copy.chmod(0o770), "writable by others"),
            (lambda nfs, copy: copy.parent.chmod(0o770), "writable by others"),
            (lambda nfs, copy: copy.parent.parent.chmod(0o770), "writable by others"),
            (lambda nfs, copy: copy.chmod(0o707), "writable by others"),
            (lambda nfs, copy: copy.parent.chmod(0o707), "writable by others"),
            (lambda nfs, copy: copy.parent.parent.chmod(0o707), "writable by others"),
            (lambda nfs, copy: _replace_with_symlink(copy.parent), "not a directory"),
            (lambda nfs, copy: _replace_with_symlink(copy), "not a directory"),
        ],
    )
    def test_unusable_local_copy_is_dropped_with_a_warning(
        self, tmp_path: Path, damage, reason: str
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, copy, cfg = self._tiers(tmp_path)
        damage(nfs, copy)
        try:
            with pytest.warns(UserWarning, match=f"{reason}.*Reading from cache.root"):
                cache = frame_cache_from_cfg(cfg)
        finally:
            tmp_path.chmod(0o700)
        assert cache is not None
        assert cache.roots == [nfs]

    @pytest.mark.parametrize(
        "damage, remedy, sync_helps",
        [
            (lambda nfs, copy: copy.parent.chmod(0o770), "chmod go-w ", False),
            (
                lambda nfs, copy: _replace_with_symlink(copy.parent),
                "by hand",
                True,
            ),
            (lambda nfs, copy: shutil.rmtree(copy), "sync_frame_cache.sh", True),
            (
                lambda nfs, copy: (nfs / MANIFEST_NAME).unlink(),
                "build_frame_cache",
                False,
            ),
            (
                lambda nfs, copy: copy.chmod(0o770),
                r"others\. Delete \S+ by hand, then run",
                True,
            ),
        ],
        ids=[
            "permissions",
            "symlink",
            "never-synced",
            "unbuilt-cache",
            "writable-version-folder",
        ],
    )
    def test_warning_gives_the_remedy_for_the_problem(
        self, tmp_path: Path, damage, remedy: str, sync_helps: bool
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, copy, cfg = self._tiers(tmp_path)
        damage(nfs, copy)
        with pytest.warns(UserWarning, match=remedy) as caught:
            frame_cache_from_cfg(cfg)
        assert ("sync_frame_cache" in str(caught[0].message)) is sync_helps

    @pytest.mark.parametrize("level", ["user", "copies"])
    def test_directory_swapped_after_the_check_is_not_read(
        self, tmp_path: Path, level: str
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        user = tmp_path / "user"
        user.mkdir(mode=0o700)
        nfs, nvme = tmp_path / "nfs", user / "nvme"
        cents = [np.zeros((0, 2), np.float32)] * 2
        _write_cache_entry(
            nfs, "agipd_20k", "c0", np.full((2, 4, 4), 9.0, np.float32), cents
        )
        write_manifest(nfs, CFG)
        manifest = (nfs / MANIFEST_NAME).read_bytes()
        copy = local_copy_dir(nvme, manifest)
        nvme.mkdir(mode=0o700)
        copy.mkdir(mode=0o700)

        def fill(root: Path, value: float) -> None:
            _write_cache_entry(
                root,
                "agipd_20k",
                "c0",
                np.full((2, 4, 4), value, np.float32),
                cents,
            )
            (root / MANIFEST_NAME).write_bytes(manifest)

        fill(copy, 1.0)
        cfg = {"cache": {"enabled": True, "root": str(nfs), "nvme_root": str(nvme)}}
        cache = frame_cache_from_cfg(cfg)
        assert cache is not None

        swapped = user if level == "user" else nvme
        swapped.rename(swapped.with_name("moved"))
        fill(copy, 5.0)  # planted under the same path

        cxi = tmp_path / "agipd_20k" / "c0.cxi"
        assert cache.get(cxi, 0)[0][0, 0] == pytest.approx(1.0)
        assert cache.roots == [copy, nfs]

    def test_folder_swapped_before_it_is_opened_is_not_read(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from src.data import frame_cache as module

        nfs, copy, cfg = self._tiers(tmp_path)
        real_open = module.os.open

        def swap_then_open(path, *args, **kwargs):
            if Path(path) == copy and not copy.with_name("moved").exists():
                copy.rename(copy.with_name("moved"))
                shutil.copytree(copy.with_name("moved"), copy)
                copy.chmod(0o777)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(module.os, "open", swap_then_open)
        with pytest.warns(UserWarning, match="writable by others"):
            cache = module.frame_cache_from_cfg(cfg)
        assert cache.roots == [nfs]

    def test_local_copy_of_another_user_is_not_read(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import os

        from src.data.frame_cache import frame_cache_from_cfg

        nfs, _, cfg = self._tiers(tmp_path)
        uid = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: uid + 1)
        with pytest.warns(UserWarning, match="owned by another user"):
            cache = frame_cache_from_cfg(cfg)
        assert cache is not None
        assert cache.roots == [nfs]

    @needs_non_root
    def test_unreadable_local_copy_falls_back(self, tmp_path: Path) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, copy, cfg = self._tiers(tmp_path)
        copy.parent.chmod(0)
        try:
            with pytest.warns(UserWarning, match="cannot be read"):
                cache = frame_cache_from_cfg(cfg)
        finally:
            copy.parent.chmod(0o700)
        assert cache is not None
        assert cache.roots == [nfs]

    def test_local_copy_is_dropped_when_it_cannot_be_checked(
        self, tmp_path: Path
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, _, cfg = self._tiers(tmp_path)
        (nfs / MANIFEST_NAME).unlink()
        with pytest.warns(UserWarning, match="cannot be checked"):
            cache = frame_cache_from_cfg(cfg)
        assert cache is not None
        assert cache.roots == [nfs]

    def test_warning_does_not_promise_a_missing_cache_root(
        self, tmp_path: Path
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, _, cfg = self._tiers(tmp_path)
        shutil.rmtree(nfs)
        with pytest.warns(UserWarning, match="cache.root is not available either"):
            assert frame_cache_from_cfg(cfg) is None

    def test_variables_in_nvme_root_are_expanded(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, copy, cfg = self._tiers(tmp_path)
        monkeypatch.setenv("SFX_TEST_TIER", "nvme")
        cfg["cache"]["nvme_root"] = f"{tmp_path}/$SFX_TEST_TIER"
        cache = frame_cache_from_cfg(cfg)
        assert cache is not None
        assert cache.roots == [copy, nfs]

    def test_unexpanded_variable_in_nvme_root_is_not_read(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        nfs, _, cfg = self._tiers(tmp_path)
        monkeypatch.delenv("SFX_TEST_TIER", raising=False)
        cfg["cache"]["nvme_root"] = f"{tmp_path}/$SFX_TEST_TIER"
        with pytest.warns(UserWarning, match="unexpanded"):
            cache = frame_cache_from_cfg(cfg)
        assert cache is not None
        assert cache.roots == [nfs]

    def test_no_usable_root_returns_none(self, tmp_path: Path) -> None:
        from src.data.frame_cache import frame_cache_from_cfg

        cfg = {
            "cache": {"enabled": True, "root": str(tmp_path / "nope")},
        }
        assert frame_cache_from_cfg(cfg) is None


def _truncate(path: Path, size: int) -> None:
    with open(path, "r+b") as handle:
        handle.truncate(size)


def _set_byte(path: Path, marker: bytes, offset: int, value: int) -> None:
    data = bytearray(path.read_bytes())
    data[data.index(marker) + offset] = value
    path.write_bytes(bytes(data))


_DAMAGE = {
    # raise TokenError and NotImplementedError, not the usual read errors
    "frames-header": lambda det: _set_byte(det / "c0" / "frames.npy", b"}", 0, 32),
    "mask-header": lambda det: _set_byte(det / VALID_MASK_NAME, b"}", 0, 32),
    "centroids-compression": lambda det: _set_byte(
        det / "c0" / CENTROIDS_NAME, b"PK\x01\x02", 10, 99
    ),
    "centroids": lambda det: (det / "c0" / CENTROIDS_NAME).unlink(),
    "mask": lambda det: (det / VALID_MASK_NAME).unlink(),
    "unreadable": lambda det: (det / "c0" / CENTROIDS_NAME).chmod(0),
    "short-frames": lambda det: _truncate(det / "c0" / "frames.npy", 140),
    "empty-frames": lambda det: _truncate(det / "c0" / "frames.npy", 0),
    "short-centroids": lambda det: _truncate(det / "c0" / CENTROIDS_NAME, 60),
    "empty-centroids": lambda det: _truncate(det / "c0" / CENTROIDS_NAME, 0),
    "centroids-without-the-frame": lambda det: np.savez(
        det / "c0" / CENTROIDS_NAME, other=np.zeros(1)
    ),
    "empty-mask": lambda det: _truncate(det / VALID_MASK_NAME, 0),
}


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(name, marks=needs_non_root) if name == "unreadable" else name
        for name in _DAMAGE
    ],
)
def test_damaged_local_entry_is_read_from_the_next_root(
    tmp_path: Path, damage: str
) -> None:
    nvme, nfs = tmp_path / "nvme", tmp_path / "nfs"
    cents = [np.zeros((0, 2), np.float32)] * 2
    _write_cache_entry(
        nvme, "agipd_20k", "c0", np.full((2, 4, 4), 1.0, np.float32), cents
    )
    _write_cache_entry(
        nfs, "agipd_20k", "c0", np.full((2, 4, 4), 9.0, np.float32), cents
    )
    _DAMAGE[damage](nvme / "agipd_20k")

    fc = FrameCache([nvme, nfs])
    cxi = tmp_path / "agipd_20k" / "c0.cxi"
    for _ in range(2):
        with pytest.warns(UserWarning, match="trying the next root"):
            frame, mask, _ = fc.get(cxi, 0)
        assert frame[0, 0] == pytest.approx(9.0)
        assert mask.all()


@pytest.mark.parametrize(
    "damage, error",
    [
        ("short-frames", ValueError),
        ("empty-centroids", EOFError),
        ("centroids-compression", NotImplementedError),
    ],
)
def test_damaged_entry_in_the_last_root_is_raised(
    tmp_path: Path, damage: str, error: type[Exception]
) -> None:
    root = tmp_path / "cache"
    _write_cache_entry(
        root,
        "agipd_20k",
        "c0",
        np.zeros((2, 4, 4), np.float32),
        [np.zeros((0, 2), np.float32)] * 2,
    )
    _DAMAGE[damage](root / "agipd_20k")
    with pytest.raises(error):
        FrameCache([root]).get(tmp_path / "agipd_20k" / "c0.cxi", 0)


@needs_non_root
def test_read_error_in_the_last_root_is_raised(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    _write_cache_entry(
        root,
        "agipd_20k",
        "c0",
        np.zeros((2, 4, 4), np.float32),
        [np.zeros((0, 2), np.float32)] * 2,
    )
    (root / "agipd_20k" / "c0" / CENTROIDS_NAME).chmod(0)
    with pytest.raises(PermissionError):
        FrameCache([root]).get(tmp_path / "agipd_20k" / "c0.cxi", 0)


def _warning_for_local_error(tmp_path: Path, monkeypatch, error: Exception) -> str:
    """The warning for a read of the first root that raises `error`."""
    nvme, nfs = tmp_path / "nvme", tmp_path / "nfs"
    cents = [np.zeros((0, 2), np.float32)] * 2
    for root in (nvme, nfs):
        frames = np.zeros((2, 4, 4), np.float32)
        _write_cache_entry(root, "agipd_20k", "c0", frames, cents)
    real_load = np.load

    def load(path, *args, **kwargs):
        if Path(path).is_relative_to(nvme):
            raise error
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", load)
    with pytest.warns(UserWarning, match="trying the next root") as caught:
        FrameCache([nvme, nfs]).get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    return str(caught[0].message)


def _delete_advice(tmp_path: Path) -> str:
    det = tmp_path / "nvme" / "agipd_20k"
    return (
        f"once no job uses the copy, delete {det / 'c0'} and "
        f"{det / VALID_MASK_NAME} by hand, then run "
        "sbatch scripts/sync_frame_cache.sh."
    )


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EMFILE, "Too many open files"),
        OSError(errno.ENFILE, "File table overflow"),
        OSError(errno.ENOMEM, "Cannot allocate memory"),
    ],
    ids=["emfile", "enfile", "enomem"],
)
def test_resource_error_gives_no_delete_advice(
    tmp_path: Path, monkeypatch, error: Exception
) -> None:
    message = _warning_for_local_error(tmp_path, monkeypatch, error)
    assert f"(OSError: {error})" in message
    # the advice comes last, so nothing about deleting can follow it
    assert message.endswith(
        "This job is out of memory or file handles; the files need no action."
    )


def test_memory_error_keeps_a_way_to_replace_damaged_files(
    tmp_path: Path, monkeypatch
) -> None:
    # a damaged .npy header can ask for more memory than any node has
    message = _warning_for_local_error(tmp_path, monkeypatch, MemoryError())
    assert "(MemoryError: )" in message
    assert message.endswith(
        "This job may be out of memory, which needs no action on the files. If it "
        "repeats for the same files with memory to spare, treat them as damaged: "
        + _delete_advice(tmp_path)
    )


@pytest.mark.parametrize(
    "error",
    [TypeError("boom"), OSError(errno.EIO, "Input/output error")],
    ids=["type", "eio"],
)
def test_other_read_error_gives_conditional_delete_advice(
    tmp_path: Path, monkeypatch, error: Exception
) -> None:
    message = _warning_for_local_error(tmp_path, monkeypatch, error)
    assert f"({type(error).__name__}: {error})" in message
    assert message.endswith("If these files are damaged, " + _delete_advice(tmp_path))


def test_writable_opened_folder_is_to_be_deleted(tmp_path: Path) -> None:
    from src.data.frame_cache import _held_copy_refusal

    _, copy, _ = TestCacheFromConfig._tiers(tmp_path)
    manifest = (copy / MANIFEST_NAME).read_bytes()
    copy.chmod(0o777)
    fd = os.open(copy, os.O_RDONLY)
    try:
        refusal = _held_copy_refusal(fd, copy, manifest)
    finally:
        os.close(fd)
    assert f"writable by others. Delete {copy} by hand" in refusal


def _bump_last_digit(path: Path) -> None:
    text = path.read_text()
    i = max(i for i, ch in enumerate(text) if ch.isdigit())
    path.write_text(text[:i] + str((int(text[i]) + 1) % 10) + text[i + 1 :])


def _replace_with_symlink(directory: Path) -> None:
    moved = directory.with_name(directory.name + "-moved")
    directory.rename(moved)
    directory.symlink_to(moved)


class TestStagingPlan:
    def test_orders_train_before_val_and_drops_test_splits(
        self, tmp_path: Path
    ) -> None:
        from src.evaluation.benchmark import (
            SPLIT_CROSS_DETECTOR,
            SPLIT_IN_DOMAIN_TEST,
            SPLIT_TRAIN,
            SPLIT_VAL,
        )

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from plan_cache_staging import staging_order

        split_artifact = {
            "splits": {
                "s_cross": SPLIT_CROSS_DETECTOR,
                "s_val": SPLIT_VAL,
                "s_test": SPLIT_IN_DOMAIN_TEST,
                "s_train": SPLIT_TRAIN,
            }
        }
        session_map = {
            sid: tmp_path / "agipd_20k" / f"{sid}.cxi"
            for sid in split_artifact["splits"]
        }
        order = staging_order(split_artifact, session_map)
        assert order == [
            ("agipd_20k", "s_train"),
            ("agipd_20k", "s_val"),
        ]


# ---------------------------------------------------------------------------
# Bit-exactness gate against real detector data
# ---------------------------------------------------------------------------

CACHE_ROOT = Path("/data/bioxfel/user/gihan/Hit_finder_cache")
PRODUCTION = Path("/data/bioxfel/user/gihan/Resonet/production")
DETECTOR_DIRS = {
    "AGIPD": PRODUCTION / "agipd_20k",
    "JUNGFRAU_4M": PRODUCTION / "jungfrau_20k",
    "ePix10k": PRODUCTION / "epix10k_20k",
    "Eiger4M": PRODUCTION / "eiger4m_20k",
}

requires_real_cache = pytest.mark.skipif(
    not (CACHE_ROOT / "cache_manifest.json").exists(),
    reason="built frame cache not present on this machine",
)


def _first_cached_cxi(detector_dir: Path) -> Path | None:
    """First CXI under detector_dir that has a corresponding cache entry."""
    if not detector_dir.is_dir():
        return None
    for cxi in sorted(detector_dir.glob("compressed*.cxi")):
        if (CACHE_ROOT / detector_dir.name / cxi.stem / "frames.npy").exists():
            return cxi
    return None


@requires_real_cache
class TestBitExactnessAgainstRealData:
    @pytest.mark.parametrize("detector", sorted(DETECTOR_DIRS))
    def test_cached_matches_live(self, detector: str) -> None:
        from src.data.dataset import _compute_gcn_frame, _load_gcn_frame
        from src.data.frame_cache import FrameCache
        from src.hitfinders import get_hitfinder
        from src.preprocessing.io import read_detector_description
        from src.utils.config import load_config

        cxi = _first_cached_cxi(DETECTOR_DIRS[detector])
        if cxi is None:
            pytest.skip(f"no cache entry built for {detector}")

        cfg = load_config("configs/ssl/mae_finetune.yaml")
        hitfinder = get_hitfinder(cfg)
        cache = FrameCache([CACHE_ROOT])
        desc = read_detector_description(cxi)

        # Frame 0 and a mid-file frame: catches an off-by-one in frame indexing
        # that frame 0 alone would hide.
        with h5py.File(cxi, "r") as f:
            n_frames = f["entry_1/data_1/data"].shape[0]
        for frame_idx in (0, n_frames // 2):
            live_frame, live_mask, live_cent = _compute_gcn_frame(
                cxi, frame_idx, desc, {}, hitfinder, [None]
            )
            cached_frame, cached_mask, cached_cent = _load_gcn_frame(
                cxi, frame_idx, desc, {}, hitfinder, [None], frame_cache=cache
            )

            assert cached_frame.shape == live_frame.shape
            # FrameCache.get() always casts to float32 on read (from float16
            # on-disk storage); the live path computes in float64. Comparing
            # dtypes directly would fail by design, so compare against the
            # documented float32 contract instead.
            assert cached_frame.dtype == np.float32
            np.testing.assert_array_equal(cached_mask, live_mask)
            np.testing.assert_array_equal(cached_cent, live_cent)

            # fp16 round-trip tolerance, absolute and relative. Absolute bound
            # of 0.1 allows for float16 storage rounding observed up to ~0.06
            # on Eiger4M/JUNGFRAU_4M/ePix10k; relative bound is the tighter
            # constraint in practice (all detectors stay well under 1e-3).
            delta = np.abs(cached_frame - live_frame).max()
            assert delta < 0.1, f"{detector} frame {frame_idx}: max|Δ|={delta}"
            scale = np.abs(live_frame).max()
            assert delta / max(scale, 1e-6) < 1e-3

    @pytest.mark.parametrize("detector", sorted(DETECTOR_DIRS))
    def test_getitem_equivalent_for_fixed_seed(self, detector: str) -> None:
        """Whole-__getitem__ equality — catches mask misalignment that a raw
        frame comparison passes but the crop/LCN stage would amplify."""
        from src.data.dataset import AsymmetricCXIDataset
        from src.data.frame_cache import FrameCache
        from src.hitfinders import get_hitfinder
        from src.utils.config import load_config

        cxi = _first_cached_cxi(DETECTOR_DIRS[detector])
        if cxi is None:
            pytest.skip(f"no cache entry built for {detector}")

        cfg = load_config("configs/ssl/mae_finetune.yaml")
        hitfinder = get_hitfinder(cfg)

        session_id = cxi.stem

        def build(frame_cache):
            return AsymmetricCXIDataset(
                session_ids=[session_id],
                session_map={session_id: cxi},
                hitfinder=hitfinder,
                seed=1234,
                frame_cache=frame_cache,
            )

        live_ds = build(None)
        cached_ds = build(FrameCache([CACHE_ROOT]))

        for idx in (0, 1, 2):
            torch.manual_seed(1234)
            np.random.seed(1234)
            random.seed(1234)
            live = live_ds[idx]
            torch.manual_seed(1234)
            np.random.seed(1234)
            random.seed(1234)
            cached = cached_ds[idx]

            if live is None:
                assert cached is None
                continue
            assert cached is not None
            assert cached[1] == live[1], f"{detector} idx {idx}: label differs"
            torch.testing.assert_close(cached[0], live[0], atol=0.05, rtol=1e-3)


# ---------------------------------------------------------------------------
# _HITFINDER_KEYS must track every cfg["hitfinder"] key get_hitfinder() reads
# ---------------------------------------------------------------------------


def test_hitfinder_keys_cover_every_key_get_hitfinder_reads():
    """_HITFINDER_KEYS is hand-maintained; this guards it against silent drift.

    If get_hitfinder() starts reading a new hf_cfg.get(...) key (a new pf8
    param, a new backend-specific knob) without _HITFINDER_KEYS being updated
    to match, the frame cache manifest would stop detecting that the cache is
    stale under the new param — this test fails loudly instead.

    gpu_script_path is deliberately excluded: its *contents*, not the path
    string, determine hitfinder output, and build_manifest() hashes the file
    separately (gpu_script_digest) instead of including the raw key.
    """
    import inspect
    import re

    from src.data.frame_cache import _HITFINDER_KEYS
    from src.hitfinders import get_hitfinder

    source = inspect.getsource(get_hitfinder)
    read_keys = set(re.findall(r'hf_cfg\.get\(\s*"([^"]+)"', source))
    read_keys.discard("gpu_script_path")

    assert read_keys == set(_HITFINDER_KEYS), (
        f"get_hitfinder() reads {read_keys} but _HITFINDER_KEYS tracks "
        f"{set(_HITFINDER_KEYS)}. Update _HITFINDER_KEYS in "
        "src/data/frame_cache.py to match (or add a comment there excluding "
        "the new key, like gpu_script_path)."
    )


def test_damaged_copy_warning_says_what_to_delete(tmp_path: Path) -> None:
    nvme, nfs = tmp_path / "nvme", tmp_path / "nfs"
    cents = [np.zeros((0, 2), np.float32)] * 2
    for root in (nvme, nfs):
        _write_cache_entry(
            root, "agipd_20k", "c0", np.zeros((2, 4, 4), np.float32), cents
        )
    _DAMAGE["short-frames"](nvme / "agipd_20k")
    with pytest.warns(UserWarning, match="trying the next root") as caught:
        FrameCache([nvme, nfs]).get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    message = str(caught[0].message)
    entry, mask = nvme / "agipd_20k" / "c0", nvme / "agipd_20k" / VALID_MASK_NAME
    assert f"delete {entry} and {mask} by hand" in message
    assert "sync_frame_cache.sh" in message


def _swapped_cache(tmp_path: Path) -> FrameCache:
    """A cache holding the local copy, whose parent is then swapped for a planted one."""
    user = tmp_path / "user"
    user.mkdir(mode=0o700)
    nfs, nvme = tmp_path / "nfs", user / "nvme"

    def fill(root: Path, value: float, mask: bool) -> None:
        cents = [np.full((1, 2), value, np.float32)] * 2
        frames = np.full((2, 4, 4), value, np.float32)
        _write_cache_entry(root, "agipd_20k", "c0", frames, cents)
        np.save(root / "agipd_20k" / VALID_MASK_NAME, np.full((4, 4), mask))

    fill(nfs, 9.0, True)
    write_manifest(nfs, CFG)
    manifest = (nfs / MANIFEST_NAME).read_bytes()
    copy = local_copy_dir(nvme, manifest)
    nvme.mkdir(mode=0o700)
    copy.mkdir(mode=0o700)
    fill(copy, 1.0, True)
    (copy / MANIFEST_NAME).write_bytes(manifest)
    cache = frame_cache_from_cfg(
        {"cache": {"enabled": True, "root": str(nfs), "nvme_root": str(nvme)}}
    )
    assert cache is not None
    nvme.rename(nvme.with_name("moved"))
    fill(copy, 5.0, False)
    return cache


def test_mask_and_centroids_come_from_the_held_folder(tmp_path: Path) -> None:
    cache = _swapped_cache(tmp_path)
    frame, mask, centroids = cache.get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    assert frame[0, 0] == 1.0
    assert mask.all()
    assert centroids[0, 0] == 1.0


def test_held_copy_warning_names_the_real_paths(tmp_path: Path) -> None:
    cache = _swapped_cache(tmp_path)
    copy = cache.roots[0]
    _DAMAGE["short-frames"](cache._read_dir(copy) / "agipd_20k")
    with pytest.warns(UserWarning, match="trying the next root") as caught:
        cache.get(tmp_path / "agipd_20k" / "c0.cxi", 0)
    det = copy / "agipd_20k"
    message = str(caught[0].message)
    assert f"delete {det / 'c0'} and {det / VALID_MASK_NAME} by hand" in message


def _read_in_child(cache: FrameCache, cxi: Path, queue) -> None:
    queue.put(float(cache.get(cxi, 0)[0][0, 0]))


def test_forked_worker_reads_the_held_folder(tmp_path: Path) -> None:
    cache = _swapped_cache(tmp_path)
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    cxi = tmp_path / "agipd_20k" / "c0.cxi"
    proc = ctx.Process(target=_read_in_child, args=(cache, cxi, queue))
    proc.start()
    value = queue.get(timeout=60)
    proc.join(timeout=60)
    assert value == 1.0


def test_start_up_check_reads_the_held_folder(tmp_path: Path) -> None:
    cache = _swapped_cache(tmp_path)
    changed = {"hitfinder": dict(CFG["hitfinder"], pf8_min_snr=9.0)}
    write_manifest(cache.roots[0], changed)  # planted under the same path
    verify_cache_or_raise(cache, CFG)


def test_stale_local_copy_is_named_by_its_path(tmp_path: Path) -> None:
    _, copy, cfg = TestCacheFromConfig._tiers(tmp_path)
    cache = frame_cache_from_cfg(cfg)
    changed = {"hitfinder": dict(CFG["hitfinder"], pf8_min_snr=9.0)}
    with pytest.raises(CacheStaleError, match=re.escape(f"cache at {copy} is stale")):
        verify_cache_or_raise(cache, changed)
