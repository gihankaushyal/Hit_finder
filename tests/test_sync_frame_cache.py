"""The persistent local copy of the frame cache: what gets copied and what is refused."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import threading
from collections import namedtuple
from pathlib import Path

import pytest

from scripts import sync_frame_cache as sync_mod
from scripts.sync_frame_cache import LOCK_NAME, MARKER_NAME, SyncError, sync
from src.data.frame_cache import MANIFEST_NAME, local_copy_dir

ENTRY = Path("agipd_20k") / "compressed_000"
FILES = (
    Path("agipd_20k") / "valid_mask.npy",
    ENTRY / "frames.npy",
    ENTRY / "centroids.npz",
)
SYNC_WRAPPER = Path(__file__).resolve().parents[1] / "scripts" / "sync_frame_cache.sh"
Usage = namedtuple("Usage", "total used free")
needs_non_root = pytest.mark.skipif(os.getuid() == 0, reason="root ignores chmod 0")


def _manifest(root: Path, gcn_eps: float = 1e-6, created: str = "day1") -> None:
    (root / MANIFEST_NAME).write_text(
        json.dumps({"params": {"gcn_eps": gcn_eps}, "created": created})
    )


def _rebuild(src: Path, created: str = "day2") -> None:
    (src / ENTRY / "frames.npy").write_bytes(b"rebuilt" * 50)
    _manifest(src, created=created)


def _finish_build(src: Path) -> None:
    """The builder writes the manifest last: make it the newest, bytes unchanged."""
    newest = max(p.stat().st_mtime_ns for p in src.rglob("*") if p.is_file())
    os.utime(src / MANIFEST_NAME, ns=(newest, newest))


def _make_newer_than_manifest(src: Path, path: Path) -> None:
    """What an unfinished or running rebuild looks like."""
    newer = (src / MANIFEST_NAME).stat().st_mtime_ns + 10**10
    os.utime(path, ns=(newer, newer))


@pytest.fixture
def src(tmp_path: Path) -> Path:
    root = tmp_path / "nfs"
    (root / ENTRY).mkdir(parents=True)
    for i, rel in enumerate(FILES):
        (root / rel).write_bytes(bytes([i]) * (100 + i))
    _manifest(root)
    return root


@pytest.fixture
def dst(tmp_path: Path) -> Path:
    return tmp_path / "local" / "sfx_frame_cache"


@pytest.fixture(autouse=True)
def usual_umask():
    """Directories the tests make must not be group-writable under any runner."""
    old = os.umask(0o022)
    yield
    os.umask(old)


@pytest.fixture
def open_umask():
    """Permissions must come from the script, not from the runner's umask."""
    old = os.umask(0)
    yield
    os.umask(old)


def _copy_of(src: Path, dst: Path) -> Path:
    return local_copy_dir(dst, (src / MANIFEST_NAME).read_bytes())


def _assert_mirrors(src: Path, dst: Path) -> None:
    copy = _copy_of(src, dst)
    for rel in FILES:
        assert (copy / rel).read_bytes() == (src / rel).read_bytes(), rel
    assert (copy / MANIFEST_NAME).read_bytes() == (src / MANIFEST_NAME).read_bytes()


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def _fail_copy(*args, **kwargs):
    raise OSError("disk trouble")


def _replace_with_symlink(directory: Path) -> None:
    moved = directory.with_name(directory.name + "-moved")
    directory.rename(moved)
    directory.symlink_to(moved)


class TestCopying:
    def test_fresh_copy_mirrors_the_source(self, src: Path, dst: Path) -> None:
        result = sync(src, dst)
        _assert_mirrors(src, dst)
        assert result.copied == len(FILES)
        assert result.path == _copy_of(src, dst)

    def test_everything_is_private_to_the_user(
        self, src: Path, dst: Path, open_umask
    ) -> None:
        for rel in FILES:
            (src / rel).chmod(0o664)
        sync(src, dst)
        for path in (dst.parent, dst, *dst.rglob("*")):
            assert path.stat().st_mode & 0o077 == 0, path

    def test_tmp_entries_are_not_copied(self, src: Path, dst: Path) -> None:
        half_built = src / "agipd_20k" / "compressed_001.tmp"
        half_built.mkdir()
        (half_built / "frames.npy").write_bytes(b"partial")
        sync(src, dst)
        assert not (_copy_of(src, dst) / "agipd_20k" / "compressed_001.tmp").exists()

    def test_second_run_copies_nothing(self, src: Path, dst: Path, monkeypatch) -> None:
        for rel in FILES:
            os.utime(src / rel, (1_000_000, 1_000_000))
        sync(src, dst)
        monkeypatch.setattr(sync_mod.shutil, "copyfileobj", _fail_copy)
        assert sync(src, dst).copied == 0
        assert (_copy_of(src, dst) / ENTRY / "frames.npy").stat().st_mtime == 1_000_000

    def test_hidden_files_are_not_copied(self, src: Path, dst: Path) -> None:
        (src / "agipd_20k" / ".nfs000123").write_bytes(b"held open")
        sync(src, dst)
        assert not (_copy_of(src, dst) / "agipd_20k" / ".nfs000123").exists()

    def test_builder_temporary_mask_is_not_copied(self, src: Path, dst: Path) -> None:
        temporary = Path("agipd_20k") / "valid_mask.npy.123.abc.tmp.npy"
        (src / temporary).write_bytes(b"partial")
        sync(src, dst)
        assert not (_copy_of(src, dst) / temporary).exists()

    def test_same_size_rewrite_is_copied_again(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        frames = src / ENTRY / "frames.npy"
        before = frames.stat()
        frames.write_bytes(b"x" * before.st_size)
        os.utime(frames, ns=(before.st_atime_ns, before.st_mtime_ns + 10**10))
        _finish_build(src)
        assert sync(src, dst).copied == 1
        _assert_mirrors(src, dst)

    def test_recopy_leaves_a_file_a_job_has_open_unchanged(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        target = _copy_of(src, dst) / ENTRY / "frames.npy"
        old = target.read_bytes()
        with open(target, "rb") as held:
            (src / ENTRY / "frames.npy").write_bytes(b"changed" * 50)
            _finish_build(src)
            sync(src, dst)
            assert held.read() == old

    def test_rebuild_gets_its_own_folder_and_keeps_the_old_one(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        first = _copy_of(src, dst)
        before = _snapshot(first)
        _rebuild(src)
        assert sync(src, dst).copied == len(FILES)
        assert _copy_of(src, dst) != first
        _assert_mirrors(src, dst)
        assert _snapshot(first) == before

    def test_new_parameters_need_no_manual_delete(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        _manifest(src, gcn_eps=1e-3, created="day2")
        sync(src, dst)
        _assert_mirrors(src, dst)

    def test_removed_entry_is_not_in_the_new_version(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        (src / ENTRY / "centroids.npz").unlink()
        _manifest(src, created="day2")
        sync(src, dst)
        assert not (_copy_of(src, dst) / ENTRY / "centroids.npz").exists()

    def test_missing_local_manifest_is_written_again(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        (_copy_of(src, dst) / MANIFEST_NAME).unlink()
        sync(src, dst)
        _assert_mirrors(src, dst)

    def test_existing_destination_is_made_private(self, src: Path, dst: Path) -> None:
        dst.mkdir(parents=True, mode=0o755)
        sync(src, dst)
        assert dst.stat().st_mode & 0o777 == 0o700

    def test_waits_for_the_lock(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        _rebuild(src)
        worker = threading.Thread(target=sync, args=(src, dst), daemon=True)
        with open(dst / LOCK_NAME) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            worker.start()
            worker.join(timeout=0.5)
            assert worker.is_alive()
            assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()
        worker.join(timeout=30)
        assert not worker.is_alive()
        _assert_mirrors(src, dst)

    def test_waits_for_a_shared_lock_and_reads_the_manifest_afterwards(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        errors = []

        def run() -> None:
            try:
                sync(src, dst)
            except Exception as exc:  # surfaced by the assert below
                errors.append(exc)

        worker = threading.Thread(target=run, daemon=True)
        with open(dst / LOCK_NAME) as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            worker.start()
            worker.join(timeout=0.5)
            assert worker.is_alive()
            _rebuild(src)  # finishes while the sync is waiting
        worker.join(timeout=30)
        assert not worker.is_alive()
        assert errors == []
        _assert_mirrors(src, dst)


class TestUnfinishedBuild:
    def test_leaves_the_copy_as_it_was(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        copy = _copy_of(src, dst)
        before = _snapshot(copy)
        frames = src / ENTRY / "frames.npy"
        frames.write_bytes(b"new build" * 50)  # manifest not rewritten yet
        _make_newer_than_manifest(src, frames)
        with pytest.raises(SyncError, match="newer than .*cache_manifest.json"):
            sync(src, dst)
        assert _snapshot(copy) == before

    @pytest.mark.parametrize("rel", FILES, ids=str)
    def test_is_not_copied_at_all(self, src: Path, dst: Path, rel: Path) -> None:
        _make_newer_than_manifest(src, src / rel)
        with pytest.raises(SyncError, match="newer than"):
            sync(src, dst)
        assert not _copy_of(src, dst).exists()

    def test_entry_replaced_during_the_copy_writes_no_manifest(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            sync_mod.os,
            "sync",
            lambda: _make_newer_than_manifest(src, src / ENTRY / "frames.npy"),
        )
        with pytest.raises(SyncError, match="newer than"):
            sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()

    def test_the_remedy_keeps_the_overwrite_flag(self, src: Path, dst: Path) -> None:
        _make_newer_than_manifest(src, src / ENTRY / "frames.npy")
        remedy = (
            r"If it is still running, let it finish\. If it stopped, re-run the "
            r"same build command \(keeping --overwrite if it had it\)"
        )
        with pytest.raises(SyncError, match=remedy):
            sync(src, dst)

    def test_already_current_file_replaced_during_the_copy(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        sync(src, dst)
        (_copy_of(src, dst) / ENTRY / "centroids.npz").unlink()
        monkeypatch.setattr(
            sync_mod.os,
            "sync",
            lambda: _make_newer_than_manifest(src, src / ENTRY / "frames.npy"),
        )
        with pytest.raises(SyncError, match="newer than"):
            sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()

    def test_rebuild_finishing_during_the_flush(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        first = _copy_of(src, dst)
        monkeypatch.setattr(sync_mod.os, "sync", lambda: _rebuild(src))
        with pytest.raises(SyncError, match="changed during"):
            sync(src, dst)
        assert not (first / MANIFEST_NAME).exists()

    def test_rebuild_finishing_between_the_last_checks(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        first = _copy_of(src, dst)
        real_check = sync_mod._require_finished_build
        calls = []

        def finish_then_check(source: Path, files: list[Path]) -> None:
            calls.append(None)
            if len(calls) == 2:  # the check after the copy
                _rebuild(source)
            real_check(source, files)

        monkeypatch.setattr(sync_mod, "_require_finished_build", finish_then_check)
        with pytest.raises(SyncError, match="changed during"):
            sync(src, dst)
        assert not (first / MANIFEST_NAME).exists()


class TestInterrupted:
    def test_interrupted_first_sync_can_be_rerun(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(sync_mod.shutil, "copyfileobj", _fail_copy)
            with pytest.raises(SyncError, match="disk trouble"):
                sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()
        sync(src, dst)
        _assert_mirrors(src, dst)

    def test_source_replaced_during_the_copy_is_not_kept(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        frames = src / ENTRY / "frames.npy"
        real_copy = shutil.copyfileobj

        def replace_after_reading(reader, writer, *args):
            real_copy(reader, writer, *args)
            if reader.name == str(frames):
                new = frames.with_name("new")
                new.write_bytes(b"y" * frames.stat().st_size)
                os.replace(new, frames)

        with monkeypatch.context() as patch:
            patch.setattr(sync_mod.shutil, "copyfileobj", replace_after_reading)
            with pytest.raises(SyncError, match="changed during"):
                sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()
        _finish_build(src)
        sync(src, dst)
        _assert_mirrors(src, dst)

    def test_source_rewritten_in_place_during_the_copy_is_not_kept(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        frames = src / ENTRY / "frames.npy"
        real_copy = shutil.copyfileobj

        def rewrite_after_reading(reader, writer, *args):
            real_copy(reader, writer, *args)
            if reader.name == str(frames):
                before = frames.stat()
                frames.write_bytes(b"y" * before.st_size)
                os.utime(frames, ns=(before.st_atime_ns, before.st_mtime_ns + 10**10))

        monkeypatch.setattr(sync_mod.shutil, "copyfileobj", rewrite_after_reading)
        with pytest.raises(SyncError, match="changed during"):
            sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()

    @pytest.mark.parametrize("failure", ["disk error", "source changed"])
    def test_failed_copy_leaves_no_tmp_file(
        self, src: Path, dst: Path, monkeypatch, failure: str
    ) -> None:
        def fail_partway(reader, writer, *args):
            writer.write(b"partial")
            if failure == "disk error":
                raise OSError("disk trouble")
            os.utime(reader.name, (1, 1))

        monkeypatch.setattr(sync_mod.shutil, "copyfileobj", fail_partway)
        with pytest.raises(SyncError):
            sync(src, dst)
        assert list(dst.rglob("*.tmp")) == []

    def test_failed_recopy_keeps_the_file_a_job_may_open(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        sync(src, dst)
        target = _copy_of(src, dst) / ENTRY / "frames.npy"
        old = target.read_bytes()
        (src / ENTRY / "frames.npy").write_bytes(b"changed" * 50)
        _finish_build(src)
        seen = []

        def fail_partway(reader, writer, *args):
            writer.write(b"partial")
            writer.flush()
            seen.append(target.read_bytes())
            raise OSError("disk trouble")

        monkeypatch.setattr(sync_mod.shutil, "copyfileobj", fail_partway)
        with pytest.raises(SyncError, match="disk trouble"):
            sync(src, dst)
        assert seen == [old]
        assert target.read_bytes() == old

    def test_damaged_local_manifest_is_written_again(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        (_copy_of(src, dst) / MANIFEST_NAME).write_bytes(b"")
        sync(src, dst)
        _assert_mirrors(src, dst)

    def test_data_reaches_the_disk_before_the_manifest_is_written(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        manifest = _copy_of(src, dst) / MANIFEST_NAME
        frames = _copy_of(src, dst) / ENTRY / "frames.npy"
        seen = []
        monkeypatch.setattr(
            sync_mod.os,
            "sync",
            lambda: seen.append((frames.exists(), manifest.exists())),
        )
        sync(src, dst)
        assert seen == [(True, False)]

    def test_file_gone_from_the_source_stops_the_copy_being_read(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        (src / ENTRY / "centroids.npz").unlink()  # same manifest
        kept = _copy_of(src, dst) / ENTRY / "centroids.npz"
        for _ in range(2):
            with pytest.raises(SyncError, match="no longer in .* by hand"):
                sync(src, dst)
            assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()
            assert kept.exists()

    def test_leftover_tmp_files_in_the_copy_are_not_counted_as_removed(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        copy = _copy_of(src, dst)
        (copy / ENTRY / "frames.npy.tmp").write_bytes(b"left over")
        (copy / (MANIFEST_NAME + ".tmp")).write_bytes(b"left over")
        assert sync(src, dst).copied == 0

    def test_space_is_needed_only_for_the_files_to_copy(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        sync(src, dst)
        frames = src / ENTRY / "frames.npy"
        frames.write_bytes(b"changed" * 50)
        _finish_build(src)
        free = frames.stat().st_size + sync_mod.RESERVE_BYTES
        monkeypatch.setattr(sync_mod.shutil, "disk_usage", lambda p: Usage(0, 0, free))
        assert sync(src, dst).copied == 1

    def test_source_manifest_changing_during_the_copy_writes_none(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        first = _copy_of(src, dst)
        real_copy = shutil.copyfileobj

        def copy_while_rebuilding(*args):
            real_copy(*args)
            _manifest(src, created="day2")

        monkeypatch.setattr(sync_mod.shutil, "copyfileobj", copy_while_rebuilding)
        with pytest.raises(SyncError, match="changed during"):
            sync(src, dst)
        assert not (first / MANIFEST_NAME).exists()

    @pytest.mark.parametrize("free", [1, None], ids=["full", "into-the-reserve"])
    def test_not_enough_space_leaves_no_copy_that_passes_as_current(
        self, src: Path, dst: Path, monkeypatch, free: int | None
    ) -> None:
        sync(src, dst)
        frames = src / ENTRY / "frames.npy"
        frames.write_bytes(b"changed" * 50)  # same manifest, different entry
        _finish_build(src)
        if free is None:
            free = frames.stat().st_size + sync_mod.RESERVE_BYTES - 1
        monkeypatch.setattr(sync_mod.shutil, "disk_usage", lambda p: Usage(0, 0, free))
        with pytest.raises(SyncError, match="free"):
            sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()

    @needs_non_root
    def test_unlistable_source_directory_is_an_error(
        self, src: Path, dst: Path
    ) -> None:
        sync(src, dst)
        _rebuild(src)
        (src / "agipd_20k").chmod(0)
        try:
            with pytest.raises(SyncError, match="Permission denied"):
                sync(src, dst)
        finally:
            (src / "agipd_20k").chmod(0o755)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()


class TestRefusals:
    def test_source_without_manifest(self, src: Path, dst: Path) -> None:
        (src / MANIFEST_NAME).unlink()
        with pytest.raises(SyncError, match="no cache_manifest.json"):
            sync(src, dst)
        assert not dst.exists()

    def test_source_with_a_corrupt_manifest(self, src: Path, dst: Path) -> None:
        (src / MANIFEST_NAME).write_text('{"params": ')
        with pytest.raises(SyncError, match="not a cache manifest"):
            sync(src, dst)
        assert not dst.exists()

    def test_source_with_no_cache_files(self, src: Path, dst: Path) -> None:
        shutil.rmtree(src / "agipd_20k")
        with pytest.raises(SyncError, match="no cache files"):
            sync(src, dst)

    def test_source_with_a_symlinked_file(
        self, src: Path, dst: Path, tmp_path: Path
    ) -> None:
        (tmp_path / "elsewhere.npz").write_bytes(b"x")
        (src / ENTRY / "extra.npz").symlink_to(tmp_path / "elsewhere.npz")
        with pytest.raises(SyncError, match="symlink"):
            sync(src, dst)

    def test_source_with_a_symlinked_directory(
        self, src: Path, dst: Path, tmp_path: Path
    ) -> None:
        (tmp_path / "elsewhere").mkdir()
        (src / "eiger4m_20k").symlink_to(tmp_path / "elsewhere")
        with pytest.raises(SyncError, match="symlink"):
            sync(src, dst)

    def test_unexpanded_variable_in_destination(self, src: Path, tmp_path: Path):
        with pytest.raises(SyncError, match="unexpanded"):
            sync(src, tmp_path / "$NOBODY" / "sfx_frame_cache")
        assert not (tmp_path / "$NOBODY").exists()

    def test_destination_owned_by_someone_else(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        dst.mkdir(parents=True, mode=0o700)
        uid = os.getuid()
        monkeypatch.setattr(sync_mod.os, "getuid", lambda: uid + 1)
        with pytest.raises(SyncError, match="owned by"):
            sync(src, dst)
        assert list(dst.iterdir()) == []

    @pytest.mark.parametrize("mode", [0o770, 0o707], ids=["group", "world"])
    @pytest.mark.parametrize("level", ["parent", "destination"])
    def test_directory_others_can_write(
        self, src: Path, dst: Path, level: str, mode: int
    ) -> None:
        dst.mkdir(parents=True, mode=0o700)
        bad = dst.parent if level == "parent" else dst
        bad.chmod(mode)
        with pytest.raises(SyncError, match=f"writable by others.*chmod go-w {bad}"):
            sync(src, dst)
        assert list(dst.iterdir()) == []

    @pytest.mark.parametrize(
        "damage, reason",
        [
            (
                # its contents may be planted, so chmod is not enough
                lambda copy: copy.chmod(0o770),
                r"writable by others\. Delete \S+ by hand and rerun",
            ),
            (lambda copy: _replace_with_symlink(copy), "not a directory"),
        ],
        ids=["group-writable", "symlink"],
    )
    def test_untrusted_version_folder(
        self, src: Path, dst: Path, damage, reason: str
    ) -> None:
        sync(src, dst)
        damage(_copy_of(src, dst))
        with pytest.raises(SyncError, match=reason):
            sync(src, dst)

    def test_symlink_higher_up_the_destination(self, src: Path, tmp_path: Path) -> None:
        planted = tmp_path / "planted"
        planted.mkdir(mode=0o700)
        (tmp_path / "shared").symlink_to(planted)
        with pytest.raises(SyncError, match="symlink"):
            sync(src, tmp_path / "shared" / "me" / "sfx_frame_cache")
        assert list(planted.iterdir()) == []

    def test_parent_swapped_after_its_check_gets_nothing(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        real_check = sync_mod._require_private
        moved = dst.parent.with_name("moved")

        def check_then_swap(info, path, **kwargs):
            real_check(info, path, **kwargs)
            if Path(path) == dst.parent and not moved.exists():
                dst.parent.rename(moved)
                dst.parent.mkdir(mode=0o700)

        monkeypatch.setattr(sync_mod, "_require_private", check_then_swap)
        sync(src, dst)
        assert list(dst.parent.iterdir()) == []
        _assert_mirrors(src, moved / dst.name)

    def test_destination_swapped_during_the_copy_gets_nothing(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        moved = dst.with_name("moved")
        real_copy = shutil.copyfileobj
        swapping = threading.Lock()

        def swap_then_copy(*args):
            with swapping:
                if not moved.exists():
                    dst.rename(moved)
                    dst.mkdir(mode=0o700)
            real_copy(*args)

        monkeypatch.setattr(sync_mod.shutil, "copyfileobj", swap_then_copy)
        sync(src, dst)
        assert list(dst.iterdir()) == []
        _assert_mirrors(src, moved)

    def test_marker_tmp_left_by_an_interrupted_sync(self, src: Path, dst: Path) -> None:
        dst.mkdir(parents=True, mode=0o700)
        (dst / LOCK_NAME).write_bytes(b"")
        (dst / (MARKER_NAME + ".tmp")).write_bytes(b"{")
        sync(src, dst)
        _assert_mirrors(src, dst)

    def test_marker_written_by_another_sync_while_listing(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        real_iterdir = Path.iterdir
        first = []

        def other_sync_writes_then_list(self):
            if not first and str(self).startswith("/proc/self/fd/"):
                first.append(True)
                (self / MARKER_NAME).write_text(
                    json.dumps({"source": str(src.resolve())})
                )
                (self / "0123456789ab").mkdir()
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", other_sync_writes_then_list)
        sync(src, dst)
        assert first
        _assert_mirrors(src, dst)

    @pytest.mark.parametrize("level", ["parent", "destination"])
    def test_symlinked_directory(
        self, src: Path, dst: Path, tmp_path: Path, level: str
    ) -> None:
        target = tmp_path / "planted"
        target.mkdir(mode=0o700)
        link = dst.parent if level == "parent" else dst
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        with pytest.raises(SyncError):
            sync(src, dst)
        assert list(target.iterdir()) == []

    def test_planted_lock_symlink_is_not_followed(
        self, src: Path, dst: Path, tmp_path: Path
    ) -> None:
        victim = tmp_path / "victim"
        victim.write_text("keep me")
        dst.mkdir(parents=True, mode=0o700)
        (dst / LOCK_NAME).symlink_to(victim)
        with pytest.raises(SyncError):
            sync(src, dst)
        assert victim.read_text() == "keep me"

    def test_planted_tmp_symlink_is_not_followed(
        self, src: Path, dst: Path, tmp_path: Path
    ) -> None:
        victim = tmp_path / "victim"
        victim.write_text("keep me")
        sync(src, dst)
        frames = _copy_of(src, dst) / ENTRY / "frames.npy"
        frames.with_name("frames.npy.tmp").symlink_to(victim)
        (src / ENTRY / "frames.npy").write_bytes(b"changed" * 50)
        _finish_build(src)
        sync(src, dst)
        assert victim.read_text() == "keep me"
        _assert_mirrors(src, dst)

    def test_destination_with_foreign_files(self, src: Path, dst: Path) -> None:
        dst.mkdir(parents=True, mode=0o700)
        (dst / "notes.txt").write_text("not a cache")
        with pytest.raises(SyncError, match="by hand"):
            sync(src, dst)
        assert [p.name for p in dst.iterdir()] == ["notes.txt"]

    def test_copy_of_another_source(self, src: Path, dst: Path, tmp_path: Path) -> None:
        sync(src, dst)
        other = tmp_path / "other"
        shutil.copytree(src, other)
        before = _snapshot(dst)
        with pytest.raises(SyncError, match="by hand"):
            sync(other, dst)
        assert _snapshot(dst) == before

    def test_corrupt_marker(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        (dst / MARKER_NAME).write_text("[")
        with pytest.raises(SyncError, match="by hand"):
            sync(src, dst)

    def test_marker_records_the_source(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        marker = json.loads((dst / MARKER_NAME).read_text())
        assert marker == {"source": str(src.resolve())}


class TestCommandLine:
    @staticmethod
    def _config(tmp_path: Path, src: Path, nvme: str) -> Path:
        path = tmp_path / "run.yaml"
        path.write_text(f"cache:\n  root: {src}\n  nvme_root: {nvme}\n")
        return path

    def test_destination_comes_from_the_config_with_variables_expanded(
        self, src: Path, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("SFX_TEST_USER", "someone")
        config = self._config(tmp_path, src, f"{tmp_path}/$SFX_TEST_USER/cache")
        assert sync_mod.main(["--config", str(config)]) == 0
        _assert_mirrors(src, tmp_path / "someone" / "cache")

    def test_dst_overrides_the_config(
        self, src: Path, tmp_path: Path, dst: Path
    ) -> None:
        config = self._config(tmp_path, src, str(tmp_path / "unused"))
        assert sync_mod.main(["--config", str(config), "--dst", str(dst)]) == 0
        _assert_mirrors(src, dst)
        assert not (tmp_path / "unused").exists()

    def test_refusal_exits_1_with_the_reason(
        self, src: Path, tmp_path: Path, dst: Path, capsys
    ) -> None:
        (src / MANIFEST_NAME).unlink()
        config = self._config(tmp_path, src, str(dst))
        assert sync_mod.main(["--config", str(config)]) == 1
        assert "no cache_manifest.json" in capsys.readouterr().err

    @pytest.mark.parametrize("line", ["root: ''", "nvme_root: ''"])
    def test_missing_cache_path_exits_1(
        self, tmp_path: Path, line: str, capsys
    ) -> None:
        path = tmp_path / "run.yaml"
        path.write_text(f"cache:\n  {line}\n")
        assert sync_mod.main(["--config", str(path)]) == 1
        assert "are needed" in capsys.readouterr().err


def test_wrapper_runs_on_the_node_that_holds_the_copy() -> None:
    assert "#SBATCH --nodelist=scg020\n" in SYNC_WRAPPER.read_text()
