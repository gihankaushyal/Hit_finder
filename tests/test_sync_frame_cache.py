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


def _manifest(root: Path, gcn_eps: float = 1e-6, created: str = "day1") -> None:
    (root / MANIFEST_NAME).write_text(
        json.dumps({"params": {"gcn_eps": gcn_eps}, "created": created})
    )


def _rebuild(src: Path, created: str = "day2") -> None:
    (src / ENTRY / "frames.npy").write_bytes(b"rebuilt" * 50)
    _manifest(src, created=created)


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

    def test_same_size_rewrite_is_copied_again(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        frames = src / ENTRY / "frames.npy"
        before = frames.stat()
        frames.write_bytes(b"x" * before.st_size)
        os.utime(frames, ns=(before.st_atime_ns, before.st_mtime_ns + 10**10))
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
        sync(src, dst)
        _assert_mirrors(src, dst)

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
        if free is None:
            free = frames.stat().st_size + sync_mod.RESERVE_BYTES - 1
        monkeypatch.setattr(sync_mod.shutil, "disk_usage", lambda p: Usage(0, 0, free))
        with pytest.raises(SyncError, match="free"):
            sync(src, dst)
        assert not (_copy_of(src, dst) / MANIFEST_NAME).exists()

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

    @pytest.mark.parametrize("level", ["parent", "destination"])
    def test_directory_others_can_write(self, src: Path, dst: Path, level: str) -> None:
        dst.mkdir(parents=True, mode=0o700)
        (dst.parent if level == "parent" else dst).chmod(0o770)
        with pytest.raises(SyncError, match="writable by others"):
            sync(src, dst)
        assert list(dst.iterdir()) == []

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
