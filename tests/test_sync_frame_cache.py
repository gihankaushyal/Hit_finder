"""The persistent local copy of the frame cache: what gets copied and what is refused."""

from __future__ import annotations

import json
import shutil
from collections import namedtuple
from pathlib import Path

import pytest

from scripts import sync_frame_cache as sync_mod
from scripts.sync_frame_cache import MARKER_NAME, SyncError, sync
from src.data.frame_cache import MANIFEST_NAME

ENTRY = Path("agipd_20k") / "compressed_000"
FILES = (
    Path("agipd_20k") / "valid_mask.npy",
    ENTRY / "frames.npy",
    ENTRY / "centroids.npz",
)


def _manifest(root: Path, gcn_eps: float = 1e-6, created: str = "day1") -> None:
    (root / MANIFEST_NAME).write_text(
        json.dumps({"params": {"gcn_eps": gcn_eps}, "created": created})
    )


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


def _assert_mirrors(src: Path, dst: Path) -> None:
    for rel in FILES:
        assert (dst / rel).read_bytes() == (src / rel).read_bytes(), rel
    assert (dst / MANIFEST_NAME).read_bytes() == (src / MANIFEST_NAME).read_bytes()


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_fresh_copy_mirrors_the_source_and_is_private(src: Path, dst: Path) -> None:
    result = sync(src, dst)
    _assert_mirrors(src, dst)
    assert result.copied == len(FILES)
    assert dst.stat().st_mode & 0o027 == 0


def test_tmp_entries_are_not_copied(src: Path, dst: Path) -> None:
    half_built = src / "agipd_20k" / "compressed_001.tmp"
    half_built.mkdir()
    (half_built / "frames.npy").write_bytes(b"partial")
    sync(src, dst)
    assert not (dst / "agipd_20k" / "compressed_001.tmp").exists()


def test_second_run_copies_nothing(src: Path, dst: Path, monkeypatch) -> None:
    sync(src, dst)

    def no_copy(*args, **kwargs):
        raise AssertionError("copied although the local copy is current")

    monkeypatch.setattr(sync_mod.shutil, "copy2", no_copy)
    assert sync(src, dst).copied == 0


def test_rebuilt_entry_is_copied_again(src: Path, dst: Path) -> None:
    sync(src, dst)
    (src / ENTRY / "frames.npy").write_bytes(b"rebuilt" * 50)
    _manifest(src, created="day2")
    assert sync(src, dst).copied == 1
    _assert_mirrors(src, dst)


def test_new_manifest_alone_is_copied(src: Path, dst: Path) -> None:
    sync(src, dst)
    _manifest(src, created="day2")
    assert sync(src, dst).copied == 0
    _assert_mirrors(src, dst)


def test_failed_copy_leaves_no_manifest_and_a_rerun_completes(
    src: Path, dst: Path, monkeypatch
) -> None:
    sync(src, dst)
    (src / ENTRY / "frames.npy").write_bytes(b"rebuilt" * 50)
    _manifest(src, created="day2")
    real_copy = shutil.copy2

    def failing_copy(source, target, **kwargs):
        raise OSError("disk trouble")

    monkeypatch.setattr(sync_mod.shutil, "copy2", failing_copy)
    with pytest.raises(SyncError, match="disk trouble"):
        sync(src, dst)
    assert not (dst / MANIFEST_NAME).exists()

    monkeypatch.setattr(sync_mod.shutil, "copy2", real_copy)
    sync(src, dst)
    _assert_mirrors(src, dst)


def test_source_manifest_changing_during_the_copy_writes_none(
    src: Path, dst: Path, monkeypatch
) -> None:
    real_copy = shutil.copy2

    def copy_while_rebuilding(source, target, **kwargs):
        real_copy(source, target, **kwargs)
        _manifest(src, created="day2")

    monkeypatch.setattr(sync_mod.shutil, "copy2", copy_while_rebuilding)
    with pytest.raises(SyncError, match="changed during"):
        sync(src, dst)
    assert not (dst / MANIFEST_NAME).exists()


def test_not_enough_space_changes_nothing(src: Path, dst: Path, monkeypatch) -> None:
    sync(src, dst)
    (src / ENTRY / "frames.npy").write_bytes(b"rebuilt" * 50)
    _manifest(src, created="day2")
    before = _snapshot(dst)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(sync_mod.shutil, "disk_usage", lambda p: usage(10, 9, 1))
    with pytest.raises(SyncError, match="free"):
        sync(src, dst)
    assert _snapshot(dst) == before


class TestRefusals:
    def test_source_without_manifest(self, src: Path, dst: Path) -> None:
        (src / MANIFEST_NAME).unlink()
        with pytest.raises(SyncError, match="no cache_manifest.json"):
            sync(src, dst)
        assert not dst.exists()

    def test_unexpanded_variable_in_destination(self, src: Path, tmp_path: Path):
        with pytest.raises(SyncError, match="unexpanded"):
            sync(src, tmp_path / "$NOBODY" / "sfx_frame_cache")
        assert not (tmp_path / "$NOBODY").exists()

    def test_destination_owned_by_someone_else(
        self, src: Path, dst: Path, monkeypatch
    ) -> None:
        dst.mkdir(parents=True)
        monkeypatch.setattr(sync_mod.os, "getuid", lambda: dst.stat().st_uid + 1)
        with pytest.raises(SyncError, match="owned by"):
            sync(src, dst)
        assert list(dst.iterdir()) == []

    def test_destination_with_foreign_files(self, src: Path, dst: Path) -> None:
        dst.mkdir(parents=True)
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

    def test_copy_built_with_other_parameters(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        _manifest(src, gcn_eps=1e-3, created="day2")
        before = _snapshot(dst)
        with pytest.raises(SyncError, match="by hand"):
            sync(src, dst)
        assert _snapshot(dst) == before

    def test_marker_records_source_and_params(self, src: Path, dst: Path) -> None:
        sync(src, dst)
        marker = json.loads((dst / MARKER_NAME).read_text())
        assert marker == {"source": str(src.resolve()), "params": {"gcn_eps": 1e-6}}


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
