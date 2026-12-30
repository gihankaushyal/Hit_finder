"""``--seed`` reaches the run name and the collision gate in both training entry points.

The override must be applied before the checkpoint-collision gate and ``fold_run_name`` read
``cfg["seed"]``; otherwise a seed-43 launch would check (or, with ``--override-training``,
delete) the seed-42 checkpoint. A finished seed-42 run is planted, so a misplaced override
fails the gate here.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

FOLD = {"fold_id": 1, "test_detector": "AGIPD"}


def _plant_finished_run(tmp_path, run_name):
    d = tmp_path / "checkpoints" / run_name
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"seed 42")


def _finetune(tmp_path, monkeypatch, extra_argv):
    from src.training import train_ssl_finetune as tf

    cfg = {"seed": 42, "wandb": {"project": "p"}, "lodo": {}}
    seen = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tf, "load_config", lambda path: cfg)
    monkeypatch.setattr(tf, "read_pretrain_epoch", lambda path: 7)
    monkeypatch.setattr(tf, "frame_cache_from_cfg", lambda c: None)
    monkeypatch.setattr(tf, "get_hitfinder", lambda c: None)
    monkeypatch.setattr(tf, "build_sessions", lambda lodo: ([], {}))
    monkeypatch.setattr(tf, "build_lodo_folds", lambda: [FOLD])
    monkeypatch.setattr(tf, "build_session_stratified_split", lambda *a, **k: {})
    monkeypatch.setattr(tf, "save_split_artifact", lambda *a, **k: None)
    monkeypatch.setattr(tf, "SPLIT_DIR", tmp_path / "splits")
    monkeypatch.setattr(tf, "build_finetune_model_builder", lambda *a, **k: None)
    monkeypatch.setattr(
        tf, "_train_fold", lambda fold, split, smap, c, *a, **k: seen.append(c["seed"])
    )
    argv = ["x", "--config", "c.yaml", "--fold", "1"]
    argv += ["--run-name-prefix", "vits16-mae-v2", "--pretrain-checkpoint", "p.pt"]
    argv += ["--device", "cpu", *extra_argv]
    monkeypatch.setattr(sys, "argv", argv)
    return tf, seen


def test_finetune_seed_flag_names_the_run_and_clears_the_gate(tmp_path, monkeypatch):
    _plant_finished_run(tmp_path, "vits16-mae-finetune-v2-fold1-seed42")
    tf, seen = _finetune(tmp_path, monkeypatch, ["--seed", "43"])
    tf.main()
    assert seen == [43]


def test_finetune_without_the_flag_still_hits_the_seed_42_gate(tmp_path, monkeypatch):
    _plant_finished_run(tmp_path, "vits16-mae-finetune-v2-fold1-seed42")
    tf, seen = _finetune(tmp_path, monkeypatch, [])
    with pytest.raises(SystemExit, match="seed42"):  # collision gate
        tf.main()
    assert seen == []


def _pretrain(tmp_path, monkeypatch, extra_argv):
    from src.training import train_ssl_pretrain as tp

    cfg = {
        "seed": 42,
        "wandb": {"project": "p"},
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "training": {"epochs": 1},
        "lodo": {"detector_dirs": {}},
    }
    seen = []
    monkeypatch.setattr(tp, "load_config", lambda path: cfg)
    monkeypatch.setattr(tp, "frame_cache_from_cfg", lambda c: None)
    monkeypatch.setattr(tp, "build_sessions", lambda lodo: ([], {}))
    monkeypatch.setattr("src.evaluation.benchmark.build_lodo_folds", lambda: [FOLD])
    monkeypatch.setattr(
        tp,
        "run_pretrain",
        lambda c, smap, ids, run_name, device, resume, **k: seen.append(
            (c["seed"], run_name)
        )
        or {},
    )
    argv = [
        "x",
        "--config",
        "c.yaml",
        "--fold",
        "1",
        "--run-name-prefix",
        "mae-vits16-v2",
    ]
    argv += ["--device", "cpu", *extra_argv]
    monkeypatch.setattr(sys, "argv", argv)
    return tp, seen


def _plant_pretrain_run(tmp_path, run_name):
    d = tmp_path / "checkpoints" / run_name
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"seed 42")
    return d / "last.pt"


def test_pretrain_seed_flag_names_the_run_and_clears_the_gate(tmp_path, monkeypatch):
    _plant_pretrain_run(tmp_path, "mae-vits16-v2-fold1-seed42")
    tp, seen = _pretrain(tmp_path, monkeypatch, ["--seed", "43"])
    tp.main()
    assert seen == [(43, "mae-vits16-v2-fold1-seed43")]


def test_pretrain_without_the_flag_still_hits_the_seed_42_gate(tmp_path, monkeypatch):
    _plant_pretrain_run(tmp_path, "mae-vits16-v2-fold1-seed42")
    tp, seen = _pretrain(tmp_path, monkeypatch, [])
    with pytest.raises(SystemExit, match="seed42"):  # collision gate
        tp.main()
    assert seen == []


def test_pretrain_override_with_a_seed_leaves_the_seed_42_checkpoint_alone(
    tmp_path, monkeypatch
):
    """--override-training deletes the checkpoint of the resolved run name: it must be seed 43's."""
    planted = _plant_pretrain_run(tmp_path, "mae-vits16-v2-fold1-seed42")
    tp, seen = _pretrain(tmp_path, monkeypatch, ["--seed", "43", "--override-training"])
    tp.main()
    assert planted.read_bytes() == b"seed 42"
    assert seen == [(43, "mae-vits16-v2-fold1-seed43")]


def test_pretrain_override_with_a_seed_deletes_that_seeds_checkpoint(
    tmp_path, monkeypatch
):
    """The override acts on the seed-43 run it names, and only on it."""
    tagged = []
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    # The override tags the old W&B run; keep the test off the network.
    monkeypatch.setattr(
        "src.training.wandb_identity.tag_overridden",
        lambda project, entity, run_id: tagged.append(run_id) or True,
    )
    keep = _plant_pretrain_run(tmp_path, "mae-vits16-v2-fold1-seed42")
    gone = _plant_pretrain_run(tmp_path, "mae-vits16-v2-fold1-seed43")
    tp, seen = _pretrain(tmp_path, monkeypatch, ["--seed", "43", "--override-training"])
    tp.main()
    assert keep.read_bytes() == b"seed 42"
    assert not gone.exists()
    assert seen == [(43, "mae-vits16-v2-fold1-seed43")]


@pytest.mark.parametrize("seed", [0, 4294967295])
def test_pretrain_boundary_seeds_name_the_run(tmp_path, monkeypatch, seed):
    """Seed 0 is falsy: a truthiness check would silently fall back to 42."""
    tp, seen = _pretrain(tmp_path, monkeypatch, ["--seed", str(seed)])
    tp.main()
    assert seen == [(seed, f"mae-vits16-v2-fold1-seed{seed}")]


def test_run_pretrain_hands_the_run_seed_to_the_rng_and_the_loader(monkeypatch):
    """The overridden cfg["seed"] must reach the global RNGs and the crop loader."""
    from src.training import train_ssl_pretrain as tp

    class _Stop(Exception):
        pass

    got = {}
    monkeypatch.setattr(tp, "verify_cache_or_raise", lambda cache, cfg: None)
    monkeypatch.setattr(tp, "_set_seeds", lambda s: got.update(set_seeds=s))

    def fake_loader(**kw):
        got["loader_seed"] = kw["seed"]
        raise _Stop

    monkeypatch.setattr(tp, "ssl_crop_loader", fake_loader)
    cfg = {"seed": 43, "ssl": {}, "training": {"batch_size": 1}}
    with pytest.raises(_Stop):
        tp.run_pretrain(cfg, {}, [], "mae-vits16-v2-fold1-seed43", "cpu")
    assert got == {"set_seeds": 43, "loader_seed": 43}


@pytest.mark.parametrize("bad", ["-1", "4294967296", "x"])
def test_pretrain_rejects_an_out_of_range_seed(tmp_path, monkeypatch, bad):
    tp, seen = _pretrain(tmp_path, monkeypatch, ["--seed", bad])
    with pytest.raises(SystemExit):
        tp.main()
    assert seen == []


def _asymmetric(tmp_path, monkeypatch):
    from src.training import train_asymmetric as ta

    cfg = {
        "seed": 42,
        "wandb": {"project": "p"},
        "training": {"num_workers": 0},
        "hitfinder": {"backend": "pf8"},
        "lodo": {"detector_dirs": {"AGIPD": "x"}},
    }
    seen = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ta, "load_config", lambda path: cfg)
    monkeypatch.setattr(ta, "check_crop_options", lambda c: None)
    monkeypatch.setattr(ta, "get_hitfinder", lambda c: None)
    monkeypatch.setattr(ta, "frame_cache_from_cfg", lambda c: None)
    monkeypatch.setattr(
        ta,
        "build_sessions",
        lambda lodo: ([{"detector": "AGIPD", "frame_count": 1}], {}),
    )
    monkeypatch.setattr(ta, "build_lodo_folds", lambda: [FOLD])
    monkeypatch.setattr(ta, "build_session_stratified_split", lambda *a, **k: {})
    monkeypatch.setattr(ta, "save_split_artifact", lambda *a, **k: None)
    monkeypatch.setattr(
        ta,
        "_train_fold",
        lambda fold, split, smap, c, *a, **k: seen.append(c["seed"])
        or {"ap": 0.5, "test_detector": "AGIPD"},
    )
    return ta, seen


def test_asymmetric_seed_argument_names_the_run_and_clears_the_gate(
    tmp_path, monkeypatch
):
    _plant_finished_run(tmp_path, "resnet18-asymmetric-v2-fold1-seed42")
    ta, seen = _asymmetric(tmp_path, monkeypatch)
    ta.main("c.yaml", "resnet18-asymmetric-v2", folds=[1], device="cpu", seed=43)
    assert seen == [43]


def test_asymmetric_without_a_seed_still_hits_the_seed_42_gate(tmp_path, monkeypatch):
    _plant_finished_run(tmp_path, "resnet18-asymmetric-v2-fold1-seed42")
    ta, seen = _asymmetric(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="seed42"):
        ta.main("c.yaml", "resnet18-asymmetric-v2", folds=[1], device="cpu")
    assert seen == []


# --- the seed must reach the data pipeline, not only the run name ---------------------


class _Stop(Exception):
    pass


def _loader_kwargs_for_seed(tmp_path, monkeypatch, seed):
    """Run lodo._train_fold up to the training loader and return the kwargs it passed."""
    from src.training import lodo

    captured = {}

    def fake_loader(**kwargs):
        captured.update(kwargs)
        raise _Stop

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lodo, "asymmetric_loader", fake_loader)
    cfg = {
        "seed": seed,
        "model": {"backbone": "resnet18"},
        "training": {"batch_size": 2, "num_workers": 0, "epochs": 1},
        "lodo": {},
        "wandb": {},
    }
    split = {"splits": {"s1": "train"}}
    with pytest.raises(_Stop):
        lodo._train_fold(FOLD, split, {"s1": "x"}, cfg, None, "cpu")
    return captured


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_train_fold_hands_the_run_seed_to_the_training_loader(
    tmp_path, monkeypatch, seed
):
    assert _loader_kwargs_for_seed(tmp_path, monkeypatch, seed)["seed"] == seed


def test_asymmetric_loader_forwards_the_seed_to_the_dataset(monkeypatch):
    from src.data import dataloader

    seen = {}

    class FakeDataset(list):
        def __init__(self, **kwargs):
            super().__init__([0])
            seen.update(kwargs)

    monkeypatch.setattr(dataloader, "AsymmetricCXIDataset", FakeDataset)
    dataloader.asymmetric_loader({}, [], None, batch_size=1, num_workers=0, seed=44)
    assert seen["seed"] == 44
    with pytest.raises(TypeError):  # a call site that forgets the seed must fail loudly
        dataloader.asymmetric_loader({}, [], None, batch_size=1, num_workers=0)


def test_different_seeds_draw_different_per_sample_streams():
    from src.data.dataset import _epoch_seed

    assert _epoch_seed(42, 0, 5, 100) != _epoch_seed(43, 0, 5, 100)


def test_default_seed_keeps_the_legacy_stream():
    from src.data.dataset import _SEED_PRIME, _epoch_seed

    assert _epoch_seed(42, 3, 7, 100) == 42 * _SEED_PRIME + 3 * 100 + 7


def test_other_seeds_do_not_alias_across_epochs_and_frames():
    """Under the linear formula seed 43 / epoch 0 equals seed 42 / epoch 20 shifted by 3 frames."""
    import numpy as np

    from src.data.dataset import _epoch_seed

    n = 50_000
    state = lambda s: np.random.default_rng(s).integers(2**62)  # noqa: E731
    assert state(_epoch_seed(43, 0, 0, n)) != state(_epoch_seed(44, 0, 0, n))
    legacy_alias = (
        1_000_003 - 20 * n
    ) % n  # frame offset where the linear mix would collide
    assert state(_epoch_seed(43, 0, legacy_alias, n)) != state(
        _epoch_seed(44, 20, 0, n)
    )
    seeds = {
        state(_epoch_seed(s, e, i, n))
        for s in (43, 44)
        for e in range(40)
        for i in range(0, 200, 7)
    }
    assert len(seeds) == 2 * 40 * len(range(0, 200, 7))


# --- shell wrappers -------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]


def _bash(script, args, shim_dir, **env):
    """Run a submit script with `sbatch`/`module`/`python` shadowed by stubs that record a call.

    The guards must fire before any of them; a guard moved too low would otherwise submit real
    SLURM jobs from the test suite.
    """
    marker = shim_dir / "called"
    for name in ("sbatch", "module", "python", "sinfo", "squeue"):
        stub = shim_dir / name
        stub.write_text(f"#!/bin/bash\necho {name} >> {marker}\nexit 99\n")
        stub.chmod(0o755)
    return subprocess.run(
        ["bash", str(REPO / "scripts" / script), *args],
        cwd=REPO,
        env={**os.environ, "PATH": f"{shim_dir}:{os.environ['PATH']}", **env},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "script,args",
    [
        (
            "submit_asymmetric_lodo_all.sh",
            ["--run-name-prefix", "resnet18-asymmetric-v2"],
        ),
        (
            "submit_ssl_finetune_all.sh",
            [
                "--run-name-prefix",
                "vits16-mae-v2",
                "--pretrain-run-prefix",
                "mae-vits16-v2",
            ],
        ),
    ],
)
def test_orchestrators_refuse_train_seed(script, args, tmp_path):
    r = _bash(script, args, tmp_path, TRAIN_SEED="43")
    assert r.returncode == 1
    assert "TRAIN_SEED" in r.stderr
    assert not (tmp_path / "called").exists()


@pytest.mark.parametrize(
    "env,msg",
    [
        ({"SEED": "43x"}, "SEED must be"),
        ({"SEED": "99999999999"}, "SEED must be"),
        ({"SEED": "4294967296"}, "SEED must be"),
        ({"SUFFIX": "a/b"}, "SUFFIX must be"),
        ({"SUFFIX": "../x"}, "SUFFIX must be"),
        ({"SUFFIX": "a..b"}, "'..'"),
    ],
)
def test_crop_diag_rejects_unsafe_seed_and_suffix(env, msg, tmp_path):
    r = _bash("submit_crop_shortcut_diag.sh", [], tmp_path, **env)
    assert r.returncode == 1
    assert msg in r.stderr
    assert not (tmp_path / "called").exists()


@pytest.mark.parametrize("seed", ["-1", "43x", "99999999999", "4294967296"])
@pytest.mark.parametrize(
    "script", ["submit_asymmetric_lodo_fold.sh", "submit_ssl_finetune.sh"]
)
def test_fold_scripts_bound_train_seed_before_any_work(script, seed, tmp_path):
    r = _bash(
        script,
        ["1", "x", "y"],
        tmp_path,
        TRAIN_SEED=seed,
        RESUME_FLAG="--inference-only",
    )
    assert r.returncode == 1
    assert "TRAIN_SEED must be" in r.stderr
    assert not (tmp_path / "called").exists()


def test_out_of_range_seed_is_a_usage_error_not_a_traceback():
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.training.train_asymmetric",
            "--config",
            "c.yaml",
            "--run-name-prefix",
            "resnet18-asymmetric-v2",
            "--seed",
            "4294967296",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        stdin=subprocess.DEVNULL,
    )
    assert r.returncode == 2
    assert "argument --seed: must be in" in r.stderr
    assert "Traceback" not in r.stderr


def test_save_split_artifact_is_atomic_and_leaves_no_temp_files(tmp_path):
    import json

    from src.evaluation.benchmark import save_split_artifact

    target = tmp_path / "fold_1.json"
    save_split_artifact({"a": 1}, target)
    save_split_artifact({"a": 2}, target)
    assert json.loads(target.read_text()) == {"a": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["fold_1.json"]


def test_save_split_artifact_cleans_its_temp_file_on_failure(tmp_path):
    from src.evaluation.benchmark import save_split_artifact

    with pytest.raises(TypeError):
        save_split_artifact({"bad": object()}, tmp_path / "fold_1.json")
    assert list(tmp_path.iterdir()) == []
