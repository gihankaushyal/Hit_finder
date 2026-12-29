"""``--seed`` / ``TRAIN_SEED`` in the MAE pretrain submit scripts.

The orchestrator is run for real with a stub ``sbatch`` first on PATH, so nothing is queued:
the stub records its arguments. ``TRAIN_SEED`` must reach every fold job, and the
checkpoint-exists prompt must look at the directory of the seed that will actually run.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
ALL = SCRIPTS / "submit_ssl_pretrain_all.sh"
SINGLE = SCRIPTS / "submit_ssl_pretrain.sh"
PREFIX = "mae-vits16-v2"


@pytest.fixture
def sandbox(tmp_path):
    """A working directory with the repo's configs, a stub sbatch and its call log."""
    (tmp_path / "configs").symlink_to(REPO / "configs")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "sbatch_calls.txt"
    stub = bin_dir / "sbatch"
    stub.write_text(f'#!/bin/bash\necho "$@" >> "{log}"\necho 100\n')
    stub.chmod(0o755)
    return tmp_path, bin_dir, log


def _run_all(sandbox, args, stdin="", env_extra=None):
    cwd, bin_dir, _ = sandbox
    env = {k: v for k, v in os.environ.items() if k != "TRAIN_SEED"}
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env.update(env_extra or {})
    return subprocess.run(
        ["bash", str(ALL), "--run-name-prefix", PREFIX, *args],
        cwd=cwd,
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
    )


def _fold_calls(log):
    return [
        line
        for line in log.read_text().splitlines()
        if "submit_ssl_pretrain.sh" in line
    ]


def _plant(cwd, seed):
    d = cwd / "checkpoints" / f"{PREFIX}-fold1-seed{seed}"
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"x")


def test_seed_reaches_every_fold_job(sandbox):
    result = _run_all(sandbox, ["--folds", "1", "2", "--seed", "43"])
    assert result.returncode == 0, result.stderr
    calls = _fold_calls(sandbox[2])
    assert len(calls) == 2
    assert all(
        "TRAIN_SEED=43" in c and "RESUME_FLAG=--resume-training" in c for c in calls
    )
    assert "seed 43" in result.stdout.lower()


def test_without_the_flag_no_seed_is_exported(sandbox):
    result = _run_all(sandbox, ["--folds", "1"])
    assert result.returncode == 0, result.stderr
    assert "TRAIN_SEED" not in sandbox[2].read_text()


def test_prompt_looks_at_the_directory_of_the_requested_seed(sandbox):
    _plant(sandbox[0], 43)
    result = _run_all(sandbox, ["--folds", "1", "--seed", "43"], stdin="override\n")
    assert result.returncode == 0, result.stderr
    assert f"checkpoints/{PREFIX}-fold1-seed43/last.pt" in result.stdout
    assert "RESUME_FLAG=--override-training" in _fold_calls(sandbox[2])[0]


def test_a_seed_42_checkpoint_does_not_trigger_the_prompt_for_seed_43(sandbox):
    _plant(sandbox[0], 42)
    result = _run_all(
        sandbox, ["--folds", "1", "--seed", "43"]
    )  # no stdin: a prompt would abort
    assert result.returncode == 0, result.stderr
    assert "already exists" not in result.stdout
    assert "RESUME_FLAG=--resume-training" in _fold_calls(sandbox[2])[0]


def test_leading_zeros_name_the_same_seed_python_uses(sandbox):
    _plant(sandbox[0], 43)
    result = _run_all(sandbox, ["--folds", "1", "--seed", "043"], stdin="resume\n")
    assert result.returncode == 0, result.stderr
    assert "TRAIN_SEED=43" in _fold_calls(sandbox[2])[0]


@pytest.mark.parametrize("bad", ["abc", "-1", "4294967296", "", "99999999999999999999"])
def test_bad_seed_is_refused_before_anything_is_submitted(sandbox, bad):
    result = _run_all(sandbox, ["--seed", bad])
    assert result.returncode != 0
    assert not sandbox[2].exists()


def test_stray_train_seed_in_the_environment_is_refused(sandbox):
    result = _run_all(sandbox, ["--folds", "1"], env_extra={"TRAIN_SEED": "44"})
    assert result.returncode != 0
    assert "TRAIN_SEED" in result.stderr
    assert not sandbox[2].exists()


def test_help_documents_the_flag():
    out = subprocess.run(["bash", str(ALL), "--help"], capture_output=True, text=True)
    assert out.returncode == 0
    assert "--seed" in out.stdout


# --- the single-fold script ------------------------------------------------------------


def _run_single(tmp_path, train_seed):
    """Run the single-fold script from a directory with no `.secrets/`.

    The script's `source .secrets/wandb.env` then fails before it reaches python, so this can
    never start a real training run, whatever the seed handling does.
    """
    assert not (tmp_path / ".secrets").exists()
    env = {**os.environ, "TRAIN_SEED": train_seed}
    return subprocess.run(
        ["bash", str(SINGLE), "1", PREFIX],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("bad", ["abc", "-1", "4294967296", "99999999999999999999"])
def test_single_fold_script_refuses_a_bad_train_seed(tmp_path, bad):
    result = _run_single(tmp_path, bad)
    assert result.returncode != 0
    assert "TRAIN_SEED must be an integer" in result.stderr


def test_single_fold_script_accepts_a_valid_train_seed(tmp_path):
    result = _run_single(tmp_path, "43")
    assert "TRAIN_SEED must be an integer" not in result.stderr


def test_single_fold_script_passes_the_seed_to_python():
    text = SINGLE.read_text()
    assert 'SEED_ARGS=(--seed "${TRAIN_SEED}")' in text
    assert '"${SEED_ARGS[@]}"' in text
    assert "TRAIN_SEED" in text.split("#SBATCH", 1)[0]  # documented in the header
