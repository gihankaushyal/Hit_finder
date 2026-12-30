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
    # One comma-joined --export argument: a space or a second --export would drop a variable.
    assert all(
        "--export=ALL,RESUME_FLAG=--resume-training,TRAIN_SEED=43 " in c for c in calls
    )
    assert "seed 43" in result.stdout.lower()


def test_without_the_flag_no_seed_is_exported(sandbox):
    result = _run_all(sandbox, ["--folds", "1"])
    assert result.returncode == 0, result.stderr
    calls = _fold_calls(sandbox[2])
    assert "TRAIN_SEED" not in sandbox[2].read_text()
    # Exactly the resume flag: no stray trailing comma, nothing dropped.
    assert all("--export=ALL,RESUME_FLAG=--resume-training " in c for c in calls)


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
    assert (
        f"checkpoints/{PREFIX}-fold1-seed43/last.pt" in result.stdout
    )  # asked about seed43
    assert "TRAIN_SEED=43" in _fold_calls(sandbox[2])[0]


@pytest.mark.parametrize("seed, shown", [("08", "8"), ("09", "9"), ("0", "0")])
def test_octal_looking_seeds_are_read_as_decimal(sandbox, seed, shown):
    """Without the 10# prefix bash reads 08 as an invalid octal number and refuses it."""
    result = _run_all(sandbox, ["--folds", "1", "--seed", seed])
    assert result.returncode == 0, result.stderr
    assert f"TRAIN_SEED={shown} " in _fold_calls(sandbox[2])[0]


@pytest.mark.parametrize("seed", ["0", "4294967295"])
def test_boundary_seeds_are_accepted(sandbox, seed):
    """Seed 0 must not fall back to the config's 42 through a truthiness check."""
    result = _run_all(sandbox, ["--folds", "1", "--seed", seed])
    assert result.returncode == 0, result.stderr
    assert f"TRAIN_SEED={seed} " in _fold_calls(sandbox[2])[0]


def test_empty_train_seed_in_the_environment_is_refused(sandbox):
    result = _run_all(sandbox, ["--folds", "1"], env_extra={"TRAIN_SEED": ""})
    assert result.returncode != 0
    assert "TRAIN_SEED" in result.stderr
    assert not sandbox[2].exists()


@pytest.mark.parametrize("bad", ["abc", "-1", "4294967296", "99999999999999999999"])
def test_bad_seed_is_refused_before_anything_is_submitted(sandbox, bad):
    result = _run_all(sandbox, ["--folds", "1", "--seed", bad])
    assert result.returncode != 0
    assert (
        "--seed must be an integer" in result.stderr
    )  # the validator, not another failure
    assert not sandbox[2].exists()


def test_empty_seed_value_is_refused_before_anything_is_submitted(sandbox):
    result = _run_all(sandbox, ["--folds", "1", "--seed", ""])
    assert result.returncode != 0
    assert "--seed requires a value" in result.stderr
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


@pytest.fixture
def single(tmp_path):
    """Run the single-fold script against a stub interpreter and read back its argv.

    SFX_PYTHON_BIN points at a stub that records its arguments, so the script's last hop (env var to
    python argv) is exercised for real and no training can start. `module` and `source activate`
    are stubbed on PATH, and `.secrets/wandb.env` is an empty placeholder in the temp directory.
    The directory has no `src/` either, so even a script that ignored SFX_PYTHON_BIN would fail at once.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    argv_log = tmp_path / "python_argv.txt"
    stub = bin_dir / "python"
    stub.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{argv_log}"\n')
    stub.chmod(0o755)
    for name in ("module", "activate"):
        (bin_dir / name).write_text("#!/bin/bash\n:\n")
        (bin_dir / name).chmod(0o755)
    (tmp_path / ".secrets").mkdir()
    (tmp_path / ".secrets" / "wandb.env").write_text("# placeholder\n")

    def run(env_extra=None, args=("1", PREFIX)):
        # An exported `module` shell function would shadow the stub on PATH, and BASH_ENV
        # (lmod's init on the cluster) redefines it in every new bash.
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TRAIN_SEED", "CACHE_NVME", "RESUME_FLAG", "BASH_ENV")
            and not k.startswith("BASH_FUNC_")
        }
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["SFX_PYTHON_BIN"] = str(stub)
        env.update(env_extra or {})
        result = subprocess.run(
            ["bash", str(SINGLE), *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        argv = argv_log.read_text().splitlines() if argv_log.exists() else None
        return result, argv

    return run


def _pair(argv, flag):
    """The value following `flag` in argv, or None when the flag is absent."""
    return argv[argv.index(flag) + 1] if flag in argv else None


@pytest.mark.parametrize("seed", ["43", "0", "4294967295"])
def test_single_fold_script_passes_the_seed_to_python(single, seed):
    result, argv = single({"TRAIN_SEED": seed})
    assert result.returncode == 0, result.stderr
    assert _pair(argv, "--seed") == seed
    assert _pair(argv, "--fold") == "1"
    assert _pair(argv, "--run-name-prefix") == PREFIX


def test_single_fold_script_without_a_seed_passes_none(single):
    result, argv = single()
    assert result.returncode == 0, result.stderr
    assert "--seed" not in argv


def test_single_fold_seed_coexists_with_the_other_options(single):
    result, argv = single(
        {"TRAIN_SEED": "43", "CACHE_NVME": "/nvme/cache"}, args=("2", PREFIX, "7")
    )
    assert result.returncode == 0, result.stderr
    assert _pair(argv, "--seed") == "43"
    assert _pair(argv, "--cache-nvme") == "/nvme/cache"
    assert _pair(argv, "--epochs") == "7"
    assert _pair(argv, "--fold") == "2"


@pytest.mark.parametrize(
    "bad", ["abc", "-1", "4294967296", "99999999999999999999", "", " 43"]
)
def test_single_fold_script_refuses_a_bad_train_seed(single, bad):
    """An empty value is refused too: read as "no seed" it would quietly run seed 42."""
    result, argv = single({"TRAIN_SEED": bad})
    assert result.returncode != 0
    assert "TRAIN_SEED must be an integer" in result.stderr
    assert argv is None  # python was never reached


@pytest.mark.parametrize("seed, value", [("08", 8), ("09", 9), ("043", 43)])
def test_single_fold_leading_zero_seed_means_what_python_reads(single, seed, value):
    """Bash validates with 10#, so 08 and 09 are accepted; python must read the same number."""
    from src.utils.config import seed_arg

    result, argv = single({"TRAIN_SEED": seed})
    assert result.returncode == 0, result.stderr
    assert seed_arg(_pair(argv, "--seed")) == value


def test_single_fold_logs_which_interpreter_ran(single):
    result, argv = single()
    assert result.returncode == 0, result.stderr
    assert "python: " in result.stdout
