"""scripts/submit_inference_grid.sh: the jobs it builds and the environment sbatch gets.

The script is copied into a temporary repo layout with fake checkpoints and a fake
`sbatch` on PATH that records its arguments and its environment, so no SLURM is needed.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "submit_inference_grid.sh"

PILOT_RUNS = [
    "resnet18-asymmetric-v2-fold3-seed43",
    "vits16-mae-finetune-v2-fold3-seed43",
]


@pytest.fixture
def layout(tmp_path):
    """A temporary repo: the script, a fake sbatch, and the two pilot checkpoints."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / SCRIPT.name)
    for run in PILOT_RUNS:
        d = tmp_path / "checkpoints" / run
        d.mkdir(parents=True)
        (d / "best.pt").write_bytes(b"")
        (d / "results.json").write_text("{}")
    log = tmp_path / "sbatch_calls.log"
    fake = tmp_path / "bin" / "sbatch"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/bash\n"
        f'{{ printf "ARGS:"; printf " %s" "$@"; printf "\\n"; env; echo "---END---"; }} >> "{log}"\n'
        "echo 4242\n"
    )
    fake.chmod(0o755)
    return tmp_path, log


def _run(tmp_path, *args, env_extra=None):
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "USER": "tester",
        "LOGNAME": "tester",
        **(env_extra or {}),
    }
    return subprocess.run(
        ["bash", str(tmp_path / "scripts" / SCRIPT.name), *args],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )  # fmt: skip


def test_script_parses_and_help_lists_the_modes(layout):
    tmp_path, _ = layout
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    out = _run(tmp_path, "--help")
    assert out.returncode == 0
    assert "pilot" in out.stdout and "--submit" in out.stdout


def test_an_unknown_mode_is_refused(layout):
    tmp_path, _ = layout
    out = _run(tmp_path, "bogus")
    assert out.returncode != 0 and "'pilot' or 'all'" in out.stderr


def test_the_pilot_dry_run_prints_the_two_commands_and_submits_nothing(layout):
    tmp_path, log = layout
    out = _run(tmp_path, "pilot")
    assert out.returncode == 0, out.stderr
    lines = [line for line in out.stdout.splitlines() if "--job-name" in line]
    assert len(lines) == 2
    r18, ft = (
        sorted(lines)[1],
        sorted(lines)[0],
    )  # sfx-infer-r18 sorts after sfx-infer-ft
    for line in lines:
        assert "TRAIN_SEED=43" in line and "RESUME_FLAG=--inference-only" in line
    assert "TRAIN_CONFIG=configs/supervised/resnet18_asymmetric.yaml" in r18
    assert "submit_asymmetric_lodo_fold.sh 3 resnet18-asymmetric-v2" in r18
    assert "TRAIN_CONFIG=configs/ssl/mae_finetune.yaml" in ft
    assert "submit_ssl_finetune.sh 3 vits16-mae-v2 mae-vits16-v2" in ft
    assert "dry run" in out.stdout
    assert not log.exists()  # sbatch was never called


def test_submit_runs_sbatch_in_a_clean_environment_and_writes_a_manifest(layout):
    tmp_path, log = layout
    out = _run(
        tmp_path, "pilot", "--submit",
        env_extra={"CONDA_PREFIX": "/some/env", "PYTHONPATH": "/etc/python"},
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    calls = log.read_text().split("---END---")[:-1]
    assert len(calls) == 2
    for call in calls:
        # The bug: with --export=ALL the job inherited the submitting shell's
        # environment and `source activate sfx-hitfinder` left the base python.
        assert "CONDA_PREFIX=" not in call and "PYTHONPATH=" not in call
        assert "--parsable" in call and "--time=06:00:00" in call
    manifests = list((tmp_path / "logs").glob("inference_grid_pilot_*.txt"))
    assert len(manifests) == 1
    rows = manifests[0].read_text().splitlines()
    assert sorted(r.split()[1] for r in rows) == sorted(
        f"checkpoints/{r}" for r in PILOT_RUNS
    )
    assert all(r.startswith("4242 ") for r in rows)


def test_a_run_that_already_has_an_inference_result_is_skipped(layout):
    tmp_path, _ = layout
    (tmp_path / "checkpoints" / PILOT_RUNS[0] / "results.inference.json").write_text(
        "{}"
    )
    out = _run(tmp_path, "pilot")
    assert out.returncode == 0, out.stderr
    assert sum("--job-name" in line for line in out.stdout.splitlines()) == 1
    assert "skip (results.inference.json exists)" in out.stdout
    assert "skipped: 1" in out.stdout


def test_a_missing_checkpoint_stops_with_exit_one(layout):
    tmp_path, _ = layout
    (tmp_path / "checkpoints" / PILOT_RUNS[1] / "best.pt").unlink()
    out = _run(tmp_path, "pilot")
    assert out.returncode == 1
    assert "MISSING" in out.stderr and PILOT_RUNS[1] in out.stderr


def test_all_mode_covers_the_96_grid_runs(layout):
    tmp_path, _ = layout
    shutil.rmtree(tmp_path / "checkpoints")  # nothing exists: every run is reported
    out = _run(tmp_path, "all")
    assert out.returncode == 1
    assert out.stderr.count("MISSING") == 96  # 8 arms x 4 folds x 3 seeds


def test_every_config_of_the_arms_table_exists():
    paths = set(re.findall(r"configs/[\w/.-]+\.yaml", SCRIPT.read_text()))
    assert len(paths) == 6
    assert all((ROOT / p).is_file() for p in paths), paths
