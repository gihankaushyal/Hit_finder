"""scripts/submit_inference_grid.sh: the jobs it builds and the environment sbatch gets.

The script is copied into a temporary repo layout with fake checkpoints, a fake `sbatch`
(records its arguments and its environment) and a fake `squeue` on PATH, so no SLURM is needed.
"""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "submit_inference_grid.sh"

PILOT_RUNS = [
    "resnet18-asymmetric-v2-fold3-seed43",
    "vits16-mae-finetune-v2-fold3-seed43",
]

# arm -> (run prefix, run suffix, config file, submit script, --run-suffix value, --linear-probe)
# Written out here from the checkpoint names and the submit lines of the original jobs, not
# derived from the script, so a typo in the script's table shows up.
ASYM = "submit_asymmetric_lodo_fold.sh"
SSL = "submit_ssl_finetune.sh"
ARMS = {
    "r18": ("resnet18-asymmetric-v2", "", "supervised/resnet18_asymmetric", ASYM, None, False),
    "r18-jitter": ("resnet18-asymmetric-v2", "-jitter", "supervised/resnet18_asymmetric_jitter", ASYM, None, False),
    "ft": ("vits16-mae-finetune-v2", "", "ssl/mae_finetune", SSL, None, False),
    "ft-jitter": ("vits16-mae-finetune-v2", "-jitter", "ssl/mae_finetune_jitter", SSL, "jitter", False),
    "ft-careful": ("vits16-mae-finetune-v2", "-careful", "ssl/mae_finetune_careful", SSL, "careful", False),
    "ft-careful-jitter": ("vits16-mae-finetune-v2", "-careful-jitter", "ssl/mae_finetune_careful_jitter", SSL, "careful-jitter", False),
    "probe": ("vits16-mae-probe-v2", "", "ssl/mae_finetune", SSL, None, True),
    "probe-jitter": ("vits16-mae-probe-v2", "-jitter", "ssl/mae_finetune_jitter", SSL, "jitter", True),
}  # fmt: skip


def _make_run(root, run, inference=None):
    d = root / "checkpoints" / run
    d.mkdir(parents=True)
    (d / "best.pt").write_bytes(b"")
    (d / "results.json").write_text("{}")
    old = 1_000_000_000  # best.pt is older than any inference result written now
    os.utime(d / "best.pt", (old, old))
    if inference is not None:
        (d / "results.inference.json").write_text(inference)
    return d


@pytest.fixture
def layout(tmp_path):
    """A temporary repo: the script, a fake sbatch and squeue, and the two pilot checkpoints."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / SCRIPT.name)
    for run in PILOT_RUNS:
        _make_run(tmp_path, run)
    log, queue = tmp_path / "sbatch_calls.log", tmp_path / "queue.txt"
    fail, empty = tmp_path / "fail_second", tmp_path / "empty_id"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "sbatch").write_text(
        "#!/bin/bash\n"
        f'{{ printf "ARGS:"; printf " %s" "$@"; printf "\\n"; env; echo "---END---"; }} >> "{log}"\n'
        f'if [ -e "{fail}" ] && [ "$(grep -c "^ARGS:" "{log}")" -ge 2 ]; then\n'
        '  echo "sbatch: error: queue full" >&2; exit 1\nfi\n'
        f'if [ -e "{empty}" ]; then exit 0; fi\n'
        "echo 4242\n"
    )
    (bindir / "squeue").write_text(
        "#!/bin/bash\n"
        f'if [ -e "{tmp_path / "squeue_fails"}" ]; then\n'
        '  echo "squeue: error: Unable to contact slurm controller" >&2; exit 1\nfi\n'
        f'cat "{queue}" 2>/dev/null || true\n'
    )
    for f in bindir.iterdir():
        f.chmod(0o755)
    return tmp_path


def _run(tmp_path, *args, env_extra=None, drop=()):
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "USER": "tester",
        "LOGNAME": "tester",
        **(env_extra or {}),
    }
    for name in drop:
        env.pop(name)
    return subprocess.run(
        ["bash", str(tmp_path / "scripts" / SCRIPT.name), *args],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )  # fmt: skip


def _job_lines(stdout):
    """The printed commands, as token lists."""
    return [shlex.split(line) for line in stdout.splitlines() if "--job-name" in line]


def test_script_parses_and_help_lists_the_modes(layout):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    out = _run(layout, "--help")
    assert out.returncode == 0
    assert "pilot" in out.stdout and "--submit" in out.stdout


def test_an_unknown_mode_is_refused(layout):
    out = _run(layout, "bogus")
    assert out.returncode != 0 and "'pilot' or 'all'" in out.stderr


def test_the_pilot_dry_run_prints_the_two_commands_and_submits_nothing(layout):
    out = _run(layout, "pilot")
    assert out.returncode == 0, out.stderr
    jobs = _job_lines(out.stdout)
    assert len(jobs) == 2
    by_name = {t: j for j in jobs for t in j if t.startswith("--job-name=")}
    r18, ft = by_name["--job-name=sfx-infer-r18"], by_name["--job-name=sfx-infer-ft"]
    for job in jobs:
        # the command is printed as it is run: under env -i, with its home and user
        assert job[:2] == ["env", "-i"] and job[2].startswith("HOME=")
        assert "--export=ALL,TRAIN_SEED=43,RESUME_FLAG=--inference-only," in " ".join(
            job
        )
    assert "TRAIN_CONFIG=configs/supervised/resnet18_asymmetric.yaml" in " ".join(r18)
    assert r18[-3:] == [
        "scripts/submit_asymmetric_lodo_fold.sh",
        "3",
        "resnet18-asymmetric-v2",
    ]
    assert "TRAIN_CONFIG=configs/ssl/mae_finetune.yaml" in " ".join(ft)
    assert ft[-4:] == [
        "scripts/submit_ssl_finetune.sh",
        "3",
        "vits16-mae-v2",
        "mae-vits16-v2",
    ]
    assert "dry run" in out.stdout
    assert not (layout / "sbatch_calls.log").exists()  # sbatch was never called


def test_submit_runs_sbatch_in_a_clean_environment_and_writes_a_manifest(layout):
    out = _run(
        layout, "pilot", "--submit",
        env_extra={"CONDA_PREFIX": "/some/env", "PYTHONPATH": "/etc/python"},
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    calls = (layout / "sbatch_calls.log").read_text().split("---END---")[:-1]
    assert len(calls) == 2
    for call in calls:
        # The bug: with --export=ALL the job inherited the submitting shell's
        # environment and `source activate sfx-hitfinder` left the base python.
        assert "CONDA_PREFIX=" not in call and "PYTHONPATH=" not in call
        assert "HOME=" in call and "PATH=/usr/local/bin:/usr/bin:/bin" in call
        assert "--parsable" in call and "--time=06:00:00" in call
        assert "TRAIN_SEED=43,RESUME_FLAG=--inference-only" in call
    manifests = list((layout / "logs").glob("inference_grid_pilot_*.txt"))
    assert len(manifests) == 1
    rows = manifests[0].read_text().splitlines()
    assert sorted(r.split()[1] for r in rows) == sorted(
        f"checkpoints/{r}" for r in PILOT_RUNS
    )
    assert all(r.startswith("4242 ") for r in rows)


def test_submit_works_when_user_is_not_set(layout):
    out = _run(layout, "pilot", "--submit", drop=("USER", "LOGNAME"))
    assert out.returncode == 0, out.stderr
    assert len((layout / "sbatch_calls.log").read_text().split("---END---")) == 3


def test_submit_is_refused_while_an_earlier_batch_is_queued(layout):
    (layout / "queue.txt").write_text("sfx-infer-ft\nsomething-else\n")
    out = _run(layout, "pilot", "--submit")
    assert out.returncode == 1 and "still pending or running" in out.stderr
    assert not (layout / "sbatch_calls.log").exists()  # nothing submitted twice
    assert not (layout / "logs").exists()
    assert _run(layout, "pilot").returncode == 0  # a dry run is not blocked


def test_submit_stops_when_squeue_fails(layout):
    (layout / "squeue_fails").touch()
    out = _run(layout, "pilot", "--submit")
    assert out.returncode == 1
    assert "squeue failed" in out.stderr and "Unable to contact" in out.stderr
    assert not (layout / "sbatch_calls.log").exists()  # the guard fails closed
    assert _run(layout, "pilot").returncode == 0  # a dry run does not need squeue


def test_submit_stops_when_squeue_is_missing(layout):
    if shutil.which("squeue", path="/usr/bin:/bin"):
        pytest.skip("a real squeue is installed in /usr/bin or /bin")
    (layout / "bin" / "squeue").unlink()
    out = _run(layout, "pilot", "--submit")
    assert out.returncode == 1 and "squeue not found" in out.stderr
    assert not (layout / "sbatch_calls.log").exists()


def test_a_finished_inference_result_is_skipped(layout):
    d = layout / "checkpoints" / PILOT_RUNS[0]
    (d / "results.inference.json").write_text("{}")  # written now: newer than best.pt
    (d / "scores.inference.npz").write_bytes(b"x")
    out = _run(layout, "pilot")
    assert out.returncode == 0, out.stderr
    assert len(_job_lines(out.stdout)) == 1
    assert "skip (results.inference.json is newer than best.pt, scores" in out.stdout
    assert "skipped: 1" in out.stdout


def test_a_result_without_its_scores_file_is_scored_again(layout):
    # an inference pass from before the score files existed: the JSON alone is not a finished re-score
    d = layout / "checkpoints" / PILOT_RUNS[0]
    (d / "results.inference.json").write_text("{}")
    out = _run(layout, "pilot")
    assert out.returncode == 0, out.stderr
    assert len(_job_lines(out.stdout)) == 2
    assert "has no finished re-score" in out.stderr


@pytest.mark.parametrize("content, newer", [("", True), ("{}", False)])
def test_an_empty_or_stale_inference_result_is_scored_again(layout, content, newer):
    d = layout / "checkpoints" / PILOT_RUNS[0]
    (d / "results.inference.json").write_text(content)
    (d / "scores.inference.npz").write_bytes(b"x")
    if not newer:  # a retrain wrote a newer best.pt after the inference pass
        os.utime(d / "best.pt", None)
        past = d.stat().st_mtime - 1000
        os.utime(d / "results.inference.json", (past, past))
    out = _run(layout, "pilot")
    assert out.returncode == 0, out.stderr
    assert len(_job_lines(out.stdout)) == 2
    assert "has no finished re-score" in out.stderr


def test_a_missing_checkpoint_stops_with_exit_one(layout):
    (layout / "checkpoints" / PILOT_RUNS[1] / "best.pt").unlink()
    out = _run(layout, "pilot")
    assert out.returncode == 1
    assert "MISSING" in out.stderr and PILOT_RUNS[1] in out.stderr


def test_submit_sends_nothing_when_a_run_is_missing(layout):
    (layout / "checkpoints" / PILOT_RUNS[1] / "best.pt").unlink()
    out = _run(layout, "pilot", "--submit")
    assert out.returncode == 1
    assert "MISSING" in out.stderr and "not submitting any job" in out.stderr
    assert not (layout / "sbatch_calls.log").exists()  # not even the run that is there
    assert not (layout / "logs").exists()
    # the dry run still lists the commands of the runs that are there
    dry = _run(layout, "pilot")
    assert dry.returncode == 1 and len(_job_lines(dry.stdout)) == 1
    assert "--submit would refuse" in dry.stdout and "Add --submit" not in dry.stdout


def test_a_failing_sbatch_stops_and_says_how_many_were_submitted(layout):
    (layout / "fail_second").touch()
    out = _run(layout, "pilot", "--submit")
    assert out.returncode == 1
    assert "sbatch failed" in out.stderr and "1 job(s) were submitted" in out.stderr
    (manifest,) = (layout / "logs").glob("inference_grid_pilot_*.txt")
    assert len(manifest.read_text().splitlines()) == 1


def test_an_empty_job_id_is_an_error(layout):
    (layout / "empty_id").touch()
    out = _run(layout, "pilot", "--submit")
    assert out.returncode == 1 and "returned no job id" in out.stderr
    (manifest,) = (layout / "logs").glob("inference_grid_pilot_*.txt")
    assert manifest.read_text() == ""


def test_all_mode_reports_every_one_of_the_96_runs_when_nothing_exists(layout):
    shutil.rmtree(layout / "checkpoints")
    out = _run(layout, "all")
    assert out.returncode == 1
    assert out.stderr.count("MISSING") == 96  # 8 arms x 4 folds x 3 seeds


def test_all_mode_builds_the_right_job_for_each_of_the_8_arms(layout):
    shutil.rmtree(layout / "checkpoints")
    for prefix, suffix, *_ in ARMS.values():
        for fold in (1, 2, 3, 4):
            for seed in (42, 43, 44):
                _make_run(layout, f"{prefix}-fold{fold}-seed{seed}{suffix}")
    out = _run(layout, "all")
    # every expected run folder exists, so a wrong pattern in the script would be MISSING
    assert out.returncode == 0, out.stderr
    assert "jobs: 96" in out.stdout
    jobs = _job_lines(out.stdout)
    for arm, (_, _, cfg, script, run_suffix, probe) in ARMS.items():
        mine = [j for j in jobs if f"--job-name=sfx-infer-{arm}" in j]
        assert len(mine) == 12, arm
        combos = set()
        for job in mine:
            export = next(t for t in job if t.startswith("--export="))
            assert f"TRAIN_CONFIG=configs/{cfg}.yaml" in export, arm
            seed = int(export.split("TRAIN_SEED=")[1].split(",")[0])
            i = job.index(f"scripts/{script}")
            fold, rest = int(job[i + 1]), job[i + 2 :]
            want = (
                ["resnet18-asymmetric-v2"]
                if script == ASYM
                else ["vits16-mae-v2", "mae-vits16-v2"]
            )
            want += ["--linear-probe"] if probe else []
            want += ["--run-suffix", run_suffix] if run_suffix else []
            assert rest == want, (arm, rest)
            combos.add((fold, seed))
        assert combos == {(f, s) for f in (1, 2, 3, 4) for s in (42, 43, 44)}, arm


def test_every_config_of_the_arms_table_exists():
    for _, _, cfg, *_ in ARMS.values():
        assert (ROOT / "configs" / f"{cfg}.yaml").is_file(), cfg


def test_the_resnet_jitter_suffix_comes_from_its_config_as_the_table_expects():
    # The ResNet18 arms pass no --run-suffix: the run folder's suffix is the config's own.
    def suffix(name):
        cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
        return (cfg.get("wandb") or {}).get("run_suffix", "")

    assert suffix("supervised/resnet18_asymmetric") == ""
    assert suffix("supervised/resnet18_asymmetric_jitter") == "-jitter"
