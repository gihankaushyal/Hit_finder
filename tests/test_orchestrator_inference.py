"""Orchestrator behaviour for the `inference` answer, run against a stub sbatch.

Every script runs in a temp directory with a fake `sbatch` first on PATH that only
logs its arguments; no test here can reach the real scheduler.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"

STUB_SBATCH = """#!/bin/bash
n=$(cat "$STUB_DIR/counter" 2>/dev/null || echo 100); n=$((n+1)); echo "$n" > "$STUB_DIR/counter"
echo "$n: $*" >> "$STUB_DIR/sbatch.log"
echo "$n"
"""

FINETUNE_ALL = "submit_ssl_finetune_all.sh"
TRACK1_ALL = "submit_asymmetric_lodo_all.sh"
PRETRAIN_ALL = "submit_ssl_pretrain_all.sh"
PRETRAIN_PREFIX = "mae-vits16-v2"
FINETUNE_RUN = "vits16-mae-finetune-v2-fold1-seed42"
PROBE_RUN = "vits16-mae-probe-v2-fold1-seed42"
TRACK1_RUN = "resnet18-asymmetric-v2-fold1-seed42"


@pytest.fixture
def sandbox(tmp_path):
    work = tmp_path / "repo"
    (work / "scripts").mkdir(parents=True)
    for sub in ("ssl", "supervised"):
        (work / "configs" / sub).mkdir(parents=True)
        for cfg in (REPO / "configs" / sub).glob("*.yaml"):
            shutil.copy(cfg, work / "configs" / sub / cfg.name)
    shutil.copy(REPO / "configs" / "base.yaml", work / "configs" / "base.yaml")
    for script in (FINETUNE_ALL, TRACK1_ALL, PRETRAIN_ALL):
        shutil.copy(SCRIPTS / script, work / "scripts" / script)
    stub_dir, bin_dir = tmp_path / "stub", tmp_path / "bin"
    stub_dir.mkdir()
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(STUB_SBATCH)
    sbatch.chmod(sbatch.stat().st_mode | stat.S_IEXEC)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_DIR": str(stub_dir),
    }
    for var in ("RESUME_FLAG", "SLURM_RESTART_COUNT", "CACHE_NVME", "TRAIN_SEED"):
        env.pop(var, None)
    # A broken fixture must fail loudly instead of reaching the real scheduler.
    resolved = subprocess.run(
        ["bash", "-c", "command -v sbatch"], env=env, capture_output=True, text=True
    ).stdout.strip()
    assert resolved == str(sbatch)
    return work, env, stub_dir


def _run(work, env, script, *args, stdin=""):
    return subprocess.run(
        ["bash", f"scripts/{script}", *args],
        cwd=work,
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _log(stub_dir) -> list[str]:
    path = stub_dir / "sbatch.log"
    return path.read_text().splitlines() if path.exists() else []


def _best_pt(work: Path, run_name: str) -> None:
    run_dir = work / "checkpoints" / run_name
    run_dir.mkdir(parents=True)
    (run_dir / "best.pt").write_bytes(b"x")


def _pretrain_ckpt(work: Path, fold: int = 1) -> None:
    run_dir = work / "checkpoints" / f"{PRETRAIN_PREFIX}-fold{fold}-seed42"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "last.pt").write_bytes(b"x")


FT_ARGS = [
    "--run-name-prefix",
    "vits16-mae-v2",
    "--pretrain-run-prefix",
    PRETRAIN_PREFIX,
    "--folds",
    "1",
]


class TestFinetuneOrchestrator:
    def test_inference_answer_needs_no_pretrain_checkpoint(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, FINETUNE_RUN)
        proc = _run(
            work, env, FINETUNE_ALL, *FT_ARGS, "--no-probe", stdin="inference\n"
        )
        assert proc.returncode == 0, proc.stderr
        jobs = [line for line in _log(stub) if "submit_ssl_finetune.sh" in line]
        assert len(jobs) == 1
        assert "RESUME_FLAG=--inference-only" in jobs[0]

    def test_a_fold_that_will_train_still_needs_its_pretrain_checkpoint(self, sandbox):
        work, env, stub = sandbox
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS, "--no-probe")
        assert proc.returncode == 1
        assert "pretrain checkpoint not found" in proc.stderr
        assert _log(stub) == []

    def test_mixed_answers_one_trains_one_infers(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, FINETUNE_RUN)  # fine-tune finished -> answer inference
        _pretrain_ckpt(work)  # probe has no best.pt -> trains, needs this
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS, stdin="inference\n")
        assert proc.returncode == 0, proc.stderr
        flags = {
            ("probe" if "--linear-probe" in line else "finetune"): line
            for line in _log(stub)
            if "submit_ssl_finetune.sh" in line
        }
        assert "RESUME_FLAG=--inference-only" in flags["finetune"]
        assert "RESUME_FLAG=--resume-training" in flags["probe"]

    def test_all_inference_answers_skip_the_pretrain_requirement(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, FINETUNE_RUN)
        _best_pt(work, PROBE_RUN)
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS, stdin="inference\ninference\n")
        assert proc.returncode == 0, proc.stderr
        jobs = [line for line in _log(stub) if "submit_ssl_finetune.sh" in line]
        assert len(jobs) == 2
        assert all("RESUME_FLAG=--inference-only" in j for j in jobs)

    def test_prompt_names_the_three_answers_and_rejects_others(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, FINETUNE_RUN)
        proc = _run(
            work,
            env,
            FINETUNE_ALL,
            *FT_ARGS,
            "--no-probe",
            stdin="bogus\ninference\n",
        )
        assert proc.returncode == 0, proc.stderr
        assert "'inference'" in proc.stdout
        assert "Please type exactly" in proc.stdout

    def test_a_fold_that_trains_anyway_is_checked_before_any_prompt(self, sandbox):
        """Fine-tune finished (would prompt), probe never ran (trains) and the pretrain
        checkpoint is missing: report that first, not after the user answered."""
        work, env, stub = sandbox
        _best_pt(work, FINETUNE_RUN)
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS, stdin="")
        assert proc.returncode == 1
        assert "pretrain checkpoint not found" in proc.stderr
        assert "No answer read" not in proc.stderr
        assert "Type 'resume'" not in proc.stdout
        assert _log(stub) == []

    def test_eof_at_the_prompt_submits_nothing(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, FINETUNE_RUN)
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS, "--no-probe", stdin="")
        assert proc.returncode == 1
        assert _log(stub) == []


class TestTrack1Orchestrator:
    ARGS = ["--run-name-prefix", "resnet18-asymmetric-v2", "--folds", "1"]

    def test_inference_answer_reaches_the_fold_job(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, TRACK1_RUN)
        proc = _run(work, env, TRACK1_ALL, *self.ARGS, stdin="inference\n")
        assert proc.returncode == 0, proc.stderr
        jobs = [line for line in _log(stub) if "submit_asymmetric_lodo_fold.sh" in line]
        assert len(jobs) == 1
        assert "RESUME_FLAG=--inference-only" in jobs[0]

    def test_resume_and_override_answers_still_work(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, TRACK1_RUN)
        for answer, flag in (
            ("resume", "--resume-training"),
            ("override", "--override-training"),
        ):
            (stub / "sbatch.log").unlink(missing_ok=True)
            proc = _run(work, env, TRACK1_ALL, *self.ARGS, stdin=f"{answer}\n")
            assert proc.returncode == 0, proc.stderr
            jobs = [
                line for line in _log(stub) if "submit_asymmetric_lodo_fold.sh" in line
            ]
            assert f"RESUME_FLAG={flag}" in jobs[0]


class TestJobScripts:
    def test_finetune_job_skips_the_pretrain_requirement_for_inference(self):
        text = (SCRIPTS / "submit_ssl_finetune.sh").read_text()
        assert '[[ "${RESUME_FLAG}" == "--inference-only" ]]' in text
        assert "PRETRAIN_ARGS=()" in text
        assert '"${PRETRAIN_ARGS[@]}"' in text
        # the unconditional --pretrain-checkpoint argument is gone
        assert '--pretrain-checkpoint "${PRETRAIN_CKPT}" \\' not in text

    @pytest.mark.parametrize(
        "script", ["submit_ssl_finetune.sh", "submit_asymmetric_lodo_fold.sh"]
    )
    def test_job_scripts_document_the_third_value(self, script):
        assert "--inference-only" in (SCRIPTS / script).read_text()

    def test_finetune_orchestrator_runs_its_preflight_after_the_prompts(self):
        text = (SCRIPTS / FINETUNE_ALL).read_text()
        assert text.index("PROBE_FLAGS[${fold}]=") < text.rindex("MISSING=0")


def _track1_run(fold: int) -> str:
    return f"resnet18-asymmetric-v2-fold{fold}-seed42"


def _train_jobs(stub) -> list[str]:
    return [line for line in _log(stub) if "submit_asymmetric_lodo_fold.sh" in line]


class TestTrack1SeedLookup:
    ARGS = ["--run-name-prefix", "resnet18-asymmetric-v2", "--folds", "1"]

    def test_nested_seed_is_ignored(self, sandbox):
        """An indented `seed:` must not be mistaken for the top-level seed."""
        work, env, stub = sandbox
        cfg = work / "configs" / "supervised" / "resnet18_asymmetric.yaml"
        cfg.write_text("model:\n  seed: 5\n" + cfg.read_text())
        _best_pt(work, TRACK1_RUN)  # seed 42 checkpoint exists -> the prompt must fire
        proc = _run(work, env, TRACK1_ALL, *self.ARGS, stdin="override\n")
        assert proc.returncode == 0, proc.stderr
        assert "RESUME_FLAG=--override-training" in _train_jobs(stub)[0]

    def test_missing_seed_is_a_clear_error_and_submits_nothing(self, sandbox):
        work, env, stub = sandbox
        for rel in (
            "configs/base.yaml",
            "configs/supervised/resnet18_asymmetric.yaml",
        ):
            path = work / rel
            path.write_text(
                "\n".join(
                    line
                    for line in path.read_text().splitlines()
                    if not line.startswith("seed:")
                )
                + "\n"
            )
        proc = _run(work, env, TRACK1_ALL, *self.ARGS)
        assert proc.returncode == 1
        assert "top-level integer 'seed:'" in proc.stderr
        assert "repository root" in proc.stderr
        assert _log(stub) == []
        assert not (work / "logs").exists()  # no stray logs/ before the check


class TestTrack1TwoPass:
    def test_eof_at_a_later_prompt_submits_nothing(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, _track1_run(2))
        proc = _run(
            work,
            env,
            TRACK1_ALL,
            "--run-name-prefix",
            "resnet18-asymmetric-v2",
            "--folds",
            "1",
            "2",
            "3",
            stdin="",
        )
        assert proc.returncode == 1
        assert "nothing submitted" in proc.stderr.lower()
        assert "fold 2" in proc.stderr  # names the fold whose answer was missing
        assert _log(stub) == []  # fold 1's chain must not be queued already

    def test_three_folds_get_their_own_answers(self, sandbox):
        work, env, stub = sandbox
        _best_pt(work, _track1_run(2))
        proc = _run(
            work,
            env,
            TRACK1_ALL,
            "--run-name-prefix",
            "resnet18-asymmetric-v2",
            "--folds",
            "1",
            "2",
            "3",
            stdin="override\n",
        )
        assert proc.returncode == 0, proc.stderr
        jobs = _train_jobs(stub)
        assert len(jobs) == 3
        flags = [
            "--override-training" if "--override-training" in j else "--resume-training"
            for j in jobs
        ]
        assert flags == [
            "--resume-training",
            "--override-training",
            "--resume-training",
        ]
        _assert_one_sync_then_parallel_folds(
            _log(stub), jobs, "configs/supervised/resnet18_asymmetric.yaml"
        )


def _assert_one_sync_then_parallel_folds(
    log: list[str], jobs: list[str], config: str
) -> None:
    syncs = [line for line in log if "sync_frame_cache.sh" in line]
    assert len(syncs) == 1
    assert f"CONFIG={config}" in syncs[0]
    assert "--dependency" not in syncs[0]
    sync_id = syncs[0].split(":")[0]
    # every fold waits for the sync only, never for another fold
    for job in jobs:
        assert f"--dependency=afterany:{sync_id} " in job
        assert "CACHE_NVME" not in job
    assert len(log) == len(jobs) + 1


class TestCacheSync:
    def test_no_folds_submits_nothing(self, sandbox):
        work, env, stub = sandbox
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS[:-2], "--folds")
        assert proc.returncode == 1
        assert "no valid fold IDs" in proc.stderr
        assert _log(stub) == []

    def test_finetune_and_probe_folds_share_one_sync(self, sandbox):
        work, env, stub = sandbox
        for fold in (1, 2):
            _pretrain_ckpt(work, fold)
        proc = _run(work, env, FINETUNE_ALL, *FT_ARGS[:-1], "1", "2")
        assert proc.returncode == 0, proc.stderr
        jobs = [line for line in _log(stub) if "submit_ssl_finetune.sh" in line]
        assert len(jobs) == 4
        _assert_one_sync_then_parallel_folds(
            _log(stub), jobs, "configs/ssl/mae_finetune.yaml"
        )

    def test_pretrain_folds_share_one_sync(self, sandbox):
        work, env, stub = sandbox
        proc = _run(
            work,
            env,
            PRETRAIN_ALL,
            "--run-name-prefix",
            PRETRAIN_PREFIX,
            "--folds",
            "1",
            "2",
            "3",
        )
        assert proc.returncode == 0, proc.stderr
        jobs = [line for line in _log(stub) if "submit_ssl_pretrain.sh" in line]
        assert len(jobs) == 3
        _assert_one_sync_then_parallel_folds(
            _log(stub), jobs, "configs/ssl/mae_pretrain.yaml"
        )


@pytest.fixture
def job_sandbox(sandbox):
    """`sandbox` plus stubs so a *job* script runs to its python call."""
    work, env, stub = sandbox
    # Cluster shells export `module` as a bash function (and BASH_ENV re-defines it
    # in every new bash), which would shadow the stub.
    env = {
        k: v
        for k, v in env.items()
        if not k.startswith("BASH_FUNC_") and k != "BASH_ENV"
    }
    bin_dir = Path(env["PATH"].split(":")[0])
    for name, body in (
        ("module", "#!/bin/bash\nexit 0\n"),
        ("python", '#!/bin/bash\necho "$*" >> "$STUB_DIR/python.log"\n'),
    ):
        path = bin_dir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    (bin_dir / "activate").write_text("")  # `source activate <env>` finds it on PATH
    (work / ".secrets").mkdir()
    (work / ".secrets" / "wandb.env").write_text("")
    for script in (
        "submit_asymmetric_lodo_fold.sh",
        "submit_ssl_finetune.sh",
        "submit_ssl_pretrain.sh",
        "sync_frame_cache.sh",
    ):
        # Other scripts name the env's python by path; the stub cannot shadow that
        text = (SCRIPTS / script).read_text()
        (work / "scripts" / script).write_text(
            re.sub(r"(?m)^/\S+/bin/python ", "python ", text)
        )
    # submit_ssl_pretrain.sh runs "${SFX_PYTHON_BIN}" (defaults to the env's python by path)
    env = {**env, "SFX_PYTHON_BIN": str(bin_dir / "python")}
    return work, env, stub


def _python_args(stub) -> list[str]:
    return (stub / "python.log").read_text().split()


REQUEUE_CASES = [
    # A requeue passes the requested flag through unchanged; the Python gate decides.
    ("1", "--override-training", "--override-training"),
    ("0", "--override-training", "--override-training"),
    (None, "--override-training", "--override-training"),
    ("2", "--inference-only", "--inference-only"),
    ("2", "--resume-training", "--resume-training"),
]


class TestRequeueFlagPassthrough:
    @staticmethod
    def _check(proc, stub, restart, requested, expected):
        assert proc.returncode == 0, proc.stderr
        args = _python_args(stub)
        assert expected in args
        competing = {"--override-training", "--resume-training", "--inference-only"}
        assert not ((competing - {expected}) & set(args))
        assert "Requeued job" not in proc.stderr

    @pytest.mark.parametrize("restart, requested, expected", REQUEUE_CASES)
    def test_track1_fold_job(self, job_sandbox, restart, requested, expected):
        work, env, stub = job_sandbox
        env = {**env, "RESUME_FLAG": requested}
        if restart is not None:
            env["SLURM_RESTART_COUNT"] = restart
        proc = _run(
            work, env, "submit_asymmetric_lodo_fold.sh", "1", "resnet18-asymmetric-v2"
        )
        self._check(proc, stub, restart, requested, expected)

    @pytest.mark.parametrize("restart, requested, expected", REQUEUE_CASES)
    def test_ssl_finetune_job(self, job_sandbox, restart, requested, expected):
        work, env, stub = job_sandbox
        _pretrain_ckpt(work)
        env = {**env, "RESUME_FLAG": requested}
        if restart is not None:
            env["SLURM_RESTART_COUNT"] = restart
        proc = _run(
            work,
            env,
            "submit_ssl_finetune.sh",
            "1",
            "vits16-mae-v2",
            PRETRAIN_PREFIX,
        )
        self._check(proc, stub, restart, requested, expected)


FOLD_JOBS = {
    "submit_asymmetric_lodo_fold.sh": ["1", "resnet18-asymmetric-v2"],
    "submit_ssl_finetune.sh": ["1", "vits16-mae-v2", PRETRAIN_PREFIX],
    "submit_ssl_pretrain.sh": ["1", PRETRAIN_PREFIX],
}


class TestLocalCacheTierArgument:
    """The config holds the default location; CACHE_NVME only overrides it."""

    @pytest.mark.parametrize("script", sorted(FOLD_JOBS))
    def test_not_passed_by_default(self, job_sandbox, script):
        work, env, stub = job_sandbox
        _pretrain_ckpt(work)
        proc = _run(work, env, script, *FOLD_JOBS[script])
        assert proc.returncode == 0, proc.stderr
        assert "--cache-nvme" not in _python_args(stub)

    @pytest.mark.parametrize("script", sorted(FOLD_JOBS))
    def test_passed_when_cache_nvme_is_set(self, job_sandbox, script):
        work, env, stub = job_sandbox
        _pretrain_ckpt(work)
        env = {**env, "CACHE_NVME": "/somewhere/else"}
        proc = _run(work, env, script, *FOLD_JOBS[script])
        assert proc.returncode == 0, proc.stderr
        args = _python_args(stub)
        assert args[args.index("--cache-nvme") + 1] == "/somewhere/else"

    @pytest.mark.parametrize(
        "extra_env, expected",
        [
            ({}, "-m scripts.sync_frame_cache --config configs/ssl/mae_finetune.yaml"),
            (
                {"CONFIG": "configs/base.yaml", "CACHE_NVME": "/somewhere/else"},
                "-m scripts.sync_frame_cache --config configs/base.yaml"
                " --dst /somewhere/else",
            ),
        ],
    )
    def test_sync_job_command(self, job_sandbox, extra_env, expected):
        work, env, stub = job_sandbox
        env = {k: v for k, v in env.items() if k != "CONFIG"}
        proc = _run(work, {**env, **extra_env}, "sync_frame_cache.sh")
        assert proc.returncode == 0, proc.stderr
        assert " ".join(_python_args(stub)) == expected


@pytest.mark.parametrize("script", sorted(FOLD_JOBS))
def test_job_scripts_no_longer_carry_a_shell_requeue_guard(script):
    assert "SLURM_RESTART_COUNT" not in (REPO / "scripts" / script).read_text()
