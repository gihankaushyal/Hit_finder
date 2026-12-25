"""Legacy scripts refuse to run and point at their replacements.

Each runs in a temp directory with stub `sbatch` and `python` first on PATH; the gate
sits before any scheduler or training call, so both logs must stay empty.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"

# script -> replacement script it must name
DEPRECATED = {
    "submit_all_lodo_folds.sh": "submit_asymmetric_lodo_all.sh",
    "submit_asymmetric_lodo.sh": "submit_asymmetric_lodo_all.sh",
    "submit_lodo_parallel.sh": "submit_asymmetric_lodo_all.sh",
    "submit_agipd_lodo.sh": "submit_asymmetric_lodo_all.sh",
    "submit_epix_smoketest.sh": "submit_epix_cache_smoketest.sh",
    "submit_agipd_smoketest.sh": "submit_epix_cache_smoketest.sh",
    "submit_resonet_smoketest.sh": "submit_epix_cache_smoketest.sh",
    # the per-job /tmp staging chain, never read by the training jobs
    "stage_frame_cache.sh": "sync_frame_cache.sh",
    "cleanup_ssl_stage.sh": "sync_frame_cache.sh",
    "stage_ssl_data.sh": "sync_frame_cache.sh",
}

STUB = '#!/bin/bash\necho "$0 $*" >> "$STUB_DIR/calls.log"\n'


@pytest.mark.parametrize("script", sorted(DEPRECATED))
def test_script_refuses_to_run(script, tmp_path):
    bin_dir, stub_dir = tmp_path / "bin", tmp_path / "stub"
    bin_dir.mkdir()
    stub_dir.mkdir()
    for name in ("sbatch", "python", "module"):
        path = bin_dir / name
        path.write_text(STUB)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    # The cluster exports `module` as a bash function (BASH_FUNC_*) and BASH_ENV
    # re-defines it in every shell; both would shadow the stubs, so drop them.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("BASH_FUNC_") and k != "BASH_ENV"
    }
    env.update({"PATH": f"{bin_dir}:{os.environ['PATH']}", "STUB_DIR": str(stub_dir)})
    proc = subprocess.run(
        ["bash", str(SCRIPTS / script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 1
    assert "DEPRECATED" in proc.stderr
    assert DEPRECATED[script] in proc.stderr
    assert not (stub_dir / "calls.log").exists()  # nothing was submitted or trained


@pytest.mark.parametrize("script", sorted(DEPRECATED))
def test_replacement_script_exists(script):
    assert (SCRIPTS / DEPRECATED[script]).is_file()
    assert (SCRIPTS / script).is_file()


def test_no_current_script_is_deprecated():
    """The gate only goes on the legacy scripts, never on the v2 entry points."""
    for name in (
        "submit_asymmetric_lodo_all.sh",
        "submit_asymmetric_lodo_fold.sh",
        "submit_epix_cache_smoketest.sh",
        "sync_frame_cache.sh",
    ):
        assert "DEPRECATED" not in (SCRIPTS / name).read_text(), name


# The scripts sbatch'd directly are queued before the gate can run, so their
# headers must not wait for scarce resources just to print a refusal.
SBATCH_SCRIPTS = sorted(set(DEPRECATED) - {"submit_lodo_parallel.sh"})


@pytest.mark.parametrize("script", SBATCH_SCRIPTS)
def test_refusal_job_asks_for_no_gpu_or_node(script):
    headers = [
        line
        for line in (SCRIPTS / script).read_text().splitlines()
        if line.startswith("#SBATCH")
    ]
    text = "\n".join(headers)
    assert "--gres" not in text and "--nodelist" not in text, text
    assert "--time=00:01:00" in text, text


@pytest.mark.parametrize(
    "script", ["submit_agipd_smoketest.sh", "submit_resonet_smoketest.sh"]
)
def test_smoke_tests_do_not_point_at_a_production_run(script, tmp_path):
    proc = subprocess.run(
        ["bash", str(SCRIPTS / script)], cwd=tmp_path, capture_output=True, text=True
    )
    assert "--run-name-prefix" not in proc.stderr  # no production LODO command
    assert "submit_epix_cache_smoketest.sh" in proc.stderr


def test_staging_planner_refuses_to_run(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "plan_cache_staging.py"),
            "--config",
            "nowhere.yaml",
            "--fold",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 1
    assert "DEPRECATED" in proc.stderr
    assert "sync_frame_cache.sh" in proc.stderr
