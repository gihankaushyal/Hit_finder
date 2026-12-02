"""on-git-commit.sh must fire on the payload Claude Code really sends for Bash.

PostToolUse hands the hook tool_input and tool_response. For the Bash tool the
response is {"stdout", "stderr", "interrupted", "isImage"} (Claude Code hooks docs):
there is no "output" field. The hook once read "output", never saw a successful
commit and did nothing for weeks, while tests that built the payload from the hook's own
assumption passed. These tests build the payload from the documented shape.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / ".claude" / "hooks"
COMMIT_OUT = "[phase-05-x 1a2b3c4] fix: something\n 1 file changed, 2 insertions(+)\n"


def bash_payload(command: str, stdout: str, stderr: str = "") -> dict:
    """What a PostToolUse hook receives for a Bash call (documented shape)."""
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "tool_response": {
            "stdout": stdout,
            "stderr": stderr,
            "interrupted": False,
            "isImage": False,
        },
    }


@pytest.fixture
def sandbox(tmp_path):
    """A fake checkout with the two hook scripts, and a private HOME."""
    repo = tmp_path / "repo"
    hooks = repo / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    for name in ("on-git-commit.sh", "backup-docs.sh"):
        shutil.copy(HOOKS / name, hooks / name)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "PLANNING.md").write_text("plan\n")
    home = tmp_path / "home"
    home.mkdir()
    return repo, home


def run_hook(repo: Path, home: Path, payload: dict) -> subprocess.CompletedProcess:
    env = {**os.environ, "HOME": str(home)}
    return subprocess.run(
        ["bash", str(repo / ".claude" / "hooks" / "on-git-commit.sh")],
        input=json.dumps(payload),
        env=env,
        capture_output=True,
        text=True,
    )


def backup_commits(repo: Path, home: Path) -> int:
    project_id = "".join(c if c.isalnum() else "-" for c in str(repo))
    dest = home / ".claude" / "projects" / project_id / "doc-backup"
    if not (dest / ".git").exists():
        return 0
    out = subprocess.run(
        ["git", "-C", str(dest), "log", "--format=%h"], capture_output=True, text=True
    )
    return len(out.stdout.split())


def test_a_successful_commit_runs_the_backup(sandbox):
    repo, home = sandbox
    result = run_hook(repo, home, bash_payload('git commit -m "x"', COMMIT_OUT))
    assert result.returncode == 0, result.stderr
    assert backup_commits(repo, home) == 1


def test_the_commit_line_need_not_be_first_in_the_output(sandbox):
    repo, home = sandbox
    out = "On branch phase-05-x\nnothing special\n" + COMMIT_OUT
    run_hook(repo, home, bash_payload("git status && git commit -m x", out))
    assert backup_commits(repo, home) == 1


def test_a_root_commit_line_counts(sandbox):
    repo, home = sandbox
    out = "[main (root-commit) 1a2b3c4] first\n 1 file changed\n"
    run_hook(repo, home, bash_payload('git commit -m "first"', out))
    assert backup_commits(repo, home) == 1


def test_a_failed_commit_does_nothing(sandbox):
    repo, home = sandbox
    out = "On branch phase-05-x\nnothing to commit, working tree clean\n"
    result = run_hook(repo, home, bash_payload('git commit -m "x"', out))
    assert result.returncode == 0
    assert backup_commits(repo, home) == 0


def test_a_command_that_only_mentions_a_bracket_does_nothing(sandbox):
    repo, home = sandbox
    run_hook(repo, home, bash_payload("echo '[a b]'", "[a b]\n"))
    assert backup_commits(repo, home) == 0


def test_a_command_that_is_not_a_commit_does_nothing(sandbox):
    repo, home = sandbox
    run_hook(repo, home, bash_payload("ls -la", COMMIT_OUT))
    assert backup_commits(repo, home) == 0


def test_the_legacy_output_field_still_works(sandbox):
    repo, home = sandbox
    payload = {
        "tool_input": {"command": 'git commit -m "x"'},
        "tool_response": {"output": COMMIT_OUT},
    }
    run_hook(repo, home, payload)
    assert backup_commits(repo, home) == 1


@pytest.mark.parametrize("raw", ["", "not json", "{}", '{"tool_response": "text"}'])
def test_odd_input_never_fails_the_hook(sandbox, raw):
    repo, home = sandbox
    env = {**os.environ, "HOME": str(home)}
    result = subprocess.run(
        ["bash", str(repo / ".claude" / "hooks" / "on-git-commit.sh")],
        input=raw,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert backup_commits(repo, home) == 0
