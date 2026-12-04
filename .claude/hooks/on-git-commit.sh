#!/usr/bin/env bash
# PostToolUse hook: fires after every Bash tool call.
# Detects successful git commits and then:
#   1. Runs graphify update . (AST-only, no API cost)
#   2. Appends a compact commit note to the branch-mapped archive file
set -euo pipefail

INPUT=$(cat -)

# Only act on git commit commands
# The JSON goes to python on stdin: one argv string is capped at about 128 KB, and a
# commit whose output is larger than that was silently skipped.
CMD=$(printf '%s' "$INPUT" | python3 -c "
import json, sys
try:
    d = json.loads(sys.stdin.read())
    print(d.get('tool_input', {}).get('command', ''))
except Exception:
    print('')
" 2>/dev/null || echo "")

# `git commit`, `git -C <dir> commit`, `git -c k=v commit`, `git --no-pager commit`, after a
# `cd`, `;` or `&&`. The word before "git" must not be part of a name (test_on_git_commit_hook.py,
# git-commit-notes.md), so those do not enter. The output check below is the real gate.
GIT_COMMIT_RE='(^|[^[:alnum:]_/.-])git([[:space:]]+(-C|-c)[[:space:]]+[^[:space:]]+|[[:space:]]+--[a-z-]+(=[^[:space:]]+)?)*[[:space:]]+commit([[:space:]]|$)'
[[ "$CMD" =~ $GIT_COMMIT_RE ]] || exit 0

# Only act when a commit succeeded: git prints a "[branch hash] subject" line.
# For the Bash tool the response is {stdout, stderr, interrupted, isImage}; "output"
# is read as a fallback for older payloads. The line may follow other output
# (`git status && git commit`), so every line is checked, not only the first.
OUTPUT=$(printf '%s' "$INPUT" | python3 -c "
import json, sys
try:
    r = json.loads(sys.stdin.read()).get('tool_response', {})
    print(r.get('stdout') or r.get('output') or '' if isinstance(r, dict) else '')
except Exception:
    print('')
" 2>/dev/null || echo "")

# A here-string, not a pipe: grep -q stops at the first match, printf then dies of SIGPIPE
# on a large output, and pipefail would turn that into "no match".
LINE=$(grep -E '^\[[^]]+ [0-9a-f]{7,}\]' <<<"$OUTPUT" | tail -1 || true)
[ -n "$LINE" ] || exit 0
# The line names the commit that was made: "[branch hash] subject", "[main (root-commit)
# hash]", "[detached HEAD hash]". Worktrees share one object database, so the commit can be
# read from the main checkout whichever worktree it was made in.
# `[^]]` stops both patterns at the first "]", so a bracket in the subject cannot override them.
COMMIT_HASH=$(sed -E 's/^\[[^]]+ ([0-9a-f]{7,})\].*/\1/' <<<"$LINE")
COMMIT_BRANCH=$(sed -E 's/^\[([^]]+) [0-9a-f]{7,}\].*/\1/; s/ \(root-commit\)$//; s/^detached HEAD$/detached/' <<<"$LINE")

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Memory lives under the main checkout's project id, also when this runs from a worktree.
MAIN_ROOT="$(git -C "$REPO" worktree list --porcelain 2>/dev/null | sed -n '1s/^worktree //p')"
MEM_DIR="$HOME/.claude/projects/$(printf '%s' "${MAIN_ROOT:-$REPO}" | sed 's|[^A-Za-z0-9]|-|g')/memory"
TIMESTAMP=$(date -u +"%Y-%m-%dT%H:%MZ")
TODAY=$(date +"%Y-%m-%d")

cd "$REPO"

# 0. Back up the local-only docs. Never blocks the commit: at most 30 s, the script
#    exits 0, its errors go to doc-backup.log, and a failed or killed run leaves
#    doc-backup.FAILED, which write-session-tail.sh shows.
mkdir -p "$(dirname "$MEM_DIR")" 2>/dev/null || true
{ timeout 30 bash "$REPO/.claude/hooks/backup-docs.sh" "${MAIN_ROOT:-$REPO}" >/dev/null 2>>"$(dirname "$MEM_DIR")/doc-backup.log"; } 2>/dev/null || true

# 1. Update graphify knowledge graph (AST-only, no API cost)
# Only for a commit made in the main checkout: a worktree commit does not change its files.
GIT_MAIN="${MAIN_ROOT:-$REPO}"
MAIN_HEAD=$(git -C "$GIT_MAIN" rev-parse HEAD 2>/dev/null || true)
THIS_COMMIT=$(git -C "$GIT_MAIN" rev-parse --verify --quiet "${COMMIT_HASH}^{commit}" 2>/dev/null || true)
# It runs in the folder the check above looked at: the hook may live in a worktree (a session
# opened there), where `.` would be the wrong checkout.
if [ -n "$THIS_COMMIT" ] && [ "$THIS_COMMIT" = "$MAIN_HEAD" ]; then
  [ -f "$GIT_MAIN/graphify-out/graph.json" ] && { cd "$GIT_MAIN" && timeout 60 graphify update . >/dev/null 2>&1; } || true
fi

# 2. Gather commit metadata
# The note goes into a memory file that later sessions load as trusted context, and a
# commit subject can come from a fetched branch, a merge or a cherry-pick: keep printable
# ASCII only (this also drops Unicode line separators such as U+2028 and U+0085 and cannot
# split a multi-byte character), drop backticks, cap the length, and write a code span.
clean() { printf '%s' "$1" | LC_ALL=C tr -cd '\040-\176' | tr -d '`' | cut -c1-100; }
# A commit that is not in the main object database (another clone, a submodule) has nothing
# true to record here: the backup above has run, so stop without writing a note.
[ -n "$THIS_COMMIT" ] || exit 0

# The commit named on the success line, not whatever HEAD is in the main checkout.
COMMIT=$(clean "$(git -C "$GIT_MAIN" log --oneline -1 "$THIS_COMMIT" 2>/dev/null || true)")
[ -n "$COMMIT" ] || exit 0  # the commit exists (checked above); if git cannot show it, write nothing
DIFF_STAT=$(clean "$(git -C "$GIT_MAIN" show --stat --format= --first-parent "$THIS_COMMIT" 2>/dev/null | tail -1 | sed 's/^ *//' || echo "")")
BRANCH=$(clean "$COMMIT_BRANCH")
BRANCH="${BRANCH:-detached}"

# 3. Map branch to archive file (mirrors /checkpoint skill mapping)
case "$BRANCH" in
  *ssl*|*phase-05*) ARCHIVE="project_phase5_ssl_progress.md" ;;
  *lodo*|*asymmetric*|*phase-04*) ARCHIVE="project_asymmetric_pipeline.md" ;;
  *gpu*|*hitfinder*) ARCHIVE="project_gpu_hitfinder.md" ;;
  *resonet*|*cxi*) ARCHIVE="project_resonet_cxi_integration.md" ;;
  *) ARCHIVE="project_phase_status.md" ;;
esac

TARGET="${MEM_DIR}/${ARCHIVE}"
[ -f "$TARGET" ] || exit 0

# 4. Append compact commit note
printf '\n## Commit note %s (branch: `%s`)\n**Commit:** `%s`\n**Summary:** `%s`\n' \
  "$TIMESTAMP" "$BRANCH" "$COMMIT" "$DIFF_STAT" >> "$TARGET"

# 5. Update last_verified frontmatter date
python3 -c "
import re, sys
path, today = sys.argv[1], sys.argv[2]
text = open(path).read()
updated = re.sub(r'last_verified: \d{4}-\d{2}-\d{2}', f'last_verified: {today}', text, count=1)
open(path, 'w').write(updated)
" "$TARGET" "$TODAY" 2>/dev/null || true

exit 0
