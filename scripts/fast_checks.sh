#!/usr/bin/env bash
# The fast checks CI runs (.github/workflows/pr-validation.yml), run locally on what a commit or
# push changes, so they never cost a CI round trip. The git hooks call it (hooks/pre-commit,
# hooks/pre-push; install with scripts/install-hooks.sh); it also runs by hand.
#
#   scripts/fast_checks.sh --staged           the staged files (pre-commit)
#   scripts/fast_checks.sh --range A..B       the files changed in a range (pre-push: adds cppcheck)
#   scripts/fast_checks.sh --all              every tracked file, cppcheck included
#
# Each check is a CI step, with CI's arguments: the topology check (Documentation Check), header
# include guards (Code Quality), tools/validate_syntax.py (Syntax Validation),
# scripts/check_static_init.py (Static Init Safety Check), and on push cppcheck at CI's pinned
# 2.16.0 (Static Analysis). A tool missing here is said on every run, never silently passed.
# --staged and --range check a snapshot of what is committed (the index) or pushed (the range's
# last commit), not the working tree, so `git add -p` and unrelated unstaged work don't change
# the verdict. Bypass once with --no-verify.

set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
NC=$'\033[0m'
CPPCHECK_PIN="2.16.0" # CI's (pr-validation.yml, Static Analysis)

CPPCHECK=0
SNAP_FROM="" # what the checks read: "index", a commit, or "" for the working tree
case "${1:-}" in
--staged) FILES="$(git diff --cached --name-only --diff-filter=ACMR)"; SNAP_FROM=index ;;
--range)
    [ -n "${2:-}" ] || { echo "usage: $0 --range A..B" >&2; exit 2; }
    if ! FILES="$(git diff --name-only --diff-filter=ACMR "$2")"; then
        echo "${RED}✗ can't list the files changed in $2: both ends must be commits in this repo (git fetch?)${NC}" >&2
        exit 2
    fi
    SNAP_FROM="${2##*..}"
    CPPCHECK=1
    ;;
--all) FILES="$(git ls-files)"; CPPCHECK=1 ;;
*) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

[ -n "$FILES" ] || exit 0

# The snapshot: the firmware tree (the syntax, static-init and cppcheck scans read all of it),
# the topology allowlist and the files to check, written out of the index or, for a range, out
# of a throwaway index of its last commit. Never git stash: the stash is shared by every
# worktree and session. All git calls happen here, before the cd: in the main checkout a
# hook's GIT_INDEX_FILE is a relative path.
GIT_DIR_ABS="$(git rev-parse --absolute-git-dir)"
# The audio Python check's inputs: the tracked audio files of what is checked, and the list of
# Python gates at the base it may not grow beyond (HEAD for a commit, the range's start for a
# push; none for --all). No base file: the base has no list.
PY_IN="$(mktemp -d "${TMPDIR:-/tmp}/fast-checks-py.XXXXXX")"
trap 'rm -rf "$PY_IN"' EXIT
PY_TRACKED="$PY_IN/tracked"
case "${1:-}" in
--staged) PY_BASE=HEAD ;;
--range) PY_BASE="${2%%..*}" ;;
*) PY_BASE="" ;;
esac
PY_BASE_ARGS=()
if [ -n "$PY_BASE" ]; then
    PY_BASE_ARGS=(--base-list "$PY_IN/base_list")
    git show "$PY_BASE:tests/tracker/PYTHON_GATES.txt" > "$PY_IN/base_list" 2>/dev/null || rm -f "$PY_IN/base_list"
    if git cat-file -e "$PY_BASE:scripts/check_no_python_audio.py" 2>/dev/null; then
        PY_BASE_ARGS+=(--base-had-check)
    fi
fi
if [ -n "$SNAP_FROM" ] && [ "$SNAP_FROM" != index ]; then
    git ls-tree -r --name-only "$SNAP_FROM" -- tests/tracker blinky-things > "$PY_TRACKED"
else
    git ls-files -- tests/tracker blinky-things > "$PY_TRACKED"
fi
if [ -n "$SNAP_FROM" ]; then
    SNAP="$(mktemp -d "${TMPDIR:-/tmp}/fast-checks.XXXXXX")"
    trap 'rm -rf "$SNAP" "$SNAP.index" "$PY_IN"' EXIT
    if [ "$SNAP_FROM" != index ]; then
        export GIT_INDEX_FILE="$SNAP.index"
        git read-tree "$SNAP_FROM"
    fi
    { git ls-files -z -- blinky-things tests/tracker .topology-allowlist; printf '%s\n' "$FILES" | tr '\n' '\0'; } |
        sort -zu | git checkout-index -z --stdin --prefix="$SNAP/"
    cd "$SNAP"
fi

FAILED=0
fail() { echo "${RED}✗ $1${NC}"; FAILED=1; }
ok() { echo "${GREEN}✓ $1${NC}"; }
note() { echo "${YELLOW}! $1${NC}"; }
pick() {
    printf '%s\n' "$FILES" | grep -E "$1" | while IFS= read -r f; do
        [ -f "$f" ] && printf '%s\n' "$f"
    done || true
}

FW="$(pick '^blinky-things/.*\.(h|hpp|cpp|c|ino)$')"
if [ -n "$FW" ]; then
    # Code Quality: every header has an include guard.
    missing=""
    for f in $(printf '%s\n' "$FW" | grep -E '\.h$' || true); do
        grep -q "#pragma once" "$f" || grep -q "#ifndef.*_H" "$f" || missing="$missing $f"
    done
    if [ -z "$missing" ]; then ok "include guards"; else fail "include guards missing:$missing"; fi

    # Syntax Validation and Static Init Safety Check: CI runs them over the whole tree (~1.5 s).
    if out="$(python3 "$ROOT/tools/validate_syntax.py" blinky-things/ 2>&1)"; then
        ok "syntax validation"
    else
        printf '%s\n' "$out" | tail -20
        fail "syntax validation (tools/validate_syntax.py blinky-things/)"
    fi
    if out="$(python3 "$ROOT/scripts/check_static_init.py" blinky-things/ 2>&1)"; then
        ok "static init safety"
    else
        printf '%s\n' "$out" | tail -20
        fail "static init safety (scripts/check_static_init.py blinky-things/)"
    fi

    # Static Analysis: cppcheck at CI's pinned version (others disagree with it), on push.
    if [ "$CPPCHECK" -eq 1 ]; then
        if command -v cppcheck >/dev/null 2>&1 && [ "$(cppcheck --version)" = "Cppcheck $CPPCHECK_PIN" ]; then
            if cppcheck --enable=warning,style,performance,portability --error-exitcode=1 \
                --suppressions-list="$ROOT/.cppcheck-suppressions" --inline-suppr -I blinky-things/ \
                --std=c++14 --platform=native --quiet -j"$(nproc 2>/dev/null || echo 2)" \
                -i blinky-things/audio/hit_nudge_model_data.cpp blinky-things/; then # 29,473 numbers: it never ends
                ok "cppcheck $CPPCHECK_PIN"
            else
                fail "cppcheck $CPPCHECK_PIN"
            fi
        else
            note "cppcheck $CPPCHECK_PIN (CI's pin) not installed here: CI runs it (build it as pr-validation.yml does)"
        fi
    fi
fi

# No Python in the audio workflow (CLAUDE.md, "C++ Only for Audio Logic and Studies"), on every
# commit and push, over the whole snapshot (its git inputs were read before the cd, above).
if out="$(python3 "$ROOT/scripts/check_no_python_audio.py" --root "$PWD" --tracked "$PY_TRACKED" \
    "${PY_BASE_ARGS[@]}" 2>&1)"; then
    ok "no Python in the audio workflow"
else
    printf '%s\n' "$out" | grep -v '^ok:' | tail -20
    fail "no Python in the audio workflow (CLAUDE.md, \"C++ Only for Audio Logic and Studies\")"
fi

# Documentation Check: no network topology (the repo is public), the changed files only.
ALL="$(pick '.')"
if [ -n "$ALL" ]; then
    # It takes the repo root from git: here, the snapshot (or the working tree).
    # shellcheck disable=SC2086  # one path per line, no spaces in this repo's paths
    if out="$(GIT_DIR="$GIT_DIR_ABS" GIT_WORK_TREE="$PWD" python3 "$ROOT/scripts/check_topology.py" $ALL 2>&1)"; then
        ok "topology"
    else
        printf '%s\n' "$out"
        fail "topology (CLAUDE.md, \"No network topology\")"
    fi
fi

[ "$FAILED" -eq 0 ] || { echo "${RED}fast checks failed${NC}"; exit 1; }
