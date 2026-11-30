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
# Bypass once with --no-verify.

set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

RED=$'\033[0;31m'
GREEN=$'\033[0;32m'
YELLOW=$'\033[1;33m'
NC=$'\033[0m'
CPPCHECK_PIN="2.16.0" # CI's (pr-validation.yml, Static Analysis)

CPPCHECK=0
case "${1:-}" in
--staged) FILES="$(git diff --cached --name-only --diff-filter=ACMR)" ;;
--range)
    [ -n "${2:-}" ] || { echo "usage: $0 --range A..B" >&2; exit 2; }
    FILES="$(git diff --name-only --diff-filter=ACMR "$2")"
    CPPCHECK=1
    ;;
--all) FILES="$(git ls-files)"; CPPCHECK=1 ;;
*) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

[ -n "$FILES" ] || exit 0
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
    if out="$(python3 tools/validate_syntax.py blinky-things/ 2>&1)"; then
        ok "syntax validation"
    else
        printf '%s\n' "$out" | tail -20
        fail "syntax validation (tools/validate_syntax.py blinky-things/)"
    fi
    if out="$(python3 scripts/check_static_init.py blinky-things/ 2>&1)"; then
        ok "static init safety"
    else
        printf '%s\n' "$out" | tail -20
        fail "static init safety (scripts/check_static_init.py blinky-things/)"
    fi

    # Static Analysis: cppcheck at CI's pinned version (others disagree with it), on push.
    if [ "$CPPCHECK" -eq 1 ]; then
        if command -v cppcheck >/dev/null 2>&1 && [ "$(cppcheck --version)" = "Cppcheck $CPPCHECK_PIN" ]; then
            if cppcheck --enable=warning,style,performance,portability --error-exitcode=1 \
                --suppressions-list=.cppcheck-suppressions --inline-suppr -I blinky-things/ \
                --std=c++14 --platform=native --quiet -j"$(nproc 2>/dev/null || echo 2)" blinky-things/; then
                ok "cppcheck $CPPCHECK_PIN"
            else
                fail "cppcheck $CPPCHECK_PIN"
            fi
        else
            note "cppcheck $CPPCHECK_PIN (CI's pin) not installed here: CI runs it (build it as pr-validation.yml does)"
        fi
    fi
fi

# Documentation Check: no network topology (the repo is public), the changed files only.
ALL="$(pick '.')"
if [ -n "$ALL" ]; then
    # shellcheck disable=SC2086  # one path per line, no spaces in this repo's paths
    if out="$(python3 scripts/check_topology.py $ALL 2>&1)"; then
        ok "topology"
    else
        printf '%s\n' "$out"
        fail "topology (CLAUDE.md, \"No network topology\")"
    fi
fi

[ "$FAILED" -eq 0 ] || { echo "${RED}fast checks failed${NC}"; exit 1; }
