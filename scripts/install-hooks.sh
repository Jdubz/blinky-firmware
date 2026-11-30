#!/usr/bin/env bash
# Install the git hooks (hooks/pre-commit, hooks/pre-push: scripts/fast_checks.sh, CI's fast
# checks on the changed files). Once per clone, scratch clones included.
# cppcheck must be CI's pinned 2.16.0 to run locally (build it as pr-validation.yml does);
# without it the pre-push hook says so and CI runs it.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git config core.hooksPath hooks
chmod +x hooks/* scripts/fast_checks.sh
echo "hooks: core.hooksPath = hooks ($(ls hooks | tr '\n' ' '))"
if command -v cppcheck >/dev/null 2>&1; then echo "cppcheck: $(cppcheck --version)"; else echo "cppcheck: not installed (CI runs it)"; fi
