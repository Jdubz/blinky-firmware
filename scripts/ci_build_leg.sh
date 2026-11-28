#!/usr/bin/env bash
# One target's result in this run's firmware build (.github/workflows/firmware-build.yml),
# for the PR Validation jobs whose names are required checks ("Compile Firmware",
# "Compile Firmware (ESP32-S3)"). A check from a called workflow is named
# "<caller job> / <job>", so the required names live in PR Validation and report the leg.
#
#   bash scripts/ci_build_leg.sh <target id> <label>
#
# Environment (set by the workflow): GH_TOKEN (actions: read), GITHUB_REPOSITORY,
# GITHUB_RUN_ID, BUILD_RESULT (needs.<build job>.result), PLANNED (its `targets` output: the
# JSON list of target ids it built).
#
# Exit 0 when the leg "Build (<label>)" succeeded, or when the build left the target out on
# purpose (no firmware path changed, pr_compile). Anything else fails, loudly: a failed or
# missing leg, or a build that never got to plan its targets.
set -euo pipefail
id="$1"; label="$2"
want="Build ($label)"

jobs=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?filter=latest&per_page=100" \
       --jq '[.jobs[] | {name, conclusion}]')
leg=$(jq -c --arg n "$want" '[.[] | select(.name == $n or (.name | endswith(" / " + $n)))]' <<<"$jobs")
n=$(jq length <<<"$leg")
if [ "$n" -gt 1 ]; then
    echo "::error::$n jobs named '$want' in this run: $leg"
    exit 1
fi
if [ "$n" -eq 0 ]; then
    if [ "$BUILD_RESULT" = success ] && jq -e --arg id "$id" 'index($id) == null' <<<"${PLANNED:-null}" >/dev/null 2>&1; then
        echo "$label: not built in this run (no firmware path changed; pr_compile in tools/targets/$id.json)"
        exit 0
    fi
    echo "::error::no '$want' job in this run (firmware build: ${BUILD_RESULT:-?}, targets: ${PLANNED:-none})"
    exit 1
fi
conclusion=$(jq -r '.[0].conclusion // "none"' <<<"$leg")
if [ "$conclusion" != success ]; then
    echo "::error::$want: $conclusion (see that job's log)"
    exit 1
fi
echo "$label: built and checked"
