#!/usr/bin/env bash
# GitHub's side of running a PR's tracker harness job on the owner's build service (blinky_time
# docs/DEV_LOOP.md, "Phase 3"). It asks with a commit status on the PR's head and waits for the verdict,
# which the owner's account posts; this job talks to nothing but GitHub. Prints, and writes to
# $GITHUB_OUTPUT, verdict=success | failure | none. `none` (nobody answered, or it couldn't run there): the
# caller runs the tests itself, so no state of the build service can pass or fail a PR by accident.
#
# Environment: GH_TOKEN (statuses: write), REPO, SHA (the PR's head), OWNER, RUN_URL; for the tests, POLL_S,
# ASK_POLLS and POLLS.
set -euo pipefail
: "${REPO:?}" "${SHA:?}" "${OWNER:?}" "${RUN_URL:?}"
CONTEXT="Tracker Harness (build service)"
POLL_S="${POLL_S:-15}"
ASK_POLLS="${ASK_POLLS:-16}"   # 4 min to be picked up: the box looks every 30 s
POLLS="${POLLS:-176}"          # 44 min in all, waiting behind other PRs included

post() {
  gh api -X POST "repos/$REPO/statuses/$SHA" -f "state=$1" -f "context=$CONTEXT" -f "description=$2" \
    -f "target_url=$RUN_URL" > /dev/null
}
finish() {
  echo "verdict: $1 ($2)"
  echo "verdict=$1" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 0
}
none() {   # the status is settled, so nothing on the PR stays pending or red for a run that happens here
  post success "$1: the tests run on GitHub" || echo "could not post the status"
  finish none "$1"
}

post pending "requested: waiting for the build service" || finish none "could not ask"
for ((i = 1; i <= POLLS; i++)); do
  sleep "$POLL_S"
  # Newest first. Only a status from the owner's account is an answer.
  line=$(CONTEXT="$CONTEXT" OWNER="$OWNER" gh api "repos/$REPO/commits/$SHA/statuses?per_page=100" --jq \
    '[.[] | select(.context == env.CONTEXT)][0] | [.state, (.creator.login == env.OWNER), .description] | @tsv') || line=""
  state="" owners="" description=""
  IFS=$'\t' read -r state owners description <<< "$line" || true
  if [ "$owners" = true ]; then
    case "$state" in
      success | failure) finish "$state" "$description" ;;
      error) none "the build service couldn't run it" ;;
    esac
  elif [ "$i" -ge "$ASK_POLLS" ] && [ -n "$line" ]; then
    none "no answer from the build service"
  fi
done
none "no verdict from the build service in time"
