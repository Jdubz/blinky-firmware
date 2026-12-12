#!/usr/bin/env bash
# The first step of the tracker harness job: where the build service has judged this commit
# (ask_build_service.sh), the job fails with it. Its pass never gets here (the job is skipped, which a
# required check accepts), and with no verdict the steps below run the tests. The build service skips this
# step when it runs the job itself.
set -euo pipefail
if [ "${VERDICT:-}" = failure ]; then
  echo "::error::the tests failed on the build service: see the 'Tracker Harness (build service)' comment on the PR"
  exit 1
fi
echo "no verdict from the build service: the tests run here"
