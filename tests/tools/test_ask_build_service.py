"""The exchange with the build service (scripts/ci/ask_build_service.sh) against a stub gh: a verdict counts only
from the owner's account, and anything else ends in `none`, so GitHub runs the tests."""
import json
import os
import subprocess
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[2] / "scripts" / "ci"
CONTEXT = "Tracker Harness (build service)"
GH = r'''#!/usr/bin/env python3
import json, os, pathlib, sys
d = pathlib.Path(os.environ["STUB"])
a = sys.argv[1:]
if "POST" in a:
    if (d / "no_post").exists():
        sys.exit(1)
    f = dict(x.split("=", 1) for x in a if "=" in x and not x.startswith("repos/"))
    with open(d / "posts.jsonl", "a") as fh:
        fh.write(json.dumps(f) + "\n")
    sys.exit(0)
n = int((d / "reads").read_text()) if (d / "reads").exists() else 0
(d / "reads").write_text(str(n + 1))
answers = json.loads((d / "answers.json").read_text())
got = answers[min(n, len(answers) - 1)]
if got == "down":
    sys.exit(1)
assert "--jq" in a and os.environ["CONTEXT"] == "Tracker Harness (build service)"
state, who, desc = got
print("\t".join([state, "true" if who == os.environ["OWNER"] else "false", desc]))
'''
ASKED = ["pending", "github-actions[bot]", "requested: waiting for the build service"]
RUNNING = ["pending", "me", "running on the build service"]


def ask(tmp_path, answers, **env):
    (tmp_path / "gh").write_text(GH)
    (tmp_path / "gh").chmod(0o755)
    (tmp_path / "answers.json").write_text(json.dumps(answers))
    out = tmp_path / "out"
    e = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "STUB": str(tmp_path), "REPO": "me/r", "SHA": "a" * 40,
         "OWNER": "me", "RUN_URL": "https://example.invalid", "GITHUB_OUTPUT": str(out), "POLL_S": "0",
         "ASK_POLLS": "3", "POLLS": "6", **env}
    r = subprocess.run([str(CI / "ask_build_service.sh")], env=e, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    p = tmp_path / "posts.jsonl"
    posts = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    return out.read_text().strip(), posts


@pytest.mark.parametrize("verdict", ["success", "failure"])
def test_the_owners_verdict_is_followed(tmp_path, verdict):
    out, posts = ask(tmp_path, [ASKED, "down", RUNNING, RUNNING, [verdict, "me", "x"]])
    assert out == f"verdict={verdict}"
    assert [(p["state"], p["context"]) for p in posts] == [("pending", CONTEXT)]
    assert posts[0]["description"].startswith("requested")       # what the box answers to (pr_checks.REQUESTED)


@pytest.mark.parametrize("answers", [[ASKED], ["down"], [["success", "someone", "fine"]], [["success", "github-actions[bot]", "x"]],
                                     [["error", "me", "couldn't run: down"]], [RUNNING]],
                         ids=["no answer", "GitHub down", "another account", "a workflow", "couldn't run", "never ends"])
def test_anything_else_runs_the_tests_on_github(tmp_path, answers):
    out, posts = ask(tmp_path, answers)
    assert out == "verdict=none"
    assert posts[-1]["state"] == "success" and "run on GitHub" in posts[-1]["description"]


def test_a_request_that_cannot_be_posted_is_no_verdict(tmp_path):
    (tmp_path / "no_post").touch()
    assert ask(tmp_path, [ASKED]) == ("verdict=none", [])


@pytest.mark.parametrize("verdict,code", [("failure", 1), ("none", 0), ("", 0)])
def test_the_job_fails_only_with_a_failure(verdict, code):
    r = subprocess.run([str(CI / "build_service_verdict.sh")], env={**os.environ, "VERDICT": verdict}, capture_output=True)
    assert r.returncode == code
