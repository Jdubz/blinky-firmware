"""scripts/ci/tracker_study.sh with the compiler and Python stubbed: what it runs and in what order, the gate that
stops it, and what each study is given. The studies and the tests themselves run in tests/tracker."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# g++: writes an executable that passes (a mutant's fails, as the script requires).
GXX = r'''#!/usr/bin/env bash
echo "g++ $PWD $*" >> "$STUB/calls"
rc=0; out=; prev=
for a in "$@"; do [ "$prev" = -o ] && out="$a"; case "$a" in -DRS_HOST_MUTANT=*) rc="${MUTANT_RC:-1}";; esac; prev="$a"; done
printf '#!/bin/sh\nexit %s\n' "$rc" > "$out"; chmod +x "$out"
'''
PYTHON = r'''#!/usr/bin/env bash
echo "python $*" >> "$STUB/calls"
case "$*" in
  "-m pytest "*) echo "${PYTEST_SAYS:-5 passed}"; exit "${PYTEST_RC:-0}" ;;
  *) echo "RESULTS: fine"; exit "${STUDY_RC:-0}" ;;
esac
'''


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "HEAD", "blinky-things", "blinky-simulator", "tests"],
                         capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(r)], input=tar, check=True)
    (r / "scripts/ci").mkdir(parents=True)
    script = r / "scripts/ci/tracker_study.sh"
    script.write_text((ROOT / "scripts/ci/tracker_study.sh").read_text())
    script.chmod(0o755)
    git = ["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for a in (["init", "-q"], ["add", "-A", "-f"], ["commit", "-q", "-m", "x"], ["branch", "-f", "other"]):
        subprocess.run([*git, *a], check=True, capture_output=True)
    return r


def run(repo, tmp_path, study, **env):
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    for name, text in (("g++", GXX), ("python", PYTHON)):
        (stub / name).write_text(text)
        (stub / name).chmod(0o755)
    (stub / "calls").write_text("")
    e = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "STUB": str(stub), "STUDY": study, **env}
    p = subprocess.run(["scripts/ci/tracker_study.sh", "study-out"], cwd=repo, env=e, capture_output=True, text=True, timeout=120)
    return p, (stub / "calls").read_text().splitlines()


def studies(calls):
    return [c for c in calls if c.startswith("python tests/tracker/")]


def test_the_gate_runs_before_the_study_and_the_results_are_kept(repo, tmp_path):
    p, calls = run(repo, tmp_path, "pattern_lock", FPS="30")
    assert p.returncode == 0, p.stderr
    gate = next(i for i, c in enumerate(calls) if c.startswith("python -m pytest"))
    assert calls[gate].endswith("tests/tracker") and studies(calls) == [calls[-1]] and gate < len(calls) - 1
    out = repo / "study-out"
    assert calls[-1] == f"python tests/tracker/pattern_lock_study.py --harness build/tracker_harness --fps 30 --json {out}/study.json"
    assert (out / "study.txt").read_text() == "RESULTS: fine\n"


@pytest.mark.parametrize("env", [{"PYTEST_RC": "1"}, {"PYTEST_SAYS": "SKIPPED [1] tests/tracker/x.py:1: no harness"}, {"MUTANT_RC": "0"}],
                         ids=["a test fails", "a test is skipped", "a mutant passes"])
def test_no_study_behind_a_gate_that_did_not_pass(repo, tmp_path, env):
    p, calls = run(repo, tmp_path, "pattern_lock", **env)
    assert p.returncode != 0 and studies(calls) == []


def test_a_failed_study_fails_and_an_unknown_one_starts_nothing(repo, tmp_path):
    assert run(repo, tmp_path, "pattern_lock", STUDY_RC="3")[0].returncode != 0
    p, calls = run(repo, tmp_path, "no_such")
    assert p.returncode == 2 and calls == []


def test_a_mode_and_before_after_s_base(repo, tmp_path):
    p, calls = run(repo, tmp_path, "oracle")
    assert p.returncode == 0 and "diagnostics_study.py" in calls[-1] and calls[-1].endswith("--mode oracle")
    p, calls = run(repo, tmp_path, "before_after", BASE="other")
    assert p.returncode == 0, p.stderr
    assert "base: other = " in p.stdout and calls[-1].endswith("--base-harness build/tracker_harness_base")
    base = [c for c in calls if c.startswith("g++") and c.endswith("build/tracker_harness_base")]
    assert len(base) == 1 and not base[0].startswith(f"g++ {repo} ")        # built from the other ref's tree
    assert run(repo, tmp_path, "before_after", BASE="nope")[0].returncode != 0
