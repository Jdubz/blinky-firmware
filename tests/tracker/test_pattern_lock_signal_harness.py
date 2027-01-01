"""L2 and L4 for the chip's pattern lock signal (blinky-things/audio/PatternLockSignal.h; plan 4.27) through the host
harness: the C++ is the one implementation, and this file only reads its outputs (the rows' pl_* columns and
--pl-dump) on synthetic scenarios with known answers.

  A6   a half-time feel (kick, snare, hats): locked at least 90% of the time after 10 s, at most 1 flip a minute. Not A1:
       the predictor weighs hits by their score, which reads the synthetic kick alone as no drum (0.003). The lock over a
       steady kick, a break and dropped kicks: tests/unit/test_pattern_lock_signal.cpp
  A9   room noise: never locks
  plr  the cycle record (--pl-record, the stream's "plr" text): the lock on A6 (at least 90% after 10 s) and
       never on A9; every record carries the predictor's number (4)

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

import synth as SY

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
PREDICTOR = 4   # PatternLockSignal::PREDICTOR


def run(tmp, name: str, *extra: str) -> dict:
    pcm, truth = SY.scenario(name)
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "in.pcm"
    pcm.tofile(p)
    files = {k: tmp / f"{k}.csv" for k in ("rows", "pl", "sig", "rec")}
    subprocess.run([EXE, str(p), str(files["rows"]), "60", "0.25", "1", f"--pl-dump={files['pl']}",
                    f"--signals-trace={files['sig']}", f"--pl-record={files['rec']}", *extra],
                   check=True)   # exit 1 on an invariant violation
    rows = np.genfromtxt(files["rows"], delimiter=",", names=True)
    cycles = []
    for line in files["pl"].read_text().splitlines():
        head, bins = line.split("|")
        f, back, period, n, lock, hits, hn, _splits = head.split(",")
        cycles.append({"frame": int(f), "back": float(back), "period": float(period), "len": int(n),
                       "lock": int(lock), "hits": int(hits), "n": int(hn),
                       "bins": [int(b) for b in bins.split(",")] if bins else []})
    return {"rows": rows, "cycles": cycles, "truth": truth, "files": files}


def locked_share(r: dict, t0: float, t1: float) -> float:
    t = r["rows"]["t_ms"] / 1000.0
    sel = (t >= t0) & (t < t1)
    return float(np.mean(r["rows"]["pl_lock"][sel])) if sel.any() else float("nan")


def flips_per_min(r: dict, t0: float, t1: float) -> float:
    t = r["rows"]["t_ms"] / 1000.0
    lk = r["rows"]["pl_lock"][(t >= t0) & (t < t1)]
    return float(np.count_nonzero(np.diff(lk))) / ((t1 - t0) / 60.0)


def test_a6_locks_and_holds(tmp_path):
    r = run(tmp_path, "A6")
    assert locked_share(r, 10.0, 58.0) >= 0.9
    assert flips_per_min(r, 10.0, 58.0) <= 1.0
    assert all(c["len"] >= 1 and all(0 <= b < c["len"] for b in c["bins"]) for c in r["cycles"])


def test_a9_never_locks(tmp_path):
    assert not run(tmp_path, "A9")["rows"]["pl_lock"].any()


# --- the cycle record (plr) ---


def test_the_records_lock_on_a6_never_on_a9(tmp_path):
    def share(name):
        r = run(tmp_path / name, name)
        recs = [json.loads(t) for t in r["files"]["rec"].read_text().splitlines()]
        late = [x for x in recs if x[2] >= 10 * FPS]
        return float(np.mean([x[5] for x in late])), [x[5] for x in recs]
    a6, _ = share("A6")
    _, a9 = share("A9")
    assert a6 >= 0.9
    assert not any(a9)


def test_every_record_names_the_predictor(tmp_path):
    r = run(tmp_path, "A1")
    recs = [json.loads(t) for t in r["files"]["rec"].read_text().splitlines()]
    assert recs and all(x[1] == PREDICTOR for x in recs)
