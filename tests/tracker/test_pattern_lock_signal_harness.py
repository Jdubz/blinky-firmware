"""L2 and L4 for the chip's pattern lock signal (blinky-things/audio/PatternLockSignal.h; plan 4.27) through the host
harness: the C++ is the one implementation, and this file only reads its outputs (the rows' pl_* columns and
--pl-dump) on synthetic scenarios with known answers.

  A1   steady four-on-the-floor: locked at least 90% of the time after 10 s, at most 1 flip a minute
  A3   15 s breakdown from 30 s (longer than the fold's 12.7 s): the lock is off in the break and back within 4 s of the return
  A9   room noise: never locks
  A10  20% of the kicks dropped: locked at least 90% of the time after 15 s
  L4   the lock-off switch changes nothing but the pl_* columns and the dump
  plr  the cycle record (--pl-record, the stream's "plr" text): the fold's lock on A1 (at least 90% after 10 s) and
       never on A9; every record carries the predictor's number (4)

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

import gate_support as G
import synth as SY

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
PREDICTOR = 4   # PatternLockSignal::PREDICTOR
PL_COLUMNS = ("pl_lock", "pl_hits", "pl_n", "pl_next", "pl_nmask")   # by name: later columns follow them (S5's)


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


def test_a1_locks_and_holds(tmp_path):
    r = run(tmp_path, "A1")
    assert locked_share(r, 10.0, 58.0) >= 0.9
    assert flips_per_min(r, 10.0, 58.0) <= 1.0
    assert all(c["len"] >= 1 and all(0 <= b < c["len"] for b in c["bins"]) for c in r["cycles"])


def test_a3_unlocks_in_the_break_and_relocks(tmp_path):
    r = run(tmp_path, "A3")
    entry = min(x for x in r["truth"].kicks if x > 40.0)
    assert locked_share(r, 38.0, entry - 0.5) == 0.0
    assert locked_share(r, entry + 4.0, entry + 10.0) == 1.0


def test_a9_never_locks(tmp_path):
    assert not run(tmp_path, "A9")["rows"]["pl_lock"].any()


def test_a10_dropped_kicks_keep_the_lock(tmp_path):
    r = run(tmp_path, "A10")
    assert locked_share(r, 15.0, 58.0) >= 0.9


def test_lock_off_changes_only_the_signal(tmp_path):
    """The picks and every estimator. The vote is off: its memory (on by default while the lock is on) reads the lock, so
    the emitted onsets do follow it (plan 5.3g)."""
    base = run(tmp_path / "base", "A4", G.PICKER_ONLY)
    other = run(tmp_path / "other", "A4", G.PICKER_ONLY, "--pl-lock-off=3")

    def head(path):
        lines = [line.split(",") for line in path.read_text().splitlines()]
        keep = [i for i, c in enumerate(lines[0]) if c not in PL_COLUMNS]
        assert len(keep) == len(lines[0]) - len(PL_COLUMNS), lines[0]
        return [",".join(row[i] for i in keep) for row in lines]

    a, b = head(base["files"]["rows"]), head(other["files"]["rows"])
    # the first difference, not pytest's diff of the whole lists (quadratic on 3750 rows: it ran 40 min, 2026-12-24)
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    assert len(a) == len(b) and diff is None, (len(a), len(b), diff, a[0], diff is not None and (a[diff], b[diff]))
    assert base["files"]["sig"].read_bytes() == other["files"]["sig"].read_bytes()


# --- the cycle record (plr) ---


def test_fold_lock_on_a1_never_on_a9(tmp_path):
    def share(name):
        r = run(tmp_path / name, name)
        recs = [json.loads(t) for t in r["files"]["rec"].read_text().splitlines()]
        late = [x for x in recs if x[2] >= 10 * FPS]
        return float(np.mean([x[10] for x in late])), [x[10] for x in recs]
    a1, _ = share("A1")
    _, a9 = share("A9")
    assert a1 >= 0.9
    assert not any(a9)


def test_every_record_names_the_predictor(tmp_path):
    r = run(tmp_path, "A1")
    recs = [json.loads(t) for t in r["files"]["rec"].read_text().splitlines()]
    assert recs and all(x[1] == PREDICTOR for x in recs)
