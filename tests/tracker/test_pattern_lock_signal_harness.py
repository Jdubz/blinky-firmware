"""L2 and L4 for the chip's pattern lock signal (blinky-things/audio/PatternLockSignal.h; plan 4.27) through the host
harness: the C++ is the one implementation, and this file only reads its outputs (the rows' pl_* columns and
--pl-dump) on synthetic scenarios with known answers.

  A1   steady four-on-the-floor: locked at least 90% of the time after 10 s, at most 1 flip a minute; K_freeze and
       K_hold give K's predictions (no break, no pattern change)
  A3   15 s breakdown from 30 s (longer than the fold's 12.7 s): K predicts nothing near the returning kick, K_freeze
       does; the lock is off in the break and back within 4 s of the return
  A9   room noise: no variant ever locks
  A10  20% of the kicks dropped: locked at least 90% of the time after 15 s
  L4   the variant switch and the lock-off switch change nothing but the pl_* columns and the dump

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

import harness_lag as HL
import synth as SY

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
VARIANTS = ("K", "K_freeze", "K_hold", "K_snare")
PL_COLUMNS = 5   # pl_lock,pl_hits,pl_n,pl_next,pl_nmask: the rows' last columns


def run(tmp, name: str, *extra: str) -> dict:
    pcm, truth = SY.scenario(name)
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "in.pcm"
    pcm.tofile(p)
    files = {k: tmp / f"{k}.csv" for k in ("rows", "pl", "sig")}
    subprocess.run([EXE, str(p), str(files["rows"]), "60", "0.25", "1", f"--pl-dump={files['pl']}",
                    f"--signals-trace={files['sig']}", *extra], check=True)   # exit 1 on an invariant violation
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


def predicted_times(r: dict) -> np.ndarray:
    """Every cycle's predicted hits (s, audio clock), less the kick events' known lag."""
    out = []
    for c in r["cycles"]:
        s = (c["frame"] - c["back"]) / FPS
        out += [s + b * c["period"] / c["len"] / FPS - HL.KICK_EVENT_S for b in c["bins"]]
    return np.asarray(sorted(out))


def test_a1_locks_and_holds(tmp_path):
    r = run(tmp_path / "K", "A1")
    assert locked_share(r, 10.0, 58.0) >= 0.9
    assert flips_per_min(r, 10.0, 58.0) <= 1.0
    assert all(c["len"] >= 1 and all(0 <= b < c["len"] for b in c["bins"]) for c in r["cycles"])
    for v in ("K_freeze", "K_hold"):
        o = run(tmp_path / v, "A1", f"--pl-variant={v}")
        late = [c["bins"] for c in r["cycles"] if c["frame"] >= 10 * FPS]
        assert [c["bins"] for c in o["cycles"] if c["frame"] >= 10 * FPS] == late, v


def test_a3_freeze_predicts_the_return(tmp_path):
    k = run(tmp_path / "K", "A3")
    fz = run(tmp_path / "F", "A3", "--pl-variant=K_freeze")
    entry = min(x for x in k["truth"].kicks if x > 40.0)
    near = lambda p: bool((np.abs(p - entry) <= 0.05).any())   # noqa: E731
    assert not near(predicted_times(k))
    assert near(predicted_times(fz))
    assert locked_share(k, 38.0, entry - 0.5) == 0.0
    assert locked_share(k, entry + 4.0, entry + 10.0) == 1.0


def test_a9_never_locks(tmp_path):
    for v in VARIANTS:
        r = run(tmp_path / v, "A9", f"--pl-variant={v}")
        assert not r["rows"]["pl_lock"].any(), v


def test_a10_dropped_kicks_keep_the_lock(tmp_path):
    r = run(tmp_path / "K", "A10")
    assert locked_share(r, 15.0, 58.0) >= 0.9


@pytest.mark.parametrize("extra", [("--pl-variant=K_snare",), ("--pl-variant=K_freeze", "--pl-lock-off=3")])
def test_switches_change_only_the_signal(tmp_path, extra):
    base = run(tmp_path / "base", "A4")
    other = run(tmp_path / "other", "A4", *extra)

    def head(path):
        return [",".join(line.split(",")[:-PL_COLUMNS]) for line in path.read_text().splitlines()]

    assert head(base["files"]["rows"]) == head(other["files"]["rows"])
    assert base["files"]["sig"].read_bytes() == other["files"]["sig"].read_bytes()
