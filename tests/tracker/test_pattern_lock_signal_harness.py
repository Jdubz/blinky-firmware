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
  plr  the cycle record (--pl-record, the stream's "plr" text): one per cycle call, in order, every field the signal's
       own (the dump's frame, back, period, bins and lock), the fold's bins the peak rule on the pattern the tracker
       held at the report (the signals trace's P line before each C: confidence_study.tracker_cycles), on every variant;
       the fold's lock on A1 (at least 90% after 10 s) and never on A9

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

import harness_lag as HL
import synth as SY

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
VARIANTS = ("K", "K_freeze", "K_hold", "K_snare", "K_soft", "K_gate")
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


def predicted_times(r: dict) -> np.ndarray:
    """Every cycle's predicted hits (s, audio clock), less the kick events' known lag."""
    out = []
    for c in r["cycles"]:
        s = (c["frame"] - c["back"]) / FPS
        out += [s + b * c["period"] / c["len"] / FPS - HL.KICK_EVENT_S for b in c["bins"]]
    return np.asarray(sorted(out))


def test_a1_locks_and_holds(tmp_path):
    r = run(tmp_path / "K", "A1", "--pl-variant=K")
    assert locked_share(r, 10.0, 58.0) >= 0.9
    assert flips_per_min(r, 10.0, 58.0) <= 1.0
    assert all(c["len"] >= 1 and all(0 <= b < c["len"] for b in c["bins"]) for c in r["cycles"])
    for v in ("K_freeze", "K_hold"):
        o = run(tmp_path / v, "A1", f"--pl-variant={v}")
        late = [c["bins"] for c in r["cycles"] if c["frame"] >= 10 * FPS]
        assert [c["bins"] for c in o["cycles"] if c["frame"] >= 10 * FPS] == late, v


def test_a3_freeze_predicts_the_return(tmp_path):
    """K has nothing to fold at the return; K_freeze, which skips the silent epochs, predicts the returning kick's
    beat. (2026-12-21, #531) Within a beat, not 50 ms: until the lag-20 seed, the break's last decision was source 1's
    lag-20 flank peak x 3 = 60 frames (2.05 beats, plan 4.6), held through the gap, and its cycle put three predictions
    in the entry's beat, one 32 ms from it. With the true 3-beat cycle (87 frames against 87.9) the frozen fold drifts
    about 0.9 frame a cycle over the 15 s gap and predicts the return 192 ms early: the memory holds, the grid doesn't."""
    k = run(tmp_path / "K", "A3", "--pl-variant=K")
    fz = run(tmp_path / "F", "A3", "--pl-variant=K_freeze")
    entry = min(x for x in k["truth"].kicks if x > 40.0)
    near = lambda p: bool((np.abs(p - entry) <= 60 / 128).any())   # noqa: E731  (A3 is 128 BPM: a beat)
    assert not near(predicted_times(k))
    assert near(predicted_times(fz))
    assert locked_share(k, 38.0, entry - 0.5) == 0.0
    assert locked_share(k, entry + 4.0, entry + 10.0) == 1.0


def test_a9_never_locks(tmp_path):
    for v in VARIANTS:
        r = run(tmp_path / v, "A9", f"--pl-variant={v}")
        assert not r["rows"]["pl_lock"].any(), v


def test_a10_dropped_kicks_keep_the_lock(tmp_path):
    r = run(tmp_path / "K", "A10", "--pl-variant=K")
    assert locked_share(r, 15.0, 58.0) >= 0.9


@pytest.mark.parametrize("extra", [("--pl-variant=K",), ("--pl-variant=K_snare",), ("--pl-variant=K_soft",),
                                   ("--pl-variant=K_gate",),
                                   ("--pl-variant=K_freeze", "--pl-lock-off=3")])
def test_switches_change_only_the_signal(tmp_path, extra):
    base = run(tmp_path / "base", "A4")
    other = run(tmp_path / "other", "A4", *extra)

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

RECORD_TEXT_MAX = 199       # PatternLockSignal::RECORD_CHARS (200) less its NUL: the longest text


def mask_bits(hexs: str, n: int) -> list[int]:
    """A record's mask: ceil(n / 8) bytes of hex, byte i's bit k bin 8 i + k."""
    raw = bytes.fromhex(hexs)
    assert len(raw) == ((n + 7) // 8 if n > 0 else 0)
    return [j for j in range(n) if (raw[j >> 3] >> (j & 7)) & 1]


def q16(x: float) -> int:
    """lroundf(x * 65536.0f) as the chip computes it: single precision, half away from zero."""
    v = float(np.float32(x) * np.float32(65536.0))
    return int(np.floor(abs(v) + 0.5)) * (1 if v >= 0 else -1)


@pytest.mark.parametrize("name", ["A1", "A4", "A9"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_record_is_the_signal_and_the_fold(tmp_path, name, variant):
    import confidence_study as C
    r = run(tmp_path, name, f"--pl-variant={variant}")
    texts = r["files"]["rec"].read_text().splitlines()
    recs = [json.loads(t) for t in texts]
    tc = C.tracker_cycles(r["files"]["sig"])
    assert len(recs) == len(tc) == len(r["cycles"]) > 0
    assert max(len(t) for t in texts) <= RECORD_TEXT_MAX
    for i, (rec, c, d) in enumerate(zip(recs, tc, r["cycles"])):
        cyc, v, frame, bq, pq, lock, n, mhex, fn, fhex, flock = rec
        assert cyc == i + 1 and v == VARIANTS.index(variant)
        assert frame == c.frame == d["frame"]
        assert bq == q16(c.back) and pq == q16(c.period_f)
        assert n == d["len"] and mask_bits(mhex, n) == d["bins"] and lock == d["lock"]
        assert fn == len(c.pattern)
        assert mask_bits(fhex, fn) == C.peaks(np.asarray(c.pattern, float)).tolist(), i
        assert flock in (0, 1)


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


def test_the_default_is_k_gate(tmp_path):
    """The chips' and the harness's default (PatternLockSignal::DEFAULT_VARIANT; plan §9, "K_gate on the chips")."""
    r = run(tmp_path / "d", "A1")
    recs = [json.loads(t) for t in r["files"]["rec"].read_text().splitlines()]
    assert recs and all(x[1] == VARIANTS.index("K_gate") for x in recs)
