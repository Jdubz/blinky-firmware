"""L2 and L4 for the chip's pattern lock signal (blinky-things/audio/PatternLockSignal.h; plan 4.27) through the host
harness: the C++ is the one implementation, and this file only reads its outputs (the rows' pl_* columns and
--pl-dump) on synthetic scenarios with known answers.

  A1   steady four-on-the-floor: locked at least 90% of the time after 10 s, at most 1 flip a minute; K_freeze and
       K_hold give K's predictions (no break, no pattern change)
  A3   15 s breakdown from 30 s (longer than the fold's 12.7 s): K predicts nothing near the returning kick, K_freeze
       does; the lock is off in the break and back within 4 s of the return
  A9   room noise: no variant ever locks
  A1, A11, A14  the evidence vote (plan 4.29): on a steady kick, a two-bar kick and snare pattern with hats, and a kick
       with snares, both variants predict at least the share of the drums K_snare does, and at least 90% of what they
       predict is a drum; the equal weights never move; every run's weights sum to 1 (the harness checks each cycle)
  A8   hats alone: the vote predicts nothing (its onset source never makes a hit by itself)
  A12  the tracker goes long without a cycle report: the weights stay finite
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
VARIANTS = ("K", "K_freeze", "K_hold", "K_snare", "V_eq", "V_share")
PL_COLUMNS = 5   # pl_lock,pl_hits,pl_n,pl_next,pl_nmask: the rows' last columns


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
        head, bins, *w = line.split("|")
        f, back, period, n, lock, hits, hn, _splits = head.split(",")
        cycles.append({"frame": int(f), "back": float(back), "period": float(period), "len": int(n),
                       "lock": int(lock), "hits": int(hits), "n": int(hn),
                       "bins": [int(b) for b in bins.split(",")] if bins else [],
                       "w": [float(x) for x in w[0].split(",")] if w else None})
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


@pytest.mark.parametrize("variant", ["V_eq", "V_share"])
@pytest.mark.parametrize("name", ["A1", "A11", "A14"])
def test_the_vote_predicts_the_drums_and_not_the_hats(tmp_path, name, variant):
    r = run(tmp_path, name, f"--pl-variant={variant}")
    end = r["cycles"][-1]["frame"] / FPS - 1.0
    inside = lambda p: p[(p >= 10.0) & (p <= end)]   # noqa: E731
    p, ks = inside(predicted_times(r)), inside(predicted_times(run(tmp_path / "ks", name, "--pl-variant=K_snare")))
    drums = np.unique(np.round([x for x in r["truth"].kicks + r["truth"].snares if 10.0 <= x <= end], 3))
    near = lambda a, b: np.array([np.abs(b - x).min() <= 0.05 for x in a])   # noqa: E731
    assert near(drums, p).mean() >= near(drums, ks).mean()
    assert near(p, drums).mean() >= 0.9
    w = np.array([c["w"] for c in r["cycles"]])
    assert w.shape[1] == 4 and np.allclose(w.sum(axis=1), 1.0, atol=1e-5)
    if variant == "V_eq":
        assert (w == 0.25).all()
    else:
        assert np.ptp(w, axis=0).max() > 0.01


@pytest.mark.parametrize("variant", ["V_eq", "V_share"])
def test_the_vote_on_hats_alone_and_through_a_long_gap(tmp_path, variant):
    hats = run(tmp_path / "A8", "A8", f"--pl-variant={variant}")
    assert not any(c["bins"] for c in hats["cycles"])
    gap = run(tmp_path / "A12", "A12", f"--pl-variant={variant}")
    assert np.allclose([sum(c["w"]) for c in gap["cycles"]], 1.0, atol=1e-5)


def test_a10_dropped_kicks_keep_the_lock(tmp_path):
    r = run(tmp_path / "K", "A10")
    assert locked_share(r, 15.0, 58.0) >= 0.9


@pytest.mark.parametrize("extra", [("--pl-variant=K_snare",), ("--pl-variant=V_share",), ("--pl-variant=K_freeze", "--pl-lock-off=3")])
def test_switches_change_only_the_signal(tmp_path, extra):
    base = run(tmp_path / "base", "A4")
    other = run(tmp_path / "other", "A4", *extra)

    def head(path):
        return [",".join(line.split(",")[:-PL_COLUMNS]) for line in path.read_text().splitlines()]

    assert head(base["files"]["rows"]) == head(other["files"]["rows"])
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
