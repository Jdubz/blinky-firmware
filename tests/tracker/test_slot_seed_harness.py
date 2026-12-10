"""L2 and L4 for 4b's what-if (plan phase 4 step 4b; slot_seed_whatif): the chip's signals trace on synthetic audio
replayed through the mirror with the slot cache off and on.

Asserted:
  L4      the slot cache off: S3's counts after every cycle call equal the chip's --s3-dump exactly, every traced output
          equals the mirror's, and the what-if's 1x is pattern_lock_study's 1x on the chip's dump
  all     (ABA: A four on the floor with claps 16 bars, B a sparse backbeat break 16 bars, A again; A3; A1; each mode)
          every check's decision and seed equal the reference's (slot_seed_ref) on the chip's own logged inputs; the
          cache saves (Q passes its gate); a "replace" seed writes N0 = 2 cycles per bin; the seeded 1x equals today's
          until the first seed
  A3      the 15 s breakdown: no seed after the return unless S3 was weakened in it (S3 freezes for up to 30 s)
Reported: the checks' actions and seeds per scenario, and T3 of the 1x and the seeded 1x against the truth kicks in the
15 s after each section start (whether ABA's sections differ enough for their own slots depends on the fold's cycle:
the slot thresholds are today's, 0.40 and 0.70).

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import confidence_study as C
import harness_lag as HL
import pattern_lock_study as PLS
import rhythm_signals_ref as RS
import rhythm_xref as X
import s3_xref as SX
import slot_seed_whatif as W
import synth as S
import test_slot_seed as TS

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
_cache: dict = {}


def aba():
    tr = S.Track(92, seed=0)
    end = tr.bars(S.FOUR_FLOOR_CLAP, 128, 0.0, 16)
    tr.section(end)
    end2 = tr.bars(S.SPARSE_BREAK_HATS, 128, end, 16)
    tr.section(end2)
    tr.bars(S.FOUR_FLOOR_CLAP, 128, end2, 16)
    return tr.render(), tr.truth


def run(name, tmp_path_factory):
    if name not in _cache:
        pcm, truth = aba() if name == "ABA" else S.scenario(name)
        d = tmp_path_factory.mktemp(f"seed_{name}")
        p = d / f"{name}.pcm"
        pcm.tofile(p)
        s3d = d / "s3.csv"
        files = X.harness(EXE, p, d, [f"--s3-dump={s3d}"])
        r = X.load(files)
        _cache[name] = (r, SX.read_dump(s3d), truth)
    return _cache[name]


def t3_after(m, truth, t0, span=15.0):
    """T3 of the 1x's predictions (audio clock, the kick events' lag) against the truth kicks in [t0, t0 + span)."""
    cyc = PLS.lock_cycles(m, HL.KICK_EVENT_S)
    pred, sp = C.horizon_predictions([c[:3] for c in cyc], 1)
    kicks = np.asarray([k for k in truth.kicks if t0 <= k < t0 + span], float)
    starts = [s for s in np.arange(t0, t0 + span - 4 + 1e-9, 1.0)]
    v = C.t3_windows(pred, sp, kicks, starts)[0]
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


@pytest.mark.parametrize("name", ["ABA", "A3", "A1"])
def test_slot_cache_off_is_the_chips_s3(name, tmp_path_factory):
    r, chip, _ = run(name, tmp_path_factory)
    dumps, rs = W.replay(r.trace, r.decisions)
    bad = W.dump_mismatches(dumps, chip)
    print(f"\n{name}: {len(chip)} cycle calls, {len(bad)} where the replay's S3 isn't the chip's")
    assert len(dumps) == len(chip) > 50 and not bad
    res = RS.compare(r.trace, RS.replay(r.trace, r.decisions))
    assert all(v == 0 for v in res["mismatches"].values()), res["first"]


@pytest.mark.parametrize("name", ["ABA", "A3", "A1"])
@pytest.mark.parametrize("mode", ["replace", "add"])
def test_seeded_replay_follows_the_reference(name, mode, tmp_path_factory):
    """On the chip's own inputs: every check's decision and every seed equal the reference's, the cache saves at all
    (Q passes its gate on these clean scenarios), and a seed writes N0 cycles per bin ("replace")."""
    r, chip, truth = run(name, tmp_path_factory)
    dumps, rs = W.replay(r.trace, r.decisions, mode)
    log = rs.slot_seed.log
    acts = W.actions(rs)
    print(f"\n{name} {mode}: {acts}; seeds at {[round(s['t'], 2) for s in W.seeds(rs)]} s; sections {truth.sections}")
    assert acts.get("new", 0) >= 1 and len(log) > 20
    assert TS.compare(log, mode) == 0
    for e in log:
        if e["seeded"] and mode == "replace":
            assert all(a + b == 2 * 256 for a, b in zip(*e["after"]))
    if name == "A3":    # a seed after the return only where S3 was weakened in the breakdown (it freezes, 30 s)
        back = truth.sections[1]
        weak = any(e["weakened"] for e in log if truth.sections[0] <= e["frame"] / FPS < back + 15)
        sd = [s for s in W.seeds(rs) if back <= s["t"] < back + 15]
        print(f"  A3: S3 weakened in the breakdown: {weak}; seeds in the 15 s after the return: {sd}")
        if not weak:
            assert not sd
    m0, m1 = W.masks(r.trace, W.replay(r.trace, r.decisions)[0]), W.masks(r.trace, dumps)
    for t0 in [10.0] + [t for t in truth.sections if t >= 10.0]:
        print(f"  T3 in the 15 s from {t0:.1f} s: 1x {t3_after(m0, truth, t0):.3f}, seeded {t3_after(m1, truth, t0):.3f}")


@pytest.mark.parametrize("mode", ["replace", "add"])
def test_masks_off_equal_the_studys_1x(mode, tmp_path_factory):
    """The what-if's 1x with the cache off is pattern_lock_study's 1x on the chip's dump (one_x on the same counts);
    the seeded one differs only from the first seed on."""
    r, chip, _ = run("ABA", tmp_path_factory)
    off = W.masks(r.trace, chip)
    mine = W.masks(r.trace, W.replay(r.trace, r.decisions)[0])
    assert len(off) == len(mine) and all(a[0] == b[0] and np.array_equal(a[2], b[2]) for a, b in zip(off, mine))
    dumps, rs = W.replay(r.trace, r.decisions, mode)
    seeded = W.masks(r.trace, dumps)
    first = min((s["frame"] for s in W.seeds(rs)), default=None)
    for (s0, _, m0), (s1, _, m1), d in zip(mine, seeded, dumps):
        if first is None or d.frame < first:
            assert np.array_equal(m0, m1)
