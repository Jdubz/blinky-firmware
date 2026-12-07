"""L0 for the phase filter's L5 study (plan 4.17): the bar and T2 on the frame clock, on synthetic numbers with known
answers, and must-fail variants.

  the bar      each of its four checks on constructed tracks (mean up, up on more than half, no drop beyond 0.02, T3s);
               a drop of exactly 0.02 (rounded means) is not beyond it; h = 2 and 4 read T3_h2, T3_h4
  T2 frames    a phase locked to the kicks gives the lock minus a near-0 null; a constant offset changes nothing (T2 is
               blind to it); kicks on every beat at a two-beat cycle lock at m = 2; a phase unrelated to the kicks gives
               about 0; fewer than 4 kicks give nan. (A dropped lag is a constant offset, which T2 can't see: no mutant.)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import phase_filter_study as ST
import phase_filter_whatif as W

FPS = 62.5


def track(name, t3, t3_shadow, t3s=0.3, t3s_shadow=0.3, h2=None):
    def rec(v, s):
        return {"T1": 0.9, "T3": v, "T3_h2": v if h2 is None else h2[0], "T3_h4": v,
                "T3s": {"nrf": {1: s, 2: s, 4: s}, "human": {1: s, 2: s, 4: s}}}
    return {"track": name, "variants": {"today": rec(t3, t3s), "shadow": rec(t3_shadow, t3s_shadow)}}


def tracks(deltas, base=0.5, **kw):
    return [track(f"t{i}", base, round(base + d, 3), **kw) for i, d in enumerate(deltas)]


def test_bar_met():
    b = ST.bar(tracks([0.01, 0.02, 0.0, 0.005, -0.01]))
    assert b["checks"] == [True, True, True, True] and b["met"] and len(b["up"]) == 3 and b["n"] == 5


def test_bar_mean_must_rise():
    b = ST.bar(tracks([0.0, 0.0, 0.0]))
    assert b["checks"][0] is False and not b["met"]


def test_bar_up_on_more_than_half():
    b = ST.bar(tracks([0.1, 0.0, 0.0, -0.01]))         # mean up, but up on 1 of 4
    assert b["checks"] == [True, False, True, True]
    b = ST.bar(tracks([0.1, 0.01, 0.0, -0.01]))        # 2 of 4: not more than half
    assert b["checks"][1] is False


def test_bar_drop_beyond_002_and_exactly_002():
    b = ST.bar(tracks([0.05, 0.05, -0.021]))
    assert b["T3_down"] == ["t2"] and b["checks"][2] is False
    b = ST.bar(tracks([0.05, 0.05, -0.02]))             # exactly 0.02 on the rounded means: not more than 0.02
    assert b["T3_down"] == [] and b["checks"][2] is True


def test_bar_t3s():
    t = tracks([0.05, 0.05, 0.05])
    t[1]["variants"]["shadow"]["T3s"]["nrf"][1] = 0.27   # -0.03: beyond the drop
    b = ST.bar(t)
    assert b["T3s_down"] == ["t1"] and b["checks"][3] is False
    t = tracks([0.05, 0.05, 0.05], t3s=0.3, t3s_shadow=0.29)  # the mean down by 0.01, no track beyond 0.02
    assert ST.bar(t)["checks"][3] is False


def test_bar_reads_the_horizon():
    t = [track("a", 0.5, 0.6, h2=(0.4,)), track("b", 0.5, 0.6, h2=(0.4,))]
    assert ST.bar(t, 1)["met"] and ST.bar(t, 2)["T3_delta"] == 0.0 and not ST.bar(t, 2)["met"]


def test_bar_d4_timing_mean():
    t = [track("afrobeat-feelgood-groove", 0.4, 0.5), track("techno-dub-groove", 0.5, 0.52), track("x", 0.5, 0.4)]
    assert ST.bar(t)["T3_delta_d4_timing"] == pytest.approx(0.06)


# --- T2 on the frame clock ----------------------------------------------------------------------------------------------


BEAT = 0.5
LAG = 0.0237
FRAMES = np.arange(1, int(60 * FPS) + 1)
KICKS = np.arange(4.0, 58.0, BEAT)
STARTS = [float(s) for s in np.arange(4.0, 50.0, 1.0)]


def phase_locked(offset: float = 0.0, cycle: float = BEAT) -> np.ndarray:
    """A phase that is 0 at each kick's frame end (harness clock: kick + lag), plus a constant offset."""
    t = FRAMES / FPS - LAG
    return ((t - KICKS[0]) / cycle + offset) % 1.0


def null_of(n_kicks: int, draws: int = 2000) -> float:
    """The mean lock of n uniformly random phases (max over m = 1, 2, 4): T2's null, about 0.45 for 8 kicks."""
    rng = np.random.default_rng(0)
    return float(np.mean([max(abs(np.exp(2j * np.pi * m * rng.random(n_kicks)).mean()) for m in (1, 2, 4))
                          for _ in range(draws)]))


def test_t2_frames_locked():
    """Locked: lock 1 less the null of 8 random frames, so T2 sits at its ceiling, 1 - null (plan 6: about 0.6)."""
    v = np.array(W.t2_frames(FRAMES, phase_locked(), KICKS, STARTS, LAG))
    ceiling = 1.0 - null_of(8)
    assert abs(float(np.mean(v)) - ceiling) < 0.05 and v.min() > ceiling - 0.15, (v.mean(), ceiling)


def test_t2_frames_is_blind_to_a_constant_offset():
    a = W.t2_frames(FRAMES, phase_locked(), KICKS, STARTS, LAG)
    b = W.t2_frames(FRAMES, phase_locked(0.3), KICKS, STARTS, LAG)
    assert np.allclose(a, b, atol=0.02)


def test_t2_frames_two_beat_cycle_locks_at_m2():
    v = np.array(W.t2_frames(FRAMES, phase_locked(cycle=2 * BEAT), KICKS, STARTS, LAG))
    assert abs(float(np.mean(v)) - (1.0 - null_of(8))) < 0.05


def test_t2_frames_unrelated_phase_is_near_zero():
    rng = np.random.default_rng(3)
    v = np.array(W.t2_frames(FRAMES, rng.random(len(FRAMES)), KICKS, STARTS, LAG))
    assert abs(float(np.mean(v))) < 0.1


def test_t2_frames_few_kicks_is_nan():
    v = W.t2_frames(FRAMES, phase_locked(), np.array([5.0, 5.5, 6.0]), [4.0], LAG)
    assert len(v) == 1 and math.isnan(v[0])
