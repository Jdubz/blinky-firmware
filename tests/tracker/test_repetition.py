"""Tests for the repetition tracker reference (tests/tracker/repetition.py)."""

import math

import numpy as np
import pytest

import repetition as R


def mask(nb, idx):
    m = np.zeros(nb, bool)
    m[list(idx)] = True
    return m


def test_cycle_hits_nearest_bin_and_cycle_edges():
    nb = R.n_bins(0.5)  # 16 bins of ~31 ms
    m = R.cycle_hits(np.array([0.0, 0.124, 0.492]), 0.0, 0.5, nb)
    assert m[0] and m[4]
    assert m.sum() == 2   # 0.492 s is within half a bin of the next start: the next cycle's
    nxt = R.cycle_hits(np.array([0.492]), 0.5, 0.5, nb)
    assert nxt[0] and nxt.sum() == 1
    early = R.cycle_hits(np.array([-0.008]), 0.0, 0.5, nb)
    assert early[0]      # a kick just before this start is this cycle's bin 0


def test_repeating_pattern_is_predicted_and_a_change_is_not():
    nb = 16
    rep = R.Repetition(nb, 0.5, t_half_s=8.0)
    pat = mask(nb, [0, 8])
    reps = [rep.step(pat)["rep"] for _ in range(20)]
    assert reps[-1] > 0.8
    assert reps[-1] > reps[2]
    changed = rep.step(mask(nb, [4, 12]))["rep"]
    assert changed < 0


def test_missing_expected_hit_lowers_prediction():
    nb = 16
    full, part = R.Repetition(nb, 0.5, 8.0), R.Repetition(nb, 0.5, 8.0)
    pat = mask(nb, [0, 4, 8, 12])
    for _ in range(20):
        full.step(pat)
        part.step(pat)
    assert part.step(mask(nb, [0, 4, 8]))["rep"] < full.step(pat)["rep"]


def test_one_bin_tolerance():
    nb = 16
    a, b = R.Repetition(nb, 0.5, 8.0), R.Repetition(nb, 0.5, 8.0)
    for _ in range(20):
        a.step(mask(nb, [0, 8]))
        b.step(mask(nb, [0, 8]))
    on, off = a.step(mask(nb, [0, 8]))["rep"], b.step(mask(nb, [0, 9]))["rep"]
    assert off > 0.5 and abs(on - off) < 0.35


def test_counts_are_capped_by_forgetting():
    nb, cyc, th = 16, 0.5, 4.0
    rep = R.Repetition(nb, cyc, th)
    for _ in range(500):
        rep.step(mask(nb, [0]))
    cap = 1.0 / (1.0 - 0.5 ** (cyc / th))
    assert (rep.alpha + rep.beta).max() <= cap + 1e-6
    p = (rep.alpha + R.PRIOR) / (rep.alpha + rep.beta + 2 * R.PRIOR)
    assert p.max() < 1.0 and p.min() > 0.0


def test_breakdown_freezes_then_pattern_returns_predicted():
    nb = 16
    rep = R.Repetition(nb, 0.5, 4.0)
    pat = mask(nb, [0, 8])
    for _ in range(20):
        rep.step(pat)
    before = rep.alpha.copy()
    outs = [rep.step(np.zeros(nb, bool)) for _ in range(16)]  # 8 s of silence
    assert not any(o["frozen"] for o in outs[:3]) and all(o["frozen"] for o in outs[3:])
    assert np.allclose(rep.alpha, before * rep.lam ** 3)  # only the cycles before the 2 s mark decayed
    assert rep.step(pat)["rep"] > 0.7


def test_novelty_fires_on_a_sustained_change_and_partially_resets():
    nb = 16
    rep = R.Repetition(nb, 0.5, 8.0)
    for _ in range(30):
        rep.step(mask(nb, [0, 8]))
    fired = [rep.step(mask(nb, [3, 11]))["novelty"] for _ in range(4)]
    assert any(fired)


def test_no_forgetting_option():
    rep = R.Repetition(16, 0.5, None)
    assert rep.lam == 1.0
    for _ in range(5):
        rep.step(mask(16, [0]))
    assert math.isclose(rep.alpha[0], 5.0)


# --- section memory (plan 4.7, revised after phase 0) ----------------------------------------------------


def test_count_ceiling_keeps_p_and_bounds_counts():
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    pat = mask(nb, [0, 4, 8, 12])
    for _ in range(10000):
        rep.step(pat)
    assert (rep.alpha + rep.beta).max() <= R.COUNT_CEIL + 1
    unbounded_p = (10000 + R.PRIOR) / (10000 + 2 * R.PRIOR)
    assert rep.p()[0] == pytest.approx(unbounded_p, abs=5e-3)
    assert rep.p()[1] < 0.01


def test_silence_beyond_30s_resets_and_shorter_freezes():
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for _ in range(20):
        rep.step(mask(nb, [0, 8]))
    for _ in range(40):                 # 20 s of silence: frozen, kept
        rep.step(np.zeros(nb, bool))
    assert rep.alpha.sum() > 0
    outs = [rep.step(np.zeros(nb, bool)) for _ in range(30)]  # past 30 s in all
    assert any(o["reset"] for o in outs) and rep.alpha.sum() == 0


def test_remap_beat_to_bar_predicts_like_a_bar_tracker():
    beat, bar = 0.5, 2.0
    nb_beat, nb_bar = R.n_bins(beat), R.n_bins(bar)
    b = R.Repetition(nb_beat, beat, None)
    w = R.Repetition(nb_bar, bar, None)
    for _ in range(32):
        b.step(mask(nb_beat, [0]))
    quarters = [int(x) for x in np.round(nb_bar * np.arange(4) / 4)]  # where real quarter-bar hits land
    for _ in range(8):
        w.step(mask(nb_bar, quarters))
    assert b.remap(bar) == "remap"
    nxt = mask(nb_bar, quarters)
    assert b.step(nxt)["rep"] == pytest.approx(w.step(nxt)["rep"], abs=0.1)


def test_remap_bar_to_beat_averages():
    bar = 2.0
    nb_bar = R.n_bins(bar)
    w = R.Repetition(nb_bar, bar, None)
    for _ in range(16):
        w.step(mask(nb_bar, [0, int(np.round(nb_bar / 2))]))   # kicks on 1 and 3: every second beat
    assert w.remap(0.5) == "remap"
    assert w.p()[0] == pytest.approx(0.5, abs=0.05)


def test_cross_family_change_resets():
    rep = R.Repetition(16, 0.5, None)
    for _ in range(20):
        rep.step(mask(16, [0]))
    assert rep.remap(0.75) == "reset" and rep.alpha.sum() == 0


def test_a_fill_lowers_one_bar_without_reset():
    nb = 64
    rep = R.Repetition(nb, 2.0, None)
    groove = mask(nb, [0, 16, 32, 48])
    reps = []
    for i in range(64):
        o = rep.step(mask(nb, [0, 8, 24, 40, 44, 56, 60]) if i % 8 == 7 else groove)
        reps.append(o)
    fills = [o["rep"] for i, o in enumerate(reps) if i % 8 == 7 and i > 16]
    grooves = [o["rep"] for i, o in enumerate(reps) if i % 8 == 0 and i > 16]
    assert max(fills) < min(grooves)
    assert not any(o["novelty"] or o["reset"] for o in reps)


def test_one_bin_jitter_snaps_to_the_established_bin():
    """Plan 4g exposed it: a kick near a bin edge alternates between neighbours; it must not split into two ~50%
    bins."""
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for _ in range(10):
        rep.step(mask(nb, [4]))
    reps = [rep.step(mask(nb, [4] if i % 2 else [5]))["rep"] for i in range(30)]
    assert rep.p()[4] > 0.9 and rep.p()[5] < 0.1
    assert np.mean(reps[10:]) > 0.85


def test_a_pattern_moved_two_bins_migrates():
    nb = 16
    rep = R.Repetition(nb, 0.5, None)
    for _ in range(10):
        rep.step(mask(nb, [4]))
    for _ in range(30):
        rep.step(mask(nb, [6]))
    assert rep.p()[6] > 0.5


def test_mutant_without_snap_splits_the_bin():
    nb = 16
    orig = R.snap
    R.snap = lambda hits, p: hits
    try:
        rep = R.Repetition(nb, 0.5, None)
        for _ in range(10):
            rep.step(mask(nb, [4]))
        for i in range(30):
            rep.step(mask(nb, [4] if i % 2 else [5]))
        assert rep.p()[5] > 0.3   # without snapping the hit splits: the jitter test above catches it
    finally:
        R.snap = orig
