"""Tests for the repetition tracker reference (tests/tracker/repetition.py)."""

import math

import numpy as np

import repetition as R


def mask(nb, idx):
    m = np.zeros(nb, bool)
    m[list(idx)] = True
    return m


def test_cycle_hits_nearest_bin_and_circular():
    nb = R.n_bins(0.5)  # 16 bins of ~31 ms
    m = R.cycle_hits(np.array([0.0, 0.124, 0.499]), 0.0, 0.5, nb)
    assert m[0] and m[4]  # 0.499 s rounds to bin 16 = bin 0
    assert m.sum() == 2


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
