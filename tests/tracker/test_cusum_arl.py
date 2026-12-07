"""Known answers and mutants for cusum_arl.py: the section reset's CUSUM sized by its average run lengths (plan 4.7;
review of 2026-12-07). The ARLs are derived by hand where the chain is small, checked against the reset's own
statistic (repetition.slot_step) by simulation, and the threshold choice on constructed slot sets."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import cusum_arl as A
import repetition as REP


def test_constants_are_the_resets():
    assert (A.UP, A.DOWN, A.H_FILL) == (REP.SLOT_W_HIT, REP.SLOT_W_MISS, REP.SLOT_H)
    assert A.NULL_MAX == REP.SLOT_P0[0] / REP.SLOT_P0[1]


@pytest.mark.parametrize("h", [1, 4, 7])
def test_any_hit_alarms_when_h_is_at_most_one_hits_weight(h):
    """h <= 7: the first hit alarms and misses hold g at 0, so the run length is geometric: ARL = 1/p exactly."""
    for p in (Fraction(1, 4), Fraction(1, 2), Fraction(1, 10)):
        assert A.arl_exact(h, p) == 1 / p
        assert A.arl(h, float(p)) == pytest.approx(float(1 / p), rel=1e-12)


def test_h8_by_hand():
    """h = 8: from 0 a hit goes to 7, from 7 a miss to 3, from 3 a miss to 0; any other hit alarms. L0 = 1 + p L7 + q L0,
    L7 = 1 + q L3, L3 = 1 + q L0, so L0 = (1 + p + p q) / (p (1 - q^2)): 92/7 at p = 1/4."""
    for p in (Fraction(1, 4), Fraction(1, 3), Fraction(2, 5)):
        q = 1 - p
        assert A.arl_exact(8, p) == (1 + p + p * q) / (p * (1 - q * q))
    assert A.arl_exact(8, Fraction(1, 4)) == Fraction(92, 7)


def test_float_and_exact_agree_and_the_reviews_numbers():
    """The review's numbers: ARL0 about 169 cycles at the gate's 1/4, about 20 cycles at techno-dub's p 0.46."""
    assert A.arl(29, 0.25) == pytest.approx(float(A.arl_exact(29, Fraction(1, 4))), rel=1e-9)
    assert A.arl(29, 0.25) == pytest.approx(169.4, abs=0.05)
    assert A.arl(29, 0.46) == pytest.approx(19.9, abs=0.05)
    assert A.arl(29, 0.0) == float("inf")


def test_arl_rises_with_h_and_falls_with_p():
    a = [A.arl(h, 0.2) for h in (29, 36, 43, 50)]
    assert a == sorted(a) and a[0] < a[-1]
    b = [A.arl(36, p) for p in (0.1, 0.2, 0.3, 0.5)]
    assert b == sorted(b, reverse=True)


def test_cdf_against_the_resets_own_statistic():
    """The run-length distribution against repetition.slot_step itself: one slot held quiet (fixed counts with
    pi < 1/4), hit at rate p each cycle, from g = 0; the share alarmed within T cycles over 1500 runs matches the chain
    within its sampling error (4 standard errors)."""
    nb, b = 8, 4
    alpha, beta = np.zeros(nb), np.full(nb, 50.0)        # every slot quiet
    rng = np.random.default_rng(1)
    h, p, T, runs = 29, 0.25, 120, 1500
    alarmed = 0
    for _ in range(runs):
        g = np.zeros(nb, int)
        for _ in range(T):
            hits = np.zeros(nb, bool)
            hits[b] = rng.random() < p
            g, alarm = REP.slot_step(g, hits, alpha, beta, h)
            if alarm:
                alarmed += 1
                break
    want = A.run_length_cdf(h, p, T)
    se = np.sqrt(want * (1 - want) / runs)
    assert abs(alarmed / runs - want) < 4 * se, (alarmed / runs, want)


def test_cdf_tends_to_one_and_its_mean_is_the_arl():
    h, p = 29, 0.25
    cdf = [A.run_length_cdf(h, p, T) for T in range(0, 4000)]
    assert cdf[0] == 0.0 and cdf[-1] > 0.999999 and all(x <= y + 1e-15 for x, y in zip(cdf, cdf[1:]))
    assert sum(1 - c for c in cdf) == pytest.approx(A.arl(h, p), rel=1e-6)   # E[N] = sum P(N > T)


def test_fwer_is_sidaks_product():
    s = [(0.2, 100), (0.1, 300)]
    a, b = A.run_length_cdf(36, 0.2, 100), A.run_length_cdf(36, 0.1, 300)
    assert A.fwer(36, s) == pytest.approx(1 - (1 - a) * (1 - b), rel=1e-12)
    assert A.fwer(36, []) == 0.0
    assert A.fwer(36, s + s) > A.fwer(36, s)               # more slots tested at once: more false alarms


def test_null_slots_split_rises_from_the_null():
    groups = [{"tested": [10, 0, 20, 8], "hits": [1, 0, 10, 2]}, {"tested": [4], "hits": [0]}]
    null, rises = A.null_slots(groups)
    assert null == [(0.1, 10), (0.0, 4)] and rises == 2      # 10/20 = 0.5 and 2/8 = 0.25 are not below 1/4


def test_choose_h_is_the_smallest_meeting_the_target():
    tracks = {"a": [(0.2, 300)] * 10, "b": [(0.1, 300)] * 20}
    h, tried = A.choose_h(tracks, 0.05)
    assert tried[h] <= 0.05 and tried[h - 1] > 0.05 and min(tried) == A.H_FILL
    quiet = {"a": [(0.01, 50)]}
    assert A.choose_h(quiet)[0] == A.H_FILL                 # already quiet at the fill bound: unchanged
    assert A.choose_h({"a": [(0.24, 10 ** 5)] * 50}, 0.05, h_max=40)[0] is None


# --- mutants: each wrong chain fails a known answer -------------------------------------------------------------------


def _no_floor(h, p, up=A.UP, down=A.DOWN):
    """The statistic without its floor at 0: misses below 0 are lost (here: a miss at 0 alarms, a wrong absorbing
    edge), so the chain is not Page's."""
    Q = np.zeros((h, h))
    for g in range(h):
        if g + up < h:
            Q[g, g + up] += p
        if g - down >= 0:
            Q[g, g - down] += 1 - p
    return Q


_orig_arl = A.arl


def _alarm_above(monkeypatch):
    """The alarm at g > h instead of g >= h (one state too many)."""
    monkeypatch.setattr(A, "arl", lambda h, p, up=A.UP, down=A.DOWN: _orig_arl(h + 1, p, up, down))


def _no_floor_patch(monkeypatch):
    monkeypatch.setattr(A, "transient", _no_floor)


@pytest.mark.parametrize("mutant", [_no_floor_patch, _alarm_above])
def test_mutant_fails(mutant, monkeypatch):
    mutant(monkeypatch)
    with pytest.raises(AssertionError):
        test_float_and_exact_agree_and_the_reviews_numbers()
