"""L1 for the hi-hat grid's reference (tatum_ref.py; plan 4.16): known answers on synthetic high-flux sequences, and
the must-fail mutants (plan 3.3), each running the real reference with one rule changed.

The sequences are pulse trains at the high flux's scale (peaks 0.03 over a floor of about 1e-4), each pulse split
between the two frames around its fractional time by linear interpolation. Expected values are derived here from the
train's construction (the 16th of a 128 BPM beat is 62.5 * 60 / 128 / 4 = 7.324 frames), never read from the reference.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import rhythm_ref as RR
import tatum_ref as T

FPS = 62.5
B128 = FPS * 60 / 128      # 29.297 frames
B174 = FPS * 60 / 174      # 21.552 frames
ACC = 0.01                 # L1's tolerance on tau (the refinement's error on these trains is at most 0.8%)


def train(period: float, n: int = 1200, amp: float = 0.03, accent: float | None = None, drop: float = 0.0,
          swing: float = 0.5, seed: int = 0, noise: float = 1e-4) -> np.ndarray:
    """Pulses every `period` frames from frame 3; every 4th pulse x accent; each dropped with probability `drop`;
    every odd pulse late by (swing - 0.5) * 2 periods; over a floor |N(0, noise)|."""
    rng = np.random.default_rng(seed)
    x = np.abs(rng.normal(0, noise, n))
    k, t = 0, 3.0
    while t < n - 2:
        a = amp * (accent if (accent and k % 4 == 0) else 1.0)
        tt = t + ((swing - 0.5) * 2 * period if k % 2 == 1 else 0.0)
        if not (drop and rng.random() < drop):
            i = int(np.floor(tt))
            f = tt - i
            x[i] += a * (1 - f)
            x[i + 1] += a * f
        k += 1
        t += period
    return x


def settled(x, **kw) -> np.ndarray:
    """tau once the window is full and settled (frames 300 on)."""
    return T.tatum_series(x, **kw)[300:]


def assert_tau(x, want: float, tol: float = ACC):
    v = settled(x)
    assert np.isfinite(v).all(), f"absent on {np.mean(~np.isfinite(v)):.1%} of frames"
    err = np.abs(v / want - 1.0)
    assert err.max() <= tol, (float(np.min(v)), float(np.max(v)), want)


# --- the ACF ---------------------------------------------------------------------------------------------------------


def test_sums_equal_a_from_scratch_sum():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 0.05, 700).astype(np.float32)
    q = T.quantize(x)
    n, S, P, head, tail = T.acf_series(q)
    for f in (0, 5, 20, 255, 256, 400, 699):
        w = q[max(0, f - T.WINDOW + 1): f + 1]
        assert n[f] == len(w) and S[f] == int(w.sum())
        for L in range(T.LAG_MAX + 1):
            assert P[f, L] == int(sum(int(w[i]) * int(w[i + L]) for i in range(len(w) - L)))
            if L and L <= len(w):
                assert head[f, L] == int(w[:L].sum()) and tail[f, L] == int(w[-L:].sum())


def test_centered_is_the_mean_subtracted_sum():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 0.05, 400).astype(np.float32)
    q = T.quantize(x)
    n, S, P, head, tail = T.acf_series(q)
    f = 399
    w = q[f - T.WINDOW + 1: f + 1].astype(float) / 2 ** 24
    d = w - w.mean()
    for L in (0, 1, 7, 21, 81):
        want = float(d[: len(d) - L] @ d[L:])
        assert abs(float(T.centered(n, S, P, head, tail, L)[f]) - want) <= 1e-6 * abs(float(d @ d)) + 1e-12


def test_quantize_refuses_out_of_range():
    with pytest.raises(ValueError):
        T.quantize(np.array([0.1, 1.5], np.float32))
    with pytest.raises(ValueError):
        T.quantize(np.array([-0.01], np.float32))


def test_absent_until_the_window_is_full():
    tau = T.tatum_series(train(B128 / 4))
    assert not np.isfinite(tau[: T.WINDOW - 1]).any() and np.isfinite(tau[T.WINDOW - 1:]).all()


def test_causal():
    x = train(B128 / 4)
    f = 600
    y = x.copy()
    y[f + 1:] = np.random.default_rng(9).uniform(0, 0.05, len(y) - f - 1)
    assert T.tatum_series(x)[f] == T.tatum_series(y)[f]


# --- known answers ---------------------------------------------------------------------------------------------------


def test_16ths_at_128():
    assert_tau(train(B128 / 4), B128 / 4)


def test_8ths_at_128():
    assert_tau(train(B128 / 2), B128 / 2)


def test_16ths_with_accented_beats_stay_at_the_16th():
    assert_tau(train(B128 / 4, accent=3.0), B128 / 4)


def test_16ths_with_20pc_dropped():
    assert_tau(train(B128 / 4, drop=0.2, seed=2), B128 / 4)


def test_16ths_at_174_read_the_16th_not_the_dotted_8th():
    assert_tau(train(B174 / 4), B174 / 4)


def test_triplet_tatum():
    assert_tau(train(B128 / 3), B128 / 3)


def flam(period: float = B128, gap: int = 5, n: int = 1200, seed: int = 0) -> np.ndarray:
    """Two hits `gap` frames apart (the second at 0.8) on every `period`: a flam on each beat."""
    return train(period, n, seed=seed) + np.roll(train(period, n, 0.024, seed=seed + 1, noise=0.0), gap)


def test_a_flam_on_each_beat_is_no_tatum():
    """The 5-frame lag between a flam's two hits peaks (r about 0.6), but nothing repeats every 5 frames: r at 10 and
    20 frames is about 0, so there is no harmonic support and no tatum. The shortest peak alone (as first built) read
    tau = 5, whose vote (20) is outside the beat's family: H2 would have dropped the right beat."""
    tau = settled(flam())
    assert not np.isfinite(tau).any(), np.nanmedian(tau)


def test_supported_known_answers():
    r = np.zeros(T.LAG_MAX + 1, np.float32)
    r[0] = 1.0
    r[[7, 15, 29]] = 0.5          # 2 x 7.3 = 14.6 -> lag 15 (14..16); 4 x 7.3 = 29.2 -> lag 29 (28..30)
    assert T.supported(r, 7.3)
    r[29] = 0.39
    assert not T.supported(r, 7.3)
    r[29], r[16] = 0.5, 0.5
    r[15] = 0.0
    assert T.supported(r, 7.3)     # within one lag of the rounded multiple
    r[16] = 0.0
    assert not T.supported(r, 7.3)


def test_swung_16ths_read_the_8th():
    # 60% swing: the 16th intervals become 1.2 and 0.8 sixteenths, so the 16th's lag holds no peak; the 8th's does
    assert_tau(train(B128 / 4, swing=0.6), B128 / 2)


@pytest.mark.parametrize("kind", ["white", "constant", "silence"])
def test_absent(kind):
    rng = np.random.default_rng(1)
    x = {"white": np.abs(rng.normal(0.001, 0.0003, 1500)), "constant": np.full(1500, 0.01),
         "silence": np.zeros(1500)}[kind]
    assert not np.isfinite(T.tatum_series(x)).any()


# --- tatumOk, the vote, the family, the filter ----------------------------------------------------------------------


TAU = B128 / 4


@pytest.mark.parametrize("mult,ok", [(4, True), (6, True), (5, False), (4.2, False), (4.1, True), (16, True),
                                      (2, True), (3, True), (8, True), (10, False)])
def test_tatum_ok(mult, ok):
    # 16 tatums is a bar at 128 BPM: reduced to 8. 6 sixteenths is 1.5 beats (passes); 10 is 2.5 beats (fails)
    assert T.tatum_ok(mult * TAU, TAU) is ok


def test_tatum_ok_null_when_absent():
    assert T.tatum_ok(29.0, float("nan")) is None and T.in_vote_family(29.0, float("nan")) is None


def test_reduce_period():
    assert T.reduce_period(160.0) == 80.0 and T.reduce_period(176.0) == 44.0
    assert T.reduce_period(81.0) == 40.5 and T.reduce_period(29.0) == 29.0 and T.reduce_period(264.0) == 66.0


@pytest.mark.parametrize("tau,want", [(7.3125, 29.25), (5.4, 21.6), (14.625, 29.25), (4.2, 33.6), (20.0, 20.0)])
def test_vote(tau, want):
    v = T.tatum_vote(tau)
    assert math.isclose(v, want, rel_tol=1e-12)
    beat = 4 * tau if tau < 10 else 2 * tau
    assert RR.same_family(v, beat) and not RR.same_family(v, 1.5 * beat)


@pytest.mark.parametrize("beats,ok", [(1, True), (2, True), (4, True), (0.5, True), (8, True), (1.5, False),
                                       (2.5, False), (3, False)])
def test_vote_family(beats, ok):
    assert T.in_vote_family(beats * B128, TAU) is ok


def test_family_edges_are_exact():
    # v = 25 (tau 6.25 doubled twice): 26 is exactly 4% above, in; 26.01 is out
    assert T.in_vote_family(26.0, 6.25) and not T.in_vote_family(26.01, 6.25)
    assert T.tatum_ok(26.0, 6.25)                     # 26 = 4 x 6.25 + 4%
    assert not T.tatum_ok(26.01, 6.25)


def test_filter_h1_keeps_1_5_and_drops_2_5():
    k, a = T.keep([B128, 1.5 * B128, 2.5 * B128], TAU, T.H1)
    assert a == "filter" and k == [True, True, False]


def test_filter_h2_drops_both():
    k, a = T.keep([B128, 1.5 * B128, 2.5 * B128], TAU, T.H2)
    assert a == "filter" and k == [True, False, False]


def test_filter_both():
    k, a = T.keep([2 * B128, 1.5 * B128, 2.5 * B128, 5 * TAU * 2], TAU, T.H1 | T.H2)
    assert a == "filter" and k == [True, False, False, False]


def test_filter_abstains_when_nothing_passes_or_tau_absent():
    assert T.keep([1.5 * B128, 2.5 * B128], TAU, T.H2) == ([True, True], "abstain")
    assert T.keep([1.5 * B128], float("nan"), T.H1) == ([True], "absent")
    assert T.keep([1.5 * B128], TAU, 0) == ([True], "off")


def test_triplet_tatum_h1_keeps_the_beat_h2_drops_it():
    tau3 = B128 / 3
    assert T.keep([B128, 1.5 * B128], tau3, T.H1)[0][0] is True
    k, a = T.keep([B128, 1.5 * B128], tau3, T.H2)    # the vote lands at 4/3 of the beat: the documented limit
    assert k[0] is False or a == "abstain"
    assert T.passes(B128, tau3, T.H2) is False


def test_agree_t():
    nan = float("nan")
    votes = [29.0, 44.0, None, 58.0, None]
    assert math.isclose(T.agreement_t(29.0, votes, nan), RR.agreement(29.0, votes))
    assert math.isclose(T.agreement_t(29.0, votes, TAU), 3 / 4)    # 29, 58 and the vote (29.3) of 4
    assert math.isnan(T.agreement_t(29.0, [None] * 5, nan))
    assert T.agreement_t(29.0, [None] * 5, TAU) == 1.0


def test_tatum_file_round_trips(tmp_path):
    p = tmp_path / "tau.txt"
    taus = np.array([np.nan, 7.3803, 14.7612], float)
    T.write_tatum_file(p, [10, 11, 12], taus)
    lines = p.read_text().split()
    assert lines[0] == "10,0"
    for ln, t in zip(lines[1:], taus[1:]):
        assert np.float32(float(ln.split(",")[1])) == np.float32(t)


# --- mutants: each must fail one of the tests above (plan 3.3) --------------------------------------------------------


def _fails(fn) -> bool:
    try:
        fn()
    except AssertionError:
        return True
    return False


def test_mutant_beat_range_search_fails_16ths(monkeypatch):
    monkeypatch.setattr(T, "TAU_MIN", 20)
    monkeypatch.setattr(T, "TAU_MAX", 80)
    monkeypatch.setattr(T, "LAG_MAX", 321)
    assert _fails(test_16ths_at_128)


def test_mutant_largest_peak_fails_174(monkeypatch):
    def largest(r, floor=T.R_FLOOR):
        if not np.isfinite(r[0]):
            return float("nan")
        best, lag = None, 0
        for L in range(T.TAU_MIN, T.TAU_MAX + 1):
            if r[L] > r[L - 1] and r[L] >= r[L + 1] and (best is None or r[L] > best):
                best, lag = r[L], L
        return float(T._parabola(r, lag)) if best is not None and best >= floor else float("nan")
    monkeypatch.setattr(T, "tatum_from_r", largest)
    assert _fails(test_16ths_at_174_read_the_16th_not_the_dotted_8th)


def test_mutant_no_multiple_refinement_fails_accuracy(monkeypatch):
    orig = T.tatum_from_r

    def first_only(r, floor=T.R_FLOOR):
        t = orig(r, floor)
        if not np.isfinite(t):
            return t
        for L in range(T.TAU_MIN, T.TAU_MAX + 1):
            if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] >= np.float32(floor):
                return float(T._parabola(r, L))
        return t
    monkeypatch.setattr(T, "tatum_from_r", first_only)
    assert _fails(test_16ths_at_174_read_the_16th_not_the_dotted_8th) and _fails(test_16ths_at_128)


def test_mutant_no_floor_fails_noise(monkeypatch):
    monkeypatch.setattr(T, "R_FLOOR", -1.0)
    monkeypatch.setattr(T, "H_FLOOR", -1.0)
    monkeypatch.setattr(T.tatum_from_r, "__defaults__", (-1.0,))
    monkeypatch.setattr(T.tatum_series, "__defaults__", (T.WINDOW, -1.0))
    assert _fails(lambda: test_absent("white"))


def test_mutant_look_ahead_fails_causality(monkeypatch):
    orig = T.tatum_series

    def ahead(x, window=T.WINDOW, floor=T.R_FLOOR):
        x = np.asarray(x)
        return orig(np.concatenate([x[window // 2:], np.zeros(window // 2)]), window, floor)
    monkeypatch.setattr(T, "tatum_series", ahead)
    assert _fails(test_causal)


def test_mutant_no_reduction_fails_the_bar(monkeypatch):
    monkeypatch.setattr(T, "reduce_period", lambda P: P)
    assert _fails(lambda: test_tatum_ok(16, True))


def test_mutant_no_tolerance_fails_4_1(monkeypatch):
    monkeypatch.setattr(T, "FAMILY_TOL", 0.0)
    assert _fails(lambda: test_tatum_ok(4.1, True))


def test_mutant_vote_not_doubled_fails_the_family(monkeypatch):
    monkeypatch.setattr(T, "tatum_vote", lambda tau: tau if tau > 0 else None)
    assert _fails(lambda: test_vote_family(2, True))


def test_mutant_h1_for_h2_fails(monkeypatch):
    monkeypatch.setattr(T, "in_vote_family", T.tatum_ok)
    assert _fails(test_filter_h2_drops_both)


def test_mutant_no_abstain_fails(monkeypatch):
    orig = T.keep

    def no_abstain(periods, tau, mode):
        if mode and tau > 0:
            return [T.passes(p, tau, mode) for p in periods], "filter"
        return orig(periods, tau, mode)
    monkeypatch.setattr(T, "keep", no_abstain)
    assert _fails(test_filter_abstains_when_nothing_passes_or_tau_absent)


def test_mutant_no_harmonic_support_fails_the_flam(monkeypatch):
    monkeypatch.setattr(T, "supported", lambda r, tau0, floor=None: True)
    assert _fails(test_a_flam_on_each_beat_is_no_tatum)
