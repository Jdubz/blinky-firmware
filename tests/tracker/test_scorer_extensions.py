"""L0 tests of the scorer extensions for pattern prediction (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 6,
"Extensions for pattern prediction"): T3 at horizons 1, 2 and 4 cycles, T3 at +-30 ms beside +-50 ms, and the Brier
slot score. Synthetic tracker output with known answers. Each expected value is derived here from how the case is
built (where each prediction lands against each kick), never read back from the scorer.

No number from an extension is used before these pass (plan 4.0's rule).
"""

import numpy as np
import pytest

import confidence_study as C
import repetition as REP
from test_confidence_study import BEAT, col, kicks_every_beat, score, tracker

DUR = 60.0
STARTS = list(np.arange(C.WARMUP_S, DUR - C.WIN_S - 4.0, C.HOP_S))   # windows clear of both ends at every horizon


def window_mean(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    assert len(a) > 10
    return float(a.mean())


# --- horizons -----------------------------------------------------------------------------------------------------


def test_perfect_tracker_scores_one_at_every_horizon():
    """Through score_windows: a tracker on the beat with a peak on each beat predicts every kick at every horizon."""
    wins, _, _ = score(*tracker(lambda t: t / BEAT), kicks_every_beat())
    for h in C.HORIZONS:
        assert col(wins, f"T3_h{h}").min() == pytest.approx(1.0), h
    assert col(wins, "T3_30").min() == pytest.approx(1.0)


TWO_BAR = ([0, 8, 10], [0, 3, 8])     # A11's kicks: bar 2 moves the kick on step 10 to step 3
BAR = 2.0                             # 120 BPM: a half bar is 1 s, so every 4 s window holds whole half bars


def two_bar_case():
    kicks, cyc = [], []
    nbars = int(DUR / BAR)
    steps = [np.asarray(TWO_BAR[b % 2]) for b in range(nbars)]
    for b in range(nbars):
        kicks += list(b * BAR + steps[b] / 16 * BAR)
    for b in range(1, nbars):         # each wrap predicts its cycle as a copy of the last bar
        cyc.append((b * BAR, BAR, b * BAR + steps[b - 1] / 16 * BAR))
    return np.asarray(kicks), cyc


def test_two_bar_pattern_copied_from_the_last_bar():
    """Bar n predicted as a copy of bar n - 1 on a bar cycle. Horizon 1 predicts an A bar from a B bar and the reverse.
    Derivation: step 0 matches in every first half bar and step 8 in every second half; the moved kick gives one false
    prediction and one missed kick per bar, in different halves (A bar: the prediction 3 in the first half, the missed
    10 in the second; B bar: the missed 3 in the first, the prediction 10 in the second). So every half bar has one
    match and one unmatched (F = 2 x 1 / (2 x 1 + 1) = 2/3), and every window, made of whole half bars, scores 2/3.
    Horizons 2 and 4 predict a bar of the same parity as the copied one: 1."""
    kicks, cyc = two_bar_case()
    out = C.t3_horizons(cyc, kicks, STARTS)
    assert window_mean(out[1]) == pytest.approx(2 / 3, abs=1e-9)
    assert min(x for x in out[1] if np.isfinite(x)) == pytest.approx(2 / 3, abs=1e-9)
    assert window_mean(out[2]) == pytest.approx(1.0)
    assert window_mean(out[4]) == pytest.approx(1.0)


CYCLE = 1.0          # two beats at 120 BPM, a kick on each beat
LONG = 1.04          # the tracker's period: 4% long; its wraps are on the true cycle starts


def long_period_case():
    kicks = np.arange(0.0, DUR, CYCLE / 2)
    cyc = [(k, LONG, k + np.array([0.0, 0.5]) * LONG) for k in np.arange(0.0, DUR, CYCLE)]
    return kicks, cyc


def expected_long_period(h):
    """Each wrap predicts its two beats at phase p = 0 and 0.5 of a 4% long period, extrapolated h - 1 periods: the
    prediction lands ((h - 1) + p) x 0.04 x CYCLE after its kick. It matches when that is within 50 ms (the next kick is
    0.5 s away, so nothing else can match). Per cycle m matched of 2 kicks and 2 predictions: F = 2m / (2m + 2(2 - m))
    = m / 2, the same in every window (the cycles tile the windows)."""
    m = sum(((h - 1) + p) * (LONG - CYCLE) <= C.DRUM_TOL_SEC + 1e-12 for p in (0.0, 0.5))
    return m / 2


def test_period_four_percent_long_falls_with_the_horizon():
    kicks, cyc = long_period_case()
    out = C.t3_horizons(cyc, kicks, STARTS)
    exp = {h: expected_long_period(h) for h in C.HORIZONS}
    assert exp == {1: 1.0, 2: 0.5, 4: 0.0}          # the derivation itself: 0/20 ms, 40/60 ms, 120/140 ms late
    for h in C.HORIZONS:
        assert window_mean(out[h]) == pytest.approx(exp[h], abs=1e-9), h


def test_period_four_percent_long_through_score_windows():
    """The same drift through score_windows (harness-style rows: the phase on the beat, the period 4% long, one peak at
    the cycle start, cycles one beat): the start's prediction drifts 20 ms per horizon step: h 1 and 2 within 50 ms,
    h 4 60 ms off (derived as above with p = 0 and CYCLE = one beat)."""
    rows, pats = tracker(lambda t: t / BEAT, period_f=1.04 * BEAT * C.FPS_SPECTRAL)
    wins, _, _ = score(rows, pats, kicks_every_beat())
    assert col(wins, "T3_h1").mean() == pytest.approx(1.0, abs=0.02)
    assert col(wins, "T3_h2").mean() == pytest.approx(1.0, abs=0.02)
    assert col(wins, "T3_h4").mean() == pytest.approx(0.0, abs=0.02)


def horizon_lookahead(cycles, h):
    """Mutant: the cycle h ahead placed from the wrap of cycle k + h - 1 (a later wrap), not extrapolated from this
    one. Later wraps undo the drift."""
    if not cycles:
        return np.zeros(0), (0.0, 0.0)
    out = []
    for k, c in enumerate(cycles[: len(cycles) - (h - 1)]):
        later = cycles[k + h - 1]
        out.append(later[0] + (np.asarray(c[2], float) - c[0]))
    return np.sort(np.concatenate(out)), (cycles[h - 1][0], cycles[-1][0] + cycles[-1][1])


def test_mutant_lookahead_horizon_fails(monkeypatch):
    monkeypatch.setattr(C, "horizon_predictions", horizon_lookahead)
    kicks, cyc = long_period_case()
    out = C.t3_horizons(cyc, kicks, STARTS)
    assert window_mean(out[2]) != pytest.approx(expected_long_period(2), abs=0.05)


@pytest.mark.parametrize("latency, want", [(0.030, 1.0), (0.060, 0.0)])
def test_horizons_are_scored_at_the_known_lag(latency, want):
    """A constant latency on a perfect tracker: every horizon is scored at T3's offset (the known lag), so 30 ms scores
    1 at every horizon and 60 ms (beyond +-50 ms) 0. Until 2026-12-05 the offset was searched at horizon 1 and kept at
    every horizon, which absorbed the 60 ms."""
    kicks, cyc = long_period_case()
    cyc = [(s + latency, CYCLE, s + latency + np.array([0.0, 0.5])) for s, _, _ in cyc]
    out = C.t3_horizons(cyc, kicks, STARTS)
    assert set(out) == set(C.HORIZONS)                  # no "offset" entry: nothing is searched
    for h in C.HORIZONS:
        assert window_mean(out[h]) == pytest.approx(want), h


def test_horizon_rejects_zero():
    with pytest.raises(ValueError):
        C.horizon_predictions([(0.0, 1.0, np.zeros(1))], 0)


# --- T3 at +-30 ms ------------------------------------------------------------------------------------------------


def test_constant_40ms_shift_passes_at_50_and_fails_at_30():
    """Through score_windows, at the known lag: every prediction 40 ms late."""
    wins, _, _ = score(*tracker(lambda t: (t - 0.040) / BEAT), kicks_every_beat())
    assert col(wins, "T3").min() == pytest.approx(1.0)
    assert col(wins, "T3_30").max() == pytest.approx(0.0)


def jitter_case():
    """Kicks every beat, each predicted with an error from a stratified uniform grid over +-40 ms (80 values spaced
    1 ms, shuffled): exactly 3/4 of them (|e| <= 30 ms: 60 of 80) within 30 ms, all within 50."""
    kicks = np.arange(0.0, 400.0, BEAT)
    grid = np.arange(-39.5, 40.0, 1.0) / 1000.0
    assert len(grid) == 80 and (np.abs(grid) <= 0.030).sum() == 60
    err = np.random.default_rng(3).permutation(np.resize(grid, len(kicks)))
    return kicks, kicks + err, (0.0, 400.0), list(np.arange(10.0, 390.0, 1.0))


def test_jitter_40ms_scores_one_at_50_and_three_quarters_at_30():
    kicks, pred, span, starts = jitter_case()
    t50, _ = C.t3_windows(pred, span, kicks, starts, offset=0.0)
    t30 = C.t3_tight(pred, span, kicks, starts, 0.0)
    assert window_mean(t50) == pytest.approx(1.0)
    assert window_mean(t30) == pytest.approx(0.75, abs=0.03)


def test_mutant_tight_tolerance_at_50ms_fails(monkeypatch):
    monkeypatch.setattr(C, "TOL_TIGHT", C.DRUM_TOL_SEC)
    kicks, pred, span, starts = jitter_case()
    assert window_mean(C.t3_tight(pred, span, kicks, starts, 0.0)) != pytest.approx(0.75, abs=0.03)


# --- Brier --------------------------------------------------------------------------------------------------------

NB = 8
NCYC = 40


def bins_case(hit_bins_of):
    """Cycles of 1 s with NB bins; hits at the start of each listed bin (hit_bins_of(k) for cycle k). Returns (cycles,
    hits, y) with y[k] the 0/1 truth per bin as built."""
    cyc = [(float(k), 1.0) for k in range(NCYC)]
    hits, y = [], []
    for k in range(NCYC):
        yk = np.zeros(NB)
        for b in hit_bins_of(k):
            hits.append(k + b / NB)
            yk[b] = 1.0
        y.append(yk)
    return cyc, np.asarray(hits), y


def pattern_case():
    return bins_case(lambda k: [0, 4] + ([6] if k % 4 != 3 else []))   # bin 6 hit 3 cycles in 4


def test_brier_certain_and_correct_is_zero():
    cyc, hits, y = pattern_case()
    assert C.brier(y, cyc, hits)["brier"] == pytest.approx(0.0)


def test_brier_base_rate_and_half():
    cyc, hits, y = pattern_case()
    r = float(np.concatenate(y).mean())          # (2 x 40 + 30) / 320
    assert r == pytest.approx((2 * NCYC + 30) / (NB * NCYC))
    out = C.brier([np.full(NB, r) for _ in cyc], cyc, hits)
    assert out["brier"] == pytest.approx(r * (1 - r))
    assert out["base"] == pytest.approx(r * (1 - r))
    assert out["bins"] == NB * NCYC
    assert C.brier([np.full(NB, 0.5) for _ in cyc], cyc, hits)["brier"] == pytest.approx(0.25)


def test_brier_confident_and_wrong_is_one():
    cyc, hits, y = pattern_case()
    assert C.brier([1.0 - v for v in y], cyc, hits)["brier"] == pytest.approx(1.0)


def test_brier_rewards_a_calibrated_maybe():
    """Bin 6 hit 3 cycles in 4: on that bin p = 0.75 scores (3 x 0.25^2 + 0.75^2) / 4 = 0.1875, better than p = 1
    (1/4 x 1 = 0.25). The other bins are predicted exactly, so the whole-cycle score is the bin's divided by NB."""
    cyc, hits, y = pattern_case()

    def with_bin6(p6):
        out = []
        for _ in cyc:
            p = np.zeros(NB)
            p[[0, 4]] = 1.0
            p[6] = p6
            out.append(p)
        return C.brier(out, cyc, hits)["brier"] * NB

    assert with_bin6(0.75) == pytest.approx(0.1875)
    assert with_bin6(1.0) == pytest.approx(0.25)
    assert with_bin6(0.75) < with_bin6(1.0)


def test_brier_bins_follow_s3s_assignment():
    """A hit 10 ms before a cycle start belongs to that cycle's bin 0 (repetition.cycle_hits collects from half a bin
    before the start), so a certain predictor of bin 0 still scores 0."""
    cyc = [(float(k), 1.0) for k in range(NCYC)]
    hits = np.array([k - 0.010 for k in range(1, NCYC)] + [0.0])
    p = [np.eye(NB)[0] for _ in cyc]
    assert C.brier(p, cyc, np.sort(hits))["brier"] == pytest.approx(0.0)


def test_mutant_brier_bins_offset_by_one_fails(monkeypatch):
    orig = REP.cycle_hits
    monkeypatch.setattr(REP, "cycle_hits", lambda *a, **k: np.roll(orig(*a, **k), 1))
    cyc, hits, y = pattern_case()
    assert C.brier(y, cyc, hits)["brier"] > 0.05
