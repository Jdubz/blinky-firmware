"""L0 for the bar null (2026-12-21; docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26): the pattern lock's chance level with
every prediction rotated by a whole number of 16ths within its own music bar (C.bar_cycles), whatever cycle it was
made on. Every expected value is derived here from how the case is built.

Why (the scorer review of 2026-12-21): the per-cycle rot-16ths rotates each tracker cycle's predictions within that
cycle, so it keeps each cycle's prediction count. Its expected matches are E[M0] = sum_c A_c P_c / n_c (A_c, P_c the
anchors and predictions in cycle c, n_c its 16ths). On a beat-long cycle (n = 4) the count in each beat carries where
in the bar the hits are, and that knowledge is scored as chance, even when two predictors are scored on the same
cycles. Under the bar null E[M0] = sum_b A_b P_b / 16 over the music's bars: the same for every predictor that puts
the same number of predictions in each bar, on any cycle.

Fixture: 120 BPM (16th 125 ms, beat 0.5 s, bar 2 s), 64 bars, lag 0, T3's windows. Anchors on 16ths 0, 2, 4, 8, 12
of every bar (5 a bar). X predicts 0, 4, 8, 12 (the beats); Y predicts 0, 2, 4, 8 (the bar's own pattern, missing the
last beat). Each matches 4 of 5 anchors with 4 predictions: F = 2 x 4 / (5 + 4) = 8 / 9 in every window.
- Bar null: E[M0] = 5 x 4 / 16 a bar for both, F0 = 2 x 1.25 / 9 = 0.2778, PL = 0.6111 for both.
- Per-cycle null on beat cycles (4 16ths): the beats hold anchors (2, 1, 1, 1). X predicts (1, 1, 1, 1):
  E[M0] = (2 + 1 + 1 + 1) / 4 = 1.25 a bar, PL 0.6111. Y predicts (2, 1, 1, 0): E[M0] = (4 + 1 + 1 + 0) / 4 = 1.5,
  F0 = 3 / 9, PL 0.5556. The same hits, 0.056 apart: the bias.
The draws enumerate all 16 (bar null) or 4 (per-cycle null) common shifts, so F0 is the exact expectation (every bar
is the same, and over the track's windows F is linear in the matches: each event sits in the same number of windows
wherever its bar's rotation puts it, but for the last few seconds, hence the tolerance).
"""

from __future__ import annotations

import numpy as np
import pytest

import confidence_study as C

STEP, BEAT, BAR, NBARS = 0.125, 0.5, 2.0, 64
DUR = NBARS * BAR
STARTS = C.span_window_starts(DUR)
ANCH = [0, 2, 4, 8, 12]
X, Y = [0, 4, 8, 12], [0, 2, 4, 8]
TOL = 0.005


def anchors_t() -> np.ndarray:
    return np.asarray([b * BAR + s * STEP for b in range(NBARS) for s in ANCH], float)


def cycles_of(bins16, beats: int) -> list:
    """The bar's predicted 16ths made on tracker cycles of `beats` beats: (start, period, times, nb) per cycle."""
    per = beats * BEAT
    n16 = 4 * beats
    out = []
    for b in range(NBARS):
        for j in range(4 // beats):
            s = b * BAR + j * per
            t = [s + (k - j * n16) * STEP for k in bins16 if j * n16 <= k < (j + 1) * n16]
            out.append((s, per, np.asarray(t, float), n16))
    return out


def common_shifts(cyc: list, n: int) -> list:
    return [[k * STEP] * len(cyc) for k in range(n)]


def pl_bar(cyc: list) -> float:
    bars = C.bar_cycles(cyc, 1, 0.0, BEAT)
    r = C.pattern_lock(cyc, anchors_t(), [], STARTS, DUR, 1, common_shifts(bars, 16), null_cycles=bars)
    return r["micro"]["f"]["PL"]


def pl_cycle(cyc: list) -> float:
    n = cyc[0][3]
    r = C.pattern_lock(cyc, anchors_t(), [], STARTS, DUR, 1, common_shifts(cyc, n))
    return r["micro"]["f"]["PL"]


EXPECTED_BAR = 8 / 9 - 2 * (5 * 4 / 16) / 9


def test_bar_cycles_regroups_every_prediction_into_its_bar():
    cyc = cycles_of(Y, 1)
    bars = C.bar_cycles(cyc, 1, 0.0, BEAT)
    pred, _ = C.horizon_predictions(cyc, 1)
    assert len(bars) == NBARS
    assert all(b[1] == BAR and b[3] == 16 and b[0] == pytest.approx(i * BAR) for i, b in enumerate(bars))
    assert np.array_equal(np.sort(np.concatenate([b[2] for b in bars])), pred)
    assert all(np.all((b[2] >= b[0]) & (b[2] < b[0] + b[1])) for b in bars)


def test_bar_cycles_follow_the_grids_origin_and_the_horizon():
    cyc = cycles_of(Y, 4)
    bars = C.bar_cycles(cyc, 1, 0.5, BEAT)               # bars start a beat late: the span's first bar starts at -1.5
    assert bars[0][0] == pytest.approx(-1.5) and len(bars) == NBARS + 1
    two = C.bar_cycles(cyc, 2, 0.0, BEAT)                # h = 2: every prediction a cycle (here a bar) later
    assert two[0][0] == pytest.approx(BAR) and len(two[0][2]) == len(Y)
    with pytest.raises(ValueError):
        C.bar_cycles(cyc, 1, 0.0, 0.0)


def check_beat_and_bar_aware_score_alike(pl) -> None:
    """X and Y have the same hits, on the same beat-long cycles: the chance level must not tell them apart."""
    px, py = pl(cycles_of(X, 1)), pl(cycles_of(Y, 1))
    assert px == pytest.approx(EXPECTED_BAR, abs=TOL), px
    assert py == pytest.approx(EXPECTED_BAR, abs=TOL), py


def check_cycle_length_doesnt_move_the_score(pl) -> None:
    """Y's predictions made on 1-, 2- and 4-beat cycles: the same times, so the same PL."""
    v = [pl(cycles_of(Y, n)) for n in (1, 2, 4)]
    assert max(v) - min(v) <= TOL, v


def test_bar_null_scores_beat_and_bar_aware_predictions_alike():
    check_beat_and_bar_aware_score_alike(pl_bar)


def test_bar_null_doesnt_depend_on_the_cycle_length():
    check_cycle_length_doesnt_move_the_score(pl_bar)


def test_the_per_cycle_null_has_the_derived_bias():
    """The derivation in the docstring, on the scorer: on beat cycles X 0.6111 and Y 0.5556; on bar cycles both
    0.6111 (a bar cycle is a bar)."""
    assert pl_cycle(cycles_of(X, 1)) == pytest.approx(EXPECTED_BAR, abs=TOL)
    assert pl_cycle(cycles_of(Y, 1)) == pytest.approx(8 / 9 - 3 / 9, abs=TOL)
    assert pl_cycle(cycles_of(Y, 4)) == pytest.approx(EXPECTED_BAR, abs=TOL)


def test_the_real_score_is_the_same_under_either_null():
    cyc = cycles_of(Y, 1)
    bars = C.bar_cycles(cyc, 1, 0.0, BEAT)
    a = C.pattern_lock(cyc, anchors_t(), [], STARTS, DUR, 1, common_shifts(bars, 16), null_cycles=bars)
    b = C.pattern_lock(cyc, anchors_t(), [], STARTS, DUR, 1, common_shifts(cyc, 4))
    assert a["micro"]["f"]["F"] == b["micro"]["f"]["F"] == pytest.approx(8 / 9, abs=1e-12)


# --- must-fail mutant: the per-cycle null, as it decided until 2026-12-21 -----------------------------------------


def passes(check) -> bool:
    try:
        check()
    except AssertionError:
        return False
    return True


def test_mutant_the_per_cycle_null_fails_both_checks():
    assert not passes(lambda: check_beat_and_bar_aware_score_alike(pl_cycle))
    assert not passes(lambda: check_cycle_length_doesnt_move_the_score(pl_cycle))
