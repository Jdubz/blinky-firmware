"""L0 scorer validation for confidence_study.py (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 4.0).

Synthetic tracker output (harness-style rows and pattern dumps) with known truth: each case states the
score the scorer must give. Run before believing any number the study reports.
"""

import math

import numpy as np
import pytest

import confidence_study as C

BEAT = 0.5          # 120 BPM
DUR = 60.0
FPS = 60.0
PERIOD_F = BEAT * C.FPS_SPECTRAL  # tracker cycle = one beat


def kicks_every_beat():
    return np.arange(0.0, DUR, BEAT)


def tracker(phase_fn, period_f=PERIOD_F, peak_bin=0, lag=0.0):
    """Rows at FPS on the harness clock (= label clock + lag) and a pattern dump at each phase wrap."""
    t = np.arange(0.0, DUR + lag, 1.0 / FPS)
    names = ["t_ms", "phase", "period_f", "onset", "rhythm", "periodicity", "slot"] + C.ROW_SIGNALS
    rows = np.zeros(len(t), dtype=[(n, float) for n in dict.fromkeys(names)])
    rows["t_ms"] = t * 1000.0
    rows["phase"] = np.mod(phase_fn(t - lag), 1.0)
    rows["period_f"] = period_f
    rows["slot"] = -1
    n = max(3, int(round(period_f)))
    pat = np.zeros(n)
    pat[peak_bin % n] = 1.0
    pats = [(t[i], period_f, pat) for i in range(1, len(t)) if rows["phase"][i] < rows["phase"][i - 1] - 0.5]
    return rows, pats


def score(rows, pats, kicks, lag=0.0, search=True, det=None):
    det = kicks if det is None else det
    return C.score_windows(rows, pats, kicks, np.zeros(0), det, lag, BEAT, DUR, search_offset=search)


def col(wins, k):
    v = np.array([w[k] for w in wins], float)
    return v[~np.isnan(v)]


def expected_null(n_kicks=8, draws=4000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.mean([C.lock(rng.random(n_kicks)) for _ in range(draws)]))


def test_perfect_tracker():
    k = kicks_every_beat()
    wins, off, ncyc = score(*tracker(lambda t: t / BEAT), k)
    assert ncyc > 100
    assert col(wins, "T1").min() == 1.0
    assert col(wins, "T3").min() == pytest.approx(1.0)
    assert abs(off) <= 0.004
    # T2's ceiling is 1 minus the random null (~0.4 for 8 kicks), not 1.
    t2 = col(wins, "T2").mean()
    assert t2 == pytest.approx(1.0 - expected_null(8), abs=0.06)
    assert 0.45 < t2 < 0.7


def test_constant_half_beat_offset_is_invisible_to_T2_and_fails_T3():
    k = kicks_every_beat()
    w0, _, _ = score(*tracker(lambda t: t / BEAT), k)
    w1, _, _ = score(*tracker(lambda t: t / BEAT + 0.5), k, search=False)
    assert abs(col(w1, "T2").mean() - col(w0, "T2").mean()) < 0.06  # T2 = stability, blind to the offset
    assert col(w1, "T3").max() == pytest.approx(0.0)


@pytest.mark.parametrize("shift", [0.040, 0.080, -0.060])
def test_offset_search_recovers_a_constant_shift(shift):
    k = kicks_every_beat()
    rows, pats = tracker(lambda t: (t - shift) / BEAT)  # predicted kicks land `shift` after the true ones
    wins, off, _ = score(rows, pats, k)
    assert off == pytest.approx(shift, abs=0.004)
    assert col(wins, "T3").mean() == pytest.approx(1.0)


def test_shift_beyond_tolerance_fails_without_search():
    k = kicks_every_beat()
    wins, _, _ = score(*tracker(lambda t: (t - 0.080) / BEAT), k, search=False)
    assert col(wins, "T3").max() == pytest.approx(0.0)


def test_wrong_period_fails_T1_and_T3():
    k = kicks_every_beat()
    wins, _, _ = score(*tracker(lambda t: t / (1.5 * BEAT), period_f=1.5 * PERIOD_F), k)
    assert col(wins, "T1").max() == 0.0
    assert col(wins, "T3").mean() < 0.5


@pytest.mark.parametrize("m", [0.5, 2.0, 4.0])
def test_period_multiples_count_as_right(m):
    k = kicks_every_beat()
    wins, _, _ = score(*tracker(lambda t: t / (m * BEAT), period_f=m * PERIOD_F), k)
    assert col(wins, "T1").min() == 1.0


def test_random_phase_has_no_T2():
    k = kicks_every_beat()
    means = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        wins, _, _ = score(*tracker(lambda t: rng.random(len(t))), k)
        means.append(col(wins, "T2").mean())
    assert abs(np.mean(means)) < 0.03


def test_drifting_phase_has_no_T2():
    k = kicks_every_beat()
    wins, _, _ = score(*tracker(lambda t: t / BEAT + t / C.WIN_S), k)  # one full slip per window
    assert col(wins, "T2").mean() < 0.15


def test_lag_moves_rows_detections_and_cycles_together():
    k = kicks_every_beat()
    lag = 0.030
    rows, pats = tracker(lambda t: t / BEAT, lag=lag)
    wins, off, _ = score(rows, pats, k, lag=lag)
    assert abs(off) <= 0.004
    assert col(wins, "T3").mean() == pytest.approx(1.0)
    assert col(wins, "T1").min() == 1.0


def test_mutation_missing_lag_is_caught():
    """A scorer that forgot the lag would see the 80 ms as a phase error: the test is sensitive to it."""
    k = kicks_every_beat()
    rows, pats = tracker(lambda t: t / BEAT, lag=0.080)
    good, _, _ = score(rows, pats, k, lag=0.080, search=False)
    bad, _, _ = score(rows, pats, k, lag=0.0, search=False)
    assert col(good, "T3").mean() == pytest.approx(1.0)
    assert col(bad, "T3").max() == pytest.approx(0.0)


def test_mutation_pattern_bin_shift_shows_in_the_offset():
    """A one-bin (16 ms) pattern indexing error hides inside the +-50 ms match, but not in the offset."""
    k = kicks_every_beat()
    _, off, _ = score(*tracker(lambda t: t / BEAT, peak_bin=1), k)
    assert off == pytest.approx(1 / C.FPS_SPECTRAL, abs=0.004)


def test_detection_precision_and_kick_recall():
    k = kicks_every_beat()
    det = np.sort(np.concatenate([k[::2], k[::2] + 0.25]))  # half the kicks, plus one false hit each
    wins, _, _ = score(*tracker(lambda t: t / BEAT), k, det=det)
    assert col(wins, "T4_precision").mean() == pytest.approx(0.5, abs=0.02)
    assert col(wins, "T4_kick_recall").mean() == pytest.approx(0.5, abs=0.02)


# --- statistics -------------------------------------------------------------------------------------


def brute_auroc(s, y):
    pos, neg = s[y], s[~y]
    return (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))


def test_auroc_hand_cases():
    s = np.array([1.0, 2.0, 3.0, 4.0])
    assert C.auroc(s, np.array([0, 0, 1, 1], bool)) == 1.0
    assert C.auroc(s, np.array([1, 1, 0, 0], bool)) == 0.0
    assert C.auroc(np.ones(4), np.array([0, 1, 0, 1], bool)) == 0.5
    assert math.isnan(C.auroc(s, np.ones(4, bool)))


def test_auroc_matches_brute_force():
    rng = np.random.default_rng(7)
    for _ in range(1000):
        n = int(rng.integers(4, 40))
        s = np.round(rng.normal(size=n), 1)  # ties included
        y = rng.random(n) < 0.5
        if y.all() or (~y).all():
            continue
        assert C.auroc(s, y) == pytest.approx(brute_auroc(s, y), abs=1e-12)


def test_spearman():
    a = np.arange(20.0)
    assert C.spearman(a, a ** 3) == pytest.approx(1.0)
    assert C.spearman(a, -a) == pytest.approx(-1.0)
    assert math.isnan(C.spearman(a[:3], a[:3]))


def test_low_quartile_ratio_hand_case():
    s = np.arange(8.0)
    ok = np.array([0, 0, 1, 1, 1, 1, 1, 0], bool)  # bottom quartile (2 windows) all fail; 1 of 6 above
    assert C.low_quartile_ratio(s, ok) == pytest.approx(1.0 / (1.0 / 6.0))
