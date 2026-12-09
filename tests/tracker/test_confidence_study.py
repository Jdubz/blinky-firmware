"""L0 scorer validation for confidence_study.py (docs/COUPLED_RHYTHM_PLAN_2026_12.md section 4.0).

Synthetic tracker output (harness-style rows and the tracker's cycle reports) with known truth: each case states the
score the scorer must give. Run before believing any number the study reports.

2026-12-06 (plan 10 item 7): T3's cycles are the tracker's reports (confidence_study.tracker_cycles), no longer the
pattern dump's wraps, so `tracker()` builds those (TrackerCycle: frame, back, period, pattern) where it built a dump at
each wrap of the rows' phase. On the steady phases used here both give the same cycle starts, so every expectation is
unchanged; test_t3_cycles.py covers where they differ.

2026-12-05 (owner): T3 is scored at the known lag with no offset search (confidence_study.T3_OFFSET_S); the search is a
cross-check only (offset_check), returned by score_windows in place of the offset it used to set. The cases that read
the offset read the search's answer (`search_s`) and that T3 was scored at 0 (`lag_s`); the shifts it used to absorb
now cost T3 what the shift costs at +-50 ms. test_t3_known_lag.py has the planted false peak and its mutants.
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


def reports_at_wraps(phase_fn, period_f, pattern, dur, lag=0.0) -> list:
    """The tracker's cycle reports (C.TrackerCycle) for a tracker whose phase is phase_fn(label time): at each spectral
    frame f (harness time f / 62.5 = label time + lag) whose phase fell by more than half a cycle since the frame
    before, back = phase x period frames (the accent crossed since), each predicting `pattern`. For a phase advancing at
    1 / period per frame this is the crossing exactly: what AudioTracker::signalsCycle reports."""
    f = np.arange(1, int((dur + lag) * C.FPS_SPECTRAL) + 1)
    ph = np.mod(phase_fn(f / C.FPS_SPECTRAL - lag), 1.0)
    return [C.TrackerCycle(int(f[i]), float(ph[i] * period_f), float(period_f), pattern)
            for i in range(1, len(f)) if ph[i] < ph[i - 1] - 0.5]


def tracker(phase_fn, period_f=PERIOD_F, peak_bin=0, lag=0.0):
    """Rows at FPS on the harness clock (= label clock + lag) and the tracker's cycle reports (reports_at_wraps).
    Until 2026-12-06 the second value was a pattern dump at each wrap of the rows' phase (T3's old cycle source)."""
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
    return rows, reports_at_wraps(phase_fn, period_f, pat, DUR, lag)


def score(rows, pats, kicks, lag=0.0, det=None):
    det = kicks if det is None else det
    return C.score_windows(rows, pats, kicks, np.zeros(0), det, lag, BEAT, DUR)


def col(wins, k):
    v = np.array([w[k] for w in wins], float)
    return v[~np.isnan(v)]


def expected_null(n_kicks=8, draws=4000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.mean([C.lock(rng.random(n_kicks)) for _ in range(draws)]))


def test_perfect_tracker():
    k = kicks_every_beat()
    wins, chk, ncyc = score(*tracker(lambda t: t / BEAT), k)
    assert ncyc > 100
    assert col(wins, "T1").min() == 1.0
    assert col(wins, "T3").min() == pytest.approx(1.0)
    assert chk.lag_s == 0.0 and abs(chk.search_s) <= 0.004 and not chk.disagrees
    # T2's ceiling is 1 minus the random null (~0.4 for 8 kicks), not 1.
    t2 = col(wins, "T2").mean()
    assert t2 == pytest.approx(1.0 - expected_null(8), abs=0.06)
    assert 0.45 < t2 < 0.7


def test_constant_half_beat_offset_is_invisible_to_T2_and_fails_T3():
    k = kicks_every_beat()
    w0, _, _ = score(*tracker(lambda t: t / BEAT), k)
    w1, _, _ = score(*tracker(lambda t: t / BEAT + 0.5), k)
    assert abs(col(w1, "T2").mean() - col(w0, "T2").mean()) < 0.06  # T2 = stability, blind to the offset
    assert col(w1, "T3").max() == pytest.approx(0.0)


@pytest.mark.parametrize("shift", [0.040, 0.080, -0.060])
def test_offset_search_reports_a_constant_shift_and_t3_keeps_the_known_lag(shift):
    """Predicted kicks `shift` after the true ones: the search (the cross-check) finds the shift and flags it (over
    harness_lag.DISAGREE_S); T3 is scored at the known lag, so it is 1 inside +-50 ms and 0 beyond. Until 2026-12-05 the
    search absorbed the shift and T3 was 1 for all three."""
    k = kicks_every_beat()
    rows, pats = tracker(lambda t: (t - shift) / BEAT)  # predicted kicks land `shift` after the true ones
    wins, chk, _ = score(rows, pats, k)
    assert chk.search_s == pytest.approx(shift, abs=0.004) and chk.disagrees
    assert chk.lag_s == 0.0
    assert col(wins, "T3").mean() == pytest.approx(1.0 if abs(shift) < C.DRUM_TOL_SEC else 0.0)


def test_shift_beyond_tolerance_fails():
    k = kicks_every_beat()
    wins, _, _ = score(*tracker(lambda t: (t - 0.080) / BEAT), k)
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


def null_t2(n_kicks=8, draws=4000, seed=11):
    """T2 per window for random phases, computed independently: lock of n random phases minus the mean lock of
    NULL_DRAWS other random draws."""
    rng = np.random.default_rng(seed)
    return np.array([C.lock(rng.random(n_kicks)) - np.mean([C.lock(rng.random(n_kicks)) for _ in range(C.NULL_DRAWS)])
                     for _ in range(draws)])


def random_phase_t2(score_windows=None, seeds=20):
    """Per-seed mean T2 and every window's T2, for a tracker whose phase is random at every row."""
    sw = score_windows or C.score_windows
    k = kicks_every_beat()
    means, every = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        rows, pats = tracker(lambda t: rng.random(len(t)))
        v = col(sw(rows, pats, k, np.zeros(0), k, 0.0, BEAT, DUR)[0], "T2")
        means.append(v.mean())
        every.extend(v)
    return np.array(means), np.array(every)


def check_random_phase(means, every):
    """No phase information: T2's mean over 20 seeds is 0, and its spread is the null's. Windows overlap (4 s, hop
    1 s), so one seed's mean has a standard deviation of about 0.03-0.04 and single seeds reach +-0.07: the bar is on
    the mean over seeds (+-0.03, over 4 standard errors) and on the spread, per window against the independent null
    (8 kicks in each 4 s window at 120 BPM) and across seeds."""
    nul = null_t2()
    assert abs(means.mean()) <= 0.03, means
    assert 0.01 < means.std() <= 0.05, means                      # seeds do differ, and not by more than the overlap allows
    assert every.std() == pytest.approx(nul.std(), rel=0.2), (every.std(), nul.std())
    for q in (5, 50, 95):
        assert np.percentile(every, q) == pytest.approx(np.percentile(nul, q), abs=0.05), q


def test_random_phase_has_no_T2():
    check_random_phase(*random_phase_t2())


def test_drifting_phase_has_no_T2():
    k = kicks_every_beat()
    wins, _, _ = score(*tracker(lambda t: t / BEAT + t / C.WIN_S), k)  # one full slip per window
    assert col(wins, "T2").mean() < 0.15


def test_lag_moves_rows_detections_and_cycles_together():
    k = kicks_every_beat()
    lag = 0.030
    rows, pats = tracker(lambda t: t / BEAT, lag=lag)
    wins, chk, _ = score(rows, pats, k, lag=lag)
    assert abs(chk.search_s) <= 0.004
    assert col(wins, "T3").mean() == pytest.approx(1.0)
    assert col(wins, "T1").min() == 1.0


def test_mutation_missing_lag_is_caught():
    """A scorer that forgot the lag would see the 80 ms as a phase error: the test is sensitive to it."""
    k = kicks_every_beat()
    rows, pats = tracker(lambda t: t / BEAT, lag=0.080)
    good, _, _ = score(rows, pats, k, lag=0.080)
    bad, _, _ = score(rows, pats, k, lag=0.0)
    assert col(good, "T3").mean() == pytest.approx(1.0)
    assert col(bad, "T3").max() == pytest.approx(0.0)


def test_mutation_pattern_bin_shift_shows_in_the_offset():
    """A one-bin (16 ms) pattern indexing error hides inside the +-50 ms match, but not in the offset search's answer
    (the cross-check)."""
    k = kicks_every_beat()
    _, chk, _ = score(*tracker(lambda t: t / BEAT, peak_bin=1), k)
    assert chk.search_s == pytest.approx(1 / C.FPS_SPECTRAL, abs=0.004)


def test_detection_precision_and_kick_recall():
    k = kicks_every_beat()
    det = np.sort(np.concatenate([k[::2], k[::2] + 0.25]))  # half the kicks, plus one false hit each
    wins, _, _ = score(*tracker(lambda t: t / BEAT), k, det=det)
    assert col(wins, "T4_precision").mean() == pytest.approx(0.5, abs=0.02)
    assert col(wins, "T4_kick_recall").mean() == pytest.approx(0.5, abs=0.02)


def test_offset_search_takes_one_maximal_plateau_not_the_median_of_two():
    """Predictions alternately 80 ms early and 80 ms late: the offsets that match the early half (around -80 ms) and
    those that match the late half (around +80 ms) both score F 0.5, in two plateaus. The median of every maximising
    offset is about 0, where nothing matches; the search must answer an offset that keeps the maximum."""
    k = kicks_every_beat()[20:100]
    pred = k + np.where(np.arange(len(k)) % 2, 0.080, -0.080)
    off = C.t3_offset_search(pred, (0.0, DUR), k)
    assert off == pytest.approx(-0.080, abs=0.004), off
    assert len(C.pairs(k, pred - off, C.DRUM_TOL_SEC)) == len(k) // 2


def test_t4_failure_windows_score_zero_not_undefined():
    """A window with kicks and no detection has kick recall 0, one with detections and no human hit precision 0: each
    metric is undefined (nan) only when its own denominator is empty. Kicks 20-40 s; detections on the kicks from
    20-30 s and off them (a quarter beat late, beyond the match) over 40-50 s, where there are no kicks."""
    k = kicks_every_beat()
    k = k[(k >= 20.0) & (k < 40.0)]
    det = np.sort(np.concatenate([k[k < 30.0], np.arange(40.0, 50.0, BEAT) + 0.25]))
    wins, _, _ = score(*tracker(lambda t: t / BEAT), k, det=det)
    w = {x["t0"]: x for x in wins}
    assert w[22.0]["T4_precision"] == 1.0 and w[22.0]["T4_kick_recall"] == 1.0
    assert np.isnan(w[32.0]["T4_precision"]) and w[32.0]["T4_kick_recall"] == 0.0   # kicks, no detections
    assert w[42.0]["T4_precision"] == 0.0 and np.isnan(w[42.0]["T4_kick_recall"])   # detections, no hits
    assert np.isnan(w[12.0]["T4_precision"]) and np.isnan(w[12.0]["T4_kick_recall"])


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


def test_constant_40ms_shift_stays_inside_the_tolerance():
    """The plan once said T3 <= 0.5 for a 40 ms shift without the search: impossible at +-50 ms. Inside the tolerance
    T3 stays 1 (the offset search is what reports the 40 ms); 80 ms (above) is the case that fails."""
    k = kicks_every_beat()
    wins, chk, _ = score(*tracker(lambda t: (t - 0.040) / BEAT), k)
    assert chk.lag_s == 0.0 and col(wins, "T3").min() == pytest.approx(1.0)


# --- mutated scorers: each must fail a test above (plan 3.3) ------------------------------------------


def mutate(fn, *edits):
    """`fn` recompiled from its source with each (old, new) text edit applied, in confidence_study's namespace."""
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        assert src.count(old) >= 1, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(C))
    exec(compile(src, f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


# Each mutant: (target, edits). They are the scorer bugs the plan names (4.0) plus two the review of the tests found.
MUTANTS = {
    "cycles_ignore_the_lag": (C.score_windows, [("t3_windows(pred_h - lag,", "t3_windows(pred_h,")]),
    # The placement moved into the shared C.place (2026-12-06), so this mutant edits it there.
    "pattern_bins_from_1": (C.place, [("start + np.asarray(bins, float) / max(1, nb)",
                                       "start + (np.asarray(bins, float) + 1) / max(1, nb)")]),
    "rows_ignore_the_lag": (C.score_windows, [("tl = t - lag", "tl = t")]),
    "t2_without_the_null": (C.score_windows, [("lock(phase[idx]) - nul", "lock(phase[idx])")]),
    "detections_ignore_the_lag": (C.score_track, [("det_h - lag", "det_h")]),
    # The null drawn at the kicks' own rows: T2 is then 0 in every window, so the mean is right and the spread is not.
    "null_at_the_kicks": (C.score_windows, [("phase[rng.integers(np.flatnonzero(rm)[0], np.flatnonzero(rm)[-1] + 1, len(kw))]",
                                             "phase[idx]")]),
}


def lag_case(lag, score_windows=None, score_track=None, known=None):
    """Kicks every beat plus irregular snares; every hit detected `lag` late on the harness clock, the tracker's rows
    and cycles on the harness clock too, and one signal column stepping 0 -> 1 at label time 20 s. The scorer takes
    the known lag (`known`, default the true one; the search only cross-checks it) and must put all three back on the
    label clock with it. Returns (windows, the T3 offset check, the detection LagCheck)."""
    from blinky_scoring.types import DrumLabels
    rng = np.random.default_rng(3)
    k = kicks_every_beat()
    sn = np.sort(rng.choice(k[:-1], 40, replace=False) + 0.25 + rng.uniform(-0.05, 0.05, 40))
    rows, pats = tracker(lambda t: t / BEAT, lag=lag)
    rows["rhythm"] = (rows["t_ms"] / 1000.0 >= 20.0 + lag - 1e-9).astype(float)
    det_h = np.sort(np.concatenate([k, sn])) + lag
    det_h = det_h[det_h >= C.WARMUP_S]
    fns = {"score_windows": score_windows or C.score_windows}
    st = score_track or C.score_track
    if score_windows is not None:   # the mutated score_windows under the real score_track
        st = mutate(C.score_track, ("score_windows(", "_sw("))
        st.__globals__["_sw"] = fns["score_windows"]
    labels = DrumLabels(list(k), list(sn), [])
    chk = C.detection_lag(det_h, labels, DUR + lag, lag if known is None else known, "lag case")
    wins, t3chk, _ = st(rows, pats, det_h, labels, BEAT, DUR + lag, chk.lag_s)
    return wins, t3chk, chk


@pytest.mark.parametrize("lag", [0.030, 0.080])
def test_known_lag_moves_rows_detections_and_cycles_together(lag):
    """Plan 4.0 L0, clock alignment: a 30 ms detection lag (and 80 ms, beyond the match tolerance, so a stage left
    on the harness clock fails outright), given as the known lag, is used exactly, the search agrees with it, and the
    rows, the detections and the cycles all move by it."""
    wins, t3chk, chk = lag_case(lag)
    assert chk.lag_s == lag                                         # the known lag, exactly
    assert chk.search_s == pytest.approx(lag, abs=0.002) and not chk.disagrees   # the cross-check agrees
    assert abs(t3chk.search_s) <= 0.004 and not t3chk.disagrees     # cycles: no residual offset
    assert col(wins, "T3").min() == pytest.approx(1.0)
    assert col(wins, "T4_precision").min() == 1.0                   # detections
    assert col(wins, "T4_kick_recall").min() == 1.0
    step = {w["t0"]: w["rhythm"] for w in wins}                     # rows: the step lands at label 20.0 exactly
    assert step[20.0] == 1.0 and step[16.0] == 0.0 and 0 < step[17.0] < 1


def test_a_wrong_known_lag_is_used_and_flagged_not_replaced_by_the_search():
    """The detections are 80 ms late but the known lag says 20 ms: the scorer still scores at 20 ms (every detection
    60 ms from its hit, outside the +-50 ms match, so T4 precision is 0), and the search's 80 ms is reported as a
    disagreement."""
    wins, _, chk = lag_case(0.080, known=0.020)
    assert chk.lag_s == 0.020 and chk.disagrees
    assert chk.search_s == pytest.approx(0.080, abs=0.002)
    assert col(wins, "T4_precision").max() == 0.0


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_scorers_fail(name):
    target, edits = MUTANTS[name]
    m = mutate(target, *edits)
    if target is C.place:   # the real score_windows, through the real cycle_predictions, placing with the mutant
        cp = mutate(C.cycle_predictions)
        cp.__globals__["place"] = m
        sw = mutate(C.score_windows)
        sw.__globals__["cycle_predictions"] = cp
        m, target = sw, C.score_windows
    caught = []
    for lag in (0.030, 0.080):
        try:
            wins, t3chk, chk = lag_case(lag, **({"score_track": m} if target is C.score_track else {"score_windows": m}))
            assert chk.lag_s == lag
            assert abs(t3chk.search_s) <= 0.004
            assert col(wins, "T3").min() == pytest.approx(1.0)
            assert col(wins, "T4_precision").min() == 1.0
            step = {w["t0"]: w["rhythm"] for w in wins}
            assert step[20.0] == 1.0 and step[16.0] == 0.0
            if target is C.score_windows:   # the perfect-tracker case (T2 against its null, the zero offset)
                k = kicks_every_beat()
                pw, poff, _ = m(*tracker(lambda t: t / BEAT), k, np.zeros(0), k, 0.0, BEAT, DUR)
                assert abs(poff.search_s) <= 0.004
                assert col(pw, "T2").mean() == pytest.approx(1.0 - expected_null(8), abs=0.06)
                check_random_phase(*random_phase_t2(m))
        except AssertionError:
            caught.append(lag)
    assert caught, f"mutant {name} passed every check"


def test_t4_pair_straddling_a_window_edge_is_one_hit():
    """T4 matches once over the track and counts each pair in its human hit's window (as T3 does): a detection 20 ms
    after a kick that sits 10 ms before a window edge is a hit in the kick's window, not a miss there plus a false
    hit in the next (the flaw per-window matching had)."""
    k = kicks_every_beat() + 0.490          # every kick 10 ms before a whole second, so before a window edge
    det = k + 0.020
    wins, _, _ = score(*tracker(lambda t: (t - 0.490) / BEAT), k, det=det)
    assert col(wins, "T4_precision").min() == 1.0
    assert col(wins, "T4_kick_recall").min() == 1.0


# --- Spearman against an independent implementation ------------------------------------------------


def ref_spearman(a, b):
    """Spearman's rho from its definition, written independently of the scorer: drop pairs with a nan, give each
    value the mean of the 1-based positions its ties span in sorted order, then Pearson's r of the ranks."""
    pts = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]

    def ranks(v):
        srt = sorted(v)
        pos = {}
        for i, x in enumerate(srt, start=1):
            pos.setdefault(x, []).append(i)
        return [sum(pos[x]) / len(pos[x]) for x in v]

    ra, rb = ranks([p[0] for p in pts]), ranks([p[1] for p in pts])
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return cov / math.sqrt(va * vb)


def test_spearman_matches_an_independent_implementation():
    """Random cases with heavy ties (rounded values, 0/1 columns like slot_active, F values like T3) and nans."""
    rng = np.random.default_rng(5)
    for i in range(300):
        n = int(rng.integers(6, 60))
        a = np.round(rng.normal(size=n), 1 if i % 3 else 0)
        b = np.round(a * rng.uniform(-1, 1) + rng.normal(size=n), 1)
        if i % 4 == 0:
            a = (a > 0).astype(float)
        a[rng.random(n) < 0.1] = np.nan
        good = ~(np.isnan(a) | np.isnan(b))
        if good.sum() < 5 or np.ptp(a[good]) == 0 or np.ptp(b[good]) == 0:
            continue
        assert C.spearman(a, b) == pytest.approx(ref_spearman(a, b), abs=1e-9), i


def test_spearman_hand_case_with_ties():
    # ranks a: 1.5 1.5 3 4 5 (deviations -1.5 -1.5 0 1 2), b: 1..5 (-2 -1 0 1 2): r = 9.5 / sqrt(9.5 * 10), by hand
    a = np.array([1.0, 1.0, 2.0, 3.0, 4.0])
    b = np.arange(5.0)
    assert C.spearman(a, b) == pytest.approx(9.5 / math.sqrt(9.5 * 10.0), abs=1e-12)


def test_mutant_spearman_with_ordinal_ranks_fails():
    """The pre-2026-12-04 scorer: argsort of argsort gives tied values distinct ranks."""
    def ordinal(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        good = ~(np.isnan(a) | np.isnan(b))
        a, b = a[good], b[good]
        return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    a = np.array([1.0, 1.0, 2.0, 3.0, 4.0])
    assert ordinal(a, np.arange(5.0)) != pytest.approx(ref_spearman(a, np.arange(5.0)), abs=1e-6)


# --- evaluate(): per-track signs and the vote rule --------------------------------------------------


def wins_of(sig, t3, t1=None):
    t1 = t3 if t1 is None else t1
    return [{"s": float(x), "T3": float(y), "T1": float(z), "T2": float(x), "T4_precision": 0.5, "T4_kick_recall": 0.5}
            for x, y, z in zip(sig, t3, t1)]


UP = [0, 0, 0, 0, 1, 1, 1, 1]       # s = 0..7: the signal ranks every success above every failure (AUROC 1)


def tracks_of(kinds, up=UP):
    """One 8-window track per kind: "pos" (AUROC 1), "neg" (0), "tie" (constant signal: 0.5), "one" (no failures:
    no AUROC)."""
    out = []
    for i, kind in enumerate(kinds):
        s = np.arange(8.0)
        y = {"pos": up, "neg": up[::-1], "tie": up, "one": [1] * 8}[kind]
        if kind == "tie":
            s = np.full(8, 3.0)
        out.append({"track": f"t{i}", "windows": wins_of(s, np.array(y, float))})
    return out


def test_evaluate_counts_track_signs():
    r = C.evaluate(tracks_of(["pos"] * 7 + ["neg"] * 2 + ["tie", "one"]), ["s"])[0]
    assert r["T3_tracks_pos_neg"] == [7, 2] and r["T1_tracks_pos_neg"] == [7, 2]


def test_evaluate_votes_at_nine_tracks_not_eight():
    nine = C.evaluate(tracks_of(["pos"] * 9 + ["tie"] * 2), ["s"])[0]
    eight = C.evaluate(tracks_of(["pos"] * 8 + ["tie"] * 3), ["s"])[0]
    for r in (nine, eight):     # pooled: s <= 1 all fail, 2..7 fail 2 of 6 (pos tracks) -> ratio >= 2; AUROC >= 0.7
        assert r["T3_auroc"] >= 0.7 and r["T3_lowq_fail_ratio"] >= 2
    assert nine["T3_tracks_pos_neg"] == [9, 0] and nine["votes_T3"] and nine["votes_T1"]
    assert eight["T3_tracks_pos_neg"] == [8, 0] and not eight["votes_T3"] and not eight["votes_T1"]


def test_track_bar_is_the_smallest_count_at_nine_elevenths():
    """The owner's proportional bar (2026-12-04): the smallest k with k/n >= 9/11, found by exact fractions, and the
    values the plan lists (9 of 10 or 11, 10 of 12, 11 of 13, 12 of 14, 13 of 15)."""
    from fractions import Fraction
    for n in range(1, 60):
        k = next(k for k in range(n + 1) if Fraction(k, n) >= Fraction(9, 11))
        assert C.track_bar(n) == k, n
    assert [C.track_bar(n) for n in (10, 11, 12, 13, 14, 15)] == [9, 9, 10, 11, 12, 13]
    assert C.track_bar(22) == 18 and C.track_bar(0) == 0     # exact multiple: no rounding up past it


def test_evaluate_bar_grows_with_judgeable_tracks():
    """13 judgeable tracks need 11 (the fixed 9 would have passed 10). Ties are judgeable (AUROC 0.5 is defined), so
    they raise the bar; tracks with no failing window are not, so they don't."""
    ten = C.evaluate(tracks_of(["pos"] * 10 + ["tie"] * 3), ["s"])[0]
    eleven = C.evaluate(tracks_of(["pos"] * 11 + ["tie"] * 2), ["s"])[0]
    for r in (ten, eleven):    # the pooled bars pass, so only the track count decides
        assert r["T3_auroc"] >= 0.7 and r["T3_lowq_fail_ratio"] >= 2 and r["T1_auroc"] >= 0.7
        assert r["T3_tracks_judgeable"] == 13 and r["T1_tracks_judgeable"] == 13
    assert ten["T3_tracks_pos_neg"] == [10, 0] and not ten["votes_T3"] and not ten["votes_T1"]
    assert eleven["T3_tracks_pos_neg"] == [11, 0] and eleven["votes_T3"] and eleven["votes_T1"]
    unjudged = C.evaluate(tracks_of(["pos"] * 9 + ["tie"] * 2 + ["one"] * 4), ["s"])[0]
    assert unjudged["T3_tracks_judgeable"] == 11 and unjudged["T3_tracks_pos_neg"] == [9, 0]
    assert unjudged["T3_auroc"] >= 0.7 and unjudged["T3_lowq_fail_ratio"] >= 2
    assert unjudged["votes_T3"] and unjudged["votes_T1"]


def test_evaluate_small_corpus_bar():
    """With 5 judgeable tracks the bar is 5 (9/11 of 5 = 4.09): 4 of 5 doesn't vote, 5 of 5 does."""
    four = C.evaluate(tracks_of(["pos"] * 4 + ["tie"]), ["s"])[0]
    five = C.evaluate(tracks_of(["pos"] * 5), ["s"])[0]
    assert four["T3_tracks_judgeable"] == 5 and five["T3_tracks_judgeable"] == 5
    assert four["T3_auroc"] >= 0.7 and four["T3_lowq_fail_ratio"] >= 2
    assert not four["votes_T3"] and five["votes_T3"]


def test_evaluate_low_quartile_ratio_bar_is_two_inclusive():
    """All 11 tracks positive. Bottom quartile (s <= 1) all fail. Above it, 3 of 6 failing gives exactly 2 (votes);
    4 of 6 gives 1.5 (doesn't)."""
    two = C.evaluate(tracks_of(["pos"] * 11, up=[0, 0, 0, 0, 0, 1, 1, 1]), ["s"])[0]
    less = C.evaluate(tracks_of(["pos"] * 11, up=[0, 0, 0, 0, 0, 0, 1, 1]), ["s"])[0]
    assert two["T3_lowq_fail_ratio"] == pytest.approx(2.0) and two["T3_auroc"] == 1.0 and two["votes_T3"]
    assert less["T3_lowq_fail_ratio"] == pytest.approx(1.5) and less["T3_auroc"] == 1.0 and not less["votes_T3"]


def test_evaluate_pooled_auroc_bar():
    """Every track ranks its successes first, and the pooled low-quartile ratio passes, but the pooled AUROC doesn't:
    6 tracks at s = 0..7 succeed in their top 4 windows, 5 tracks at s = 100..107 only in their top 2, so those 30
    failures sit above the first group's 24 successes. Pooled AUROC (24*24 + 10*54) / (34*54) = 0.608, by hand and
    by brute force; bottom quartile s <= 3 all fail, 30 of the other 64 fail: ratio 2.13. No vote. The same 11 tracks
    all at s = 0..7: pooled 1.0, vote."""
    bad = tracks_of(["pos"] * 6)
    for i in range(5):
        bad.append({"track": f"y{i}", "windows": wins_of(np.arange(100.0, 108.0), np.array([0, 0, 0, 0, 0, 0, 1, 1.0]))})
    r = C.evaluate(bad, ["s"])[0]
    s = np.array([w["s"] for t in bad for w in t["windows"]])
    y = np.array([w["T3"] >= 0.5 for t in bad for w in t["windows"]])
    assert r["T3_auroc"] == pytest.approx((24 * 24 + 10 * 54) / (34 * 54), abs=1e-12)
    assert r["T3_auroc"] == pytest.approx(brute_auroc(s, y), abs=1e-12)
    assert r["T3_tracks_pos_neg"] == [11, 0] and r["T3_lowq_fail_ratio"] == pytest.approx(1.0 / (30 / 64))
    assert not r["votes_T3"]
    good = C.evaluate(tracks_of(["pos"] * 11), ["s"])[0]
    assert good["T3_tracks_pos_neg"] == [11, 0] and good["T3_auroc"] == 1.0 and good["votes_T3"]


def test_evaluate_rule_is_inclusive_at_each_bar(monkeypatch):
    """At exactly AUROC 0.7, 9 tracks and ratio 2 the signal votes; a hair under any of them it doesn't. The pooled
    statistics are pinned (the per-track AUROCs still come from the data: 9 positive tracks)."""
    tracks = tracks_of(["pos"] * 9 + ["tie"] * 2)
    pooled_n = 88
    # The statistics are pinned in the namespace the evaluator under test reads: a mutant from mutate() runs in a
    # copy of confidence_study's globals, which a patch on C itself would never reach.
    g = C.evaluate.__globals__
    real_auroc = g["auroc"]
    for a, q, votes in ((0.7, 2.0, True), (0.6999, 2.0, False), (0.7, 1.9999, False)):
        monkeypatch.setitem(g, "auroc", lambda s, ok, a=a: a if len(s) == pooled_n else real_auroc(s, ok))
        monkeypatch.setitem(g, "low_quartile_ratio", lambda s, ok, q=q: q)
        r = C.evaluate(tracks, ["s"])[0]
        assert r["T3_tracks_pos_neg"] == [9, 0]
        assert r["votes_T3"] is votes and r["votes_T1"] is votes, (a, q)


EVAL_MUTANTS = {
    "ties_count_as_positive": [("pos + (a > 0.5)", "pos + (a >= 0.5)")],
    "bar_exclusive": [('r["T3_tracks_pos_neg"][0] >= track_bar', 'r["T3_tracks_pos_neg"][0] > track_bar')],
    "fixed_nine": [('>= track_bar(r["T3_tracks_judgeable"])', '>= 9')],
    "bar_over_all_tracks": [('track_bar(r["T3_tracks_judgeable"])', 'track_bar(len(tracks))')],
    "ties_not_judgeable": [("judge + 1", "judge + (a != 0.5)")],
    "ratio_exclusive": [('r["T3_lowq_fail_ratio"] >= 2', 'r["T3_lowq_fail_ratio"] > 2')],
    "auroc_exclusive": [('r["T3_auroc"] >= 0.7', 'r["T3_auroc"] > 0.7')],
    "pooled_from_the_first_track": [('allw = [w for tr in pooled_tracks(tracks) for w in tr["windows"]]',
                                     'allw = tracks[0]["windows"]')],
}


def evaluate_tests_failed(m, monkeypatch):
    """The evaluate tests that fail with `m` in place of C.evaluate."""
    tests = [test_evaluate_counts_track_signs, test_evaluate_votes_at_nine_tracks_not_eight,
             test_evaluate_bar_grows_with_judgeable_tracks, test_evaluate_small_corpus_bar,
             test_evaluate_low_quartile_ratio_bar_is_two_inclusive, test_evaluate_pooled_auroc_bar]
    failed = []
    monkeypatch.setattr(C, "evaluate", m)
    for t in tests:
        try:
            t()
        except AssertionError:
            failed.append(t.__name__)
    with monkeypatch.context() as mp:
        try:
            test_evaluate_rule_is_inclusive_at_each_bar(mp)
        except AssertionError:
            failed.append("inclusive")
    return failed


def test_unmutated_evaluate_copy_passes_every_evaluate_test(monkeypatch):
    """The control for the mutants below: an unedited copy from mutate() passes them all, so a mutant is caught by
    its edit, not by running in a copied namespace."""
    assert evaluate_tests_failed(mutate(C.evaluate), monkeypatch) == []


@pytest.mark.parametrize("name", list(EVAL_MUTANTS))
def test_mutant_evaluate_fails(name, monkeypatch):
    failed = evaluate_tests_failed(mutate(C.evaluate, *EVAL_MUTANTS[name]), monkeypatch)
    assert failed, f"mutant {name} passed every evaluate test"


TRACK_BAR_MUTANTS = {
    "floor": [("-(-9 * n // 11)", "9 * n // 11")],
    "rounded": [("-(-9 * n // 11)", "round(9 * n / 11)")],
    "one_over": [("-(-9 * n // 11)", "9 * n // 11 + 1")],
}


@pytest.mark.parametrize("name", list(TRACK_BAR_MUTANTS))
def test_mutant_track_bar_fails(name, monkeypatch):
    monkeypatch.setattr(C, "track_bar", mutate(C.track_bar, *TRACK_BAR_MUTANTS[name]))
    with pytest.raises(AssertionError):
        test_track_bar_is_the_smallest_count_at_nine_elevenths()
