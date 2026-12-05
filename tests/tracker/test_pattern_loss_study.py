"""Known-answer tests for D4, pattern_loss_study.py (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.12).

L0/L1: synthetic tracker cycles, bass-flux frames and human hits, each case with the T3 every variant must give.
Mutations (3.3): a named wrong variant must fail a test (latency dropped, a pattern oracle that peeks at the cycle it
predicts, an off-by-one slot index). L0 grid: track_grid recovers a synthetic grid; it needs
blinky_scoring.adtof_refine, which the corpus pin predates, so it is skipped where the module is absent (pr-validation
until the pin moves) and required in tracker-study.yml, which runs this file on corpus main before the study.
L2: the harness on the synthetic scenarios (TRACKER_HARNESS=build/tracker_harness).
"""

import importlib.util
import math
import os

import numpy as np
import pytest

import confidence_study as C
import harness_lag as HL
import pattern_loss_study as D
import phase2_study as P2
import synth as S
from test_confidence_study import reports_at_wraps

FPS = C.FPS_SPECTRAL
DUR = 60.0


# --- synthetic inputs ------------------------------------------------------------------------------------------


def frames_at(times, dur=DUR):
    """Frame times and an OSS with 1.0 in the frame holding each time and 0.5 in the next (D1's oracle pulse)."""
    ft = np.arange(1, int(dur * FPS) + 1) / FPS
    oss = np.zeros(len(ft))
    for t in times:
        i = int(math.ceil(t * FPS)) - 1
        if 0 <= i < len(ft):
            oss[i] = max(oss[i], 1.0)
            if i + 1 < len(ft):
                oss[i + 1] = max(oss[i + 1], 0.5)
    return ft, oss


def bar_hits(slots, beat, dur=DUR, start=0.0, end=None):
    """Hits at 16th slots of each 4-beat bar from start to end."""
    end = dur if end is None else end
    step, bar = beat / 4, 4 * beat
    return np.array(sorted(start + b * bar + s * step for b in range(int((end - start) / bar) + 1) for s in slots
                           if start + b * bar + s * step < end))


def cycles(beat, mult=1.0, dur=DUR, shift=0.0, jitter=0.0, slots=(0.0,), seed=0):
    """Tracker cycles (start, period, pattern) on the label clock: every mult beats, shifted, with a uniform random
    start jitter per cycle; the pattern has 1.0 at each slot (fraction of the cycle)."""
    rng = np.random.default_rng(seed)
    n = int(dur / (mult * beat)) + 1
    st = shift + np.arange(n) * mult * beat + (rng.uniform(-jitter, jitter, n) if jitter else 0.0)
    st = np.sort(st)
    out = []
    for i in range(n - 1):
        per = st[i + 1] - st[i]
        nb = max(3, int(round(per * FPS)))
        pat = np.zeros(nb)
        for f in slots:
            pat[int(round(f * nb)) % nb] = 1.0
        out.append((float(st[i]), float(per), pat))
    return out


def run(cyc, kicks, oss_times, beat, snares=(), origin=0.0, search=True):
    ft, oss = frames_at(oss_times)
    starts = C.window_starts(ft, DUR)
    t3 = D.variants(cyc, ft, oss, np.asarray(kicks, float), np.asarray(snares, float), origin, beat, starts,
                    search_offset=search)
    return D.summarize(t3), t3["offset_ms"]


BEAT = 0.5   # 120 BPM


# --- L0: the oracles on cases with known answers ---------------------------------------------------------------


def test_perfect_click_track_scores_one_everywhere():
    k = np.arange(0.0, DUR, BEAT)
    s, off = run(cycles(BEAT), k, k, BEAT)
    for v in D.KICK_VARIANTS:
        assert s[v] > 0.97, (v, s)
    assert s["dominant"] == "neither"
    for v in ("today", "o_pattern", "both", "both_bar"):
        assert abs(off[v]) <= 6, (v, off)
    for v in ("refold", "o_timing", "o_timing_bar"):   # the fold peaks on the pulse's frame: up to one frame late
        assert -6 <= off[v] <= 22, (v, off)


def test_breakbeat_at_a_fractional_tempo_is_folded_and_repeated():
    beat = 60 / 174   # a bar is 86.2 frames: fractional, 9 epochs in the buffer
    k = bar_hits(S.BREAKBEAT["K"], beat)
    s, _ = run(cycles(beat, mult=4, slots=[x / 16 for x in S.BREAKBEAT["K"]]), k, k, beat)
    for v in D.KICK_VARIANTS:
        assert s[v] > 0.95, (v, s)


def test_constant_phase_error_is_the_offset_search_s_job():
    """60 ms late cycles with the right pattern: T3's offset search absorbs it (as section 6 defines T3)."""
    k = np.arange(0.0, DUR, BEAT)
    s, off = run(cycles(BEAT, shift=0.060), k, k, BEAT)
    assert s["today"] > 0.97 and abs(off["today"] - 60) <= 6
    assert s["o_pattern"] > 0.97 and abs(off["o_pattern"]) <= 6   # the human pattern is learned at the shifted bin


def test_constant_phase_error_without_the_search_is_lost_only_to_timing():
    k = np.arange(0.0, DUR, BEAT)
    s, _ = run(cycles(BEAT, shift=0.060), k, k, BEAT, search=False)
    assert s["today"] < 0.03                          # every prediction 60 ms off, beyond +-50 ms
    assert s["o_timing"] > 0.97 and s["both"] > 0.97  # the human grid fixes it
    # the human kicks at the tracker's cycles fix it too: a constant offset is learned into the pattern
    assert s["o_pattern"] > 0.97


def test_jittered_phase_loses_only_timing():
    """The right pattern at cycles whose start wanders +-120 ms: only the timing oracle recovers it."""
    k = np.arange(0.0, DUR, BEAT)
    s, _ = run(cycles(BEAT, jitter=0.120, seed=3), k, k, BEAT)
    assert s["today"] < 0.7 and s["refold"] < 0.7
    assert s["o_timing"] > 0.97 and s["both"] > 0.97
    assert s["o_pattern"] < 0.8
    assert s["dominant"] == "timing"
    assert s["loss_timing"] > s["loss_pattern"] + 0.15


def test_wrong_evidence_loses_only_pattern():
    """Breakbeat kicks (16ths 0 and 10), the fold's evidence a bass line on every beat, the cycles exact bars."""
    k = bar_hits([0, 10], BEAT)
    bass = np.arange(0.0, DUR, BEAT)
    s, _ = run(cycles(BEAT, mult=4, slots=[0, 0.25, 0.5, 0.75]), k, bass, BEAT)
    for v in ("today", "refold", "o_timing", "o_timing_bar"):   # 4 predicted per bar, 2 kicks, 1 match: F = 1/3
        assert s[v] == pytest.approx(1 / 3, abs=0.03), (v, s)
    assert s["o_pattern"] > 0.97 and s["both"] > 0.97
    assert s["dominant"] == "pattern"


def test_wrong_period():
    """Cycles of 1.5 beats over kicks on every beat. today: 1 of 3 kicks per 2 cycles matched, F = 0.4.
    O-timing: the period snaps to x2 and the grid fixes it. O-pattern: the kicks alternate between {0, 2/3} and
    {1/3} of the cycle, so p ~ 0.5 at all three, the top of the normalized pattern, and all are predicted: per 2 cycles 3 kicks, 6
    predictions, 3 matched: F = 2/3."""
    k = np.arange(0.0, DUR, BEAT)
    s, _ = run(cycles(BEAT, mult=1.5), k, k, BEAT)
    assert s["today"] == pytest.approx(0.4, abs=0.05)
    assert s["o_timing"] > 0.97 and s["both"] > 0.97
    assert s["o_pattern"] == pytest.approx(2 / 3, abs=0.04)
    assert s["dominant"] == "timing"


def test_snare_ceiling_depends_on_the_cycle_length():
    """Backbeat snares (beats 2 and 4) at beat-long cycles: every other cycle has one, p ~ 0.5, predicted in every
    cycle: F = 2/3. At the bar: 1."""
    k = np.arange(0.0, DUR, BEAT)
    sn = bar_hits(S.FOUR_FLOOR_CLAP["S"], BEAT)
    s, _ = run(cycles(BEAT), k, k, BEAT, snares=sn)
    assert s["s_o_pattern"] == pytest.approx(2 / 3, abs=0.05)
    assert s["s_both"] == pytest.approx(2 / 3, abs=0.05)
    assert s["s_both_bar"] > 0.97


def test_alternating_bin_is_predicted_whichever_cycle_comes_first():
    """A hit every other beat-long cycle, starting with a hit or a miss, is predicted in every cycle either way
    (F 2/3), never only in the empty cycles: an absolute threshold near 0.5 would flip with the parity of the cycles
    seen (repetition_predictions)."""
    cyc = [(b * BEAT, BEAT) for b in range(int(DUR / BEAT))]
    for first in (0.0, BEAT):
        hits = np.arange(first, DUR, 2 * BEAT)
        pred = D.repetition_predictions(hits, cyc)
        later = [p for c, p in zip(cyc, pred) if c[0] >= C.WARMUP_S]
        assert all(len(p) == 1 for p in later), first


def test_peaks_matches_the_scorer_s_rule():
    rng = np.random.default_rng(2)
    for _ in range(200):
        pat = rng.random(int(rng.integers(3, 40)))
        assert np.array_equal(D.peaks(pat), C.peaks(pat))


def check_same_content_same_score(repetition_predictions=None) -> bool:
    """When the fold's evidence is exactly the human kicks, the two patterns carry the same content, so on the same
    cycles O-timing and both must score alike, at any cycle length: here half-time kicks (one a bar) in beat-long
    cycles, where the pattern doesn't fit the cycle. Both read the beat's first bin as the top and predict it in
    every beat: 1 kick in 4 predictions, F = 2/5."""
    beat = BEAT
    k = bar_hits(S.HALF_TIME["K"], beat)
    orig = D.repetition_predictions
    try:
        if repetition_predictions is not None:
            D.repetition_predictions = repetition_predictions
        s, _ = run(cycles(beat, mult=1), k, k, beat)
    finally:
        D.repetition_predictions = orig
    return (abs(s["both"] - s["o_timing"]) <= 0.05 and abs(s["both_bar"] - s["o_timing_bar"]) <= 0.05
            and s["both"] == pytest.approx(0.4, abs=0.03))


def test_same_content_scores_the_same():
    assert check_same_content_same_score()


def absolute_reading(times, cyc):
    """The first CI run's reading: bins with p >= 0.4, absolute (it abstains where the pattern doesn't fit)."""
    cyc5 = [(c[0], c[1], None, None, c[1] * FPS) for c in cyc]
    mem = P2.section_memory(cyc5, np.asarray(times, float), P2.S3_T_HALF)
    return [D.peak_times(c[0], c[1], m["p"], 0.4) for c, m in zip(cyc, mem)]


def test_mutant_absolute_reading_fails_the_same_content_check():
    assert not check_same_content_same_score(absolute_reading)


def test_windows_are_those_holding_kicks():
    """A 20 s breakdown (no kicks) in which the tracker keeps predicting: every variant is averaged over the same
    windows, those holding a kick, so the breakdown's false predictions (an FP-only question) are left out."""
    k = np.arange(0.0, DUR, BEAT)
    k = k[(k < 20.0) | (k >= 40.0)]
    ft, oss = frames_at(k)
    starts = C.window_starts(ft, DUR)
    t3 = D.variants(cycles(BEAT), ft, oss, k, np.zeros(0), 0.0, BEAT, starts)
    s = D.summarize(t3)
    want = sum(1 for w in starts if ((k >= w) & (k < w + C.WIN_S)).any())
    assert s["windows"] == want < len(starts)
    assert s["today"] > 0.85
    assert np.nanmean(t3["today"]) < s["today"] - 0.1   # all windows, the breakdown's zeros included


def overlapping_cycles(seed=1):
    """Fixed 0.5 s cycles whose starts wander +-0.1 s: neighbours overlap after a backward step, as the tracker's
    do after a phase correction."""
    rng = np.random.default_rng(seed)
    st = np.sort(np.arange(int(DUR / BEAT)) * BEAT + rng.uniform(-0.1, 0.1, int(DUR / BEAT)))
    return [(float(x), BEAT) for x in st]


def check_causal(memory) -> bool:
    """Each cycle's pattern is the same whether or not the hits from its start on exist."""
    rng = np.random.default_rng(1)
    hits = np.sort(rng.uniform(0, DUR, 150))
    cyc = overlapping_cycles()
    full = memory(hits, cyc)
    return all(np.allclose(full[j], memory(hits[hits < cyc[j][0]], cyc)[j]) for j in range(1, len(cyc)))


def leaky_memory(times, cyc):
    """phase2_study.section_memory as is: it learns a cycle that overlaps the next one."""
    cyc5 = [(c[0], c[1], None, None, c[1] * FPS) for c in cyc]
    return [m["p"] for m in P2.section_memory(cyc5, np.asarray(times, float), P2.S3_T_HALF)]


def test_human_pattern_uses_only_the_past_on_overlapping_cycles():
    assert check_causal(D.section_memory_causal)


def test_mutant_learning_overlapping_cycles_leaks():
    assert not check_causal(leaky_memory)


def test_fold_uses_only_the_past_on_overlapping_cycles():
    rng = np.random.default_rng(2)
    ft, oss = frames_at(np.sort(rng.uniform(0, DUR, 150)))
    for start, per in overlapping_cycles()[20::7]:
        cut = np.where(ft < start, oss, 0.0)
        a, b = D.fold_pattern(ft, oss, start, per), D.fold_pattern(ft, cut, start, per)
        assert a is not None and np.allclose(a, b)


def test_human_pattern_learns_from_the_warm_up():
    """The oracles learn from the whole label history (as the fold reads the whole buffer), and only the scored hits
    start after warm-up: the first scored bar is already predicted."""
    k = bar_hits(S.BREAKBEAT["K"], BEAT)
    ft, oss = frames_at(k)
    st = C.window_starts(ft, DUR)
    ks = k[k >= C.WARMUP_S]
    full = D.variants(cycles(BEAT, mult=4), ft, oss, ks, np.zeros(0), 0.0, BEAT, st, train_kicks=k)
    late = D.variants(cycles(BEAT, mult=4), ft, oss, ks, np.zeros(0), 0.0, BEAT, st)   # mutant: warm-up unseen
    assert full["both_bar"][0] == pytest.approx(1.0) and late["both_bar"][0] < 0.8


def test_pooled_means_leave_out_poor_grids():
    rows = [{"track": "a", "grid_fit_12ms": 1.0, "today": 0.8}, {"track": "b", "grid_fit_12ms": 0.99, "today": 0.6},
            {"track": "c", "grid_fit_12ms": 0.80, "today": 0.0}]
    assert D.pooled(rows, "today") == pytest.approx(0.7)
    assert D.pooled(rows, "today", min_fit=-1) == pytest.approx(1.4 / 3)


def test_no_snare_variants_without_snares():
    k = np.arange(0.0, DUR, BEAT)
    ft, oss = frames_at(k)
    t3 = D.variants(cycles(BEAT), ft, oss, k, np.zeros(0), 0.0, BEAT, C.window_starts(ft, DUR))
    assert not any(v in t3 for v in D.SNARE_VARIANTS)


def test_unpredictable_kicks_have_a_low_ceiling():
    """Kicks at random 16ths (p = 0.3 each, independent): nothing repeats. Any prediction made before the cycle lands
    on a kick with probability 0.3 (the +-50 ms match covers one 16th slot at 120 BPM), so precision is 0.3 and
    F <= 2 x 0.3 x 1 / 1.3 = 0.46 whatever the recall: even the human pattern at the human grid stays below 0.5."""
    rng = np.random.default_rng(5)
    k = np.array([b * 4 * BEAT + s_ * BEAT / 4 for b in range(int(DUR / (4 * BEAT))) for s_ in range(16)
                  if rng.random() < 0.3])
    s, _ = run(cycles(BEAT, mult=4), k, k, BEAT)
    assert s["both_bar"] < 0.5 and s["o_pattern"] < 0.5


# --- L0: timing helpers -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("ratio,m", [(1.0, 1.0), (0.97, 1.0), (1.9, 2.0), (1.5, 2.0), (1.4, 1.0), (0.55, 0.5),
                                     (3.0, 4.0), (2.7, 2.0), (8.0, 4.0)])
def test_snap_multiple(ratio, m):
    assert D.snap_multiple(ratio * BEAT, BEAT) == m


def test_grid_cycles_stay_on_the_grid():
    gc = D.grid_cycles(0.1, BEAT, (3.03, 10.0), lambda t: 0.5 if t < 5 else 2.0)
    starts = np.array([c[0] for c in gc])
    assert starts[0] == pytest.approx(3.1)
    assert np.allclose(np.mod(starts - 0.1 + 1e-9, BEAT / 2), 0, atol=1e-6)
    assert all(c[1] == pytest.approx(0.5 * BEAT if c[0] < 5 else 2 * BEAT) for c in gc)
    assert gc[-1][0] < 10.0


@pytest.mark.parametrize("gt,gp,want", [(0.3, 0.1, "timing"), (0.1, 0.3, "pattern"), (0.3, 0.28, "mixed"),
                                        (0.02, 0.0, "neither")])
def test_dominant(gt, gp, want):
    assert D.dominant(gt, gp) == want


# --- L0: causality: every prediction uses only what came before its cycle --------------------------------------


def test_fold_sees_only_past_epochs():
    beat = BEAT
    ft, oss = frames_at(np.arange(20.0, DUR, beat))   # evidence only from 20 s
    assert len(D.peak_times(20.0, beat, D.fold_pattern(ft, oss, 20.0, beat))) == 0
    # the same fold one cycle later has an epoch of evidence: the check above can see a leak
    assert len(D.peak_times(20.0 + 2 * beat, beat, D.fold_pattern(ft, oss, 20.0 + 2 * beat, beat))) > 0


def test_repetition_predicts_the_old_pattern_after_a_change():
    """Four-on-the-floor bars to 30 s, then breakbeat: the first breakbeat bar is predicted as four-on-the-floor."""
    bar = 4 * BEAT
    k = np.concatenate([bar_hits(S.FOUR_FLOOR["K"], BEAT, end=30.0), bar_hits(S.BREAKBEAT["K"], BEAT, start=30.0)])
    cyc = [(b * bar, bar) for b in range(int(DUR / bar))]
    pred = D.repetition_predictions(k, cyc)
    first = next(i for i, c in enumerate(cyc) if c[0] >= 30.0)
    assert np.allclose(np.sort(pred[first] - cyc[first][0]), np.array(S.FOUR_FLOOR["K"]) * BEAT / 4, atol=0.017)


# --- L0: the validated scorer path ----------------------------------------------------------------------------


def harness_style(lag, period_f=BEAT * FPS, dur=DUR, fps=60.0):
    """Rows and the tracker's cycle reports as the harness writes them (test_confidence_study's builders), on the
    harness clock. (Until 2026-12-06 a pattern dump at each wrap of the rows' phase, T3's old cycle source: the same
    starts on this steady phase.)"""
    t = np.arange(0.0, dur + lag, 1.0 / fps)
    names = ["t_ms", "phase", "period_f", "onset", "rhythm", "periodicity", "slot"] + C.ROW_SIGNALS
    rows = np.zeros(len(t), dtype=[(n, float) for n in dict.fromkeys(names)])
    rows["t_ms"] = t * 1000.0
    rows["phase"] = np.mod((t - lag) / (period_f / FPS), 1.0)
    rows["period_f"] = period_f
    rows["slot"] = -1
    pat = np.zeros(max(3, int(round(period_f))))
    pat[0] = 1.0
    return rows, reports_at_wraps(lambda x: x / (period_f / FPS), period_f, pat, dur, lag)


def frame_dump(times, dur=DUR):
    ft, oss = frames_at(times, dur)
    fr = np.zeros(len(ft), dtype=[("t", float), ("bassflux", float)])
    fr["t"], fr["bassflux"] = ft, oss ** (1 / D.ODF_CONTRAST)
    return fr


def test_analyze_today_is_the_confidence_study_s_T3():
    """analyze() raises if its today differs from confidence_study's T3 on the same run; with a 30 ms lag every
    variant is near 1."""
    k = np.arange(0.0, DUR, BEAT)
    rows, cycles = harness_style(0.030)
    r = D.analyze(rows, cycles, frame_dump(k), k, [], 0.0, BEAT, DUR, 0.030, k)
    for v in D.KICK_VARIANTS:
        assert r[v] > 0.97, (v, r)
    assert r["multiple_share"]["1"] == 1.0


@pytest.mark.parametrize("lag_error", [-0.060, 0.060])
def test_d4_does_not_rest_on_the_lag_search(lag_error):
    """The run's lag (score_drums' lag search, not yet tested) only moves the tracker's cycles to the label clock;
    T3's offset search absorbs a constant error in it. With the lag 60 ms wrong either way (beyond the +-50 ms match), every variant's T3 is
    unchanged."""
    k = np.arange(0.0, DUR, BEAT)
    sn = bar_hits(S.FOUR_FLOOR_CLAP["S"], BEAT)
    rows, cycles = harness_style(0.030)
    good = D.analyze(rows, cycles, frame_dump(k), k, sn, 0.0, BEAT, DUR, 0.030, k)
    bad = D.analyze(rows, cycles, frame_dump(k), k, sn, 0.0, BEAT, DUR, 0.030 + lag_error, k)
    for v in D.KICK_VARIANTS + D.SNARE_VARIANTS:
        assert bad[v] == pytest.approx(good[v], abs=0.01), (v, good[v], bad[v])


@pytest.mark.parametrize("lag_error", [-0.060, 0.060])
def test_mutant_without_the_offset_search_feels_the_lag_error(lag_error):
    """Must-fail companion of the test above: it is T3's offset search that absorbs the lag error. Without it the
    same 60 ms error moves today's predictions outside the +-50 ms match (a 40 ms error would stay inside it)."""
    k = np.arange(0.0, DUR, BEAT)
    rows, cycles = harness_style(0.030)
    good = D.analyze(rows, cycles, frame_dump(k), k, [], 0.0, BEAT, DUR, 0.030, k, search_offset=False)
    bad = D.analyze(rows, cycles, frame_dump(k), k, [], 0.0, BEAT, DUR, 0.030 + lag_error, k, search_offset=False)
    assert good["today"] > 0.97 and bad["today"] < 0.03


def test_analyze_catches_a_today_that_isnt_the_scorer_s():
    k = np.arange(0.0, DUR, BEAT)
    rows, cycles = harness_style(0.0)
    orig = D.tracker_predictions
    try:
        D.tracker_predictions = lambda cyc: [p + 0.2 for p in orig(cyc)]
        with pytest.raises(AssertionError):
            D.analyze(rows, cycles, frame_dump(k), k, [], 0.0, BEAT, DUR, 0.0, k)
    finally:
        D.tracker_predictions = orig


# --- 3.3 mutations: each named wrong variant fails a check above ------------------------------------------------


def check_latency(label_cycles) -> bool:
    """With an 80 ms lag and no offset search, today is 1 only if the cycles move to the label clock."""
    k = np.arange(0.0, DUR, BEAT)
    rows, cycles = harness_style(0.080)
    cyc = label_cycles(cycles, 0.080)
    ft, oss = frames_at(k)
    t3 = D.variants(cyc, ft, oss, k[k >= C.WARMUP_S], np.zeros(0), 0.0, BEAT, C.window_starts(ft, DUR),
                    search_offset=False)
    return D.summarize(t3)["today"] > 0.97


def check_no_peeking(repetition_predictions) -> bool:
    rng = np.random.default_rng(5)
    k = np.array([b * 4 * BEAT + s_ * BEAT / 4 for b in range(int(DUR / (4 * BEAT))) for s_ in range(16)
                  if rng.random() < 0.3])
    orig = D.repetition_predictions
    try:
        D.repetition_predictions = repetition_predictions
        s, _ = run(cycles(BEAT, mult=4), k, k, BEAT)
    finally:
        D.repetition_predictions = orig
    return s["both_bar"] < 0.5 and s["o_pattern"] < 0.5   # the causal bound (test above); a peeker gets ~1


def check_slot_index(peak_times) -> bool:
    k = np.arange(0.0, DUR, BEAT)
    orig = D.peak_times
    try:
        D.peak_times = peak_times
        _, off = run(cycles(BEAT), k, k, BEAT)
    finally:
        D.peak_times = orig
    return all(abs(off[v]) <= 6 for v in ("today", "o_pattern", "both"))


def latency_dropped(cycles, lag):
    return [(s, p, pat) for s, p, _, pat, _ in P2.cycles_of(cycles)]


def peeking(times, cyc):
    """Predicts each cycle from its own hits (the counts after its update)."""
    out = []
    for c in cyc:
        nb = P2.REP.n_bins(c[1])
        h = P2.REP.cycle_hits(np.asarray(times, float), c[0], c[1], nb)
        out.append(c[0] + np.flatnonzero(h) / nb * c[1])
    return out


def off_by_one(start, period_s, pattern, min_peak=C.PEAK_MIN):
    pk = D.peaks(pattern, min_peak)
    return start + (pk + 1) / max(1, len(pattern)) * period_s


def test_checks_pass_on_the_real_implementation():
    assert check_latency(D.label_cycles)
    assert check_no_peeking(D.repetition_predictions)
    assert check_slot_index(D.peak_times)


@pytest.mark.parametrize("mutant", ["latency_dropped", "peeking", "off_by_one"])
def test_mutants_fail(mutant):
    if mutant == "latency_dropped":
        assert not check_latency(latency_dropped)
    elif mutant == "peeking":
        assert not check_no_peeking(peeking)
    else:
        assert not check_slot_index(off_by_one)


# --- L0: the human grid (track_grid) recovers a synthetic grid -------------------------------------------------

HAS_GRID = importlib.util.find_spec("blinky_scoring.adtof_refine") is not None


@pytest.mark.skipif(not HAS_GRID, reason="blinky_scoring.adtof_refine is absent: the corpus pin predates it "
                                          "(tracker-study.yml runs this test on corpus main before D4)")
@pytest.mark.parametrize("name", ["A1", "A5", "A6", "A10"])
def test_track_grid_recovers_the_synthetic_grid(name):
    from blinky_scoring import adtof_refine as R
    _, truth = S.scenario(name)
    g = R.track_grid(np.asarray(truth.kicks), np.asarray(truth.snares), truth.duration)
    assert g["beat_s"] == pytest.approx(truth.beat_s, rel=1e-3)
    d = (g["origin_s"] / truth.beat_s) % 1.0           # the bar starts at 0 s, so the origin is on a beat
    assert min(d, 1 - d) * truth.beat_s <= 0.005, g


# --- L2: the harness on the synthetic scenarios ----------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")
_cache: dict = {}


def scenario_run(name, tmp_path_factory):
    """D4 on a synthetic scenario, with its known grid (origin 0, the truth's beat)."""
    if name not in _cache:
        from blinky_scoring.types import DrumLabels
        tmp = tmp_path_factory.mktemp(name)
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        rows, cycles, frames, _, _ = P2.harness_run(EXE, p, tmp, "run")
        end = float(rows["t_ms"][-1] / 1000.0)
        det_h, _ = C.edges(rows)
        lab = DrumLabels(truth.kicks, truth.snares, truth.hats).window(C.WARMUP_S, end)
        lag = HL.searched(det_h, sorted(lab.kicks + lab.snares), end - C.WARMUP_S, name)   # synthetic: exact truth
        det = det_h - lag
        r = D.analyze(rows, cycles, frames, truth.kicks, truth.snares, 0.0, truth.beat_s, end, lag, det)
        _cache[name] = (truth, rows, cycles, frames, lag, r)
    return _cache[name]


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_steady_four_on_the_floor(tmp_path_factory):
    _, _, _, _, _, r = scenario_run("A1", tmp_path_factory)
    assert r["both"] > 0.95 and r["both_bar"] > 0.95
    assert r["o_timing"] > 0.9
    assert abs(r["refold"] - r["today"]) <= 0.05, r   # the emulated fold is the tracker's fold


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_fold_emulation_matches_the_dumped_pattern(tmp_path_factory):
    """At the tracker's own cycles the emulated fold's main peak sits within one bin of the dumped pattern's in at
    least 90% of the cycles after warm-up."""
    _, _, _, frames, lag, r = scenario_run("A1", tmp_path_factory)
    ft = frames["t"].astype(float)
    oss = np.clip(frames["bassflux"].astype(float) ** D.ODF_CONTRAST, 0.0, 1.0)
    ok = n = 0
    for start, per, pat in r["cycles"]:
        if start < C.WARMUP_S:
            continue
        mine = D.fold_pattern(ft, oss, start, per)
        if mine is None or not len(pat):
            continue
        a, b = int(np.argmax(pat)) / len(pat), int(np.argmax(mine)) / len(mine)
        d = abs(a - b) % 1.0
        ok += min(d, 1 - d) * per <= 1.5 / FPS
        n += 1
    assert n > 50 and ok / n >= 0.9, (ok, n)


# The human pattern at the human bar, per scenario: (kick F, snare F). A5 is breakbeat (kicks 0, 6, 10; snares 4, 12)
# with a fill every 8th bar (kick 0; snares 4, 6, 8, 10-15), whose hits are 1 bar in 8 (p ~ 0.125: never predicted).
# Per 8 bars: kicks 7 x 3 + 1 = 22, predicted 24, matched 22: F = 44/46 = 0.957; snares 7 x 2 + 9 = 23, predicted 16,
# matched 16: F = 32/39 = 0.821. A6 is half-time (kick 0, snare 8), every bar alike: 1 and 1.
BAR_CEILINGS = {"A5": (44 / 46, 32 / 39), "A6": (1.0, 1.0)}


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
@pytest.mark.parametrize("name", ["A5", "A6"])
def test_l2_breakbeat_and_half_time_ceilings(name, tmp_path_factory):
    _, _, _, _, _, r = scenario_run(name, tmp_path_factory)
    kick, snare = BAR_CEILINGS[name]
    assert r["both_bar"] == pytest.approx(kick, abs=0.04), r
    assert r["s_both_bar"] == pytest.approx(snare, abs=0.04), r


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_kick_displacement_costs_timing_not_pattern(tmp_path_factory):
    """A7: kicks 40 ms late for 16 bars. The human grid with the bass-flux fold is at least as good as today."""
    _, _, _, _, _, r = scenario_run("A7", tmp_path_factory)
    assert r["both_bar"] > 0.9, r
    assert r["o_timing"] >= r["today"] - 0.02, r
