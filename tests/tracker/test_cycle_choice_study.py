"""L0 for the cycle choice's study (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24): its placement of predictions, the
fixed bar, the offline table over a candidate's bars, its bar check, and a look-ahead mutant; the fold baseline (what
the chip already predicts with) read, placed and lagged as confidence_study's T3, with its mutants. Synthetic inputs;
no harness, no labels."""

from __future__ import annotations

import numpy as np
import pytest

import confidence_study as C
import cycle_choice_study as CS


def counts_with(n, bins, seen=3):
    """Counts of a bar seen `seen` times with a hit at `bins` every time."""
    a, b = np.zeros(n), np.full(n, float(seen))
    a[bins], b[bins] = seen, 0
    return a, b


def test_placement_and_horizons():
    a, b = counts_with(64, [20])                      # x4 of a 16-bin cycle: a hit at bar bin 20 (cycle 1, bin 4)
    s3 = counts_with(16, [])
    w = CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [(64, 16, a, b), None, None], 1, 31.25)
    assert np.flatnonzero(w.preds["chosen"][1]).tolist() == [4]       # pointer 16: the coming cycle is bar bins 16-31
    assert not w.preds["chosen"][2].any() and not w.preds["chosen"][4].any()
    t1, _ = CS.predicted_times([w], "chosen", 1)
    assert t1.tolist() == [1.0 + 4 / 16 * 0.5]
    w2 = CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [(64, 4 * 16 + 0, a, b), None, None], 1, 31.25)   # pointer 0
    t2, _ = CS.predicted_times([w2], "chosen", 2)
    assert t2.tolist() == [1.0 + 0.5 + 4 / 16 * 0.5]                 # h = 2 reads bins 16-31, placed a cycle on


def test_a_period_off_s3s_cycle_is_not_predicted():
    s3 = counts_with(16, [0])
    assert CS.make_wrap(0, 33.0, 16, 31.25, s3, [None] * 3, 0, 31.25) is None    # 5.6% off
    assert CS.make_wrap(0, 32.0, 16, 31.25, s3, [None] * 3, 0, 31.25) is not None


@pytest.mark.parametrize("cycle_beats,nb,cands,want_beats", [
    (1, 16, [64, 32, 48], 4.0),          # formed on a beat: x4 is the bar
    (2, 32, [128, 64, None], 4.0),       # formed on two beats: x2 (64 bins) is the bar, x4 is two bars
    (4, 64, [None, 128, None], 4.0),     # S3's cycle is a bar itself: 1x
    (0.5, 8, [32, 16, 24], None),        # formed on half a beat: 2, 1 and 1.5 beats, no bar
])
def test_fixed_bar(cycle_beats, nb, cands, want_beats):
    beat_f = 31.25
    cyc = cycle_beats * beat_f
    s3 = counts_with(nb, [0])
    cs = [(n, 0, *counts_with(n, [0])) if n else None for n in cands]
    w = CS.make_wrap(0, cyc, nb, cyc, s3, cs, 0, beat_f)
    if want_beats is None:
        assert not w.bar_available and w.preds["bar"] is w.preds["1x"]
    else:
        assert w.bar_available
        k = [k for k, n in enumerate(cands, start=1) if n and abs(n / nb * cycle_beats - want_beats) < 0.1]
        want = w.preds["1x"] if cycle_beats == want_beats else None
        assert (w.preds["bar"] is want) if want is not None else (len(k) == 1)


def test_offline_table_predicts_an_abab_bar_sequence():
    n, nb = 8, 4
    t = CS.BarTable(n)
    A = np.zeros(n, bool)
    A[0] = True
    B = np.zeros(n, bool)
    B[4] = True
    for bar in (A, B, A, B, A):
        t.write(0, nb, bar[:nb])
        t.write(nb, nb, bar[nb:])
    pl = t.placed(0, nb)                       # the bar being filled follows an A: a B
    assert not pl[1].any()
    assert pl[2].tolist() == [True, False, False, False]
    pl4 = pl[4]                                # bins 12-15: the bar after next (an A), its second half: empty
    assert pl4 is not None and not pl4.any()


def test_offline_table_gaps_freeze_and_off_lock_breaks():
    n, nb = 8, 4
    t = CS.BarTable(n)
    A = np.zeros(n, bool)
    A[0] = True
    for _ in range(2):                         # seen twice: the table founds the pattern (plan 4.18, 2026-12-07)
        t.write(0, nb, A[:nb])
        t.write(nb, nb, A[nb:])
    learned = t.table.stored
    assert learned == 1
    t.write(0, nb, None)                      # a frozen half: the bar isn't learned, the chain kept
    t.write(nb, nb, A[nb:])
    assert t.table.stored == learned and t.table.last == 0
    t.write(0, nb, None, broken=True)         # off the lock: the chain breaks
    t.write(nb, nb, A[nb:])
    assert t.table.last == -1


def test_perfect_predictions_score_one_at_every_horizon():
    beat = 0.5
    kicks = np.arange(0, 120) * beat
    s3 = counts_with(16, [0])
    wraps = [CS.make_wrap(i * 31.25, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25) for i in range(110)]
    t3 = CS.t3_table(wraps, kicks[(kicks >= 10)], [w for w in np.arange(10, 50, 1.0)], 0.0, ("1x",))
    for h in CS.HORIZONS:
        assert np.nanmin(t3[("1x", h)]) > 0.99


def _drift_check(predicted_times) -> bool:
    """Predictions h ahead are placed from the wrap by its own period: with the real cycles 4% longer, horizon 4 lands
    3 x 20 ms before the 4th next start. True when the placement does that."""
    s3 = counts_with(16, [0])
    wraps = [CS.make_wrap(i * 32.5, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25) for i in range(20)]
    t4, _ = predicted_times(wraps, "1x", 4)
    return abs(t4[0] - 1.5) < 1e-9 and abs(t4[1] - (32.5 / 62.5 + 1.5)) < 1e-9


def _look_ahead(wraps, predictor, h):
    """The mutant: the cycle h ahead placed at the start of the wrap h - 1 later (a later wrap read)."""
    ts = []
    for i, w in enumerate(wraps):
        if i + h - 1 >= len(wraps):
            break
        ts.append(wraps[i + h - 1].start + np.flatnonzero(w.preds[predictor][h]) / w.nb * w.period)
    return np.sort(np.concatenate(ts)), (0.0, 0.0)


def test_placement_reads_no_later_wrap_and_the_look_ahead_mutant_fails():
    assert _drift_check(CS.predicted_times)
    assert not _drift_check(_look_ahead)


def test_bar_check():
    rows = [{"track": "a", "T3": {"chosen_h1": 0.6, "1x_h1": 0.5}}, {"track": "b", "T3": {"chosen_h1": 0.49,
                                                                                         "1x_h1": 0.5}}]
    b = CS.bar_check(rows)
    assert b["met"] and b["mean_diff"] == pytest.approx(0.045)
    rows[1]["T3"]["chosen_h1"] = 0.47
    assert not CS.bar_check(rows)["met"]


def test_scorer_horizons_unchanged():
    assert CS.HORIZONS == C.HORIZONS == (1, 2, 4)


# --- the fold baseline: what the chip already predicts with (plan section 6, paired with the memories) -------------


def fold_pattern(nb, bins, low=0.1):
    p = np.full(nb, low)
    p[bins] = 1.0
    return p


def test_fold_is_read_and_placed_as_t3_reads_it():
    """Known answer: a 20-bin fold with peaks at bins 0 and 10 on S3's 16-bin cycle predicts the cycle's start and its
    middle (10 / 20 of the period), the same at every horizon, a period further on per horizon. A peak under
    confidence_study.PEAK_MIN (0.5) predicts nothing."""
    s3 = counts_with(16, [])
    w = CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25, fold=fold_pattern(20, [0, 10]))
    for p in CS.FOLD_PREDICTORS:
        assert w.nbs[p] == 20
        assert CS.predicted_times([w], p, 1)[0].tolist() == [1.0, 1.25]
        assert CS.predicted_times([w], p, 2)[0].tolist() == [1.5, 1.75]
        assert CS.predicted_times([w], p, 4)[0].tolist() == [2.5, 2.75]
    weak = CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25, fold=fold_pattern(20, [0], low=0.0) * 0.45)
    assert not weak.preds["fold"][1].any()
    empty = CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25, fold=np.zeros(0))
    assert CS.predicted_times([empty], "fold", 1)[0].size == 0
    assert "fold" not in CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25).preds


def _fold_on_s3_bins(wraps, predictor, h):
    """The mutant: the fold's bins placed on S3's bins per cycle (nb) instead of its own."""
    cyc = [(w.start, w.period, C.place(w.start, w.period, np.flatnonzero(w.preds[predictor][h]), w.nb)) for w in wraps]
    return C.horizon_predictions(cyc, h)


def test_mutant_fold_on_s3s_bins_fails():
    s3 = counts_with(16, [])
    w = CS.make_wrap(62.5, 31.25, 16, 31.25, s3, [None] * 3, 0, 31.25, fold=fold_pattern(20, [0, 10]))
    assert _fold_on_s3_bins([w], "fold", 1)[0].tolist() != CS.predicted_times([w], "fold", 1)[0].tolist()


def _cycles_and_kicks(n=110, nb=31):
    """Tracker cycles of one beat (120 BPM) with kicks on every beat; the fold predicts the kick on 3 cycles in 5 and a
    false hit mid-cycle on 1 in 5 (a mix of right, missed and false predictions)."""
    cyc = []
    for j in range(n):
        start_f = j * 31.25
        frame = int(np.ceil(start_f))
        pat = np.full(nb, 0.1)
        if j % 5 < 3:
            pat[0] = 1.0
        if j % 5 == 4:
            pat[15] = 1.0
        cyc.append(C.TrackerCycle(frame, float(frame - start_f), 31.25, pat))
    return cyc, np.arange(n) * 0.5


def test_fold_at_the_memories_cycles_equals_confidence_studys_t3():
    """The fold predictor, built per cycle by make_wrap from the tracker cycles' patterns, scores exactly what
    confidence_study's own T3 scores on those cycles (cycle_predictions, t3_windows), per window and horizon; and
    fold_t3_all is confidence_study's T3 itself. Both at a lag, here 23.7 ms."""
    cyc, kicks = _cycles_and_kicks()
    lag = 0.0237
    starts = list(np.arange(10.0, 50.0, 1.0))
    s3 = counts_with(16, [0])
    wraps = [CS.make_wrap(c.frame, c.period_f, 16, c.period_f, s3, [None] * 3, 0, 31.25, back=c.back,
                          fold=c.pattern) for c in cyc]
    hits = kicks[kicks >= 10] - lag                       # the label clock: predictions sit lag after the hits
    mine = CS.t3_table(wraps, hits, starts, 0.0, ("fold",), lags={"fold": lag})
    allc = CS.fold_t3_all(cyc, hits, starts, lag)
    placed = C.cycle_predictions(cyc)
    for h in CS.HORIZONS:
        ph, sp = C.horizon_predictions([(s - lag, p, t - lag) for s, p, t in placed], h)
        ref, _ = C.t3_windows(ph, sp, hits, starts)
        assert np.allclose(mine[("fold", h)], ref, equal_nan=True)
        assert np.allclose(allc[(CS.FOLD_ALL, h)], ref, equal_nan=True)
    # the derived value: per 5 cycles, 3 matched, 2 kicks missed, 1 false: F = 6 / (6 + 3) = 2/3
    assert np.nanmean(mine[("fold", 1)]) == pytest.approx(2 / 3, abs=0.02)


def test_each_predictor_is_scored_at_its_own_lag():
    """Known answer: the fold's predictions 80 ms after the hits score 1 at its own lag (80 ms) while the memories are
    scored at 0; the mutant that ignores the per-predictor lags scores the fold 0 (80 ms is outside +-50 ms)."""
    cyc, kicks = _cycles_and_kicks()
    perfect = [c._replace(pattern=fold_pattern(31, [0])) for c in cyc]
    s3 = counts_with(16, [0])
    wraps = [CS.make_wrap(c.frame, c.period_f, 16, c.period_f, s3, [None] * 3, 0, 31.25, back=c.back,
                          fold=c.pattern) for c in perfect]
    starts = list(np.arange(10.0, 50.0, 1.0))
    hits = kicks[kicks >= 10] - 0.08
    t = CS.t3_table(wraps, hits, starts, 0.0, ("1x", "fold", "fold_kl"), lags={"fold": 0.08})
    assert np.nanmin(t[("fold", 1)]) > 0.99 and np.nanmax(t[("fold_kl", 1)]) < 0.01
    mutant = CS.t3_table(wraps, hits, starts, 0.0, ("1x", "fold"))           # lags ignored
    assert np.nanmax(mutant[("fold", 1)]) < 0.01


def test_extra_predictors_join_the_shared_windows():
    cyc, kicks = _cycles_and_kicks()
    s3 = counts_with(16, [0])
    wraps = [CS.make_wrap(c.frame, c.period_f, 16, c.period_f, s3, [None] * 3, 0, 31.25, back=c.back,
                          fold=c.pattern) for c in cyc]
    starts = list(np.arange(10.0, 50.0, 1.0))
    extra = {("x", 1): [float("nan")] * 5 + [1.0] * (len(starts) - 5)}
    t = CS.t3_table(wraps, kicks[kicks >= 10], starts, 0.0, ("1x",), extra=extra)
    assert all(np.isnan(t[("1x", 1)][:5])) and np.isfinite(t[("1x", 1)][5:]).all()


def test_fold_at_reads_the_report_being_read_and_refuses_another():
    """fold_at returns the pattern of the cycle report at the frame being read; a later report (hindsight) or a
    missing one is refused."""
    cyc, _ = _cycles_and_kicks(n=4)

    class R:
        cycles = cyc
    assert CS.fold_at(R, 2, cyc[2].frame) is cyc[2].pattern
    with pytest.raises(ValueError):
        CS.fold_at(R, 3, cyc[2].frame)
    with pytest.raises(ValueError):
        CS.fold_at(R, 4, cyc[3].frame)


def test_vs_fold_reads_the_memory_minus_the_fold():
    rows = [{"track": "a", "T3": {"chosen_h1": 0.6, "fold_h1": 0.5}},
            {"track": "b", "T3": {"chosen_h1": 0.45, "fold_h1": 0.5}}]
    b = CS.bar_check(rows, "chosen", 1, base="fold")
    assert b["diffs"] == {"a": 0.1, "b": -0.05} and b["mean_diff"] == pytest.approx(0.025)
    assert b["verdict"]["mean"] == pytest.approx(0.025) and not b["met"]


# --- the splits: timing right (phase 1's definition) and returns after gaps in the human kicks --------------------


def test_timing_masks_are_phase_1s_split():
    """Right = T1 >= 0.5 and T2 > 0.2 (phase 1); undefined T1 or T2, or a window confidence_study didn't score, is in
    neither. The boundaries: T1 exactly 0.5 is right, T2 exactly 0.2 is not."""
    conf = [{"t0": 10.0, "T1": 0.6, "T2": 0.3}, {"t0": 11.0, "T1": 0.6, "T2": 0.1}, {"t0": 12.0, "T1": 0.4, "T2": 0.5},
            {"t0": 13.0, "T1": 0.9, "T2": float("nan")}, {"t0": 15.0, "T1": 0.5, "T2": 0.21},
            {"t0": 16.0, "T1": 0.5, "T2": 0.2}]
    right, wrong = CS.timing_masks([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0], conf)
    assert right.tolist() == [True, False, False, False, False, True, False]
    assert wrong.tolist() == [False, True, True, False, False, False, True]


def _timing_or(starts, conf):
    """The mutant: period right OR phase stable."""
    by = {w["t0"]: (w["T1"], w["T2"]) for w in conf}
    return np.array([by[s][0] >= 0.5 or by[s][1] > 0.2 for s in starts])


def test_mutant_timing_or_fails():
    conf = [{"t0": 12.0, "T1": 0.4, "T2": 0.5}]
    assert _timing_or([12.0], conf).tolist() != CS.timing_masks([12.0], conf)[0].tolist()


def test_kick_returns_need_four_bars():
    beat = 0.5
    k = np.concatenate([np.arange(0, 20, beat), np.arange(28.0, 40, beat), np.arange(47.5, 60, beat)])
    # 19.5 -> 28.0 is 17 beats (a return); 39.5 -> 47.5 is 16 beats (exactly 4 bars: a return); nothing else
    assert CS.kick_returns(k, beat, 10.0) == [(19.5, 28.0), (39.5, 47.5)]
    k2 = np.concatenate([np.arange(0, 20, beat), np.arange(27.0, 40, beat)])   # 15 beats: no return
    assert CS.kick_returns(k2, beat, 10.0) == []
    assert CS.kick_returns(k, beat, 30.0) == [(39.5, 47.5)]


def test_return_segments_start_at_the_cycle_holding_the_return():
    cs = np.arange(0, 40, 0.5)
    segs = CS.return_segments([(10.0, 20.1), (30.0, 38.0)], cs)
    assert segs[0] == pytest.approx((20.1 - 0.05, 24.0))        # the cycle from 20.0 holds it; 8 cycles on: 24.0
    assert segs[1] is None                                        # the cycles end before 8 more


def test_segment_f_is_t3s_count_over_a_window():
    """Over a segment that is a T3 window, segment_f is t3_windows' value there; a known answer: every other kick
    predicted, nothing false: F = 2 x 4 / (2 x 4 + 4) = 2/3."""
    kicks = np.arange(0, 60, 0.5)
    pred = kicks[::2] + 0.01
    span = (0.0, 60.0)
    starts = [10.0, 11.0, 12.0]
    ref, _ = C.t3_windows(pred, span, kicks, starts)
    for w0, r in zip(starts, ref):
        assert CS.segment_f(pred, span, kicks, [(w0, w0 + C.WIN_S)]) == pytest.approx(r)
    assert CS.segment_f(pred, span, kicks, [(10.0, 14.0)]) == pytest.approx(2 / 3)
    assert CS.segment_f(pred, span, kicks, [(10.0, 12.0), (20.0, 22.0)]) == pytest.approx(2 / 3)   # pooled


def test_return_table_scores_only_segments_every_predictor_covers():
    cyc, kicks = _cycles_and_kicks()
    s3 = counts_with(16, [0])
    wraps = [CS.make_wrap(c.frame, c.period_f, 16, c.period_f, s3, [None] * 3, 0, 31.25, back=c.back,
                          fold=c.pattern) for c in cyc]
    segs = [(20.0, 24.0), (54.0, 60.0), None]          # the second runs past every span (the cycles end at 55 s)
    t, n = CS.return_table(wraps, kicks, segs, 0.0, ("1x", "fold"))
    assert n == 1 and t[("1x", 1)] == pytest.approx(1.0)
    # the fold on 20-24 s (kicks 40-47, j % 5 = 0 1 2 3 4 0 1 2): 6 hit, 2 missed, 1 false (cycle 44's) -> 12 / 15
    assert t[("fold", 1)] == pytest.approx(12 / 15)


def test_steady_mask_leaves_out_gaps_and_returns():
    starts = list(np.arange(10.0, 40.0, 1.0))
    m = CS.steady_mask(starts, [(20.0, 28.0)], [(27.95, 32.0)], 4.0)
    bad = [s for s, ok in zip(starts, m) if not ok]
    assert bad == list(np.arange(17.0, 32.0, 1.0))     # every window touching 20-32 s
    m2 = CS.steady_mask(starts, [(20.0, 28.0)], [None], 2.0)
    assert [s for s, ok in zip(starts, m2) if not ok] == list(np.arange(17.0, 30.0, 1.0))


def test_split_verdicts_read_their_own_key():
    rows = [{"track": "a", "T3": {"chosen_h1": 0.5, "fold_h1": 0.5}, "T3_return": {"chosen_h1": 0.8, "fold_h1": 0.4}},
            {"track": "b", "T3": {"chosen_h1": 0.5, "fold_h1": 0.5}}]
    b = CS.bar_check(rows, "chosen", 1, base="fold", key="T3_return")
    assert b["diffs"] == {"a": 0.4} and b["verdict"]["n"] == 1
