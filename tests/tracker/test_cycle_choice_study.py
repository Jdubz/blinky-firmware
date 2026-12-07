"""L0 for the cycle choice's study (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24): its placement of predictions, the
fixed bar, the offline table over a candidate's bars, its bar check, and a look-ahead mutant. Synthetic inputs; no
harness, no labels."""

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
