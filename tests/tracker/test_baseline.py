"""Known answers for the trivial baselines (plan section 6, 2026-12-07; confidence_study.beat_baseline and friends).

The label-free baseline is an accent on every beat of the tracker's own cycles: each cycle predicts one kick, at its
start. The human-grid baseline (context only: it reads the labels) puts a kick on every beat of track_grid's grid. On
the reviews the human-grid version scores a mean T3 of 0.653, above the tracker (about 0.49) and the perfect-evidence
memory ceiling (0.546): a memory that doesn't beat these isn't predicting the pattern.

Each expected value is derived from how the case is built (F = 2 m / (predictions + hits))."""

import inspect

import numpy as np
import pytest

import confidence_study as C
import pattern_sequence_study as PS

BEAT = 0.5
DUR = 60.0
LAG = 0.04


def cycles(period=BEAT, start=0.0, dur=DUR, lag=0.0):
    """(start, period) of a steady tracker on the harness clock (label time + lag)."""
    return [(start + lag + i * period, period) for i in range(int(dur / period))]


def t3(cyc, hits, lag=0.0):
    starts = PS.window_starts(DUR - 1.0)
    return np.nanmean(C.beat_baseline_t3(cyc, hits, starts, lag, (1,))[1])


def test_every_beat_on_four_on_the_floor_is_perfect():
    k = np.arange(0.0, DUR, BEAT)
    assert t3(cycles(), k) == pytest.approx(1.0)


def test_kick_on_one_of_four_beats_scores_two_fifths():
    k = np.arange(0.0, DUR, 4 * BEAT)                 # m = n/4, predictions n, hits n/4: 2 (n/4) / (5n/4)
    assert t3(cycles(), k) == pytest.approx(0.4, abs=0.02)


def test_a_half_time_tracker_predicts_every_other_beat():
    k = np.arange(0.0, DUR, BEAT)                     # predictions n/2, hits n: 2 (n/2) / (3n/2)
    assert t3(cycles(period=2 * BEAT), k) == pytest.approx(2 / 3, abs=0.02)


def test_known_lag_is_removed():
    k = np.arange(0.0, DUR, BEAT)
    assert t3(cycles(lag=LAG), k, lag=LAG) == pytest.approx(1.0)
    assert t3(cycles(lag=0.1), k, lag=0.0) == pytest.approx(0.0)   # 100 ms late is outside +-50 ms


def test_it_reads_no_label():
    assert "hits" not in inspect.signature(C.beat_baseline).parameters
    a = C.beat_baseline(cycles()[:4])
    assert [float(x[2][0]) for x in a] == [0.0, 0.5, 1.0, 1.5] and all(len(x[2]) == 1 for x in a)


def test_tracker_cycles_and_trace_cycles():
    tc = C.TrackerCycle(frame=100, back=0.5, period_f=31.25, pattern=np.zeros(4), decisions=0)
    a = C.beat_baseline([tc])
    assert a[0][0] == pytest.approx(99.5 / C.FPS_SPECTRAL) and a[0][1] == pytest.approx(0.5)
    tr = [("D", [0.0], ()), ("C", [100.0, 0.5, 31.25], ()), ("F", [101.0], ()), ("C", [132.0, 0.25, 31.25], ())]
    assert C.trace_cycles(tr) == [(pytest.approx(99.5 / 62.5), 0.5), (pytest.approx(131.75 / 62.5), 0.5)]


def test_human_grid_baseline():
    g = {"beat_s": BEAT, "origin_s": 0.25}
    starts = PS.window_starts(DUR - 1.0)
    four = np.arange(0.25, DUR, BEAT)
    two = np.arange(0.25, DUR, 2 * BEAT)              # kicks on 1 and 3: 2 n/2 / (n + n/2)
    assert np.nanmean(C.grid_baseline_t3(g["beat_s"], g["origin_s"], four, starts, DUR)) == pytest.approx(1.0)
    assert np.nanmean(C.grid_baseline_t3(g["beat_s"], g["origin_s"], two, starts, DUR)) == pytest.approx(2 / 3,
                                                                                                        abs=0.02)
    b = C.grid_beats(0.5, 0.25, 8.0, 9.0)
    assert b.tolist() == [8.25, 8.75]


def test_baseline_t3_table_and_score_windows_columns():
    k = np.arange(0.0, DUR, BEAT)
    tab = C.baseline_t3(cycles(), k, PS.window_starts(DUR - 1.0), 0.0, {"beat_s": BEAT, "origin_s": 0.0}, DUR)
    assert set(tab) == {"beat_h1", "beat_h2", "beat_h4", "grid_h1"}
    assert np.nanmean(tab["grid_h1"]) == pytest.approx(1.0) and np.nanmean(tab["beat_h4"]) == pytest.approx(1.0)
    assert "T3_beat" in inspect.getsource(C.score_windows) and "T3_grid" in inspect.getsource(C.score_windows)


# --- every study reports a baseline (a source check) --------------------------------------------------------------


@pytest.mark.parametrize("mod,use", [
    ("kick_evidence_study", "baseline_table("), ("snare_memory_study", "C.baseline_t3("),
    ("pumping_study", "C.baseline_t3("), ("cycle_choice_study", "with_baseline("),
    ("pattern_sequence_study", "with_baseline("), ("phase_filter_study", '"T3_beat"'), ("tatum_study", '"T3_beat"'),
    ("confidence_study", "baseline_line("),
])
def test_every_study_reports_the_baseline(mod, use):
    import importlib
    assert use in inspect.getsource(importlib.import_module(mod))


# --- must-fail mutants (plan 3.3) -----------------------------------------------------------------------------------


def mutate(fn, *edits):
    import textwrap
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        assert old in src, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(C))
    exec(compile(src, f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


@pytest.mark.parametrize("edits", [
    [("place(s, p, [0], 1)", "place(s, p, [0, 1], 2)")],      # every half beat
    [("place(s, p, [0], 1)", "place(s, p, [1], 2)")],         # the off-beat
])
def test_mutant_beat_baseline_fails(edits, monkeypatch):
    monkeypatch.setattr(C, "beat_baseline", mutate(C.beat_baseline, *edits))
    k = np.arange(0.0, DUR, BEAT)
    assert t3(cycles(), k) < 0.9


def test_mutant_baseline_ignores_the_lag(monkeypatch):
    monkeypatch.setattr(C, "beat_baseline_t3", mutate(C.beat_baseline_t3, ("(s - lag, p, t - lag)", "(s, p, t)")))
    k = np.arange(0.0, DUR, BEAT)
    assert t3(cycles(lag=0.1), k, lag=0.1) < 0.1


def test_mutant_grid_on_half_beats_fails(monkeypatch):
    monkeypatch.setattr(C, "grid_beats", mutate(C.grid_beats, ("np.arange(k0, k1) * beat_s",
                                                               "np.arange(2 * k0, 2 * k1) * beat_s / 2")))
    starts = PS.window_starts(DUR - 1.0)
    four = np.arange(0.25, DUR, BEAT)
    assert np.nanmean(C.grid_baseline_t3(BEAT, 0.25, four, starts, DUR)) < 0.9
