"""L0 for pattern_sequence_study.py (plan 4.0's rule: a measurement tool is tested on known answers before its numbers
on real tracks are believed): where each predictor's kicks are placed, how the choice falls back, T3 per horizon on
synthetic wraps with known scores, and a look-ahead mutant that must fail."""

from __future__ import annotations

import numpy as np
import pytest

import pattern_sequence_study as M
import pattern_sequence_xref as PX

FPS = M.FPS


def pat(nb: int, *bins: int, hi: float = 0.9, lo: float = 0.05) -> np.ndarray:
    p = np.full(nb, lo)
    p[list(bins)] = hi
    return p


def test_wraps_skip_inactive_and_off_period_cycles():
    base = dict(back=0.0, nb=16, choice=1, stored=1, last=0, p1=pat(16, 0))
    dumps = [PX.Dump(frame=100, period=32.0, active=True, cycle=32.0, **base),
             PX.Dump(frame=132, period=32.0, active=False, cycle=32.0, **base),
             PX.Dump(frame=164, period=34.0, active=True, cycle=32.0, **base),      # 6% off S3's cycle
             PX.Dump(frame=198, period=33.0, active=True, cycle=32.0, **base)]      # 3%: kept
    w = M.wraps_from_dump(dumps)
    assert [round(x.start * FPS) for x in w] == [100, 198]


def test_kicks_placed_over_the_coming_cycle_and_extrapolated():
    """A peak at bin 4 of 16 on a 32-frame cycle starting at frame 100 (back 0) is at frame 108; h cycles ahead it
    moves by (h - 1) periods of this wrap."""
    d = PX.Dump(frame=100, back=0.0, period=32.0, active=True, nb=16, cycle=32.0, choice=1, stored=1, last=0,
                p1=pat(16, 4), ph={})
    w = M.wraps_from_dump([d])
    for h in (1, 2, 4):
        t, span = M.predicted_times(w, "1x", h)
        assert np.allclose(t * FPS, [108 + (h - 1) * 32]), (h, t * FPS)
        assert np.allclose(np.array(span) * FPS, [100 + (h - 1) * 32, 100 + h * 32])


def test_choice_falls_back_to_1x_without_a_table_prediction():
    p1, pt = pat(16, 0), pat(16, 8)
    w = M.Wrap(start=0.0, period=0.512, nb=16, choice=2, p1=p1, ph={1: pt})
    assert M.pattern_for(w, "chosen", 1) is pt and M.pattern_for(w, "table", 1) is pt
    assert M.pattern_for(w, "1x", 1) is p1
    assert M.pattern_for(w, "chosen", 2) is p1                     # no table prediction at h = 2: 1x
    w1 = M.Wrap(start=0.0, period=0.512, nb=16, choice=1, p1=p1, ph={1: pt})
    assert M.pattern_for(w1, "chosen", 1) is p1 and M.pattern_for(w1, "table", 1) is pt


def two_bar_wraps(n: int, bar_s: float, a: list[int], b: list[int], nb: int = 64):
    """Wraps on a bar cycle of an A B A B pattern. The wrap at bar i starts bar i: 1x holds both bars' kicks (a
    copy-everything memory); the table predicts bar i's own kicks at h = 1 and the other bar's at h = 2 and 4 (bars
    i + 1 and i + 3: the two-bar period)."""
    wr, hits = [], []
    for i in range(n):
        cur, nxt = (a, b) if i % 2 == 0 else (b, a)
        ph = {1: pat(nb, *cur), 2: pat(nb, *nxt), 4: pat(nb, *nxt)}
        wr.append(M.Wrap(start=i * bar_s, period=bar_s, nb=nb, choice=2, p1=pat(nb, *sorted(set(a) | set(b))), ph=ph))
        hits += [i * bar_s + x / nb * bar_s for x in cur]
    return wr, np.asarray(hits)


def test_t3_known_answers_on_a_two_bar_pattern():
    """A11's kicks (A: steps 0, 8, 10; B: 0, 3, 8) on a 2 s bar. The table predicts every bar exactly: T3 1 at every
    horizon. 1x predicts the 4 kicks of both bars in every bar: 3 of them hit, F = 6/7 per window, at every horizon."""
    a, b = [0, 32, 40], [0, 12, 32]
    wr, hits = two_bar_wraps(40, 2.0, a, b)
    starts = [float(s) for s in np.arange(2.0, 70.0, 1.0)]
    t3 = M.t3_table(wr, hits, starts, 0.0)
    for h in M.HORIZONS:
        assert M.mean(t3[("table", h)]) == pytest.approx(1.0) and M.mean(t3[("chosen", h)]) == pytest.approx(1.0)
        assert M.mean(t3[("1x", h)]) == pytest.approx(6 / 7, abs=0.02), (h, M.mean(t3[("1x", h)]))


def test_t3_lag_moves_the_predictions_onto_the_label_clock():
    """The same pattern with the audio clock 30 ms behind the labels (lag): unchanged scores."""
    a, b = [0, 32, 40], [0, 12, 32]
    wr, hits = two_bar_wraps(40, 2.0, a, b)
    for w in wr:
        w.start += 0.030
    starts = [float(s) for s in np.arange(2.0, 70.0, 1.0)]
    t3 = M.t3_table(wr, hits, starts, 0.030)
    assert M.mean(t3[("table", 1)]) == pytest.approx(1.0)


def test_horizons_extrapolate_and_a_look_ahead_mutant_fails():
    """A two-beat cycle 4% long against kicks on every beat at 120 BPM (the scorer extensions' drift case): the
    predictions slip by 4% of a 1 s cycle per cycle extrapolated, so with the offset fixed at h = 1 the score falls
    with the horizon (h = 4 lands 120/140 ms late: F 0). A mutant that reads the wrap h - 1 later (look-ahead) keeps
    scoring 1 and is caught."""
    period, true_p = 1.04, 1.0
    wr = [M.Wrap(start=i * true_p, period=period, nb=32, choice=1, p1=pat(32, 0, 16), ph={}) for i in range(60)]
    hits = np.arange(0, 61, 0.5)
    starts = [float(s) for s in np.arange(2.0, 50.0, 1.0)]
    t3 = M.t3_table(wr, hits, starts, 0.0)
    h1, h4 = M.mean(t3[("1x", 1)]), M.mean(t3[("1x", 4)])
    assert h1 > 0.9 and h4 < 0.1, (h1, h4)

    _orig = M.predicted_times

    def look_ahead(wraps, predictor, h):   # the cycle h ahead read from the wrap h - 1 later
        return _orig(wraps[h - 1:], predictor, 1)
    try:
        M.predicted_times = look_ahead
        t3m = M.t3_table(wr, hits, starts, 0.0)
    finally:
        M.predicted_times = _orig
    assert M.mean(t3m[("1x", 4)]) > 0.9


def test_bar_check():
    rows = [{"track": "dnb-energetic-breakbeat", "T3": {"chosen_h1": 0.6, "1x_h1": 0.5}},
            {"track": "dubstep-edm-halftime", "T3": {"chosen_h1": 0.5, "1x_h1": 0.45}},
            {"track": "techno-x", "T3": {"chosen_h1": 0.79, "1x_h1": 0.80}}]
    assert M.bar_check(rows)["met"]
    rows[2]["T3"]["chosen_h1"] = 0.77            # down 0.03
    assert not M.bar_check(rows)["met"]
    rows[2]["T3"]["chosen_h1"] = 0.80
    rows[1]["T3"]["chosen_h1"] = 0.45            # not up on an M1 track
    assert not M.bar_check(rows)["met"]


def test_held_shares():
    base = dict(frame=0, back=0.0, period=30.0, nb=16, choice=1, stored=1, last=0, p1=pat(16, 0), active=True)
    beat = 30.0
    dumps = [PX.Dump(cycle=c, **base) for c in (30.0, 31.0, 60.0, 121.0, 15.0)]
    assert M.held_shares(dumps, beat) == {"x0.5": 0.2, "x1": 0.4, "x2": 0.2, "x4": 0.2}
