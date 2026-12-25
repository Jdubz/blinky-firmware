"""L0 for the hi-hat grid's L5 study (tatum_study.py; plan 4.16): the bar on known rows with its must-fail mutants, and
the flags on the harness's own decisions.

  bar        each of the four conditions decides on rows built to pass or fail it alone; the h = 2, 4 columns; tracks
             without T3s are left out of condition 4, not counted as 0
  mutants    the bar without the period-loss condition, without the per-track drop, or blind to T3s passes a row set
             it must fail
  flags      (harness) on A13h and A1 the study's flags are the chip's own at its decisions (--tatum-decisions): agree
             equals the signals trace's at every decision, tatumOk is nan exactly where tau is absent or there is no
             period, and agree_t equals agree where tau is absent
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import rhythm_xref as X
import synth as S
import tatum_study as TS
import tatum_whatif as W


def rec(t1, t3, t3s=None, h2=None, h4=None):
    return {"T1": t1, "T3": t3, "T3_h1": t3, "T3_h2": t3 if h2 is None else h2, "T3_h4": t3 if h4 is None else h4,
            "T3s": {} if t3s is None else {"nrf": {1: t3s, 2: t3s, 4: t3s}}}


def tracks(spec):
    """spec: (name, T1 off, T3 off, T3 H1, T3s off, T3s H1) per track; the other filters copy H1."""
    out = []
    for n, t1, a, b, sa, sb in spec:
        on = rec(t1, b, sb)
        out.append({"track": n, "variants": {"off": rec(t1, a, sa), "H1": on, "H2": on, "both": on}})
    return out


PASS = [("steady", 0.99, 0.80, 0.80, 0.50, 0.50), ("loss", 0.40, 0.20, 0.30, 0.20, 0.21)]


def test_bar_met():
    b = TS.bar(tracks(PASS), "H1")
    assert b["met"] and b["checks"] == [True, True, True, True]
    assert b["loss_tracks"] == ["loss"] and math.isclose(b["T3_delta"], 0.05) and math.isclose(b["T3_delta_loss"], 0.1)


def test_bar_mean_not_up():
    b = TS.bar(tracks([("a", 0.99, 0.5, 0.49, None, None), ("b", 0.99, 0.5, 0.505, None, None)]), "H1")
    assert not b["met"] and b["checks"][0] is False


def test_bar_loss_tracks_not_up():
    # the mean is up only through a steady track; the period-loss track is flat
    b = TS.bar(tracks([("steady", 0.99, 0.5, 0.515, 0.3, 0.3), ("loss", 0.5, 0.2, 0.2, 0.3, 0.3)]), "H1")
    assert b["checks"] == [True, False, True, True] and not b["met"]


def test_bar_one_track_down():
    b = TS.bar(tracks([("a", 0.5, 0.2, 0.40, 0.3, 0.3), ("b", 0.99, 0.8, 0.775, 0.3, 0.3)]), "H1")
    assert b["checks"] == [True, True, False, True] and b["T3_down"] == ["b"]


def test_bar_t3s_down():
    b = TS.bar(tracks([("a", 0.5, 0.2, 0.40, 0.30, 0.27), ("b", 0.5, 0.2, 0.3, 0.3, 0.32)]), "H1")
    assert b["checks"][3] is False and b["T3s_down"] == ["a"]
    b = TS.bar(tracks([("a", 0.5, 0.2, 0.40, 0.30, 0.29), ("b", 0.5, 0.2, 0.3, 0.3, 0.30)]), "H1")
    assert b["checks"][3] is False and not b["T3s_down"]          # the mean down by 0.005, no track by 0.02


def test_bar_drop_edge_is_inclusive_of_0_02():
    b = TS.bar(tracks([("a", 0.5, 0.2, 0.4, None, None), ("b", 0.99, 0.80, 0.78, None, None)]), "H1")
    assert b["T3_down"] == []                                      # exactly -0.02 is not "more than 0.02"


def test_bar_tracks_without_t3s_are_left_out():
    b = TS.bar(tracks([("a", 0.5, 0.2, 0.3, None, None), ("b", 0.5, 0.2, 0.3, 0.3, 0.31)]), "H1")
    assert math.isclose(b["T3s_delta"], 0.01) and b["met"]


def test_bar_horizons_read_their_columns():
    t = tracks(PASS)
    t[1]["variants"]["H2"] = rec(0.40, 0.30, 0.21, h2=0.10, h4=0.30)
    assert TS.bar(t, "H2", 1)["met"] and not TS.bar(t, "H2", 2)["met"] and TS.bar(t, "H2", 4)["met"]


# --- mutants ------------------------------------------------------------------------------------------------------------


def _bar_mutant(monkeypatch, which):
    orig = TS.bar

    def bar(tr, filt, h=1):
        b = orig(tr, filt, h)
        c = list(b["checks"])
        c[which] = True
        b["checks"], b["met"] = c, all(c)
        return b
    monkeypatch.setattr(TS, "bar", bar)


@pytest.mark.parametrize("which,test", [(1, test_bar_loss_tracks_not_up), (2, test_bar_one_track_down),
                                        (3, test_bar_t3s_down)])
def test_mutant_bar_without_a_condition_fails(monkeypatch, which, test):
    _bar_mutant(monkeypatch, which)
    with pytest.raises(AssertionError):
        test()


# --- the flags on the harness's own decisions ----------------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
@pytest.mark.parametrize("name", ["A13h", "A1"])
def test_flags_are_the_chips(name, tmp_path):
    """The study's flags are the chip's values at its own decisions: one per D call of the signals trace, at its
    frame, agree equal to the trace's (the chip's S2), tatumOk nan exactly where tau is absent or there is no period."""
    pcm, _ = S.scenario(name)
    p = tmp_path / "a.pcm"
    pcm.tofile(p)
    r = W.whatif(EXE, p, tmp_path, ())
    v = r["off"]
    flags = TS.decision_flags(v)
    d_calls = [(int(i[0]), float(i[1]), o[X.O_AGREE]) for k, i, o in v.run.trace if k == "D"]
    assert len(flags) == len(d_calls) > 100
    tau_by = dict(zip(r["sframe"].tolist(), r["tau"].tolist()))
    for (t, ok, a_t, a), (frame, g, chip_agree) in zip(flags, d_calls):
        assert abs(t * TS.FPS - frame) < 1e-6
        assert (math.isnan(a) and math.isnan(chip_agree)) or abs(a - chip_agree) <= 1e-6
        absent = not math.isfinite(tau_by[frame])
        assert math.isnan(ok) == (absent or not g > 0)
        if absent:
            assert (math.isnan(a_t) and math.isnan(a)) or a_t == a
    oks = [f[1] for f in flags if not math.isnan(f[1])]
    print(f"\n{name}: {len(flags)} decisions, tatumOk measured on {len(oks)}, true on "
          f"{np.mean(oks) if oks else float('nan'):.3f}")


# --- the review's measurements (2026-12-07) ---------------------------------------------------------------------------


def test_multiples_known_answers():
    beat = 30.0
    dec = np.array([[1, 30.0], [2, 45.0], [3, 60.6], [4, 120.0], [5, 37.0], [6, 0.0]])
    m = TS.multiples(dec, beat)
    assert m["1.0"] == 0.2 and m["1.5"] == 0.2 and m["2.0"] == 0.2 and m["4.0"] == 0.2 and m["other"] == 0.2
    assert TS.multiples(np.zeros((0, 2)), beat) == {}


def test_flips_pair_windows_by_start():
    off = [{"t0": 0.0, "T1": 0.2, "T3": 0.3}, {"t0": 8.0, "T1": 0.9, "T3": 0.6}, {"t0": 16.0, "T1": 0.9, "T3": 0.5},
           {"t0": 24.0, "T1": 0.1, "T3": float("nan")}]
    on = [{"t0": 0.0, "T1": 0.7, "T3": 0.35}, {"t0": 8.0, "T1": 0.4, "T3": 0.4}, {"t0": 16.0, "T1": 0.95, "T3": 0.1},
          {"t0": 24.0, "T1": 0.9, "T3": 0.5}]
    f = TS.flips(off, on)
    assert f["to_right"] == [(0.3, 0.35)] and f["to_wrong"] == [(0.6, 0.4)]   # 16: no flip; 24: T3 off not scored


def test_ioi_shares_of_a_3_3_2():
    beat = 0.5
    bar = [0.0, 0.75, 1.5]                      # 3-3-2 in 8ths: 1.5, 1.5 and 1 beat
    kicks = np.array([b * 2.0 + x for b in range(16) for x in bar])
    s = TS.ioi_shares(kicks, beat)
    assert s["1.5"] == pytest.approx(2 / 3, abs=0.02) and s["1.0"] == pytest.approx(1 / 3, abs=0.02) and s["2.0"] == 0.0


def test_label_cycles_bar_predicts_a_3_3_2_and_the_beat_doesnt():
    """Kicks 3-3-2 every bar for 40 bars: S3's memory on 4-beat cycles predicts every next cycle (F 1); on 1-beat
    cycles the hits move from cycle to cycle and it can't (F < 0.8). Four-on-the-floor gives F 1 on cycles of 1, 2 and
    4 beats, and less on 1.5 (its kicks alternate between two positions in successive 1.5-beat cycles)."""
    beat = 0.5
    bar = [0.0, 0.75, 1.5]
    kicks = np.array([b * 2.0 + x for b in range(40) for x in bar])
    c = TS.label_cycles(kicks, 0.0, beat, 80.0)
    assert c["4.0"] == pytest.approx(1.0) and c["1.0"] < 0.8
    four = np.arange(0.0, 80.0, beat)
    c4 = TS.label_cycles(four, 0.0, beat, 80.0)
    assert all(c4[k] == pytest.approx(1.0) for k in ("1.0", "2.0", "4.0")) and c4["1.5"] < 0.8, c4


def test_t3k_verdict_and_pooled_flips():
    def tr(name, off, h2, fl):
        rec = lambda v: {"T3k": {f: {1: v} for f in TS.FORMS}}  # noqa: E731
        return {"track": name, "variants": {"off": rec(off), "H1": rec(off), "H2": {**rec(h2), "flips": fl},
                                            "both": rec(off)}}
    ts = [tr("a", 0.4, 0.45, {"to_right": [(0.2, 0.3)], "to_wrong": []}),
          tr("b", 0.5, 0.48, {"to_right": [(0.4, 0.5), (0.1, 0.1)], "to_wrong": [(0.6, 0.2)]})]
    v = TS.t3k_verdict(ts, "H2", "1x")
    assert v["n"] == 2 and v["mean"] == pytest.approx(0.015) and v["up"] == 1 and v["down"] == 1
    p = TS.pooled_flips(ts, "H2", "to_right")
    assert p["n"] == 3 and p["tracks"] == 2 and p["delta"] == pytest.approx((0.1 + 0.1 + 0.0) / 3, abs=1e-3)
    assert TS.pooled_flips(ts, "H1", "to_right") == {"n": 0}
