"""L0 for the hi-hat grid's L5 study (tatum_study.py; plan 4.16): the bar on known rows with its must-fail mutants, and
the flags on the harness's own decisions.

  bar        each of the four conditions decides on rows built to pass or fail it alone; the h = 2, 4 columns; tracks
             without T3s are left out of condition 4, not counted as 0
  mutants    the bar without the period-loss condition, without the per-track drop, or blind to T3s passes a row set
             it must fail
  flags      (harness) on A13h the reference's agree on the chip's votes equals the chip's agree at every decision (so
             agree_t differs from it only by the tatum vote), tatumOk is nan exactly where tau is absent, and agree_t
             equals agree where tau is absent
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
def test_flags_on_the_chips_votes(name, tmp_path):
    pcm, _ = S.scenario(name)
    p = tmp_path / "a.pcm"
    pcm.tofile(p)
    r = W.whatif(EXE, p, tmp_path, ())
    run = r["off"].run
    tau_by = dict(zip(r["sframe"].tolist(), r["tau"].tolist()))
    flags = TS.decision_flags(run, tau_by)
    chip = [o[X.O_AGREE] for k, _, o in run.trace if k == "D"]
    frames = [int(i[0]) for k, i, _ in run.trace if k == "D"]
    assert len(flags) == len(chip) > 100
    same = [(math.isnan(a) and math.isnan(c)) or (not math.isnan(a) and abs(a - c) <= 1e-6)
            for (_, _, _, a), c in zip(flags, chip)]
    assert all(same), f"{same.count(False)} decisions differ from the chip's agree"
    absent = [not math.isfinite(tau_by.get(f, float("nan"))) for f in frames]
    for (_, ok, a_t, a), ab in zip(flags, absent):
        assert math.isnan(ok) == ab or (not ab and math.isnan(ok))   # nan where tau is absent (or no period)
        if ab:
            assert (math.isnan(a_t) and math.isnan(a)) or a_t == a
    print(f"\n{name}: {len(flags)} decisions, tau absent on {np.mean(absent):.3f}, tatumOk true on "
          f"{np.nanmean([f[1] for f in flags]) if not all(absent) else float('nan'):.3f}")
