"""Tests of the pumping score's deciding measurement (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.19, L5), offline:
pumping_study.py.

The duck and the rule are the chip's (blinky-things/audio/Pumping.h, read through the harness's --pumping-dump), with
their known answers and mutants in tests/unit/test_pumping.cpp since 2026-12-25 (the Python rule was retired once the
C++ matched it). Here the study's own parts: L0 precision above a dip threshold, the causal evidence stream (an event
counts until it is decided not to dip while pumping is in force), the chip dump's alignment to the kick events, the
event table on a synthetic dump. L2 (the host harness, TRACKER_HARNESS): A12p (a kick-keyed duck) separates and the
rule drops bass-note events there; A1 (kicks alone) drops nothing, and A12 (no sidechain) shows the gate's limit.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import pumping_study as P
import synth as S

FPS = 62.5
DUR = 60.0
EXE = os.environ.get("TRACKER_HARNESS")
K_EV = np.arange(1.0, DUR - 1.0, 1.0)          # label clock: K every second, B half a second after each
B_EV = K_EV + 0.5
LAG = 0.03


def dump_of(ev_frames, ducks, rejected, decided=None) -> np.ndarray:
    """A chip --pumping-dump for these events (nan duck: unscored)."""
    n = len(ev_frames)
    out = np.zeros(n, dtype=[(c, float) for c in ("frame", "decided", "scored", "duck", "rejected", "in_force")])
    d = np.asarray(ducks, float)
    out["frame"] = ev_frames
    out["decided"] = decided if decided is not None else np.asarray(ev_frames) + 20
    out["scored"], out["duck"], out["rejected"] = np.isfinite(d), d, rejected
    return out


# --- L0: the measure ---------------------------------------------------------------------------------------------------


def test_precision_above_known_answers():
    d = np.array([5.0, 4.0, 3.0, 2.0, 0.5, 0.0, np.nan])
    k = np.array([1, 1, 0, 1, 0, 0, 1], bool)
    assert P.precision_above(d, k, 0.0) == (3 / 5, 5)          # dipping at all (> 0): nan never counts
    assert P.precision_above(d, k, 1.0) == (3 / 4, 4)
    assert P.precision_above(d, k, 3.5) == (1.0, 2)
    assert P.precision_above(d, k, 9.0) == (None, 0)


def test_causal_stream_keeps_pending_and_unscored_events():
    """At a cycle call: an event not yet decided counts (the chip can't know its dip yet), a decided one counts unless
    it was rejected, an unscored one (nan dip: the next event too close) counts."""
    ev = [100, 200, 300, 400]
    dec = [120, 215, 330, 410]
    reject = [True, False, False, True]
    unscored_ok = P.causal_stream(ev, dec, reject)
    assert unscored_ok(110) == [100]
    assert unscored_ok(125) == []
    assert unscored_ok(220) == [200]
    assert unscored_ok(305) == [200, 300]
    assert unscored_ok(500) == [200, 300]


def test_look_ahead_mutant_differs():
    """Mutation: the final decision applied at every frame (a look-ahead) drops event 100 at frame 110."""
    ev, dec, reject = [100], [120], [True]
    look = lambda frame: [e for e, r in zip(ev, reject) if e <= frame and not r]  # noqa: E731
    assert look(110) != P.causal_stream(ev, dec, reject)(110)


def test_read_dump_of_a_run_that_decided_nothing(tmp_path):
    f = tmp_path / "pump.csv"
    f.write_text("frame,decided,scored,duck,rejected,in_force\n")
    d = P.read_dump(f)
    assert len(d) == 0
    _, dec, rej, _ = P.chip_rule([100, 140], d)
    assert dec == [P.NEVER, P.NEVER] and rej == [False, False]


def test_chip_rule_aligns_the_dump_to_the_kick_events():
    """The dump is the events decided by the run's end, a prefix of the kick events; the rest are pending for good."""
    ev = [100, 140, 180, 220]
    d, dec, rej, force = P.chip_rule(ev, dump_of(ev[:3], [6.0, np.nan, 0.0], [0, 0, 1]))
    assert np.isclose(d[0], 6.0) and math.isnan(d[1]) and d[2] == 0.0 and math.isnan(d[3])
    assert dec == [120, 160, 200, P.NEVER] and rej == [False, False, True, False] and not force.any()
    assert P.causal_stream(ev, dec, rej)(10 ** 6) == [100, 140, 220]
    with pytest.raises(ValueError):
        P.chip_rule([100, 141], dump_of([100, 140], [0.0, 0.0], [0, 0]))


def synthetic_table(depth=6.0, rule=True):
    """K events dip `depth`, B don't; the chip's rule as it acts there: from the 33rd decided event on (pumping in
    force once 32 are decided, half of them dipping), every B event is rejected."""
    ev_label = np.sort(np.r_[K_EV, B_EV])
    ev_frames = [int(round((t + LAG) * FPS)) for t in ev_label]
    is_k = np.isclose(ev_label[:, None], K_EV[None, :]).any(1)
    ducks = np.where(is_k, depth, 0.0)
    rej = (~is_k) & (np.arange(len(ev_label)) >= 32) & rule & (depth > 1.0)
    return P.event_table(ev_frames, dump_of(ev_frames, ducks, rej), K_EV, LAG, 0.0, DUR)


def test_event_table_on_synthetic_dips():
    """AUROC 1; precision 0.5 for all events; the first 32 decided events (16 B) kept, every later B dropped, so
    precision kept = K / (K + 16); recall unchanged; the track pumps."""
    t = synthetic_table()
    assert t["auroc"] == 1.0
    assert math.isclose(t["precision_all"], 0.5, abs_tol=0.01)
    assert t["precision_above_1dB"] == 1.0
    assert t["pumps"] is True
    assert t["recall_kept"] == t["recall_all"] == 1.0
    assert t["B_kept"] == 16 and t["K_kept"] == t["K"]
    assert math.isclose(t["precision_kept"], round(t["K"] / (t["K"] + 16), 3), abs_tol=1e-9)


def test_event_table_without_dips_keeps_everything():
    t = synthetic_table(depth=0.0)
    assert t["auroc"] == 0.5 and t["pumps"] is False
    assert t["kept_share"] == 1.0 and t["precision_kept"] == t["precision_all"]


def test_decide_known_answers():
    def row(name, auroc, pumps, k, b, one_all, one_duck):
        return {"track": name, "events": {"auroc": auroc, "pumps": pumps, "K_scored": k, "B_scored": b},
                "T3": {"all": {"1x_h1": one_all}, "ducked": {"1x_h1": one_duck}}}
    rows = [row("reggaeton-fuego-lento", 0.6, True, 50, 50, 0.3, 0.35),
            row("dnb-liquid-jungle", 0.4, False, 50, 50, 0.2, 0.25),
            row("amapiano-vibez", 0.45, False, 50, 50, 0.4, 0.41),
            row("x", 0.7, True, 50, 50, 0.5, 0.5), row("y", 0.4, True, 50, 50, 0.5, 0.5),
            row("z", 0.8, True, 50, 5, 0.5, 0.5)]
    d = P.decide(rows)
    assert d["pumping_judged"] == 3 and d["sign_right"] == 2 and d["auroc_met"]   # z has too few B
    assert d["moving_bass_up"] == 3 and d["t3_met"] and d["build"]
    rows[2]["T3"]["ducked"]["1x_h1"] = 0.39
    assert not P.decide(rows)["build"]


# --- L2: the harness on synthetic audio ------------------------------------------------------------------------------------

_cache: dict = {}


def harness_table(name, tmp_path_factory):
    import rhythm_xref as X
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"pump_{name}")
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        pump = tmp / "pump.csv"
        run = X.load(X.harness(EXE, p, tmp / "r", [f"--pumping-dump={pump}"]))
        ev = P.kick_event_frames(run)
        ev_s = np.asarray(ev, float) / FPS
        k = np.asarray(truth.kicks, float)
        lag = float(np.median([ev_s[np.argmin(np.abs(ev_s - x))] - x for x in k]))   # the classes' (synthetic truth)
        _cache[name] = P.event_table(ev, P.read_dump(pump), k, lag, 2.0, len(run.f_rows) / FPS)
    return _cache[name]


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a12p_separates_and_the_rule_drops_bass_notes(tmp_path_factory):
    t = harness_table("A12p", tmp_path_factory)
    assert t["K_scored"] >= 50 and t["B_scored"] >= 20, t
    assert t["auroc"] >= 0.9, t
    assert t["pumps"] and t["precision_kept"] >= t["precision_all"] + 0.1, t
    assert t["recall_kept"] >= t["recall_all"] - 0.1, t


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a1_kicks_alone_keep_everything(tmp_path_factory):
    t = harness_table("A1", tmp_path_factory)
    assert t["kept_share"] == 1.0 and t["recall_kept"] == t["recall_all"], t


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a12_without_sidechain_the_gate_is_partial(tmp_path_factory):
    """The rule's limit, measured: on A12 (moving bass, no sidechain) the duck's AUROC is near 0.5 (M3's L2), and the
    gate still comes into force on part of it: it keeps at least 80% of the events and loses at most 20% of the
    recall, with no precision gain worth it (under 0.02)."""
    t = harness_table("A12", tmp_path_factory)
    assert abs(t["auroc"] - 0.5) <= 0.1, t
    assert t["kept_share"] >= 0.8 and t["recall_kept"] >= t["recall_all"] - 0.2, t
    assert t["precision_kept"] - t["precision_all"] < 0.02, t
