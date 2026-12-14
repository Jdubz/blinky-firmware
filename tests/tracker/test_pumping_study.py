"""L0/L1 for the pumping score's deciding measurement (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.19, L5), offline:
pumping_study.py. Written before the study is run on any review.

L0 (the measure on synthetic truth): precision above a dip threshold, when each event's dip is decided, the causal
evidence stream (an event counts until it is decided not to dip while pumping is in force), the event table on
synthetic band levels with known dips. L1 (the evidence rule's known answers): pumping in force from the recent
events' dips. L2 (the host harness, TRACKER_HARNESS): A12p (a kick-keyed duck) separates and the rule drops bass-note
events there; A1 (kicks alone) drops nothing, and A12 (no sidechain) shows the gate's limit. Mutants (plan 3.3) must fail.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import ducking_study as D
import pumping_study as P
import synth as S

FPS = 62.5
FR = D.FRAME_S
DUR = 60.0
EXE = os.environ.get("TRACKER_HARNESS")


def frames_of(level_db_at, dur=DUR):
    """A frame dump (t, r0..r10) whose every band has the level level_db_at(t) (dB) in the frame ending at t."""
    n = int(dur / FR)
    fr = np.zeros(n, dtype=[("t", float)] + [(f"r{b}", float) for b in range(11)])
    fr["t"] = (np.arange(n) + 1) * FR
    lv = 10 ** (np.array([level_db_at(t - FR / 2) for t in fr["t"]]) / 20)
    for b in range(11):
        fr[f"r{b}"] = lv
    return fr


def duck(t, events, depth=6.0, start=0.050, stop=0.200):
    return -depth if any(start <= t - e < stop for e in events) else 0.0


K_EV = np.arange(1.0, DUR - 1.0, 1.0)          # label clock: K every second, B half a second after each
B_EV = K_EV + 0.5
LAG = 0.03


# --- L0: the measure ---------------------------------------------------------------------------------------------------


def test_precision_above_known_answers():
    d = np.array([5.0, 4.0, 3.0, 2.0, 0.5, 0.0, np.nan])
    k = np.array([1, 1, 0, 1, 0, 0, 1], bool)
    assert P.precision_above(d, k, 0.0) == (3 / 5, 5)          # dipping at all (> 0): nan never counts
    assert P.precision_above(d, k, 1.0) == (3 / 4, 4)
    assert P.precision_above(d, k, 3.5) == (1.0, 2)
    assert P.precision_above(d, k, 9.0) == (None, 0)


def test_decision_frame_known_answers():
    """Decided when the dip's window has ended (the next event or 300 ms after the onset, on the label clock) and the
    frame holding its last centre has ended: (end + lag + half a frame) in frames, rounded up."""
    assert P.decision_frame(10.0, 10.5, 0.02) == math.ceil((10.3 + 0.02 + FR / 2) * FPS)
    assert P.decision_frame(10.0, 10.1, 0.02) == math.ceil((10.1 + 0.02 + FR / 2) * FPS)
    assert P.decision_frame(10.0, math.inf, 0.0) == math.ceil((10.3 + FR / 2) * FPS)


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


# --- L1: the evidence rule: drop a non-dipping event only while pumping is in force ----------------------------------------


def test_pumping_in_force_from_the_recent_dips():
    """In force while at least half of the last 32 decided, scored events dipped more than 1 dB; fewer than 32
    decided: not in force."""
    assert P.WINDOW == 32 and P.SHARE == (1, 2) and P.THETA_DB == 1.0
    assert P.in_force([2.0] * 16 + [0.0] * 16)                    # 16 of 32: in force
    assert not P.in_force([2.0] * 15 + [0.0] * 17)                # 15 of 32
    assert not P.in_force([2.0] * 31)                             # fewer than 32 decided
    assert P.in_force([0.0] * 40 + [2.0] * 16 + [0.0] * 16)       # only the last 32 count
    assert P.in_force([math.nan, 2.0] * 4 + [2.0] * 12 + [0.0] * 16)   # unscored ones don't count
    assert not P.in_force([1.0] * 32)                             # exactly 1 dB isn't a dip


def test_rejections_follow_the_rule():
    """Each event's rejection uses only the events decided before it (its own decision time): not in force -> kept;
    in force and dipping -> kept; in force and not dipping -> rejected; unscored -> kept."""
    ducks = [2.0] * 32 + [0.0, 3.0, math.nan, 0.5]
    dec = list(range(10, 10 * (len(ducks) + 1), 10))
    rej = P.rejections(ducks, dec)
    assert rej[:32] == [False] * 32
    assert rej[32:] == [True, False, False, True]
    assert P.rejections([0.0] * 36, dec) == [False] * 36              # never in force: nothing dropped


def test_rejections_use_only_earlier_decisions():
    """Decision order, not event order: an event decided earlier than a later-numbered one is counted first."""
    ducks = [0.0] + [2.0] * 32
    dec = [1000] + list(range(10, 330, 10))     # event 0 is decided last
    assert P.rejections(ducks, dec)[0] is True


def synthetic_table(depth=6.0):
    fr = frames_of(lambda t: duck(t, K_EV, depth=depth))
    ev_label = np.sort(np.r_[K_EV, B_EV])
    ev_frames = [int(round((t + LAG) * FPS)) for t in ev_label]
    return P.event_table(fr, ev_frames, K_EV, LAG, 0.0, DUR)


def test_event_table_on_synthetic_dips():
    """K events dip 6 dB, B events don't: AUROC 1; precision 0.5 for all events; the first 32 decided events (16 B)
    are kept before pumping is in force, every later B event is dropped, so precision kept = K / (K + 16); recall
    unchanged; the track pumps."""
    t = synthetic_table()
    assert t["auroc"] == 1.0
    assert math.isclose(t["precision_all"], 0.5, abs_tol=0.01)
    assert t["precision_above_1dB"] == 1.0
    assert t["pumps"] is True
    assert t["recall_kept"] == t["recall_all"] == 1.0
    assert t["B_kept"] == 16                         # B events among the first 32 decided (they alternate with K)
    assert t["K_kept"] == t["K"]
    assert math.isclose(t["precision_kept"], round(t["K"] / (t["K"] + 16), 3), abs_tol=1e-9)


def test_event_table_without_dips_keeps_everything():
    t = synthetic_table(depth=0.0)
    assert t["auroc"] == 0.5 and t["pumps"] is False
    assert t["kept_share"] == 1.0 and t["precision_kept"] == t["precision_all"]


def test_mutant_fixed_threshold_without_the_gate_fails():
    """Mutation: dropping every non-dipping event whether or not pumping is in force drops every event of a track
    without dips (fails the keep-everything test)."""
    orig = P.in_force
    P.in_force = lambda ducks: True
    try:
        with pytest.raises(AssertionError):
            test_event_table_without_dips_keeps_everything()
    finally:
        P.in_force = orig


def test_mutant_unscored_dropped_fails():
    orig = P.UNSCORED_KEPT
    P.UNSCORED_KEPT = False
    try:
        with pytest.raises(AssertionError):
            test_rejections_follow_the_rule()
    finally:
        P.UNSCORED_KEPT = orig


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
        run = X.load(X.harness(EXE, p, tmp / "r"))
        ev = P.kick_event_frames(run)
        ev_s = np.asarray(ev, float) / FPS
        k = np.asarray(truth.kicks, float)
        lag = float(np.median([ev_s[np.argmin(np.abs(ev_s - x))] - x for x in k]))
        _cache[name] = P.event_table(run.frames, ev, k, lag, 2.0, len(run.f_rows) / FPS)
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
    gate still comes into force on part of it: it keeps at least 75% of the events and loses at most 20% of the
    recall, with no precision gain worth it (under 0.05). The AUROC was 0.58 until the kick delta followed the flux's
    peaks (2026-12-13), 0.65 since, on 82 bass events: the weakest bass notes no longer fire."""
    t = harness_table("A12", tmp_path_factory)
    assert abs(t["auroc"] - 0.5) <= 0.2, t
    assert t["kept_share"] >= 0.75 and t["recall_kept"] >= t["recall_all"] - 0.2, t
    assert t["precision_kept"] - t["precision_all"] < 0.05, t
