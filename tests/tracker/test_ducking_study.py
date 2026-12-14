"""Tests of M3, ducking after kicks against bass notes (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.15).

L0: synthetic band levels with known answers, no audio. L2: the host harness on the synthetic A12p (a kick-keyed duck on
the pad and the bass) and A12 (no sidechain); needs TRACKER_HARNESS=build/tracker_harness. Mutation checks (plan
3.3) run the study's own code with one part replaced.
"""

import math
import os

import numpy as np
import pytest

import ducking_study as D
import harness_lag as HL
import phase2_study as P2
import synth as S

FR = D.FRAME_S
DUR = 60.0


def frames_of(level_db_at, dur=DUR):
    """A frame dump (t, r0..r10) whose every band has the level level_db_at(t) (dB) in the frame ending at t."""
    n = int(dur / FR)
    fr = np.zeros(n, dtype=[("t", float)] + [(f"r{b}", float) for b in range(11)])
    fr["t"] = (np.arange(n) + 1) * FR
    lv = 10 ** (np.array([level_db_at(t - FR / 2) for t in fr["t"]]) / 20)
    for b in range(11):
        fr[f"r{b}"] = lv
    return fr


def duck(t, events, depth=6.0, start=0.050, stop=0.250):
    """depth dB down from start to stop after each of events."""
    return -depth if any(start <= t - e < stop for e in events) else 0.0


SPACING = 0.5
K_EV = np.arange(1.0, DUR - 1.0, 2 * SPACING)            # K and B alternate, 0.5 s apart
B_EV = K_EV + SPACING


def test_band_levels_read_the_dumps_raw_bands():
    fr = frames_of(lambda t: -20.0)
    for band in D.BANDS:
        assert np.allclose(D.band_level_db(fr, band), -20.0)
    assert D.BANDS["low"] == (0, 2) and D.BAND_EDGES[0:3] == [1, 3, 5]       # bins 1-4
    assert D.BANDS["pad"] == (3, 6) and D.BAND_EDGES[3:7] == [7, 10, 14, 20]  # bins 7-19


def test_a_6db_duck_reads_6db():
    """A duck that starts at the event and has returned before the window's last LATE_S (180 ms): dip 6 dB. (A duck
    still returning in the last LATE_S reads less: the dip is a separation score, not a depth estimate.)"""
    fr = frames_of(lambda t: duck(t, [10.0], start=0.0, stop=0.180))
    assert D.dip(fr["t"], D.band_level_db(fr, "pad"), 10.0) == pytest.approx(6.0, abs=0.01)


def test_dips_after_k_only_give_auroc_1():
    """A 6 dB dip 50-250 ms after each K event and none after B: every K dip (6) above every B dip (0)."""
    fr = frames_of(lambda t: duck(t, K_EV))
    r = D.analyze(fr, np.sort(np.r_[K_EV, B_EV]), K_EV, DUR, lag=0.0, t_min=0.0)
    for band in D.BANDS:
        assert r[band]["auroc"] == 1.0
        assert r[band]["k_median_db"] > 2.0 and r[band]["b_median_db"] == 0.0
    assert r["K"] == len(K_EV) and r["B"] == len(B_EV)


def test_no_dips_auroc_near_half():
    """Level noise only (1 dB per frame): the AUROC within three of its own sampling spread of 0.5."""
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1.0, int(DUR / FR) + 2)
    fr = frames_of(lambda t: noise[int(t / FR)])
    r = D.analyze(fr, np.sort(np.r_[K_EV, B_EV]), K_EV, DUR, lag=0.0, t_min=0.0)
    p = r["pad"]
    assert p["spread"] == pytest.approx(math.sqrt((p["scored_k"] + p["scored_b"] + 1) / (12 * p["scored_k"] * p["scored_b"])))
    assert abs(p["auroc"] - 0.5) <= 3 * p["spread"], (p["auroc"], p["spread"])


def test_dips_after_both_give_half():
    fr = frames_of(lambda t: duck(t, np.r_[K_EV, B_EV]))
    r = D.analyze(fr, np.sort(np.r_[K_EV, B_EV]), K_EV, DUR, lag=0.0, t_min=0.0)
    assert r["pad"]["auroc"] == 0.5


def test_a_decay_that_started_before_the_event_is_no_dip():
    """A note's natural decay (30 dB/s) that began 60 ms before the event and goes on: no return, no dip."""
    fr = frames_of(lambda t: 0.0 if t < 9.94 else -30.0 * (t - 9.94))
    assert D.dip(fr["t"], D.band_level_db(fr, "pad"), 10.0) == 0.0


def release_case():
    """An earlier kick's duck: -6 dB from 120 ms before the event to 20 ms after it, then back linearly to 0 dB at
    170 ms after: the event sits in someone else's duck."""
    def lv(t):
        u = t - 10.0
        if -0.120 <= u < 0.020:
            return -6.0
        if 0.020 <= u < 0.170:
            return -6.0 * (1 - (u - 0.020) / 0.150)
        return 0.0
    return frames_of(lv)


def test_the_release_of_an_earlier_duck_is_no_dip():
    """The level rises through the window from the ducked level the baseline holds: min(pre, late) is the ducked
    level, the trough is above it (the release has begun by 30 ms): no dip."""
    fr = release_case()
    assert D.dip(fr["t"], D.band_level_db(fr, "pad"), 10.0) == 0.0


def test_the_window_ends_at_the_next_event():
    """A B event 150 ms before a kick whose short duck (80 ms) starts at the kick and returns inside B's 300 ms: B's
    window ends at the kick, so the kick's duck isn't B's dip."""
    fr = frames_of(lambda t: duck(t, [10.15], start=0.0, stop=0.080))
    lv = D.band_level_db(fr, "pad")
    assert D.dip(fr["t"], lv, 10.0, next_onset=10.15) == 0.0
    assert D.dip(fr["t"], lv, 10.0) > 5.0                  # without the next event: the mistake the rule prevents


def lag_case():
    """Kicks every second, a bass pickup 70 ms before every other kick, all detected 30 ms late. Unaligned, a pickup
    (then 40 ms before its kick) would pass for a kick."""
    kicks = np.arange(2.0, DUR - 1.0, 1.0)
    pickups = kicks[::2] - 0.070
    events = np.sort(np.r_[kicks, pickups]) + 0.030
    return kicks, pickups, events


def test_a_known_30ms_lag_puts_the_events_back_and_the_classes_are_right():
    kicks, pickups, events = lag_case()
    fr = frames_of(lambda t: 0.0)
    r = D.analyze(fr, events, kicks, DUR, lag=0.030, t_min=0.0)
    assert r["lag_ms"] == 30.0
    assert r["K"] == len(kicks) and r["B"] == len(pickups)


# --- mutation checks ---------------------------------------------------------------------------------------------------


def test_mutant_b_as_all_events_fails_the_auroc_1_case(monkeypatch):
    monkeypatch.setattr(D, "b_mask", lambda is_k: np.ones(len(is_k), bool))
    fr = frames_of(lambda t: duck(t, K_EV))
    r = D.analyze(fr, np.sort(np.r_[K_EV, B_EV]), K_EV, DUR, lag=0.0, t_min=0.0)
    assert r["pad"]["auroc"] < 1.0


def test_mutant_baseline_running_past_the_event_fails_the_release_case(monkeypatch):
    """The baseline taken over the window too (to 300 ms after the event): it includes the recovered level, and the
    release reads as a dip."""
    monkeypatch.setattr(D, "pre_frames", lambda ft, onset: (ft > onset - D.PRE_S) & (ft <= onset + D.AFTER_S[1]))
    fr = release_case()
    assert D.dip(fr["t"], D.band_level_db(fr, "pad"), 10.0) > 1.0


def test_mutant_without_lag_alignment_fails_the_lag_case():
    """The same case with the events left on the harness clock (lag 0): a pickup, 40 ms before its kick, passes."""
    kicks, pickups, events = lag_case()
    r = D.analyze(frames_of(lambda t: 0.0), events, kicks, DUR, lag=0.0, t_min=0.0)
    assert r["B"] != len(pickups)


def test_decision_rule_counts_two_thirds_of_tracks_with_both_classes():
    def row(name, auroc, nk=20, nb=20):
        return {"track": name, "pad": {"auroc": auroc, "scored_k": nk, "scored_b": nb}}
    rows = [row("a", 0.7), row("b", 0.6), row("c", 0.4), row("d", 0.9, nb=3)]
    d = D.decide(rows)
    assert d["tracks"] == 3 and d["up"] == 2 and d["met"]                     # 2 >= ceil(2 x 3 / 3)
    assert not D.decide(rows[:1] + [row("c", 0.4), row("e", 0.5)])["met"]     # 0.5 is not "more": 1 of 3


# --- L2: the harness on synthetic audio --------------------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")
_cache: dict = {}


def harness(name, tmp_path_factory):
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(name)
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        rows, frames, _ = P2.harness_outputs(EXE, p, tmp, "run")
        ek = P2.kick_events(frames, P2.DEFAULT_DELTA_K)
        end = float(rows["t_ms"][-1] / 1000.0)
        lag = HL.searched(ek, truth.kicks, end, name)   # synthetic: exact truth, the detector's own lag
        _cache[name] = (truth, D.analyze(frames, ek, np.asarray(truth.kicks), end, lag))
    return _cache[name]


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a12p_pad_band_separates_kicks_from_bass_notes(tmp_path_factory):
    truth, r = harness("A12p", tmp_path_factory)
    assert r["pad"]["scored_k"] >= 50 and r["pad"]["scored_b"] >= 20, r["pad"]
    assert r["pad"]["auroc"] >= 0.9, r["pad"]["auroc"]


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a12_without_sidechain_doesnt_separate(tmp_path_factory):
    """Nothing ducks on A12. 0.66 since the kick delta follows the flux's peaks (2026-12-13): the weakest bass notes
    no longer fire (test_pumping_study's A12 test has the counts); A12p, which ducks, reads above 0.9."""
    truth, r = harness("A12", tmp_path_factory)
    assert r["pad"]["scored_k"] >= 50 and r["pad"]["scored_b"] >= 20, r["pad"]
    assert abs(r["pad"]["auroc"] - 0.5) <= 0.2, r["pad"]["auroc"]


def test_report_renders():
    fr = frames_of(lambda t: duck(t, K_EV))
    r = {"track": "x", **D.analyze(fr, np.sort(np.r_[K_EV, B_EV]), K_EV, DUR, lag=0.0, t_min=0.0)}
    text = D.report([r])
    assert "| x |" in text and "pad band: K dips more than B on 1 of 1 tracks" in text
