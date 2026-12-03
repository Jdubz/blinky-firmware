"""L2 tests of the phase 2 reference signals on synthetic audio with known truth
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.4-4.8). Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os

import numpy as np
import pytest

import phase2_study as P
import rhythm_ref as RR
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
_cache: dict = {}


def outputs(name, tmp_path_factory, extra=()):
    key = (name, tuple(extra))
    if key not in _cache:
        tmp = tmp_path_factory.mktemp(name.replace(":", "_"))
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        rows, pats, frames, acf = P.harness_outputs(EXE, p, tmp, "run", extra=extra)
        _cache[key] = (truth, rows, pats, frames, acf, P.run_signals(rows, pats, frames, acf))
    return _cache[key]


# --- 4.4 kick events -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A2", "A10"])
def test_kick_events_find_the_kicks(name, tmp_path_factory):
    truth, _, _, frames, _, sig = outputs(name, tmp_path_factory)
    # A kick in the first 0.1 s can't be picked: the picker's threshold needs 100 ms of history.
    sc = P.event_score(sig["ek"], np.asarray([k for k in truth.kicks if k >= 0.1]))
    assert sc["recall"] >= 0.98 and sc["precision"] >= 0.98, sc


def test_no_kick_events_on_hats_only(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A8", tmp_path_factory)
    assert len(sig["ek"]) == 0


def test_few_kick_events_on_noise(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A9", tmp_path_factory)
    assert len(sig["ek"]) < 6  # fewer than 1 per 10 s


def test_kick_events_are_unbiased(tmp_path_factory):
    """R3: the pattern bias must not change the events."""
    on = outputs("A1", tmp_path_factory)[5]["ek"]
    off = outputs("A1", tmp_path_factory, extra=("--onset-pattern-bias=0",))[5]["ek"]
    assert np.array_equal(on, off)


@pytest.mark.parametrize("name", ["A4", "A5", "A6"])
def test_high_events_find_the_snares(name, tmp_path_factory):
    """4.6's high-band events on the chip's signal (getHighFlux) at the chip's delta land on the snares. Hats share
    the band, so only recall is asked. Until 2026-12-03 the delta was the kick one (0.02) and they never fired."""
    truth, _, _, _, _, sig = outputs(name, tmp_path_factory)
    sc = P.event_score(sig["eh"], np.asarray([s for s in truth.snares if s >= 0.1]))
    assert len(sig["eh"]) > 0 and sc["recall"] >= 0.9, sc


# --- 4.5 S1 ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A2", "A3", "A4", "A6"])
def test_supervisor_holds_steady_material(name, tmp_path_factory):
    _, _, _, _, _, sig = outputs(name, tmp_path_factory)
    assert sig["switches"] == 0


def test_supervisor_tracks_the_tempo_step(tmp_path_factory):
    truth, _, _, _, _, sig = outputs("A2", tmp_path_factory)
    late = [d["L"] for d in sig["dec"] if d["t"] > 45 and d["L"]]
    assert late and RR.same_family(np.median(late), 60 / 132 * RR.FPS)


# --- 4.8 S5 ----------------------------------------------------------------------------------------------


def test_synchrony_high_on_steady(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A1", tmp_path_factory)
    late = [x[1] for x in sig["s5"] if x[0] > 15]
    assert np.mean(late) >= 0.9


def test_synchrony_sees_displaced_kicks_and_the_tracker_realigns(tmp_path_factory):
    """Kicks move 40 ms late at t0. The first kick events after t0 land about 40 ms after their predicted
    positions (S5's raw delta); the tracker's phase then follows them, so within a few seconds the raw delta is
    back near its earlier level. (dPhaseMs, an event average at eta 0.2, only reaches a fraction of a step that
    the tracker corrects this fast: phase 2, section 9.)"""
    truth, _, _, _, _, sig = outputs("A7", tmp_path_factory)
    t0, t1 = truth.sections
    raw = [(x[0], x[3] * 1000) for x in sig["s5"]]
    before = np.median([d for t, d in raw if t0 - 8 < t < t0])
    first = [d for t, d in raw if t0 < t < t0 + 1.0]
    hunting = [d for t, d in raw if t0 + 1 < t < t0 + 8]
    settled = np.median([d for t, d in raw if t1 - 6 < t < t1])
    assert max(first) - before >= 30.0, (before, first)
    # The tracker's phase then overshoots and hunts (20-60 ms early for several seconds, phase 2 section 9):
    # S5 must see it ...
    assert max(abs(d) for d in hunting) >= 20.0, hunting
    # ... and see it settle before the displaced section ends.
    assert abs(settled - before) <= 12.0, (before, settled)


# --- 4.7 S3 ----------------------------------------------------------------------------------------------


def reps(sig, lo, hi):
    return [x["rep"] for x in sig["s3"] if lo <= x["t"] < hi and np.isfinite(x["rep"])]


def test_repetition_high_on_steady(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A1", tmp_path_factory)
    assert np.mean(reps(sig, 15, 60)) >= 0.85


def test_repetition_remembers_through_a_breakdown(tmp_path_factory):
    truth, _, _, _, _, sig = outputs("A3", tmp_path_factory)
    back = truth.sections[1]
    near = [(round(x["t"], 2), round(x["period_f"], 2), x["remap"], round(x["rep"], 2) if np.isfinite(x["rep"]) else None)
            for x in sig["s3"] if back - 4 <= x["t"] < back + 6]
    fold = []  # the fold's own prediction after the return: does the tracker's phase still fit the kicks?
    k = np.asarray(truth.kicks)
    for start, period_s, pred, _, _ in sig["cycles"]:
        if back <= start < back + 4 and len(pred):
            fold.append(round(float(np.median(np.min(abs(k[:, None] - pred[None, :]), axis=0))), 3))
    assert np.mean(reps(sig, back, back + 4)) >= 0.7, {"cycles": near, "fold_nearest_kick_s": fold}


def test_repetition_drops_at_a_section_change(tmp_path_factory):
    truth, _, _, _, _, sig = outputs("A4", tmp_path_factory)
    ch = truth.sections[0]
    assert min(reps(sig, ch, ch + 4)) < 0.0


def test_fills_do_not_reset(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A5", tmp_path_factory)
    assert not any(x["reset"] for x in sig["s3"])


def test_repetition_survives_dropped_kicks(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A10", tmp_path_factory)
    assert np.mean(reps(sig, 15, 60)) >= 0.5
