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
    sc = P.event_score(sig["ek"], np.asarray(truth.kicks))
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
    late = [s for t, s, _ in sig["s5"] if t > 15]
    assert np.mean(late) >= 0.9


def test_synchrony_reports_displaced_kicks(tmp_path_factory):
    truth, _, _, _, _, sig = outputs("A7", tmp_path_factory)
    t0 = truth.sections[0]
    before = [d for t, _, d in sig["s5"] if t0 - 8 < t < t0]
    after = [d for t, _, d in sig["s5"] if t0 < t < t0 + 6]
    assert max(after) - np.median(before) >= 25.0


# --- 4.7 S3 ----------------------------------------------------------------------------------------------


def reps(sig, lo, hi):
    return [x["rep"] for x in sig["s3"] if lo <= x["t"] < hi and np.isfinite(x["rep"])]


def test_repetition_high_on_steady(tmp_path_factory):
    _, _, _, _, _, sig = outputs("A1", tmp_path_factory)
    assert np.mean(reps(sig, 15, 60)) >= 0.85


def test_repetition_remembers_through_a_breakdown(tmp_path_factory):
    truth, _, _, _, _, sig = outputs("A3", tmp_path_factory)
    back = truth.sections[1]
    assert np.mean(reps(sig, back, back + 4)) >= 0.7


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
