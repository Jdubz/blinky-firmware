"""L2 checks that the scenarios added for the test audit (docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.2, A12 and A13) put the
tracker in the failure they exist for. Needs the host harness: TRACKER_HARNESS=build/tracker_harness."""

import os

import numpy as np
import pytest

import phase2_study as P
import rhythm_ref as RR
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    cache = {}

    def get(name):
        if name not in cache:
            tmp = tmp_path_factory.mktemp(name)
            pcm, truth = S.scenario(name)
            p = tmp / "in.pcm"
            pcm.tofile(p)
            rows, cycles, frames, acf, reports = P.harness_run(EXE, p, tmp, "run")
            cache[name] = (truth, acf, P.run_signals(rows, cycles, frames, acf, reports))
        return cache[name]
    return get


def test_a12_bass_line_leaks_into_the_kick_events(run):
    """A12: the un-biased kick picker still finds the kicks, but bass notes between them fire it too, the precision
    loss phase 2 measured on reggaeton, amapiano and dnb-liquid. If this stopped failing the scenario would no longer
    exercise that case (or the picker would have learned to tell bass from kicks)."""
    truth, _, sig = run("A12")
    kicks = np.asarray([k for k in truth.kicks if k >= 0.1])
    sc = P.event_score(sig["ek"], kicks)
    assert sc["recall"] >= 0.95, sc
    assert sc["precision"] < 0.9, sc
    bass_only = [b for b in truth.others["bass"] if np.min(np.abs(kicks - b)) > 0.05]
    lat = (sc["latency_ms"] or 0.0) / 1000.0
    hit = [b for b in bass_only if np.min(np.abs(sig["ek"] - lat - b)) <= 0.05]
    assert len(hit) >= 0.2 * len(bass_only), (len(hit), len(bass_only))


def test_a13_sparse_kicks_hold_a_wrong_period(run):
    """A13: on sparse breakbeat kicks the period decision sits outside the beat's family most of the time, and S1
    locks that wrong family and holds it: the stably wrong case of plan section 9 (dubstep, dnb-energetic)."""
    truth, acf, sig = run("A13")
    beat_f = truth.beat_s * RR.FPS
    late = [d for d in sig["dec"] if d["t"] > 15]
    g_ok = [RR.same_family(d["g"], beat_f) for d in late if d["g"]]
    assert g_ok and np.mean(g_ok) < 0.5, np.mean(g_ok)
    locks = [d["L"] for d in late if d["L"]]
    assert locks and np.mean([RR.same_family(L, beat_f) for L in locks]) < 0.5
    assert sig["switches"] <= 1, sig["switches"]
