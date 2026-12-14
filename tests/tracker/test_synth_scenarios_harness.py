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
    exercise that case (or the picker would have learned to tell bass from kicks). Recall 0.87 since 2026-12-13:
    rhythm_signals_l2.check_bass_leak says which kicks it misses."""
    truth, _, sig = run("A12")
    kicks = np.asarray([k for k in truth.kicks if k >= 0.1])
    sc = P.event_score(sig["ek"], kicks)
    assert sc["recall"] >= 0.85, sc
    assert sc["precision"] < 0.9, sc
    bass_only = [b for b in truth.others["bass"] if np.min(np.abs(kicks - b)) > 0.05]
    lat = (sc["latency_ms"] or 0.0) / 1000.0
    hit = [b for b in bass_only if np.min(np.abs(sig["ek"] - lat - b)) <= 0.05]
    assert len(hit) >= 0.2 * len(bass_only), (len(hit), len(bass_only))


def test_a13_sparse_kicks_hold_the_beat_family(run):
    """A13: on sparse breakbeat kicks (steps 0, 6, 10) the kick train's ACF peaks at 1.5 beats; the syncopation-derived
    bar from that peak (#166: b = 2L/3, then 4b) puts the decision in the beat's family, and S1 locks it and holds it.
    Until 2026-12-07 the decision sat off the family (the stably wrong case of plan section 9) because the peak's lag
    was the rounded parabola vertex, 32 frames for a true 32.7: the derived bar was 84 against 87.2. With the exact lag
    (33) it is 88, ACF 0.88 (plan 11)."""
    truth, acf, sig = run("A13")
    beat_f = truth.beat_s * RR.FPS
    late = [d for d in sig["dec"] if d["t"] > 15]
    g_ok = [RR.same_family(d["g"], beat_f) for d in late if d["g"]]
    assert g_ok and np.mean(g_ok) >= 0.9, np.mean(g_ok)
    # L is the decision itself (g) until S1 locks, so the lock is checked first: held through the late window.
    assert late and np.mean([d["locked"] for d in late]) >= 0.9, np.mean([d["locked"] for d in late])
    locks = [d["L"] for d in late if d["locked"] and d["L"]]
    assert locks and np.mean([RR.same_family(L, beat_f) for L in locks]) >= 0.9
    assert sig["switches"] <= 1, sig["switches"]
