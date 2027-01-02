"""L2 of the on-chip RhythmSignals: the plan's per-scenario expectations (docs/COUPLED_RHYTHM_PLAN_2026_12.md
4.4-4.7, 4.10) asserted on the firmware's own outputs through the host harness (gate_support's check_* functions).

Where a check has a named wrong variant (plan 3.3) it is the firmware's own series edited (events shifted or dropped,
cycles held or off the beat, counts erased), never a Python replay of the chip's logic, and the check must fail on it.

A12 and A13 (synth.py, 2026-12-04) exist to show a failure: their tests require the failure to still be there.
Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os

import numpy as np
import pytest

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
_cache: dict = {}


def scenario(name, tmp_path_factory):
    """(Run, Series, truth) of the firmware on a synthetic scenario."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(name)
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        run = G.load(G.harness(EXE, p, tmp / "run"))
        _cache[name] = (run, G.series(run), truth)
    return _cache[name]


def bar_s(truth):
    return 4 * truth.beat_s


A5_BPM = 174.0
A5_BAR = 4 * 60.0 / A5_BPM
A5_FILLS = [(8 * k + 7) * A5_BAR for k in range(8) if (8 * k + 7) * A5_BAR < 60.0]   # synth.py: FILL when b % 8 == 7


def fails(fn, *a):
    with pytest.raises(G.Fail):
        fn(*a)


# --- 4.4 kick events -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A2"])
def test_kick_events_find_the_kicks_on_time(name, tmp_path_factory):
    _, s, truth = scenario(name, tmp_path_factory)
    G.check_kick_events(s.kicks, np.asarray(truth.kicks))
    # wrong variants: a picker two frames late; one that misses every tenth kick
    fails(G.check_kick_events, s.kicks + 2 * G.FRAME_S, np.asarray(truth.kicks))
    fails(G.check_kick_events, np.delete(s.kicks, np.arange(0, len(s.kicks), 10)), np.asarray(truth.kicks))


def test_kick_events_keep_up_with_dropped_kicks(tmp_path_factory):
    """A10: recall of the kicks present >= 0.98 (precision isn't asked: the plan doesn't)."""
    _, s, truth = scenario("A10", tmp_path_factory)
    G.check_kick_events(s.kicks, np.asarray(truth.kicks), precise=False)
    fails(G.check_kick_events, s.kicks[::2], np.asarray(truth.kicks), 0.98, False)


def test_bass_line_leaks_into_the_kick_events(tmp_path_factory):
    """A12: the firmware's kick events find the kicks, and bass notes fire them too (plan 3.2 A12). Wrong variant: a
    picker that fires only on the kicks, which no longer shows the failure the scenario exists for."""
    _, s, truth = scenario("A12", tmp_path_factory)
    G.check_bass_leak(s.kicks, np.asarray(truth.kicks), truth.others["bass"])
    only_kicks = np.asarray([k + 0.011 for k in truth.kicks if k >= 0.1])
    fails(G.check_bass_leak, only_kicks, np.asarray(truth.kicks), truth.others["bass"])


def test_no_kick_events_on_hats_only(tmp_path_factory):
    """A8: zero events."""
    _, s, _ = scenario("A8", tmp_path_factory)
    G.check_few_events(s.kicks, 60.0, 0)


def test_few_kick_events_on_noise(tmp_path_factory):
    """A9: fewer than 1 per 10 s."""
    _, s, _ = scenario("A9", tmp_path_factory)
    G.check_few_events(s.kicks, 60.0, 1)


# --- the tracker's cycles --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A6", "A13"])
def test_cycles_hold_the_beat_family(name, tmp_path_factory):
    """A6 (a half-time feel) and A13 (sparse breakbeat kicks): the cycles stay in the beat's family. Wrong variant: A13's
    old failure, cycles of 1.5 beats."""
    _, s, truth = scenario(name, tmp_path_factory)
    G.check_cycles_hold_the_family(s.cyc, truth.beat_s)
    fails(G.check_cycles_hold_the_family, [(*c[:3], 1.5 * truth.beat_s * G.FPS) for c in s.cyc], truth.beat_s)


def test_cycles_follow_the_tempo_step(tmp_path_factory):
    """A2: 128 -> 132 BPM at 30 s. Wrong variant: cycles that hold their first length."""
    _, s, truth = scenario("A2", tmp_path_factory)
    step = truth.sections[0]
    G.check_cycles_track_step(s.cyc, step, 128.0, 132.0)
    first = next(c[3] for c in s.cyc if c[0] >= 10.0)
    fails(G.check_cycles_track_step, [(*c[:3], first) for c in s.cyc], step, 128.0, 132.0)


# --- 4.7 S3 ----------------------------------------------------------------------------------------------


def test_repetition_high_on_steady(tmp_path_factory):
    """A1: repPred >= 0.9 on every cycle after 8 bars."""
    _, s, truth = scenario("A1", tmp_path_factory)
    G.check_rep_at_least(s.cyc, 8 * bar_s(truth), 0.9)


def test_repetition_survives_dropped_kicks(tmp_path_factory):
    """A10: repPred stays above 0.5 after 8 bars with 20% of the kicks dropped."""
    _, s, truth = scenario("A10", tmp_path_factory)
    G.check_rep_at_least(s.cyc, 8 * bar_s(truth), 0.5)


def test_repetition_remembers_through_a_breakdown(tmp_path_factory):
    """A3: back above 0.8 within 2 bars of the drums returning, with the counts kept."""
    _, s, truth = scenario("A3", tmp_path_factory)
    stop, back = truth.sections
    G.check_rep_back_after_breakdown(s.cyc, stop, back, bar_s(truth))


def test_repetition_drops_at_a_section_change_and_recovers(tmp_path_factory):
    """A4: below 0 within 2 bars of the change, then recovers."""
    _, s, truth = scenario("A4", tmp_path_factory)
    G.check_rep_drop_and_recovery(s.cyc, truth.sections[0], bar_s(truth), truth.duration)


def test_fills_do_not_reset_section_memory(tmp_path_factory):
    """A5: no drop of S3's counts across a fill while the cycle keeps its tempo."""
    _, s, _ = scenario("A5", tmp_path_factory)
    G.check_no_reset_at_fills(s.cyc, A5_FILLS, A5_BAR)
    # Erased counts fail it, at the same length and where the cycle doubles at the first fill.
    for k in (1.0, 2.0):
        erased = [(c[0], c[1], 0.0, c[3] * k) if c[0] >= A5_FILLS[0] else c for c in s.cyc]
        fails(G.check_no_reset_at_fills, erased, A5_FILLS, A5_BAR)
