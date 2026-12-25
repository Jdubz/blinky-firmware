"""L2 of the on-chip RhythmSignals: the plan's per-scenario expectations (docs/COUPLED_RHYTHM_PLAN_2026_12.md
4.4-4.7, 4.10) asserted on the firmware's own outputs through the host harness (gate_support's check_* functions).

Where a check has a named wrong variant (plan 3.3) it is the firmware's own series edited (events shifted or dropped,
a lock held or doubled, counts erased), never a Python replay of the chip's logic, and the check must fail on it.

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


# --- named wrong variants: the firmware's series, edited ------------------------------------------------


def dec_with(s, L_of):
    """The firmware's decisions with the lock L replaced by L_of(index, decision)."""
    return [(d[0], d[1], L_of(i, d), d[3], d[4], d[5], d[6]) for i, d in enumerate(s.dec)]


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


# --- 4.5 S1 ----------------------------------------------------------------------------------------------


HOLDS = ["A1", "A4", "A6", "A11"]


@pytest.mark.parametrize("name", HOLDS)
def test_lock_holds_its_multiple(name, tmp_path_factory):
    """A1, A4 (same tempo across the section change), A6 (a half-time feel: the held multiple doesn't flip): zero
    switches, the lock never leaves its first value's ratio-1 neighbourhood, and on A6 it is in the beat's family."""
    _, s, truth = scenario(name, tmp_path_factory)
    G.check_holds(s.dec, truth.beat_s if name == "A6" else None)


def test_lock_holds_check_catches_no_supervisor(tmp_path_factory):
    """Wrong variant: no supervisor (the lock is today's decision g whenever there is one) fails the holds check on
    at least one of HOLDS (on A11, the two-bar pattern, the decision moves between two beats and one; on A1, A4 and A6
    it never leaves the beat, so there any lock holds. Until 2026-12-22 A4's decision moved to 1.5 beats at the
    change, and A4 was the case; since the bar candidates' own evidence it stays on the beat)."""
    caught = []
    for name in HOLDS:
        _, s, truth = scenario(name, tmp_path_factory)
        try:
            G.check_holds(dec_with(s, L_of=lambda i, d: d[1] if d[1] > 0 and d[3] else d[2]),
                          truth.beat_s if name == "A6" else None)
        except G.Fail:
            caught.append(name)
    assert caught, "the no-supervisor variant held on every scenario"


def test_lock_holds_through_the_breakdown(tmp_path_factory):
    """A3: zero switches through the 15 s breakdown. (The lock's value isn't held to its first one here: as the drums
    return the decisions re-acquire from 8% fast, and ratio-1 tracking follows them down to 28.08 frames, 4.1% off
    the beat, for about a second before returning: reported, not a plan expectation.)"""
    _, s, _ = scenario("A3", tmp_path_factory)
    G.check_holds_switches(s.dec)


def test_sparse_kicks_hold_the_beat_family(tmp_path_factory):
    """A13: the decision in the beat's family (the bar, from the syncopation-derived candidate at the exact 1.5-beat
    peak lag), S1 locking and holding it (plan 3.2 A13; until 2026-12-07 the stably wrong case, see
    check_sparse_kicks_hold_the_family). Wrong variant: the old failure, g and the lock at 1.5 beats."""
    _, s, truth = scenario("A13", tmp_path_factory)
    G.check_sparse_kicks_hold_the_family(s.dec, truth.beat_s)
    off = 1.5 * truth.beat_s * G.FPS
    wrong = [(d[0], off if d[1] > 0 else d[1], off if d[2] > 0 else d[2], d[3], d[4], d[5], d[6]) for d in s.dec]
    fails(G.check_sparse_kicks_hold_the_family, wrong, truth.beat_s)


def test_lock_follows_the_tempo_step_at_ratio_1(tmp_path_factory):
    """A2: 128 -> 132 BPM at 30 s, zero switches, the lock within 1% of the tempo in force and over 2% from the other.
    Wrong variants: a lock that doesn't track at ratio 1 (held at its first value); one that doubles at the step with
    no switch (a x2 jump, at another family multiple of the new tempo)."""
    _, s, truth = scenario("A2", tmp_path_factory)
    step = truth.sections[0]
    G.check_tracks_step(s.dec, step, 128.0, 132.0)
    first = next(d[2] for d in s.dec if d[3])
    fails(G.check_tracks_step, dec_with(s, L_of=lambda i, d: first if d[3] else d[2]), step, 128.0, 132.0)
    fails(G.check_tracks_step, dec_with(s, L_of=lambda i, d: 2 * d[2] if d[3] and d[0] >= step else d[2]), step,
          128.0, 132.0)


# --- 4.6 S2 ----------------------------------------------------------------------------------------------


def test_agree_is_one_on_steady_four_on_the_floor(tmp_path_factory):
    """A1: agree = 1 after the lock."""
    _, s, _ = scenario("A1", tmp_path_factory)
    G.check_agree_one(s.dec)


def test_agree_is_undefined_on_noise(tmp_path_factory):
    """A9: no votes with evidence, agree undefined. Until 2026-12-04 the chip reported about 0.3 on pink noise: the
    ACF decides a period there and its source votes clear the 0.05 floor. Agreement now needs kick events in the last
    2 s, as S1's decisions do."""
    _, s, _ = scenario("A9", tmp_path_factory)
    G.check_agree_undefined(s.dec)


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


def test_fills_fire_no_novelty_reset(tmp_path_factory):
    """A5: across each fill, no drop of S3's counts except the cross-family reset of an S1 switch (the test below
    allows none)."""
    _, s, _ = scenario("A5", tmp_path_factory)
    G.check_no_reset_at_fills(s.cyc, A5_FILLS, A5_BAR, True)


def test_fills_do_not_reset_section_memory(tmp_path_factory):
    """A5: no drop of S3's counts across a fill, whatever the cause (no lock change either). With A5's first snare (a
    differenced-noise burst with a 185 Hz body) the fills moved the tracker's period from 1.5 beats to 8 beats and back,
    S1 followed and each lock change reset S3; with the band-passed snare (synth.py, 2026-12-04) the lock holds."""
    _, s, _ = scenario("A5", tmp_path_factory)
    G.check_no_reset_at_fills(s.cyc, A5_FILLS, A5_BAR, False)
    # A length change doesn't excuse erased counts: the cycle changing family (x1.5) or doubling at the first fill,
    # repN falling to 0, with no switch.
    for k in (1.5, 2.0):
        erased = [(c[0], c[1], 0.0, c[3], c[4] * k) if c[0] >= A5_FILLS[0] else c for c in s.cyc]
        fails(G.check_no_reset_at_fills, erased, A5_FILLS, A5_BAR, False)


# --- 4.10 peakiness --------------------------------------------------------------------------------------


def test_peakiness_in_range_and_high_on_steady(tmp_path_factory):
    """At every cycle start in [0, 1 - 1/len], and >= 0.9 on A1 after 8 bars."""
    _, s, truth = scenario("A1", tmp_path_factory)
    G.check_peakiness(s.peak, 8 * bar_s(truth), 0.9)
