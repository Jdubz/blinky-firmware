"""L2 of the on-chip RhythmSignals: the plan's per-scenario expectations (docs/COUPLED_RHYTHM_PLAN_2026_12.md
4.4-4.7, 4.10) asserted on the firmware's own outputs through the host harness (rhythm_signals_l2.py). The phase 2 L2
tests (test_phase2_harness.py) assert them on the Python reference.

Every check also runs on a named wrong variant's series and must fail there (plan 3.3). The variants come from the
reference replays of rhythm_xref.py, which reproduce the firmware's outputs exactly (L3, test_rhythm_signals_reference.py),
with one rule broken.

A12 and A13 (synth.py, 2026-12-04) exist to show a failure: their tests require the failure to still be there. Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import contextlib
import os

import numpy as np
import pytest

import repetition as REP
import rhythm_ref as RR
import rhythm_signals_l2 as L
import rhythm_xref as X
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
        run = X.load(X.harness(EXE, p, tmp / "run"))
        _cache[name] = (run, L.series(run), truth)
    return _cache[name]


def bar_s(truth):
    return 4 * truth.beat_s


A5_BPM = 174.0
A5_BAR = 4 * 60.0 / A5_BPM
A5_FILLS = [(8 * k + 7) * A5_BAR for k in range(8) if (8 * k + 7) * A5_BAR < 60.0]   # synth.py: FILL when b % 8 == 7


# --- named wrong variants: series from the reference replays with one rule broken -------------------------


@contextlib.contextmanager
def patched(*pairs):
    saved = [(o, n, getattr(o, n)) for o, n, _ in pairs]
    try:
        for o, n, v in pairs:
            setattr(o, n, v)
        yield
    finally:
        for o, n, v in saved:
            setattr(o, n, v)


def s3_series(run, s, *patches):
    """The firmware's cycles with repPred/repN from repetition.Repetition under the patches."""
    with patched(*patches):
        ser = X.replay_section_memory(run)["series"]
    assert len(ser) == len(s.cyc)
    return [(c[0], a[1], a[2], c[3], c[4]) for c, a in zip(s.cyc, ser)]


def dec_with(s, L_of=None, agree_of=None):
    out = []
    for i, d in enumerate(s.dec):
        Lv = d[2] if L_of is None else L_of(i, d)
        ag = d[4] if agree_of is None else agree_of[i]
        out.append((d[0], d[1], Lv, d[3], ag, d[5], d[6]))
    return out


def fails(fn, *a):
    with pytest.raises(L.Fail):
        fn(*a)


# --- 4.4 kick events -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A2"])
def test_kick_events_find_the_kicks_on_time(name, tmp_path_factory):
    _, s, truth = scenario(name, tmp_path_factory)
    L.check_kick_events(s.kicks, np.asarray(truth.kicks))
    # wrong variants: a picker two frames late; one that misses every tenth kick
    fails(L.check_kick_events, s.kicks + 2 * L.FRAME_S, np.asarray(truth.kicks))
    fails(L.check_kick_events, np.delete(s.kicks, np.arange(0, len(s.kicks), 10)), np.asarray(truth.kicks))


def test_kick_events_keep_up_with_dropped_kicks(tmp_path_factory):
    """A10: recall of the kicks present >= 0.98 (precision isn't asked: the plan doesn't)."""
    _, s, truth = scenario("A10", tmp_path_factory)
    L.check_kick_events(s.kicks, np.asarray(truth.kicks), precise=False)
    fails(L.check_kick_events, s.kicks[::2], np.asarray(truth.kicks), 0.98, False)


def test_bass_line_leaks_into_the_kick_events(tmp_path_factory):
    """A12: the firmware's kick events find the kicks, and bass notes fire them too (plan 3.2 A12; the reference's
    test_synth_scenarios_harness.py asks the same of phase 2's picker). Wrong variant: a picker that fires only on the
    kicks, which no longer shows the failure the scenario exists for."""
    _, s, truth = scenario("A12", tmp_path_factory)
    L.check_bass_leak(s.kicks, np.asarray(truth.kicks), truth.others["bass"])
    only_kicks = np.asarray([k + 0.011 for k in truth.kicks if k >= 0.1])
    fails(L.check_bass_leak, only_kicks, np.asarray(truth.kicks), truth.others["bass"])


def test_no_kick_events_on_hats_only(tmp_path_factory):
    """A8: zero events. Wrong variant: events from the full-band SuperFlux picker (the presence picker) instead of
    the bass flux, which fires on the hats."""
    run, s, _ = scenario("A8", tmp_path_factory)
    L.check_few_events(s.kicks, 60.0, 0)
    sf = np.asarray([ins[3] for _, ins, _ in run.f_rows], float)
    fails(L.check_few_events, RR.pick_events(sf, 8.0, pre_avg=12, min_gap=2), 60.0, 0)


def test_few_kick_events_on_noise(tmp_path_factory):
    """A9: fewer than 1 per 10 s. Wrong variant: the bass picker without the music-presence gate (phase 2: about 50 a
    minute on pink noise at the fitted delta)."""
    run, s, _ = scenario("A9", tmp_path_factory)
    L.check_few_events(s.kicks, 60.0, 1)
    bass = np.asarray([ins[1] for _, ins, _ in run.f_rows], float)
    fails(L.check_few_events, RR.pick_events(bass, X.KICK_DELTA), 60.0, 1)


# --- 4.5 S1 ----------------------------------------------------------------------------------------------


HOLDS = ["A1", "A4", "A6", "A11"]


@pytest.mark.parametrize("name", HOLDS)
def test_lock_holds_its_multiple(name, tmp_path_factory):
    """A1, A4 (same tempo across the section change), A6 (a half-time feel: the held multiple doesn't flip): zero
    switches, the lock never leaves its first value's ratio-1 neighbourhood, and on A6 it is in the beat's family."""
    _, s, truth = scenario(name, tmp_path_factory)
    L.check_holds(s.dec, truth.beat_s if name == "A6" else None)


def test_lock_holds_check_catches_no_supervisor(tmp_path_factory):
    """Wrong variant: no supervisor (the lock is today's decision g whenever there is one) fails the holds check on
    at least one of HOLDS (on A11, the two-bar pattern, the decision moves between two beats and one; on A1, A4 and A6
    it never leaves the beat, so there any lock holds. Until 2026-12-22 A4's decision moved to 1.5 beats at the
    change, and A4 was the case; since the bar candidates' own evidence it stays on the beat)."""
    caught = []
    for name in HOLDS:
        _, s, truth = scenario(name, tmp_path_factory)
        try:
            L.check_holds(dec_with(s, L_of=lambda i, d: d[1] if d[1] > 0 and d[3] else d[2]),
                          truth.beat_s if name == "A6" else None)
        except L.Fail:
            caught.append(name)
    assert caught, "the no-supervisor variant held on every scenario"


def supervisor_switches_without_evidence_gate(run):
    """rhythm_ref.Supervisor fed the firmware's decisions and cycle boundaries, every decision taken as having kick
    events (the variant without the evidence gate): the decisions list with its switch counts."""
    sup = RR.Supervisor()
    out = []
    for kind, ins, o in run.trace:
        if kind == "C":
            sup.boundary()
        elif kind == "D":
            sup.decide(ins[0] / X.FPS, ins[1] if ins[1] > 0 else None, evidence=True)
            out.append((ins[0] / X.FPS, ins[1], sup.L or 0.0, sup.locked, o[X.O_AGREE], o[X.O_AGREE_L], sup.switches))
    return out


def test_lock_holds_through_the_breakdown(tmp_path_factory):
    """A3: zero switches through the 15 s breakdown. (The lock's value isn't held to its first one here: as the drums
    return the decisions re-acquire from 8% fast, and ratio-1 tracking follows them down to 28.08 frames, 4.1% off
    the beat, for about a second before returning: reported, not a plan expectation.) Wrong variant: a supervisor that
    doesn't ignore decisions without kick events."""
    run, s, _ = scenario("A3", tmp_path_factory)
    L.check_holds_switches(s.dec)
    fails(L.check_holds_switches, supervisor_switches_without_evidence_gate(run))


def test_sparse_kicks_hold_the_beat_family(tmp_path_factory):
    """A13: the decision in the beat's family (the bar, from the syncopation-derived candidate at the exact 1.5-beat
    peak lag), S1 locking and holding it (plan 3.2 A13; until 2026-12-07 the stably wrong case, see
    check_sparse_kicks_hold_the_family). Wrong variant: the old failure, g and the lock at 1.5 beats."""
    _, s, truth = scenario("A13", tmp_path_factory)
    L.check_sparse_kicks_hold_the_family(s.dec, truth.beat_s)
    off = 1.5 * truth.beat_s * X.FPS
    wrong = [(d[0], off if d[1] > 0 else d[1], off if d[2] > 0 else d[2], d[3], d[4], d[5], d[6]) for d in s.dec]
    fails(L.check_sparse_kicks_hold_the_family, wrong, truth.beat_s)


def test_lock_follows_the_tempo_step_at_ratio_1(tmp_path_factory):
    """A2: 128 -> 132 BPM at 30 s, zero switches, the lock within 1% of the tempo in force and over 2% from the other.
    Wrong variants: a lock that doesn't track at ratio 1 (held at its first value); one that doubles at the step with
    no switch (a x2 jump, at another family multiple of the new tempo)."""
    _, s, truth = scenario("A2", tmp_path_factory)
    step = truth.sections[0]
    L.check_tracks_step(s.dec, step, 128.0, 132.0)
    first = next(d[2] for d in s.dec if d[3])
    fails(L.check_tracks_step, dec_with(s, L_of=lambda i, d: first if d[3] else d[2]), step, 128.0, 132.0)
    fails(L.check_tracks_step, dec_with(s, L_of=lambda i, d: 2 * d[2] if d[3] and d[0] >= step else d[2]), step,
          128.0, 132.0)


# --- 4.6 S2 ----------------------------------------------------------------------------------------------


def test_agree_is_one_on_steady_four_on_the_floor(tmp_path_factory):
    """A1: agree = 1 after the lock. Wrong variant: x2 counted as disagreement (the chip's source-0 vote on A1 is two
    beats)."""
    run, s, _ = scenario("A1", tmp_path_factory)
    L.check_agree_one(s.dec)
    with patched((RR, "same_family", X._x1_family)):
        ser = X.replay_agreement(run)["series"]
    fails(L.check_agree_one, dec_with(s, agree_of=[a for _, a, _ in ser]))


def test_agree_is_undefined_on_noise(tmp_path_factory):
    """A9: no votes with evidence, agree undefined. Until 2026-12-04 the chip reported about 0.3 on pink noise: the
    ACF decides a period there and its source votes clear the 0.05 floor. Agreement now needs kick events in the last
    2 s, as S1's decisions do. Wrong variant: the chip before (agreement without the music gate, the reference's
    agreement on the same votes)."""
    run, s, _ = scenario("A9", tmp_path_factory)
    L.check_agree_undefined(s.dec)
    ungated = []
    for kind, ins, o in run.trace:
        if kind == "D":
            src = [float(ins[2 + k]) if (ins[5 + k] > 0.05 and ins[2 + k] > 0) else None for k in range(3)]
            ungated.append(RR.agreement(ins[1] if ins[1] > 0 else None, src))
    fails(L.check_agree_undefined, dec_with(s, agree_of=ungated))


# --- 4.7 S3 ----------------------------------------------------------------------------------------------


def test_repetition_high_on_steady(tmp_path_factory):
    """A1: repPred >= 0.9 on every cycle after 8 bars. Wrong variant: counts that forget with a 2 s half-life (the
    pre-phase-0 design), which never build up."""
    run, s, truth = scenario("A1", tmp_path_factory)
    L.check_rep_at_least(s.cyc, 8 * bar_s(truth), 0.9)
    lam = property(lambda self: 0.5 ** (self.cycle_s / 2.0))
    fails(L.check_rep_at_least, s3_series(run, s, (REP.Repetition, "lam", lam)), 8 * bar_s(truth), 0.9)


def test_repetition_survives_dropped_kicks(tmp_path_factory):
    """A10: repPred stays above 0.5 after 8 bars with 20% of the kicks dropped. Wrong variant: a dropped kick taken
    as silence (freeze and reset after one empty cycle)."""
    run, s, truth = scenario("A10", tmp_path_factory)
    L.check_rep_at_least(s.cyc, 8 * bar_s(truth), 0.5)
    fails(L.check_rep_at_least, s3_series(run, s, (REP, "FREEZE_S", 0.4), (REP, "FREEZE_MAX_S", 0.4)),
          8 * bar_s(truth), 0.5)


def test_repetition_remembers_through_a_breakdown(tmp_path_factory):
    """A3: back above 0.8 within 2 bars of the drums returning, with the counts kept. Wrong variant: a breakdown
    resets the counts instead of freezing them (the reset at 2 s instead of 30 s)."""
    run, s, truth = scenario("A3", tmp_path_factory)
    stop, back = truth.sections
    L.check_rep_back_after_breakdown(s.cyc, stop, back, bar_s(truth))
    fails(L.check_rep_back_after_breakdown, s3_series(run, s, (REP, "FREEZE_MAX_S", 2.0)), stop, back, bar_s(truth))


def test_repetition_drops_at_a_section_change_and_recovers(tmp_path_factory):
    """A4: below 0 within 2 bars of the change, then recovers. Wrong variant: no novelty partial reset, so the old
    section's counts keep predicting: it recovers more slowly, mean repPred over bars 1-4 after the change at least
    EARLY_GAIN below. (Until the accent's continuity prior, 2026-12-23, it never recovered: 0.06 over the last 10 s,
    the beat cycle's phase flipping on A4's breakbeat smeared its bins. With a steady phase S3 relearns either way,
    0.65 and 0.62 over the last 10 s, and the reset's effect is its speed: bars 1-4 0.54 against 0.46.)"""
    run, s, truth = scenario("A4", tmp_path_factory)
    L.check_rep_drop_and_recovery(s.cyc, truth.sections[0], bar_s(truth), truth.duration)
    early = lambda cyc: float(np.mean([v for t, v in L._scored(cyc, truth.sections[0] + bar_s(truth),
                                                                 truth.sections[0] + 5 * bar_s(truth))]))
    keep = s3_series(run, s, (REP, "NOVELTY_KEEP", 1.0))
    assert early(s.cyc) >= early(keep) + EARLY_GAIN, (early(s.cyc), early(keep))


EARLY_GAIN = 0.04   # half the reset's measured early gain on A4 (0.54 against 0.46, 2026-12-23)


def test_fills_fire_no_novelty_reset(tmp_path_factory):
    """A5: across each fill, no drop of S3's counts except the cross-family reset of an S1 switch (the test below
    allows none). Wrong variant: novelty that fires on one cycle below the average (plan: 0.3 for 2 cycles). It was
    0.1 below until the snap fix (plan 10 item 7); since, that variant fires across no fill on A5, the one at 0 across
    two (9.7 s and 53.8 s, run 47756848192)."""
    run, s, _ = scenario("A5", tmp_path_factory)
    L.check_no_reset_at_fills(s.cyc, A5_FILLS, A5_BAR, True)
    fails(L.check_no_reset_at_fills, s3_series(run, s, (REP, "NOVELTY_MARGIN", 0.0), (REP, "NOVELTY_CYCLES", 1)),
          A5_FILLS, A5_BAR, True)


def test_fills_do_not_reset_section_memory(tmp_path_factory):
    """A5: no drop of S3's counts across a fill, whatever the cause (no lock change either). With A5's first snare (a
    differenced-noise burst with a 185 Hz body) the fills moved the tracker's period from 1.5 beats to 8 beats and back,
    S1 followed and each lock change reset S3; with the band-passed snare (synth.py, 2026-12-04) the lock holds.
    Wrong variant: novelty that fires on one cycle below the average (as above)."""
    run, s, _ = scenario("A5", tmp_path_factory)
    L.check_no_reset_at_fills(s.cyc, A5_FILLS, A5_BAR, False)
    fails(L.check_no_reset_at_fills, s3_series(run, s, (REP, "NOVELTY_MARGIN", 0.0), (REP, "NOVELTY_CYCLES", 1)),
          A5_FILLS, A5_BAR, False)
    # A length change doesn't excuse erased counts: the cycle changing family (x1.5) or doubling at the first fill,
    # repN falling to 0, with no switch.
    for k in (1.5, 2.0):
        erased = [(c[0], c[1], 0.0, c[3], c[4] * k) if c[0] >= A5_FILLS[0] else c for c in s.cyc]
        fails(L.check_no_reset_at_fills, erased, A5_FILLS, A5_BAR, False)


# --- 4.10 peakiness --------------------------------------------------------------------------------------


def test_peakiness_in_range_and_high_on_steady(tmp_path_factory):
    """At every cycle start in [0, 1 - 1/len], and >= 0.9 on A1 after 8 bars. Wrong variant: normalized by the mean
    instead of the maximum (unbounded)."""
    run, s, truth = scenario("A1", tmp_path_factory)
    L.check_peakiness(s.peak, 8 * bar_s(truth), 0.9)
    pats = {}
    last = None
    for kind, ins, _ in run.trace:   # the pattern each cycle start sampled
        if kind == "P":
            last = ins
        elif kind == "C":
            pats[ins[0] / X.FPS] = last
    bad = [(t, X._peak_over_mean(pats[t]) if pats.get(t) else float("nan"), n) for t, _, n in s.peak]
    fails(L.check_peakiness, bad, 8 * bar_s(truth), 0.9)
