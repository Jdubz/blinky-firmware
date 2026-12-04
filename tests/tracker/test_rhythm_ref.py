"""L1 known-answer tests for rhythm_ref.py (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.4-4.6, 4.8, 4.10), with mutation
checks: a named wrong variant must fail at least one test."""

import math

import numpy as np
import pytest

import rhythm_ref as R

# --- 4.4 picker ----------------------------------------------------------------------------------------


def test_impulses_give_events_at_their_frames():
    x = np.zeros(200)
    x[[20, 60, 100, 150]] = 1.0
    assert list(R.pick_events(x, 0.1)) == [20, 60, 100, 150]


def test_two_impulses_closer_than_the_gap_give_one_event():
    x = np.zeros(100)
    x[[40, 42]] = 1.0  # 32 ms apart
    assert list(R.pick_events(x, 0.1)) == [40]


def test_slow_ramp_and_noise_floor_give_no_events():
    assert len(R.pick_events(np.linspace(0, 1, 500), 0.05)) == 0
    rng = np.random.default_rng(0)
    assert len(R.pick_events(0.2 + 0.01 * rng.normal(size=2000), 0.1)) == 0


def test_picker_is_causal():
    rng = np.random.default_rng(1)
    x = rng.random(300)
    full = R.pick_events(x, 0.2)
    part = R.pick_events(x[:150], 0.2)
    assert list(full[full < 150]) == list(part)


# --- R5 families ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("a,b,m", [(30, 30, 1), (30, 60, 2), (120, 30, 4), (30, 31.1, 1), (30, 45, None),
                                   (30, 90, None), (30, 32, None)])
def test_family_ratio(a, b, m):
    assert R.family_ratio(a, b) == m


# --- 4.5 S1 supervisor ---------------------------------------------------------------------------------


def run(sup, seq, boundaries_every=0.5, dt=0.1, **kw):
    """Feed (period) per decision at dt; a cycle boundary every boundaries_every s. Returns L per decision."""
    out, t, nb = [], 0.0, boundaries_every
    for g in seq:
        t += dt
        while t >= nb:
            sup.boundary()
            nb += boundaries_every
        out.append(sup.decide(t, g, **kw))
    return out


def test_constant_period_locks_without_switches():
    s = R.Supervisor()
    out = run(s, [30.0] * 200)
    assert set(out) == {30.0} and s.switches == 0 and s.locked


def test_first_lock_waits_for_a_dominant_family():
    """No lock on the first decision: a family must hold LOCK_SHARE of a full window."""
    s = R.Supervisor(t_switch=4.5)
    run(s, [30.0, 45.0] * 30)            # 6 s split evenly: nothing dominates
    assert not s.locked
    run(s, [45.0] * 60)
    assert s.locked and R.same_family(s.L, 45.0)


def test_wrong_first_lock_recovers_under_flipping():
    """The phase 2 failure: raw decisions flipping among families. The family that holds most of the window
    takes over a wrong lock once the lock's family has nearly vanished."""
    rng = np.random.default_rng(5)
    s = R.Supervisor(t_switch=4.5)
    run(s, [45.0] * 60)                  # locks 45 (wrong)
    seq = [30.0 if rng.random() < 0.75 else (60.0 if rng.random() < 0.5 else 22.0) for _ in range(150)]
    run(s, seq)                          # 75% x1 of 30, the rest x2 (in family) or 22 (another family)
    assert R.same_family(s.L, 30.0) and s.switches == 1


def test_multiples_are_held_not_switched():
    s = R.Supervisor()
    out = run(s, [30.0, 60.0, 30.0, 120.0] * 50)
    after = out[60:]                     # once locked, one value is held whichever multiple g shows
    assert s.locked and len(set(after)) == 1 and s.switches == 0 and s.lock_support() == 1.0


def test_jitter_is_tracked():
    rng = np.random.default_rng(2)
    seq = list(30.0 * (1 + 0.03 * rng.uniform(-1, 1, 200)))
    s = R.Supervisor()
    out = run(s, seq)
    assert s.switches == 0 and out[-1] == seq[-1]


def test_short_disagreement_does_not_switch():
    s = R.Supervisor(t_switch=4.5)
    run(s, [30.0] * 50 + [45.0] * 30 + [30.0] * 50)  # 3 s of 1.5x: the lock's family keeps over LOCK_LOSE
    assert s.switches == 0 and s.L == 30.0


def test_held_disagreement_switches_at_a_boundary_not_before():
    s = R.Supervisor(t_switch=4.5)
    seq = [30.0] * 50 + [45.0] * 100
    t, nb, switched_at = 0.0, 0.7, None
    for g in seq:
        t += 0.1
        if t >= nb:
            if s.boundary() and switched_at is None:
                switched_at = round(nb, 2)
            nb += 0.7
        s.decide(t, g)
    assert s.switches == 1 and s.L == 45.0
    # 45 takes over when 30 falls below LOCK_LOSE of the 4.5 s window (about 3.6 s after the change at 5.0 s),
    # and applies at the next 0.7 s boundary.
    assert switched_at is not None and 5.0 + 0.8 * 4.5 - 0.2 <= switched_at <= 5.0 + 4.5 + 0.7
    assert abs(switched_at / 0.7 - round(switched_at / 0.7)) < 1e-6


def test_reopen_halves_t_switch_and_needs_it():
    fast, slow = R.Supervisor(t_switch=4.5), R.Supervisor(t_switch=4.5)
    seq = [30.0] * 50 + [45.0] * 30  # 3 s of 1.5x: enough for the halved window, not the full one
    run(fast, seq, reopen=True)
    run(slow, seq, reopen=False)
    assert fast.switches == 1 and slow.switches == 0


def switch_time(seq, boundary=0.7, **kw):
    """Feed decisions every 0.1 s, a cycle boundary every `boundary` s; the boundary where the lock changed family."""
    s = R.Supervisor(t_switch=4.5)
    t, nb, at = 0.0, boundary, None
    for g in seq:
        t += 0.1
        if t >= nb:
            if s.boundary() and at is None:
                at = round(nb, 2)
            nb += boundary
        s.decide(t, g, **kw)
    return at, s


@pytest.mark.parametrize("reopen", [False, True])
def test_switch_timing_follows_the_share_rule(reopen):
    """The switch is due when the challenger holds LOCK_SHARE and the lock's family is under LOCK_LOSE of the window,
    i.e. once 80% of the window has turned over: 0.8 T_switch after the change (3.6 s), or 0.8 T_switch/2 (1.8 s) when
    repetition has collapsed (re-open), and it applies at the next boundary. Never before."""
    span = 4.5 / 2 if reopen else 4.5
    at, s = switch_time([30.0] * 50 + [45.0] * 100, reopen=reopen)
    assert s.switches == 1 and s.L == 45.0
    due = 5.0 + (1 - R.LOCK_LOSE) * span
    assert due - 0.15 <= at <= due + 0.1 + 0.7, (at, due)


def test_supervisor_tracks_a_tempo_step_at_ratio_one():
    """A2 in decisions: 128 -> 132 BPM (3.1%) is the same family, so L follows g exactly (ratio 1), not held."""
    a, b = 60 / 128 * R.FPS, 60 / 132 * R.FPS
    s = R.Supervisor()
    out = run(s, [a] * 100 + [b] * 100)
    assert s.switches == 0 and out[-1] == b and out[99] == a


def test_votes_do_not_move_the_lock():
    """The vote takeover was removed (it ping-ponged against the decisions; mixed on the reviews): a stably
    wrong lock is flagged by S2's agreement, not acted on."""
    s = R.Supervisor(t_switch=4.5)
    run(s, [45.0] * 150, vote=30.0)
    assert R.same_family(s.L, 45.0) and s.switches == 0
    assert R.agreement(s.L, [30.0, 30.0, 30.0]) == 0.0


def mutant_class(cls, *edits):
    """A copy of cls with its methods' source edited (old, new), in rhythm_ref's namespace."""
    import inspect
    import textwrap
    src = textwrap.dedent(inspect.getsource(cls))
    for old, new in edits:
        assert old in src, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(R))
    exec(compile(src, f"<mutant {cls.__name__}>", "exec"), ns)
    return ns[cls.__name__]


def test_mutant_supervisor_that_holds_within_the_family_fails():
    M = mutant_class(R.Supervisor, ("self.L = g                      # track the tempo within the family", "pass"))
    a, b = 60 / 128 * R.FPS, 60 / 132 * R.FPS
    s = M()
    out = run(s, [a] * 100 + [b] * 100)
    assert out[-1] != b      # test_supervisor_tracks_a_tempo_step_at_ratio_one catches it


@pytest.mark.parametrize("mutant", ["x2_is_other_family", "switch_mid_cycle"])
def test_mutants_fail(mutant):
    if mutant == "x2_is_other_family":
        class M(R.Supervisor):
            def decide(self, t, g, reopen=False, vote=None, evidence=True):
                orig = R.FAMILY
                R.FAMILY = (1.0,)
                try:
                    return super().decide(t, g, reopen, vote, evidence)
                finally:
                    R.FAMILY = orig
        s = M()
        run(s, [30.0, 60.0] * 100)
        assert not (s.locked and s.lock_support() == 1.0)  # the multiples test would catch it
    else:
        class M(R.Supervisor):
            def decide(self, t, g, reopen=False, vote=None, evidence=True):
                out = super().decide(t, g, reopen, vote, evidence)
                self.boundary()  # applies at once
                return out
        s = M(t_switch=4.5)
        seq = [30.0] * 50 + [45.0] * 100
        t, first = 0.0, None
        for g in seq:
            t += 0.1
            s.decide(t, g)
            if s.L == 45.0 and first is None:
                first = t
        # It switches as soon as T_switch has passed, off the 0.7 s boundary grid the boundary test checks.
        assert min(abs(first - 0.7 * k) for k in range(20)) > 0.05


# --- 4.6 S2 agreement ----------------------------------------------------------------------------------


def test_ioi_period_four_on_the_floor_and_breakbeat():
    beat = 60 / 128
    ff = np.arange(0, 20, beat)
    assert R.ioi_period(ff, 19.9) == pytest.approx(beat, abs=0.005)
    step = 60 / 174 / 4
    bars = np.arange(0, 20, 16 * step)
    bb = np.sort(np.concatenate([bars, bars + 6 * step, bars + 10 * step]))
    p = R.ioi_period(bb, 19.9)
    assert p == pytest.approx(6 * step, abs=0.01) or p == pytest.approx(4 * step, abs=0.01)


def test_ioi_period_with_drops_and_swing():
    rng = np.random.default_rng(3)
    beat = 0.5
    ev = np.arange(0, 20, beat)
    ev = ev[rng.random(len(ev)) > 0.2]
    assert R.same_family(R.ioi_period(ev, 19.9) * R.FPS, beat * R.FPS)


def test_ioi_period_swing_at_60_percent():
    """Swing 60%: the off-beat 8th sits at 0.6 of the beat. A four-on-the-floor kick with a swung kick on the "and"
    of 4 keeps the beat as its mode (intervals 1, 1, 1, 0.6, 0.4 beats per bar). Swung 8ths alone have no beat-long
    interval: their mode is one of the two swing intervals, 0.6 or 0.4 beat (equal counts; which one wins depends on
    where the 8 s window starts), both out of the beat's family, so S2 counts such a vote as a disagreement."""
    beat = 0.5
    bars = np.arange(0, 20, 4 * beat)
    kicks = np.sort(np.concatenate([bars + i * beat for i in range(4)] + [bars + 3.6 * beat]))
    assert R.ioi_period(kicks, 19.9) == pytest.approx(beat, abs=0.008)
    eighths = np.sort(np.concatenate([np.arange(0, 20, beat), np.arange(0, 20, beat) + 0.6 * beat]))
    for t in (19.9, 19.7):
        p = R.ioi_period(eighths, t)
        assert min(abs(p - 0.4 * beat), abs(p - 0.6 * beat)) <= 0.008, p
        assert not R.same_family(p * R.FPS, beat * R.FPS)


def test_ioi_period_needs_evidence():
    assert R.ioi_period(np.array([1.0, 1.5, 2.0]), 2.0) is None


def check_agreement_family():
    assert R.agreement(30.0, [30.0, 60.0, 120.0]) == 1.0
    assert R.agreement(60.0, [30.0, 15.0, 60.0]) == 1.0


def test_mutant_agreement_counting_x2_as_disagreement_fails(monkeypatch):
    monkeypatch.setattr(R, "FAMILY", (1.0,))
    with pytest.raises(AssertionError):
        check_agreement_family()


def test_agreement_counts_family_and_skips_missing_votes():
    check_agreement_family()
    assert R.agreement(30.0, [30.0, 60.0, 120.0]) == 1.0
    assert R.agreement(30.0, [30.0, 30.0, 45.0]) == pytest.approx(2 / 3)
    assert R.agreement(30.0, [30.0, None, 45.0]) == 0.5
    assert math.isnan(R.agreement(30.0, [None, None]))
    assert math.isnan(R.agreement(None, [30.0]))


def test_majority():
    assert R.majority([30.0, 60.0, 45.0]) == 30.0
    assert R.majority([30.0, 45.0]) is None
    assert R.majority([None]) is None


# --- 4.8 S5 synchrony ----------------------------------------------------------------------------------


def check_cap(cls):
    s = cls()
    vals = []
    for _ in range(100):
        s.update(0.0)
        vals.append(s.s)
    assert max(vals) <= R.SYNC_CAP and s.s == pytest.approx(R.SYNC_CAP)


def test_on_time_events_reach_the_cap():
    check_cap(R.Synchrony)


def test_constant_offset_settles_at_its_cosine_and_reports_it():
    s = R.Synchrony()
    for _ in range(200):
        s.update(0.040)
    assert s.s == pytest.approx(math.cos(0.4 * math.pi), abs=1e-3)
    assert s.d_ms == pytest.approx(40.0, abs=1.0)


@pytest.mark.parametrize("spacing", [0.469, 0.300])
def test_random_events_settle_at_the_closed_form(spacing):
    rng = np.random.default_rng(4)
    s = R.Synchrony(eta=0.01)
    vals = []
    for i in range(20000):
        s.update(rng.uniform(-spacing / 2, spacing / 2))
        if i > 2000:
            vals.append(s.s)
    assert np.mean(vals) == pytest.approx(-(1 - 0.2 / spacing), abs=0.05)


def test_no_events_hold():
    """s and dPhaseMs change only on events: Synchrony keeps no clock, so the update after any gap depends only on
    the state the last event left. A fresh Synchrony set to that state gives the same next value, whatever passed
    between (the time-based leak mutant in test_phase2_study.py fails the same property through run_signals)."""
    s = R.Synchrony()
    for d in (0.01, 0.02, -0.005, 0.03):
        s.update(d)
    fresh = R.Synchrony(s=s.s, d_ms=s.d_ms, n=s.n)
    s.update(0.015)
    fresh.update(0.015)
    assert (s.s, s.d_ms) == (fresh.s, fresh.d_ms)
    assert set(vars(R.Synchrony())) == {"eta", "s", "d_ms", "n"}   # no hidden time state


def test_mutant_without_cap_fails_the_cap_test():
    M = mutant_class(R.Synchrony, ("self.s = min(SYNC_CAP, self.s - self.eta * (self.s - math.cos(math.pi * u)))",
                                   "self.s = self.s - self.eta * (self.s - math.cos(math.pi * u))"))
    with pytest.raises(AssertionError):
        check_cap(M)


# --- 4.10 peakiness ------------------------------------------------------------------------------------


def check_peakiness(fn):
    assert fn(np.zeros(10)) == 0.0
    assert fn(np.ones(10)) == 0.0
    p = np.zeros(20)
    p[0] = 1
    assert fn(p) == pytest.approx(1 - 1 / 20)
    two = np.zeros(20)
    two[[3, 11]] = 1
    assert fn(two) == pytest.approx(1 - 2 / 20)
    assert fn(0.4 * two) == pytest.approx(1 - 2 / 20)      # scale-free: (max - mean) / max


def test_peakiness():
    check_peakiness(R.peakiness)


def test_mutant_peakiness_without_the_max_fails():
    """1 - mean without dividing by the max: right only for a pattern already normalized to 1."""
    def mutant(p):
        p = np.asarray(p, float)
        return 0.0 if p.max() <= 0 or p.min() == p.max() else float(1 - p.mean())
    with pytest.raises(AssertionError):
        check_peakiness(mutant)


def test_decisions_without_evidence_hold_the_lock():
    """A3: in a breakdown the ACF still decides (x2, x3 periods from silence); without kick events those
    decisions must neither track nor build a challenger."""
    s = R.Supervisor(t_switch=4.5)
    t = 0.0
    for _ in range(30):
        t += 0.1
        s.decide(t, 30.0, evidence=True)
    for _ in range(150):          # 15 s of x3 decisions in silence
        t += 0.1
        s.decide(t, 90.0, evidence=False)
        s.boundary()
    assert s.L == 30.0 and s.switches == 0
    for _ in range(20):           # the music returns
        t += 0.1
        s.decide(t, 30.5, evidence=True)
    assert s.L == 30.5 and s.switches == 0


def test_families_do_not_chain_past_x4():
    fams = R.Supervisor._families([30.0, 60.0, 120.0, 240.0])
    assert max(f[1] for f in fams) == 3          # 240 is x8 of 30: its own family
    jitter = R.Supervisor._families([29.4, 30.0, 30.6, 30.9, 31.2])
    assert len(jitter) == 1                       # +-3% drift stays one family


def test_mutant_reopen_that_does_not_halve_fails():
    M = mutant_class(R.Supervisor, ("span = self.t_switch / 2 if reopen else self.t_switch", "span = self.t_switch"))
    orig = R.Supervisor
    R.Supervisor = M
    try:
        with pytest.raises(AssertionError):
            test_switch_timing_follows_the_share_rule(reopen=True)
    finally:
        R.Supervisor = orig
