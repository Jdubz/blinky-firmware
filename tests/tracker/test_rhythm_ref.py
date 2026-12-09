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
    """Feed (period) per decision at dt; a cycle boundary every boundaries_every s. Returns L per decision. A second
    call on the same supervisor continues its clock (time never runs backwards)."""
    t0 = getattr(sup, "_test_t", 0.0)
    out, t, nb = [], t0, t0 + boundaries_every
    for g in seq:
        t += dt
        while t >= nb:
            sup.boundary()
            nb += boundaries_every
        out.append(sup.decide(t, g, **kw))
    sup._test_t = t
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


def test_supervisor_tracks_a_tempo_step_at_ratio_two():
    """The same step with the decisions at twice the lock (the estimator on the bar's half): L keeps its multiple and
    follows the tempo, g moved onto it (plan 4.5). Until 2026-12-08 L held its value at x2 and x4 and went stale."""
    a, b = 60 / 128 * R.FPS, 60 / 132 * R.FPS
    s = R.Supervisor()
    out = run(s, [a] * 100 + [2 * b] * 100)
    assert s.switches == 0 and out[99] == a and out[-1] == R.fold_to(2 * b, a) == pytest.approx(b)


def test_mutant_supervisor_that_holds_within_the_family_fails():
    M = mutant_class(R.Supervisor, ("self.L = v                      # track the tempo within the family, at L's own multiple",
                                    "pass"))
    a, b = 60 / 128 * R.FPS, 60 / 132 * R.FPS
    s = M()
    out = run(s, [a] * 100 + [b] * 100)
    assert out[-1] != b      # test_supervisor_tracks_a_tempo_step_at_ratio_one catches it


def test_mutant_supervisor_that_holds_at_ratio_two_fails():
    """The rule until 2026-12-08: track at ratio 1 only, hold at x2 and x4."""
    M = mutant_class(R.Supervisor, ("v = fold_to(g, self.L) if m is not None else None",
                                    "v = g if m == 1.0 else None"))
    with pytest.raises(AssertionError):
        a, b = 60 / 128 * R.FPS, 60 / 132 * R.FPS
        s = M()
        out = run(s, [a] * 100 + [2 * b] * 100)
        assert s.switches == 0 and out[-1] == pytest.approx(b)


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


def test_signed_average_takes_the_clamped_error():
    """Errors beyond +-100 ms are clamped, not dropped: 200 events 150 ms late put dPhaseMs at +100 (it stayed at 0),
    and as many 150 ms early at -100; s goes to cos(pi) = -1 as before."""
    for sign in (1.0, -1.0):
        s = R.Synchrony()
        for _ in range(200):
            s.update(sign * 0.150)
        assert s.d_ms == pytest.approx(sign * 100.0, abs=1e-6) and s.s == pytest.approx(-1.0, abs=1e-6)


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


# --- exact boundaries (plan 4.5, 4.6; 2026-12-04): each defined once, inclusive or exclusive, and computed exactly ------


def check_family_boundaries(family_ratio=None, within=None):
    family_ratio, within = family_ratio or R.family_ratio, within or R.within
    assert within(26.0, 25.0) and not within(26.001, 25.0)        # exactly 4% is in
    assert family_ratio(25.0, 26.0) == 1.0 and family_ratio(25.0, 26.001) is None
    assert family_ratio(25.0, 52.0) == 2.0 and family_ratio(25.0, 48.0) == 2.0      # x2 +- 4% exactly
    assert family_ratio(25.0, 52.001) is None and family_ratio(25.0, 47.999) is None
    assert family_ratio(104.0, 25.0) == 4.0 and family_ratio(25.0, 104.001) is None  # x4 + 4% exactly


def test_family_boundary_is_inclusive_and_exact():
    """Exactly 4% (integer lags 26 and 25; 52, 48 and 104 against 25) is in the family. The cross-multiplied test
    computes it exactly in double here and in single precision on the chip (test_rhythm_signals_mirror.py)."""
    check_family_boundaries()
    assert R.fold_to(26.0, 25.0) == 26.0 and R.fold_to(13.0, 25.0) == 26.0


def test_mutant_exclusive_family_boundary_fails():
    with pytest.raises(AssertionError):
        check_family_boundaries(within=lambda x, y, tol=R.FAMILY_TOL: abs(x - y) < tol * y)


def test_mutant_ratio_family_test_fails():
    """|r / m - 1| <= tol, the form before 2026-12-04: in double, 26 / 25 - 1 is above 0.04, so an exact 4% was out
    here and in on the chip (float rounds 26 / 25 below 1.04)."""
    def ratio_form(a, b, tol=R.FAMILY_TOL):
        if not (a > 0 and b > 0):
            return None
        r = max(a, b) / min(a, b)
        return next((m for m in R.FAMILY if abs(r / m - 1.0) <= tol), None)
    with pytest.raises(AssertionError):
        check_family_boundaries(family_ratio=ratio_form)


def exact_share_frames(n_lock):
    """45 decisions spanning 272 frames (4 gaps of 8, 40 of 6): the window is full at the last one (272 >= 271.875)
    and holds all 45. n_lock of them are 30 (the rest 45)."""
    frames = np.cumsum([1000] + [8] * 4 + [6] * 40)
    return frames, [45.0] * (45 - n_lock) + [30.0] * n_lock


def lock_at_exact_share(n_lock, cls=None):
    s = (cls or R.Supervisor)()
    frames, gs = exact_share_frames(n_lock)
    for f, g in zip(frames, gs):
        s.decide(f / R.FPS, g)
    return s.locked


def test_exactly_60_percent_locks():
    """27 of 45 is exactly 60%: it locks (inclusive); 26 of 45 doesn't. The chip's 0.6f * 45 rounded to 27.000002, so
    until 2026-12-04 an exact 60% didn't lock there when it did here."""
    assert lock_at_exact_share(27) and not lock_at_exact_share(26)


def test_mutant_share_in_single_precision_fails(monkeypatch):
    """The chip before 2026-12-04: top >= 0.6f * n."""
    monkeypatch.setattr(R, "holds", lambda n, total, q=R.SHARE_Q: n >= float(np.float32(0.6) * np.float32(total)))
    with pytest.raises(AssertionError):
        test_exactly_60_percent_locks()


def test_mutant_strict_share_fails(monkeypatch):
    monkeypatch.setattr(R, "holds", lambda n, total, q=R.SHARE_Q: n * q[1] > q[0] * total)
    with pytest.raises(AssertionError):
        test_exactly_60_percent_locks()


def check_ioi_boundaries(ioi=None):
    ioi = ioi or R.ioi_period_frames
    # five events 30 frames apart, the oldest exactly 500 frames old: it is out, so four events (three intervals)
    assert ioi([0, 30, 60, 90, 120], 500) is None
    assert ioi([1, 31, 61, 91, 121], 500) == 30.0       # the oldest 499 frames old: in
    # an interval of exactly 80 frames is out, 79 is in
    assert ioi([0, 80, 160, 240, 320], 400) is None
    assert ioi([0, 79, 158, 237, 316], 400) == 79.0


def test_ioi_window_and_interval_boundaries():
    """The vote's window is (t - 8 s, t]: an event exactly 500 frames old is out. An interval of exactly IOI_MAX (80
    frames, 1.28 s: the ACF votes' longest beat lag) is out. On integer frames both are exact."""
    check_ioi_boundaries()


def test_mutant_inclusive_ioi_window_fails(monkeypatch):
    monkeypatch.setattr(R, "IOI_WINDOW_F", 501)
    with pytest.raises(AssertionError):
        check_ioi_boundaries()


def test_mutant_inclusive_ioi_max_fails(monkeypatch):
    monkeypatch.setattr(R, "IOI_MAX_F", 80.5)
    with pytest.raises(AssertionError):
        check_ioi_boundaries()


# --- S2's event rings (plan 4.6, 2026-12-04) ----------------------------------------------------------------------


def ring_edge_events():
    """97 events in 494 frames (all inside 8 s at the newest): the oldest interval is 9 frames, then twenty 7s,
    twenty 9s and fifty-five 3s (too short to count). All 96 intervals: 21 nines and 20 sevens, mode 9. The newest 96
    events: 20 each, a tie, which the shorter bin wins: 7."""
    gaps = [9] + [3, 7] * 20 + [3, 9] * 20 + [3] * 15
    return list(np.cumsum([100] + gaps))


def test_kick_vote_reads_the_newest_96_events():
    ev = ring_edge_events()
    assert len(ev) == R.EVENT_RING + 1 and ev[-1] - ev[0] < R.IOI_WINDOW_F
    assert R.ioi_period_frames(ev, ev[-1]) == 7.0
    assert R.ioi_period_frames(ev[1:], ev[-1]) == 7.0                   # 96 events: the ring doesn't bind
    assert R.ioi_period_frames(ev, ev[-1], ring=None) == 9.0            # the unbounded 8 s


def test_mutant_vote_over_the_unbounded_window_fails(monkeypatch):
    monkeypatch.setattr(R, "EVENT_RING", 10 ** 6)
    real = R.ioi_period_frames
    monkeypatch.setattr(R, "ioi_period_frames", lambda e, now, ring=R.EVENT_RING: real(e, now, ring))
    with pytest.raises(AssertionError):
        test_kick_vote_reads_the_newest_96_events()


def test_merged_ring_is_the_union_of_the_two_rings():
    kicks, highs = list(range(0, 300, 3)), [1, 2, 299, 300]       # 100 kicks: the newest 96 are 12..297
    m = R.merged_ring(kicks, highs, 299)
    assert m[0] == 1 and 9 not in m and 12 in m and m[-1] == 299 and len(m) == len(set(m))


# --- S1's window (plan 4.5, 2026-12-04) ------------------------------------------------------------------------------


def lock_time_at_cadence(every_frames, cls=None):
    """Decisions of 30 every `every_frames` frames: the time S1 locks (None: never in 20 s)."""
    s = (cls or R.Supervisor)()
    for k in range(1, int(20 * R.FPS / every_frames)):
        t = k * every_frames / R.FPS
        s.decide(t, 30.0)
        if s.locked:
            return t
    return None


CADENCES = [3, 4, 5, 6, 7, 9, 10, 12, 15, 18, 19, 22, 24, 31, 62]   # acfPeriodMs 50-500, and load shedding's x2


def test_s1_locks_at_every_decision_cadence():
    """acfPeriodMs is 50-500 ms (3-31 frames a decision; load shedding doubles it). At every cadence S1 locks once the
    run has lasted T_switch - 0.15 s: within one read decision of 4.35 s after the first. Before
    2026-12-04 "full" needed an entry within 0.15 s of the span's start, which spacings of 15, 18, 19, 22, 24 frames
    never give: S1 never locked there."""
    for c in CADENCES:
        t, t0 = lock_time_at_cadence(c), c / R.FPS
        read = c * math.ceil(6 / c)                 # the spacing S1 reads at: 6, 8, 10 frames for 3, 4, 5
        assert t is not None and t0 + 4.35 <= t <= t0 + 4.35 + read / R.FPS, (c, t)


def test_mutant_full_needing_an_entry_near_the_span_start_fails():
    class Old(R.Supervisor):
        """The pre-2026-12-04 fullness: the oldest entry in the span within 0.15 s of its start."""
        def decide(self, t, g, reopen=False, vote=None, evidence=True):
            span = self.t_switch / 2 if reopen else self.t_switch
            view = [tx for tx, _ in self.window if tx >= t - span]
            self.run_start = view[0] if view else t
            return super().decide(t, g, reopen, vote, evidence)
    assert lock_time_at_cadence(15, Old) is None
    with pytest.raises(AssertionError):
        for c in CADENCES:
            assert lock_time_at_cadence(c, Old) is not None


def test_s1_reads_at_most_one_decision_per_96_ms():
    """At acfPeriodMs 50 (3 frames) S1 reads every other decision: its window never holds more than 47 entries of the
    last T_switch, what the chip's 48-entry ring keeps."""
    s = R.Supervisor()
    worst = 0
    for k in range(1, 600):
        s.decide(k * 3 / R.FPS, 30.0)
        worst = max(worst, len(s.window))
    assert worst == 47


class DropOnReopen(R.Supervisor):
    """The pre-2026-12-04 reference: a re-open dropped the entries older than its half span, for good."""
    def decide(self, t, g, reopen=False, vote=None, evidence=True):
        L = super().decide(t, g, reopen, vote, evidence)
        span = self.t_switch / 2 if reopen else self.t_switch
        while self.window and self.window[0][0] < t - span:
            self.window.popleft()
        return L


def switch_after_short_reopen(n_reopen, cls=None):
    """Locked at 30 for 5 s; then 45 (another family), the first n_reopen decisions with the re-open on. A boundary
    before every decision. The time of the switch."""
    s, t = (cls or R.Supervisor)(), 0.0
    for g, ro in [(30.0, False)] * 50 + [(45.0, True)] * n_reopen + [(45.0, False)] * 60:
        t = round(t + 0.1, 10)
        s.boundary()
        s.decide(t, g, reopen=ro)
        if s.switches:
            return t
    return None


def test_a_reopen_that_ends_keeps_the_older_entries():
    """Plan 4.5: the window halves while repPred has collapsed; the decisions older than the half span stay and count
    again when it ends. A re-open of 1.7 s (shorter than the 1.8 s the halved window needs to turn over) then leaves
    the switch due 0.8 T_switch after the change, as with no re-open (5.1 + 3.6 s, applied at the next boundary). A
    re-open of 2.0 s switches during it."""
    assert switch_after_short_reopen(17) == switch_after_short_reopen(0) == 8.8
    assert switch_after_short_reopen(20) == 7.0


def test_mutant_reopen_that_drops_the_older_entries_fails():
    assert switch_after_short_reopen(17, DropOnReopen) == 7.6
    orig = R.Supervisor
    R.Supervisor = DropOnReopen
    try:
        with pytest.raises(AssertionError):
            assert switch_after_short_reopen(17, R.Supervisor) == 8.8
    finally:
        R.Supervisor = orig


# --- S2's source votes (plan 4.6, 2026-12-04) --------------------------------------------------------------------


def onset_train(beat, n=792, tail=0.5, hat=0.0):
    x = np.zeros(n)
    k = np.arange(0, n, beat)
    x[np.round(k).astype(int) % n] += 1.0
    if hat:
        x[np.round(k + beat / 2).astype(int) % n] += hat
    y = x + tail * np.roll(x, 1)
    return y - y.mean()


def grid_peak(x):
    """The pre-2026-12-04 chip's vote: pass 1's strongest local maximum on its 2-lag grid (lags 20..min(82, n/2 - 1),
    a peak above 0.05), parabolically refined (the harness's src*_lag_grid)."""
    x = np.asarray(x, float)
    e0, n = float(x @ x), len(x)
    acf = {k: float(x[:-k] @ x[k:]) / e0 for k in range(20, min(82, n // 2 - 1) + 1)}
    best, lag, prev, pp = 0.0, 0, 0.0, 0.0
    for k in range(20, min(82, n // 2 - 1) + 1, 2):
        v = acf[k]
        if prev > pp and prev > v and prev > 0.05 and 20 <= k - 2 <= 80:
            pk, st, den = k - 2, prev, pp - 2 * prev + v
            if abs(den) > 1e-10:
                d = 0.5 * (pp - v) / den
                if -1 < d < 1:
                    r = pk + int(round(d * 2))
                    pk = r if 20 <= r <= 80 else pk
                    st = prev - 0.25 * (pp - v) * d
            if st > best:
                best, lag = st, pk
        pp, prev = prev, v
    return lag, best


def check_best_beat_lag(fn):
    assert fn(onset_train(29.0))[0] == 29          # an odd beat lag
    assert fn(onset_train(31.0))[0] == 31
    assert fn(onset_train(64.0))[0] == 64
    rng = np.random.default_rng(7)
    smooth = np.convolve(rng.normal(size=900), np.ones(60) / 60, mode="valid")
    lag, r = fn(smooth - smooth.mean())
    assert lag == 20 and r > 0.4                     # still falling at the range's start: its edge is the maximum


def test_best_beat_lag():
    """An ACF source's vote is the largest normalized autocorrelation at any lag 20-80 (every lag, the range's edges
    included). A silent or constant source has none."""
    check_best_beat_lag(R.best_beat_lag)
    assert R.best_beat_lag(np.zeros(500)) == (0, 0.0)
    assert R.best_beat_lag(np.full(500, 1e-7)) == (0, 0.0)          # zero-lag energy below 1e-10
    lag, r = R.best_beat_lag(onset_train(29.0))
    assert r == pytest.approx(float(onset_train(29.0)[:-29] @ onset_train(29.0)[29:]) / float(onset_train(29.0) @ onset_train(29.0)))


def test_mutant_grid_peak_fails():
    """The chip's vote until 2026-12-04 (pass 1's grid peak): on a 29-frame beat it votes 58, on a 31-frame one 62."""
    assert grid_peak(onset_train(29.0))[0] == 58 and grid_peak(onset_train(31.0))[0] == 62
    with pytest.raises(AssertionError):
        check_best_beat_lag(grid_peak)
