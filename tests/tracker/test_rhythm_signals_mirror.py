"""Known-answer tests of the Python mirror of RhythmSignals.h (rhythm_signals_ref.py), no harness: the same cases as the
C++ units (tests/unit/test_rhythm_signals.cpp) for the 2026-12-04 parity fixes (docs/COUPLED_RHYTHM_PLAN_2026_12.md
4.5-4.7), each with a wrong variant that must fail (plan 3.3). The mirror is single precision in the firmware's order,
so these pin the boundaries as the chip computes them; L3 parity (test_rhythm_signals_parity.py) then holds the C++
to the mirror on the harness traces.
"""

import numpy as np
import pytest

import rhythm_signals_ref as M

F = M.F


def frame(r, f, kick=False):
    r.on_frame(f, 1.0 if kick else 0.0, 0.0, 20.0 if kick else 0.0)


# --- families and shares in single precision ---------------------------------------------------------------------


def check_float_families(same_family):
    assert same_family(F(25), F(26)) and not same_family(F(25), F(26.001))
    assert same_family(F(25), F(52)) and same_family(F(25), F(48)) and not same_family(F(25), F(52.01))
    assert same_family(F(104), F(25)) and not same_family(F(104.01), F(25))


def test_exact_4_percent_is_in_the_family_in_single_precision():
    """The chip's arithmetic (float32): |x - m y| <= 0.04 m y puts an exact 4% inside, as the double reference does."""
    check_float_families(M.same_family)
    assert M.fold_to(F(26), F(25)) == F(26)


def test_mutant_ratio_form_in_single_precision_fails():
    """|r / m - 1| <= 0.04f, the chip's form before 2026-12-04: each exact boundary fell wherever the rounding of r
    put it."""
    def ratio_form(a, b):
        a, b = F(a), F(b)
        r = a / b if a > b else b / a
        return bool(abs(r - F(1)) <= M.FAMILY_TOL or abs(r / F(2) - F(1)) <= M.FAMILY_TOL
                    or abs(r / F(4) - F(1)) <= M.FAMILY_TOL)
    with pytest.raises(AssertionError):
        check_float_families(ratio_form)


def exact_share(n30, rs=None):
    """45 decisions over 272 frames (full at the last), n30 of them 30, the rest 45: S1 called directly."""
    r = rs or M.RhythmSignals()
    frames = np.cumsum([1000] + [8] * 4 + [6] * 40)
    for f, g in zip(frames, [45.0] * (45 - n30) + [30.0] * n30):
        r._decide(int(f), F(g), False, True)
    return r


def test_exactly_60_percent_locks_on_the_chip():
    """27 of 45 locks (5 x 27 >= 3 x 45), 26 doesn't. The chip's `top >= 0.6f * n` rounded 0.6f * 45 to 27.000002."""
    assert exact_share(27).locked and not exact_share(26).locked
    assert F(0.6) * F(45) > 27


def test_mutant_float_share_fails(monkeypatch):
    class Old(M.RhythmSignals):
        def _decide(self, frame, g, reopen, evidence):
            # the share as the chip computed it before 2026-12-04, emulated by scaling the integer test
            orig = M.SHARE_NUM, M.SHARE_DEN
            M.SHARE_NUM, M.SHARE_DEN = float(F(0.6) * F(45)), 45
            try:
                super()._decide(frame, g, reopen, evidence)
            finally:
                M.SHARE_NUM, M.SHARE_DEN = orig
    assert not exact_share(27, Old()).locked
    with pytest.raises(AssertionError):
        assert exact_share(27, Old()).locked


# --- S1 at every decision cadence (plan 4.5) ------------------------------------------------------------------------


def lock_frame(every, cls=M.RhythmSignals):
    r = cls()
    for f in range(1250):
        frame(r, f, f % 30 == 0)
        if f % every == 0:
            r.on_decision(f, 30.0, [30] * 3, [0.5] * 3)
            if r.locked:
                return f
    return None


CADENCES = [3, 4, 5, 6, 7, 9, 10, 12, 15, 18, 19, 22, 24, 31, 62]


def test_s1_locks_at_every_decision_cadence():
    """acfPeriodMs 50-500 (3-31 frames; x2 with load shedding): S1 locks about 4.35 s after the first decision with
    evidence (the first kick event is at frame 30). Before 2026-12-04 it never locked at 3-5 frames (the 48-entry
    window spanned 235 frames < 272) nor at 15, 18, 19, 22, 24 (no entry within 0.15 s of the span's start)."""
    for c in CADENCES:
        f = lock_frame(c)
        assert f is not None and 300 <= f <= 30 + c + 272 + max(c, 10), (c, f)


def check_window_spans_t_switch(every):
    """After 10 s of decisions every `every` frames, the 48-entry window still reaches back to the start of the last
    T_switch: its oldest entry is at least 281.25 - 6 frames old, and every entry of the span is kept."""
    r = M.RhythmSignals()
    for f in range(625):
        frame(r, f, f % 30 == 0)
        if f % every == 0:
            r.on_decision(f, 30.0, [30] * 3, [0.5] * 3)
    last = r.win[-1][0]
    ages = [last - fr for fr, _ in r.win]
    assert max(ages) > float(M.T_SWITCH) - M.S1_MIN_GAP, (every, max(ages))


def test_window_spans_t_switch_at_every_cadence():
    for c in CADENCES:
        check_window_spans_t_switch(c)


def test_mutant_window_without_the_6_frame_rule_fails(monkeypatch):
    """Every decision read at acfPeriodMs 50 (3 frames): 48 entries span 141 frames, so the shares were over the
    last 2.3 s, not T_switch (and before 2026-12-04's run rule, S1 never locked there)."""
    monkeypatch.setattr(M, "S1_MIN_GAP", 0)
    with pytest.raises(AssertionError):
        check_window_spans_t_switch(3)


# --- S1's window through a re-open (plan 4.5) -----------------------------------------------------------------------


class DropOnReopen(M.RhythmSignals):
    def _decide(self, frame, g, reopen, evidence):
        super()._decide(frame, g, reopen, evidence)
        span = M.T_SWITCH / F(2) if reopen else M.T_SWITCH
        self.win = [(fr, gv) for fr, gv in self.win if F(frame - fr) <= span]


def switch_index(n_reopen, cls=M.RhythmSignals):
    """Locked at 30 (50 decisions 6 frames apart), then 45 with the re-open on for the first n_reopen decisions; a
    cycle boundary before each decision. The decision (counted from the change) at which the switch has applied."""
    r = cls()
    for i, (g, ro) in enumerate([(30.0, False)] * 50 + [(45.0, True)] * n_reopen + [(45.0, False)] * 60):
        f = 6 * (i + 1)
        r.on_cycle(f, 0.0, 30.0)
        r._decide(f, F(g), ro, True)
        if r.switches:
            return i - 50
    return None


def test_a_reopen_that_ends_keeps_the_older_entries():
    """The window halves while repPred has collapsed; the older entries count again when the re-open ends. A re-open
    of 17 decisions (shorter than the halved window's turnover) leaves the switch where no re-open puts it; one of 20
    switches during it. (A13 found the chip keeping them and the reference dropping them.)"""
    assert switch_index(17) == switch_index(0) == 38
    assert switch_index(20) == 20


def test_mutant_reopen_that_drops_the_older_entries_fails():
    assert switch_index(17, DropOnReopen) == 29
    with pytest.raises(AssertionError):
        assert switch_index(17, DropOnReopen) == switch_index(0, DropOnReopen)


# --- evidence and the event votes (plan 4.5, 4.6) -------------------------------------------------------------------


def agree_after_gap(gap):
    """A kick at frame 30 (the picker's first), then a decision `gap` frames later: is agree defined (evidence)?"""
    r = M.RhythmSignals()
    for f in range(31 + gap):
        frame(r, f, f == 30)
    r.on_decision(30 + gap, 30.0, [30] * 3, [0.5] * 3)
    return not np.isnan(r.agree)


def test_evidence_is_inclusive_at_125_frames():
    assert agree_after_gap(125) and not agree_after_gap(126)


def test_mutant_exclusive_evidence_fails(monkeypatch):
    monkeypatch.setattr(M, "EVIDENCE_FRAMES", 124)
    with pytest.raises(AssertionError):
        test_evidence_is_inclusive_at_125_frames()


def ring_edge(ring=M.EVENT_RING):
    """The 97 events of test_rhythm_ref.ring_edge_events through the pickers: the newest 96 vote 7, all 97 vote 9."""
    gaps = [9] + [3, 7] * 20 + [3, 9] * 20 + [3] * 15
    ev = list(np.cumsum([100] + gaps))
    r = M.RhythmSignals()
    r.kicks.size = ring
    for f in range(ev[-1] + 1):
        frame(r, f, f in ev)
    return r.kick_total, M.ioi_period([r.kicks], ev[-1])


def test_kick_vote_reads_the_newest_96_events():
    assert ring_edge() == (97, F(7))


def test_mutant_ring_of_32_or_unbounded_fails():
    assert ring_edge(10 ** 6)[1] == F(9)
    with pytest.raises(AssertionError):
        assert ring_edge(10 ** 6) == (97, F(7))
    with pytest.raises(AssertionError):
        assert ring_edge(32) == (97, F(7))


def vote_with_events(events, now):
    r = M.RhythmSignals()
    r.kicks.items = list(events)
    return M.ioi_period([r.kicks], now)


def test_ioi_window_and_interval_boundaries_on_the_chip():
    assert vote_with_events([0, 30, 60, 90, 120], 500) == 0     # the oldest exactly 500 frames old: out, 3 intervals
    assert vote_with_events([1, 31, 61, 91, 121], 500) == 30
    assert vote_with_events([0, 80, 160, 240, 320], 400) == 0   # an 80-frame interval (1.28 s): out
    assert vote_with_events([0, 79, 158, 237, 316], 400) == 79


def test_old_events_are_dropped_at_32768_frames():
    """The chip stores frames mod 65536; an event EVENT_KEEP (32768) frames old is dropped, and a jump that long in the
    frame clock drops them all, so no stored age is ambiguous. Nothing reads an event older than about 6 s."""
    r = M.RhythmSignals()
    frame(r, 0)
    for f in (30, 60):
        frame(r, f, True)
    frame(r, 30 + 32767)
    assert r.kicks.items == [30, 60]                             # 32767 frames old: kept
    frame(r, 30 + 32768)
    assert r.kicks.items == [60]
    frame(r, 60 + 32768 + 40000)
    assert r.kicks.items == [] and r.last_kick == 60


# --- S3's silence clock off the lock (plan 4.7) ---------------------------------------------------------------------


def repn_after_silence(silence_frames, cls=M.RhythmSignals):
    """Locked at 30 with a kick every 30 frames for 3000 frames; then `silence_frames` with no kicks, no decisions
    (no evidence: S1 holds) and the tracker's cycles at 45 (off the lock); then kicks and 30-frame cycles again.
    repN after each of the first three cycle calls back (the first scores the last cycle off the lock)."""
    r = cls()
    f = 0
    while f < 3000:
        frame(r, f, f % 30 == 0)
        if f % 6 == 0:
            r.on_decision(f, 30.0, [30] * 3, [0.5] * 3)
        if f % 30 == 0:
            r.on_cycle(f, 0.0, 30.0)
        f += 1
    assert r.locked and r.L == F(30)
    end = 3000 + silence_frames
    while f < end:
        frame(r, f)
        if (f - 3000) % 45 == 0:
            r.on_cycle(f, 0.0, 45.0)
        f += 1
    out = []
    while len(out) < 3:
        frame(r, f, (f - end) % 30 == 0)
        if (f - end) % 30 == 0:
            r.on_cycle(f, 0.0, 30.0)
            out.append(float(r.rep_n))
        f += 1
    return out, r.L


def test_s3_resets_after_30_s_of_silence_off_the_lock():
    """35 s (2190 frames) of silence with the cycles off the lock resets S3: the first cycle back sees empty counts
    (repN 0), the next one cycle's worth (1). 20 s freezes it: the counts are kept (about 100 cycles' worth)."""
    n, L = repn_after_silence(2190)
    assert np.isnan(n[0]) and n[1:] == [0.0, 1.0] and L == F(30), n   # the first scores an off-lock cycle: no repN
    assert min(repn_after_silence(1250)[0][1:]) > 50


def test_mutant_off_lock_without_the_silence_clock_fails(monkeypatch):
    monkeypatch.setattr(M.RhythmSignals, "_silence", lambda self, any_hit, period: False)
    with pytest.raises(AssertionError):
        test_s3_resets_after_30_s_of_silence_off_the_lock()


# --- S3's same lock is S1's, not its value (2026-12-08) ---------------------------------------------------------------


def repn_through_lock_drift(cls=M.RhythmSignals):
    """The C++ unit's case (testS3KeepsItsCountsThroughLockDrift): locked at 30 with a kick every 30 frames; then 8
    cycles of 29.4 with decisions at 29.4; inside the 8th, decisions at 30.0 then 30.6 carry S1's lock to 30.6 (4.1%
    off 29.4) with no switch, and 8 cycles of 30.6 follow, a kick at each start. Returns (repN after the last 29.4 cycle
    is scored, repN at the end, S1's switches, its lock)."""
    r = cls()
    f = 0
    while f < 3000:
        frame(r, f, f % 30 == 0)
        if f % 6 == 0:
            r.on_decision(f, 30.0, [30] * 3, [0.5] * 3)
        if f % 30 == 0:
            r.on_cycle(f, 0.0, 30.0)
        f += 1
    nxt, n, dec, out = 3000.0, 0, 29.4, []
    while n < 16:
        kick = f >= nxt
        frame(r, f, kick)
        per = 29.4 if n < 8 else 30.6
        if n == 8 and f >= nxt - 12.0:
            dec = 30.6 if f >= nxt - 6.0 else 30.0
        if f % 6 == 0:
            r.on_decision(f, dec, [30] * 3, [0.5] * 3)
        if kick:
            r.on_cycle(f, float(F(F(f) - F(nxt))), per)
            nxt += float(F(per))
            n += 1
            if n == 9:
                out.append(float(r.rep_n))
        f += 1
    return out[0], float(r.rep_n), r.switches, r.L


def test_s3_keeps_its_counts_through_lock_drift():
    """S1's lock drifts 30 -> 29.4 -> 30.6 with its in-family decisions and never switches: S3 keeps its counts (the
    same lock is the same switch count). Under the value rule (until 2026-12-08) 30.6 against the recorded 29.4 was a
    lock change and the counts reset (repN about 6)."""
    check_lock_drift(M.RhythmSignals)


def check_lock_drift(cls):
    a, b, sw, L = repn_through_lock_drift(cls)
    assert sw == 0 and L == F(30.6), (sw, L)
    assert a > 50 and b > 50, (a, b)


class _SameLockByValue(M.RhythmSignals):
    """The chip until 2026-12-08: the same lock was a value within the family tolerance of the one recorded."""

    def _follow_lock(self, lock_at_start, sw_at_start):
        super()._follow_lock(lock_at_start, sw_at_start)
        self.lock_value = F(lock_at_start) if lock_at_start > 0 else F(0)

    def _s3_remap(self, period, lock_at_start, sw_at_start):
        same = M.ratio_one(lock_at_start, self.lock_value) if lock_at_start > 0 and self.lock_value > 0 else False
        return super()._s3_remap(period, lock_at_start, self.lock_sw if same else self.lock_sw + 1)


def test_mutant_same_lock_by_value_fails():
    with pytest.raises(AssertionError):
        check_lock_drift(_SameLockByValue)


# --- the lock S3 follows: S1's lock in force at the cycle's start (2026-12-05) ---------------------------------------


class _LockAfterTheCall(M.RhythmSignals):
    """The chip until 2026-12-05: a cycle followed L after the call, locked or not."""

    def on_cycle(self, frame, back, period):
        super().on_cycle(frame, back, period)
        self.prev = self.prev[:3] + (self.L,) + self.prev[4:]


def no_lock_before_the_first_lock(cls=M.RhythmSignals):
    """The C++ unit's case: decisions at 45, the tracker's cycles at 30, kicks every 30 frames, 240 frames (S1 not
    locked yet): the cycles are scored."""
    r = cls()
    for f in range(240):
        frame(r, f, f % 30 == 0)
        if f % 6 == 0:
            r.on_decision(f, 45.0, [30] * 3, [0.5] * 3)
        if f % 30 == 0:
            r.on_cycle(f, 0.0, 30.0)
    return (not r.locked), not np.isnan(r.rep_pred)


def test_no_lock_before_the_first_lock():
    assert no_lock_before_the_first_lock() == (True, True)


def straddling_cycle(cls=M.RhythmSignals):
    """Locked at 45 at frame `at`; a cycle reported at `at`, 4 frames after its start, then one more, each with a kick
    (repPred needs one): the first is scored (it began before the lock), the second is off the lock."""
    r, at = cls(), None
    for f in range(1000):
        frame(r, f, f % 30 == 0)
        if f % 30 == 0 and f > 0:
            r.on_cycle(f, 0.0, 30.0)
        if f % 6 == 0:
            r.on_decision(f, 45.0, [30] * 3, [0.5] * 3)
            if r.locked:
                at = f
                break
    r.on_cycle(at, 4.0, 30.0)
    for f in range(at + 1, at + 27):
        frame(r, f, f == at + 10)
    r.on_cycle(at + 26, 0.0, 30.0)
    first = not np.isnan(r.rep_pred)
    for f in range(at + 27, at + 57):
        frame(r, f, f == at + 40)
    r.on_cycle(at + 56, 0.0, 30.0)
    return r.L, first, not np.isnan(r.rep_pred)


def test_cycle_started_before_the_lock_has_none():
    assert straddling_cycle() == (F(45), True, False)


@pytest.mark.parametrize("case", [no_lock_before_the_first_lock, straddling_cycle], ids=["prelock", "straddling"])
def test_mutant_lock_after_the_call_fails(case):
    with pytest.raises(AssertionError):
        assert case(_LockAfterTheCall) == case()


# --- a cycle cut short by the next start (2026-12-08, a code review; test_rhythm_signals.cpp's cases) ----------------


def _steady(r, upto=1500):
    for f in range(upto + 1):
        frame(r, f, f % 30 == 0)
        if f % 30 == 0:
            r.on_cycle(f, 0.0, 30.0)


def cut_short_cycle():
    """30-frame cycles (16 bins of 1.875 frames) with a kick on each start, no decisions (every cycle on the lock); the
    cycle from 1500 (kicks at 1500 and 1510) ends at 1520, when the next one is reported (a forward phase correction):
    20 frames heard, bins b with b x 1.875 < 20, so 0-10. Returns (the bins learned once each, the bins whose alpha
    grew, the bins untouched, scored, the next cycle's bin 0 hit)."""
    r = M.RhythmSignals()
    _steady(r)
    for f in range(1501, 1521):
        frame(r, f, f in (1510, 1520))
    a, b = list(r.alpha), list(r.beta)
    r.on_cycle(1520, 0.0, 30.0)
    da = [r.alpha[i] - a[i] for i in range(16)]
    db = [r.beta[i] - b[i] for i in range(16)]
    once = tuple(i for i in range(16) if da[i] + db[i] == 256)
    grew = tuple(i for i in range(16) if da[i] == 256)
    still = tuple(i for i in range(16) if da[i] == 0 and db[i] == 0)
    scored = not np.isnan(r.rep_pred)
    a0 = r.alpha[0]
    for f in range(1521, 1551):
        frame(r, f, f == 1550)
    r.on_cycle(1550, 0.0, 30.0)
    return once, grew, still, scored, r.alpha[0] == a0 + 256


def overlap_cycle():
    """The next start one frame early (span 29, 0.53 bin): every bin heard (15 x 1.875 < 29), and the kick at the next
    start (1529: rel 29 >= 29 - 1/2 bin) the next cycle's bin 0 alone. Returns the bins whose alpha grew."""
    r = M.RhythmSignals()
    _steady(r)
    for f in range(1501, 1530):
        frame(r, f, f == 1529)
    a = list(r.alpha)
    r.on_cycle(1529, 0.0, 30.0)
    return tuple(i for i in range(16) if r.alpha[i] - a[i] == 256)


def test_a_cycle_cut_short_learns_its_heard_bins():
    assert cut_short_cycle() == (tuple(range(11)), (0, 5), tuple(range(11, 16)), True, True)


def test_an_overlap_kick_is_learned_once():
    assert overlap_cycle() == (0,)


def test_heard_known_answers():
    """heardBins: ceil(span x nb / period) in Q8 frames, at most nb; the exact boundary (span 10 bins = 18.75 frames:
    bin 10 is at the next start, not before it) and one Q8 step past it."""
    assert M.heard(1500, 0.0, 30.0, 1520, 0.0, 16) == (F(20.0), 11)
    assert M.heard(1500, 0.0, 30.0, 1529, 0.0, 16) == (F(29.0), 16)
    assert M.heard(1500, 0.0, 30.0, 1530, 0.0, 16) == (F(30.0), 16)
    assert M.heard(1500, 0.0, 30.0, 1540, 0.0, 16) == (F(30.0), 16)    # a longer gap: a whole cycle, its period
    assert M.heard(1500, 0.0, 30.0, 1519, 0.25, 16)[1] == 10
    assert M.heard(1500, 0.0, 30.0, 1519, 0.24, 16)[1] == 11
    assert M.heard(1500, 0.5, 30.0, 1500, 0.5, 16)[1] == 0              # no time at all


@pytest.mark.parametrize("case", ["cut", "overlap"])
def test_mutant_whole_window_fails(case, monkeypatch):
    want = {"cut": cut_short_cycle, "overlap": overlap_cycle}[case]()
    monkeypatch.setattr(M, "HEARD_ONLY", False)
    got = {"cut": cut_short_cycle, "overlap": overlap_cycle}[case]()
    assert got != want


# --- the 2026-12-08 review: skipped cycles report no repN, Q falls at the call, L tracks at x2 ----------------------


def steady_locked(cls=M.RhythmSignals, upto=3000, g=30.0, start=0, r=None):
    """Kicks and 30-frame cycles from `start` to `upto`, decisions at g every 6 frames (the C++ drive())."""
    r = r or cls()
    for f in range(start, upto):
        frame(r, f, (f - start) % 30 == 0)
        if (f - start) % 6 == 0:
            r.on_decision(f, g, [30] * 3, [0.5] * 3)
        if (f - start) % 30 == 0:
            r.on_cycle(f, 0.0, 30.0)
    return r


def test_off_lock_cycles_report_no_repn():
    """The chip's testOffLockReportsNan: cycles off the lock (45 against 30) are skipped and report neither repPred nor
    repN."""
    r = steady_locked()
    assert not np.isnan(r.rep_pred) and not np.isnan(r.rep_n)
    for f in range(3000, 3300):
        frame(r, f, (f - 3000) % 30 == 0)
        if (f - 3000) % 6 == 0:
            r.on_decision(f, 30.0, [30] * 3, [0.5] * 3)
        if (f - 3000) % 45 == 0:
            r.on_cycle(f, 0.0, 45.0)
    assert np.isnan(r.rep_pred) and np.isnan(r.rep_n)


class _TrustFallsAtTheFrame(M.RhythmSignals):
    """Until 2026-12-08: the target fell at a cycle wrap, Q only at the next on_frame."""

    def _update_trust_target(self):
        q = self.trust
        super()._update_trust_target()
        self.trust = q


def trust_at_the_flat_pattern(cls=M.RhythmSignals):
    r = steady_locked(cls)
    assert r.trust > 0.3
    r.on_pattern([1.0] * 30)
    return r.trust


def test_trust_falls_at_the_call():
    """A flat pattern at a cycle wrap drops Q at once, before another frame runs (the frame's outputs read it)."""
    assert trust_at_the_flat_pattern() <= 1e-4


def test_mutant_trust_falling_at_the_next_frame_fails():
    with pytest.raises(AssertionError):
        assert trust_at_the_flat_pattern(_TrustFallsAtTheFrame) <= 1e-4


class _HoldsAtX2(M.RhythmSignals):
    """Until 2026-12-08: L tracked g at ratio 1 only and held its value at x2 and x4."""

    def _decide(self, frame, g, reopen, evidence):
        L = self.L
        super()._decide(frame, g, reopen, evidence)
        if self.locked and L > 0 and self.L != L and not M.ratio_one(g, L) and self.pending == 0:
            self.L = L


def lock_after_x2(cls=M.RhythmSignals):
    """The chip's testLockTracksTheTempoAtX2: locked at 30, then decisions at 58.8 (x2 of 29.4)."""
    r = steady_locked(cls)
    assert r.locked and r.L == F(30)
    steady_locked(upto=3600, g=58.8, start=3000, r=r)
    return r.L, r.switches


def test_lock_tracks_the_tempo_at_x2():
    assert lock_after_x2() == (F(F(58.8) * F(0.5)), 0)


def test_mutant_lock_held_at_x2_fails():
    with pytest.raises(AssertionError):
        assert lock_after_x2(_HoldsAtX2) == (F(F(58.8) * F(0.5)), 0)
