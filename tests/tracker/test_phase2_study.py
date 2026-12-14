"""L0/L1 tests of phase2_study's pure helpers (no harness)."""

import numpy as np
import pytest

import confidence_study as C
import phase2_study as P
import rhythm_ref as RR


def test_t1_follows_the_period_in_force():
    dec_t = np.array([1.0, 2.0, 3.0])
    rows = np.array([0.5, 1.5, 2.5, 3.5])
    ok = P.t1_of(dec_t, [30.0, 45.0, 60.0], rows, beat_s=30.0 / 62.5)
    assert list(ok) == [False, True, False, True]  # nothing before the first decision; 45 is 1.5x


def test_flips_count_family_changes_only():
    t = list(np.arange(0, 61, 1.0))
    seq = [30.0] * 20 + [60.0] * 20 + [45.0] * 21   # x2 is no flip; to 1.5x is one
    assert P.flips_per_min(seq, t) == pytest.approx(1.0)


def test_event_score_removes_latency():
    kicks = np.arange(1.0, 20.0, 0.5)
    ev = kicks + 0.030
    sc = P.event_score(ev, kicks)
    assert sc["recall"] == 1.0 and sc["precision"] == 1.0 and sc["latency_ms"] == pytest.approx(30.0)
    sc2 = P.event_score(np.concatenate([ev, kicks[:10] + 0.25]), kicks)
    assert sc2["precision"] == pytest.approx(len(ev) / (len(ev) + 10), abs=1e-3)


def test_event_score_scores_only_the_labels_span():
    """Labels start after warm-up (prepare): events before it, the picker's genuine detections, are not false
    positives when the labels' span is given; without it they are."""
    kicks = np.arange(1.0, 40.0, 0.5)
    ev = kicks + 0.030
    post = kicks[kicks >= P.WARMUP_S]
    sc = P.event_score(ev, post, (P.WARMUP_S, 40.0))
    assert sc["recall"] == 1.0 and sc["precision"] == 1.0 and sc["latency_ms"] == pytest.approx(30.0)
    assert P.event_score(ev, post)["precision"] == pytest.approx(len(post) / len(ev), abs=1e-3)


def test_fit_delta_scores_inside_the_labels_span(monkeypatch):
    """fit_delta hands event_score each track's label span."""
    seen = []
    monkeypatch.setattr(P, "kick_events", lambda frames, d: np.zeros(0))
    monkeypatch.setattr(P, "event_score", lambda e, ref, span=None: (seen.append(span), {"f": 0.0})[1])
    P.fit_delta([{"stem": "a", "frames": None, "kicks": None, "snares": None, "end": 42.0}])
    assert seen and set(seen) == {(P.WARMUP_S, 42.0)}


def _frames(highflux, superflux, bands=0.0):
    n = len(highflux)
    names = ["t", "superflux", "highflux"] + P.HIGH_BANDS
    fr = np.zeros(n, dtype=[(k, float) for k in names])
    fr["t"] = np.arange(n) / 62.5
    fr["highflux"], fr["superflux"] = highflux, superflux
    for b in P.HIGH_BANDS:
        fr[b] = bands
    return fr


def test_high_events_read_the_chips_signal():
    """The chip's high-band picker runs on getHighFlux (the dump's highflux column) at its own scale: a snare at the
    median reviewed track's 99th percentile (0.006) over a 0.0001 floor fires at HIGH_DELTA; the band sum doesn't."""
    n, period = 1500, 30
    hit = (np.arange(n) % period) == period - 1
    fr = _frames(np.where(hit, 0.006, 0.0001), np.where(hit, 20.0, 0.0))
    ev = P.high_events(fr, P.DEFAULT_DELTA_H)
    assert len(ev) == hit.sum()
    assert len(P.high_events_preport(fr)) == 0       # the pre-port reference reads other columns


def test_high_delta_is_the_chips():
    """The study's default high delta, the mirror's and RhythmSignals.h's are one constant (and the kick one too)."""
    import re
    from pathlib import Path

    import rhythm_signals_ref as RSR
    h = (Path(__file__).resolve().parents[2] / "blinky-things/audio/RhythmSignals.h").read_text()
    chip = {k: float(re.search(rf"float {k} = ([0-9.e-]+)f;", h).group(1)) for k in ("KICK_DELTA", "HIGH_DELTA", "KICK_PEAK_WEIGHT")}
    assert P.DEFAULT_DELTA_H == RSR.HIGH_DELTA
    assert chip["HIGH_DELTA"] == pytest.approx(float(RSR.HIGH_DELTA), rel=1e-6)
    assert chip["KICK_DELTA"] == pytest.approx(float(RSR.KICK_DELTA), rel=1e-6)
    assert P.DEFAULT_DELTA_K == pytest.approx(float(RSR.KICK_DELTA), rel=1e-6)
    assert chip["KICK_PEAK_WEIGHT"] == P.RR.KICK_PEAK_WEIGHT == pytest.approx(float(RSR.KICK_PEAK_WEIGHT), rel=1e-6)
    assert P.HIGH_DELTA_GRID.min() <= chip["HIGH_DELTA"] <= P.HIGH_DELTA_GRID.max()


# --- run_signals end to end on synthetic tracker output (no harness) ------------------------------------------------


BEAT_S = 0.5
BEAT_F = BEAT_S * 62.5        # 31.25 frames
OTHER_F = 1.5 * BEAT_F         # another family


def synthetic_outputs(kicks, g_of, dur=40.0, src_r=0.0, src0_lag=None, cycle_of=None):
    """What harness_run would return for a tracker locked to a 0.5 s beat cycle: rows at 60 fps with the phase,
    the tracker's cycles (TrackerCycle, a peak at bin 0) and their reports, a frame dump with a bass-flux and SuperFlux impulse at each kick (the kick events
    and their presence gate), and a decision every 100 ms from g_of(t) (None = no valid decision). src0_lag/src_r: the
    first ACF source's own lag and its evidence (the others have none)."""
    t = np.arange(0.0, dur, 1 / 60)
    period = np.array([cycle_of(x) for x in t]) if cycle_of else np.full(len(t), BEAT_S)   # the tracker's cycle (s)
    rows = np.zeros(len(t), dtype=[("t_ms", float), ("phase", float)])
    rows["t_ms"], rows["phase"] = t * 1000.0, np.mod(np.concatenate([[0.0], np.cumsum(np.diff(t) / period[1:])]), 1.0)
    pat = np.zeros(31)
    pat[0] = 1.0
    n = int(dur * 62.5)
    names = ["t", "bassflux", "superflux", "highflux"] + P.HIGH_BANDS
    frames = np.zeros(n, dtype=[(k, float) for k in names])
    frames["t"] = np.arange(n) / 62.5
    fi = np.round(np.asarray(kicks) * 62.5).astype(int)
    fi = fi[(fi >= 0) & (fi < n)]
    frames["bassflux"][fi], frames["superflux"][fi] = 1.0, 20.0
    dt = np.arange(0.1, dur, 0.1)
    acf_names = ["apply_frame", "new_valid", "new_period_f"] + [f"src{s}_{k}" for s in range(3) for k in ("lag", "r")]
    acf = np.zeros(len(dt), dtype=[(k, float) for k in acf_names])
    acf["apply_frame"] = np.round(dt * 62.5)
    for i, x in enumerate(dt):
        g = g_of(float(x))
        acf["new_valid"][i], acf["new_period_f"][i] = (1, g) if g else (0, 0.0)
    acf["src0_lag"] = BEAT_F if src0_lag is None else src0_lag
    acf["src0_r"] = src_r
    # the tracker's reports of the same cycles (tracker_reports): at the frame the wrap falls in, `back` frames after it,
    # before that frame's decision (the chip advances the phase before it decides)
    reports = []
    for i in range(1, len(t)):
        if rows["phase"][i] < rows["phase"][i - 1]:
            w = (t[i] - rows["phase"][i] * period[i]) * 62.5
            f = int(np.ceil(w))
            reports.append((f, f - w, float(period[i] * 62.5), int((acf["apply_frame"] < f).sum())))
    cycles = [C.TrackerCycle(f, b, pf, pat, nd) for f, b, pf, nd in reports]
    return rows, cycles, frames, acf, reports


def first_switch(sig):
    return next((d["t"] for d in sig["dec"] if d["L"] and not RR.same_family(d["L"], BEAT_F)), None)


def beat_kicks(lo, hi, offset=0.0):
    return np.arange(lo, hi, BEAT_S) + offset


# s3_patterns' tests (the first wrapped row after an S3 cycle's start, from which score_windows rebuilt the start) went
# with it on 2026-12-06: S3's T3 now scores the tracker's own cycle reports (s3_cycles), with no rows in between.


def test_s3_cycles_are_the_tracker_reports_they_ran_on():
    """Each scored S3 cycle predicts its counts before it (p) at exactly the report it ran on (`i`): the same frame,
    back and period, so the same start as T3's own cycles; only the pattern differs."""
    sig = P.run_signals(*synthetic_outputs(beat_kicks(0.0, 20.0), lambda t: BEAT_F, dur=20.0))
    _, cycles, _, _, _ = synthetic_outputs(beat_kicks(0.0, 20.0), lambda t: BEAT_F, dur=20.0)
    s3c = P.s3_cycles(cycles, sig["s3"])
    assert len(s3c) == len(cycles) - 1 == len(sig["s3"])        # every cycle but the last, which never ends
    for c, x, ref in zip(s3c, sig["s3"], cycles):
        assert (c.frame, c.back, c.period_f) == (ref.frame, ref.back, ref.period_f)
        assert c.start == pytest.approx(x["t"], abs=1e-12)
        assert np.array_equal(c.pattern, x["p"])


def test_mutant_s3_cycles_one_report_late_fails():
    """S3's p placed on the next report (the cycle it is scored at, not the one it predicts) is a cycle late."""
    sig = P.run_signals(*synthetic_outputs(beat_kicks(0.0, 20.0), lambda t: BEAT_F, dur=20.0))
    _, cycles, _, _, _ = synthetic_outputs(beat_kicks(0.0, 20.0), lambda t: BEAT_F, dur=20.0)
    late = [cycles[x["i"] + 1]._replace(pattern=x["p"]) for x in sig["s3"]]
    assert all(abs(c.start - x["t"] - BEAT_S) < 0.02 for c, x in zip(late, sig["s3"]))


def test_reopen_reads_the_last_two_ended_cycles():
    """completed_reps: the last two cycles that have ended (s3 holds only those), an unscored one among them leaves
    fewer than two, so no re-open."""
    s3 = [{"rep": 0.9}, {"rep": -1.0}, {"rep": -0.5}, {"rep": -0.2}]
    assert P.completed_reps(s3) == [-0.5, -0.2]
    assert P.completed_reps(s3[:1]) == [0.9]
    assert P.completed_reps(s3[:3] + [{"rep": float("nan")}]) == [-0.5]


def test_s3_scores_a_cycle_when_it_ends_on_the_kicks_heard_by_then():
    """run_signals scores each cycle at the next report, so at every decision S1 reads only cycles that have ended:
    each scored cycle's end (the next report) is at or before the first decision that can read it."""
    sig = P.run_signals(*synthetic_outputs(beat_kicks(0.0, 20.0), lambda t: BEAT_F, dur=20.0))
    ends = [x["end"] for x in sig["s3"]]
    assert ends == sorted(ends) and all(x["end"] > x["t"] for x in sig["s3"])
    for d in sig["dec"]:
        readable = sig["s3"][:max(0, d["reports_before"] - 1)]
        assert all(x["end"] <= d["t"] + 1e-9 for x in readable)
    assert len(sig["s3"]) == len(sig["cycle_starts"]) - 1          # the last cycle hasn't ended


def short_cycle_hits(now):
    """A cycle starting at frame 100 (0.5 s nominal) that the tracker ended at frame 120 (a forward correction began
    the next one early); kicks at frames 100 and 125. Its hits on the kicks heard by `now`."""
    ek = np.array([100, 125]) / 62.5
    sm = P.SectionMemory(ek, None)
    sm.step((100 / 62.5 - 0.5, 0.5, None, None, BEAT_F), None, now=100)   # a cycle before, so the next one is scored
    x = sm.step((100 / 62.5, 0.5, None, None, BEAT_F), None, now=now)
    return x["n"], sm.rep.alpha.copy()


def test_s3_cycle_ending_early_doesnt_see_later_kicks():
    """The chip scores a cycle when the next is reported, on the kicks it has by then (RhythmSignals::scoreCycle): the
    kick at 125, inside the nominal span but after the end at 120, isn't this cycle's."""
    _, a = short_cycle_hits(now=120)
    _, a_all = short_cycle_hits(now=None)
    assert a.sum() < a_all.sum()                      # the late kick was learned only without the cutoff
    nb = len(a)
    assert a[0] > 0 and a[int(round(25 / 31.25 * nb))] == 0


def test_mutant_s3_seeing_kicks_after_the_end_fails(monkeypatch):
    """The reference until 2026-12-05 scored a cycle over its whole nominal span, at start + period."""
    real = P.SectionMemory.step
    monkeypatch.setattr(P.SectionMemory, "step", lambda self, c, L=None, now=None, rejected=None, **kw: real(self, c, L, None, rejected, **kw))
    with pytest.raises(AssertionError):
        test_s3_cycle_ending_early_doesnt_see_later_kicks()


def test_run_signals_reopens_when_repetition_collapses_with_events():
    """S1's re-open through run_signals: g moves to another family at 20 s. With the kicks scattered off the beat from
    the same moment (S3's repPred stays below 0, events present) the switch is due at 0.8 * T_switch/2 = 1.8 s after
    the change; with the kicks unchanged (no collapse) at 0.8 * T_switch = 3.6 s. Both apply at the next boundary."""
    g_of = lambda t: BEAT_F if t < 20.0 else OTHER_F  # noqa: E731
    rng = np.random.default_rng(4)
    late = beat_kicks(20.0, 40.0) + rng.uniform(0.1, 0.4, 40) * BEAT_S
    fast = P.run_signals(*synthetic_outputs(np.concatenate([beat_kicks(0.0, 20.0), late]), g_of))
    slow = P.run_signals(*synthetic_outputs(beat_kicks(0.0, 40.0), g_of))
    # the collapse the re-open reads: the cycles completed by the due time (20.0-22.0) all below 0
    rep_after = [x["rep"] for x in fast["s3_raw"] if 20.0 <= x["t"] < 22.0 and np.isfinite(x["rep"])]
    assert len(rep_after) == 4 and max(rep_after) < 0.0, rep_after
    tf, ts = first_switch(fast), first_switch(slow)
    assert tf is not None and 20.0 + 1.8 - 0.15 <= tf <= 20.0 + 2.25 + 0.6, tf
    assert ts is not None and 20.0 + 3.6 - 0.15 <= ts <= 20.0 + 4.5 + 0.6, ts
    assert fast["switches"] == slow["switches"] == 1


def test_lock_timeline_takes_a_switch_at_its_boundary():
    """A switch applies at a cycle boundary (Supervisor.boundary in the report), so the period in force (T1_sup's
    timeline) changes there, not at the next decision: besides every decision's lock the timeline has one entry per
    switch, at its report's frame time, with the new family's lock, no later than the first decision that holds it."""
    g_of = lambda t: BEAT_F if t < 20.0 else OTHER_F  # noqa: E731
    out = synthetic_outputs(beat_kicks(0.0, 40.0), g_of)
    sig = P.run_signals(*out)
    assert sig["switches"] == 1
    tl = sig["lock_timeline"]
    assert len(tl) == len(sig["dec"]) + 1 and [t for t, _ in tl] == sorted(t for t, _ in tl)
    t_sw = next(t for t, L in tl if L and not RR.same_family(L, BEAT_F))
    assert t_sw in {f / 62.5 for f, *_ in out[4]} and t_sw <= first_switch(sig)


def test_run_signals_ignores_decisions_without_events():
    """The evidence gate: g moves to another family for 10 s while the kicks stop (a breakdown): no switch, and the
    lock is back on the beat when they return. (A re-open needs events too, but a decision without events is dropped
    before the re-open could matter, so the evidence gate is what this tests.)"""
    g_of = lambda t: OTHER_F if 20.0 <= t < 30.0 else BEAT_F  # noqa: E731
    kicks = np.concatenate([beat_kicks(0.0, 20.0), beat_kicks(30.0, 40.0)])
    sig = P.run_signals(*synthetic_outputs(kicks, g_of))
    assert sig["switches"] == 0 and first_switch(sig) is None
    assert all(RR.same_family(d["L"], BEAT_F) for d in sig["dec"] if d["t"] > 6.0)


def test_agreement_is_undefined_without_events():
    """S2 needs music too (plan 4.6 L2, A9): with no kick events in the last 2 s, agree is nan even though the ACF
    source still votes above the floor and the decision is valid (room noise does both)."""
    kicks = np.concatenate([beat_kicks(0.0, 20.0), beat_kicks(30.0, 40.0)])
    sig = P.run_signals(*synthetic_outputs(kicks, lambda t: BEAT_F, src_r=0.5))
    silent = [d for d in sig["dec"] if 22.5 < d["t"] < 29.5]
    music = [d for d in sig["dec"] if 12.0 < d["t"] < 19.5]
    assert silent and all(d["votes"][0] == BEAT_F and d["g"] for d in silent)
    assert all(np.isnan(d["agree"]) and np.isnan(d["agree_lock"]) for d in silent)
    assert all(d["agree"] == 1.0 for d in music)


def test_mutant_agreement_without_the_music_gate_fails(monkeypatch):
    """The reference before 2026-12-04: agree from whatever votes clear the floor."""
    real = P.run_signals

    def ungated(*a, **k):
        out = real(*a, **k)
        for d in out["dec"]:
            d["agree"], d["agree_lock"] = RR.agreement(d["g"], d["votes"]), RR.agreement(d["L"], d["votes"])
        return out
    monkeypatch.setattr(P, "run_signals", ungated)
    with pytest.raises(AssertionError):
        test_agreement_is_undefined_without_events()


def test_mutant_without_the_evidence_gate_fails(monkeypatch):
    real = RR.Supervisor.decide
    monkeypatch.setattr(RR.Supervisor, "decide", lambda self, t, g, reopen=False, vote=None, evidence=True:
                        real(self, t, g, reopen, vote, True))
    with pytest.raises(AssertionError):
        test_run_signals_ignores_decisions_without_events()


@pytest.mark.parametrize("r,counted", [(0.06, True), (0.05, False), (0.0, False)])
def test_source_votes_need_evidence_above_0_05(r, counted):
    """S2's evidence floor: an ACF source votes only with r > 0.05. Here source 0 votes for another family: with r 0.06
    it lowers `agree` below 1; at 0.05 or below it is excluded and the kick votes agree (1)."""
    sig = P.run_signals(*synthetic_outputs(beat_kicks(0.0, 30.0), lambda t: BEAT_F, dur=30.0, src_r=r,
                                           src0_lag=OTHER_F))
    late = [d for d in sig["dec"] if d["t"] > 12.0]
    assert late
    if counted:
        assert all(d["votes"][0] == OTHER_F and d["agree"] < 1.0 for d in late)
    else:
        assert all(d["votes"][0] is None and d["agree"] == 1.0 for d in late)


def test_synchrony_holds_through_a_breakdown():
    """S5 changes only on events: across a 10 s gap in the kicks, the first update after it continues exactly from
    the state the last event before it left (Large & Jones's update, no decay in between)."""
    kicks = np.concatenate([beat_kicks(0.0, 20.0), beat_kicks(30.0, 40.0)]) + 0.020
    sig = P.run_signals(*synthetic_outputs(kicks, lambda t: BEAT_F))
    s5 = sig["s5"]
    i = next(j for j, x in enumerate(s5) if x[0] >= 29.0)
    (_, s_b, d_b, _), (_, s_a, d_a, delta) = s5[i - 1], s5[i]
    assert s5[i][0] - s5[i - 1][0] > 9.0                                     # the gap
    ref = RR.Synchrony(s=s_b, d_ms=d_b)
    ref.update(delta)
    assert (s_a, d_a) == pytest.approx((ref.s, ref.d_ms), abs=1e-12)
    assert s_b > 0.5


def test_mutant_synchrony_that_leaks_between_events_fails(monkeypatch):
    """A plausible wrong design: s decays toward 0 with the time since the last event."""
    seen = {"t": None}
    real_nearest = RR.nearest_offset

    def nearest(e, positions):
        seen["t"] = e
        return real_nearest(e, positions)

    class Leak(RR.Synchrony):
        def update(self, delta_s):
            if getattr(self, "_t", None) is not None:
                self.s *= np.exp(-(seen["t"] - self._t) / 2.0)
            self._t = seen["t"]
            super().update(delta_s)
    monkeypatch.setattr(RR, "nearest_offset", nearest)
    monkeypatch.setattr(RR, "Synchrony", Leak)
    with pytest.raises(AssertionError):
        test_synchrony_holds_through_a_breakdown()


def test_s3_online_follows_the_lock_like_the_batch():
    """run_signals builds the lock-following S3 online (each cycle scored when the next is reported, against its lock).
    The batch section_memory over the same cycles, locks and ends gives the same cycles: the online order adds no
    look-ahead and loses nothing."""
    g_of = lambda t: BEAT_F if t < 20.0 else OTHER_F  # noqa: E731
    cyc_of = lambda t: BEAT_S if t < 20.0 else 1.5 * BEAT_S  # noqa: E731
    rng = np.random.default_rng(4)
    kicks = np.concatenate([beat_kicks(0.0, 20.0), np.sort(rng.uniform(20.0, 40.0, 40))])
    sig = P.run_signals(*synthetic_outputs(kicks, g_of, cycle_of=cyc_of))
    sm = P.SectionMemory(sig["ek"], P.S3_T_HALF)
    batch = [sm.step((x["t"], x["period_f"] / 62.5, None, None, x["period_f"]), x["L"], now=int(round(x["end"] * 62.5)))
             for x in sig["s3"]]
    assert [(x["t"], x["remap"]) for x in batch] == [(x["t"], x["remap"]) for x in sig["s3"]]
    assert np.allclose([x["rep"] for x in batch], [x["rep"] for x in sig["s3"]], equal_nan=True)
    assert any(x["remap"] == "off-lock" for x in sig["s3"])

def lock_steps_case():
    """S3 across in-family steps of the tracker's cycle with S1's lock at 30 frames (plan 4.7: a lock change remaps
    within the family and resets across it; here the lock doesn't change): 100 cycles of 30, then 8 of 61.5 (x2, 2.5%
    long: A3's breakdown held 60 for 2 x 29.3) and 8 of 29.25 (x1, 2.5% short), the kicks on the cycles. 61.5 against
    2 x 29.25 is 5% off: comparing a new cycle with S3's own last one (the rule until 2026-12-07) resets at the 29.25s.
    The C++ twin: test_rhythm_signals.cpp, testS3RemapFollowsTheLock."""
    fps = RR.FPS
    pers = [30.0] * 100 + [61.5] * 8 + [29.25] * 8
    starts = np.concatenate([[0.0], np.cumsum(pers)[:-1]])
    # the kicks follow the cycles (one at each start, and mid-cycle on the 61.5s): nothing drifts, no novelty event
    kicks = np.sort(np.concatenate([starts, starts[100:108] + 61.5 / 2, [starts[-1] + 29.25]])) / fps
    sm = P.SectionMemory(kicks, P.S3_T_HALF)
    return [sm.step((st / fps, p / fps, None, None, p), 30.0) for st, p in zip(starts, pers)]


def test_s3_remaps_against_the_lock():
    out = lock_steps_case()
    assert [x["remap"] for x in out[100:]] == ["remap"] + ["same"] * 7 + ["remap"] + ["same"] * 7, \
        [x["remap"] for x in out[100:]]
    assert out[107]["n"] > 20 and out[-1]["n"] > 20, (out[107]["n"], out[-1]["n"])


def test_mutant_remap_against_its_own_cycle_fails(monkeypatch):
    """The rule until 2026-12-07: the remap ignores the lock (no lock multiple), so 29.25 is compared with 61.5."""
    monkeypatch.setattr(P.REP, "lock_multiple", lambda *a, **k: 0.0)
    with pytest.raises(AssertionError):
        test_s3_remaps_against_the_lock()


class _Sup:
    def __init__(self, L, locked, switches=0):
        self.L, self.locked, self.switches = L, locked, switches


def test_cycle_lock_known_answers():
    """The lock S3 follows for a cycle (cycle_lock_of): S1's lock after the report's boundary, none before the first
    lock, none for a cycle that started before the decision S1 first locked at (frame 300 here)."""
    assert P.cycle_lock_of(_Sup(40.0, False), None, 250.0) is None      # L follows g before the first lock
    assert P.cycle_lock_of(_Sup(31.0, True), 300, 296.0) is None        # began 4 frames before the lock
    assert P.cycle_lock_of(_Sup(31.0, True), 300, 300.0) == 31.0        # began at the lock's decision
    assert P.cycle_lock_of(_Sup(62.0, True, 1), 300, 500.0) == 62.0     # after a switch applied at its boundary
    assert P.REP.lock_id(P.cycle_lock_of(_Sup(62.0, True, 1), 300, 500.0)) == 1   # with its identity (S3's same lock)

def prelock_case():
    """g alternates between the beat and 1.5 beats every 100 ms for the first 6 s (no family holds the share, so S1
    doesn't lock), then holds the beat. The tracker's cycles are beats throughout and the kicks are on every beat. Before
    the lock S3 follows no lock, so it scores every cycle from the start; the old rule took the unlocked L (g) as a lock
    and skipped the cycles whose start fell after a 1.5-beat decision."""
    g_of = lambda t: (BEAT_F if int(round(t * 10)) % 2 else OTHER_F) if t < 6.0 else BEAT_F  # noqa: E731
    return P.run_signals(*synthetic_outputs(beat_kicks(0.0, 40.0), g_of))


def test_s3_follows_no_lock_before_s1_locks():
    sig = prelock_case()
    first_lock = next(d["t"] for d in sig["dec"] if d["locked"])
    assert first_lock > 6.0
    before = [x for x in sig["s3"] if x["t"] < first_lock - 0.6]
    assert len(before) >= 8
    assert not any(x["remap"] == "off-lock" for x in before), [(x["t"], x["remap"]) for x in before]


def test_mutant_prelock_g_as_the_lock_fails(monkeypatch):
    monkeypatch.setattr(P, "LOCK_RULE", "before")
    with pytest.raises(AssertionError):
        test_s3_follows_no_lock_before_s1_locks()


def boundary_switch_case():
    """The beat for 10 s, then g and the tracker's cycles move together to 1.5 beats (another family) with kicks on
    every 1.5 beats. S1 switches at a cycle boundary once the new family holds the window; the cycle starting at that
    boundary is the new lock's, so S3 scores it (a reset to the new cycle), not skips it as off the old lock."""
    g_of = lambda t: BEAT_F if t < 10.0 else OTHER_F  # noqa: E731
    cyc_of = lambda t: BEAT_S if t < 10.0 else 1.5 * BEAT_S  # noqa: E731
    kicks = np.concatenate([beat_kicks(0.0, 10.0), np.arange(10.0, 40.0, 1.5 * BEAT_S)])
    return P.run_signals(*synthetic_outputs(kicks, g_of, cycle_of=cyc_of))


def test_cycle_starting_at_the_switch_follows_the_new_lock():
    sig = boundary_switch_case()
    ts = first_switch(sig)
    assert ts is not None and ts > 10.0
    # the first cycle starting at or after the switch's boundary: the switch is applied at a wrap before ts
    at = [x for x in sig["s3"] if 10.0 < x["t"] <= ts and abs(x["period_f"] - OTHER_F) < 1.0]
    switch_cycle = at[-1]                  # the cycle whose start is the boundary the switch applied at
    assert switch_cycle["remap"] != "off-lock", [(x["t"], x["remap"]) for x in at[-3:]]


def test_mutant_switch_not_applied_at_the_boundary_fails(monkeypatch):
    monkeypatch.setattr(P, "LOCK_RULE", "before")
    with pytest.raises(AssertionError):
        test_cycle_starting_at_the_switch_follows_the_new_lock()


def reopen_case():
    """At 20 s the tracker's cycle moves to 1.5 beats (another family) with g, and the kicks scatter. The lock still
    holds the beat, so the lock-following S3 skips those cycles (no repPred): no re-open, and the switch comes at the
    full window's 3.6 s. The raw-period S3 resets on the new cycle and scores the scattered kicks below 0, which
    would re-open S1 and switch at 1.8 s."""
    g_of = lambda t: BEAT_F if t < 20.0 else OTHER_F  # noqa: E731
    cyc_of = lambda t: BEAT_S if t < 20.0 else 1.5 * BEAT_S  # noqa: E731
    rng = np.random.default_rng(4)
    kicks = np.concatenate([beat_kicks(0.0, 20.0), np.sort(rng.uniform(20.0, 40.0, 60))])
    return P.run_signals(*synthetic_outputs(kicks, g_of, cycle_of=cyc_of))


def test_reopen_reads_the_lock_following_s3():
    """Plan 4.5/4.7: S1's re-open reads S3 as S3 runs on the chip, following S1's lock."""
    sig = reopen_case()
    raw_after = [x["rep"] for x in sig["s3_raw"] if 20.5 <= x["t"] < 22.0 and np.isfinite(x["rep"])]
    assert raw_after and max(raw_after) < 0.0, raw_after          # the unlocked S3 would re-open here
    assert not any(d["reopen"] for d in sig["dec"] if 20.0 <= d["t"] < 23.0)
    ts = first_switch(sig)
    assert ts is not None and 20.0 + 3.6 - 0.15 <= ts <= 20.0 + 4.5 + 0.75, ts


def test_mutant_reopen_reading_the_unlocked_s3_fails(monkeypatch):
    """The phase 2 reference before 2026-12-04 read the raw-period (unlocked) S3."""
    real = P.SectionMemory.step
    monkeypatch.setattr(P.SectionMemory, "step", lambda self, cycle, L=None, now=None, rejected=None, **kw: real(self, cycle, None, now, rejected, **kw))
    with pytest.raises(AssertionError):
        test_reopen_reads_the_lock_following_s3()


# --- fit_delta: leave one track out, no leak -------------------------------------------------------------------------


def f_table(key):
    """A known event-F table (the picker and scorer stubbed out): track j's F is 1.0 at its own grid index and 0
    elsewhere, plus 0.3 for every track at index 5. Leaving track j out, the other three's mean peaks at one of THEIR
    own indices (1/3 against 0.3); track j's own index gets 0 from them. On all four, index 5 wins (0.3 against 1/4)."""
    grid = P.DELTA_GRID if key == "k" else P.HIGH_DELTA_GRID
    own = {"a": 2, "b": 9, "c": 17, "d": 24}
    table = {}
    for name, i in own.items():
        f = np.zeros(len(grid))
        f[i] = 1.0
        f[5] += 0.3
        table[name] = f
    return grid, own, table


def fit_with_table(monkeypatch, key, impl=None):
    grid, own, table = f_table(key)
    ev = "kick_events" if key == "k" else "high_events"
    monkeypatch.setattr(P, ev, lambda frames, d: (frames, float(d)))
    monkeypatch.setattr(P, "event_score",
                        lambda e, ref, span=None: {"f": float(table[e[0]][int(np.argmin(np.abs(grid - e[1])))])})
    tracks = [{"stem": n, "frames": n, "kicks": None, "snares": None, "end": 60.0} for n in own]
    return grid, own, table, (impl or P.fit_delta)(tracks, key)


@pytest.mark.parametrize("key", ["k", "h"])
def test_fit_delta_leaves_the_track_out(monkeypatch, key):
    """Plan 4.4 / 4.6: the kick delta (0.02) and the high delta (HIGH_DELTA) fits. Each track's delta maximizes the
    mean F of the OTHER tracks, never its own (on this table its own index would win if it were included); "all" is
    the fit on every track."""
    grid, own, table, out = fit_with_table(monkeypatch, key)
    for name, i in own.items():
        others = np.mean([table[n] for n in own if n != name], axis=0)
        assert out[name] == pytest.approx(float(grid[int(np.argmax(others))]))
        assert out[name] != pytest.approx(float(grid[i]))
    allmean = np.mean(list(table.values()), axis=0)
    assert out["all"] == pytest.approx(float(grid[int(np.argmax(allmean))]))


def test_mutant_fit_delta_that_sees_the_held_out_track_fails(monkeypatch):
    def leaky(tracks, key="k", curve=None):
        grid, ev, ref = (P.DELTA_GRID, P.kick_events, "kicks") if key == "k" else (P.HIGH_DELTA_GRID, P.high_events, "snares")
        f = {tr["stem"]: [P.event_score(ev(tr["frames"], d), tr[ref])["f"] for d in grid] for tr in tracks}
        out = {}
        for tr in tracks:   # weights its own track double: it "knows" the held-out track
            m = np.mean([f[s] for s in f], axis=0) + np.array(f[tr["stem"]])
            out[tr["stem"]] = float(grid[int(np.argmax(m))])
        out["all"] = float(grid[int(np.argmax(np.mean(list(f.values()), axis=0)))])
        return out
    orig = P.fit_delta
    P.fit_delta = leaky
    try:
        with pytest.raises(AssertionError):
            test_fit_delta_leaves_the_track_out(monkeypatch, "k")
    finally:
        P.fit_delta = orig


# --- exact boundaries and S3's silence clock (plan 4.4-4.7, 2026-12-04) ------------------------------------------


def check_evidence(evidence):
    ev = np.array([100, 400])
    assert evidence(ev, 225) and not evidence(ev, 226)       # a kick exactly 2 s (125 frames) back counts
    assert evidence(ev, 100) and not evidence(ev, 99)
    assert evidence(ev, 525) and not evidence(ev, 526)


def test_evidence_is_inclusive_at_2_s():
    """S1's and S2's music gate: a kick event at most 125 frames back, inclusive (plan 4.5), on integer frames. Until
    2026-12-04 this side read "less than 2 s" in seconds and the chip "at most 125 frames"."""
    check_evidence(P.evidence)


def test_mutant_exclusive_evidence_fails():
    def strict(e, frame):
        e = e[e <= frame]
        return bool(len(e)) and int(frame - e[-1]) < 125
    with pytest.raises(AssertionError):
        check_evidence(strict)


def check_presence_gate(gated):
    t = lambda k: float(f"{k * 0.016:.4f}")  # noqa: E731     # frame k's time as the frame dump prints it
    pres = np.array([t(141)])
    ev = np.array([t(141 + 125), t(141 + 126)])
    assert list(gated(ev, pres)) == [ev[0]]                    # exactly 2 s after the onset: in; a frame later: out


def test_presence_gate_is_inclusive_at_2_s_on_frames():
    """An event at most 2 s (125 frames) after an un-biased onset counts, as on the chip. In seconds 4.256 - 2.256 is
    2.0000000000000004: the study's gate dropped an event exactly 125 frames after an onset for about 1 in 100 onset
    frames."""
    check_presence_gate(P.gated)


def test_mutant_presence_gate_in_seconds_fails():
    def seconds(events, presence):
        i = np.searchsorted(presence, events, side="right") - 1
        return events[(i >= 0) & (events - presence[np.clip(i, 0, len(presence) - 1)] <= P.PRESENCE_S)]
    with pytest.raises(AssertionError):
        check_presence_gate(seconds)


def silence_case(silence_s):
    """S3 following a lock on a 0.5 s beat: 20 s of kicks on every beat, then `silence_s` without kicks while the
    tracker's cycles run at 0.75 s (another family: off the lock, as cycles wander in silence), then kicks again on
    the beat. Returns the first on-lock cycle after the silence and the last one before it."""
    cycles, t = [], 0.0
    for period_s, until in ((BEAT_S, 20.0), (1.5 * BEAT_S, 20.0 + silence_s), (BEAT_S, 30.0 + silence_s)):
        while t < until - 1e-9:
            cycles.append((t, period_s, np.array([t]), None, period_s * 62.5))
            t += period_s
    back = 20.0 + silence_s
    kicks = np.array([c[0] for c in cycles if c[0] < 20.0 or c[0] >= back])
    sm = P.SectionMemory(kicks, P.S3_T_HALF)
    out = [(c[0], sm.step(c, BEAT_F)) for c in cycles]
    before = [o for t0, o in out if t0 < 20.0][-1]
    after = next(o for t0, o in out if t0 >= back)
    return before, after, out


def test_s3_silence_resets_even_off_the_lock():
    """Plan 4.7: a silence longer than 30 s (likely a new track) resets S3, and 2-30 s freezes it, whatever the lock
    does: the clock runs on cycles off the lock too, over their own bins. 35 s of silence with the cycles off the lock
    resets (the counts are empty when the kicks return); 20 s keeps them."""
    before, after, out = silence_case(35.0)
    assert before["n"] > 30 and after["n"] == 0.0, (before["n"], after["n"])
    assert any(o["reset"] and o["remap"] == "off-lock" for _, o in out)
    before, after, _ = silence_case(20.0)
    assert after["n"] >= before["n"] > 30


def test_mutant_off_lock_cycles_without_the_silence_clock_fail(monkeypatch):
    """The reference before 2026-12-04 (and the chip): an off-lock cycle returned before the silence clock, so a new
    track arriving while the cycles wandered off the lock kept the old track's counts."""
    monkeypatch.setattr(P.REP.Repetition, "silence", lambda self, any_hit, cycle_s: "")
    with pytest.raises(AssertionError):
        test_s3_silence_resets_even_off_the_lock()
