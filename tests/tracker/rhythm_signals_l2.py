"""L2 expectations of the plan (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.4-4.10) on the FIRMWARE's own RhythmSignals
outputs, read from the harness's --signals-trace, against the synthetic scenarios' truth (synth.py).

The phase 2 L2 tests (test_phase2_harness.py) run the Python reference; these run the chip's code. Each check takes
plain series, so test_rhythm_signals_l2.py can also feed it a named wrong variant's series (plan 3.3) and require
that it fails: the reference replays of rhythm_xref.py reproduce the firmware exactly (L3), so the same replay with
one rule broken is that broken firmware's output.

Times: kick events at the frame dump's frame-end time (seconds of audio); decisions and cycles at their audio-clock
frame / 62.5 (within one frame of the same clock).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import rhythm_ref as RR
import rhythm_xref as X

FPS = 62.5
FRAME_S = 1.0 / FPS


@dataclass
class Series:
    kicks: np.ndarray            # kick-event times (s)
    highs: np.ndarray            # high-band event times (s)
    dec: list                    # per decision: (t, g, L, locked, agree, agree_lock, switches)
    cyc: list                    # per cycle scored: (cycle start t, repPred or nan, repN or nan, switches, period)
    peak: list                   # per cycle start: (t, peakiness or nan, pattern length)


def series(run: X.Run) -> Series:
    t = run.frames["t"].astype(float)
    dec, cyc, peak = [], [], []
    plen, last_peak = 0, math.nan
    prev_c = None
    for kind, ins, o in run.trace:
        if kind == "D":
            dec.append((ins[0] / FPS, ins[1], o[X.O_L], bool(o[X.O_LOCKED]), o[X.O_AGREE], o[X.O_AGREE_L], o[X.O_SW]))
        elif kind == "P":
            plen, last_peak = len(ins), o[X.O_PEAK]
        elif kind == "C":
            peak.append((ins[0] / FPS, last_peak, plen))
            if prev_c is not None:
                cyc.append(((prev_c[0] - prev_c[1]) / FPS, o[X.O_REP], o[X.O_REPN], o[X.O_SW], prev_c[2]))
            prev_c = (ins[0], ins[1], ins[2])
    return Series(kicks=t[X.fw_event_rows(run, X.O_KICKS)], highs=t[X.fw_event_rows(run, X.O_HIGHS)],
                  dec=dec, cyc=cyc, peak=peak)


class Fail(AssertionError):
    pass


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


# --- 4.4 kick events -------------------------------------------------------------------------------------

MATCH_S = 0.050


def kick_errors(events: np.ndarray, kicks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(per kick: matched?, per event: matched?, per matched kick: nearest event - kick, s). One-to-one, closest
    first, within MATCH_S (drum_errors_study.match, the studies' matcher)."""
    from drum_errors_study import match
    ev = np.sort(np.asarray(events, float))
    km, em = match(np.asarray(kicks, float), ev, MATCH_S)
    err = np.asarray([float(ev[np.argmin(np.abs(ev - k))] - k) for k, ok in zip(kicks, km) if ok])
    return km, em, err


def check_kick_events(events: np.ndarray, kicks: np.ndarray, recall: float = 0.98, precise: bool = True) -> dict:
    """Plan 4.4 L2 (A1, A2; A10 recall only): recall >= 0.98; the timing within one frame: the events' median
    latency after the kick is 0..1 frame (an online picker fires on the frame whose end follows the onset) and every
    event sits within one frame of that median (no jitter beyond the frame grid); with `precise`, no event without a
    kick within 50 ms."""
    kicks = np.asarray([k for k in kicks if k >= 0.1])   # the picker needs 100 ms of history
    km, em, err = kick_errors(events, kicks)
    r = float(km.mean()) if len(km) else 0.0
    med = float(np.median(err)) if len(err) else math.nan
    spread = float(np.max(np.abs(err - med))) if len(err) else math.nan
    out = {"recall": round(r, 4), "median_latency_ms": round(med * 1000, 1), "max_jitter_ms": round(spread * 1000, 1),
           "events": len(events), "kicks": len(kicks), "unmatched_events": int((~em).sum()) if len(em) else 0}
    _need(r >= recall, f"kick recall {r:.3f} < {recall}: {out}")
    _need(0.0 <= med <= FRAME_S + 1e-6, f"median latency {med * 1000:.1f} ms outside 0..1 frame: {out}")
    _need(spread <= FRAME_S + 1e-6, f"an event {spread * 1000:.1f} ms off the median latency: {out}")
    if precise:
        _need(out["unmatched_events"] == 0, f"events without a kick within 50 ms: {out}")
    return out


def check_bass_leak(events: np.ndarray, kicks: np.ndarray, bass: list[float]) -> dict:
    """A12 (a moving bass line under A1's kicks): the kick events still find the kicks (recall >= 0.85) but bass notes
    fire them too: precision under 0.9 and at least 20% of the bass notes away from a kick picked (the precision loss
    phase 2 measured on reggaeton, amapiano and dnb-liquid). If this stopped holding, the scenario would no longer
    exercise that failure (or the picker would have learned to tell bass from kicks). The recall was 0.95 or more until
    the delta followed the flux's recent peaks (2026-12-13); the kicks it now misses (16 of 127) each land 0.12 or
    0.23 s after a bass note still ringing, and rise just short of the delta."""
    kicks = np.asarray([k for k in kicks if k >= 0.1])
    km, em, err = kick_errors(events, kicks)
    lat = float(np.median(err)) if len(err) else 0.0
    lone = [b for b in bass if np.min(np.abs(kicks - b)) > MATCH_S]
    hit = [b for b in lone if len(events) and np.min(np.abs(np.asarray(events) - lat - b)) <= MATCH_S]
    out = {"recall": round(float(km.mean()), 3), "precision": round(float(em.mean()), 3) if len(em) else None,
           "bass_notes_picked": f"{len(hit)}/{len(lone)}"}
    _need(km.mean() >= 0.85, f"kick recall under 0.85: {out}")
    _need(len(em) and em.mean() < 0.9, f"no bass leak (precision >= 0.9): {out}")
    _need(len(hit) >= 0.2 * len(lone), f"bass notes don't fire the picker: {out}")
    return out


def check_sparse_kicks_hold_the_family(dec: list, beat_s: float, after_s: float = 15.0) -> dict:
    """A13 (sparse breakbeat kicks): after 15 s the decision is in the beat's family at least 90% of the time and S1
    locks that family and holds it (at most one switch). Until 2026-12-07 this checked the opposite, the stably wrong
    case (decision and lock off the family): the kick train's ACF peaks at 1.5 beats, and with the rounded parabola
    vertex that peak's lag came out at 32 frames (true 32.7), so the syncopation-derived bar (#166: b = 2L/3, 4b)
    landed at 84 against the true 87.2 and folded poorly. With the exact peak lag (33) the derived bar is 88: ACF 0.88,
    and it wins (score 0.09 against the 1.5-beat 0.05; plan 11)."""
    beat_f = beat_s * FPS
    late = [d for d in dec if d[0] > after_s]
    g_ok = [RR.same_family(d[1], beat_f) for d in late if d[1] > 0]
    L_ok = [RR.same_family(d[2], beat_f) for d in late if d[2] > 0 and d[3]]
    out = {"g_in_family": round(float(np.mean(g_ok)), 3) if g_ok else None,
           "lock_in_family": round(float(np.mean(L_ok)), 3) if L_ok else None, "switches": dec[-1][6]}
    _need(g_ok and np.mean(g_ok) >= 0.9, f"the decision is off the beat's family: {out}")
    _need(L_ok and np.mean(L_ok) >= 0.9, f"the lock is off the beat's family: {out}")
    _need(dec[-1][6] <= 1, f"the lock didn't hold: {out}")
    return out


def check_few_events(events: np.ndarray, duration_s: float, per_10s: float) -> dict:
    """A8 (hats only): zero; A9 (noise): fewer than 1 per 10 s."""
    n = len(events)
    _need(n < max(1e-9, per_10s * duration_s / 10.0) or (per_10s == 0 and n == 0),
          f"{n} kick events in {duration_s:.0f} s (allowed {per_10s} per 10 s)")
    return {"events": n}


# --- 4.5 S1 ----------------------------------------------------------------------------------------------


def _locked(dec, after_s=0.0):
    return [d for d in dec if d[3] and d[0] >= after_s]


def check_holds(dec: list, beat_s: float | None = None) -> dict:
    """A1, A3, A4, A6: once locked, zero switches and the lock never leaves the ratio-1 neighbourhood of its first
    value (the held multiple doesn't flip: L moves only by tracking g at ratio 1); with beat_s, the lock is in the beat's
    family (A6: a half-time feel whose held multiple is a beat multiple)."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    L0 = lk[0][2]
    sw = dec[-1][6]
    far = [(round(d[0], 2), round(d[2], 3)) for d in lk if not RR.family_ratio(d[2], L0) == 1.0]
    out = {"lock_at_s": round(lk[0][0], 2), "first_lock": round(L0, 3), "switches": sw, "left_ratio_1": far[:5]}
    _need(sw == 0, f"{sw} switch(es) after the lock: {out}")
    _need(not far, f"the lock left its multiple: {out}")
    if beat_s:
        _need(RR.same_family(L0, beat_s * FPS), f"lock {L0:.2f} not in the beat's family ({beat_s * FPS:.2f}): {out}")
    return out


def check_holds_switches(dec: list) -> dict:
    """A3: zero switches once locked (through the breakdown)."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    out = {"lock_at_s": round(lk[0][0], 2), "switches": dec[-1][6]}
    _need(dec[-1][6] == 0, f"switched: {out}")
    return out


def check_tracks_step(dec: list, step_s: float, bpm_before: float, bpm_after: float) -> dict:
    """A2: L follows 128 -> 132 BPM at ratio 1, with zero switches. 132/128 is 3.1%, inside the family's 4%, so
    same_family can't tell the two apart (the phase 2 test couldn't fail): each lock value must be within 1% of the
    tempo in force and more than 2% from the other tempo's, both at the one family multiple the first lock holds (a
    x2 or x4 jump with no switch would be a multiple per decision, not ratio 1)."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    mults = (0.5, 1.0, 2.0, 4.0)
    beat = lambda bpm: 60.0 / bpm * FPS  # noqa: E731
    first_bpm = bpm_before if lk[0][0] < step_s else bpm_after
    m = min(mults, key=lambda k: abs(lk[0][2] / (beat(first_bpm) * k) - 1.0))

    def near(L, bpm, tol):  # noqa: E306
        return abs(L / (beat(bpm) * m) - 1.0) <= tol
    before = [d for d in lk if d[0] < step_s]
    after = [d for d in _locked(dec, step_s + 15.0)]   # T_switch-free: tracking needs the 4.5 s window plus slack
    sw = dec[-1][6]
    bad_b = [(round(d[0], 1), round(d[2], 3)) for d in before if not (near(d[2], bpm_before, 0.01) and not near(d[2], bpm_after, 0.02))]
    bad_a = [(round(d[0], 1), round(d[2], 3)) for d in after if not (near(d[2], bpm_after, 0.01) and not near(d[2], bpm_before, 0.02))]
    out = {"switches": sw, "multiple": m, "before": len(before), "after": len(after), "off_before": bad_b[:5],
           "off_after": bad_a[:5]}
    _need(sw == 0, f"switched: {out}")
    _need(before and after, f"no locked decisions on one side of the step: {out}")
    _need(not bad_b and not bad_a, f"the lock didn't follow the tempo at ratio 1: {out}")
    return out


# --- 4.6 S2 ----------------------------------------------------------------------------------------------


def check_agree_one(dec: list, settle_s: float = 8.0) -> dict:
    """A1: agree = 1 after the lock (every vote in the family of the period in force), once the 8 s inter-event
    window has filled after it."""
    lk = _locked(dec)
    _need(bool(lk), "never locked")
    t0 = max(lk[0][0], 0.0) + settle_s
    vals = [d[4] for d in dec if d[0] >= t0]
    bad = [(round(d[0], 2), d[4]) for d in dec if d[0] >= t0 and not d[4] == 1.0]
    out = {"from_s": round(t0, 2), "decisions": len(vals), "not_one": bad[:5], "n_not_one": len(bad)}
    _need(vals and not bad, f"agree != 1 after the lock: {out}")
    return out


def check_agree_undefined(dec: list, after_s: float = 5.0) -> dict:
    """A9 (noise): no votes with evidence, so agree is undefined (nan: hasAgree false), not 0 and not 1."""
    defined = [(round(d[0], 2), round(d[4], 3)) for d in dec if d[0] >= after_s and not math.isnan(d[4])]
    out = {"defined": len(defined), "first": defined[:5]}
    _need(not defined, f"agree defined on noise: {out}")
    return out


# --- 4.7 S3 ----------------------------------------------------------------------------------------------


def _scored(cyc, lo, hi):
    return [(round(c[0], 2), c[1]) for c in cyc if lo <= c[0] < hi and not math.isnan(c[1])]


def check_rep_at_least(cyc: list, after_s: float, thr: float, end_s: float = 1e9) -> dict:
    """A1 (>= 0.9 after 8 bars), A10 (stays above 0.5 with 20% of the kicks dropped): every scored cycle starting
    after `after_s` is at least thr."""
    sc = _scored(cyc, after_s, end_s)
    low = [x for x in sc if x[1] < thr]
    out = {"scored": len(sc), "min": round(min((x[1] for x in sc), default=math.nan), 3), "below": low[:5]}
    _need(len(sc) >= 5, f"too few scored cycles: {out}")
    _need(not low, f"repPred below {thr}: {out}")
    return out


def check_rep_back_after_breakdown(cyc: list, stop_s: float, back_s: float, bar_s: float, thr: float = 0.8) -> dict:
    """A3: the memory is kept through the 15 s breakdown and repPred is back above 0.8 within 2 bars of the drums
    returning: every cycle scored in those 2 bars is above thr (there is at least one), and the first count after the
    return (repN) is at least half the last one before the breakdown (the counts themselves survived)."""
    sc = _scored(cyc, back_s, back_s + 2 * bar_s)
    before = [c[2] for c in cyc if c[0] < stop_s and not math.isnan(c[2])]
    after = [c[2] for c in cyc if back_s <= c[0] and not math.isnan(c[1])]
    out = {"scored": sc[:6], "repN_before": before[-1] if before else None, "repN_after": after[0] if after else None}
    _need(sc and all(v > thr for _, v in sc), f"repPred within 2 bars of the return: {out}")
    _need(before and after and after[0] >= 0.5 * before[-1], f"the counts didn't survive the breakdown: {out}")
    return out


RECOVERY_MEAN = 0.15   # A4: the last 10 s's mean repPred (S3 on A4: 0.23; without the novelty reset: 0.01)


def check_rep_drop_and_recovery(cyc: list, change_s: float, bar_s: float, end_s: float) -> dict:
    """A4: repPred drops below 0 within 2 bars of the section change, then recovers: over the last 10 s its mean is at
    least RECOVERY_MEAN (the new section predicted better than its overall hit rate) and 0.5 above the drop. S3
    follows S1's lock, a beat here, and the breakbeat repeats per bar, so beat-cycle bins can't reach A1's level: the
    bar is recovery, not the old level. The variant that keeps the old section's counts (no novelty partial reset)
    stays at 0.01."""
    drop = _scored(cyc, change_s, change_s + 2 * bar_s)
    late = [v for _, v in _scored(cyc, end_s - 10.0, end_s)]
    lo = min((v for _, v in drop), default=math.nan)
    m = float(np.mean(late)) if late else math.nan
    out = {"drop_min": round(lo, 3), "late_mean": round(m, 3), "late_n": len(late)}
    _need(drop and lo < 0.0, f"no drop below 0 at the change: {out}")
    _need(late and m >= RECOVERY_MEAN and m >= lo + 0.5, f"no recovery: {out}")
    return out


def check_no_reset_at_fills(cyc: list, fills_s: list[float], bar_s: float, excuse_lock_change: bool) -> dict:
    """A5: a fill bar (one different bar in 8) doesn't reset S3's counts or fire its novelty partial reset: repN (the
    mean count per bin) doesn't fall by more than a third across a fill (from a bar before it to two after). Where the
    cycle changed length within the family (x2 or x4 either way, within the 4% family tolerance) the exact remap
    rescales repN per bin by the inverse of that factor, so the drop is judged against the rescaled count; a change
    across families is a reset, never excused by the length change alone. With excuse_lock_change, a drop within two
    cycles after S1's lock changed is allowed too (the reset across families that a switch does by design, plan 4.7):
    that is the novelty-only form."""
    bad = []
    for f in fills_s:
        idx = [i for i, c in enumerate(cyc) if f - bar_s <= c[0] < f + 2 * bar_s and not math.isnan(c[2])]
        for i, j in zip(idx, idx[1:]):
            a, b = cyc[i], cyc[j]
            r = b[4] / a[4]
            k = next((k for k in (1.0, 2.0, 4.0, 0.5, 0.25) if abs(r / k - 1.0) <= 0.04), None)
            switched = any(cyc[k_][3] != cyc[max(0, k_ - 1)][3] for k_ in range(max(0, i - 1), j + 1))
            expected = a[2] / k if k else a[2]   # across families nothing excuses the drop but a switch
            if b[2] < expected * (2.0 / 3.0) and not (excuse_lock_change and switched):
                bad.append((round(f, 2), round(a[0], 2), round(a[2], 2), round(b[2], 2), int(b[3])))
    out = {"fills": len(fills_s), "drops (fill, cycle, repN, next repN, switches)": bad[:5]}
    _need(not bad, f"S3 counts fell at a fill: {out}")
    return out


# --- 4.10 peakiness --------------------------------------------------------------------------------------


def check_peakiness(peak: list, after_s: float, lo: float) -> dict:
    """Fold peakiness at each cycle start: always in its known range [0, 1 - 1/len] (plan 4.10 L1: a single spike is
    1 - 1/len, a flat pattern 0), and on steady four-on-the-floor (A1) at least `lo` once the fold has built up."""
    vals = [(round(t, 2), v, n) for t, v, n in peak if not math.isnan(v) and n > 0]
    out_of_range = [x for x in vals if not (0.0 <= x[1] <= 1.0 - 1.0 / x[2] + 1e-6)]
    late = [v for t, v, _ in vals if t >= after_s]
    out = {"n": len(vals), "out_of_range": out_of_range[:5], "late_min": round(min(late, default=math.nan), 3)}
    _need(not out_of_range, f"peakiness outside [0, 1 - 1/len]: {out}")
    _need(late and min(late) >= lo, f"peakiness below {lo} on steady material: {out}")
    return out
