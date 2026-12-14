#!/usr/bin/env python3
"""Coupled-rhythm plan phase 2: the reference signals on the owner's complete reviews (docs/COUPLED_RHYTHM_PLAN_2026_12.md).

One harness run per reviewed track (frame dump, tempo-decision trace with per-source lags, pattern dump), then
every reference signal (tests/tracker/rhythm_ref.py, repetition.py) replayed offline:

  kick events      4.4  un-biased picker on the bass flux; delta fitted leave-one-track-out against the human
                        kicks; recall/precision per track (the ceiling for everything built on them)
  high events      4.6  the same picker on the chip's high-band flux (getHighFlux: 2-8 kHz, per bin); delta
                        fitted leave-one-track-out against the human snares
  S1 supervisor    4.5  flips per minute and T1, raw vs supervised vs supervised with the votes
  S2 agreement     4.6  votes: the three sources' own lags, the kick-event period, the kick + high-band period
  S5 synchrony     4.8  kick events against the predicted kick positions; dPhaseMs
  S3 repetition    4.7  section memory over the tracker's cycles; T3 predicted from its bins vs from the fold, both
                        at the tracker's cycle reports (confidence_study.tracker_cycles)
  peakiness        4.10

and each signal's per-window mean scored like phase 1 (confidence_study.evaluate).

    python tests/tracker/phase2_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import repetition as REP  # noqa: E402
import rhythm_ref as RR  # noqa: E402
import rhythm_signals_ref as RSR  # noqa: E402
from drum_errors_study import match, reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402

HIGH_BANDS = ["f6", "f7", "f8", "f9", "f10"]       # 1.25-8 kHz half-wave flux (frame dump bands): pre-port only
PREPORT_DELTA_H = 0.02                             # the pre-port reference's delta (the kick fit, never fitted for highs)
DELTA_GRID = np.round(np.arange(0.01, 0.31, 0.01), 3)
# getHighFlux is a per-bin mean over 95 bins: on the reviews its 99th percentile is 0.003-0.010 and its 99.9th
# 0.003-0.019 (snare stage A), so the high delta is searched on a log grid two decades below the kick one.
HIGH_DELTA_GRID = np.round(np.geomspace(0.0002, 0.03, 45), 6)
EVENT_TOL = 0.050
DEFAULT_DELTA_K = 0.02                             # the leave-one-track-out fit on the reviews (phase 2, §9)
DEFAULT_DELTA_H = RSR.HIGH_DELTA                   # the chip's (the all-tracks fit against the snares, §9)
S3_T_HALF = None                                   # section memory: build up (phase 0)
REOPEN_CYCLES = 2
LOCK_RULE = "locked"                                # cycle_lock_of; "before" replays the rule until 2026-12-05
NEW_SIGNALS = ["lock_support", "agree", "agree_lock", "agree_kick_only", "sync", "rep_pred", "rep_n", "peakiness"]


# --- harness ---------------------------------------------------------------------------------------------


def harness_outputs(exe: str, pcm: Path, tmpd: Path, tag: str, fps: float = 60.0, extra=()):
    """The rows, the frame dump and the tempo-decision trace (no cycles: harness_run adds the tracker's)."""
    out, ff, at = tmpd / f"{tag}.csv", tmpd / f"{tag}_frames.csv", tmpd / f"{tag}_acf.csv"
    rows = run_harness(exe, pcm, out, fps, 0.25, 1, [f"--frame-features={ff}", f"--acf-trace={at}", *extra])
    frames = np.genfromtxt(ff, delimiter=",", names=True)
    acf = np.atleast_1d(np.genfromtxt(at, delimiter=",", names=True))
    return rows, frames, acf


def reports_of(cycles: list[C.TrackerCycle]) -> list[tuple[int, float, float, int]]:
    """The tracker's cycle reports as run_signals reads them: (frame, back = phase x period, period, decisions before)
    per C call, so S1's boundaries and S3's cycle ends interleave with the decisions as on the chip. These are the
    tracker's inputs to RhythmSignals, not its outputs."""
    return [(c.frame, c.back, c.period_f, c.decisions) for c in cycles]


def tracker_reports(sig_path: Path) -> list[tuple[int, float, float, int]]:
    """reports_of the cycles in a --signals-trace (confidence_study.tracker_cycles parses it: one parser)."""
    return reports_of(C.tracker_cycles(sig_path))


def harness_run(exe: str, pcm: Path, tmpd: Path, tag: str, fps: float = 60.0, extra=()):
    """harness_outputs plus the tracker's cycles (confidence_study.tracker_cycles: T3's cycles, each with the pattern
    it held at its start) and their reports (reports_of): what run_signals reads."""
    st = tmpd / f"{tag}_sig.csv"
    rows, frames, acf = harness_outputs(exe, pcm, tmpd, tag, fps, (f"--signals-trace={st}", *extra))
    cycles = C.tracker_cycles(st)
    st.unlink()
    return rows, cycles, frames, acf, reports_of(cycles)


# --- events ----------------------------------------------------------------------------------------------


PRESENCE_DELTA = 8.0       # the flux detector's delta (OnsetDetector.h), on the SuperFlux ODF
PRESENCE_AVG = 12          # its averaging window's count, 12, read here in 16 ms frames (192 ms; the frame dump and
#                            RhythmSignals' presence picker see one SuperFlux value a frame); the flux detector's own
#                            12 are 8 ms onset frames (100 ms). RhythmSignals::PRESENCE_AVG is the same 12 frames
PRESENCE_S = 2.0


def presence_times(frames: np.ndarray) -> np.ndarray:
    """Un-biased SuperFlux onsets (the flux picker without the pattern bias): music is present near them. The
    flux detector doesn't fire on steady noise (#280), so they gate the kick events (phase 2, A9)."""
    return frames["t"].astype(float)[RR.pick_events(frames["superflux"].astype(float), PRESENCE_DELTA,
                                                    pre_avg=PRESENCE_AVG, min_gap=2)]


def frames_of(times) -> np.ndarray:
    """Times on the 16 ms frame grid (the frame dump's t, decision frames / 62.5) as integer frames, so every 2 s and
    8 s boundary is compared exactly (in seconds, 3.016 - 1.016 is not 2.0)."""
    return np.round(np.asarray(times, float) * RR.FPS).astype(np.int64)


PRESENCE_FRAMES = int(round(PRESENCE_S * RR.FPS))   # 125
EVIDENCE_FRAMES = 125      # S1 and S2: a kick event at most 2 s back, inclusive (plan 4.5)


def gated(events: np.ndarray, presence: np.ndarray) -> np.ndarray:
    """Events at most 2 s (125 frames, inclusive) after an un-biased SuperFlux onset."""
    if not len(events) or not len(presence):
        return events[:0]
    i = np.searchsorted(presence, events, side="right") - 1
    ok = (i >= 0) & (frames_of(events) - frames_of(presence[np.clip(i, 0, len(presence) - 1)]) <= PRESENCE_FRAMES)
    return events[ok]


def evidence(event_frames: np.ndarray, frame: int) -> bool:
    """S1's (and S2's) music gate: a kick event at most EVIDENCE_FRAMES (2 s) before `frame`, inclusive (plan 4.5)."""
    e = event_frames[event_frames <= frame]
    return bool(len(e)) and int(frame - e[-1]) <= EVIDENCE_FRAMES


def kick_events(frames: np.ndarray, delta: float) -> np.ndarray:
    """delta: the floor; above it the delta follows the flux's recent peaks (rhythm_ref.peak_delta)."""
    x = frames["bassflux"].astype(float)
    ev = frames["t"].astype(float)[RR.pick_events(x, RR.peak_delta(x, delta))]
    return gated(ev, presence_times(frames))


def high_events_preport(frames: np.ndarray, delta: float = PREPORT_DELTA_H) -> np.ndarray:
    """The pre-port reference (phase 2 before 2026-12-03): the picker on the SUM of the frame dump's 1.25-8 kHz band
    fluxes, a different signal from the chip's. Kept as snare stage A's baseline; phase 2 and the chip use
    high_events."""
    x = sum(frames[b].astype(float) for b in HIGH_BANDS)
    return gated(frames["t"].astype(float)[RR.pick_events(x, delta)], presence_times(frames))


def high_events(frames: np.ndarray, delta: float) -> np.ndarray:
    """The chip's high-band events: the picker on getHighFlux (the frame dump's last column), the signal
    RhythmSignals::onFrame gets, gated on presence like the kick events."""
    ev = frames["t"].astype(float)[RR.pick_events(frames["highflux"].astype(float), delta)]
    return gated(ev, presence_times(frames))


def event_score(events: np.ndarray, kicks: np.ndarray, span: tuple[float, float] | None = None) -> dict:
    """Recall/precision of events against kicks after removing the median latency (events sit at flux peaks). span:
    the labels' evaluation interval (prepare: [WARMUP_S, end]); only events inside it after the latency is removed are
    scored, so a genuine warm-up detection isn't a false positive against labels that start after it. The pickers
    still run over the whole track (their history); None scores every event."""
    events = np.asarray(events, float)
    if not len(events) or not len(kicks):
        return {"recall": 0.0, "precision": 0.0, "f": 0.0, "latency_ms": None}
    near = [e - kicks[np.argmin(abs(kicks - e))] for e in events]
    near = [x for x in near if -0.05 <= x <= 0.12]
    lat = float(np.median(near)) if near else 0.0
    if span is not None:
        events = events[(events - lat >= span[0] - 1e-9) & (events - lat <= span[1] + 1e-9)]
        if not len(events):
            return {"recall": 0.0, "precision": 0.0, "f": 0.0, "latency_ms": round(lat * 1000, 1)}
    km, em = match(kicks, np.sort(events - lat), EVENT_TOL)
    r, p = float(km.mean()), float(em.mean())
    return {"recall": round(r, 3), "precision": round(p, 3), "f": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "latency_ms": round(lat * 1000, 1)}


# --- the tracker's cycles --------------------------------------------------------------------------------


def cycles_of(cycles: list[C.TrackerCycle]) -> list[tuple[float, float, np.ndarray, np.ndarray, float]]:
    """(start s, period s, predicted kick times, pattern, period frames) per tracker cycle, on the audio clock: the
    tracker's cycle reports with the pattern each held at its start, placed by confidence_study.cycle_predictions (T3's
    own placement). Until 2026-12-05 these were the pattern dump's wraps (plan 10 item 7)."""
    return [(s, p, k, c.pattern, c.period_f) for (s, p, k), c in zip(C.cycle_predictions(cycles), cycles)]


# --- the signals -----------------------------------------------------------------------------------------


class SectionMemory:
    """S3 over the tracker's cycles, one cycle at a time: the prediction for each cycle is the counts before it. Given
    S1's lock at the cycle's start (frames; None = no lock yet, or don't follow), S3 follows the lock (plan 4.7, 5.2): a
    cycle whose period is outside the lock's family is skipped (the tracker has wandered off the lock: nothing to
    learn, nothing remapped), and changes within the family remap exactly. A skipped cycle still runs the silence
    clock, over its own bins (Repetition.silence), so 30 s without kicks resets the counts even off the lock."""

    def __init__(self, ek: np.ndarray, t_half, chip: bool = False):
        self.ek, self.t_half, self.rep = ek, t_half, None
        # chip: the chip's S3 (Q8 storage, repetition.Q8Repetition, and the kick gate on the rejections step()
        # is given), the S3 S1's re-open reads on the chip since the kick gate (plan 4.25)
        self.chip = chip

    def _new(self, nb: int, period_s: float) -> REP.Repetition:
        return (REP.Q8Repetition if self.chip else REP.Repetition)(nb, period_s, self.t_half)

    def step(self, cycle, L: float | None = None, now: int | None = None, rejected: set | None = None,
             cyc: tuple | None = None, nxt: tuple | None = None) -> dict:
        """One cycle. now: the frame the cycle ended at (the next cycle's report); only the kicks heard by then count,
        as on the chip (None: every kick in the cycle's span). rejected: the kick event frames the chip's kick evidence
        had rejected by then (the kick gate's input; None: every event confirmed). cyc, nxt: this cycle's report and
        the next one's (frame, back): a cycle the next start cut short learns only its heard bins
        (RhythmSignals::heardBins, plan 4.7, 2026-12-08); None: a whole cycle."""
        start, period_s, _, _, period_f = cycle
        ek = self.ek if now is None else self.ek[frames_of(self.ek) <= now]
        if L is not None and not RR.same_family(period_f, L):
            # Off the lock S3 predicts nothing (an empty pattern), not its old bins stretched over this period.
            nb = REP.n_bins(period_s)
            reset = self.rep is not None and self.rep.silence(REP.cycle_hits(ek, start, period_s, nb).any(),
                                                              period_s) == "reset"
            return {"t": start, "period_f": period_f, "rep": float("nan"), "n": float("nan"),
                    "p": np.zeros(nb), "novelty": False, "reset": reset, "remap": "off-lock"}
        how = "start"
        lock_s = L / RR.FPS if L is not None and L > 0 else None   # S3 follows the lock (Repetition.remap)
        if self.rep is None:
            self.rep = self._new(REP.n_bins(period_s), period_s)
            self.rep.follow_lock(lock_s)
        elif abs(period_s / self.rep.cycle_s - 1.0) > 1e-3:
            how = self.rep.remap(period_s, lock_s=lock_s)
        else:
            how = "same"
        p_before = self.rep.p().copy()
        nb = self.rep.nb
        end_s, nh = None, nb
        if cyc is not None and nxt is not None:
            end_f, nh = RSR.heard(cyc[0], cyc[1], period_f, nxt[0], nxt[1], nb)
            end_s = float(end_f) / RR.FPS
        hits = REP.cycle_hits(ek, start, period_s, nb, end_s, nh)
        if rejected is None:
            o = self.rep.step(hits, None, nh)
        else:
            conf = REP.cycle_conf(ek, [int(f) not in rejected for f in frames_of(ek)], start, period_s, nb, end_s, nh)
            o = self.rep.step(hits, conf, nh)
        return {"t": start, "period_f": period_f, "rep": o["rep"], "n": o["n"], "p": p_before,
                "novelty": o["novelty"], "reset": o["reset"], "remap": how}


def section_memory(cyc, ek, t_half, lock_of=None) -> list[dict]:
    """SectionMemory over every cycle; with lock_of (time -> S1's lock), following the lock at each cycle's start."""
    sm = SectionMemory(ek, t_half)
    return [sm.step(c, lock_of(c[0]) if lock_of is not None else None) for c in cyc]


def run_signals(rows, cycles, frames, acf, reports, delta_k=DEFAULT_DELTA_K, delta_h=DEFAULT_DELTA_H,
                t_half=S3_T_HALF, rejected_upto=None) -> dict:
    """Every reference signal on one harness run. reports: the tracker's cycles as it reported them (reports_of:
    frame, back, period, decisions before), which S1's boundaries and S3 follow; cycles: the same reports with the
    pattern each held at its start (confidence_study.tracker_cycles), whose predictions S5 and peakiness read. Until
    2026-12-05 S1 and S3 ran on the pattern dump's wraps, which miss some of the tracker's cycles and add others (plan
    §10 item 7), and S5 and peakiness read them until 2026-12-06. Each S3 entry carries `i`, the index of its cycle's
    report. rejected_upto: report index -> the kick event frames the chip's kick evidence had rejected by that report;
    given, the S3 S1's re-open reads is the chip's (Q8 storage and the kick gate, plan 4.25): the S1 the chip runs
    (rhythm_xref.study_vs_chip). None: S3 without the gate, as phase 2 measured it."""
    ek = kick_events(frames, delta_k)
    eh = high_events(frames, delta_h)
    ek_f, eh_f = frames_of(ek), frames_of(eh)
    cyc = cycles_of(cycles)

    s3_raw = section_memory(cyc, ek, t_half)   # S3 on the raw period, for the record (phase 2 compared both)
    # S5 over the kick events, against each event's cycle's predictions (and the neighbouring cycles')
    sync, s5 = RR.Synchrony(), []
    starts = np.array([c[0] for c in cyc])
    for e in ek:
        i = int(np.searchsorted(starts, e, side="right")) - 1
        if i < 0:
            continue
        start, period_s, pred = cyc[i][0], cyc[i][1], cyc[i][2]
        if not len(pred):
            continue
        pos = np.concatenate([pred - period_s, pred, pred + period_s])
        d = RR.nearest_offset(e, pos)
        sync.update(d)
        s5.append((float(e), sync.s, sync.d_ms, d))

    # S1 + S2 over the decisions, S3 over the tracker's cycles, in the order the tracker made them (reports).
    # S3 follows S1's lock (plan 4.7) and S1's re-open reads that S3, as the chip does: run online, each cycle scored
    # when the next one is reported (it ends there), on the kicks heard by then, against its lock (cycle_lock_of).
    sup = RR.Supervisor()
    dec, s3, cyc_t = [], [], []
    lock_tl = []                        # (t, L): the period in force from t on, at each decision and each boundary switch
    first_lock: list[int] = []          # the frame of the decision S1 first locked at
    prev = None                         # the cycle the last report began: (start s, period s, period frames, lock)
    ri = 0

    def report(k):
        nonlocal prev
        frame, back, period_f, _ = reports[k]
        L_before = sup.L
        if sup.boundary():              # a pending switch applies at the boundary, in force from it
            lock_tl.append((frame / RR.FPS, sup.L))
        start_f = frame - back
        lock = L_before if LOCK_RULE == "before" else cycle_lock_of(sup, first_lock[0] if first_lock else None, start_f)
        if prev is not None:
            x = sm.step((prev[0], prev[1], None, None, prev[2]), prev[3], now=frame,
                        rejected=rejected_upto(k) if rejected_upto is not None else None,
                        cyc=(prev[4], prev[5]), nxt=(frame, back))
            x["L"], x["end"], x["i"] = prev[3], frame / RR.FPS, k - 1
            s3.append(x)
        prev = (C.report_start(frame, back), period_f / RR.FPS, period_f, lock, frame, back)
        cyc_t.append(C.report_start(frame, back))

    sm = SectionMemory(ek, t_half, chip=rejected_upto is not None)
    for i, d in enumerate(acf):
        while ri < len(reports) and reports[ri][3] <= i:     # the cycles reported before this decision
            report(ri)
            ri += 1
        t = float(d["apply_frame"]) / RR.FPS
        g = float(d["new_period_f"]) if int(d["new_valid"]) == 1 else None
        votes = [float(d[f"src{s}_lag"]) if float(d[f"src{s}_r"]) > 0.05 else None for s in range(3)]
        # the event votes on integer frames, each over the newest EVENT_RING events, as the chip keeps them (plan 4.6)
        fr = int(d["apply_frame"])
        votes += [RR.ioi_period_frames(ek_f, fr), RR.ioi_period_frames(RR.merged_ring(ek_f, eh_f, fr), fr, None)]
        # the chip before 2026-12-03: no high-band events, so the merged vote was the kick vote
        votes_k = votes[:4] + [votes[3]]
        recent = completed_reps(s3)
        events_now = evidence(ek_f, fr)
        reopen = events_now and len(recent) == REOPEN_CYCLES and max(recent) < 0.0
        L = sup.decide(t, g, reopen=reopen, evidence=events_now)
        if sup.locked and not first_lock:
            first_lock.append(fr)
        # S2 against the period in force: today's decision g (the lock L once S1 controls the period, 4c);
        # both are reported so the phase 3 port can match either. Like S1's decisions, agreement needs music: without
        # kick events in the last 2 s it is undefined (nan). On room noise the ACF sources still find "periodicity"
        # above the 0.05 floor and the decision stays valid, so agree read 0-0.7 on A9 until 2026-12-04 (plan 4.6 L2).
        agree = lambda period, v: RR.agreement(period, v) if events_now else float("nan")  # noqa: E731
        lock_tl.append((t, L))
        dec.append({"t": t, "g": g, "L": L, "locked": sup.locked, "agree": agree(g, votes), "agree_lock": agree(L, votes),
                    "agree_kick_only": agree(g, votes_k), "reopen": reopen, "events": events_now,
                    "lock_support": sup.lock_support(), "votes": votes, "reports_before": ri})
    while ri < len(reports):                                  # cycles reported after the last decision
        report(ri)
        ri += 1
    return {"ek": ek, "eh": eh, "cycles": cyc, "s3": s3, "s3_raw": s3_raw, "s5": s5, "dec": dec,
            "switches": sup.switches, "cycle_starts": cyc_t,
            "lock_timeline": sorted(lock_tl, key=lambda x: x[0])}


def cycle_lock_of(sup, first_lock: int | None, start_f: float) -> float | None:
    """The lock S3 follows for a cycle, at its report (plan 4.5, 4.7; RhythmSignals::onCycle): S1's lock after the
    report's boundary (a switch applied there is in force for the cycle it starts). Its family is the one in force at
    the cycle's start: after the first lock the family changes only at a boundary. None before S1's first lock (until
    then L follows g, which is not a lock) and for a cycle that started before the decision S1 first locked at
    (first_lock, its frame: a forward phase correction reports a cycle at a decision, after its start).

    LOCK_RULE "before" (run_signals) replays the reference until 2026-12-05: the lock as of the last decision, locked
    or not, without the boundary's switch. The lock is a repetition.Lock carrying S1's switch count, as the chip's."""
    if not sup.locked or first_lock is None or not first_lock <= start_f:
        return None
    return REP.Lock(sup.L, sup.switches)   # with its identity: S3's same lock is S1's (Repetition.same_lock)


def completed_reps(s3: list[dict], n: int = REOPEN_CYCLES) -> list[float]:
    """S3's repPred of the last n cycles that have ended (s3 holds only those: a cycle is scored when the next one is
    reported), nan ones dropped: what S1's re-open may read at a decision. An unscored cycle among the last n leaves
    fewer than n, so the re-open waits for two scored cycles in a row (RhythmSignals' recentReps_)."""
    return [x["rep"] for x in s3[-n:] if not np.isnan(x["rep"])]


def flips_per_min(periods: list[float | None], t: list[float]) -> float:
    prev, n = None, 0
    for p in periods:
        if p is None:
            continue
        if prev is not None and not RR.same_family(p, prev):
            n += 1
        prev = p
    span = (t[-1] - t[0]) / 60 if len(t) > 1 else 0
    return n / span if span > 0 else float("nan")


def t1_of(dec_t: np.ndarray, dec_L: list, row_t: np.ndarray, beat_s: float) -> np.ndarray:
    """Per row: the period in force (step function of the decisions) within 4% of the beat x {1/2,1,2,4}."""
    L = np.array([np.nan if x is None else x for x in dec_L], float)
    idx = np.searchsorted(dec_t, row_t, side="right") - 1
    cur = np.where(idx >= 0, L[np.clip(idx, 0, len(L) - 1)], np.nan)
    beat_f = beat_s * RR.FPS
    ok = np.zeros(len(row_t), bool)
    for m in (0.5, 1.0, 2.0, 4.0):
        ok |= np.abs(cur / (beat_f * m) - 1.0) <= C.TOL
    return ok


def window_means(wins: list[dict], sig: dict, lag: float, row_t: np.ndarray, t1_sup: np.ndarray) -> None:
    """Add each new signal's mean (and the supervised T1s) to the phase-1 windows, on their clock (audio - lag)."""
    dt = np.array([d["t"] for d in sig["dec"]]) - lag
    st = np.array([x["t"] for x in sig["s3"]]) - lag
    ct = np.array([c[0] for c in sig["cycles"]]) - lag     # the tracker's cycles (the fold's pattern at each start)
    et = np.array([x[0] for x in sig["s5"]]) - lag
    tl = row_t - lag
    def mean_in(times, vals, w0, w1):  # noqa: E306
        m = (times >= w0) & (times < w1)
        v = np.asarray(vals, float)[m] if m.any() else np.array([])
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else float("nan")
    for w in wins:
        w0, w1 = w["t0"], w["t0"] + C.WIN_S
        w["lock_support"] = mean_in(dt, [d["lock_support"] for d in sig["dec"]], w0, w1)
        w["agree"] = mean_in(dt, [d["agree"] for d in sig["dec"]], w0, w1)
        w["agree_lock"] = mean_in(dt, [d["agree_lock"] for d in sig["dec"]], w0, w1)
        w["agree_kick_only"] = mean_in(dt, [d["agree_kick_only"] for d in sig["dec"]], w0, w1)
        w["sync"] = mean_in(et, [x[1] for x in sig["s5"]], w0, w1)
        w["dphase_ms"] = mean_in(et, [x[2] for x in sig["s5"]], w0, w1)
        w["rep_pred"] = mean_in(st, [x["rep"] for x in sig["s3"]], w0, w1)
        w["rep_n"] = mean_in(st, [x["n"] for x in sig["s3"]], w0, w1)
        w["peakiness"] = mean_in(ct, [RR.peakiness(c[3]) for c in sig["cycles"]], w0, w1)
        rm = (tl >= w0) & (tl < w1)
        w["T1_sup"] = float(t1_sup[rm].mean()) if rm.any() else float("nan")


# --- per track -------------------------------------------------------------------------------------------


def prepare(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    from blinky_scoring.drum_scoring import load_drum_labels
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    rows, cycles, frames, acf, reports = harness_run(exe, pcm, tmpd, stem, fps)
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    det, _ = C.edges(rows)
    chk = C.detection_lag(det, labels, end, HL.ONSET_S, f"{stem} onsets")
    lag = chk.lag_s
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    return {"stem": stem, "rows": rows, "cycles": cycles, "frames": frames, "acf": acf, "reports": reports, "lag": lag,
            "lag_check": chk,
            "det": det - lag,
            "kicks": kicks, "snares": snares, "beat_s": g["beat_s"], "end": end}


def s3_cycles(cycles: list[C.TrackerCycle], s3: list[dict]) -> list[C.TrackerCycle]:
    """S3's bins as T3 predictions, for score_windows: each scored S3 cycle is the tracker's cycle it ran on (its
    report, `i`), predicting S3's counts before it (p) in place of the fold's pattern. (Until 2026-12-06 they went in
    as pattern-dump entries at the first wrapped row after the start, and score_windows rebuilt the start from the
    row's phase.)"""
    return [cycles[x["i"]]._replace(pattern=np.asarray(x["p"], float)) for x in s3]


def fit_delta(tracks: list[dict], key: str = "k", curve: dict | None = None) -> dict[str, float]:
    """Leave-one-track-out delta for a picker: for each track, the delta that maximizes the mean event F on the
    other tracks, against the human kicks (key "k": bass flux) or snares (key "h": the chip's high-band flux), the
    events scored inside the labels' span (event_score). Key "all" in the result is the fit on every track (the chip's
    constant)."""
    grid, ev, ref = (DELTA_GRID, kick_events, "kicks") if key == "k" else (HIGH_DELTA_GRID, high_events, "snares")
    f = {tr["stem"]: [event_score(ev(tr["frames"], d), tr[ref], label_span(tr))["f"] for d in grid] for tr in tracks}
    out = {}
    for tr in tracks:
        others = np.array([f[s] for s in f if s != tr["stem"]])
        out[tr["stem"]] = float(grid[int(np.argmax(others.mean(axis=0)))])
    out["all"] = float(grid[int(np.argmax(np.array(list(f.values())).mean(axis=0)))])
    if curve is not None:   # the mean F over the tracks at each grid delta, for the record
        curve.update({float(d): round(float(m), 4) for d, m in zip(grid, np.array(list(f.values())).mean(axis=0))})
    return out


def label_span(tr: dict) -> tuple[float, float]:
    """The interval prepare() keeps labels in: [WARMUP_S, end]."""
    return WARMUP_S, tr["end"]


def study_track(tr: dict, delta_k: float, delta_h: float = DEFAULT_DELTA_H) -> dict:
    rows, cycles = tr["rows"], tr["cycles"]
    sig = run_signals(rows, cycles, tr["frames"], tr["acf"], tr["reports"], delta_k=delta_k, delta_h=delta_h)
    wins, _, _ = C.score_windows(rows, cycles, tr["kicks"], tr["snares"], tr["det"], tr["lag"], tr["beat_s"], tr["end"])
    wins_s3, _, _ = C.score_windows(rows, s3_cycles(cycles, sig["s3"]), tr["kicks"], tr["snares"], tr["det"], tr["lag"],
                                    tr["beat_s"], tr["end"])
    row_t = rows["t_ms"] / 1000.0
    dec_t = np.array([d["t"] for d in sig["dec"]])
    # the period in force: each decision's L, and a boundary switch from its boundary on (not from the next decision)
    t1_sup = t1_of(np.array([x[0] for x in sig["lock_timeline"]]), [x[1] for x in sig["lock_timeline"]], row_t,
                   tr["beat_s"])
    window_means(wins, sig, tr["lag"], row_t, t1_sup)
    for w, w3 in zip(wins, wins_s3):
        w["T3_s3"] = w3["T3"]
    mean = lambda k: round(float(np.nanmean([w[k] for w in wins])), 3)  # noqa: E731
    eh_chip = high_events(tr["frames"], DEFAULT_DELTA_H)
    span = label_span(tr)
    n_in = lambda ev: int(((np.asarray(ev) >= span[0]) & (np.asarray(ev) <= span[1])).sum())  # noqa: E731
    return {"track": tr["stem"], **tr["lag_check"].as_dict(), "delta_k": delta_k,
            "events": event_score(sig["ek"], tr["kicks"], span),
            "delta_h": delta_h, "high_events": {**event_score(sig["eh"], tr["snares"], span), "n": n_in(sig["eh"]),
                                                "snares": len(tr["snares"])},
            "high_events_chip": {**event_score(eh_chip, tr["snares"], span), "n": n_in(eh_chip)},
            "flips_raw": round(flips_per_min([d["g"] for d in sig["dec"]], list(dec_t)), 2),
            "switches_sup": round(sig["switches"] / max(1e-9, (dec_t[-1] - dec_t[0]) / 60), 2),
            "T1": mean("T1"), "T1_sup": mean("T1_sup"),
            "T3": mean("T3"), "T3_s3": mean("T3_s3"), "dphase_ms": mean("dphase_ms"), "windows": wins}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def report(rows: list[dict], sig_eval: list[dict], fit_h: dict | None = None) -> str:
    L = ["## Phase 2: reference signals on the reviewed tracks", "",
         "### Kick events (un-biased picker on the bass flux, delta leave-one-track-out)", "",
         "| track | delta | recall | precision | F | latency ms |", "|---|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {r['delta_k']} | {e['recall']} | {e['precision']} | {e['f']} | {e['latency_ms']} |")
    L += ["", "### High-band events against the snares (picker on getHighFlux, delta leave-one-track-out; "
          f"all-tracks fit {fit_h['all'] if fit_h else '-'}, chip HIGH_DELTA {DEFAULT_DELTA_H:g})", "",
          "| track | delta | recall | precision | F | latency ms | events | snares | F at chip delta |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e, c = r["high_events"], r["high_events_chip"]
        L.append(f"| {r['track']} | {r['delta_h']} | {e['recall']} | {e['precision']} | {e['f']} | {e['latency_ms']} | "
                 f"{e['n']} | {e['snares']} | {c['f']} |")
    hf = [r["high_events"]["f"] for r in rows]
    L.append(f"| mean (range) | | | | {np.mean(hf):.3f} ({min(hf):.3f}-{max(hf):.3f}) | | | | "
             f"{np.mean([r['high_events_chip']['f'] for r in rows]):.3f} |")
    L += ["", "### S1: period supervisor", "",
          "| track | flips/min raw | switches/min S1 | T1 raw | T1 S1 |",
          "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | {r['flips_raw']} | {r['switches_sup']} | {f3(r['T1'])} | {f3(r['T1_sup'])} |")
    L += ["", "### S3 vs the fold: next-cycle kick prediction (T3), and S5's dPhaseMs", "",
          "| track | T3 fold | T3 S3 bins | dPhaseMs |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | {f3(r['T3'])} | {f3(r['T3_s3'])} | {f3(r['dphase_ms'])} |")
    L += ["", "### Each signal against correctness (as phase 1)", "",
          "| signal | T1 AUROC | T1 tracks +/- | T1 low-q ratio | T3 AUROC | T3 tracks +/- | T3 low-q ratio | rho T2 | rho T3 | vote |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in sig_eval:
        vote = ", ".join(k[-2:] for k in ("votes_T1", "votes_T3") if s[k]) or "no"
        L.append(f"| {s['signal']} | {f3(s['T1_auroc'])} | {s['T1_tracks_pos_neg'][0]}/{s['T1_tracks_pos_neg'][1]} | "
                 f"{f3(s['T1_lowq_fail_ratio'])} | {f3(s['T3_auroc'])} | {s['T3_tracks_pos_neg'][0]}/{s['T3_tracks_pos_neg'][1]} | "
                 f"{f3(s['T3_lowq_fail_ratio'])} | {f3(s['T2_spearman'])} | {f3(s['T3_spearman'])} | {vote} |")
    return "\n".join(L)


def synthetic_debug(exe: str, names: list[str], tmpd: Path, fps: float = 60.0) -> dict:
    """Full traces of the reference signals on synthetic scenarios, for diagnosing L2 failures in one run, at the
    loop rate fps (--fps)."""
    import synth as SY
    out = {}
    for name in names:
        pcm, truth = SY.scenario(name)
        p = tmpd / f"{name}.pcm"
        pcm.tofile(p)
        rows, cycles, frames, acf, reports = harness_run(exe, p, tmpd, name, fps)
        sig = run_signals(rows, cycles, frames, acf, reports)
        k = np.asarray(truth.kicks)
        ek = sig["ek"]
        missed = [round(float(x), 3) for x in k if not len(ek) or np.min(abs(ek - x - 0.015)) > EVENT_TOL]
        out[name] = {
            "sections": truth.sections, "beat_frames": round(truth.beat_s * RR.FPS, 3) if truth.beat_s else None,
            "events": len(ek), "kicks": len(k), "missed_kicks": missed,
            "decisions": [(round(d["t"], 2), None if d["g"] is None else round(d["g"], 2),
                           None if d["L"] is None else round(d["L"], 2)) for d in sig["dec"]][::5],
            "cycles": [(round(c[0], 3), round(c[1] * RR.FPS, 2), [round(float(x), 3) for x in c[2]]) for c in sig["cycles"]],
            "s3": [(round(x["t"], 2), round(x["period_f"], 2), x["remap"], None if not np.isfinite(x["rep"]) else round(x["rep"], 3))
                   for x in sig["s3"]],
            "s5": [(round(x[0], 3), round(x[3] * 1000, 1), round(x[2], 1)) for x in sig["s5"]],
            "event_t": [round(float(x), 3) for x in ek],
            "phase_rows": [(round(float(t) / 1000, 3), round(float(ph), 4)) for t, ph in zip(rows["t_ms"][::6], rows["phase"][::6])],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", help="comma-separated scenarios: print full traces instead of the study")
    a = ap.parse_args()
    if a.synthetic:
        with tempfile.TemporaryDirectory() as tmp:
            dbg = synthetic_debug(a.harness, a.synthetic.split(","), Path(tmp), a.fps)
        for name, d in dbg.items():
            print(f"== {name}: events {d['events']} kicks {d['kicks']} missed {d['missed_kicks'][:20]}")
        if a.json:
            a.json.write_text(json.dumps(dbg, default=float))
        return 0
    ffmpeg = find_ffmpeg(a.ffmpeg)
    with tempfile.TemporaryDirectory() as tmp:
        tracks = [prepare(s, a.harness, a.fps, ffmpeg, Path(tmp)) for s in reviewed()]
    curve_h: dict = {}
    deltas, deltas_h = fit_delta(tracks), fit_delta(tracks, "h", curve_h)
    hq = {tr["stem"]: [round(float(np.percentile(tr["frames"]["highflux"], q)), 6) for q in (50, 90, 99, 99.9)]
          for tr in tracks}
    rows = []
    for tr in tracks:
        rows.append(study_track(tr, deltas[tr["stem"]], deltas_h[tr["stem"]]))
        r = rows[-1]
        print(f"{r['track']:28s} events F {r['events']['f']}  high F {r['high_events']['f']} "
              f"({r['high_events']['n']} ev, delta {r['delta_h']})  T1 {r['T1']} -> {r['T1_sup']}  "
              f"T3 {r['T3']} vs S3 {r['T3_s3']}", flush=True)
    sig_eval = C.evaluate(rows, NEW_SIGNALS + ["plp_conf"])
    text = "\n".join([report(rows, sig_eval, deltas_h), ""] + HL.summary([tr["lag_check"] for tr in tracks]))
    print("\n" + text)
    print("\nhigh delta: mean F over the tracks per grid delta " + ", ".join(f"{d:g}:{v}" for d, v in curve_h.items()))
    print("highflux q50/90/99/99.9 per track " + json.dumps(hq))
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows, "signals": sig_eval, "delta_k": deltas, "delta_h": deltas_h,
                                      "high_f_curve": curve_h, "highflux_q": hq},
                                     indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
