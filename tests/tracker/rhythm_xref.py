"""The firmware's RhythmSignals against the independent phase 2 references (docs/COUPLED_RHYTHM_PLAN_2026_12.md, L3).

test_rhythm_signals_parity.py compares the C++ with rhythm_signals_ref.py, a mirror written to copy it. A mirror
copies the C++'s mistakes too: until 2026-12-03 it copied the high-band delta, so parity passed while the chip's
high band never fired. This module compares the firmware's own outputs (the harness's --signals-trace: every call
the tracker made into RhythmSignals, its inputs and the outputs after it) with the references the phase 2 study
measured with, which were written before the port and share no code with it:

  events     rhythm_ref.pick_events + phase2_study's presence gate, on the firmware's exact inputs (the trace) and,
             as the study ran them, on the frame dump (phase2_study.kick_events / high_events)
  S1         rhythm_ref.Supervisor driven by the firmware's decisions, cycle boundaries and kick events
  lockSupport the reference's 8 s boxcar share vs the firmware's 8 s exponential average (a firmware-only choice:
             checked against its own closed form, the boxcar difference is reported)
  S2         rhythm_ref.ioi_period_frames + agreement on the firmware's votes; the source votes themselves against
             the study's (the acf trace's per-source lags), asserted since 2026-12-04
  S3         repetition.Repetition (float counts, no ring, no bin cap) driven by the firmware's cycles, lock and
             kick events
  peakiness  rhythm_ref.peakiness on the firmware's pattern; and against the harness pattern dump at the wrap

Where the firmware differs from the reference by design (single-precision arithmetic, Q8 counts, the 88-bin cap, the
exponential lockSupport, the cycle-start peakiness), each comparison names the difference and either checks that it
never bound on the input (the cap, S3's kick ring, S1's window) or bounds it with a tolerance stated next to it. The
event rings (the newest 96 of each kind) are part of the design on both sides (plan 4.6). Every boundary (the 4%
families, the 60% and 20% shares, the 2 s evidence, the 8 s window, the 64-frame interval) is defined once and computed
exactly on both sides, so no comparison needs a tie exception (2026-12-04). Every disagreement is listed.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import phase2_study as P
import repetition as REP
import rhythm_ref as RR
import rhythm_signals_ref as M
from confidence_study import read_patterns, tracker_cycles

FPS = 62.5
KICK_DELTA = 0.02                  # RhythmSignals::KICK_DELTA, the kick delta's floor (phase2_study.DEFAULT_DELTA_K)
HIGH_DELTA = 0.002745              # RhythmSignals::HIGH_DELTA (phase2_study.DEFAULT_DELTA_H, the all-tracks fit)
PRESENCE_FRAMES = 125              # phase2_study.PRESENCE_S (2 s) in frames
EVIDENCE_FRAMES = 125              # S1's and S2's music gate: a kick event at most 2 s back, inclusive (plan 4.5)
SUP_WIN = 48                       # RhythmSignals' supervisor window entries (every decision S1 read in T_switch)
MAX_BINS = 88                      # RhythmSignals' S3 bin cap
SUPPORT_TAU = 8.0 * FPS            # RhythmSignals' lockSupport time constant (frames)
# trace output columns (rhythm_signals_ref.parse_trace)
O_L, O_LOCKED, O_SUP, O_AGREE, O_AGREE_L, O_REP, O_REPN, O_PEAK, O_SW, O_KICKS, O_TRUST, O_HIGHS = range(12)


# --- harness ---------------------------------------------------------------------------------------------


@dataclass
class Run:
    """One harness run's outputs, read back."""
    trace: list                    # rhythm_signals_ref.parse_trace
    frames: np.ndarray             # --frame-features
    acf: np.ndarray                # --acf-trace
    pats: list                     # --pattern-dump (t s, period frames, pattern): the dump's wraps, for its L3 check
    rows_path: Path
    files: dict = field(default_factory=dict)
    cycles: list = field(default_factory=list)   # confidence_study.tracker_cycles: the tracker's cycles (T3's)
    decisions: list = field(default_factory=list)   # kick_decisions: the kick evidence's decisions (the kick gate)

    @property
    def f_rows(self) -> list[tuple[int, list, tuple]]:
        """(trace index, inputs, outputs) of every onFrame call."""
        return [(i, ins, out) for i, (k, ins, out) in enumerate(self.trace) if k == "F"]


def harness(exe: str, pcm: Path, d: Path, extra=(), fps: float = 60.0, seed: int = 1) -> dict[str, Path]:
    """Run the harness with every dump this module reads; returns the file paths. seed: the harness's loop-jitter
    seed (1 unless a study measures run to run)."""
    d.mkdir(parents=True, exist_ok=True)
    f = {k: d / f"{k}.csv" for k in ("rows", "pat", "frames", "acf", "sig")}
    subprocess.run([exe, str(pcm), str(f["rows"]), str(fps), "0.25", str(seed), f"--pattern-dump={f['pat']}",
                    f"--frame-features={f['frames']}", f"--acf-trace={f['acf']}", f"--signals-trace={f['sig']}",
                    *extra], check=True)
    return f


def load(files: dict[str, Path]) -> Run:
    return Run(trace=M.parse_trace(files["sig"]),
               frames=np.genfromtxt(files["frames"], delimiter=",", names=True),
               acf=np.atleast_1d(np.genfromtxt(files["acf"], delimiter=",", names=True)),
               pats=read_patterns(files["pat"]), rows_path=files["rows"], files=dict(files),
               cycles=tracker_cycles(files["sig"]), decisions=kick_decisions(files["sig"]))


KE_AT = 12   # the kick evidence's 8 trace fields (kick_evidence_xref.KE_AT): decided total, ..., event frame, P, n, kick


def kick_decisions(sig: Path) -> list[tuple[int, int, bool]]:
    """(trace index, event frame, kick) of every kick-evidence decision in a --signals-trace, in order: the line where
    the decided total steps. The kick gate's input (plan 4.25): S3 reads an event as confirmed unless the kick evidence
    rejected it by the time the cycle is learned."""
    out, prev = [], 0
    for i, line in enumerate(Path(sig).read_text().splitlines()):
        o = line.split("|")[1].split(",")
        if len(o) < KE_AT + 7:
            raise ValueError(f"trace line without the kick evidence's fields: {line[:80]}")
        d = int(o[KE_AT])
        if d > prev:
            out.append((i, int(o[KE_AT + 3]), bool(int(o[KE_AT + 6]))))
        prev = d
    return out


class Rejections:
    """The events the kick evidence rejected, as of a trace index (decisions in order; upto() only moves forward)."""

    def __init__(self, decisions: list[tuple[int, int, bool]]):
        self.d = decisions
        self.i = 0
        self.rejected: set[int] = set()
        self.at = -1

    def upto(self, at: int) -> set[int]:
        if at < self.at:
            raise ValueError("Rejections.upto moves forward only")
        self.at = at
        while self.i < len(self.d) and self.d[self.i][0] <= at:
            if not self.d[self.i][2]:
                self.rejected.add(self.d[self.i][1])
            self.i += 1
        return self.rejected


# --- events ----------------------------------------------------------------------------------------------


def fw_event_rows(run: Run, col: int = O_KICKS) -> np.ndarray:
    """Indices (into the onFrame calls) where the firmware's traced event count steps: its events."""
    out, prev = [], 0
    for n, (_, _, o) in enumerate(run.f_rows):
        if o[col] > prev:
            out.append(n)
        prev = o[col]
    return np.asarray(out, int)


def frame_numbers(run: Run) -> np.ndarray:
    return np.asarray([int(ins[0]) for _, ins, _ in run.f_rows], np.int64)


def kick_or_fixed_delta(x: np.ndarray, col: int, delta: float) -> np.ndarray:
    """The picker's delta per frame: the kicks' (bass flux, col 1) follows the flux's recent peaks, the highs' is fixed."""
    return RR.peak_delta(x, delta) if col == 1 else np.full(len(x), float(delta))


def ref_event_rows(run: Run, col: int, delta: float) -> np.ndarray:
    """The reference picker (rhythm_ref.pick_events, float64) on the firmware's exact inputs (the trace's onFrame
    inputs: bass flux col 1, high flux col 2), gated as phase2_study.gated does (an event counts within 2 s, here 125
    frames, after an un-biased SuperFlux onset of the presence picker). Indices into the onFrame calls."""
    x = np.asarray([ins[col] for _, ins, _ in run.f_rows], float)
    sf = np.asarray([ins[3] for _, ins, _ in run.f_rows], float)
    fr = frame_numbers(run)
    picks = RR.pick_events(x, kick_or_fixed_delta(x, col, delta))
    pres = RR.pick_events(sf, P.PRESENCE_DELTA, pre_avg=P.PRESENCE_AVG, min_gap=2)
    if not len(picks) or not len(pres):
        return picks[:0]
    j = np.searchsorted(pres, picks, side="right") - 1
    ok = (j >= 0) & (fr[picks] - fr[pres[np.clip(j, 0, len(pres) - 1)]] <= PRESENCE_FRAMES)
    return picks[ok]


def pick_margin(x: np.ndarray, n: int, delta: float) -> float:
    """How close frame n is to a picker decision boundary (float64): the smaller of |x - max of the look-back| (when
    not the max) and |x - (mean + delta)|. Single precision can decide either way below ~1e-6 of the values."""
    a, b = max(0, n - RR.PRE_MAX), max(0, n - RR.PRE_AVG)
    m1 = float(x[n] - x[a:n + 1].max())
    m2 = float(x[n] - (x[b:n + 1].mean() + delta))
    return min(abs(m1) if m1 < 0 else math.inf, abs(m2))


def diff_rows(fw: np.ndarray, ref: np.ndarray) -> tuple[list[int], list[int]]:
    s_fw, s_ref = set(fw.tolist()), set(ref.tolist())
    return sorted(s_fw - s_ref), sorted(s_ref - s_fw)


def compare_events_exact(run: Run, which: str) -> dict:
    """Firmware events vs the reference picker on the same inputs. Identical, except a frame where the float64
    reference sits within TIE of a decision boundary (single precision may decide it the other way) and the next
    MIN_GAP frames after such a frame (one flipped pick moves the minimum-gap decision behind it). Every difference
    is listed with its margin."""
    col, out_col, delta = (1, O_KICKS, KICK_DELTA) if which == "kick" else (2, O_HIGHS, HIGH_DELTA)
    fw = fw_event_rows(run, out_col)
    ref = ref_event_rows(run, col, delta)
    x = np.asarray([ins[col] for _, ins, _ in run.f_rows], float)
    only_fw, only_ref = diff_rows(fw, ref)
    deltas = kick_or_fixed_delta(x, col, delta)
    diffs, unexplained, ties = [], [], []
    for n, side in sorted([(n, "fw") for n in only_fw] + [(n, "ref") for n in only_ref]):
        m = pick_margin(x, n, deltas[n])
        tie = m <= TIE * max(1e-3, abs(float(x[n])))
        after_tie = any(0 < n - t <= RR.MIN_GAP for t in ties)
        if tie:
            ties.append(n)
        d = {"row": int(n), "only": side, "x": float(x[n]), "margin": m, "tie": tie or after_tie}
        diffs.append(d)
        if not d["tie"]:
            unexplained.append(d)
    return {"which": which, "fw": len(fw), "ref": len(ref), "diffs": diffs, "unexplained": unexplained}


TIE = 1e-5   # relative: float32 has 24 bits (6e-8), the picker's mean of 7 values and delta add a few ulps


def compare_events_study(run: Run, which: str, tol_frames: int = 1) -> dict:
    """Firmware events vs the study's own events (phase2_study.kick_events / high_events on the frame dump, which
    prints the inputs rounded: bass flux to 5 decimals, high flux to 6), within tol_frames. Every difference listed:
    the rounding can create or break ties the exact comparison doesn't have."""
    out_col, ev, delta = ((O_KICKS, P.kick_events, KICK_DELTA) if which == "kick"
                          else (O_HIGHS, P.high_events, HIGH_DELTA))
    t = run.frames["t"].astype(float)
    fw = t[fw_event_rows(run, out_col)]
    ref = np.sort(ev(run.frames, delta))
    tol = tol_frames / FPS + 1e-6
    unmatched_fw = [float(e) for e in fw if not len(ref) or np.min(np.abs(ref - e)) > tol]
    unmatched_ref = [float(e) for e in ref if not len(fw) or np.min(np.abs(fw - e)) > tol]
    shifted = [float(e) for e in fw if len(ref) and 1e-6 < np.min(np.abs(ref - e)) <= tol]
    return {"which": which, "fw": len(fw), "ref": len(ref), "only_fw": unmatched_fw, "only_ref": unmatched_ref,
            "shifted": shifted}


# --- S1 --------------------------------------------------------------------------------------------------


def _reopen(rule: str, scored: list[float | None]) -> bool:
    """The re-open condition over S3's per-cycle repPred history (None = not scored): the last 2 ENDED cycles both
    scored and both < 0 (phase2_study's online, lock-following S3 since #251; the firmware since 2026-12-04, which
    before read the last 2 scored cycles however far back: rule "firmware_before", reported). Both read the
    lock-following S3, whose repPred the replay takes from the firmware's trace."""
    if rule == "firmware_before":
        vals = [v for v in scored if v is not None][-2:]
        return len(vals) == 2 and max(vals) < 0.0
    last = scored[-2:]
    return len(last) == 2 and all(v is not None for v in last) and max(last) < 0.0


def replay_supervisor(run: Run, reopen_rule: str = "firmware") -> dict:
    """rhythm_ref.Supervisor fed the firmware's own decisions (D calls: frame, g), cycle boundaries (C calls) and
    evidence (its kick events: one at most 125 frames back, inclusive, plan 4.5), compared after every decision with
    the firmware's traced lock. One rule each since 2026-12-04, the same on both sides (plan 4.5): the evidence
    boundary, the shares as integer tests, the window kept whole through a re-open, the run rule for "full", at most
    one decision read per 6 frames. reopen_rule "firmware_before" replays the chip's pre-2026-12-04 re-open (reported).

    The firmware's 48-entry window must hold every decision S1 read in the last T_switch: the reference's window (kept
    over T_switch) is checked against that bound at every decision (window_overflow)."""
    sup = RR.Supervisor()
    kicks: list[int] = []
    reps: list[float | None] = []
    prev_kicks = 0
    out = {"decisions": 0, "lock_mismatch": [], "locked_mismatch": [], "switches_fw": 0, "switches_ref": 0,
           "window_overflow": 0, "reopen_rule_diff": 0, "support": [], "series": []}
    for i, (kind, ins, o) in enumerate(run.trace):
        if kind == "F":
            if o[O_KICKS] > prev_kicks:
                kicks.append(int(ins[0]))
            prev_kicks = o[O_KICKS]
        elif kind == "C":
            sup.boundary()
            reps.append(None if math.isnan(o[O_REP]) else float(o[O_REP]))
            out["switches_fw"] = o[O_SW]
        elif kind == "D":
            frame, g = int(ins[0]), float(ins[1])
            ev = bool(kicks) and frame - kicks[-1] <= EVIDENCE_FRAMES
            ro_fw, ro_before = _reopen("firmware", reps), _reopen("firmware_before", reps)
            out["reopen_rule_diff"] += (ev and ro_fw) != (ev and ro_before)
            ro = ev and _reopen(reopen_rule, reps)
            was_locked = sup.locked
            L = sup.decide(frame / FPS, g if g > 0 else None, reopen=ro, evidence=ev)
            out["window_overflow"] += len(sup.window) > SUP_WIN
            out["decisions"] += 1
            out["series"].append((frame / FPS, 0.0 if L is None else L, sup.locked, sup.switches))
            fw_L, fw_locked = o[O_L], bool(o[O_LOCKED])
            ref_L = 0.0 if L is None else L
            if abs(fw_L - ref_L) > 1e-4 * max(1.0, abs(ref_L)):
                out["lock_mismatch"].append((i, frame, fw_L, ref_L))
            if fw_locked != sup.locked:
                out["locked_mismatch"].append((i, frame, fw_locked, sup.locked))
            # lockSupport: the firmware's exponential average, recomputed here from the reference's agreement
            # history (its own closed form), and the reference's boxcar share beside it. history grows only on a
            # decision S1 read (not dropped by the 6-frame rule).
            if was_locked and sup.locked and g > 0 and ev and sup.history and sup.history[-1][0] == frame / FPS:
                out["support"].append((frame, o[O_SUP], sup.lock_support(), sup.history[-1][1]))
    out["switches_ref"] = sup.switches
    out["support_check"] = _support_check(out.pop("support"))
    return out


def _support_check(rows: list) -> dict:
    """lockSupport. The firmware keeps an exponential average with tau 8 s of "this decision is in the lock's family",
    seeded with the first indicator after the lock; the reference the share over the last 8 s (a boxcar). Both
    average the same indicator over the same 8 s scale, but they weight it differently, so they are not equal
    pointwise: the firmware's is checked against its closed form here (within 1e-4, single precision), and the
    boxcar difference is reported (max and mean), not bounded."""
    if not rows:
        return {"n": 0}
    ema, prev, worst, diffs = None, None, 0.0, []
    for frame, fw, box, agree in rows:
        x = 1.0 if agree else 0.0
        if ema is None:
            ema = x
        else:
            ema += (1.0 - math.exp(-(frame - prev) / SUPPORT_TAU)) * (x - ema)
        prev = frame
        # A non-finite firmware value (support unmeasured after a lock) is a mismatch: max() would keep the old worst.
        worst = max(worst, abs(fw - ema)) if math.isfinite(fw) else math.inf
        diffs.append(abs(fw - box))
    return {"n": len(rows), "ema_max_err": worst, "boxcar_max_diff": float(np.max(diffs)),
            "boxcar_mean_diff": float(np.mean(diffs))}


# --- S2 --------------------------------------------------------------------------------------------------


def replay_agreement(run: Run) -> dict:
    """S2 on the firmware's own votes, by the reference: the source votes are the firmware's (the D call's lags and
    strengths, > 0.05), the kick vote rhythm_ref.ioi_period_frames over the firmware's kick events, the merged vote over
    the union of its kick and high-band events (one per frame), each over the newest EVENT_RING (plan 4.6: the chip's
    rings, defined so on both sides), agreement() against today's decision g and against the traced lock. Exact: the
    votes are on integer frames and the family test is cross-multiplied (rhythm_ref.within), so no boundary is left for
    single and double precision to decide differently (until 2026-12-04 this listed "ties" at exactly 4%, at an event
    exactly 8 s old and at a 64-frame interval).

    Reported: the decisions where an 8 s window held more than EVENT_RING events of a kind (`ring_bound_*`), and at how
    many the votes or agree differ from the reference's unbounded 8 s (`ring_*_changed`)."""
    kicks, highs = [], []
    pk = ph = 0
    out = {"decisions": 0, "agree_mismatch": [], "agree_lock_mismatch": [],
           "ring_bound_kick": 0, "ring_bound_high": 0, "ring_vote_changed": 0, "ring_agree_changed": 0,
           "series": []}
    for i, (kind, ins, o) in enumerate(run.trace):
        if kind == "F":
            fr = int(ins[0])
            if o[O_KICKS] > pk:
                kicks.append(fr)
            if o[O_HIGHS] > ph:
                highs.append(fr)
            pk, ph = o[O_KICKS], o[O_HIGHS]
        elif kind == "D":
            frame, g = int(ins[0]), float(ins[1])
            src = [float(ins[2 + s]) if (ins[5 + s] > 0.05 and ins[2 + s] > 0) else None for s in range(3)]

            def votes(ring):
                vk = RR.ioi_period_frames(kicks, frame, ring)
                merged = RR.merged_ring(kicks, highs, frame, ring) if ring else sorted(set(kicks) | set(highs))
                return src + [vk, RR.ioi_period_frames(merged, frame, None)]

            v_ring, v_full = votes(RR.EVENT_RING), votes(None)
            win = lambda ev: sum(1 for e in ev[-400:] if frame - e < RR.IOI_WINDOW_F)  # noqa: E731
            out["ring_bound_kick"] += win(kicks) > RR.EVENT_RING
            out["ring_bound_high"] += win(highs) > RR.EVENT_RING
            out["ring_vote_changed"] += v_ring[3:] != v_full[3:]
            P_g = g if g > 0 else None
            P_l = o[O_L] if o[O_L] > 0 else None
            # agreement needs music: a kick event at most 125 frames back (S1's evidence), else undefined
            music = bool(kicks) and frame - kicks[-1] <= EVIDENCE_FRAMES
            a = RR.agreement(P_g, v_ring) if music else math.nan
            al = RR.agreement(P_l, v_ring) if music else math.nan
            out["ring_agree_changed"] += not _same(a, RR.agreement(P_g, v_full) if music else math.nan)
            out["decisions"] += 1
            out["series"].append((frame / FPS, a, al))
            for got, want, P_, key in ((o[O_AGREE], a, P_g, "agree_mismatch"), (o[O_AGREE_L], al, P_l, "agree_lock_mismatch")):
                if not _same(got, want):
                    out[key].append((i, frame, got, want, P_, v_ring))
    return out


def _same(a: float, b: float, tol: float = 1e-6) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


SRC_TIE = 2e-5   # the chip's r (float, from Q24 integer ACF tables) vs the study's (double, from the float snapshot)
# On top of it, per decision and source, the study's src*_rtol: the bound Q24 quantization puts on the chip's r
# (tracker_harness.cpp: 2^-23 (1 + |r|) sum|x| / C[0]), which reaches 1e-4 on a quiet source (synthetic A8).


def source_votes_vs_study(run: Run) -> dict:
    """The firmware's per-source votes (AudioTracker::sourceVote, from its integer ACF tables) against the study's (the
    harness's acf trace: the same definition, computed in double from the snapshot): plan 4.6, each source's best beat
    lag is the lag in 20-80 frames (every lag) where its normalized autocorrelation is largest, a vote above 0.05.

    Asserted (failures): at every decision, per source, the same vote/no-vote, the same lag and the chip's value within
    tol of the study's, tol = SRC_TIE + the study's src*_rtol (the bound the chip's Q24 samples put on its value). The
    two compute in different precisions, so where two lags' values are equal within tol either may be the largest,
    and a value within tol of the 0.05 floor may vote on one side only: such a decision is a precision tie (counted,
    listed), recognised from the study's own values: the chip's lag is the study's runner-up (src*_lag2) and the two
    values are within 2 tol, or a value sits within tol of 0.05.
    Until 2026-12-04 the chip voted pass 1's strongest local maximum on its 2-lag grid instead (techno-minimal-01's
    source 0: a 1.5-beat lag on every decision)."""
    d_rows = [ins for k, ins, _ in run.trace if k == "D"]
    acf = run.acf
    out = {"decisions": len(d_rows), "acf_rows": len(acf), "sources": [], "mismatch": [], "precision_ties": []}
    n = min(len(d_rows), len(acf))
    for s in range(3):
        both = fam = lag = only_fw = only_study = 0
        ratios: dict = {}
        grid_both = grid_fam = 0
        grid_pairs: dict = {}
        for i, (ins, a) in enumerate(zip(d_rows[:n], acf[:n])):
            fw_lag, fw_r = int(ins[2 + s]), float(ins[5 + s])
            st_lag, st_r = int(a[f"src{s}_lag"]), float(a[f"src{s}_r"])
            st_lag2, st_r2 = int(a[f"src{s}_lag2"]), float(a[f"src{s}_r2"])
            tol = SRC_TIE + float(a[f"src{s}_rtol"])
            grid = int(a[f"src{s}_lag_grid"])      # the pre-2026-12-04 chip's rule, for the record
            if grid and st_r > 0.05:
                grid_both += 1
                grid_fam += RR.same_family(grid, st_lag)
                if not RR.same_family(grid, st_lag):
                    k = f"{grid}/{st_lag}"
                    grid_pairs[k] = grid_pairs.get(k, 0) + 1
            fw = fw_lag if (fw_r > 0.05 and fw_lag > 0) else None
            st = st_lag if st_r > 0.05 else None
            if fw and st:
                both += 1
                fam += RR.same_family(fw, st)
                lag += fw == st
                if not RR.same_family(fw, st):
                    k = f"{fw}/{st}"
                    ratios[k] = ratios.get(k, 0) + 1
            elif fw:
                only_fw += 1
            elif st:
                only_study += 1
            if fw is None and st is None:
                continue                                   # neither votes
            close = abs(fw_r - st_r) <= tol
            if fw and st and fw == st and close:
                continue                                   # the same vote
            rec = (i, s, fw_lag, round(fw_r, 7), st_lag, round(st_r, 7), f"tol {tol:.2g}")
            if fw and st:
                # another lag: the study's runner-up, equal to its best within precision (and the chip's value too)
                tie = fw != st and fw == st_lag2 and abs(st_r - st_r2) <= 2 * tol and close
            else:
                tie = abs(fw_r - 0.05) <= tol or abs(st_r - 0.05) <= tol   # one side under the floor
            (out["precision_ties"] if tie else out["mismatch"]).append(rec)
        top = sorted(ratios.items(), key=lambda kv: -kv[1])[:4]
        out["sources"].append({"both": both, "same_family": fam / both if both else float("nan"),
                               "same_lag": lag / both if both else float("nan"), "only_fw": only_fw,
                               "only_study": only_study, "off_family_lags_fw_study": top,
                               "grid_same_family": grid_fam / grid_both if grid_both else float("nan"),
                               "grid_off_family_lags": sorted(grid_pairs.items(), key=lambda kv: -kv[1])[:3]})
    return out


# --- S3 --------------------------------------------------------------------------------------------------


def cycle_lock(first_lock: int | None, frame: int, back: float, o: tuple) -> float:
    """The lock S3 follows for the cycle a C call begins: S1's lock in force at its start (plan 4.5, 4.7), as
    phase2_study.cycle_lock_of defines it. The traced lock after the call (a switch applied at this boundary is in
    force for the cycle it starts), or none (0) before S1's first lock (until then L follows g, which is not a lock) and
    for a cycle that started before the decision S1 first locked at (first_lock, its frame: a forward phase correction
    reports the cycle at a decision, back frames after its start). A repetition.Lock: the value with its identity, S1's
    switch count (S3 follows the same lock while it holds, RhythmSignals::s3Remap)."""
    sw = int(o[O_SW])   # the lock's identity: S1's switches so far (RhythmSignals' prevSw_; S3's same lock)
    if not o[O_LOCKED] or first_lock is None or not (first_lock <= np.float32(np.float32(frame) - np.float32(back))):
        return REP.Lock(0.0, sw)
    return REP.Lock(o[O_L], sw)


def first_lock_tracker():
    """A closure fed every trace call: returns the frame of the first decision after which S1 was locked (None
    before)."""
    state = {"f": None}

    def feed(kind, ins, o):
        if kind == "D" and state["f"] is None and o[O_LOCKED]:
            state["f"] = int(ins[0])
        return state["f"]
    return feed


def replay_section_memory(run: Run) -> dict:
    """repetition.Repetition (float counts) driven by the firmware's cycles: each C call scores the cycle the
    previous one began (start = frame - back, period = the call's period, the lock = the traced lock after that
    call), against the firmware's kick events, as RhythmSignals::scoreCycle does, and compared with the traced
    repPred and repN after the call.

    Firmware-only, by design: counts in Q8. Exact (2026-12-08, #385): S3 is repetition.Q8Repetition, which
    floors after every division as the chip's integer counts do, so repPred and repN compare within 1e-4 on every
    cycle (s3_xref compares the counts themselves). Until then the float reference was compared within
    Q8_TOL only on cycles whose counts were off the grid, and a remap to x2 and back (techno-dub-groove under #385)
    summed its halves back onto the grid with other values than the chip's truncated ones, then failed at 1e-4; cycles
    longer than 88 bins skipped (applied here too and counted); the newest 96 kick events (cycles where an event in the
    cycle had left the ring are counted, and fail: S3 must see every kick of the cycle it scores). An off-lock cycle
    runs the silence clock over its own bins (plan 4.7), as Repetition.silence."""
    kicks: list[int] = []
    pk = 0
    rep = None
    prev = None
    out = {"cycles": 0, "scored_fw": 0, "scored_ref": 0, "rep_mismatch": [], "repn_mismatch": [], "skipped_long": 0,
           "ring_bound": 0, "inexact_cycles": 0, "series": []}
    out["_rej"] = Rejections(run.decisions)   # the kick gate (plan 4.25)
    last_n = math.nan   # repN holds through a skipped cycle
    first_lock = first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind == "F":
            if o[O_KICKS] > pk:
                kicks.append(int(ins[0]))
            pk = o[O_KICKS]
            continue
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            out["cycles"] += 1
            out["_rejected"] = out["_rej"].upto(i)
            r_rep, r_n, rep, long_skip = _score_one(rep, prev, kicks, out, (frame, back))
            out["skipped_long"] += long_skip
            exact = rep is None or _q8_exact(rep)
            if not exact:
                out["inexact_cycles"] += 1   # can't happen with the Q8 step
            tol = 1e-4 if exact else Q8_TOL
            fw_rep, fw_n = o[O_REP], o[O_REPN]
            last_n = last_n if r_n is None else r_n
            out["series"].append(((prev[0] - prev[1]) / FPS, r_rep, last_n))   # the scored cycle's start
            out["scored_fw"] += not math.isnan(fw_rep)
            out["scored_ref"] += not math.isnan(r_rep)
            if not _same(fw_rep, r_rep, tol):
                out["rep_mismatch"].append((i, frame, fw_rep, r_rep, exact))
            if r_n is not None and not _same(fw_n, r_n, tol):
                out["repn_mismatch"].append((i, frame, fw_n, r_n, exact))
        prev = (frame, back, period, cycle_lock(fl, frame, back, o))
    for k in ("_quiet", "_rej", "_rejected"):
        out.pop(k, None)
    return out


Q8_TOL = 0.02   # repPred/repN after a truncating remap: one 1/256 count per bin moves p by < 1/256 / (n + 1)


def _q8_exact(rep: REP.Repetition) -> bool:
    a, b = rep.alpha * 256.0, rep.beta * 256.0
    return bool(np.all(np.abs(a - np.round(a)) < 1e-6) and np.all(np.abs(b - np.round(b)) < 1e-6))


def _fresh(nb: int, period_s: float, out: dict, old: REP.Repetition | None = None) -> REP.Repetition:
    """A new tracker for a (re)activation. The firmware's silence clocks (quiet_, frozen_) live outside S3's counts
    and survive a deactivation and a reset, as Repetition.reset() keeps them: carry them over."""
    rep = REP.Q8Repetition(nb, period_s, None)   # the chip's Q8 storage (replay_section_memory)
    rep.quiet_s, rep.frozen_s = (old.quiet_s, old.frozen_s) if old is not None else out.get("_quiet", (0.0, 0.0))
    return rep


def heard_window(cyc: tuple, nxt: tuple | None, period_f: float, nb: int) -> tuple[float, int]:
    """A cycle's collection end (frames from its start) and heard bins (RhythmSignals::heardBins), from its report
    cyc = (frame, back) and the next one's nxt = (frame, back) that ended it (plan 4.7, 2026-12-08): a forward phase
    correction can start the next cycle before this one's period is out. nxt None: a whole cycle."""
    if nxt is None:
        return float(period_f), nb
    end, nh = M.heard(cyc[0], cyc[1], period_f, nxt[0], nxt[1], nb)
    return float(end), int(nh)


def cycle_window(kicks: list[int], start_f: float, period_f: float, nb: int, end_f: float, nh: int):
    """The kick frames a cycle collects (from half a bin before its start to half a bin before its end, end_f from
    heard_window) and their bin mask (repetition.cycle_hits with the end and the heard bins)."""
    half = period_f / nb / 2
    end = min(period_f, end_f) if REP.HEARD_ONLY else period_f
    in_cycle = [k for k in kicks if start_f - half <= k < start_f + end - half]
    hits = REP.cycle_hits(np.asarray(in_cycle, float) / FPS, start_f / FPS, period_f / FPS, nb, end_f / FPS, nh)
    return in_cycle, hits


def _score_one(rep, prev, kicks, out, nxt=None):
    """One cycle, as RhythmSignals::scoreCycle orders it, with the reference's tracker. nxt: the next cycle's report
    (frame, back), which ends this one (None: a whole cycle). Returns (repPred or nan, repN or None, the tracker (None =
    inactive), 1 if skipped as too long)."""
    frame, back, period_f, lock = prev
    start_f = frame - back
    period_s = period_f / FPS
    if lock > 0 and not RR.same_family(period_f, lock):
        # off the lock: skipped (the counts unchanged, no repN reported); the silence clock runs over the cycle's own
        # bins (plan 4.7)
        if rep is not None:
            rep.silence(bool(REP.cycle_hits(np.asarray(kicks, float) / FPS, start_f / FPS, period_s,
                                            REP.n_bins(period_s)).any()), period_s)
        return math.nan, None, rep, 0
    lock_s = lock / FPS if lock > 0 else None   # S3 follows the lock (Repetition.remap, RhythmSignals::followLock)
    if rep is None:
        nb = REP.n_bins(period_s)
        if nb > MAX_BINS:
            return math.nan, None, None, 1
        rep = _fresh(nb, period_s, out)
        rep.follow_lock(lock_s)
    elif abs(period_f / (rep.cycle_s * FPS) - 1.0) > 1e-3:
        how = rep.remap(period_s, lock_s=lock_s)
        if rep.nb > MAX_BINS:
            # RhythmSignals::s3Remap refuses a remap past the cap; the cycle then resets to its own bin count, or
            # deactivates S3 (counted) when that is past the cap too. A reset (cross-family) past the cap deactivates.
            nb = REP.n_bins(period_s)
            if how == "reset" or nb > MAX_BINS:
                out["_quiet"] = (rep.quiet_s, rep.frozen_s)
                return math.nan, None, None, 1
            rep = _fresh(nb, period_s, out, rep)
            rep.follow_lock(lock_s)
    # the firmware sees only its newest 96 kicks; a cycle cut short by the next start learns its heard bins (4.7)
    end_f, nh = heard_window((frame, back), nxt, period_f, rep.nb)
    in_cycle, hits = cycle_window(kicks, start_f, period_f, rep.nb, end_f, nh)
    if in_cycle and kicks.index(in_cycle[0]) < len(kicks) - RR.EVENT_RING:
        out["ring_bound"] += 1
    rejected = out.get("_rejected", set())
    conf = REP.cycle_conf(np.asarray(in_cycle, float) / FPS, [k not in rejected for k in in_cycle], start_f / FPS,
                          period_s, rep.nb, end_f / FPS, nh)
    o = rep.step(hits, conf, nh)
    return o["rep"], o["n"], rep, 0


# --- S1: the phase 2 study's own run against the chip ------------------------------------------------------


def chip_decisions(run: Run) -> list[dict]:
    """Per onDecision call, what the chip's S1 saw and decided: the frame, today's period g (None when <= 0), the
    evidence (one of its kick events at most 125 frames back), the re-open (that evidence and the last two ended
    cycles both scored and < 0, from the traced repPred), the cycle boundaries since the previous decision (C calls)
    and the traced lock after it (None when 0)."""
    kicks: list[int] = []
    reps: list[float | None] = []
    prev_kicks, bounds, out = 0, 0, []
    for kind, ins, o in run.trace:
        if kind == "F":
            if o[O_KICKS] > prev_kicks:
                kicks.append(int(ins[0]))
            prev_kicks = o[O_KICKS]
        elif kind == "C":
            bounds += 1
            reps.append(None if math.isnan(o[O_REP]) else float(o[O_REP]))
        elif kind == "D":
            frame, g = int(ins[0]), float(ins[1])
            ev = bool(kicks) and frame - kicks[-1] <= EVIDENCE_FRAMES
            out.append({"frame": frame, "g": g if g > 0 else None, "evidence": ev, "reopen": ev and _reopen("firmware", reps),
                        "bounds": bounds, "L": o[O_L] if o[O_L] > 0 else None, "locked": bool(o[O_LOCKED])})
            bounds = 0
    return out


def study_decisions(sig: dict) -> list[dict]:
    """The same per decision from phase2_study.run_signals' result: its decision frame, g, evidence, re-open, the
    tracker's cycle reports it applied as boundaries since the previous decision, and its lock."""
    out, before = [], 0
    for d in sig["dec"]:
        out.append({"frame": int(round(d["t"] * FPS)), "g": d["g"], "evidence": bool(d["events"]),
                    "reopen": bool(d["reopen"]), "bounds": d["reports_before"] - before, "L": d["L"], "locked": None})
        before = d["reports_before"]
    return out


def reports_of(run: Run) -> list[tuple[int, float, float, int]]:
    """phase2_study.tracker_reports from a loaded trace: the C calls' inputs (frame, back, period) and the decisions
    before each."""
    out, nd = [], 0
    for kind, ins, _ in run.trace:
        if kind == "D":
            nd += 1
        elif kind == "C":
            out.append((int(ins[0]), float(ins[1]), float(ins[2]), nd))
    return out


def _same_period(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-4 * max(1.0, abs(b))


def compare_decisions(chip: list[dict], study: list[dict], context: int = 40) -> dict:
    """Decision by decision: where the study's S1 inputs (g, evidence, re-open, boundaries since the previous
    decision) and its lock differ from the chip's. Locks are compared as values and as families (the chip's lock in
    another family than the study's is what T1 sees). first_lock_diff: the first decision whose lock differs, with
    every input difference in the `context` decisions up to it. diff_runs: (first index, frame, length) of each run of
    consecutive decisions whose locks differ; max_diff_run the longest."""
    n = min(len(chip), len(study))
    out = {"decisions": n, "chip_decisions": len(chip), "study_decisions": len(study), "frame": 0, "g": 0,
           "evidence": 0, "reopen": 0, "bounds": 0, "lock": 0, "lock_family": 0, "first_lock_diff": None,
           "first_family_diff": None, "inputs_before_first_lock_diff": [], "first": {}, "diff_runs": [],
           "max_diff_run": 0}
    run_start = None
    for i in range(n):
        c, s = chip[i], study[i]
        diffs = []
        if c["frame"] != s["frame"]:
            diffs.append("frame")
        if not _same_period(c["g"], s["g"]):
            diffs.append("g")
        for k in ("evidence", "reopen", "bounds"):
            if c[k] != s[k]:
                diffs.append(k)
        for k in diffs:
            out[k] += 1
            out["first"].setdefault(k, (i, c["frame"], c[k], s[k]))
        same_lock = _same_period(c["L"], s["L"])
        same_fam = (c["L"] is None and s["L"] is None) or (c["L"] is not None and s["L"] is not None
                                                          and RR.same_family(c["L"], s["L"]))
        out["lock"] += not same_lock
        out["lock_family"] += not same_fam
        if not same_lock and run_start is None:
            run_start = i
        if (same_lock or i == n - 1) and run_start is not None:
            length = i - run_start + (0 if same_lock else 1)
            out["diff_runs"].append((run_start, chip[run_start]["frame"], length))
            out["max_diff_run"] = max(out["max_diff_run"], length)
            run_start = None
        if not same_fam and out["first_family_diff"] is None:
            out["first_family_diff"] = (i, c["frame"], c["L"], s["L"])
        if not same_lock and out["first_lock_diff"] is None:
            out["first_lock_diff"] = (i, c["frame"], c["L"], s["L"])
            for j in range(max(0, i - context), i + 1):
                cj, sj = chip[j], study[j]
                dj = {k: (cj[k], sj[k]) for k in ("g", "evidence", "reopen", "bounds")
                      if (not _same_period(cj[k], sj[k]) if k == "g" else cj[k] != sj[k])}
                if dj:
                    out["inputs_before_first_lock_diff"].append((j, cj["frame"], dj))
    return out


# The study's S1 reads the tracker's cycle reports in the chip's order (phase2_study.tracker_reports) and its own kick
# events, which the frame dump's rounded bass flux can move by a frame (compare_events_study): a lock difference of one
# decision is allowed for that. Anything longer is a real divergence (2026-12-05: reggaeton's study S1 held another lock
# for the whole track from 5 s).
STUDY_LOCK_SHIFT = 1


def study_vs_chip(run: Run, sig: dict | None = None) -> dict:
    """phase2_study.run_signals (the study's S1, on the study's own inputs: its kick events from the frame dump, the
    tracker's cycle reports, its own lock-following S3 for the re-open, the acf trace's decisions) against the chip's S1 on the same harness run, decision by decision. replay_supervisor
    checks the chip against rhythm_ref.Supervisor on the chip's inputs; this checks that the study measured the same
    lock the chip holds."""
    if sig is None:
        rows = np.genfromtxt(run.rows_path, delimiter=",", names=True)
        sig = P.run_signals(rows, run.cycles, run.frames, run.acf, reports_of(run), rejected_upto=rejected_upto(run))
    out = compare_decisions(chip_decisions(run), study_decisions(sig))
    # where S1's locks agree on every decision, S3's per-cycle locks must too (differing S1 locks are judged above,
    # within STUDY_LOCK_SHIFT, and move S3's with them)
    out.update(compare_s3_locks(run, sig) if out["lock"] == 0 else {"s3_lock": 0, "s3_lock_first": [],
                                                                     "s3_lock_cycles": len(sig["s3"])})
    return out


def compare_s3_locks(run: Run, sig: dict) -> dict:
    """The lock the study's S3 follows for each cycle (phase2_study.cycle_lock_of, the re-open's input) against the
    chip's (cycle_lock on the trace: RhythmSignals::onCycle's prevLock_), cycle by cycle. Added 2026-12-08: the lock
    rule's mutant (s3_lock_rule_before) was seen only through a re-open it moved on one corpus track, and with cut
    cycles learning only their heard bins (plan 4.7) it moved none; the lock itself is the property."""
    chip = []
    first_lock = first_lock_tracker()
    for kind, ins, o in run.trace:
        fl = first_lock(kind, ins, o)
        if kind == "C":
            chip.append(cycle_lock(fl, int(ins[0]), float(ins[1]), o))
    bad = []
    for x in sig["s3"]:
        i = x["i"]
        if i >= len(chip):
            continue
        c = chip[i] if chip[i] > 0 else None
        s = x["L"] if x["L"] is not None and x["L"] > 0 else None
        if not _same_period(c, s):
            bad.append((i, c, s))
    return {"s3_lock": len(bad), "s3_lock_first": bad[:3], "s3_lock_cycles": len(sig["s3"])}


def rejected_upto(run: Run):
    """Report index -> the kick event frames the chip's kick evidence had rejected by that report's C call (the kick
    gate's input as RhythmSignals reads it when the cycle the report ends is scored): phase2_study.run_signals'
    chip S3. Reports are read in order (Rejections only moves forward)."""
    calls = [i for i, (k, _, _) in enumerate(run.trace) if k == "C"]
    rej = Rejections(run.decisions)
    return lambda k: set(rej.upto(calls[k]))


# --- peakiness -------------------------------------------------------------------------------------------


def compare_peakiness(run: Run) -> dict:
    """rhythm_ref.peakiness on each pattern the firmware was given (P calls: its exact pattern) vs its traced
    peakiness, within 1e-5 (single precision over at most 132 values). And the firmware's value at each cycle
    start vs the reference on the harness's pattern dump at the nearest wrap (the dump the phase 2 study and §9's
    "pattern dump at wrap" row read, printed to 3 decimals): the firmware samples the pattern at the cycle start
    inside the frame, the dump after the loop's update, so a PLP analysis between them gives a different pattern;
    the share within 0.002 (the 3-decimal rounding) is reported, with the differences."""
    exact_bad = []
    n = 0
    fw_at_wrap = []
    for i, (kind, ins, o) in enumerate(run.trace):
        if kind != "P":
            continue
        n += 1
        ref = RR.peakiness(np.asarray(ins, float))
        if not _same(o[O_PEAK], ref, 1e-5):
            exact_bad.append((i, o[O_PEAK], ref))
    # the cycle-start values, by frame, against the dump
    c_frames = []
    last_peak = math.nan
    for kind, ins, o in run.trace:
        if kind == "P":
            last_peak = o[O_PEAK]
        if kind == "C":
            c_frames.append((int(ins[0]) / FPS, last_peak))
    dump = [(t, RR.peakiness(p)) for t, _, p in run.pats if len(p)]
    close = far = 0
    far_list = []
    if dump and c_frames:
        dt = np.asarray([t for t, _ in dump])
        for t, v in c_frames:
            if math.isnan(v):
                continue
            j = int(np.argmin(np.abs(dt - t)))
            if abs(dt[j] - t) > 0.1:
                continue
            if abs(dump[j][1] - v) <= 0.002:
                close += 1
            else:
                far += 1
                far_list.append((round(t, 3), round(v, 4), round(dump[j][1], 4)))
    return {"patterns": n, "exact_mismatch": exact_bad, "dump_close": close, "dump_far": far,
            "dump_far_list": far_list[:20]}


# --- R3 and L4 ------------------------------------------------------------------------------------------


def r3_check(base: dict[str, Path], bias0: dict[str, Path]) -> dict:
    """R3 (plan 4.4): the firmware's kick and high-band events, and every input RhythmSignals reads per frame, are
    byte-identical with the pattern bias at 0.3 (base) and 0. `bias_changed_onsets` says whether the bias changed
    the delivered onsets at all (the frame dump's pulse column), so a pass isn't vacuous where it is true."""
    fa, fb = _f_lines(base["sig"]), _f_lines(bias0["sig"])
    ev = lambda lines: [ln.split("|")[1].split(",")[O_KICKS] + "," + ln.split("|")[1].split(",")[O_HIGHS] for ln in lines]  # noqa: E731
    pa = np.genfromtxt(base["frames"], delimiter=",", names=True)["pulse"] > 0
    pb = np.genfromtxt(bias0["frames"], delimiter=",", names=True)["pulse"] > 0
    first_ev = next((i for i, (x, y) in enumerate(zip(ev(fa), ev(fb))) if x != y), None)
    return {"frames": len(fa), "inputs_identical": [ln.split("|")[0] for ln in fa] == [ln.split("|")[0] for ln in fb],
            "events_identical": ev(fa) == ev(fb), "first_event_difference": first_ev,
            "bias_changed_onsets": bool(len(pa) != len(pb) or np.any(pa != pb))}


def _f_lines(path: Path) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.startswith("F")]


PRE_EXISTING_COLUMNS = 24   # t_ms .. plp_phase (test_rhythm_signals_parity.py); the signal columns follow


def l4_check(on: dict[str, Path], off: dict[str, Path]) -> dict:
    """L4 (plan 3.1): with RhythmSignals switched off (--no-rhythm-signals=1) every pre-existing output is
    byte-identical: the harness rows' first 24 columns, the pattern dump, the frame dump and the acf trace."""
    def prefix(path):  # noqa: E306
        return [",".join(line.split(",")[:PRE_EXISTING_COLUMNS]) for line in path.read_text().splitlines()]
    out = {"rows_identical": prefix(on["rows"]) == prefix(off["rows"])}
    for k in ("pat", "frames", "acf"):
        out[f"{k}_identical"] = on[k].read_bytes() == off[k].read_bytes()
    out["rows"] = len(prefix(on["rows"]))
    return out


# The kick gate's L4 (plan 4.25, owner 2026-12-06): what it may change, and nothing else. S3's outputs (repPred, repN),
# the trust Q that reads repPred (reported; the LEDs read it only with beatgatetrust on, off by default). The trace's
# mirror fields are (L, locked, support, agree, agree_lock, rep_pred, rep_n, peakiness, switches, kick_total, trust,
# high_total). (The pattern-sequence table and the cycle choice, which read S3 too, were removed 2026-12-08.)
# The pattern lock signal's columns (plan 4.27, reported only): it folds and checks the gated kick events, so the
# gate and the kick evidence that feeds it change them by design. Nothing reads them.
PL_COLUMNS = ("pl_lock", "pl_hits", "pl_n", "pl_next", "pl_nmask")
GATE_COLUMNS = ("rep_pred", "rep_n", "beat_trust", *PL_COLUMNS)
GATE_TRACE = frozenset({5, 6, 10})


def gate_l4_check(on: dict[str, Path], off: dict[str, Path]) -> dict:
    """With the kick gate off (--no-kick-gate=1) every output outside GATE_COLUMNS / GATE_TRACE is byte-identical: the
    harness rows without those columns, every trace line without those fields (inputs included), the pattern, frame
    and acf dumps. Reports where the allowed outputs differ (the gate acting).

    One path is allowed by design: S1's re-open reads S3's repPred of the last two ended cycles (both < 0, plan 4.5),
    and the gate changes repPred, so it can flip a re-open and S1 follows (A12 on staging held by 0.015: repPred 0.015
    with the gate against 0.087 without, at the cycle the re-open read). From the first decision whose re-open input
    differs (each run's own, chip_decisions) RhythmSignals' outputs may differ; before it everything is identical as
    above, and throughout the tracker's own outputs (the rows' first PRE_EXISTING_COLUMNS columns), every trace
    input and the three dumps stay byte-identical, so the gate never reaches the tracker."""
    def rows(path, until_ms=None, prefix=False):  # noqa: E306
        lines = Path(path).read_text().splitlines()
        head = lines[0].split(",")
        keep = list(range(PRE_EXISTING_COLUMNS)) if prefix else [i for i, c in enumerate(head) if c not in GATE_COLUMNS]
        t = head.index("t_ms")
        return [",".join(ln.split(",")[i] for i in keep) for k, ln in enumerate(lines)
                if until_ms is None or k == 0 or float(ln.split(",")[t]) < until_ms]

    def trace(path, allowed, until=None):  # noqa: E306
        out = []
        for n, ln in enumerate(Path(path).read_text().splitlines()):
            if until is not None and n >= until:
                break
            head, tail = ln.split("|")
            t = tail.split(",")
            out.append(head + "|" + ",".join(x for i, x in enumerate(t) if (i in GATE_TRACE) == allowed))
        return out

    def heads(path):  # noqa: E306
        return [ln.split("|")[0] for ln in Path(path).read_text().splitlines()]
    tr_on, tr_off = M.parse_trace(on["sig"]), M.parse_trace(off["sig"])
    d_on = chip_decisions(Run(trace=tr_on, frames=None, acf=None, pats=[], rows_path=on["rows"]))
    d_off = chip_decisions(Run(trace=tr_off, frames=None, acf=None, pats=[], rows_path=off["rows"]))
    split = next((a["frame"] for a, b in zip(d_on, d_off) if a["reopen"] != b["reopen"]), None)
    line = None
    if split is not None:   # the trace line of that decision (the first D call at its frame)
        line = next(n for n, (k, ins, _) in enumerate(tr_on) if k == "D" and int(ins[0]) == split)
    until_ms = None if split is None else split / FPS * 1000.0
    r = {"reopen_split_frame": split,
         "rows_identical": rows(on["rows"], until_ms) == rows(off["rows"], until_ms),
         "tracker_rows_identical": rows(on["rows"], prefix=True) == rows(off["rows"], prefix=True),
         "trace_inputs_identical": heads(on["sig"]) == heads(off["sig"]),
         "trace_identical": trace(on["sig"], False, line) == trace(off["sig"], False, line)}
    for k in ("pat", "frames", "acf"):
        r[f"{k}_identical"] = Path(on[k]).read_bytes() == Path(off[k]).read_bytes()
    a, b = trace(on["sig"], True), trace(off["sig"], True)
    r["gate_lines_differ"] = sum(x != y for x, y in zip(a, b))
    return r


def gate_l4_failures(r: dict) -> list[str]:
    return [k for k in ("rows_identical", "tracker_rows_identical", "trace_inputs_identical", "trace_identical",
                        "pat_identical", "frames_identical", "acf_identical") if not r[k]]


# --- everything ------------------------------------------------------------------------------------------


def contiguous_frames(run: Run) -> bool:
    """The reference picker counts its minimum gap in calls, the firmware in audio-clock frames: equal while no
    frame was lost to an overrun (the harness without a cost model never loses one)."""
    fr = frame_numbers(run)
    return bool(len(fr) == 0 or np.all(np.diff(fr) == 1))


def cross_reference(run: Run) -> dict:
    d_rows = sum(1 for k, _, _ in run.trace if k == "D")
    return {
        "d_rows": d_rows, "acf_rows": len(run.acf),
        "contiguous": contiguous_frames(run),
        "f_rows": len(run.f_rows), "frame_dump_rows": len(run.frames),
        "kick_exact": compare_events_exact(run, "kick"),
        "high_exact": compare_events_exact(run, "high"),
        "kick_study": compare_events_study(run, "kick"),
        "high_study": compare_events_study(run, "high"),
        "s1": replay_supervisor(run),
        "s1_reopen_before": replay_supervisor(run, "firmware_before"),
        "s2": replay_agreement(run),
        "s2_sources": source_votes_vs_study(run),
        "s3": replay_section_memory(run),
        "peakiness": compare_peakiness(run),
        "s1_study": study_vs_chip(run),
    }


def failures(x: dict) -> list[str]:
    """What cross_reference's result fails on (empty = parity holds). The asserted parts are the firmware against
    the reference with the firmware's documented choices applied (single precision, Q8 counts, the 88-bin cap, the
    exponential lockSupport, the cycle-start peakiness), and the source votes against the study's; the old re-open
    rule's replay, the rings' effect against an unbounded 8 s, the boxcar lockSupport and the pattern-dump peakiness
    are reported."""
    f = []
    if not x["contiguous"]:
        f.append("frames not contiguous: the picker comparison counts calls, the firmware frames")
    if x["f_rows"] != x["frame_dump_rows"]:
        f.append(f"onFrame calls {x['f_rows']} != frame dump rows {x['frame_dump_rows']}")
    if x["d_rows"] != x["acf_rows"]:
        f.append(f"onDecision calls {x['d_rows']} != acf trace rows {x['acf_rows']}")
    for k in ("kick_exact", "high_exact"):
        if x[k]["unexplained"]:
            f.append(f"{k}: {len(x[k]['unexplained'])} event(s) differ from the reference picker: {x[k]['unexplained'][:5]}")
    for k in ("kick_study", "high_study"):
        if x[k]["only_fw"] or x[k]["only_ref"]:
            f.append(f"{k}: not within one frame of phase2_study's events: only firmware {x[k]['only_fw'][:5]}, "
                     f"only study {x[k]['only_ref'][:5]}")
    s1 = x["s1"]
    if s1["lock_mismatch"] or s1["locked_mismatch"] or s1["switches_fw"] != s1["switches_ref"]:
        f.append(f"S1: lock differs from rhythm_ref.Supervisor: {s1['lock_mismatch'][:3]} {s1['locked_mismatch'][:3]} "
                 f"switches {s1['switches_fw']} vs {s1['switches_ref']}")
    if s1["window_overflow"]:
        f.append(f"S1: the 48-entry window bound at {s1['window_overflow']} decisions")
    sc = s1["support_check"]
    if sc["n"] and sc["ema_max_err"] > 1e-5:
        f.append(f"lockSupport: off its exponential closed form by {sc['ema_max_err']:.3g}")
    src = x["s2_sources"]
    if src["mismatch"]:
        f.append(f"S2: {len(src['mismatch'])} source vote(s) differ from the study's (decision, source, chip lag, r, "
                 f"study lag, r): {src['mismatch'][:5]}")
    s2 = x["s2"]
    if s2["agree_mismatch"] or s2["agree_lock_mismatch"]:
        f.append(f"S2: agree differs from the reference on the same votes: {s2['agree_mismatch'][:3]} "
                 f"{s2['agree_lock_mismatch'][:3]}")
    s3 = x["s3"]
    if s3["rep_mismatch"] or s3["repn_mismatch"] or s3["scored_fw"] != s3["scored_ref"]:
        f.append(f"S3: repPred/repN differ from repetition.Repetition: {s3['rep_mismatch'][:3]} {s3['repn_mismatch'][:3]}")
    if s3["ring_bound"]:
        f.append(f"S3: the 96-kick ring dropped kicks of {s3['ring_bound']} scored cycle(s)")
    st = x["s1_study"]
    if st.get("s3_lock"):
        f.append(f"S1 study: the study's S3 follows another lock than the chip's on {st['s3_lock']} of "
                 f"{st['s3_lock_cycles']} cycles (report, chip, study): {st['s3_lock_first']}")
    if st["chip_decisions"] != st["study_decisions"] or st["max_diff_run"] > STUDY_LOCK_SHIFT:
        f.append(f"S1 study: phase2_study's lock differs from the chip's for {st['max_diff_run']} decisions in a row "
                 f"(runs {st['diff_runs'][:4]}; first {st['first_lock_diff']}, input differences before it "
                 f"{st['inputs_before_first_lock_diff'][-4:]})")
    if x["peakiness"]["exact_mismatch"]:
        f.append(f"peakiness differs from rhythm_ref.peakiness: {x['peakiness']['exact_mismatch'][:3]}")
    return f


def summary(x: dict) -> dict:
    """The reported (not asserted) differences, one line's worth."""
    s1b, src = x["s1_reopen_before"], x["s2_sources"]
    return {
        "kick_events": x["kick_exact"]["fw"], "high_events": x["high_exact"]["fw"],
        "event_diffs": len(x["kick_exact"]["diffs"]) + len(x["high_exact"]["diffs"]),
        "s1_switches": x["s1"]["switches_fw"],
        "s1_study_lock_diffs": x["s1_study"]["lock"], "s1_study_reopen_diffs": x["s1_study"]["reopen"],
        "s1_study_bound_diffs": x["s1_study"]["bounds"],
        "s1_reopen_before_lock_diff": len(s1b["lock_mismatch"]) + len(s1b["locked_mismatch"]),
        "reopen_rule_diff": x["s1"]["reopen_rule_diff"],
        "lsup_boxcar_mean_diff": round(x["s1"]["support_check"].get("boxcar_mean_diff", float("nan")), 3),
        "s2_ring_bound_kick": x["s2"]["ring_bound_kick"], "s2_ring_bound_high": x["s2"]["ring_bound_high"],
        "s2_ring_agree_changed": x["s2"]["ring_agree_changed"], "s2_decisions": x["s2"]["decisions"],
        "src_votes_same_lag_vs_study": [round(v["same_lag"], 3) for v in src["sources"]],
        "src_precision_ties": len(src["precision_ties"]),
        "src_grid_rule_same_family": [round(v["grid_same_family"], 3) for v in src["sources"]],
        "src_grid_off_family_lags": [v["grid_off_family_lags"] for v in src["sources"]],
        "s3_scored": x["s3"]["scored_fw"], "s3_skipped_long": x["s3"]["skipped_long"],
        "s3_inexact_cycles": x["s3"]["inexact_cycles"],
        "peak_dump_close": f"{x['peakiness']['dump_close']}/{x['peakiness']['dump_close'] + x['peakiness']['dump_far']}",
    }


# --- mutation checks (plan 3.3) --------------------------------------------------------------------------
# Each named wrong variant changes one side of a comparison (the firmware's traced outputs, or the reference, which
# is the same test from the other side: parity fails whichever side is wrong) and must make `failures` non-empty on
# at least one input. test_rhythm_signals_reference.py runs them on the synthetic scenarios, rhythm_signals_corpus.py
# on the corpus.


class _patch:
    def __init__(self, obj, name, value):
        self.obj, self.name, self.value = obj, name, value

    def __enter__(self):
        self.saved = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.value)

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self.saved)


def _dead_high_band(run: Run) -> Run:
    """The chip before 2026-12-03: the high-band picker never fired (its traced count stays 0)."""
    tr = [(k, ins, o[:O_HIGHS] + (0,)) for k, ins, o in run.trace]
    return Run(trace=tr, frames=run.frames, acf=run.acf, pats=run.pats, rows_path=run.rows_path, files=run.files,
               cycles=run.cycles, decisions=run.decisions)


def _even_lag_votes(run: Run) -> Run:
    """The chip's source votes on pass 1's 2-lag grid (the pre-2026-12-04 chip read only even lags): an odd lag
    becomes the even one below it."""
    tr = [(k, (ins[:2] + [x - (int(x) % 2) for x in ins[2:5]] + ins[5:]) if k == "D" else ins, o)
          for k, ins, o in run.trace]
    return Run(trace=tr, frames=run.frames, acf=run.acf, pats=run.pats, rows_path=run.rows_path, files=run.files,
               cycles=run.cycles, decisions=run.decisions)


def _no_snap(hits, p, nh=None):
    return hits.copy()


def _x1_only(g, c, tol=RR.FAMILY_TOL):
    return g if abs(g / c - 1.0) <= tol else None


def _x1_family(a, b, tol=RR.FAMILY_TOL):
    return bool(a > 0 and b > 0 and abs(max(a, b) / min(a, b) - 1.0) <= tol)


def _peak_over_mean(p):
    p = np.asarray(p, float)
    return 0.0 if not len(p) or p.mean() <= 0 else float((p.max() - p.mean()) / p.mean())


class _boundary_now(RR.Supervisor):
    """Switches mid-cycle: a pending switch applies at the decision, not at the next cycle boundary."""

    def decide(self, *a, **k):
        super().decide(*a, **k)
        if self.pending is not None:
            self.boundary()
        return self.L


MUTANTS = {
    # name: (what it gets wrong, run -> context manager or mutated run)
    "dead_high_band": "high-band events never fire (the pre-2026-12-03 chip)",
    "kick_delta_0.03": "the kick picker at a delta other than the fitted 0.02",
    "kick_delta_fixed": "the kick picker at its floor alone, deaf to the flux's recent peaks (before 2026-12-13)",
    "s1_x2_other_family": "the supervisor treats x2 / x4 as different families (plan 4.5 mutation)",
    "s1_switch_mid_cycle": "the supervisor switches at the decision, not the cycle boundary (plan 4.5 mutation)",
    "s2_x2_disagrees": "agreement counts x2 as disagreement (plan 4.6 mutation)",
    "s2_src_even_lags": "the source votes read only even lags (pass 1's grid, the pre-2026-12-04 chip)",
    "s3_no_snap": "section memory without the +-1-bin snap (plan 4.7 mutation)",
    "s3_freeze_per_cycle": "section memory freezes on every empty cycle, not after 2 s of silence (plan 4.7 mutation)",
    "peakiness_over_mean": "peakiness normalized by the mean instead of the maximum",
    "lock_support_boxcar": "lockSupport as the reference's 8 s boxcar share instead of the firmware's exponential average",
    "s3_lock_rule_before": "the study's S3 follows the last decision's L, locked or not, without a boundary's switch "
                           "(phase2_study until 2026-12-05)",
    "s3_learns_unheard_bins": "a cycle cut short by the next start learns its whole window: bins not yet heard as "
                              "misses, the overlap's kicks in both cycles (before 2026-12-08)",
}


def mutant_failures(run: Run, name: str) -> list[str]:
    """failures() of the cross-reference with the named wrong variant applied."""
    if name == "dead_high_band":
        return failures(cross_reference(_dead_high_band(run)))
    if name == "kick_delta_0.03":
        import sys
        with _patch(sys.modules[__name__], "KICK_DELTA", 0.03):
            return failures(cross_reference(run))
    if name == "kick_delta_fixed":
        with _patch(RR, "KICK_PEAK_WEIGHT", 0.0):
            return failures(cross_reference(run))
    if name == "s1_x2_other_family":
        with _patch(RR, "fold_to", _x1_only), _patch(RR, "family_ratio", lambda a, b, tol=RR.FAMILY_TOL: 1.0 if _x1_family(a, b, tol) else None):
            x = cross_reference(run)
        return [f for f in failures(x) if f.startswith("S1")]
    if name == "s1_switch_mid_cycle":
        with _patch(RR, "Supervisor", _boundary_now):
            return failures(cross_reference(run))
    if name == "s2_x2_disagrees":
        with _patch(RR, "same_family", _x1_family):
            x = cross_reference(run)
        return [f for f in failures(x) if f.startswith("S2")]
    if name == "s2_src_even_lags":
        return [f for f in failures(cross_reference(_even_lag_votes(run))) if f.startswith("S2")]
    if name == "s3_no_snap":
        with _patch(REP, "snap", _no_snap):
            return failures(cross_reference(run))
    if name == "s3_freeze_per_cycle":
        with _patch(REP, "FREEZE_S", 1e-9):
            return failures(cross_reference(run))
    if name == "s3_learns_unheard_bins":
        with _patch(REP, "HEARD_ONLY", False):
            return failures(cross_reference(run))
    if name == "peakiness_over_mean":
        with _patch(RR, "peakiness", _peak_over_mean):
            return failures(cross_reference(run))
    if name == "s3_lock_rule_before":
        with _patch(P, "LOCK_RULE", "before"):
            return [f for f in failures(cross_reference(run)) if f.startswith("S1 study")]
    if name == "lock_support_boxcar":
        x = cross_reference(run)
        sc = x["s1"]["support_check"]
        # the firmware's values judged against the boxcar instead of its closed form
        if sc["n"]:
            sc["ema_max_err"] = sc["boxcar_max_diff"]
        return failures(x)
    raise KeyError(name)


def _pulse_event_trace(run: dict[str, Path]) -> dict[str, Path]:
    """The run with its trace's kick counter rebuilt from the picked onsets: on each F line, the number of frames up
    to that line's frame (the frame dump's sframe, RhythmSignals' clock) whose pulse is > 0. Written beside the
    trace; the other files are the run's own."""
    fr = np.genfromtxt(run["frames"], delimiter=",", names=True)
    picked = np.sort(fr["sframe"][fr["pulse"] > 0])
    lines = []
    for ln in run["sig"].read_text().splitlines():
        if ln.startswith("F"):
            head, tail = ln.split("|")
            o = tail.split(",")
            o[O_KICKS] = str(int(np.searchsorted(picked, float(head.split(",")[1]), side="right")))
            ln = head + "|" + ",".join(o)
        lines.append(ln)
    sig = run["sig"].with_name(run["sig"].name + ".pulse_events")
    sig.write_text("\n".join(lines) + "\n")
    return {**run, "sig": sig}


def r3_mutant_check(base: dict[str, Path], bias0: dict[str, Path]) -> bool:
    """R3's mutation (plan 4.4): events taken from the picked onsets (the frame dump's pulse column, which the
    pattern bias shapes) instead of the un-biased pickers. Both runs' traces get kick counters built from their
    picks and go through r3_check itself; True when it catches them (events_identical is False)."""
    return not r3_check(_pulse_event_trace(base), _pulse_event_trace(bias0))["events_identical"]
