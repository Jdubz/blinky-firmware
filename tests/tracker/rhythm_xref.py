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
  S2         rhythm_ref.ioi_period + agreement on the firmware's votes; the source votes themselves against the
             study's (the acf trace's per-source lags)
  S3         repetition.Repetition (float counts, no ring, no bin cap) driven by the firmware's cycles, lock and
             kick events
  peakiness  rhythm_ref.peakiness on the firmware's pattern; and against the harness pattern dump at the wrap

Where the firmware differs from the reference by design (single-precision arithmetic, Q8 counts, event rings of
32/48, a 48-entry supervisor window, the 88-bin cap, the exponential lockSupport, the cycle-start peakiness), each
comparison names the difference and either checks that it never bound on the input (rings, window, cap) or bounds
it with a tolerance stated next to it. Every disagreement is listed, not only counted.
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
from confidence_study import read_patterns

FPS = 62.5
KICK_DELTA = 0.02                  # RhythmSignals::KICK_DELTA (phase2_study.DEFAULT_DELTA_K, the LOTO fit)
HIGH_DELTA = 0.002745              # RhythmSignals::HIGH_DELTA (phase2_study.DEFAULT_DELTA_H, the all-tracks fit)
PRESENCE_FRAMES = 125              # phase2_study.PRESENCE_S (2 s) in frames
EVIDENCE_FRAMES = 125              # S1's "kick events in the last 2 s"
KICK_RING, MERGED_RING = 32, 48    # RhythmSignals' event rings
SUP_WIN = 48                       # RhythmSignals' supervisor window entries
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
    pats: list                     # --pattern-dump (t s, period frames, pattern)
    rows_path: Path
    files: dict = field(default_factory=dict)

    @property
    def f_rows(self) -> list[tuple[int, list, tuple]]:
        """(trace index, inputs, outputs) of every onFrame call."""
        return [(i, ins, out) for i, (k, ins, out) in enumerate(self.trace) if k == "F"]


def harness(exe: str, pcm: Path, d: Path, extra=(), fps: float = 60.0) -> dict[str, Path]:
    """Run the harness with every dump this module reads; returns the file paths."""
    d.mkdir(parents=True, exist_ok=True)
    f = {k: d / f"{k}.csv" for k in ("rows", "pat", "frames", "acf", "sig")}
    subprocess.run([exe, str(pcm), str(f["rows"]), str(fps), "0.25", "1", f"--pattern-dump={f['pat']}",
                    f"--frame-features={f['frames']}", f"--acf-trace={f['acf']}", f"--signals-trace={f['sig']}",
                    *extra], check=True)
    return f


def load(files: dict[str, Path]) -> Run:
    return Run(trace=M.parse_trace(files["sig"]),
               frames=np.genfromtxt(files["frames"], delimiter=",", names=True),
               acf=np.atleast_1d(np.genfromtxt(files["acf"], delimiter=",", names=True)),
               pats=read_patterns(files["pat"]), rows_path=files["rows"], files=dict(files))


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


def ref_event_rows(run: Run, col: int, delta: float) -> np.ndarray:
    """The reference picker (rhythm_ref.pick_events, float64) on the firmware's exact inputs (the trace's onFrame
    inputs: bass flux col 1, high flux col 2), gated as phase2_study.gated does (an event counts within 2 s, here 125
    frames, after an un-biased SuperFlux onset of the presence picker). Indices into the onFrame calls."""
    x = np.asarray([ins[col] for _, ins, _ in run.f_rows], float)
    sf = np.asarray([ins[3] for _, ins, _ in run.f_rows], float)
    fr = frame_numbers(run)
    picks = RR.pick_events(x, delta)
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
    diffs, unexplained, ties = [], [], []
    for n, side in sorted([(n, "fw") for n in only_fw] + [(n, "ref") for n in only_ref]):
        m = pick_margin(x, n, delta)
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
    before read the last 2 scored cycles however far back: rule "firmware_before"). Both read the lock-following S3,
    whose repPred the replay takes from the firmware's trace."""
    if rule == "firmware_before":
        vals = [v for v in scored if v is not None][-2:]
        return len(vals) == 2 and max(vals) < 0.0
    last = scored[-2:]
    return len(last) == 2 and all(v is not None for v in last) and max(last) < 0.0


def replay_supervisor(run: Run, reopen_rule: str = "firmware", evidence_rule: str = "firmware",
                      share_rule: str = "firmware", window_rule: str = "firmware") -> dict:
    """rhythm_ref.Supervisor fed the firmware's own decisions (D calls: frame, g), cycle boundaries (C calls) and
    evidence (its kick events), compared after every decision with the firmware's traced lock.

    The rules where the firmware and the reference were written differently are switches, so each is checked on
    its own (the firmware's choice) and its effect on the lock sequence is reported (the reference's):
      evidence_rule  firmware: the last kick event at most 125 frames back; reference: strictly less than 2 s
      reopen_rule    see _reopen ("firmware" and "reference" are the same rule since 2026-12-04)
      share_rule     firmware: top >= 0.6f * n in single precision, which rounds the product above 3k for some
                     n = 5k (an exact 60% doesn't lock there); reference: double precision (it does). With
                     "firmware" the reference's share constants round their products as the firmware's do
                     (_float32_share); its rule is otherwise untouched.
      window_rule    firmware: a re-open halves the span the decision reads, and the entries older than the half
                     span stay in its 48-entry ring, so they count again once the re-open ends; reference: decide()
                     pops them, and the window refills over the next T_switch / 2. Found on A13 (a re-open before
                     the first lock: the firmware locked at 7.0 s, the reference later). With "firmware" the popped
                     entries go back into the reference's window after the decision (_keep_window)."""
    sup = _keep_window()() if window_rule == "firmware" else RR.Supervisor()
    kicks: list[int] = []
    reps: list[float | None] = []
    prev_kicks = 0
    out = {"decisions": 0, "lock_mismatch": [], "locked_mismatch": [], "switches_fw": 0, "switches_ref": 0,
           "window_overflow": 0, "evidence_rule_diff": 0, "reopen_rule_diff": 0, "support": [], "series": []}
    win_frames: list[int] = []
    fw_support_prev = None
    with _float32_share(share_rule == "firmware"):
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
                ev_fw = bool(kicks) and frame - kicks[-1] <= EVIDENCE_FRAMES
                ev_ref = bool(kicks) and frame - kicks[-1] < EVIDENCE_FRAMES
                out["evidence_rule_diff"] += ev_fw != ev_ref
                ev = ev_fw if evidence_rule == "firmware" else ev_ref
                ro_fw, ro_ref = _reopen("firmware", reps), _reopen("firmware_before", reps)
                out["reopen_rule_diff"] += (ev and ro_fw) != (ev and ro_ref)
                ro = ev and _reopen(reopen_rule, reps)
                if g > 0 and ev:   # the firmware's window: does its 48-entry cap ever bind?
                    win_frames.append(frame)
                    span = (RR.Supervisor.t_switch / (2 if ro else 1)) * FPS
                    if sum(1 for f in win_frames if frame - f <= span) > SUP_WIN:
                        out["window_overflow"] += 1
                    win_frames = win_frames[-200:]
                was_locked = sup.locked
                L = sup.decide(frame / FPS, g if g > 0 else None, reopen=ro, evidence=ev)
                out["decisions"] += 1
                out["series"].append((frame / FPS, 0.0 if L is None else L, sup.locked, sup.switches))
                fw_L, fw_locked = o[O_L], bool(o[O_LOCKED])
                ref_L = 0.0 if L is None else L
                if abs(fw_L - ref_L) > 1e-4 * max(1.0, abs(ref_L)):
                    out["lock_mismatch"].append((i, frame, fw_L, ref_L))
                if fw_locked != sup.locked:
                    out["locked_mismatch"].append((i, frame, fw_locked, sup.locked))
                # lockSupport: the firmware's exponential average, recomputed here from the reference's
                # agreement history (its own closed form), and the reference's boxcar share beside it
                if was_locked and sup.locked and g > 0 and ev:
                    out["support"].append((frame, o[O_SUP], sup.lock_support(), sup.history[-1][1]))
    out["switches_ref"] = sup.switches
    out["support_check"] = _support_check(out.pop("support"))
    return out


def _keep_window() -> type:
    """rhythm_ref.Supervisor (as patched at call time, so the mutants still apply) whose re-open halves the span a
    decision reads without dropping the older entries from the window (the firmware's ring keeps them)."""
    base = RR.Supervisor

    class KeepWindow(base):
        def decide(self, t, g, reopen=False, vote=None, evidence=True):
            keep = list(self.window)
            L = super().decide(t, g, reopen=reopen, vote=vote, evidence=evidence)
            if reopen and keep:
                gone = [w for w in keep if w[0] >= t - self.t_switch and w not in self.window]
                self.window.extendleft(reversed(gone))
            return L

    return KeepWindow


class _F32(float):
    """A share constant whose product with a count rounds as the firmware's single-precision `0.6f * n` does."""

    def __mul__(self, n):
        return float(np.float32(np.float32(float(self)) * np.float32(n)))

    __rmul__ = __mul__


class _float32_share:
    """Make rhythm_ref's share tests round as the firmware's: `top >= 0.6f * n` in single precision rounds the
    product to the nearest float, which is above 3k for some n = 5k (45: 27 + 1 ulp, so exactly 60% doesn't lock)
    and exactly 3k for others (5, 10: a tie, rounded to even). The reference multiplies in double precision."""

    def __init__(self, on: bool):
        self.on = on

    def __enter__(self):
        if self.on:
            self.saved = (RR.LOCK_SHARE, RR.LOCK_LOSE)
            RR.LOCK_SHARE, RR.LOCK_LOSE = _F32(0.6), _F32(0.2)
        return self

    def __exit__(self, *exc):
        if self.on:
            RR.LOCK_SHARE, RR.LOCK_LOSE = self.saved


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
        worst = max(worst, abs(fw - ema))
        diffs.append(abs(fw - box))
    return {"n": len(rows), "ema_max_err": worst, "boxcar_max_diff": float(np.max(diffs)),
            "boxcar_mean_diff": float(np.mean(diffs))}


# --- S2 --------------------------------------------------------------------------------------------------


def replay_agreement(run: Run) -> dict:
    """S2 on the firmware's own votes, by the reference: the source votes are the firmware's (the D call's lags and
    strengths, > 0.05), the kick vote rhythm_ref.ioi_period over the firmware's kick events, the merged vote over its
    kick + high-band events (one per frame), agreement() against today's decision g and against the traced lock.

    The firmware keeps only the last 32 kick / 48 merged events ("8 s at up to 4 / 6 a second"), so where the 8 s
    window held more, its vote is over the newest 32 / 48. The comparison gives the reference the same events
    (exact parity of the S2 algorithm, `*_mismatch`) and reports separately what the rings change against the
    reference's full 8 s (`ring_*`): how many decisions the rings bound, and at how many the vote or agree differs.

    A mismatch where a vote sits exactly on the +-4% family boundary (integer lags make exact ratios such as 26/25
    or 52/25 common), or where an event sits exactly on the vote window's edge or an interval on IOI_MAX (_ioi_tie),
    is a tie: the firmware's arithmetic and the reference's double-precision seconds put the exact boundary on
    opposite sides.
    Ties are listed apart; anything else is unexplained."""
    kicks, merged = [], []
    pk = ph = 0
    out = {"decisions": 0, "agree_mismatch": [], "agree_lock_mismatch": [], "ties": [],
           "ring_bound_kick": 0, "ring_bound_merged": 0, "ring_vote_changed": 0, "ring_agree_changed": 0,
           "series": []}
    for i, (kind, ins, o) in enumerate(run.trace):
        if kind == "F":
            fr = int(ins[0])
            k, h = o[O_KICKS] > pk, o[O_HIGHS] > ph
            pk, ph = o[O_KICKS], o[O_HIGHS]
            if k:
                kicks.append(fr)
            if (k or h) and (not merged or merged[-1] != fr):
                merged.append(fr)
        elif kind == "D":
            frame, g = int(ins[0]), float(ins[1])
            t = frame / FPS
            src = [float(ins[2 + s]) if (ins[5 + s] > 0.05 and ins[2 + s] > 0) else None for s in range(3)]

            def votes(kr, mr):
                vk = RR.ioi_period(np.asarray(kr, float) / FPS, t)
                vm = RR.ioi_period(np.asarray(mr, float) / FPS, t)
                return src + [vk * FPS if vk else None, vm * FPS if vm else None]

            v_ring = votes(kicks[-KICK_RING:], merged[-MERGED_RING:])
            v_full = votes(kicks, merged)
            win = lambda ev: sum(1 for e in ev[-200:] if frame - e < 8 * FPS)  # noqa: E731
            out["ring_bound_kick"] += win(kicks) > KICK_RING
            out["ring_bound_merged"] += win(merged) > MERGED_RING
            out["ring_vote_changed"] += v_ring[3:] != v_full[3:]
            P_g = g if g > 0 else None
            P_l = o[O_L] if o[O_L] > 0 else None
            # agreement needs music: kick events in the last 2 s (S1's evidence, <= 125 frames), else undefined
            music = bool(kicks) and frame - kicks[-1] <= EVIDENCE_FRAMES
            a = RR.agreement(P_g, v_ring) if music else math.nan
            al = RR.agreement(P_l, v_ring) if music else math.nan
            out["ring_agree_changed"] += not _same(a, RR.agreement(P_g, v_full) if music else math.nan)
            out["decisions"] += 1
            out["series"].append((t, a, al))
            for got, want, P_, key in ((o[O_AGREE], a, P_g, "agree_mismatch"), (o[O_AGREE_L], al, P_l, "agree_lock_mismatch")):
                if _same(got, want):
                    continue
                rec = (i, frame, got, want, P_, v_ring)
                tie = _family_tie(P_, v_ring) or _ioi_tie(kicks[-KICK_RING:], frame) or _ioi_tie(merged[-MERGED_RING:], frame)
                (out["ties"] if tie else out[key]).append(rec)
    return out


def _ioi_tie(ring: list[int], frame: int) -> bool:
    """An exact boundary of the inter-event vote, which the firmware decides in integer frames and the reference in
    double-precision seconds (frames / 62.5), where it can land an ulp either side:
      - an event exactly 8 s (500 frames) old: the window is (t - 8 s, t]; the firmware excludes it exactly
        (500 < 500 is false), the reference's `e > t - 8.0` includes it when t - 8.0 rounds below e (seen on
        afrobeat, dnb-liquid and garage);
      - an interval of exactly IOI_MAX (64 frames): the firmware excludes it exactly (64.0f >= 64.0f)."""
    if any(frame - e == int(8 * FPS) for e in ring):
        return True
    ev = [e for e in ring if frame - e < 8 * FPS]
    return any(b - a == 64 for a, b in zip(ev, ev[1:]))


def _family_tie(P_: float | None, votes: list) -> bool:
    """A vote within 1e-6 of the +-4% boundary of P's family (x1, x2, x4)."""
    if P_ is None:
        return False
    for v in votes:
        if v is None:
            continue
        r = max(v, P_) / min(v, P_)
        if any(abs(abs(r / m - 1.0) - RR.FAMILY_TOL) < 1e-6 for m in RR.FAMILY):
            return True
    return False


def _same(a: float, b: float, tol: float = 1e-6) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


def source_votes_vs_study(run: Run) -> dict:
    """The firmware's per-source votes (its pass-1 ACF peaks, srcBestLag_: centered autocorrelation, local maxima
    above 0.05 every 2 lags, parabolic refinement) against the votes the phase 2 study used (the harness's acf
    trace: the uncentred normalized autocorrelation's best lag over every lag 20-80). A port difference: S2 was
    measured with the study's, and the chip computes its own. Reported per source: decisions where both have a vote,
    the share in the same family, the share at the same lag (+-1)."""
    d_rows = [ins for k, ins, _ in run.trace if k == "D"]
    acf = run.acf
    out = {"decisions": len(d_rows), "acf_rows": len(acf), "sources": []}
    n = min(len(d_rows), len(acf))
    for s in range(3):
        both = fam = lag = only_fw = only_study = 0
        ratios: dict = {}
        parity = {"fw_even_study_odd": 0, "other": 0}
        for ins, a in zip(d_rows[:n], acf[:n]):
            fw = ins[2 + s] if (ins[5 + s] > 0.05 and ins[2 + s] > 0) else None
            st = float(a[f"src{s}_lag"]) if float(a[f"src{s}_r"]) > 0.05 else None
            if fw and st:
                both += 1
                fam += RR.same_family(fw, st)
                lag += abs(fw - st) <= 1
                if not RR.same_family(fw, st):
                    k = f"{int(fw)}/{int(st)}"
                    ratios[k] = ratios.get(k, 0) + 1
                    parity["fw_even_study_odd" if int(fw) % 2 == 0 and int(st) % 2 == 1 else "other"] += 1
            elif fw:
                only_fw += 1
            elif st:
                only_study += 1
        top = sorted(ratios.items(), key=lambda kv: -kv[1])[:4]
        out["sources"].append({"both": both, "same_family": fam / both if both else float("nan"),
                               "same_lag": lag / both if both else float("nan"), "only_fw": only_fw,
                               "only_study": only_study, "off_family_lags_fw_study": top, "off_family_parity": parity})
    return out


# --- S3 --------------------------------------------------------------------------------------------------


def replay_section_memory(run: Run) -> dict:
    """repetition.Repetition (float counts) driven by the firmware's cycles: each C call scores the cycle the
    previous one began (start = frame - back, period = the call's period, the lock = the traced lock after that
    call), against the firmware's kick events, as RhythmSignals::scoreCycle does, and compared with the traced
    repPred and repN after the call.

    Firmware-only, by design: counts in Q8 (exact while every count is a multiple of 1/256: increments of 1, halving
    at the ceiling and the novelty x0.25 of whole counts; a remap divides by k and truncates), so repPred and repN are
    compared within 1e-4 while the reference's counts are all multiples of 1/256 and within Q8_TOL after; cycles
    longer than 88 bins skipped (applied here too and counted); the last 32 kick events (cycles where an event in the
    cycle had left the ring are counted: there the firmware saw fewer kicks by design)."""
    kicks: list[int] = []
    pk = 0
    rep = None
    prev = None
    out = {"cycles": 0, "scored_fw": 0, "scored_ref": 0, "rep_mismatch": [], "repn_mismatch": [], "skipped_long": 0,
           "ring_bound": 0, "inexact_cycles": 0, "series": []}
    last_n = math.nan   # repN holds through a skipped cycle
    for i, (kind, ins, o) in enumerate(run.trace):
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
            r_rep, r_n, rep, long_skip = _score_one(rep, prev, kicks, out)
            out["skipped_long"] += long_skip
            exact = rep is None or _q8_exact(rep)
            if not exact:
                out["inexact_cycles"] += 1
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
        prev = (frame, back, period, o[O_L])
    out.pop("_quiet", None)
    return out


Q8_TOL = 0.02   # repPred/repN after a truncating remap: one 1/256 count per bin moves p by < 1/256 / (n + 1)


def _q8_exact(rep: REP.Repetition) -> bool:
    a, b = rep.alpha * 256.0, rep.beta * 256.0
    return bool(np.all(np.abs(a - np.round(a)) < 1e-6) and np.all(np.abs(b - np.round(b)) < 1e-6))


def _fresh(nb: int, period_s: float, out: dict, old: REP.Repetition | None = None) -> REP.Repetition:
    """A new tracker for a (re)activation. The firmware's silence clocks (quiet_, frozen_) live outside S3's counts
    and survive a deactivation and a reset, as Repetition.reset() keeps them: carry them over."""
    rep = REP.Repetition(nb, period_s, None)
    rep.quiet_s, rep.frozen_s = (old.quiet_s, old.frozen_s) if old is not None else out.get("_quiet", (0.0, 0.0))
    return rep


def _score_one(rep, prev, kicks, out):
    """One cycle, as RhythmSignals::scoreCycle orders it, with the reference's tracker. Returns (repPred or nan,
    repN or None, the tracker (None = inactive), 1 if skipped as too long)."""
    frame, back, period_f, lock = prev
    start_f = frame - back
    if lock > 0 and not RR.same_family(period_f, lock):
        return math.nan, None, rep, 0          # off the lock: skipped, nothing reset, repN unchanged
    period_s = period_f / FPS
    if rep is None:
        nb = REP.n_bins(period_s)
        if nb > MAX_BINS:
            return math.nan, None, None, 1
        rep = _fresh(nb, period_s, out)
    elif abs(period_f / (rep.cycle_s * FPS) - 1.0) > 1e-3:
        how = rep.remap(period_s)
        if rep.nb > MAX_BINS:
            # RhythmSignals::s3Remap refuses a remap past the cap; the cycle then resets to its own bin count, or
            # deactivates S3 (counted) when that is past the cap too. A reset (cross-family) past the cap deactivates.
            nb = REP.n_bins(period_s)
            if how == "reset" or nb > MAX_BINS:
                out["_quiet"] = (rep.quiet_s, rep.frozen_s)
                return math.nan, None, None, 1
            rep = _fresh(nb, period_s, out, rep)
    # the firmware sees only its last 32 kicks
    half = period_f / rep.nb / 2
    in_cycle = [k for k in kicks if start_f - half <= k < start_f + period_f - half]
    if in_cycle and kicks.index(in_cycle[0]) < len(kicks) - KICK_RING:
        out["ring_bound"] += 1
    hits = REP.cycle_hits(np.asarray(in_cycle, float) / FPS, start_f / FPS, period_s, rep.nb)
    o = rep.step(hits)
    return o["rep"], o["n"], rep, 0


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
        "s1_reference_rules": replay_supervisor(run, "reference", "reference", "reference", "reference"),
        "s2": replay_agreement(run),
        "s2_sources": source_votes_vs_study(run),
        "s3": replay_section_memory(run),
        "peakiness": compare_peakiness(run),
    }


def failures(x: dict) -> list[str]:
    """What cross_reference's result fails on (empty = parity holds). The asserted parts are the firmware against
    the reference with the firmware's documented choices applied; the reference-rule replays, the source votes
    against the study's, the ring effects, the boxcar lockSupport and the pattern-dump peakiness are reported."""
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
    s2 = x["s2"]
    if s2["agree_mismatch"] or s2["agree_lock_mismatch"]:
        f.append(f"S2: agree differs from the reference on the same votes: {s2['agree_mismatch'][:3]} "
                 f"{s2['agree_lock_mismatch'][:3]}")
    s3 = x["s3"]
    if s3["rep_mismatch"] or s3["repn_mismatch"] or s3["scored_fw"] != s3["scored_ref"]:
        f.append(f"S3: repPred/repN differ from repetition.Repetition: {s3['rep_mismatch'][:3]} {s3['repn_mismatch'][:3]}")
    if s3["ring_bound"]:
        f.append(f"S3: the 32-kick ring dropped kicks of {s3['ring_bound']} scored cycle(s)")
    if x["peakiness"]["exact_mismatch"]:
        f.append(f"peakiness differs from rhythm_ref.peakiness: {x['peakiness']['exact_mismatch'][:3]}")
    return f


def summary(x: dict) -> dict:
    """The reported (not asserted) differences, one line's worth."""
    s1r, src = x["s1_reference_rules"], x["s2_sources"]["sources"]
    return {
        "kick_events": x["kick_exact"]["fw"], "high_events": x["high_exact"]["fw"],
        "event_diffs": len(x["kick_exact"]["diffs"]) + len(x["high_exact"]["diffs"]),
        "s1_switches": x["s1"]["switches_fw"],
        "s1_ref_rules_lock_diff": len(s1r["lock_mismatch"]) + len(s1r["locked_mismatch"]),
        "s1_ref_rules_switches": s1r["switches_ref"],
        "evidence_rule_diff": x["s1"]["evidence_rule_diff"], "reopen_rule_diff": x["s1"]["reopen_rule_diff"],
        "lsup_boxcar_mean_diff": round(x["s1"]["support_check"].get("boxcar_mean_diff", float("nan")), 3),
        "s2_family_ties": len(x["s2"]["ties"]),
        "s2_ring_bound_kick": x["s2"]["ring_bound_kick"], "s2_ring_bound_merged": x["s2"]["ring_bound_merged"],
        "s2_ring_agree_changed": x["s2"]["ring_agree_changed"], "s2_decisions": x["s2"]["decisions"],
        "src_votes_same_family_vs_study": [round(v["same_family"], 3) for v in src],
        "src_off_family_lags_fw_study": [v["off_family_lags_fw_study"] for v in src],
        "src_off_family_parity": [v["off_family_parity"] for v in src],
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
    return Run(trace=tr, frames=run.frames, acf=run.acf, pats=run.pats, rows_path=run.rows_path, files=run.files)


def _no_snap(hits, p):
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
    "s1_x2_other_family": "the supervisor treats x2 / x4 as different families (plan 4.5 mutation)",
    "s1_switch_mid_cycle": "the supervisor switches at the decision, not the cycle boundary (plan 4.5 mutation)",
    "s2_x2_disagrees": "agreement counts x2 as disagreement (plan 4.6 mutation)",
    "s3_no_snap": "section memory without the +-1-bin snap (plan 4.7 mutation)",
    "s3_freeze_per_cycle": "section memory freezes on every empty cycle, not after 2 s of silence (plan 4.7 mutation)",
    "peakiness_over_mean": "peakiness normalized by the mean instead of the maximum",
    "lock_support_boxcar": "lockSupport as the reference's 8 s boxcar share instead of the firmware's exponential average",
}


def mutant_failures(run: Run, name: str) -> list[str]:
    """failures() of the cross-reference with the named wrong variant applied."""
    if name == "dead_high_band":
        return failures(cross_reference(_dead_high_band(run)))
    if name == "kick_delta_0.03":
        import sys
        with _patch(sys.modules[__name__], "KICK_DELTA", 0.03):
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
    if name == "s3_no_snap":
        with _patch(REP, "snap", _no_snap):
            return failures(cross_reference(run))
    if name == "s3_freeze_per_cycle":
        with _patch(REP, "FREEZE_S", 1e-9):
            return failures(cross_reference(run))
    if name == "peakiness_over_mean":
        with _patch(RR, "peakiness", _peak_over_mean):
            return failures(cross_reference(run))
    if name == "lock_support_boxcar":
        x = cross_reference(run)
        sc = x["s1"]["support_check"]
        # the firmware's values judged against the boxcar instead of its closed form
        if sc["n"]:
            sc["ema_max_err"] = sc["boxcar_max_diff"]
        return failures(x)
    raise KeyError(name)


def r3_mutant_check(base: dict[str, Path], bias0: dict[str, Path]) -> bool:
    """R3's mutation (plan 4.4): events taken from the picked onsets (the frame dump's pulse column, which the
    pattern bias shapes) instead of the un-biased pickers. True when the R3 comparison catches it: the picks differ
    between the two runs (r3_check's bias_changed_onsets is the same comparison on the same column)."""
    return r3_check(base, bias0)["bias_changed_onsets"]
