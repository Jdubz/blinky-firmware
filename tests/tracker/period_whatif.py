"""The period what-if (plan 4.5, 7 item 8): the tracker re-run with its period candidates kept in the family of S1's
lock, or of S2's kick+snare vote, so the pattern is folded (and the cycles run) on that period. Judged by the pattern
lock (plan 4.26) in period_lock_study.py.

One run with the hook off gives the signals trace. From it, per tempo decision:
  S1    S1's lock L (the trace's lock_period while locked; absent before the first lock), as the chip reports it
  vote  S2's kick+snare vote, the mode of the merged kick and high-band event intervals (rhythm_signals_ref.ioi_period
        on the mirror's rings; RhythmSignals::onDecision's fifth vote), absent without a kick event in the last 2 s
        (S2's evidence gate) or when it abstains
Each becomes a per-frame series (write_family_file): at a frame, the value of the newest decision strictly before it,
so a snapshot never reads its own decision or a later one. The harness re-runs with --family (that series) and
--family-filter: 1 keeps the candidates in its x1/x2/x4 family (R5), 2 those at its own multiple (ratio 1), else its
family. Absent, or nothing passes: every candidate is kept (keep).

Why the series from the hook-off run is valid for every run: S1 reads today's memoryless decision g, which comes from
the ACF candidates and their scores on the three rhythm sources (input buffers: bass flux, bass energy, mic level), with
no term from the period in force; the kick and high-band events are pickers on the spectral front end. So g and the
events, and the vote, are the same with the hook on (test_period_whatif_harness checks the candidate lists and the
frame dump are identical). What differs: S1's re-open reads the lock-following S3, which learns on the tracker's cycles,
so the lock is S1's as the chip computes it on today's cycles. Harness only: device builds have no hook.

Used by the L1/L2 tests (test_period_whatif.py, test_period_whatif_harness.py) and the L5 study (period_lock_study.py),
and by contribution_study through variant_masks (one per-cycle (start s, period s, bin mask) list per variant, harness
clock, lag harness_lag.ONSET_S).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import confidence_study as C
import rhythm_signals_ref as M
import rhythm_xref as X

FPS = 62.5
TOL = 0.04
EVIDENCE_FRAMES = 125
MODES = {"off": 0, "family": 1, "exact": 2}
# The pre-registered variants (plan 4.5, item 8): name -> (series source, filter mode)
VARIANTS = {"S1": ("S1", 1), "S1_exact": ("S1", 2), "vote": ("vote", 1)}


def within(x: float, y: float) -> bool:
    """rhythm_ref.within: x within 4% of y, cross-multiplied and inclusive."""
    return abs(x - y) <= TOL * y


def same_family(a: float, b: float) -> bool:
    if not (a > 0 and b > 0):
        return False
    hi, lo = max(a, b), min(a, b)
    return any(within(hi, m * lo) for m in (1.0, 2.0, 4.0))


def ratio_one(a: float, b: float) -> bool:
    if not (a > 0 and b > 0):
        return False
    return within(max(a, b), min(a, b))


def keep(periods, P: float, mode: int) -> tuple[list[bool], str]:
    """Which candidates the filter keeps, and its action (off, absent, filter, family, abstain): the harness's
    PeriodFamily::hook. Mode 1: P's family; mode 2: P's own multiple, else its family; absent (P <= 0) or none
    passing keeps all."""
    n = len(periods)
    if mode == 0:
        return [True] * n, "off"
    if not P > 0:
        return [True] * n, "absent"
    if mode == 2:
        k = [ratio_one(float(p), float(P)) for p in periods]
        if any(k):
            return k, "filter"
    k = [same_family(float(p), float(P)) for p in periods]
    if any(k):
        return k, "family" if mode == 2 else "filter"
    return [True] * n, "abstain"


def s1_series(trace: list) -> list[tuple[int, float]]:
    """(decision frame, S1's lock after it, 0 = not locked) per D call of a signals trace (the mirror's parse)."""
    return [(int(ins[0]), float(out[0]) if int(out[1]) else 0.0) for kind, ins, out in trace if kind == "D"]


def vote_series(trace: list) -> list[tuple[int, float]]:
    """(decision frame, S2's kick+snare vote at it, 0 = absent) per D call: the mirror replays the trace's calls (its
    rings are the chip's, L3) and reads the merged vote with S2's evidence gate (a kick event at most 2 s back).
    Marked for retirement (owner, 2026-12-09: one implementation of chip logic, the C++): this reads the vote through
    the Python mirror. If the vote variant is used again, the harness dumps RhythmSignals' own merged vote per decision
    instead, and this goes."""
    rs, out = M.RhythmSignals(), []
    for kind, ins, _ in trace:
        if kind == "F":
            rs.on_frame(int(ins[0]), ins[1], ins[2], ins[3])
        elif kind == "D":
            f = int(ins[0])
            ev = rs.have_kick and ((f - rs.last_kick) & 0xFFFFFFFF) <= EVIDENCE_FRAMES
            v = float(M.ioi_period([rs.kicks, rs.highs], f)) if ev else 0.0
            out.append((f, v if v > 0 else 0.0))
            rs.on_decision(f, ins[1], [int(x) for x in ins[2:5]], ins[5:8])
        elif kind == "C":
            rs.on_cycle(int(ins[0]), ins[1], ins[2])
        elif kind == "P":
            rs.on_pattern(ins)
    return out


def per_frame(series: list[tuple[int, float]], n_frames: int) -> np.ndarray:
    """The series as a value per frame 0..n_frames-1: at frame f, the value of the newest decision with frame < f (0
    before the first)."""
    out = np.zeros(n_frames, np.float32)
    fr = np.array([s[0] for s in series], int)
    val = np.array([s[1] for s in series], np.float32)
    for k in range(len(series)):
        a = fr[k] + 1
        b = fr[k + 1] + 1 if k + 1 < len(series) else n_frames
        if a < n_frames:
            out[a:max(a, min(b, n_frames))] = val[k]
    return out


def write_family_file(path: Path, values: np.ndarray) -> None:
    """One "sframe,period" line per frame (float32 at 9 significant digits: the harness reads back the same float)."""
    with open(path, "w") as fh:
        for f, v in enumerate(values):
            fh.write(f"{f},{float(v):.9g}\n")


@dataclass
class Variant:
    name: str
    run: X.Run
    filt: np.ndarray | None     # the filter dump (structured), None with the hook off


def run_variant(exe: str, pcm: Path, d: Path, name: str, family_file: Path | None, mode: int, extra=(),
                fps: float = 60.0) -> Variant:
    """One harness run with every dump rhythm_xref reads; with family_file, the hook on at `mode`."""
    d.mkdir(parents=True, exist_ok=True)
    args = list(extra)
    fd = None
    if family_file is not None:
        fd = d / "filter.csv"
        args += [f"--family={family_file}", f"--family-filter={mode}", f"--family-filter-dump={fd}"]
    run = X.load(X.harness(exe, pcm, d, args, fps=fps))
    filt = None
    if fd is not None:
        filt = np.atleast_1d(np.genfromtxt(fd, delimiter=",", names=True, dtype=None, encoding="utf-8"))
    return Variant(name, run, filt)


def whatif(exe: str, pcm: Path, d: Path, variants=tuple(VARIANTS), extra=(), fps: float = 60.0) -> dict:
    """The hook off, then each variant: {"off": Variant, "series": {"S1": per-frame, "vote": per-frame},
    variant name: Variant}."""
    d.mkdir(parents=True, exist_ok=True)
    off = run_variant(exe, pcm, d / "off", "off", None, 0, extra, fps)
    n = int(max(int(ins[0]) for k, ins, _ in off.run.trace if k == "F")) + 2
    series = {"S1": per_frame(s1_series(off.run.trace), n), "vote": per_frame(vote_series(off.run.trace), n)}
    out = {"off": off, "series": series}
    for name in variants:
        src, mode = VARIANTS[name]
        ff = d / f"{src}.txt"
        if not ff.exists():
            write_family_file(ff, series[src])
        out[name] = run_variant(exe, pcm, d / name, name, ff, mode, extra, fps)
    return out


def decisions(run: X.Run) -> np.ndarray:
    """(frame, period) of every tempo decision (the signals trace's D calls; period 0 = no candidate)."""
    return np.array([(int(ins[0]), float(ins[1])) for kind, ins, _ in run.trace if kind == "D"], float).reshape(-1, 2)


def stability(run: X.Run) -> dict:
    """The applied period's stability (plan 4.5, item 8's secondary rows): family flips per minute (consecutive valid
    decisions in different x1/x2/x4 families, phase 2's flips) and multiple changes per minute (consecutive valid
    decisions more than 10% apart: the tracker's own period jump, which snaps the phase), over the decisions' span."""
    d = decisions(run)
    d = d[d[:, 1] > 0]
    if len(d) < 2:
        return {"family_flips_per_min": None, "jumps_per_min": None, "decisions": int(len(d))}
    minutes = (d[-1, 0] - d[0, 0]) / FPS / 60.0
    fam = sum(not same_family(a, b) for a, b in zip(d[:-1, 1], d[1:, 1]))
    jump = sum(abs(b - a) > a / 10.0 for a, b in zip(d[:-1, 1], d[1:, 1]))
    return {"family_flips_per_min": fam / minutes if minutes > 0 else None,
            "jumps_per_min": jump / minutes if minutes > 0 else None, "decisions": int(len(d))}


def beat_share(run: X.Run, beat_f: float) -> float | None:
    """The share of valid decisions in the beat's family (T1's test on the decisions, a diagnostic)."""
    d = decisions(run)
    d = d[d[:, 1] > 0]
    return float(np.mean([same_family(p, beat_f) for p in d[:, 1]])) if len(d) else None


def actions(filt: np.ndarray | None) -> dict:
    """The share of decisions by the filter's action (one per decision: its first candidate row)."""
    if filt is None or not len(filt):
        return {}
    first = {}
    for r in filt:
        first.setdefault(int(r["sframe"]), str(r["action"]))
    vals = list(first.values())
    return {a: round(vals.count(a) / len(vals), 4) for a in sorted(set(vals))}


def variant_masks(run: X.Run) -> list[tuple[float, float, np.ndarray]]:
    """The fold at a run's own cycles, as pattern_lock_study's fold predictor: per cycle report (start s, period s,
    the peaks of the pattern the tracker held as a bin mask), harness clock; its lag is harness_lag.ONSET_S. The
    contribution study's row for a variant: variant_masks(whatif(...)[name].run)."""
    out = []
    for c in run.cycles:
        m = np.zeros(max(1, len(c.pattern)), bool)
        if len(c.pattern):
            m[C.peaks(np.asarray(c.pattern, float))] = True
        out.append((c.start, c.period_s, m))
    return out
