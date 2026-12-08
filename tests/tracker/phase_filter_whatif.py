"""The phase filter's what-if (plan 4.17): today's tracker run once with --phase-trace, the shadow phase from the
reference (phase_filter_ref) on that trace, and both scored on the same run.

  run_track      one harness run with every dump rhythm_xref reads, the phase trace and (optionally) the nRF52840 snare
                 dump; the shadow from it, its slots' rates from the chip's S3 on the same run (s3_timeline)
  s3_timeline    the chip's S3 (s3_xref.Replay: its cycles, lock and kick gate) on its kick events, its
                 per-bin hit probabilities after each cycle it learned (phase_filter_ref.S3Timeline)
  shadow_cycles  the shadow's cycles as confidence_study.TrackerCycle (T3 places them as it places today's)
  shadow_run     the run with the shadow's cycle calls in place of today's in the signals trace, for the snare memory's
                 references (T3s): S3's lock at each shadow cycle is the chip's as of then (the trace's last outputs)
  pattern_check  the phase trace's pattern at each of today's cycle calls equals the signals trace's P call (the trace is
                 the tracker's: the study refuses to report otherwise)
  t2_frames      T2 on the frame clock: the phase at each human kick's frame, minus the random-frame null

Harness only: device builds have no hook, and the shadow writes nothing back.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import confidence_study as C
import phase_filter_ref as R
import rhythm_xref as X
import s3_xref as S3X
import snare_memory_study as SM

FPS = 62.5


@dataclass
class Track:
    run: X.Run
    phase: list               # phase_filter_ref.read_phase_trace
    shadow: R.Result


def run_track(exe: str, pcm: Path, d: Path, extra=(), fps: float = 60.0, snare: bool = False,
              pf: R.PhaseFilter | None = None) -> Track:
    """One harness run (rhythm_xref.harness's dumps, --phase-trace, and with snare the nRF52840 snare dump at
    d/snare.csv) and the shadow phase on it."""
    d.mkdir(parents=True, exist_ok=True)
    pt = d / "phase.csv"
    args = [f"--phase-trace={pt}", *extra]
    if snare:
        args.append(f"--snare-dump={d / 'snare.csv'}")
    files = X.harness(exe, pcm, d, args, fps=fps)
    files["phase"] = pt
    run = X.load(files)
    trace = R.read_phase_trace(pt)
    return Track(run, trace, R.run(trace, pf or R.PhaseFilter(lam_source=s3_timeline(run))))


def s3_timeline(run: X.Run) -> R.S3Timeline:
    """The chip's S3 over its own cycles (the signals trace's C calls), lock and kick gate, on its kick events as
    RhythmSignals saw them at each call (snare_memory_study.kick_provider: the chip's own kick memory): after each cycle
    it learned, the next cycle's start, S3's cycle and its per-bin p. Causal: the state at a C call uses the events
    before it. S3's lock is rhythm_xref.cycle_lock, as on the chip (until 2026-12-08 the traced lock as it stood, which
    misses the lock's identity and the cycles before S1's first lock)."""
    rp = S3X.Replay(decisions=run.decisions)
    events = SM.kick_provider(run)
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), at=i, cyc=(prev[0], prev[1]),
                     nxt=(frame, back))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is not None:
            out.append(R.S3State(frame, frame - back, rp.rep.cycle_s * FPS, rp.rep.p().copy()))
    return R.S3Timeline(out)


def shadow_cycles(res: R.Result) -> list[C.TrackerCycle]:
    """The shadow's cycle reports as T3's cycles: start = frame - back, the tracker's pattern then."""
    return [C.TrackerCycle(r.frame, r.back, r.period, np.asarray(r.pattern, float)) for r in res.reports]


def today_reports(run: X.Run) -> list[tuple[int, float, float]]:
    """Today's cycle calls (frame, back, period) in the signals trace."""
    return [(int(ins[0]), float(ins[1]), float(ins[2])) for kind, ins, _ in run.trace if kind == "C"]


def shadow_run(run: X.Run, reports) -> X.Run:
    """The run with its cycle calls (C, and the P calls before them) replaced by `reports` ((frame, back, period) or
    phase_filter_ref.Report), each inserted after the last trace call of its frame, with the outputs of the last call
    before it (today's cycle calls included: S1's lock as the chip held it then). The kick-gate decisions refer to the
    original trace's indices, so the result has none: it is for the memories without the gate (the snare memory)."""
    reps = sorted(((int(r[0]), float(r[1]), float(r[2])) if isinstance(r, tuple) else (r.frame, r.back, r.period)
                   for r in reports), key=lambda x: x[0])
    out, j, last_o, cur = [], 0, None, None

    def flush(upto: int | None):
        nonlocal j
        while j < len(reps) and (upto is None or reps[j][0] < upto):
            out.append(("C", [float(reps[j][0]), reps[j][1], reps[j][2]], last_o))
            j += 1

    for kind, ins, o in run.trace:
        if kind != "P":
            f = int(ins[0])
            if cur is not None and f > cur:
                flush(f)
            cur = f
        if kind not in ("C", "P"):
            out.append((kind, ins, o))
        last_o = o
    flush(None)
    return replace(run, trace=out, cycles=[], decisions=[])


def pattern_check(run: X.Run, phase: list) -> dict:
    """At each of today's cycle calls (frame f), the phase trace's pattern then (its last A or S line stamped before f)
    against the signals trace's P call before the C call (before the first analysis, the tracker's initial pattern: all
    zeros): {"cycles", "mismatches", "first"}."""
    k = 0
    timeline = [(r[1], r[4] if r[0] == "A" else r[2]) for r in phase if r[0] in ("A", "S")]
    cur = None             # before the first analysis the tracker holds its initial pattern, all zeros (no peaks)
    want, prev = [], None
    for kind, ins, _ in run.trace:
        if kind == "P":
            prev = np.asarray(ins, float)
        elif kind == "C":
            want.append((int(ins[0]), prev if prev is not None else np.zeros(0)))
            prev = None
        else:
            prev = None
    bad, first = 0, None
    for f, p in want:
        while k < len(timeline) and timeline[k][0] < f:
            cur = timeline[k][1]
            k += 1
        same = (not np.any(p)) if cur is None else (len(cur) == len(p) and np.array_equal(np.float32(cur), np.float32(p)))
        if not same:
            bad += 1
            if first is None:
                first = f
    return {"cycles": len(want), "mismatches": bad, "first": first}


def t2_frames(frames: np.ndarray, phase: np.ndarray, kicks: np.ndarray, starts: list[float], lag: float,
              draws: int = C.NULL_DRAWS) -> list[float]:
    """T2 per window on the frame clock: lock (confidence_study.lock, max over m = 1, 2, 4) of the phase at each human
    kick's frame (the frame its audio ends in, kick + lag on the harness clock), minus the mean lock of as many random
    frames of the window (draws times, seeded as phase 1's). nan with fewer than 4 kicks or no phase."""
    rng = np.random.default_rng(1)
    t = frames / FPS
    out = []
    for w0 in starts:
        kw = kicks[(kicks >= w0) & (kicks < w0 + C.WIN_S)]
        rm = np.flatnonzero((t - lag >= w0) & (t - lag < w0 + C.WIN_S) & np.isfinite(phase))
        if len(kw) < 4 or len(rm) < 10:
            out.append(float("nan"))
            continue
        idx = np.clip(np.searchsorted(frames, np.ceil((kw + lag) * FPS)), 0, len(frames) - 1)
        ph = phase[idx]
        if not np.all(np.isfinite(ph)):
            out.append(float("nan"))
            continue
        nul = np.mean([C.lock(phase[rng.choice(rm, len(kw))]) for _ in range(draws)])
        out.append(float(C.lock(ph) - nul))
    return out


def stability(er: np.ndarray, t0: float, t1: float, col: int = 1) -> tuple[float, float]:
    """4f's stability rule on A7's residuals (phase_filter_ref.Result.event_res; col 1 the shadow's, 2 today's): (the
    worst |residual| from the 5th kick event after each transition (the step at t0 and its end at t1, seconds), the
    worst residual of the opposite sign after it: the overshoot)."""
    t = er[:, 0] / FPS
    step = er[(t > t0) & (t < t1), col]
    end = er[(t > t1) & (t < t1 + 7.0), col]
    worst = max(np.abs(step[4:]).max(), np.abs(end[4:]).max())
    over = max(0.0, -step.min(), end.max())
    return float(worst), float(over)


def sigma2_scan(exe: str, d: Path, seeds=range(4), ks=range(13)) -> dict:
    """Plan 4.17's rule for sigma^2, on synthetic A7 only: per k (sigma^2 = Cannon's / 2^k) and seed, the stability
    rule's (worst, overshoot) for the shadow on A7's harness run (one run per seed: the phase trace doesn't depend on
    sigma^2). The plan's rule picks the largest (smoothest) k whose worst and overshoot are within 0.75 frame on every
    seed; when no k meets it (the 2026-12-07 re-scan), the k with the smallest worst value over the seeds
    (phase_filter_ref's SIGMA2 comment records the scan)."""
    import synth as S
    out = {}
    for seed in seeds:
        pcm, truth = S.scenario("A7", seed=seed)
        p = d / f"A7_{seed}.pcm"
        d.mkdir(parents=True, exist_ok=True)
        pcm.tofile(p)
        tk = run_track(exe, p, d / f"A7_{seed}")
        t0, t1 = truth.sections
        for k in ks:
            res = R.run(tk.phase, R.PhaseFilter(sigma2=R.SIGMA2_CANNON / 2 ** k, lam_source=s3_timeline(tk.run)))
            out[(k, seed)] = stability(res.event_res, t0, t1)
    return out
