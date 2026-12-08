"""The kick-evidence choice what-if (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md section 3; plan 4.25): several event
streams' memories driven in lockstep at the chip's own cycles and lock, candidate 1's choice between streams 0 and 1,
and the per-event weights of the controls. Offline only.

  Lockstep     named replays (cycle_choice_xref.Replay, or slot_confirmation.WeightedReplay), each fed its own event
               frames, stepped on the same cycles; after every cycle call each one's predictions of the coming cycle
               (cycle_choice_study.make_wrap, the T3 studies' one form)
  Candidate1   stream_choice_ref.StreamChoice for the 1x and for the chosen cycle (each stream's own cycle choice):
               when a cycle ends, both streams' predictions made at its start are scored against its events and P
               flags; the combined prediction of the coming cycle is the chosen stream's. Section restarts follow the
               stream-0 memory (S3's reset, its novelty). It also keeps, per predictor, whole-track TPR and FPR sums
               against the flags and, when given, against the human classes (the bias check: never read by the choice)
  weights      the fixed soft weight from P (research 3.4) and a two-parameter logistic calibration of P (fitted
               leave-one-track-out; an offline control only)

`drive` runs a Lockstep (and optionally a Candidate1) over a harness run's trace, as cycle_choice_study.snare_wraps
runs one replay; `drive_cycles` does the same over synthetic cycles (L1).

Event streams, P flags and per-event weights may be given as lists (every event of the run) or as providers: callables
of the cycle call's frame that return what the chip has by then (kick_evidence_study.ChipView, plan 9 "The kick-stream
replay made causal", 2026-12-08). On a harness run only providers reproduce the chip: a list hands a cycle cut short by
a phase correction the events after its report, and every event its final P decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import confidence_study as C
import cycle_choice_study as CS
import repetition as REP
import rhythm_xref as X
import stream_choice_ref as SC

FPS = 62.5
HORIZONS = C.HORIZONS
CHOICE_PREDICTORS = ("1x", "chosen")


def wrap_of(rp, frame: int, back: float, period: float, beat_f: float):
    """A replay's predictions of the coming cycle after a cycle call (None while S3 is off or the cycle is more than 4%
    off S3's): cycle_choice_study.snare_wraps' form."""
    if rp.rep is None:
        return None
    cands = [(c.n, c.ptr, c.a, c.b) if c is not None else None for c in rp.cc.cands]
    return CS.make_wrap(frame, period, rp.rep.nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), cands,
                        rp.cc.chosen, beat_f, back=back)


def at(x, frame):
    """A stream given as a list (every event) or as a provider (what the chip has at the call at `frame`)."""
    return x(frame) if callable(x) else x


class Lockstep:
    """replays: name -> replay; frames: name -> its events (a list or a provider of the call's frame); views: name ->
    an object whose at(frame) moves the replay's per-event flags and weights to the call (kick_evidence_study.AsOf)."""

    def __init__(self, replays: dict, frames: dict, views: dict | None = None):
        self.replays = replays
        self.frames = frames
        self.views = views or {}
        self.wraps: dict[str, list] = {k: [] for k in replays}   # per call: the Wrap or None

    def cycle(self, start_f: float, period_f: float, lock: float, cyc: tuple, nxt: tuple) -> None:
        for k, rp in self.replays.items():
            if k in self.views:
                self.views[k].at(nxt[0])
            rp.cycle(start_f, period_f, lock, at(self.frames[k], nxt[0]), cyc, nxt)

    def after_call(self, frame: int, back: float, period: float, beat_f: float) -> dict:
        out = {k: wrap_of(rp, frame, back, period, beat_f) for k, rp in self.replays.items()}
        for k, w in out.items():
            self.wraps[k].append(w)
        return out


@dataclass
class Totals:
    """Whole-track sums for J (the bias check): per stream, matched positives and negatives; the class counts."""
    tp: list = field(default_factory=lambda: [0, 0])
    fp: list = field(default_factory=lambda: [0, 0])
    pos: int = 0
    neg: int = 0

    def add(self, preds, pos_m, neg_m) -> None:
        import cycle_choice_ref as R
        for s, p in enumerate(preds):
            p = np.zeros(len(pos_m), bool) if p is None else p
            self.tp[s] += R.max_matching(pos_m, p)
            self.fp[s] += R.max_matching(neg_m, p)
        self.pos += int(pos_m.sum())
        self.neg += int(neg_m.sum())

    def j(self) -> list[float | None]:
        if not self.pos or not self.neg:
            return [None, None]
        return [self.tp[s] / self.pos - self.fp[s] / self.neg for s in range(2)]


def masks(frames: list[int], start_f: float, period_f: float, nb: int) -> np.ndarray:
    """Events of a cycle as a bin mask, by S3's rule (repetition.cycle_hits, as cycle_choice_xref.Replay collects)."""
    half = period_f / nb / 2
    inside = [k for k in frames if start_f - half <= k < start_f + period_f - half]
    return REP.cycle_hits(np.asarray(inside, float) / FPS, start_f / FPS, period_f / FPS, nb)


class Candidate1:
    """streams: the two Lockstep names (0: all events, 1: confirmed). conf / unc: the P flags as event frames (lists,
    or providers of the scoring call's frame). truth: optional (K frames, B frames), the human classes, for the bias
    check only (lists or providers)."""

    def __init__(self, streams: tuple[str, str], conf, unc, truth: tuple | None = None):
        self.streams = streams
        srt = lambda x: x if callable(x) else sorted(x)  # noqa: E731
        self.conf, self.unc = srt(conf), srt(unc)
        self.truth = (srt(truth[0]), srt(truth[1])) if truth is not None else None
        self.choice = {p: SC.StreamChoice() for p in CHOICE_PREDICTORS}
        self.flags = {p: Totals() for p in CHOICE_PREDICTORS}
        self.human = {p: Totals() for p in CHOICE_PREDICTORS}
        self.prev: dict | None = None
        self.combined: list = []
        self.on_stream1 = {p: 0 for p in CHOICE_PREDICTORS}
        self.scored = 0
        self.restarts = 0
        self.log: list[dict] = []     # per scored cycle: its start frame, and per predictor each stream's matches
        self.last_scored: float | None = None    # the start frame of the last cycle scored
        self.used: list[tuple] = []   # per combined prediction: (its cycle's start frame, the last cycle scored then)

    def ended(self, start_f: float, period_f: float, frame: int | None = None) -> None:
        """The cycle that began at the previous call ended: score the predictions made then (before any memory learns
        it), on the flags the chip has at the scoring call (`frame`; needed when they are providers)."""
        if self.prev is None:
            return
        w0, w1 = self.prev.get(self.streams[0]), self.prev.get(self.streams[1])
        if w0 is None or w1 is None or w0.nb != w1.nb:
            return
        nb = w0.nb
        conf = masks(at(self.conf, frame), start_f, period_f, nb)
        unc = masks(at(self.unc, frame), start_f, period_f, nb)
        T = period_f / FPS
        self.scored += 1
        self.last_scored = start_f
        entry = {"start": start_f}
        for p in CHOICE_PREDICTORS:
            preds = [w0.preds[p][1], w1.preds[p][1]]
            entry[p] = self.choice[p].score(preds, conf, unc, T)
            entry[f"{p}_chosen"] = self.choice[p].chosen
            self.flags[p].add(preds, conf, unc)
            if self.truth is not None:
                self.human[p].add(preds, masks(at(self.truth[0], frame), start_f, period_f, nb),
                                  masks(at(self.truth[1], frame), start_f, period_f, nb))
        self.log.append(entry)

    def section(self, rp0) -> None:
        """After the replays stepped the ended cycle: a section restart of the stream-0 memory returns the choice to
        stream 0."""
        ev = rp0.log[-1] if rp0.log else {}
        if ev.get("formed") or ev.get("novelty"):
            self.restarts += 1
            for c in self.choice.values():
                c.restart()

    def after_call(self, wraps: dict) -> None:
        """The combined prediction of the coming cycle: per predictor, the chosen stream's."""
        self.prev = wraps
        w0, w1 = wraps.get(self.streams[0]), wraps.get(self.streams[1])
        if w0 is None:
            self.combined.append(None)
            return
        self.used.append((w0.start * FPS, self.last_scored))
        preds = {}
        for p in CHOICE_PREDICTORS:
            s = self.choice[p].chosen
            src = w1 if (s == 1 and w1 is not None and w1.nb == w0.nb) else w0
            preds[p] = src.preds[p]
            self.on_stream1[p] += src is w1
        self.combined.append(CS.Wrap(start=w0.start, period=w0.period, nb=w0.nb, preds=preds))

    def summary(self) -> dict:
        n = max(1, sum(w is not None for w in self.combined))
        out = {"scored_cycles": self.scored, "restarts": self.restarts}
        for p in CHOICE_PREDICTORS:
            jf, jh = self.flags[p].j(), self.human[p].j()
            out[p] = {"share_stream2": round(self.on_stream1[p] / n, 3),
                      "J_flags": [None if x is None else round(x, 3) for x in jf],
                      "J_human": [None if x is None else round(x, 3) for x in jh]}
        return out


def drive(run: X.Run, lock: Lockstep, beat_f: float, cand1: Candidate1 | None = None) -> None:
    """The lockstep (and candidate 1) over a harness run's cycles and lock, as cycle_choice_study.snare_wraps."""
    prev = None
    first_lock = X.first_lock_tracker()
    for kind, ins, o in run.trace:
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            start_f = prev[0] - prev[1]
            if cand1 is not None:
                cand1.ended(start_f, prev[2], frame)
            lock.cycle(start_f, prev[2], prev[3], (prev[0], prev[1]), (frame, back))
            if cand1 is not None:
                cand1.section(lock.replays[cand1.streams[0]])
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        w = lock.after_call(frame, back, period, beat_f)
        if cand1 is not None:
            cand1.after_call(w)


def drive_cycles(cycles: list[tuple[float, float]], lock: Lockstep, beat_f: float,
                 cand1: Candidate1 | None = None) -> None:
    """The same over synthetic contiguous cycles on the lock: (start frame, period frames) each, back 0 at whole
    frames."""
    prev = None
    for start_f, period_f in cycles:
        frame, back = int(round(start_f)), float(round(start_f) - start_f)
        if prev is not None:
            s0 = prev[0] - prev[1]
            if cand1 is not None:
                cand1.ended(s0, prev[2], frame)
            lock.cycle(s0, prev[2], 0.0, (prev[0], prev[1]), (frame, back))
            if cand1 is not None:
                cand1.section(lock.replays[cand1.streams[0]])
        prev = (frame, back, period_f)
        w = lock.after_call(frame, back, period_f, beat_f)
        if cand1 is not None:
            cand1.after_call(w)


# --- the controls' weights -------------------------------------------------------------------------------------------


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def fit_logistic(x: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[float, float]:
    """Maximum-likelihood logistic regression of y (0/1) on x, two parameters (a, b): Newton's method (IRLS)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    a = b = 0.0
    for _ in range(iters):
        p = sigmoid(a + b * x)
        w = p * (1 - p)
        g = np.array([np.sum(y - p), np.sum((y - p) * x)])
        H = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(a), float(b)


def loto_fits(per_track: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, tuple[float, float]]:
    """Leave one track out: each track's (a, b) fitted on every other track's decided events (P dB, K)."""
    out = {}
    for t in per_track:
        xs = [v[0] for k, v in per_track.items() if k != t]
        ys = [v[1] for k, v in per_track.items() if k != t]
        out[t] = fit_logistic(np.concatenate(xs), np.concatenate(ys).astype(float))
    return out


def logistic_weight_q8(p_db: float, ab: tuple[float, float]) -> int:
    return int(min(256, max(0, np.floor(256 * float(sigmoid(ab[0] + ab[1] * p_db))))))
