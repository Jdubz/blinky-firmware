"""A pattern-template phase filter (PIPPET) beside today's phase: the reference (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.17).

Reported only (R1): nothing here feeds the chip, and the tracker's phase, period, fold, picks and LEDs are untouched. It
is a second phase estimate, the "shadow phase", run offline on what the harness's --phase-trace records of the tracker.

The model (Cannon 2021, PIPPET; the reference code joncannon/PIPPET, run_PIPPET.m and PIPPET_stream_params.m): the
phase advances at one frame per frame with diffusion sigma^2, and events come as a point process whose rate is a
template of Gaussian peaks over the cycle plus a background:

    lambda(u) = LAMBDA0 + sum_i lam_i N(u; u_i, V_SLOT)          (u: frames since the template's bin 0)

The filter holds a Gaussian posterior over the phase, mean phi (a fraction of the period in force) and variance V
(frames^2). Per spectral frame:

  prior      phi += 1 / P;  V += SIGMA2   (P: the tracker's fractional period, the period in force)
  observe    the frame holds a kick event or it doesn't. Each slot i (and its copies one period either side) contributes
             Lam_i = lam_i N(d_i; 0, V + V_SLOT), the probability of an event from it this frame (d_i = u_i - phi, frames),
             and its conditional posterior: mean shifted by V / (V + V_SLOT) d_i, variance K = V V_SLOT / (V + V_SLOT).
             An event: the posterior is the mixture of the background (weight LAMBDA0, the prior unchanged) and the slots
             (weights Lam_i), moment-matched to one Gaussian (Cannon's mu-hat and V-hat). No event: the prior times
             (1 - lambda), moment-matched: Cannon's between-event drift in its exact form on the frame grid. His Euler
             step mu += dt Lam (mu - mu_hat) is the first-order term of this one; at one step per frame (dt about a
             peak's width) the exact update divides by 1 - Lam, which the Euler step leaves out.
  cap        V <= P^2 / 12: a phase spread wider than uniform over the cycle means no phase is known (no lock)

and at the tracker's events, as read from the phase trace:

  D (decision)  the period in force becomes the decision's. Without a jump the filter keeps the frames since its bin 0
                (phi P), so a new period moves no past slot: phi becomes phi P / P'. On a period jump (today's phase
                snaps) or the first decision, the filter restarts at today's target phase with V = V0, and holds no
                template until the next pattern (the one the tracker holds is the old period's).
  A (analysis)  the template's slots become the new pattern's peaks (local maxima >= PEAK_MIN, at most MAX_SLOTS, the
                highest). The pattern is rotated to the accent the fold found, so its bin 0 moves in time with every
                analysis: the filter re-anchors (phi -= the move of the pattern's whole-bin origin, as a fraction of P),
                so its prediction in absolute time is unchanged by the rotation; each slot sits at its peak's sub-bin
                vertex (refine). Where the accent moved to another peak (A7), the new template is laid over the recent
                kick events instead (align). The timing comes from the events, the shape from the fold.
  S (slot check) the template becomes the (possibly blended) pattern; bin 0 is kept, no re-anchor.

The rates are Cannon's (PIPPET_params.m, expectation_func.m): lam(phi) is an event rate, so lam_i, the mass of slot i's
Gaussian, is the expected number of events from slot i per pass, and LAMBDA0 the rate of events from no slot.
  lam_i    S3's per-bin hit probability on the same kick events (the chip's section memory, read at the slot's frame
           with S3's +-1-bin tolerance: S3Timeline), the event probability per pass; S3's prior (0.5) before S3 has a
           cycle of the template's family. Not the fold's height: the fold is min-max normalized bass flux, a shape.
  lam_0    estimated online from the events outside the slots (more than SLOT_OUT frames from every slot copy): events
           per frame there, forgotten with a half-life of LAMBDA0_HALF_S, from a prior of one event per 2 s.

Cycles: the filter reports a cycle where phi crosses 1 forward (drift, an event, a re-anchor), with back = phi x P, as
the tracker does (AudioTracker::signalsCycle); a backward crossing skips the next forward one, as the tracker's
skipNextWrap_ does. Each report predicts with the pattern the tracker holds then (the latest A or S line), so the
shadow's T3 differs from today's by the phase alone.

Frames are spectral frames (62.5 a second) on RhythmSignals' clock. Double precision throughout: a port would carry its
own L3 against this reference.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import rhythm_ref as RR

FPS = 62.5
PEAK_MIN = 0.5           # the template's slots: the pattern's peaks as T3 reads them (confidence_study.PEAK_MIN)
MAX_SLOTS = 16           # at most 16 Gaussian terms (plan 4.17): the highest peaks
COPIES = (-1, 0, 1)      # each slot one period either side as well: the template repeats every cycle
# The slot's timing variance (frames^2): Cannon's template variance (0.0001 s^2, a 10 ms peak; PIPPET_params.m) plus
# the frame grid's own (one frame, uniform: 1/12 frame^2). Derived, not tuned.
V_SLOT = 0.0001 * FPS * FPS + 1.0 / 12.0
# The background (events per frame not explained by the template): its prior, one in 2 s (the far-event test: an event 4
# standard deviations from every slot is the background's), worth LAMBDA0_PRIOR_FRAMES of exposure. Estimated online
# from the events outside the slots (Cannon's lambda_0 is the rate of events no slot explains): an event or a frame more
# than SLOT_OUT frames from every slot copy (S3's read: a hit within one 2-frame bin of a slot, plus half a bin) is
# background evidence, forgotten with a half-life of LAMBDA0_HALF_S (S3's memory floor, T_half >= 32 s, plan 4.7).
LAMBDA0 = 1.0 / (2.0 * FPS)
LAMBDA0_PRIOR_FRAMES = 2.0 * FPS
LAMBDA0_HALF_S = 32.0
SLOT_OUT = 3.0
# A slot's rate before S3 has a cycle of the template's family: S3's prior mean (repetition.PRIOR, no counts).
LAM_PRIOR = 0.5
# Re-anchoring (found while designing, plan 4.17): the pattern is the fold's, and the fold is itself a timing estimate
# (every epoch of bass flux in the buffer). Where the accent moves to another peak (A7: the fold grows a peak at the
# displaced kicks, and the rotation jumps to it once it is the larger), re-anchoring by the rotation's move puts bin 0 on
# the fold's new peak, while the filter has already followed the events there: the same displacement counted twice. So
# when the accent moves to another peak (PhaseFilter.accent_moved: its slot lands ALIGN_MIN_MOVE, a frame, or more from
# the old accent slot; peaks are two bins or more apart), the new template is laid over the last N_RECENT
# kick events (align) within ALIGN_FRAMES of that move: 3 frames (48 ms), more than A7's 40 ms step and under half the
# closest slot spacing the fold holds at 16ths above 150 BPM (6 frames). On a grid of ALIGN_STEP frames. Every other
# pattern is re-anchored by the rotation's move alone: aligning at every analysis (about 10 a second) is a second phase
# estimator beside the filter, which moves phi by the whole fit regardless of V (review 2026-12-07: on kick events of
# precision 0.25 its phase error's sd was 3.8 frames, against 0.4 without it).
ALIGN_FRAMES = 3.0
ALIGN_STEP = 0.1
ALIGN_MIN_MOVE = 1.0
N_RECENT = 8             # the kick events a new template is laid over: two bars of four-on-the-floor at a beat cycle
V0 = 4.0                 # frames^2 at a (re)start from today's target: a 2-frame (32 ms) spread
# The phase diffusion (frames^2 per frame), Cannon's sigma_phi^2 (his simulations: 0.05^2 s^2/s). Set on the synthetic
# scenarios by plan 4.17's rule and then fixed, never on the reviews: the smoothest value of Cannon's halving grid
# (0.05^2 s^2/s / 2^k, k = 0..12) that passes A7's stability rule with a quarter-frame margin on seeds 0-3
# (phase_filter_whatif.sigma2_scan). Re-run 2026-12-07 after the review's fixes: the worst residual from the 5th event
# after each transition, or the overshoot, over the four seeds (frames): k = 0 1.27, 1 0.98, 2 0.86, 3 0.80, 4 0.78,
# 5 0.77, 6 0.81, 7 1.10, 8 1.16, 9 0.96, 10-12 1.06-1.22. No k keeps the quarter-frame margin: the worst residuals
# are single events the detection placed about a frame off (today's phase is a frame off at the same event). The
# smallest worst residual is k = 5, which the L2 bar (1 frame) holds; first built (2026-12-06), every pattern aligned to
# the events, k = 5 gave 0.72.
SIGMA2_CANNON = 0.05 ** 2 * FPS   # frames^2 per frame: Cannon's sigma_phi = 0.05 s/sqrt(s)
SIGMA2_K = 5
SIGMA2 = SIGMA2_CANNON / 2 ** SIGMA2_K


def slot_bins(pattern) -> tuple[np.ndarray, np.ndarray]:
    """The template from a pattern: (bins, heights) of its peaks, local maxima >= PEAK_MIN on the circle
    (confidence_study.peaks), the MAX_SLOTS highest (ties: the lower bin), in bin order. The fold's bins are whole frames
    from bin 0 (updatePlpAnalysis samples each epoch at start + j), so a slot at bin j sits j frames after bin 0 at any
    period: the filter places it at j / P of its cycle."""
    p = np.asarray(pattern, float)
    n = len(p)
    if n < 3:
        return np.zeros(0, int), np.zeros(0)
    pk = np.flatnonzero((p >= np.roll(p, 1)) & (p > np.roll(p, -1)) & (p >= PEAK_MIN))
    if len(pk) > MAX_SLOTS:
        order = sorted(pk.tolist(), key=lambda b: (-p[b], b))[:MAX_SLOTS]
        pk = np.array(sorted(order), int)
    return pk, p[pk]


def slots(pattern) -> tuple[np.ndarray, np.ndarray]:
    """slot_bins as fractions of the pattern's bin count (T3's reading of the pattern's cycle)."""
    pk, h = slot_bins(pattern)
    return pk / max(len(pattern), 1), h


def refine(pattern, pk: np.ndarray) -> np.ndarray:
    """Each peak bin refined to the vertex of the parabola through it and its neighbours on the circle (offset clamped
    to +-0.5 bin, as the tracker's accent and tempo peaks): frames after bin 0. The fold's bins sample the music at whole
    frames of the newest epoch, and that grid slides against the music by the period's fraction every epoch (bin 0 at
    the snapshot's frame less the bins, rotated by whole bins), so an unrefined slot sits up to half a frame off its
    peak, and which half changes from epoch to epoch while the music stays put."""
    p = np.asarray(pattern, float)
    n = len(p)
    out = np.asarray(pk, float).copy()
    for i, b in enumerate(np.asarray(pk, int)):
        a, c, d = p[(b - 1) % n], p[b], p[(b + 1) % n]
        den = a - 2.0 * c + d
        if abs(den) > 1e-9:
            out[i] = b + min(max(0.5 * (a - d) / den, -0.5), 0.5)
    return out


@dataclass
class S3State:
    """S3's counts as the chip holds them after learning the cycle that ended at `frame`: the next cycle starts at
    `start` (frames), S3's cycle is `cycle` frames in len(p) bins, bin b centred at start + b cycle / len(p)
    (repetition.cycle_hits), p its hit probability per cycle (repetition.Repetition.p)."""
    frame: int
    start: float
    cycle: float
    p: np.ndarray


class S3Timeline:
    """S3's per-bin hit probabilities over a run, causally: at frame f the state of the last cycle S3 learned at or
    before f (phase_filter_whatif.s3_timeline replays the chip's S3 on its kick events)."""

    def __init__(self, states: list[S3State]):
        self.states = sorted(states, key=lambda s: s.frame)
        self.frames = [s.frame for s in self.states]

    def index(self, frame: int) -> int:
        """The state in force at `frame` (-1: none yet)."""
        return bisect.bisect_right(self.frames, frame) - 1

    def lam(self, i: int, at: np.ndarray, period: float) -> np.ndarray | None:
        """lam per slot from state i: each slot at frame at[k] (the template's placement), with the template's period
        `period`. The probability of an event per pass of the slot: S3's p at the slot's bin with S3's +-1-bin
        tolerance (the max over the three: the bin repetition.score credits a hit to). The template's cycle and S3's
        may differ by x2 or x4 (S3 follows the lock): a template m times S3's cycle passes one S3 position per pass; an
        S3 cycle m times the template's holds m positions per slot, and the slot's rate is their mean. None: no state,
        or S3's cycle outside the template's family."""
        if i < 0:
            return None
        st = self.states[i]
        nb = len(st.p)
        if not nb:
            return None
        if any(RR.within(period, m * st.cycle) for m in (1.0, 2.0, 4.0)):
            reps = 1
        else:
            reps = next((m for m in (2, 4) if RR.within(st.cycle, m * period)), 0)
            if not reps:
                return None
        at = np.asarray(at, float)
        out = np.zeros(len(at))
        for k in range(reps):
            b = np.floor(((at + k * period - st.start) % st.cycle) / st.cycle * nb + 0.5).astype(int) % nb
            out += np.maximum(np.maximum(st.p[b], st.p[(b - 1) % nb]), st.p[(b + 1) % nb])
        return out / reps


def align(events, u_new, lam_new, period: float, moved: float, v_slot: float = V_SLOT, lam0: float = LAMBDA0) -> float:
    """Where a new template's bin 0 goes in the filter's frame (frames from its current bin 0): the shift within
    ALIGN_FRAMES of `moved` (the rotation's own move of bin 0) under which the recent kick events, at the phases the
    filter gave them (`events`, fractions in its current frame), are most likely:
    sum_k log(lam0 + sum_i lam'_i N(e_k - u'_i - shift; 0, 2 V_SLOT)) on the circle, on an ALIGN_STEP grid; ties to the
    one nearest `moved`. With no events or an empty template, `moved`."""
    if not len(events) or not len(u_new):
        return moved
    best, best_s = -math.inf, moved
    n = int(round(ALIGN_FRAMES / ALIGN_STEP))
    e = np.asarray(events, float) * period
    un = np.asarray(u_new, float) * period
    lam = np.asarray(lam_new, float)
    var = 2.0 * v_slot
    for k in sorted(range(-n, n + 1), key=abs):
        sh = moved + k * ALIGN_STEP
        d = e[:, None] - un[None, :] - sh
        d -= np.floor(d / period + 0.5) * period
        like = lam0 + (lam[None, :] * np.exp(-0.5 * d * d / var)).sum(axis=1) / math.sqrt(2.0 * math.pi * var)
        sc = float(np.log(like).sum())
        if sc > best + 1e-12:
            best, best_s = sc, sh
    return best_s


@dataclass
class Moments:
    """One frame's observation: the posterior shift (frames) and variance."""
    shift: float
    var: float
    hazard: float            # the probability of an event this frame under the prior (Lambda)


def observe(V: float, d: np.ndarray, lam: np.ndarray, event: bool, lam0: float = LAMBDA0, v_slot: float = V_SLOT,
            absences: bool = True, euler: bool = False) -> Moments:
    """The posterior after one frame with (event) or without an event, moment-matched, given the prior N(0, V) in frames
    relative to the current mean and the slots at offsets d (frames) with weights lam. Mutants: absences=False learns
    nothing from a frame without an event (Large & Jones' oscillator updates only at events); euler=True takes Cannon's
    between-event Euler step for one frame (dt = 1 frame) instead of the exact update."""
    s = V + v_slot
    w = lam * np.exp(-0.5 * d * d / s) / math.sqrt(2.0 * math.pi * s)   # Lam_i
    gain = V / s
    mi = gain * d                                                      # each slot's conditional mean shift
    K = V * v_slot / s
    hz = lam0 + float(w.sum())
    if not hz < 1.0:
        raise ValueError(f"event probability {hz} per frame: the template's peaks overlap past a probability")
    if event:
        m = float((w * mi).sum()) / hz
        var = (lam0 * (V + m * m) + float((w * (K + (mi - m) ** 2)).sum())) / hz
    elif euler:
        # run_PIPPET.m: mu += dt (1 - Lam (mu_hat - mu)), V += dt (sigma^2 - Lam (V_hat - V)), V_hat about the mean
        m = -float((w * mi).sum())
        var = V + float((w * (V - K - mi * mi)).sum())
    elif absences:
        rest = 1.0 - hz
        m = -float((w * mi).sum()) / rest
        var = ((1.0 - lam0) * (V + m * m) - float((w * (K + (mi - m) ** 2)).sum())) / rest
    else:
        m, var = 0.0, V
    if not var > 0.0:
        raise ValueError(f"posterior variance {var} <= 0 (V {V}, event {event})")
    return Moments(m, var, hz)


@dataclass
class Report:
    """A cycle the shadow phase began: reported at `frame`, `back` frames after its start, of `period` frames, predicting
    with `pattern` (the tracker's pattern then)."""
    frame: int
    back: float
    period: float
    pattern: np.ndarray


@dataclass
class PhaseFilter:
    sigma2: float = SIGMA2
    v_slot: float = V_SLOT
    lam0: float = LAMBDA0             # lambda_0's prior (lam0_online), or its fixed value (lam0_online False)
    v0: float = V0
    lam_source: S3Timeline | None = None   # lam_i from S3 (None: every slot at lam_fixed, or LAM_PRIOR)
    lam_fixed: float | None = None    # with no S3: every slot's rate (synthetic tests: the known per-pass rate)
    lam_heights: bool = False         # mutant: lam_i = the fold's peak heights (as first built)
    lam0_online: bool = True          # mutant switch: False holds lambda_0 at lam0
    absences: bool = True
    fixed_gain: float | None = None   # mutant: a constant gain at events, no variance (V never moves)
    reanchor: bool = True             # mutant switch: False keeps phi when the pattern's bin 0 moves
    align: bool = True                # mutant switch: False re-anchors by the rotation alone (the fold's timing leaks)
    align_always: bool = False        # mutant: aligns every pattern (as first built), not only a whole-bin rotation
    recent_follow: bool = True        # mutant switch: False keeps the events' arrival phases (moved by re-anchors only)
    keep_frames: bool = True          # mutant switch: False keeps phi as a fraction at a period change (no jump)
    whole_bins: bool = True           # mutant switch: False anchors at the trace's bin0 and slots at whole bins (as
                                      # first built: the accent estimate's sub-bin noise and the grid's slide leak)
    euler: bool = False               # mutant: Cannon's Euler step between events
    cap: bool = True                  # mutant switch: False lets V grow past P^2 / 12
    copies: tuple = COPIES            # mutant: (0,) holds each slot on one cycle only
    drop_on_jump: bool = True         # mutant switch: False keeps the old period's template after a restart
    on: bool = False                  # running: after the first decision
    phi: float = 0.0                  # fraction of the period in force, [0, 1)
    V: float = 0.0                    # frames^2
    period: float = 0.0
    anchor: float | None = None       # the frame where the current template's bin 0 sits (None: no template yet)
    skip: bool = False
    recent: list = field(default_factory=list)   # the last N_RECENT kick events' phases (fractions, current frame)
    fresh: bool = False               # (re)started since the last pattern: the next one is taken as rotated, unaligned
    bg_n: float = 0.0                 # lambda_0's evidence: background events, forgotten (LAMBDA0_HALF_S) ...
    bg_e: float = 0.0                 # ... and the frames outside the slots
    bins: np.ndarray = field(default_factory=lambda: np.zeros(0))   # the slots, frames after the template's bin 0
    heights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lam: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lam_at: int = -2                  # the S3 state lam was read from (-2: not read since the template changed)
    pattern: np.ndarray = field(default_factory=lambda: np.zeros(0))
    reports: list = field(default_factory=list)
    aligned: int = 0                  # patterns laid over the events (reported)
    rotated: bool = True              # the last analysis's pattern was rotated to the accent (the A line's flag)

    @property
    def u(self) -> np.ndarray:
        """The slots as fractions of the period in force."""
        return self.bins / self.period if len(self.bins) else np.zeros(0)

    def vmax(self) -> float:
        return self.period * self.period / 12.0 if self.cap else math.inf

    def lam0_now(self) -> float:
        """lambda_0 in force: the background events per frame outside the slots, with the prior's exposure."""
        if not self.lam0_online:
            return self.lam0
        return (self.bg_n + self.lam0 * LAMBDA0_PRIOR_FRAMES) / (self.bg_e + LAMBDA0_PRIOR_FRAMES)

    def slot_lam(self, frame: int, u: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """lam_i for slots at fractions u of the template placed at the tracker's anchor (frame - phi P before one)."""
        if self.lam_heights:
            return np.asarray(heights, float)
        if self.lam_source is not None and len(u):
            i = self.lam_source.index(frame)
            base = self.anchor if self.anchor is not None else frame - self.phi * self.period
            lam = self.lam_source.lam(i, base + np.asarray(u, float) * self.period, self.period)
            if lam is not None:
                return lam
        return np.full(len(u), LAM_PRIOR if self.lam_fixed is None else self.lam_fixed)

    def _refresh_lam(self, frame: int) -> None:
        """Re-read lam when S3 learned a cycle since it was read (or the template changed)."""
        i = self.lam_source.index(frame) if self.lam_source is not None else -1
        if i != self.lam_at:
            self.lam = self.slot_lam(frame, self.u, self.heights)
            self.lam_at = i

    def _shift_recent(self, dphi: float) -> None:
        self.recent = [x + dphi for x in self.recent]

    def _move(self, frame: int, dphi: float) -> None:
        """phi += dphi (a fraction), reporting a forward crossing of 1 and skipping after a backward crossing of 0."""
        p = self.phi + dphi
        while p >= 1.0:
            p -= 1.0
            if self.skip:
                self.skip = False
            else:
                self.reports.append(Report(frame, p * self.period, self.period, self.pattern.copy()))
        while p < 0.0:
            p += 1.0
            self.skip = True
        self.phi = p

    def offsets(self) -> np.ndarray:
        """Each slot copy's offset from the mean, frames (slot - phi)."""
        if not len(self.u):
            return np.zeros(0)
        return np.concatenate([(self.u + k - self.phi) * self.period for k in self.copies])

    def frame(self, frame: int, elapsed: int, event: bool) -> None:
        """One spectral frame (`elapsed` frames since the last: 1 unless the clock jumped)."""
        if not self.on:
            return
        self._move(frame, elapsed / self.period)
        self.V = min(self.V + self.sigma2 * elapsed, self.vmax())
        if not len(self.u):
            return
        self._refresh_lam(frame)
        d = self.offsets()
        lam = np.tile(self.lam, len(self.copies))
        lam0 = self.lam0_now()
        # lambda_0's evidence (read before this frame's own: the frame is observed under the rate in force)
        k = 0.5 ** (elapsed / (LAMBDA0_HALF_S * FPS))
        self.bg_n *= k
        self.bg_e *= k
        if not np.any(np.abs(d) <= SLOT_OUT):
            self.bg_e += 1.0
            self.bg_n += 1.0 if event else 0.0
        if self.fixed_gain is not None:
            if event:
                near = int(np.argmin(np.abs(d)))
                self._move(frame, self.fixed_gain * d[near] / self.period)
            return
        if event:
            self.recent = (self.recent + [self.phi])[-N_RECENT:]
        m = observe(self.V, d, lam, event, lam0, self.v_slot, self.absences, self.euler)
        self._move(frame, m.shift / self.period)
        if self.recent_follow:
            # each kick event's phase in the filter's current frame: the posterior moved the template's bin 0 by
            # -shift, so every past event sits shift later against it
            self._shift_recent(m.shift / self.period)
        self.V = min(m.var, self.vmax())

    def decision(self, frame: int, target: float, period: float, jump: bool) -> None:
        old = self.period
        self.period = period
        if self.on and not jump and self.keep_frames and old > 0 and period != old:
            # The frames since the template's bin 0 (phi P) are what the events measured: a new period moves the
            # slots ahead, not the past ones. Kept as a fraction, bin 0 would move by phi (P - P') in absolute time
            # and the next re-anchor would be off by that much (review 2026-12-07).
            self._move(frame, self.phi * (old / period - 1.0))
            self.recent = [x * old / period for x in self.recent]
            self.lam_at = -2
        if jump or not self.on:
            self.on = True
            self.phi = target % 1.0
            self.V = min(self.v0, self.vmax())
            self.skip = False
            self.anchor = frame - self.phi * period   # today's phase 0 at this decision: the coming analysis's bin 0
            self.fresh = True                         # the old template is another period's: nothing to align to
            self.recent = []
            if self.drop_on_jump:
                # The pattern the tracker holds until its next analysis is the old period's: its slots, as fractions of
                # the new period, would crowd it (a bar's 16 peaks in one beat overlap past a probability; the first L5
                # run raised on dubstep and techno-machine). No template until the next pattern; the reports still carry
                # the tracker's pattern, which is what it predicts with.
                self.bins, self.heights, self.lam = np.zeros(0), np.zeros(0), np.zeros(0)
        self.lam_at = -2
        self.V = min(self.V, self.vmax())

    def analysis(self, frame: int, bin0: float, pattern, rotated: bool = True) -> None:
        """A new pattern from a PLP analysis, its bin 0 at frame `bin0` (the accent it was rotated to). The pattern's
        bins are whole frames: the rotated fold's bin 0 is the frame round(bin0) (the snapshot's frame less the bins,
        plus the whole-bin rotation, all integers), and bin0's fraction is the accent's sub-bin estimate, which moves
        between analyses with no move of the pattern (the trace's bin0 less its rounding is within half a frame).
        Re-anchoring follows the pattern's own bins, so the estimate's sub-bin noise doesn't reach the filter's phase."""
        c0 = math.floor(bin0 + 0.5) if self.whole_bins else bin0
        moved = 0.0
        if self.on and self.anchor is not None:
            moved = (c0 - self.anchor) / self.period
            moved -= math.floor(moved + 0.5)
        self.anchor = c0
        self.rotated = rotated
        self.set_pattern(frame, pattern, moved * self.period)

    def set_pattern(self, frame: int, pattern, moved: float = 0.0) -> None:
        """A new pattern whose bin 0 the rotation moved by `moved` frames (0 for a slot blend). The filter re-anchors by
        that move, so the template's placement in time is held and only the shape is taken from the fold; where the
        move is a whole bin or more (the accent moved to another peak), by the shift within ALIGN_FRAMES of it that best
        lays the new template over the recent kick events (align)."""
        pk, heights = slot_bins(pattern)
        if self.whole_bins:
            bins = refine(pattern, pk)
            if self.rotated:
                # The rotation is circular on the pattern's whole bins, the music's cycle is P frames: a bin rotated past
                # the end sits nb frames before bin 0, not P. Which bins wrapped depends on the rotation, which the trace
                # doesn't give; the nearer side of bin 0 is exact for the accent's neighbours (|P - nb| <= 0.5 frame
                # elsewhere).
                n = len(pattern)
                bins = np.where(bins > n / 2.0, bins - n, bins)
        else:
            bins = pk.astype(float)
        u = bins / self.period if self.period > 0 else np.zeros(0)
        lam = self.slot_lam(frame, u, heights)
        if self.on and self.reanchor:
            fit = self.align and not self.fresh and (self.align_always or self.accent_moved(bins, moved))
            d = align(self.recent, u, lam, self.period, moved, self.v_slot, self.lam0_now()) if fit else moved
            self.aligned += int(bool(fit) and len(self.recent) > 0 and len(u) > 0)
            self._move(frame, -d / self.period)
            self.recent = [x - d / self.period for x in self.recent]
        self.fresh = False
        self.pattern = np.asarray(pattern, float)
        self.bins, self.heights, self.lam = np.asarray(bins, float), heights, lam
        self.lam_at = self.lam_source.index(frame) if self.lam_source is not None else -1

    def accent_moved(self, bins: np.ndarray, moved: float) -> bool:
        """Did the rotation move the accent to another peak (A7: the fold's new peak became the larger)? The new
        template's accent slot (its slot nearest bin 0), re-anchored by the rotation's move, lands ALIGN_MIN_MOVE or
        more from the old template's (wrapped to half a period). The same peak lands within the slots' sub-bin
        refinement: the whole-bin rotation and the grid's slide are in `moved`. Peaks are local maxima, two bins or more
        apart. With no old template or no new slot: no."""
        if not len(self.bins) or not len(bins):
            return False
        per = self.period

        def near0(b):
            w = b - np.floor(b / per + 0.5) * per
            return float(w[np.argmin(np.abs(w))])
        d = moved + near0(np.asarray(bins, float)) - near0(self.bins)
        d -= math.floor(d / per + 0.5) * per
        return abs(d) >= ALIGN_MIN_MOVE

    @property
    def sd_ms(self) -> float:
        return math.sqrt(self.V) / FPS * 1000.0


# --- size (plan 4.17, derived; L6 measures it, only at a port) ------------------------------------------------------

# The state a chip port would hold, as C types: the template is read from the tracker's plpPattern_ when needed.
# lam_i is read from S3's counts (the chip's section memory) when needed; lambda_0's evidence is two floats.
STATE = (("phi", "float", 1), ("V", "float", 1), ("anchor (frames since a clock base, Q8)", "int32_t", 1),
         ("period in force (a copy)", "float", 1), ("lambda_0's background events and exposure", "float", 2),
         ("recent event phases, Q15", "int16_t", N_RECENT), ("on, skip, fresh, recent count", "uint8_t", 4))
# A cached template instead: each slot's bin and height (Q8), and the count.
TEMPLATE_CACHE = (("slot bins", "uint16_t", MAX_SLOTS), ("slot heights, Q8", "uint8_t", MAX_SLOTS),
                  ("slot count", "uint8_t", 1))
C_SIZE = {"float": 4, "int32_t": 4, "int16_t": 2, "uint16_t": 2, "uint8_t": 1}


def struct_bytes(fields) -> int:
    """sizeof() of a C struct holding `fields` in order on a 32-bit target (natural alignment, padded to 4)."""
    off = 0
    for _, t, n in fields:
        a = C_SIZE[t]
        off = (off + a - 1) // a * a + a * n
    return (off + 3) // 4 * 4


# --- the phase trace and a whole run ---------------------------------------------------------------------------------


def read_phase_trace(path: Path) -> list[tuple]:
    """--phase-trace lines in order: ("F", frame, phase, periodF, kicks), ("D", frame, target, periodF, jump),
    ("A", frame, bin0, rotated, pattern), ("S", frame, pattern)."""
    out = []
    for line in Path(path).read_text().splitlines():
        v = line.split(",")
        k, f = v[0], int(v[1])
        if k == "F":
            out.append(("F", f, float(v[2]), float(v[3]), int(v[4])))
        elif k == "D":
            out.append(("D", f, float(v[2]), float(v[3]), float(v[4]) != 0.0))
        elif k == "A":
            n = int(v[4])
            out.append(("A", f, float(v[2]), float(v[3]) != 0.0, np.array(v[5:5 + n], float)))
        elif k == "S":
            n = int(v[2])
            out.append(("S", f, np.array(v[3:3 + n], float)))
        else:
            raise ValueError(f"unknown phase-trace line: {line[:40]}")
    return out


@dataclass
class Result:
    frames: np.ndarray        # every spectral frame
    phi: np.ndarray           # the shadow phase at each frame's end (nan before the first decision)
    var: np.ndarray           # its V, frames^2 (nan before)
    today: np.ndarray         # today's phase at each frame's end
    period: np.ndarray        # the period in force
    events: np.ndarray        # frames holding a kick event
    reports: list             # the shadow's cycles (Report)
    event_res: np.ndarray     # (frame, shadow, today): each kick event's distance from the nearest slot, frames
    lam0: np.ndarray = field(default_factory=lambda: np.zeros(0))   # lambda_0 in force at each frame's end (per frame)
    aligned: int = 0          # patterns laid over the kick events (the accent moved to another peak)


def kick_frames(trace: list[tuple]) -> set[int]:
    """The frames whose F line steps the kick-event count: RhythmSignals' un-biased kick events (plan 4.4)."""
    out, prev = set(), 0
    for r in trace:
        if r[0] == "F":
            if r[4] > prev:
                out.add(r[1])
            prev = r[4]
    return out


def run(trace: list[tuple], pf: PhaseFilter | None = None, events: set[int] | None = None) -> Result:
    """The filter over a whole phase trace, causally, in the order the tracker did things: each frame's prior and
    observation (its kick event happened before the tracker's phase advance), then that frame's decision and analysis,
    then its end (F); slot checks after. `events`: the kick-event frames (default: the trace's own)."""
    pf = pf or PhaseFilter()
    ev = kick_frames(trace) if events is None else events
    fr, phi, var, today, per, l0 = [], [], [], [], [], []
    last = None          # the last frame stepped

    res_ev = []          # (frame, the shadow's residual, today's) at each kick event, against the pattern's nearest slot
    today_prev = [math.nan, 0.0]   # today's phase and period at the last frame's end

    def step(f: int) -> None:
        nonlocal last
        if last is None or f > last:
            e = 1 if last is None else f - last
            if f in ev and pf.on and len(pf.u):
                ph = pf.phi + e / pf.period
                tp = today_prev[0] + e / today_prev[1] if today_prev[1] > 0 else math.nan
                res_ev.append((f, nearest_slot(ph - math.floor(ph), pf.u, pf.period),
                               nearest_slot(tp - math.floor(tp), pf.u, pf.period) if np.isfinite(tp) else math.nan))
            pf.frame(f, e, f in ev)
            last = f

    for r in trace:
        k, f = r[0], r[1]
        if k == "D":
            step(f)
            pf.decision(f, r[2], r[3], r[4])
        elif k == "A":
            step(f)
            pf.analysis(f, r[2], r[4], r[3])
        elif k == "S":
            pf.set_pattern(f, r[2])
        elif k == "F":
            step(f)
            fr.append(f)
            phi.append(pf.phi if pf.on else math.nan)
            var.append(pf.V if pf.on else math.nan)
            today.append(r[2])
            per.append(r[3])
            l0.append(pf.lam0_now() if pf.on else math.nan)
            today_prev[:] = [r[2], r[3]]
    return Result(np.asarray(fr, int), np.asarray(phi), np.asarray(var), np.asarray(today), np.asarray(per),
                  np.asarray(sorted(ev), int), pf.reports, np.asarray(res_ev, float).reshape(-1, 3), np.asarray(l0),
                  pf.aligned)


def phase_diff_ms(res: Result) -> np.ndarray:
    """pfDiffMs: the shadow phase less today's, wrapped to half a cycle, in ms at the period in force."""
    d = res.phi - res.today
    d -= np.floor(d + 0.5)
    return d * res.period / FPS * 1000.0


def nearest_slot(phase: float, u: np.ndarray, period: float) -> float:
    """The signed distance (frames) from the template's nearest slot to the given phase: positive, the phase is past it
    (an event there came late against that slot)."""
    if not len(u) or not np.isfinite(phase):
        return math.nan
    d = (phase - u) * period
    d -= np.floor(d / period + 0.5) * period
    return float(d[np.argmin(np.abs(d))])


def residuals(res: Result, phase: np.ndarray) -> np.ndarray:
    """At each kick event: where the given phase put it, frames from the nearest slot-0 crossing (phase wrapped to
    [-0.5, 0.5) of the period, before the event's update: the phase at the frame before). Positive: the event came late."""
    idx = {f: i for i, f in enumerate(res.frames)}
    out = []
    for e in res.events:
        i = idx.get(e)
        if i is None or i == 0 or not np.isfinite(phase[i - 1]):
            out.append((e, math.nan))
            continue
        p = phase[i - 1] + 1.0 / res.period[i - 1]
        p -= math.floor(p + 0.5)
        out.append((e, p * res.period[i - 1]))
    return np.asarray(out, float).reshape(-1, 2)
