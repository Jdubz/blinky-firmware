"""Kick repetition tracker, reference implementation (docs/COUPLED_RHYTHM_PLAN_2026_12.md, S3).

The locked cycle is cut into bins of BIN_S seconds. Each bin keeps leaky Beta counts of hits and misses,
updated once per cycle with lambda = 0.5 ** (cycle_s / t_half_s), so the memory is the same number of
seconds whatever period multiple is locked. Before each update the cycle is scored:

    repPred = 1 - IC / IC0

IC is the information content (bits) of this cycle's hits and gaps under the counts; IC0 is the same
under a model that knows only the overall hit rate. 1 = every hit and gap predicted, 0 = no better than
the rate, < 0 = the pattern changed. A hit in bin b is scored against max(p[b-1], p[b], p[b+1]) (a
+-1 bin tolerance), and a gap is scored only where no hit lies within one bin. Unlike Large & Jones'
focus, a missing expected hit counts against the prediction.

No hits for FREEZE_S seconds freezes the counts (a breakdown, not a run of misses). Longer than FREEZE_MAX_S
is taken as a new track: the counts reset (IDyOM empties its short-term model per piece; a stream has no
pieces). A sustained drop of repPred below its own slow average while hits are present is a novelty event:
the counts are scaled by NOVELTY_KEEP (a partial reset). Counts above COUNT_CEIL halve (p unchanged), so
"build up" memory (t_half_s None or long, the section-memory design after phase 0) never overflows the
firmware's uint16 Q8 storage. A change of cycle length remaps the counts within a period family (x2, x4
either way) and resets them across families (remap()).

Before learning, a hit one bin off a bin that already expects it moves there (snap()): the scoring's +-1-bin
tolerance applied to learning.

Phase 0 runs it on the owner's labelled kicks and snares; phase 2 on un-biased kick-band events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BIN_S = 0.032          # 2 spectral frames
PRIOR = 0.5            # Jeffreys prior on each bin's hit rate
FREEZE_S = 2.0         # no hits this long: freeze the counts
FREEZE_MAX_S = 30.0    # ... longer than this: a new track, reset
COUNT_CEIL = 200.0     # a bin's alpha + beta above this halves both
NOVELTY_EMA_S = 8.0    # repPred's slow average
NOVELTY_MARGIN = 0.3   # repPred this far below it ...
NOVELTY_CYCLES = 2     # ... for this many consecutive scored cycles
NOVELTY_KEEP = 0.25    # counts kept on a novelty event


def n_bins(cycle_s: float) -> int:
    """Bins of about BIN_S over the cycle, a multiple of 4, so a remap within a period family (x2, x4 either
    way) is an exact multiple or divisor of the old count."""
    return 4 * max(1, math.ceil(cycle_s / (4 * BIN_S)))


def cycle_hits(times: np.ndarray, start: float, cycle_s: float, nb: int) -> np.ndarray:
    """Hits in the cycle, each credited to its nearest bin, as a bool mask. The cycle collects from half a bin before
    its start to half a bin before its end: a kick just before the next start is the next cycle's bin 0, not this
    cycle's (a circular round put it here, one cycle early, and the next cycle saw a miss)."""
    half = cycle_s / nb / 2
    t = np.asarray(times, float)
    t = t[(t >= start - half) & (t < start + cycle_s - half)]
    m = np.zeros(nb, bool)
    if len(t):
        m[np.clip(np.round((t - start) / cycle_s * nb).astype(int), 0, nb - 1)] = True
    return m


def score(alpha: np.ndarray, beta: np.ndarray, hits: np.ndarray, tol: int = 1) -> tuple[float, float, float]:
    """(repPred, IC, IC0) of one cycle's hit mask under the counts. repPred is nan when IC0 is 0. tol: the +-bins a
    hit may sit from the bin that expects it (1, S3's 32 ms bins; 0 for coarse bins such as 16th slots)."""
    if tol not in (0, 1):
        raise ValueError(f"tol must be 0 or 1, not {tol}")
    p = (alpha + PRIOR) / (alpha + beta + 2 * PRIOR)
    r = (alpha.sum() + PRIOR) / (alpha.sum() + beta.sum() + 2 * PRIOR)
    q = np.maximum(np.maximum(np.roll(p, 1), p), np.roll(p, -1)) if tol else p
    covered = (hits | np.roll(hits, 1) | np.roll(hits, -1)) if tol else hits
    gap = ~covered
    ic = float(-np.log2(q[hits]).sum() - np.log2(1.0 - p[gap]).sum())
    ic0 = float(-np.log2(r) * hits.sum() - np.log2(1.0 - r) * gap.sum())
    return (1.0 - ic / ic0 if ic0 > 0 else float("nan")), ic, ic0


def snap(hits: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Hits jittered by one bin go to the bin that already expects them. Kick events sit on 16 ms frame times while
    cycle starts are fractional, so a kick near a bin edge alternates between two neighbours and each would learn
    ~50% (synthetic A1 after plan 4g). A hit in bin b moves to b-1 or b+1 when that neighbour isn't hit, expects a
    hit (p > 0.5) and expects it more than b. The same +-1-bin tolerance the scoring uses; a pattern that moves two
    or more bins still migrates."""
    out = hits.copy()
    nb = len(hits)
    for b in np.flatnonzero(hits):
        best, pb = b, p[b]
        for nbr in ((b - 1) % nb, (b + 1) % nb):
            if not hits[nbr] and not out[nbr] and p[nbr] > 0.5 and p[nbr] > pb:
                best, pb = nbr, p[nbr]
        if best != b:
            out[b], out[best] = False, True
    return out


@dataclass
class Repetition:
    """One tracker over a fixed cycle (cycle_s, nb bins). t_half_s None = no forgetting. tol: score()'s bin
    tolerance; with 0 there is no snap() either (the snare 16th-slot table, SNARE_DETECTION_RESEARCH stage A)."""

    nb: int
    cycle_s: float
    t_half_s: float | None
    tol: int = 1
    alpha: np.ndarray = field(init=False)
    beta: np.ndarray = field(init=False)
    quiet_s: float = 0.0        # time since the last hit
    frozen_s: float = 0.0       # time spent frozen in this quiet stretch
    ema: float = float("nan")   # repPred's slow average
    below: int = 0              # consecutive scored cycles below ema - margin
    cycles_scored: int = 0

    def __post_init__(self) -> None:
        self.alpha = np.zeros(self.nb)
        self.beta = np.zeros(self.nb)

    @property
    def lam(self) -> float:
        return 1.0 if self.t_half_s is None else 0.5 ** (self.cycle_s / self.t_half_s)

    def step(self, hits: np.ndarray) -> dict:
        """Score this cycle, then update. Returns {"rep": repPred or nan, "scored", "frozen", "novelty", "n"}."""
        out = {"rep": float("nan"), "scored": False, "frozen": False, "novelty": False, "reset": False,
               "n": float((self.alpha + self.beta).mean())}
        quiet = self.silence(bool(hits.any()), self.cycle_s)
        if quiet:
            out["frozen"], out["reset"] = True, quiet == "reset"
            return out
        if self.alpha.sum() + self.beta.sum() > 0 and hits.any():
            rep, _, _ = score(self.alpha, self.beta, hits, self.tol)
            if not math.isnan(rep):
                out["rep"], out["scored"] = rep, True
                self.cycles_scored += 1
                if math.isnan(self.ema):
                    self.ema = rep
                else:
                    if rep < self.ema - NOVELTY_MARGIN:
                        self.below += 1
                    else:
                        self.below = 0
                    a = 1.0 - math.exp(-self.cycle_s / NOVELTY_EMA_S)
                    self.ema += a * (rep - self.ema)
                if self.below >= NOVELTY_CYCLES:
                    out["novelty"] = True
                    self.below = 0
                    self.alpha *= NOVELTY_KEEP
                    self.beta *= NOVELTY_KEEP
        if self.tol:
            hits = snap(hits, self.p())
        lam = self.lam
        self.alpha = lam * self.alpha + hits
        self.beta = lam * self.beta + ~hits
        over = (self.alpha + self.beta) > COUNT_CEIL
        self.alpha[over] *= 0.5
        self.beta[over] *= 0.5
        return out

    def silence(self, any_hit: bool, cycle_s: float) -> str:
        """The silence clock, one cycle of cycle_s: no hits for FREEZE_S freezes the counts, FREEZE_MAX_S more resets
        them. step() runs it on every cycle it scores; a caller that skips a cycle (S3 off the lock, plan 4.7) runs it
        alone, with that cycle's own hits, so a long silence resets whatever the lock does. Returns "" (not frozen),
        "frozen" or "reset"."""
        if any_hit:
            self.quiet_s = 0.0
            self.frozen_s = 0.0
        else:
            self.quiet_s += cycle_s
        if self.quiet_s < FREEZE_S:
            return ""
        self.frozen_s += cycle_s
        if self.frozen_s >= FREEZE_MAX_S:
            self.reset()
            return "reset"
        return "frozen"

    def reset(self) -> None:
        self.alpha = np.zeros(self.nb)
        self.beta = np.zeros(self.nb)
        self.ema, self.below = float("nan"), 0

    def p(self) -> np.ndarray:
        return (self.alpha + PRIOR) / (self.alpha + self.beta + 2 * PRIOR)

    def remap(self, cycle_s: float, family_tol: float = 0.04) -> str:
        """The locked cycle changed to cycle_s. Within a family (x2 or x4 longer or shorter) the counts follow
        the pattern exactly, keeping the evidence per second: a longer cycle has m times the bins and tiles the
        old counts divided by m; a shorter one has 1/m the bins, each the sum of the old cycle's m matching bins. Across families the counts reset (and the bin
        count is set afresh). Returns "same", "remap" or "reset"."""
        old_nb, old_s = self.nb, self.cycle_s
        # within family_tol of k x the old cycle, cross-multiplied and inclusive, as rhythm_ref.within (plan 4.5)
        m = next((k for k in (1.0, 2.0, 4.0, 0.5, 0.25) if abs(cycle_s - k * old_s) <= family_tol * k * old_s), None)
        self.cycle_s = cycle_s
        if m == 1.0:
            return "same"
        if m is None or (m < 1.0 and old_nb % int(round(1 / m))):
            self.nb = n_bins(cycle_s)
            self.reset()
            return "reset"
        if m > 1.0:
            k = int(round(m))
            self.nb = old_nb * k
            # Each new position was observed once per k old cycles: same p, 1/k of the evidence.
            self.alpha, self.beta = np.tile(self.alpha, k) / k, np.tile(self.beta, k) / k
        else:
            k = int(round(1 / m))
            self.nb = old_nb // k
            # Each new position was observed k times per old cycle: the counts add (p averages by weight).
            self.alpha = self.alpha.reshape(k, self.nb).sum(axis=0)
            self.beta = self.beta.reshape(k, self.nb).sum(axis=0)
        return "remap"
