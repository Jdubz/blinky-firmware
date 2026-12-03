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

No hits for FREEZE_S seconds freezes the counts (a breakdown, not a run of misses), for at most
FREEZE_MAX_S. A sustained drop of repPred below its own slow average while hits are present is a
novelty event: the counts are scaled by NOVELTY_KEEP (a partial reset).

Phase 0 runs it on the owner's labelled kicks and snares; phase 2 on un-biased kick-band events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BIN_S = 0.032          # 2 spectral frames
PRIOR = 0.5            # Jeffreys prior on each bin's hit rate
FREEZE_S = 2.0         # no hits this long: freeze the counts
FREEZE_MAX_S = 30.0    # ... for at most this long, then decay resumes
NOVELTY_EMA_S = 8.0    # repPred's slow average
NOVELTY_MARGIN = 0.3   # repPred this far below it ...
NOVELTY_CYCLES = 2     # ... for this many consecutive scored cycles
NOVELTY_KEEP = 0.25    # counts kept on a novelty event


def n_bins(cycle_s: float) -> int:
    return max(1, math.ceil(cycle_s / BIN_S))


def cycle_hits(times: np.ndarray, start: float, cycle_s: float, nb: int) -> np.ndarray:
    """Hits in [start, start + cycle_s), each credited to its nearest bin (circular), as a bool mask."""
    t = np.asarray(times, float)
    t = t[(t >= start) & (t < start + cycle_s)]
    m = np.zeros(nb, bool)
    if len(t):
        m[np.round((t - start) / cycle_s * nb).astype(int) % nb] = True
    return m


def score(alpha: np.ndarray, beta: np.ndarray, hits: np.ndarray) -> tuple[float, float, float]:
    """(repPred, IC, IC0) of one cycle's hit mask under the counts. repPred is nan when IC0 is 0."""
    p = (alpha + PRIOR) / (alpha + beta + 2 * PRIOR)
    r = (alpha.sum() + PRIOR) / (alpha.sum() + beta.sum() + 2 * PRIOR)
    q = np.maximum(np.maximum(np.roll(p, 1), p), np.roll(p, -1))
    covered = hits | np.roll(hits, 1) | np.roll(hits, -1)
    gap = ~covered
    ic = float(-np.log2(q[hits]).sum() - np.log2(1.0 - p[gap]).sum())
    ic0 = float(-np.log2(r) * hits.sum() - np.log2(1.0 - r) * gap.sum())
    return (1.0 - ic / ic0 if ic0 > 0 else float("nan")), ic, ic0


@dataclass
class Repetition:
    """One tracker over a fixed cycle (cycle_s, nb bins). t_half_s None = no forgetting."""

    nb: int
    cycle_s: float
    t_half_s: float | None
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
        out = {"rep": float("nan"), "scored": False, "frozen": False, "novelty": False,
               "n": float((self.alpha + self.beta).mean())}
        if hits.any():
            self.quiet_s = 0.0
            self.frozen_s = 0.0
        else:
            self.quiet_s += self.cycle_s
        if self.quiet_s >= FREEZE_S and self.frozen_s < FREEZE_MAX_S:
            self.frozen_s += self.cycle_s
            out["frozen"] = True
            return out
        if self.alpha.sum() + self.beta.sum() > 0 and hits.any():
            rep, _, _ = score(self.alpha, self.beta, hits)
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
        lam = self.lam
        self.alpha = lam * self.alpha + hits
        self.beta = lam * self.beta + ~hits
        return out
