"""Reference for the chip's pattern-sequence table, the two-cycle memory's form (b) (docs/COUPLED_RHYTHM_PLAN_2026_12.md
4.18; blinky-things/audio/PatternSequence.h), for L1 and L3.

Not a mirror of the C++. Its core is M1's PS, ceiling_study.BarSequence, written and tested before the port (#279,
#281): the online clustering into at most 4 stored patterns, S3's snap, the count table and the mixture prediction
are BarSequence's own code, unchanged. What M1's labels-only PS has no need of, and the chip does, is added here
from the plan's rules, with S3's reference code (repetition.py) wherever S3 already defines it:

  the count ceiling   repetition.COUNT_CEIL on a stored pattern's alpha + beta (both halve) and on a table row
  remap               repetition.Repetition.remap on each stored pattern's counts (exact within the family), then
                      S3's remap ceiling; the table and the chain restart
  reset               a fresh BarSequence whenever S3's counts reset (cross-family, the 30 s silence, (re)activation)
  freeze              a cycle S3 freezes isn't learned and the chain is kept (BarSequence.learn's own rule, here
                      decided by S3's clock, which the chip shares)
  off the lock        a cycle S3 skips breaks the chain
  the score           repPred of the cycle under the h = 1 mixture: S3's information content (repetition.score's
                      definition, +-1-bin tolerance, missed expected hits counted) against S3's base-rate IC0
  the choice          per section (since S3's last reset, remap or novelty event): the table when its repPred summed
                      over the cycles both scored is above S3's (by more than CHOICE_TIE, float rounding), else 1x
                      (ties to 1x)
  horizons            the table's row stepped through the table: w_h = w_1 T^(h-1)

Everything is float64. The chip keeps Q8 counts (exact while every count is a multiple of 1/256) and float32.
"""

from __future__ import annotations

import math

import numpy as np

import ceiling_study as CS
import repetition as REP

HORIZONS = (1, 2, 4)
CHOICE_TIE = 1e-3     # PatternSequence::CHOICE_TIE: a tie within float rounding of identical predictions goes to 1x


class _S3Clock:
    """BarSequence.learn runs its own silence clock first. On the chip S3's clock decides (it is the same rule,
    Repetition.silence, run on every cycle including those off the lock), so the caller decides and learn() is only
    called on a cycle that isn't frozen."""

    def silence(self, any_hit: bool, cycle_s: float) -> str:
        return ""


def mixture_rep(p: np.ndarray, r: float, hits: np.ndarray) -> float:
    """repPred of a cycle's hits under per-bin probabilities p, against the base rate r: 1 - IC / IC0 with
    repetition.score's definition (a hit scored at the max of p over its bin and the two beside it, a gap only where
    no hit lies within one bin). nan when IC0 is 0."""
    q = np.maximum(np.maximum(np.roll(p, 1), p), np.roll(p, -1))
    covered = hits | np.roll(hits, 1) | np.roll(hits, -1)
    gap = ~covered
    ic = float(-np.log2(q[hits]).sum() - np.log2(1.0 - p[gap]).sum())
    ic0 = float(-math.log2(r) * hits.sum() - math.log2(1.0 - r) * gap.sum())
    return 1.0 - ic / ic0 if ic0 > 0 else float("nan")


class TableRef:
    """The table over one S3 cycle length: BarSequence plus the rules above."""

    def __init__(self, nb: int, cycle_s: float):
        self.bs = CS.BarSequence(nb, cycle_s)
        self.bs.clock = _S3Clock()
        self.sum1 = self.sum_ps = 0.0
        self.choice = 1

    # --- state ---
    @property
    def stored(self) -> int:
        return len(self.bs.alpha)

    @property
    def last(self) -> int:
        return -1 if self.bs.prev is None else int(self.bs.prev)

    def reset(self, nb: int | None = None, cycle_s: float | None = None) -> None:
        nb = self.bs.nb if nb is None else nb
        cycle_s = self.bs.bar_s if cycle_s is None else cycle_s
        self.bs = CS.BarSequence(nb, cycle_s)
        self.bs.clock = _S3Clock()
        self.new_section()

    def new_section(self) -> None:
        self.sum1 = self.sum_ps = 0.0
        self.choice = 1

    def break_chain(self) -> None:
        self.bs.prev = None

    def remap(self, cycle_s: float) -> None:
        """S3 remapped within the family to cycle_s: each stored pattern follows (Repetition.remap, then S3's remap
        ceiling); the table and the chain restart."""
        nb_new = None
        for j in range(self.stored):
            t = REP.Repetition(self.bs.nb, self.bs.bar_s, None)
            t.alpha, t.beta = self.bs.alpha[j].copy(), self.bs.beta[j].copy()
            how = t.remap(cycle_s)
            assert how == "remap", how
            a, b = t.alpha, t.beta
            while np.any(a + b > REP.COUNT_CEIL):
                over = a + b > REP.COUNT_CEIL
                a, b = np.where(over, a * 0.5, a), np.where(over, b * 0.5, b)
            self.bs.alpha[j], self.bs.beta[j] = a, b
            nb_new = t.nb
        if nb_new is None:
            t = REP.Repetition(self.bs.nb, self.bs.bar_s, None)
            t.remap(cycle_s)
            nb_new = t.nb
        self.bs.nb, self.bs.bar_s = nb_new, cycle_s
        self.bs.table = np.zeros_like(self.bs.table)
        self.bs.prev = None
        self.new_section()

    # --- prediction ---
    def transition(self) -> np.ndarray:
        """The K x K row-stochastic table over the stored patterns (each row BarSequence.next_probs's form)."""
        K = self.stored
        t = self.bs.table[:K, :K]
        return (t + CS.PS_PRIOR) / (t.sum(axis=1, keepdims=True) + CS.PS_PRIOR * K)

    def weights(self, h: int = 1) -> np.ndarray | None:
        w = self.bs.next_probs()
        if w is None:
            return None
        if h > 1:
            w = w @ np.linalg.matrix_power(self.transition(), h - 1)
        return w

    def predict(self, h: int = 1) -> np.ndarray | None:
        if h == 1:
            return self.bs.predict()
        w = self.weights(h)
        return None if w is None else np.sum([wj * pj for wj, pj in zip(w, self.bs.protos())], axis=0)

    # --- one cycle ---
    def score(self, hits: np.ndarray, r: float) -> float:
        """The table's repPred of this cycle (nan with no prediction)."""
        p = self.bs.predict()
        return float("nan") if p is None else mixture_rep(p, r, hits)

    def choose(self, rep1: float, rep_ps: float, novelty: bool) -> None:
        if not math.isnan(rep1) and not math.isnan(rep_ps):
            self.sum1 += rep1
            self.sum_ps += rep_ps
        if novelty:
            self.new_section()
        self.choice = 2 if self.sum_ps > self.sum1 + CHOICE_TIE else 1

    def learn(self, hits: np.ndarray) -> int:
        prev = self.bs.prev
        j = self.bs.learn(hits)
        a, b = self.bs.alpha[j], self.bs.beta[j]
        over = a + b > REP.COUNT_CEIL
        if over.any():
            self.bs.alpha[j], self.bs.beta[j] = np.where(over, a * 0.5, a), np.where(over, b * 0.5, b)
        if prev is not None and self.bs.table[prev].sum() > REP.COUNT_CEIL:
            self.bs.table[prev] *= 0.5
        return j


def base_rate(rep: REP.Repetition) -> float:
    """S3's base rate r, as repetition.score computes it from the counts."""
    return float((rep.alpha.sum() + REP.PRIOR) / (rep.alpha.sum() + rep.beta.sum() + 2 * REP.PRIOR))


class FixedCycle:
    """S3 (repetition.Repetition, no forgetting) and the table on one fixed cycle, cycle after cycle: the L1 driver.
    step(hits) scores and learns one cycle as RhythmSignals::scoreCycle orders it and returns what the chip reports
    after it."""

    def __init__(self, nb: int, cycle_s: float):
        self.rep = REP.Repetition(nb, cycle_s, None)
        self.table = TableRef(nb, cycle_s)

    def step(self, hits: np.ndarray) -> dict:
        hits = np.asarray(hits, bool)
        r = base_rate(self.rep)   # the counts S3 scores this cycle with (before its novelty x0.25 and learning)
        o = self.rep.step(hits)
        out = {"rep": o["rep"], "ps": float("nan"), "frozen": o["frozen"], "reset": o["reset"], "j": None}
        if o["reset"]:
            self.table.reset()
        if o["frozen"]:
            out.update(choice=self.table.choice, stored=self.table.stored)
            return out
        if o["scored"]:
            out["ps"] = self.table.score(hits, r)
        self.table.choose(o["rep"], out["ps"], o["novelty"])
        out["j"] = self.table.learn(hits)
        out.update(choice=self.table.choice, stored=self.table.stored)
        return out

    def predict(self, h: int = 1) -> np.ndarray | None:
        return self.table.predict(h)

    def remap(self, cycle_s: float) -> str:
        how = self.rep.remap(cycle_s)
        if how == "remap":
            self.table.remap(cycle_s)
        elif how == "reset":
            self.table.reset(self.rep.nb, cycle_s)
        return how
