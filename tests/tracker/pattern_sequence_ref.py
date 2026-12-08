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

Storage, a separate rounding step (exact against the chip, 2026-12-07): the chip keeps Q8 counts, alpha per bin and one
n per pattern, and divides them as integers. q8() (cycle_choice_ref's) floors after each division here: the ceiling's
halving and the remap's tiling and summed halvings of alpha and n, each pattern's beta then n - alpha; a table row's
halving. Increments are whole cycles, so counts stay on the Q8 grid and every count equals the chip's. Probabilities
are float64 here and float32 on the chip.
"""

from __future__ import annotations

import math

import numpy as np

import ceiling_study as CS
import repetition as REP
from cycle_choice_ref import q8

HORIZONS = (1, 2, 4)
CHOICE_TIE = 1e-3     # PatternSequence::CHOICE_TIE: a tie within float rounding of identical predictions goes to 1x


class _S3Clock:
    """BarSequence.learn runs its own silence clock first. On the chip S3's clock decides (it is the same rule,
    Repetition.silence, run on every cycle including those off the lock), so the caller decides and learn() is only
    called on a cycle that isn't frozen."""

    def silence(self, any_hit: bool, cycle_s: float) -> str:
        return ""


def _within(x: np.ndarray, fill) -> tuple[np.ndarray, np.ndarray]:
    """x shifted by one bin to the right and to the left, inside the cycle (the ends padded with fill)."""
    return np.r_[fill, x[:-1]], np.r_[x[1:], fill]


def mixture_rep(p: np.ndarray, r: float, hits: np.ndarray) -> float:
    """repPred of a cycle's hits under per-bin probabilities p, against the base rate r: 1 - IC / IC0 with
    repetition.score's definition (a hit scored at the max of p over its bin and the two beside it, a gap only where
    no hit lies within one bin), the tolerance inside the cycle (2026-12-07: its first and last bins are a cycle apart,
    and the table's patterns follow one another). nan when IC0 is 0."""
    pl, pr = _within(p, 0.0)
    q = np.maximum(np.maximum(pl, p), pr)
    hl, hr = _within(hits, False)
    covered = hits | hl | hr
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

    def remap(self, cycle_s: float, nb_new: int | None = None) -> None:
        """S3 remapped within the family to cycle_s: each stored pattern follows (Repetition.remap, then S3's remap
        ceiling); the table and the chain restart. nb_new: S3's bin count after its remap (S3 decides the factor, from
        the lock when it follows one: Repetition.remap); None: the factor from the two cycle lengths."""
        if nb_new is None:
            t = REP.Repetition(self.bs.nb, self.bs.bar_s, None)
            how = t.remap(cycle_s)
            assert how == "remap", how
            nb_new = t.nb
        for j in range(self.stored):
            a, b = self.bs.alpha[j], self.bs.beta[j]
            n = float(a[0] + b[0])                 # alpha + beta: the same in every bin
            if nb_new > self.bs.nb:                # longer: tile, alpha / k and n / k each floored (the chip's ints)
                k = nb_new // self.bs.nb
                a, n = q8(np.tile(a, k) / k), float(q8(n / k))
            else:                                  # shorter: sum k slices, n x k, halved while over the ceiling
                k = self.bs.nb // nb_new
                a, n = a.reshape(k, nb_new).sum(axis=0), n * k
                h = 0
                while n > REP.COUNT_CEIL:
                    n = float(q8(n / 2))
                    h += 1
                a = q8(a / 2 ** h)
            self.bs.alpha[j], self.bs.beta[j] = a, n - a
        self.bs.nb, self.bs.bar_s = nb_new, cycle_s
        self.bs.table = np.zeros_like(self.bs.table)
        self.bs.prev = None
        self.bs.buf = []                           # the held outliers were cycles of the old length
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

    def learn(self, hits: np.ndarray, keep: np.ndarray | None = None) -> int:
        """Learn one cycle (keep: the kick gate's verdicts); the stored pattern it joined, -1 for an outlier with no
        stored pattern to join (not learned)."""
        prev = self.bs.prev
        j = self.bs.learn(hits, keep)
        if j is None:
            return -1
        a, b = self.bs.alpha[j], self.bs.beta[j]
        n = float(a[0] + b[0])
        if n > REP.COUNT_CEIL:                     # alpha and n halve, each floored; beta = n - alpha
            a, n = q8(a / 2), float(q8(n / 2))
            self.bs.alpha[j], self.bs.beta[j] = a, n - a
        if prev is not None and self.bs.prev == j and self.bs.table[prev].sum() > REP.COUNT_CEIL:
            self.bs.table[prev] = q8(self.bs.table[prev] / 2)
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

    def step(self, hits: np.ndarray, conf: np.ndarray | None = None, nh: int | None = None) -> dict:
        """conf: the kick evidence's confirmation per bin (None: every event confirmed); S3 learns through the kick gate
        and the table learns the gate's verdicts (plan 4.25). nh: the bins heard before the next start (None: all); S3
        learns those, and the table, whose patterns count whole cycles, neither scores nor learns a truncated cycle and
        breaks its chain (2026-12-08)."""
        hits = np.asarray(hits, bool)
        r = base_rate(self.rep)   # the counts S3 scores this cycle with (before its novelty x0.25 and learning)
        o = self.rep.step(hits, conf, nh)
        whole = nh is None or nh >= len(hits) or not REP.HEARD_ONLY
        out = {"rep": o["rep"], "ps": float("nan"), "frozen": o["frozen"], "reset": o["reset"], "j": None}
        if o["reset"]:
            self.table.reset()
        if o["frozen"]:
            out.update(choice=self.table.choice, stored=self.table.stored)
            return out
        if o["scored"] and whole:
            out["ps"] = self.table.score(o["score_hits"], r)   # the kept hits S3 was scored on
        self.table.choose(o["rep"], out["ps"], o["novelty"])
        if not whole:
            self.table.break_chain()
            out.update(choice=self.table.choice, stored=self.table.stored)
            return out
        out["j"] = self.table.learn(hits, o["keep"] if conf is not None else None)
        out.update(choice=self.table.choice, stored=self.table.stored)
        return out

    def predict(self, h: int = 1) -> np.ndarray | None:
        return self.table.predict(h)

    def remap(self, cycle_s: float) -> str:
        how = self.rep.remap(cycle_s)
        if how == "remap":
            self.table.remap(cycle_s, self.rep.nb)
        elif how == "reset":
            self.table.reset(self.rep.nb, cycle_s)
        return how
