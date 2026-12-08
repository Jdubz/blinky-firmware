"""Reference for the cycle choice (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24, §7 item 9; the chip's
blinky-things/audio/CycleChoice.h), for L1 and L3.

Written from the plan's section, not from the C++: float64 numpy, counts in whole cycles (the chip keeps Q8), S3's
own reference code where S3 already defines a rule (repetition.snap, repetition.PRIOR, repetition.COUNT_CEIL), and a
maximum matching by augmenting paths where the chip scans greedily. What it implements:

  candidates   x4, x2, x3 of S3's cycle (nb0 bins) when S3's counts (re)form, allocated in that order from POOL bins
               while they fit; circular bars of Beta counts (Jeffreys prior); lengths fixed until S3's next reset; a
               candidate no longer than S3's current cycle is dormant (not learned, not scored, not choosable)
  phase        a pointer per candidate: the bar bin where the next S3 cycle starts; every cycle S3 sees while active
               advances it by the time from its start to the next cycle's start in S3's bins, rounded (S3's bins for
               contiguous cycles): the bar is anchored at a held wrap and follows time
  reading      predicted hits: circular local maxima (>= left, > right) with p >= 0.4 among bins learned at least once
  scoring      before learning, each predictor's prediction of the cycle against its kept hits (the kick gate's
               verdicts; every hit without them; fixed 2026-12-07, the dropped hits were scored before): maximum
               one-to-one matching within +-1 bin, not circular; M += m, D += kept hits + predictions, both decayed
               by exp(-T / 16 s); F = 2M / D
  the choice   one lead time per predictor other than the incumbent (fixed 2026-12-07; one timer that restarted when
               the best challenger changed, before): it grows by T while its F (undefined as 0) leads the
               incumbent's by more than 0.05 and restarts at 0 otherwise; the first to reach 4.5 s becomes the
               incumbent (several at once: the highest F, ties to the shorter cycle) and every lead restarts; a
               dormant incumbent hands back to 1x
  sections     S3's novelty: counts x0.25 and a new section (1x, sums zeroed); S3's reset: re-form
  learning     at the pointer, S3's snap (repetition.snap) inside the cycle's segment only, then the counts and S3's
               ceiling (alpha + beta over 200 halves both)

Storage, a separate rounding step: the chip keeps every count in Q8 (whole 1/256ths, uint16), so a division
truncates. q8() applies that after each division here (the novelty quarter, the ceiling's halving), and nowhere else:
increments are whole cycles, so counts stay on the Q8 grid and the reference equals the chip exactly. On whole-count
inputs (every L1 known answer) it changes nothing.

Predictor index: 0 = S3's 1x, k = 1..3 = candidate slot k - 1 (x4, x2, x3).
"""

from __future__ import annotations

import math

import numpy as np

import repetition as REP

POOL = 216
MULTS = (4, 2, 3)            # allocation order
TAU_S = 16.0
MARGIN = 0.05
DWELL_S = 4.5
FPS = 62.5
PEAK_MIN = 0.4
HORIZONS = (1, 2, 4)
SCORE_KEPT = True            # scoring reads the kept hits (False: every hit, the mutant of before 2026-12-07)
SEPARATE_LEADS = True        # one lead per predictor (False: one timer for the best challenger, before 2026-12-07)
PEAK_HIT = True              # a predicted hit was learned as a hit (False: learned at all, before 2026-12-08)
ANCHORED = True              # mutant switch kept for the old rules: False rounds each step on its own (before 2026-12-07)
# The pointer's rule (plan 4.24): "carried" (since 2026-12-08: each cycle's time to the next start in its own period's bins,
# added to a carried remainder and rounded; no re-anchoring), "anchored" (2026-12-07: from an anchor re-set at every
# change of S3's stored cycle, converted with it; ANCHORED False: each step rounded on its own). The others are mutants.
POINTER = "carried"
PRECISION = 2e-4             # float32 (chip) vs float64 here: F and lead agree far closer than this (choose())


def q8(x):
    """The chip's Q8 storage after a division: down to whole 1/256ths (x * 256 is exact in float64)."""
    return np.floor(np.asarray(x, float) * 256.0) / 256.0


def prob(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + REP.PRIOR) / (a + b + 2 * REP.PRIOR)


def read(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Predicted hits of a circular pattern of counts: learned as a hit (a > 0), >= left, > right, p >= 0.4. PEAK_HIT
    False: learned at all (a + b > 0), the rule until 2026-12-08, which predicted a bin seen only as misses once a
    novelty quarter or a x4 remap took its b to 1/4 or less (p = 0.5 / (b + 1) >= 0.4)."""
    p = prob(np.asarray(a, float), np.asarray(b, float))
    learned = (np.asarray(a) > 0) if PEAK_HIT else (np.asarray(a) + np.asarray(b)) > 0
    return learned & (p >= np.roll(p, 1)) & (p > np.roll(p, -1)) & (p >= PEAK_MIN)


def max_matching(hits: np.ndarray, pred: np.ndarray) -> int:
    """Maximum one-to-one matching of hit bins and predicted bins at most one bin apart, not circular (Kuhn's
    augmenting paths)."""
    hs = [int(i) for i in np.flatnonzero(hits)]
    ps = [int(j) for j in np.flatnonzero(pred)]
    owner: dict[int, int] = {}

    def augment(h: int, seen: set) -> bool:
        for q in ps:
            if abs(q - h) <= 1 and q not in seen:
                seen.add(q)
                if q not in owner or augment(owner[q], seen):
                    owner[q] = h
                    return True
        return False

    return sum(augment(h, set()) for h in hs)


def segment_snap(hits: np.ndarray, p: np.ndarray) -> np.ndarray:
    """S3's snap (repetition.snap) inside one cycle's segment: padded with a bin that is never hit and never expects
    a hit on either side, so no hit moves out of the segment and the ends don't wrap onto each other."""
    h = np.r_[False, hits, False]
    q = np.r_[0.0, p, 0.0]
    return REP.snap(h, q)[1:-1]


class Q8Repetition(REP.Repetition):
    """S3's reference with the chip's Q8 storage as a separate rounding step: every division truncates to whole
    1/256ths (RhythmSignals keeps uint16 Q8 counts and divides them as integers). Repetition's own updates are
    unchanged; this floors after them. Exact: floor((x + c) / 2) = floor((floor(x) + c) / 2) for whole c, so flooring
    once after an update equals the chip's flooring at each division within it. RhythmSignals' remap to a shorter
    cycle also halves a summed bin while it is over the ceiling (Repetition doesn't); that is added here."""

    def step(self, hits, conf=None, nh=None):
        o = super().step(hits, conf, nh)
        self.alpha, self.beta = q8(self.alpha), q8(self.beta)
        return o

    def remap(self, cycle_s, family_tol=0.04, lock_s=None):
        old_nb = self.nb
        how = super().remap(cycle_s, family_tol, lock_s)
        a, b = q8(self.alpha), q8(self.beta)
        if how == "remap" and self.nb < old_nb:
            while True:
                over = a + b > REP.COUNT_CEIL
                if not over.any():
                    break
                a, b = np.where(over, q8(a * 0.5), a), np.where(over, q8(b * 0.5), b)
                self.c, self.n = np.where(over, self.c // 2, self.c), np.where(over, self.n // 2, self.n)   # the gate's
        self.alpha, self.beta = a, b
        return how


class Candidate:
    def __init__(self, mult: int, n: int):
        self.mult, self.n = mult, n
        self.a = np.zeros(n)
        self.b = np.zeros(n)
        self.ptr = 0

    def awake(self, nb: int) -> bool:
        return self.n > nb

    def seg(self, start: int, nb: int) -> np.ndarray:
        return (start + np.arange(nb)) % self.n

    def predict(self, nb: int, h: int = 1) -> np.ndarray:
        """Predicted hits of the cycle h ahead (nb bins): the bar's reading from pointer + (h - 1) nb."""
        return read(self.a, self.b)[self.seg(self.ptr + (h - 1) * nb, nb)]

    def learn(self, hits: np.ndarray, keep: np.ndarray | None = None) -> None:
        """keep: the kick gate's verdict per raw hit (plan 4.25; None: every hit). A dropped hit still takes part in
        the snap and is learned as a miss where it lands."""
        idx = self.seg(self.ptr, len(hits))
        hits = np.asarray(hits, bool)
        pc = prob(self.a, self.b)[idx]
        h = segment_snap(hits, pc)
        if keep is not None:
            hp = np.r_[False, hits, False]
            _, dest = REP.snap_dest_from(hp, np.r_[False, h, False], np.r_[0.0, pc, 0.0])
            k = np.zeros(len(hits), bool)
            for b in np.flatnonzero(hits):
                k[dest[b + 1] - 1] = bool(keep[b])
            h = h & k
        self.a[idx] += h
        self.b[idx] += ~h
        over = self.a + self.b > REP.COUNT_CEIL
        self.a[over] = q8(self.a[over] * 0.5)
        self.b[over] = q8(self.b[over] * 0.5)


class CycleChoiceRef:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.cands: list[Candidate | None] = [None] * len(MULTS)
        self.formed = False
        self.new_section()

    def new_section(self) -> None:
        self.M = [0.0] * (len(MULTS) + 1)
        self.D = [0.0] * (len(MULTS) + 1)
        self.chosen = 0
        self.leads = [0.0] * (len(MULTS) + 1)
        self.close = False
        self.alternatives: dict = {}

    @property
    def challenger(self) -> int:
        """The predictor with the longest running lead (ties to the lower index; -1 while none leads): the dump's column."""
        best = -1
        for k, x in enumerate(self.leads):
            if x > 0 and (best < 0 or x > self.leads[best]):
                best = k
        return best

    @property
    def lead(self) -> float:
        k = self.challenger
        return 0.0 if k < 0 else self.leads[k]

    # --- S3's events ---
    def form(self, nb0: int) -> None:
        self.reset()
        self.formed = True
        used = 0
        for k, m in enumerate(MULTS):
            if used + m * nb0 <= POOL:
                self.cands[k] = Candidate(m, m * nb0)
                used += m * nb0

    def novelty(self) -> None:
        for c in self.cands:
            if c is not None:
                c.a = q8(c.a * 0.25)
                c.b = q8(c.b * 0.25)
        self.new_section()

    def advance(self, bins: int) -> None:
        if not self.formed:
            return
        for c in self.cands:
            if c is not None:
                c.ptr = (c.ptr + bins) % c.n

    def dormancy(self, nb: int) -> None:
        """A candidate no longer than S3's cycle (nb bins) is dormant: sums zeroed, and as incumbent or challenger it
        hands back to the 1x at once. On every cycle S3 sees (skip() for those it doesn't learn)."""
        for k, c in enumerate(self.cands, start=1):
            if c is not None and not c.awake(nb):
                self.M[k] = self.D[k] = self.leads[k] = 0.0
                if self.chosen == k:
                    self.chosen = 0
                    self.leads = [0.0] * len(self.leads)

    def skip(self, nb: int, bins: int) -> None:
        """A cycle S3 sees but doesn't learn (frozen, or off the lock), S3's cycle now nb bins."""
        if not self.formed:
            return
        self.dormancy(nb)
        self.advance(bins)

    # --- reads ---
    def f(self, k: int) -> float:
        return 2 * self.M[k] / self.D[k] if self.D[k] > 0 else float("nan")

    def length(self, k: int, nb: int) -> int:
        return nb if k == 0 else self.cands[k - 1].n

    def available(self, k: int, nb: int) -> bool:
        return k == 0 or (self.cands[k - 1] is not None and self.cands[k - 1].awake(nb))

    def chosen_mult(self, nb: int) -> float:
        return 1.0 if self.chosen == 0 or nb <= 0 else self.cands[self.chosen - 1].n / nb

    # --- one learned cycle ---
    def predictions(self, s3a: np.ndarray, s3b: np.ndarray, nb: int, h: int = 1) -> dict[int, np.ndarray]:
        """Every available predictor's predicted hits for the cycle h ahead (1x: S3's reading at every horizon)."""
        out = {0: read(s3a, s3b)}
        for k, c in enumerate(self.cands, start=1):
            if c is not None and c.awake(nb):
                out[k] = c.predict(nb, h)
        return out

    def cycle(self, hits: np.ndarray, s3a: np.ndarray, s3b: np.ndarray, period_f: float, novel: bool,
              to_next: int | None = None, keep: np.ndarray | None = None, nh: int | None = None) -> dict:
        """A cycle S3 learns: S3's counts (whole cycles) before this cycle's novelty and learning; to_next: the bins
        from its start to the next cycle's (default: its own bins, contiguous cycles); keep: the kick gate's verdict
        per raw hit (None: every hit kept); nh: the bins heard before the next start (repetition.heard_bins; None:
        all). Only the heard bins score and learn: a prediction after them is neither right nor wrong (2026-12-08).
        Returns what was scored (per predictor: matches, d), on the kept hits."""
        hits = np.asarray(hits, bool)
        kept = hits if keep is None else hits & np.asarray(keep, bool)
        if not SCORE_KEPT:
            kept = hits                       # the mutant: the dropped hits scored too (before 2026-12-07)
        nb = len(hits)
        nh = nb if nh is None or not REP.HEARD_ONLY else int(nh)
        if not self.formed:
            return {}
        self.dormancy(nb)
        T = period_f / FPS
        lam = math.exp(-T / TAU_S)
        scored = {}
        kept = kept[:nh]
        for k, pred in self.predictions(np.asarray(s3a, float), np.asarray(s3b, float), nb).items():
            pred = pred[:nh]
            m = max_matching(kept, pred)
            d = int(kept.sum() + pred.sum())
            self.M[k] = lam * self.M[k] + m
            self.D[k] = lam * self.D[k] + d
            scored[k] = (m, d)
        self.choose(nb, T)
        if novel:
            self.novelty()
        for c in self.cands:
            if c is not None and c.awake(nb):
                c.learn(hits[:nh], None if keep is None else np.asarray(keep, bool)[:nh])
        self.advance(nb if to_next is None else to_next)
        return scored

    def decide(self, f: list, nb: int, T: float, margin: float = None, dwell: float = None) -> tuple:
        """The choice rule on given F values (undefined as 0): (chosen, leads) after this cycle, from the current state,
        without changing it."""
        margin = MARGIN if margin is None else margin
        dwell = DWELL_S if dwell is None else dwell
        n = len(MULTS) + 1
        leads = [0.0] * n
        sw = -1
        for k in range(n):
            if k == self.chosen or not self.available(k, nb):
                continue
            if f[k] > f[self.chosen] + margin:   # the chip's form of the test (not a difference against the margin)
                leads[k] = (self.leads[k] if SEPARATE_LEADS or k == self.challenger else 0.0) + T
            if leads[k] >= dwell and (sw < 0 or (f[k], -self.length(k, nb)) > (f[sw], -self.length(sw, nb))):
                sw = k
        if not SEPARATE_LEADS:
            # the mutant (one timer, before 2026-12-07): only the best challenger's lead runs, restarting when it changes
            others = [k for k in range(n) if k != self.chosen and self.available(k, nb)]
            best = max(others, key=lambda k: (f[k], -self.length(k, nb))) if others else -1
            leads = [x if k == best else 0.0 for k, x in enumerate(leads)]
            sw = best if best >= 0 and leads[best] >= dwell else -1
        if sw >= 0:
            return sw, (0.0,) * n
        return self.chosen, tuple(leads)

    @staticmethod
    def _key(chosen: int, leads) -> tuple:
        return chosen, tuple(x > 0 for x in leads)

    def choose(self, nb: int, T: float) -> None:
        """The choice, and the outcomes float precision could give instead: the chip sums in float32, here float64,
        so its F may differ by about 1e-6 (relative, a few hundred decayed terms) and its leads by about 1e-6 s. The
        alternatives are the outcomes with any one F (with any F exactly equal to it), the margin or the dwell moved by
        PRECISION (far above that, far below a real difference); a near tie between two F's is one F moved."""
        f = [0.0 if math.isnan(self.f(k)) else self.f(k) for k in range(len(MULTS) + 1)]
        nominal = self.decide(f, nb, T)
        alts = {self._key(*nominal): nominal}
        for d in (-PRECISION, PRECISION):
            for o in (self.decide(f, nb, T, margin=MARGIN + d), self.decide(f, nb, T, dwell=DWELL_S + d)):
                alts.setdefault(self._key(*o), o)
            for k in range(len(f)):
                # an exact tie moves together: equal sums come from equal (m, d) histories, equal in float32 too, so
                # their order (the tie to the shorter cycle) is never a precision question
                g = [x + d if x == f[k] else x for x in f]
                o = self.decide(g, nb, T)
                alts.setdefault(self._key(*o), o)
        self.alternatives = alts
        self.close = len(alts) > 1
        self.chosen, self.leads = nominal[0], list(nominal[1])

    def adopt(self, chosen: int, leads) -> bool:
        """Take the chip's outcome of the last decision (its choice and every lead) when it is one of the alternatives
        float precision allows (choose()); False (nothing changed) otherwise."""
        want = self.alternatives.get(self._key(chosen, leads))
        if want is None or any(abs(w - x) > 1e-4 * max(1.0, abs(w)) for w, x in zip(want[1], leads)):
            return False
        self.chosen, self.leads = want[0], list(want[1])
        return True

class Driver:
    """S3's reference (repetition.Repetition, no forgetting) and the cycle choice over cycles given in time, as
    RhythmSignals::scoreCycle orders them: the L1 driver. One call per ended cycle (start s, period s, on the lock or
    not), against kick times (s). Records, per cycle, what was scored and the state after it."""

    MAX_BINS = 88

    def __init__(self, kicks: np.ndarray, new_slot: bool = False, confirmed=None):
        self.kicks = np.asarray(kicks, float)
        # the kick evidence's flag per kick (None: every kick confirmed): S3 learns through the kick gate and the cycle
        # choice scores and learns the gate's kept hits (plan 4.25), as RhythmSignals::scoreCycle orders them
        self.confirmed = None if confirmed is None else np.asarray(confirmed, bool)
        self.new_slot = new_slot    # S3 with the section reset on a new slot (repetition.Repetition)
        self.rep: REP.Repetition | None = None
        self.cc = CycleChoiceRef()
        self.anchor = None          # the pointers' anchor (s), None: re-anchor at the next cycle (POINTER "anchored")
        self.pos = 0
        self.carry = 0.0            # the carried remainder, bins (POINTER "carried"; zeroed at formation)
        self.log: list[dict] = []

    def cycle(self, start: float, period: float, on_lock: bool = True, next_start: float | None = None) -> dict:
        """next_start: when the next cycle begins (default start + period: contiguous cycles)."""
        nxt = start + period if next_start is None else next_start
        ev = {"start": start, "period": period, "on_lock": on_lock, "scored": None, "frozen": False,
              "novelty": False, "reset": False, "formed": False}
        self.log.append(ev)
        rep = self.rep
        if not on_lock:
            if rep is not None:
                hits = REP.cycle_hits(self.kicks, start, period, REP.n_bins(period))
                if rep.silence(bool(hits.any()), period) == "reset":
                    self._form()
                self.cc.skip(rep.nb, self._bins(start, nxt, rep.cycle_s))
            return self._state(ev)
        if rep is None:
            nb = REP.n_bins(period)
            if nb > self.MAX_BINS:
                return self._state(ev)
            self.rep = rep = REP.Repetition(nb, period, None, new_slot=self.new_slot)
            self._form()
            ev["formed"] = True
        elif abs(period / rep.cycle_s - 1.0) > 1e-3:
            how = rep.remap(period)
            self.anchor = None          # S3's bins change: re-anchor
            ev["remap"] = how
            if how == "reset":
                self._form()
                ev["formed"] = True
        # a cycle cut short by the next start (a forward phase correction) ends there: its heard bins learn (4.7)
        span = None if next_start is None else nxt - start   # None: contiguous, a whole cycle
        nh = rep.nb if span is None else REP.heard_bins(span, period, rep.nb)
        hits = REP.cycle_hits(self.kicks, start, period, rep.nb, span, nh)
        a, b = rep.alpha.copy(), rep.beta.copy()
        conf = (None if self.confirmed is None
                else REP.cycle_conf(self.kicks, self.confirmed, start, period, rep.nb, span, nh))
        o = rep.step(hits, conf, nh)
        ev["nh"] = nh
        ev.update(novelty=o["novelty"], reset=o["reset"], frozen=o["frozen"], new_slot=o["new_slot"])
        if o["reset"]:
            self._form()
            ev["formed"] = True
        if o["frozen"]:
            self.cc.skip(rep.nb, self._bins(start, nxt, period))
            return self._state(ev)
        if o["new_slot"]:
            a, b = np.zeros_like(a), np.zeros_like(b)   # a new section from this cycle: nothing predicted it
        ev["scored"] = self.cc.cycle(hits, a, b, period * FPS, o["novelty"], self._bins(start, nxt, period),
                                     o["keep"] if self.confirmed is not None else None, nh)
        ev["hits"] = hits
        return self._state(ev)

    def _form(self) -> None:
        self.cc.form(self.rep.nb)
        self.anchor = None
        self.carry = 0.0

    def _bins(self, start: float, nxt: float, ref_s: float) -> int:
        """The pointers' step from this cycle's start to the next one's (plan 4.24). POINTER "carried" (since
        2026-12-08): the time between the starts in bins of ref_s / nb (ref_s: the cycle's own period on the lock, S3's
        stored cycle off it), added to the carried remainder and rounded half away from zero; the rest is carried. A
        start's jitter cancels between its two steps, and nothing re-anchors at a period change. "anchored" (the rule of
        2026-12-07, a mutant now): the next start's position from the anchor (re-set at formation and at every change
        of S3's cycle) in S3's stored cycle's bins, less the last position; ANCHORED False: the step rounded alone."""
        nb = self.rep.nb
        if POINTER == "carried":
            tot = self.carry + (nxt - start) / ref_s * nb
            step = int(math.floor(tot + 0.5)) if tot >= 0 else -int(math.floor(-tot + 0.5))
            self.carry = tot - step
            return step
        if self.anchor is None or not ANCHORED:
            self.anchor, self.pos = start, 0
        x = (nxt - self.anchor) / self.rep.cycle_s * nb
        p = int(math.floor(x + 0.5)) if x >= 0 else -int(math.floor(-x + 0.5))
        step, self.pos = p - self.pos, p
        return step

    def _state(self, ev: dict) -> dict:
        ev.update(chosen=self.cc.chosen, challenger=self.cc.challenger, lead=self.cc.lead,
                  F=[self.cc.f(k) for k in range(len(MULTS) + 1)],
                  ptr=[c.ptr if c is not None else None for c in self.cc.cands])
        return ev

    def run_grid(self, period: float, n: int, t0: float = 0.0) -> list[dict]:
        """n cycles of `period` s on the lock from t0."""
        return [self.cycle(t0 + i * period, period) for i in range(n)]
