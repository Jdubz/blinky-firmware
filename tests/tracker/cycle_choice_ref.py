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
ANCHORED = True              # the pointer steps from a fixed anchor (False: each step rounded on its own, before 2026-12-07)
# The bar clock (plan 4.24, revised 2026-12-08): "fitted" places every kick at its own bar bin from the anchor and the
# fitted start spacing; "anchored" is the rule of 2026-12-07 (the stored period, hits relative to their own cycle's
# start: the mutant).
PLACEMENT = "fitted"
FIT_W0 = 128                 # the prior's weight on S3's stored cycle, in cycles^2 (the fit's own weight at ~12 starts)
FIT_GATE = 3                 # half-bins: a start more than 1.5 bins off the fitted line is not fitted (a phase correction)
FIT_MAX = 1024               # the starts of the first FIT_MAX cycles after an anchor are fitted (then the fit holds)
FIT_RMAX = 1 << 20           # Q8 frames: a start this far off the stored grid is not fitted (keeps the sums in int32)
SEG_MAX = 132                # bins: a longer segment (over 1.5 S3 cycles) is not learned or scored by the candidates
PRECISION = 2e-4             # float32 (chip) vs float64 here: F and lead agree far closer than this (choose())


def q8(x):
    """The chip's Q8 storage after a division: down to whole 1/256ths (x * 256 is exact in float64)."""
    return np.floor(np.asarray(x, float) * 256.0) / 256.0


def prob(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + REP.PRIOR) / (a + b + 2 * REP.PRIOR)


def read(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Predicted hits of a circular pattern of counts: learned, >= left, > right, p >= 0.4."""
    p = prob(np.asarray(a, float), np.asarray(b, float))
    learned = (np.asarray(a) + np.asarray(b)) > 0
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

    def step(self, hits, conf=None):
        o = super().step(hits, conf)
        self.alpha, self.beta = q8(self.alpha), q8(self.beta)
        return o

    def remap(self, cycle_s, family_tol=0.04):
        old_nb = self.nb
        how = super().remap(cycle_s, family_tol)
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


def rdiv(num: int, den: int) -> int:
    """num / den rounded half up, den > 0 (the chip's floor division of 2 num + den by 2 den)."""
    return (2 * num + den) // (2 * den)


def cdiv(num: int, den: int) -> int:
    """num / den rounded up, den > 0."""
    return -((-num) // den)


class BarClock:
    """The candidates' bar clock (plan 4.24, revised 2026-12-08; RhythmSignals' fitted clock), in the chip's integers:
    times are Q8 frames (whole 1/256ths), elapsed from the anchor, the start of the cycle where S3's bins were last set.

    The fit: the starts after the anchor are a line in their cycle index u, e(u) = alpha + (C + delta) u, C = S3's
    stored cycle (Q8). Least squares with a free intercept and a prior on the slope (delta = 0 with weight FIT_W0
    cycles^2: the stored cycle, worth about 12 starts; a Kalman filter on phase and period with no process noise,
    Cemgil et al. 2000), over sums of u, u^2, r and u r with r = e - u C (Q8). Each new start takes the nearest u on
    the current line and joins the fit only if it lies within FIT_GATE half-bins of it (a phase correction, an off-lock
    or frozen cycle's odd start, doesn't tilt the line), u <= FIT_MAX and |r| <= FIT_RMAX. delta is kept in Q16
    (frames / 65536) and the intercept in Q16, each rounded half up; delta clamped to +-1/8 of C.

    Positions: x(e) = (256 e - alpha) nb / (256 C + delta), rounded half up, in S3's bins. A cycle's segment runs from
    its start's position to the next start's; its lower edge in time (the smallest e at or past its first bin's lower
    half) is kept, so consecutive segments tile time: every kick belongs to exactly one, placed at its own position
    (clamped into the segment), not relative to its cycle's jittered start."""

    def __init__(self):
        self.valid = False
        self.a = 0                  # the anchor (absolute Q8)
        self.cq = 0                 # S3's cycle (Q8) when anchored
        self.nb = 0
        self.n = self.su = self.suu = self.sr = self.sur = 0
        self.pos = 0                # the last start's position (bins from the anchor)
        self.edge = 0               # its segment's lower edge (Q8 from the anchor)

    def anchor(self, start_q8: int, cq: int, nb: int, fresh: bool) -> None:
        """Re-anchor at start_q8 (absolute Q8). fresh (the candidates re-formed): the edge starts half a bin before it;
        else (S3's bins changed, the candidates kept) it carries over, moved to the new anchor, so no event is lost or
        counted twice."""
        if self.valid and not fresh:
            self.edge -= start_q8 - self.a
        self.a, self.cq, self.nb = start_q8, cq, nb
        self.n, self.su, self.suu, self.sr, self.sur = 1, 0, 0, 0, 0
        self.pos = 0
        if fresh or not self.valid:
            self.edge = self.edge_of(0)
        self.valid = True

    def fit(self) -> tuple[int, int]:
        """(alpha, period) in Q16 frames."""
        key = (self.n, self.su, self.suu, self.sr, self.sur, self.cq)
        if getattr(self, "_key", None) == key:
            return self._fit
        self._key, self._fit = key, self._solve()
        return self._fit

    def _solve(self) -> tuple[int, int]:
        n = self.n
        d = n * (self.suu + FIT_W0) - self.su * self.su
        dq = rdiv(256 * (n * self.sur - self.su * self.sr), d)
        lim = self.cq * 32
        dq = max(-lim, min(lim, dq))
        aq = rdiv(256 * self.sr - dq * self.su, n)
        return aq, self.cq * 256 + dq

    def x(self, e: int) -> int:
        aq, per = self.fit()
        return rdiv((256 * e - aq) * self.nb, per)

    def edge_of(self, p: int) -> int:
        """The smallest e (Q8) with x(e) >= p."""
        aq, per = self.fit()
        return cdiv((2 * p - 1) * per + 2 * self.nb * aq, 512 * self.nb)

    def include(self, e: int) -> bool:
        aq, per = self.fit()
        u = rdiv(256 * e - aq, per)
        res = 256 * e - aq - u * per
        if u < 1 or u > FIT_MAX or 2 * abs(res) * self.nb > FIT_GATE * per:
            return False
        r = e - u * self.cq
        if abs(r) > FIT_RMAX:
            return False
        self.n += 1
        self.su += u
        self.suu += u * u
        self.sr += r
        self.sur += u * r
        return True

    def step(self, next_q8: int) -> tuple[int, tuple]:
        """The next start (absolute Q8): it joins the fit (if it qualifies), then its position. Returns the pointer step
        and this cycle's segment (first bin, end bin, lower edge, upper edge), bins and edges from the anchor."""
        e = next_q8 - self.a
        self.include(e)
        p1 = self.x(e)
        lo, elo = self.pos, self.edge
        ehi = max(elo, self.edge_of(p1))
        self.pos, self.edge = p1, ehi
        return p1 - lo, (lo, p1, elo, ehi)

    def place(self, t_q8: int, seg: tuple) -> int | None:
        """An event's bin in the segment (0 .. end - first - 1), or None outside its edges."""
        lo, hi, elo, ehi = seg
        e = t_q8 - self.a
        if not (elo <= e < ehi) or hi <= lo:
            return None
        return min(max(self.x(e), lo), hi - 1) - lo


def segment_hits(clock: BarClock, seg: tuple, times_q8, verdict=None) -> tuple[np.ndarray, np.ndarray | None]:
    """A segment's hit mask from event times (absolute Q8, ascending), and per bin whether any of its events is kept
    (verdict(i): event i's, None: every event kept)."""
    n = max(0, seg[1] - seg[0])
    m = np.zeros(n, bool)
    k = None if verdict is None else np.zeros(n, bool)
    t = np.asarray(times_q8, np.int64)
    i0, i1 = np.searchsorted(t, [seg[2] + clock.a, seg[3] + clock.a])
    for i in range(int(i0), int(i1)):
        b = clock.place(int(t[i]), seg)
        if b is None:
            continue
        m[b] = True
        if k is not None and verdict(i):
            k[b] = True
    return m, k


def s3_verdict(t: float, start_f: float, period_f: float, nb: int, keep_hit, keep_bin) -> bool:
    """An event's kick-gate verdict for the candidates (plan 4.25; frames): an event in S3's window takes its S3 bin's
    raw-hit verdict (its snapped bin's), one outside it (a kick the segment holds past half a bin) its circular S3
    bin's."""
    half = period_f / nb / 2
    b = int(REP.round_half_away((t / FPS - start_f / FPS) / (period_f / FPS) * nb))
    if start_f - half <= t < start_f + period_f - half:
        return bool(keep_hit[min(max(b, 0), nb - 1)])
    return bool(keep_bin[b % nb])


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
        the snap and is learned as a miss where it lands. hits: the cycle's segment from the pointer (any length)."""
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
              to_next: int | None = None, keep: np.ndarray | None = None, seg: np.ndarray | None = None,
              seg_keep: np.ndarray | None = None) -> dict:
        """A cycle S3 learns: S3's counts (whole cycles) before this cycle's novelty and learning; to_next: the bins
        from its start to the next cycle's (default: its own bins, contiguous cycles); keep: the kick gate's verdict
        per raw hit (None: every hit kept). seg: the candidates' segment (the bar clock's bins from this start to the
        next, each kick at its own bin; None: S3's hits, the rule before 2026-12-08), seg_keep its verdicts. Returns
        what was scored (per predictor: matches, d), on the kept hits."""
        hits = np.asarray(hits, bool)
        kept = hits if keep is None else hits & np.asarray(keep, bool)
        if not SCORE_KEPT:
            kept = hits                       # the mutant: the dropped hits scored too (before 2026-12-07)
        if seg is None:
            seg, seg_keep = hits, keep
        seg = np.asarray(seg, bool)
        skept = seg if seg_keep is None else seg & np.asarray(seg_keep, bool)
        if not SCORE_KEPT:
            skept = seg
        nb, L = len(hits), len(seg)
        if not self.formed:
            return {}
        self.dormancy(nb)
        T = period_f / FPS
        lam = math.exp(-T / TAU_S)
        scored = {}
        one = read(np.asarray(s3a, float), np.asarray(s3b, float))
        for k in range(len(MULTS) + 1):
            if k == 0:
                pred, h = one, kept
            else:
                c = self.cands[k - 1]
                if c is None or not c.awake(nb) or not self.fits(c, L):
                    continue
                pred, h = c.predict(L), skept
            m = max_matching(h, pred)
            d = int(h.sum() + pred.sum())
            self.M[k] = lam * self.M[k] + m
            self.D[k] = lam * self.D[k] + d
            scored[k] = (m, d)
        self.choose(nb, T)
        if novel:
            self.novelty()
        for c in self.cands:
            if c is not None and c.awake(nb) and self.fits(c, L):
                c.learn(seg, seg_keep)
        self.advance(nb if to_next is None else to_next)
        return scored

    @staticmethod
    def fits(c: Candidate, L: int) -> bool:
        """A segment the candidate learns and is scored on: 1 to SEG_MAX bins, no longer than its bar."""
        return 1 <= L <= min(SEG_MAX, c.n)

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
        self.anchor = None          # the pointers' anchor (s), None: re-anchor at the next cycle
        self.pos = 0
        self.clock = BarClock()     # the bar clock (PLACEMENT "fitted")
        self.fresh = True           # the next anchor is a formation's (the edge starts there), else a remap's
        self.seg = None             # the last step's segment
        self.kq8 = np.floor(self.kicks * FPS * 256.0 + 0.5).astype(np.int64)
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
                self.cc.skip(rep.nb, self._bins(start, nxt))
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
        hits = REP.cycle_hits(self.kicks, start, period, rep.nb)
        a, b = rep.alpha.copy(), rep.beta.copy()
        conf = None if self.confirmed is None else REP.cycle_conf(self.kicks, self.confirmed, start, period, rep.nb)
        o = rep.step(hits, conf)
        ev.update(novelty=o["novelty"], reset=o["reset"], frozen=o["frozen"], new_slot=o["new_slot"])
        if o["reset"]:
            self._form()
            ev["formed"] = True
        if o["frozen"]:
            self.cc.skip(rep.nb, self._bins(start, nxt))
            return self._state(ev)
        if o["new_slot"]:
            a, b = np.zeros_like(a), np.zeros_like(b)   # a new section from this cycle: nothing predicted it
        keep = o["keep"] if self.confirmed is not None else None
        step = self._bins(start, nxt)
        seg = seg_keep = None
        if PLACEMENT == "fitted":
            i0, i1 = np.searchsorted(self.kicks, [start - 2 * period, nxt + period])
            ver = None
            if keep is not None:
                ks = self.kicks[i0:i1] * FPS
                ver = lambda i: s3_verdict(ks[i], start * FPS, period * FPS, rep.nb, keep, o["keep_bin"])  # noqa: E731
            seg, seg_keep = segment_hits(self.clock, self.seg, self.kq8[i0:i1], ver)
        ev["scored"] = self.cc.cycle(hits, a, b, period * FPS, o["novelty"], step, keep, seg, seg_keep)
        ev["hits"] = hits
        ev["seg"] = seg
        if seg is not None:
            ev["edges"] = (self.seg[2] + self.clock.a, self.seg[3] + self.clock.a)   # the segment's time (absolute Q8)
        return self._state(ev)

    def _form(self) -> None:
        self.cc.form(self.rep.nb)
        self.anchor = None
        self.fresh = True

    def _bins(self, start: float, nxt: float) -> int:
        """The pointers' step from this cycle's start to the next one's (plan 4.24, revised 2026-12-07): the next start's
        position relative to the anchor (the start of the cycle where S3's bins were last set: formation or a remap),
        in S3's current bins, rounded half away from zero, less the last position. Each position is computed afresh from
        the anchor, so start jitter never accumulates, and the time-to-bins conversion spans one constant cycle only.
        ANCHORED False: the step rounded on its own (before 2026-12-07). PLACEMENT "fitted" (2026-12-08): the bar
        clock's step (BarClock), its segment kept in self.seg."""
        if PLACEMENT == "fitted":
            q8 = lambda t: int(math.floor(t * FPS * 256.0 + 0.5))   # noqa: E731
            if self.anchor is None:
                self.anchor = start
                self.clock.anchor(q8(start), q8(self.rep.cycle_s), self.rep.nb, self.fresh)
                self.fresh = False
            step, self.seg = self.clock.step(q8(nxt))
            return step
        if self.anchor is None or not ANCHORED:
            self.anchor, self.pos = start, 0
        x = (nxt - self.anchor) / self.rep.cycle_s * self.rep.nb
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
