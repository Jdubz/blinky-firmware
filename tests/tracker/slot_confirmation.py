"""Candidate 2 of KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md (section 3.2): slot-confirmed evidence, as fractional counts
in one memory. Offline only (plan 4.25's what-if); nothing on the chip reads it.

Written from the research doc's section 3.2, as an extension of S3's reference (repetition.Repetition, with the chip's
Q8 storage as cycle_choice_xref.Q8Repetition models it) and of the cycle choice's (cycle_choice_ref.CycleChoiceRef).

  counts     per S3 bin, beside S3's alpha and beta, two Q8 counts: n_b, the events landing in bin b, and c_b, the
             confirmed ones among them (the chip's kick flag set, or not decided: the confirmed stream's rule), each
             after S3's +-1-bin snap. They follow S3's section rules: zeroed at a reset, x0.25 at a novelty event,
             untouched while frozen, tiled or summed at a within-family remap, halved with alpha and beta at the 200
             ceiling. (The doc's "the hit count S3 already keeps" is alpha only while every weight is 1: with weights,
             alpha is weighted, so n_b is a count of its own. A chip port is then 2 x 88 counts, see the plan.)
  weight     an event in (snapped) bin b weighs w = min(1, rho_b / rho*), from the counts BEFORE this cycle is counted,
             so an event never votes for itself:
               rho_b = (c_b + 1/2) / (n_b + 1)                       its bin's confirmation rate
               rho*  = (sum_T c + 1/2) / (sum_T n + 1)                the section's high reference: the pooled rate of
                       T = {b : n_b >= max n / 2}                     the bins that hold the most events, so not one
                                                                      lucky bin (a bin with one confirmed event)
             With no events yet every rho is 1/2 and every weight 1; with none confirmed anywhere every weight is 1 too
             (the pooled reference is the smallest rate). Exact in integers on the Q8 counts (weights_q8), floored to
             Q8, so a chip port is exact.
  gated      w = 1 where rho_b >= rho* / 2, else 0 (the doc's gated variant).
  given      w supplied per event (the controls: a fixed soft weight from P, a calibrated P), the same memory.
  learning   S3 and every awake cycle-choice candidate add alpha += w, beta += 1 - w at the event's bin (EM's expected
             counts) and beta += 1 at bins without an event; each memory snaps the event as S3 does (its own p) and the
             weight goes with the event. Scoring, novelty, the silence clock and the choice read the events as today:
             only the counts' increments change.

With every weight 1 (mode "none", or every event confirmed) S3, the candidates and the choice equal today's references
count for count (test_slot_confirmation.py), the link to stream 1.

The constants are the doc's, set on synthetic scenarios (A12h, A15, A16); none is read from the reviews.
"""

from __future__ import annotations

import numpy as np

import cycle_choice_ref as R
import cycle_choice_xref as CX
import repetition as REP

FPS = 62.5
Q = 256                 # Q8
TOP = (1, 2)            # T: bins with n_b >= max n x 1/2
GATE = (1, 2)           # gated: w = 1 where rho_b >= rho* x 1/2
MODES = ("none", "slot", "gated", "given")


def q8(x):
    return R.q8(x)


def to_q8_int(x: np.ndarray) -> list[int]:
    """Counts on the Q8 grid as whole 1/256ths (exact)."""
    a = np.asarray(x, float) * Q
    r = np.round(a)
    if not np.all(np.abs(a - r) < 1e-6):
        raise ValueError("counts off the Q8 grid")
    return [int(v) for v in r]


def snap_dest(hits: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """repetition.snap, with where each hit went: (the snapped mask, {raw bin: snapped bin})."""
    out = np.asarray(hits, bool).copy()
    nb = len(out)
    dest = {}
    for b in np.flatnonzero(hits):
        b = int(b)
        best, pb = b, p[b]
        for nbr in ((b - 1) % nb, (b + 1) % nb):
            if not hits[nbr] and not out[nbr] and p[nbr] > pb:
                best, pb = nbr, p[nbr]
        if best != b:
            out[b], out[best] = False, True
        dest[b] = int(best)
    return out, dest


def segment_snap_dest(hits: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """cycle_choice_ref.segment_snap with where each hit went (padded so nothing leaves the segment)."""
    h = np.r_[False, np.asarray(hits, bool), False]
    q = np.r_[0.0, np.asarray(p, float), 0.0]
    out, dest = snap_dest(h, q)
    return out[1:-1], {b - 1: d - 1 for b, d in dest.items()}


def reference(ci: list[int], ni: list[int]) -> tuple[int, int]:
    """(sum_T c, sum_T n) in Q8 ints over T, the bins that hold at least half the most events."""
    nmax = max(ni) if ni else 0
    top = [i for i, n in enumerate(ni) if TOP[1] * n >= TOP[0] * nmax] if nmax > 0 else list(range(len(ni)))
    return sum(ci[i] for i in top), sum(ni[i] for i in top)


def weights_q8(c: np.ndarray, n: np.ndarray, mode: str) -> np.ndarray:
    """The weight (Q8 int, 0..256) an event landing in each bin would get, from the counts c, n (Q8 grid).
    rho_b / rho* = (c_b + 128)(N + 256) / ((n_b + 256)(C + 128)) in Q8 ints (C, N: reference())."""
    ci, ni = to_q8_int(c), to_q8_int(n)
    C, N = reference(ci, ni)
    out = np.zeros(len(ci), int)
    for b, (cb, nb) in enumerate(zip(ci, ni)):
        num = (cb + Q // 2) * (N + Q)
        den = (nb + Q) * (C + Q // 2)
        if mode == "slot":
            out[b] = min(Q, (Q * num) // den)
        elif mode == "gated":
            out[b] = Q if GATE[1] * num >= GATE[0] * den else 0
        else:
            raise ValueError(mode)
    return out


class WeightedRepetition(CX.Q8Repetition):
    """S3's reference (Q8, no forgetting) with fractional counts and the slot counts c, n. step(hits, conf, wgiven):
    conf (bool per bin: the hit's event confirmed), wgiven (Q8 int per bin, mode "given")."""

    def __init__(self, nb: int, cycle_s: float, t_half_s=None, mode: str = "slot", **kw):
        if kw.get("new_slot"):
            raise ValueError("the section reset on a new slot is not combined with the weights")
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        super().__init__(nb, cycle_s, t_half_s, **kw)
        self.c = np.zeros(self.nb)
        self.n = np.zeros(self.nb)
        self.last_w: dict[int, int] | None = None   # raw hit bin -> its weight (Q8), of the last learned cycle

    def reset(self) -> None:
        super().reset()
        self.c = np.zeros(self.nb)
        self.n = np.zeros(self.nb)

    def weights_for(self, dest: dict[int, int], wgiven: np.ndarray | None) -> dict[int, int]:
        """Each raw hit's weight, read from the counts before this cycle is counted."""
        if self.mode == "none":
            return {b: Q for b in dest}
        if self.mode == "given":
            return {b: int(wgiven[b]) for b in dest}
        w = weights_q8(self.c, self.n, self.mode)
        return {b: int(w[d]) for b, d in dest.items()}

    owner = None    # a WeightedReplay: supplies the cycle's per-bin attributes and takes the weights for the choice

    def step(self, hits, conf=None, wgiven=None):
        """One cycle. Called by a WeightedReplay as rep.step(hits) (cycle_choice_xref.Replay's call): the cycle's
        per-bin attributes come from the replay, and the weights go to the cycle choice for the same cycle."""
        if conf is not None or self.owner is None:
            return self.weighted_step(hits, conf, wgiven)
        conf, wg, where = self.owner.bin_attrs(len(hits))
        o = self.weighted_step(hits, conf, wg)
        if self.last_w is not None:
            self.owner.cc.w_next = dict(self.last_w)
            self.owner.weights_log.extend((where[b], w) for b, w in self.last_w.items() if b in where)
        return o

    def weighted_step(self, hits, conf=None, wgiven=None):
        """Repetition.step with the weighted learning (the same scoring, novelty and silence clock)."""
        hits = np.asarray(hits, bool)
        conf = np.ones(len(hits), bool) if conf is None else np.asarray(conf, bool)
        self.last_w = None
        out = {"rep": float("nan"), "scored": False, "frozen": False, "novelty": False, "reset": False,
               "new_slot": False, "n": float((self.alpha + self.beta).mean())}
        quiet = self.silence(bool(hits.any()), self.cycle_s)
        if quiet:
            out["frozen"], out["reset"] = True, quiet == "reset"
            return out
        if self.alpha.sum() + self.beta.sum() > 0 and hits.any():
            rep, _, _ = REP.score(self.alpha, self.beta, hits, self.tol)
            if not np.isnan(rep):
                out["rep"], out["scored"] = rep, True
                self.cycles_scored += 1
                if np.isnan(self.ema):
                    self.ema = rep
                else:
                    if rep < self.ema - REP.NOVELTY_MARGIN:
                        self.below += 1
                    else:
                        self.below = 0
                    a = 1.0 - np.exp(-self.cycle_s / REP.NOVELTY_EMA_S)
                    self.ema += a * (rep - self.ema)
                if self.below >= REP.NOVELTY_CYCLES:
                    out["novelty"] = True
                    self.below = 0
                    for k in ("alpha", "beta", "c", "n"):
                        setattr(self, k, q8(getattr(self, k) * REP.NOVELTY_KEEP))
        if self.tol:
            snapped, dest = snap_dest(hits, self.p())
        else:
            snapped, dest = hits.copy(), {int(b): int(b) for b in np.flatnonzero(hits)}
        w = self.weights_for(dest, wgiven)             # before anything of this cycle is counted
        self.last_w = w
        add_a = np.zeros(self.nb)
        add_b = np.ones(self.nb)
        for b, d in dest.items():
            add_a[d] = w[b] / Q
            add_b[d] = (Q - w[b]) / Q
            self.n[d] += 1.0
            self.c[d] += 1.0 if conf[b] else 0.0
        self.alpha = self.alpha + add_a
        self.beta = self.beta + add_b
        over = (self.alpha + self.beta) > REP.COUNT_CEIL
        for k in ("alpha", "beta", "c", "n"):
            v = getattr(self, k)
            v[over] = q8(v[over] * 0.5)
        self.alpha, self.beta = q8(self.alpha), q8(self.beta)
        return out

    def remap(self, cycle_s, family_tol=0.04):
        """Q8Repetition.remap, with c and n following alpha and beta."""
        old_nb, c, n = self.nb, self.c.copy(), self.n.copy()
        how = REP.Repetition.remap(self, cycle_s, family_tol)
        if how == "remap":
            if self.nb > old_nb:
                k = self.nb // old_nb
                c, n = np.tile(c, k) / k, np.tile(n, k) / k
            else:
                k = old_nb // self.nb
                c, n = c.reshape(k, self.nb).sum(axis=0), n.reshape(k, self.nb).sum(axis=0)
            self.c, self.n = q8(c), q8(n)
        a, b = q8(self.alpha), q8(self.beta)
        if how == "remap" and self.nb < old_nb:
            while True:
                over = a + b > REP.COUNT_CEIL
                if not over.any():
                    break
                a, b = np.where(over, q8(a * 0.5), a), np.where(over, q8(b * 0.5), b)
                self.c, self.n = np.where(over, q8(self.c * 0.5), self.c), np.where(over, q8(self.n * 0.5), self.n)
        self.alpha, self.beta = a, b
        return how


class WCandidate(R.Candidate):
    """A cycle-choice candidate that learns the events' weights (its own snap; the weight follows the event)."""

    def __init__(self, mult: int, n: int, owner: WeightedCycleChoice):
        super().__init__(mult, n)
        self.owner = owner

    def learn(self, hits: np.ndarray, keep: np.ndarray | None = None) -> None:
        w = self.owner.w_next
        if w is None:
            return super().learn(hits, keep)
        idx = self.seg(self.ptr, len(hits))
        _, dest = segment_snap_dest(np.asarray(hits, bool), R.prob(self.a, self.b)[idx])
        add_a = np.zeros(len(hits))
        add_b = np.ones(len(hits))
        for b, d in dest.items():
            add_a[d] = w[b] / Q
            add_b[d] = (Q - w[b]) / Q
        self.a[idx] += add_a
        self.b[idx] += add_b
        over = self.a + self.b > REP.COUNT_CEIL
        self.a[over] = q8(self.a[over] * 0.5)
        self.b[over] = q8(self.b[over] * 0.5)


class WeightedCycleChoice(R.CycleChoiceRef):
    """The cycle choice whose candidates learn weighted events. w_next: raw hit bin -> Q8 weight for the cycle being
    learned (set by the replay from S3's weights), None = every weight 1."""

    def __init__(self):
        self.w_next: dict[int, int] | None = None
        super().__init__()

    def form(self, nb0: int) -> None:
        self.reset()
        self.formed = True
        used = 0
        for k, m in enumerate(R.MULTS):
            if used + m * nb0 <= R.POOL:
                self.cands[k] = WCandidate(m, m * nb0, self)
                used += m * nb0


class WeightedReplay(CX.Replay):
    """cycle_choice_xref.Replay (S3 and the cycle choice at the chip's cycles and lock) with weighted counts. events:
    frame -> (confirmed: bool, given weight: Q8 int) for every event the replay is fed (the frames passed to cycle()).
    The per-bin attributes are found with the replay's own rule for a cycle's hits (the frames' window, then
    repetition.cycle_hits' bins), so the hits are exactly cycle_choice_xref.Replay's."""

    def __init__(self, events: dict[int, tuple[bool, int]], mode: str = "slot"):
        super().__init__()
        self.events = events
        self.mode = mode
        self.cc = WeightedCycleChoice()
        self.ctx: tuple | None = None
        self.weights_log: list[tuple[int, int]] = []    # (event frame, weight Q8) of every learned event

    def _activate(self, nb, period_s, old=None):
        self.rep = WeightedRepetition(nb, period_s, None, mode=self.mode)
        self.rep.quiet_s, self.rep.frozen_s = (old.quiet_s, old.frozen_s) if old is not None else self.quiet
        self.rep.owner = self
        self._form()

    def bin_attrs(self, nb: int) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
        """(confirmed per bin, given weight per bin, bin -> event frame) of the current cycle at nb bins."""
        start_f, period_f, kicks = self.ctx
        half = period_f / nb / 2
        frames = [k for k in kicks if start_f - half <= k < start_f + period_f - half]
        period_s = period_f / FPS
        conf = np.zeros(nb, bool)
        wg = np.full(nb, Q, int)
        where: dict[int, int] = {}
        if frames:
            t = np.asarray(frames, float) / FPS
            start = start_f / FPS
            hh = period_s / nb / 2
            keep = (t >= start - hh) & (t < start + period_s - hh)
            for f, tt, k in zip(frames, t, keep):
                if not k:
                    continue
                b = int(np.clip(REP.round_half_away((tt - start) / period_s * nb), 0, nb - 1))
                c, w = self.events.get(f, (True, Q))
                where[b] = f            # two events in one bin are one hit: the later event's flag (16 ms frames, 32 ms
                                        # bins and the picker's 3-frame gap make it rare)
                conf[b] = c
                wg[b] = w
        return conf, wg, where

    def cycle(self, start_f, period_f, lock, kicks, cyc=None, nxt=None):
        self.ctx = (start_f, period_f, kicks)
        self.cc.w_next = None
        return super().cycle(start_f, period_f, lock, kicks, cyc, nxt)

    def _segment(self, kicks, start_f, period_f, o):
        """The candidates' segment on the bar clock (plan 4.24, 2026-12-08), each event's weight moved with it: an event
        in S3's window carries its S3 bin's weight, one outside it (a start jittered past half a bin) weighs 1."""
        seg, seg_keep = super()._segment(kicks, start_f, period_f, o)
        if self.cc.w_next is not None:
            nb = self.rep.nb
            half = period_f / nb / 2
            t = np.asarray(kicks, np.int64) * 256
            i0, i1 = np.searchsorted(t, [self.seg[2] + self.clock.a, self.seg[3] + self.clock.a])
            w: dict[int, int] = {}
            for i in range(int(i0), int(i1)):
                x = self.clock.place(int(t[i]), self.seg)
                if x is None:
                    continue
                f = kicks[i]
                b = int(REP.round_half_away((f / FPS - start_f / FPS) / (period_f / FPS) * nb))
                inside = start_f - half <= f < start_f + period_f - half
                w[x] = self.cc.w_next.get(min(max(b, 0), nb - 1), Q) if inside else Q
            self.cc.w_next = w
        return seg, seg_keep


def p_weight_q8(p_q8: int, beta_q8: int) -> int:
    """The control (research 3.4): w = clip((P - beta) / beta + 1/2, 0, 1), unfitted, so an event at beta weighs 1/2;
    in Q8 ints, floored: (256 P - 128 beta) / beta."""
    return int(min(Q, max(0, (Q * p_q8 - (Q // 2) * beta_q8) // beta_q8)))
