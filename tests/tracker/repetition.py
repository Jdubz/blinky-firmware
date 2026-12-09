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

The section reset on a new slot (plan 4.7, designed 2026-12-06; new_slot=True, off by default so every existing use
is unchanged): Page's CUSUM per bin for a rise of a slot the memory treats as quiet. A slot is bin b with its +-1
neighbours (the scoring's tolerance); the memory's probability of a hit there is pi_b = 1 - prod (1 - p_j) over the
three bins. Where pi_b < SLOT_P0 (1/4) the slot is tested: each learned cycle adds SLOT_W_HIT (7) when a (snapped) hit
lies within +-1 bin of b and subtracts SLOT_W_MISS (4) otherwise, floored at 0; elsewhere the statistic is 0. A hit the
snap left beside a hit bin that expects a hit more is that bin's slot hit twice in one cycle and doesn't count
(same_slot_twice, 2026-12-08: synthetic A7's early next kick beside this cycle's own reset the memory). The
weights are the log-likelihood ratio of a slot hit every other cycle (1/2) against the gate's 1/4, ln 2 : ln 1.5 =
1.71, rounded to whole numbers (Reynolds & Stoumbos 1999's Bernoulli CUSUM). At SLOT_H (29) the counts reset as at
S3's 30 s silence, and the cycle is learned into the fresh counts. 29 is the smallest threshold that a one-bar fill on
a beat cycle (4 consecutive hits, 28) can't reach. Under the null (a tested slot hit at its rate pi_b < 1/4) the drift
is below 1/4 x 7 - 3/4 x 4 < 0. Frozen and off-lock cycles leave the statistic as it is; a remap or reset zeroes it.
new_slot may also be a whole number: the alarm threshold h in place of SLOT_H (2026-12-07: h sized by the CUSUM's
average run lengths at the chip's measured slot-hit rates, cusum_arl.py; True is SLOT_H). The alarm's slots are kept in
`last_alarm_bins` (a diagnosis reads them).
Integer arithmetic throughout (the gate is a cross-multiplied comparison of the Q8 counts), so a chip port can be
exact.

The kick gate (plan 4.25, owner-approved 2026-12-06; the chip's S3 since then): step(hits, conf) with conf (the bin's
event not rejected by the kick evidence, per bin) learns each event as a hit only where its slot confirms at least half
the busiest slots' rate, and as a miss elsewhere. Per bin, whole counts n (events learned there) and c (the confirmed
ones), after the snap, under S3's section rules (zeroed at a reset, quartered at a novelty event, tiled or summed at a
remap, halved at the ceiling; each a floor, as the chip's uint8 counts). An event in snapped bin j keeps when
2 (2 c_j + 1)(N2 + 1) >= (n_j + 1)(2 C2 + 1), C2 = sum c^2 and N2 = sum c n over the bins (the reference rate weighted by
confirmed events; until 2026-12-07 C and N were pooled over the bins with 2 n >= max n), read before the cycle is
counted (gate_keep). With every event confirmed every bin keeps (c = n), so conf None or
all True learns exactly as before. out["keep"]: each raw hit's verdict.

A cycle cut short (plan 4.7, 2026-12-08, a code review): a forward phase correction can start the next cycle before
this one's period is out. The cycle then collects up to half a bin before the next start (end_s, the span to it), and
only its heard bins learn and score: bin b with b x cycle_s / nb < end_s (heard_bins; nh). The bins at or after the next
start are neither hit nor miss for this cycle, and a kick there is the next cycle's alone. HEARD_ONLY False is the
mutant of before: the whole window, frames not yet heard learned as misses and an overlap's kick learned twice.

Phase 0 runs it on the owner's labelled kicks and snares; phase 2 on un-biased kick-band events.

The chip's storage (Q8Repetition): RhythmSignals keeps every count in Q8 (whole 1/256ths, uint16), so a division
truncates. q8() applies that after each division (the novelty quarter, the ceiling's halving, a remap's division), and
nowhere else: increments are whole cycles, so counts stay on the Q8 grid and the reference equals the chip exactly.
read() is the 1x's prediction of the coming cycle from the counts, as the studies place it. (Moved here from
cycle_choice_ref on 2026-12-08, when the cycle choice was removed: they are S3's.)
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
SLOT_P0 = (1, 4)       # a slot is tested while the memory's +-1-bin hit probability is below 1/4 (exact fraction)
SLOT_W_HIT = 7         # the CUSUM's integer weights: ln(1/2 / 1/4) : ln(3/4 / 1/2) = 1.71 ~ 7 : 4
SLOT_W_MISS = 4
SLOT_H = 29            # the alarm: above a one-bar fill on a beat cycle (4 x 7 = 28)
SAME_LOCK_BY_ID = True  # S3's same lock is S1's (no switch since; 2026-12-08); False: the value's (the defect, a mutant)
HEARD_ONLY = True      # a cycle cut short learns its heard bins only (2026-12-08; False: its whole window, the defect)
PEAK_MIN = 0.4         # read(): a predicted hit's p (M1's reading of a probability pattern, ceiling_study.PEAK_MIN)


class Lock(float):
    """S1's lock (in any unit) with its identity: sw, S1's switch count when it was in force (the chip's
    RhythmSignals::switches(); rhythm_xref.cycle_lock reads it from the trace), None where unknown. S1's lock follows its
    in-family decisions, so its value drifts with no lock change: S3's "same lock" is the same sw (Repetition.remap).
    Division keeps the identity (a lock in frames / FPS is the same lock in seconds)."""

    def __new__(cls, value: float, sw: int | None = None):
        obj = super().__new__(cls, value)
        obj.sw = sw
        return obj

    def __truediv__(self, other):
        return Lock(float(self) / other, self.sw)


def lock_id(lock) -> int | None:
    """The lock's identity (Lock.sw), None for a plain value."""
    return getattr(lock, "sw", None)


def lock_multiple(cycle_s: float, lock_s: float, family_tol: float = 0.04) -> float:
    """cycle_s's multiple of the lock (1/4, 1/2, 1, 2 or 4; rhythm_ref.same_family's test), 0.0 with no lock or off its
    family (RhythmSignals::lockMultiple)."""
    if not (lock_s and lock_s > 0 and cycle_s > 0):
        return 0.0
    hi, lo = max(cycle_s, lock_s), min(cycle_s, lock_s)
    for m in (1.0, 2.0, 4.0):
        if abs(hi - m * lo) <= family_tol * m * lo:
            return m if cycle_s >= lock_s else 1.0 / m
    return 0.0


def n_bins(cycle_s: float) -> int:
    """Bins of about BIN_S over the cycle, a multiple of 4, so a remap within a period family (x2, x4 either
    way) is an exact multiple or divisor of the old count."""
    return 4 * max(1, math.ceil(cycle_s / (4 * BIN_S)))


def heard_bins(span_s: float, cycle_s: float, nb: int) -> int:
    """The bins of a cycle heard before the next one began span_s after its start: bin b (centred b x cycle_s / nb from
    the start) when b x cycle_s < span_s x nb; all nb for a whole cycle (span_s >= cycle_s), and all nb with HEARD_ONLY
    False (the mutant). The chip counts it in integers (rhythm_signals_ref.heard)."""
    if not HEARD_ONLY or span_s >= cycle_s:
        return nb
    return sum(1 for b in range(nb) if b * cycle_s < span_s * nb)


def cycle_hits(times: np.ndarray, start: float, cycle_s: float, nb: int, end_s: float | None = None,
               nh: int | None = None) -> np.ndarray:
    """Hits in the cycle, each credited to its nearest bin, as a bool mask. The cycle collects from half a bin before
    its start to half a bin before its end: a kick just before the next start is the next cycle's bin 0, not this
    cycle's (a circular round put it here, one cycle early, and the next cycle saw a miss). end_s: the span to the next
    cycle's start when it began before this one's period was out (None: cycle_s); nh: the heard bins (heard_bins; None:
    from end_s). The cycle then ends at min(end_s, cycle_s), and a hit is kept only in a heard bin. HEARD_ONLY False
    collects the whole window (the mutant)."""
    half = cycle_s / nb / 2
    end = cycle_s if end_s is None or not HEARD_ONLY else min(cycle_s, end_s)
    if nh is None:
        nh = nb if end_s is None else heard_bins(end_s, cycle_s, nb)
    if not HEARD_ONLY:
        nh = nb
    t = np.asarray(times, float)
    t = t[(t >= start - half) & (t < start + end - half)]
    m = np.zeros(nb, bool)
    if len(t):
        b = np.clip(round_half_away((t - start) / cycle_s * nb), 0, nb - 1)
        m[b[b < nh]] = True
    return m


def round_half_away(x) -> np.ndarray:
    """C's lroundf, as the chip bins an event: half away from zero (numpy's round goes to even; 2026-12-07)."""
    x = np.asarray(x, float)
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(int)


def score(alpha: np.ndarray, beta: np.ndarray, hits: np.ndarray, tol: int = 1,
          nh: int | None = None) -> tuple[float, float, float]:
    """(repPred, IC, IC0) of one cycle's hit mask under the counts. repPred is nan when IC0 is 0. tol: the +-bins a
    hit may sit from the bin that expects it (1, S3's 32 ms bins; 0 for coarse bins such as 16th slots). nh: the heard
    bins (a cycle cut short by the next start; None: all): a bin after them scores no miss."""
    if tol not in (0, 1):
        raise ValueError(f"tol must be 0 or 1, not {tol}")
    p = (alpha + PRIOR) / (alpha + beta + 2 * PRIOR)
    r = (alpha.sum() + PRIOR) / (alpha.sum() + beta.sum() + 2 * PRIOR)
    q = np.maximum(np.maximum(np.roll(p, 1), p), np.roll(p, -1)) if tol else p
    covered = (hits | np.roll(hits, 1) | np.roll(hits, -1)) if tol else hits
    gap = ~covered
    if nh is not None:
        gap = gap & (np.arange(len(hits)) < nh)
    ic = float(-np.log2(q[hits]).sum() - np.log2(1.0 - p[gap]).sum())
    ic0 = float(-np.log2(r) * hits.sum() - np.log2(1.0 - r) * gap.sum())
    return (1.0 - ic / ic0 if ic0 > 0 else float("nan")), ic, ic0


def _exact_ints(*arrays: np.ndarray) -> tuple[list, int] | None:
    """The arrays as Python ints over one power-of-two denominator (counts are dyadic: whole cycles, the Q8 grid, or
    halvings and quarters of them), or None if they aren't representable within 2^-40."""
    for k in (0, 8, 16, 24, 32, 40):
        sc = float(1 << k)
        ok = all(np.all(np.asarray(a, float) * sc == np.round(np.asarray(a, float) * sc)) for a in arrays)
        if ok:
            return [[int(round(float(x) * sc)) for x in a] for a in arrays], 1 << k
    return None


def quiet_slots(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Slots the memory treats as quiet: pi_b = 1 - prod over j in b-1..b+1 (circular) of (beta_j + 1/2) / (alpha_j +
    beta_j + 1) below SLOT_P0, i.e. SLOT_P0 den x prod (beta_j + 1/2) > (den - num) x prod (n_j + 1), compared exactly
    (Python ints over the counts' common power-of-two denominator; Fractions if they have none)."""
    from fractions import Fraction
    num, den = SLOT_P0
    nb = len(alpha)
    ex = _exact_ints(alpha, beta)
    if ex is not None:
        (ai, bi), sc = ex
        q = [2 * b + sc for b in bi]                    # 2 sc (beta + 1/2)
        n = [2 * (a + b) + 2 * sc for a, b in zip(ai, bi)]   # 2 sc (alpha + beta + 1)
    else:
        q = [2 * Fraction(float(b)) + 1 for b in beta]
        n = [2 * (Fraction(float(a)) + Fraction(float(b))) + 2 for a, b in zip(alpha, beta)]
    out = np.zeros(nb, bool)
    for b in range(nb):
        js = ((b - 1) % nb, b, (b + 1) % nb)
        pq = q[js[0]] * q[js[1]] * q[js[2]]
        pn = n[js[0]] * n[js[1]] * n[js[2]]
        out[b] = den * pq > (den - num) * pn
    return out


def dilate(hits: np.ndarray) -> np.ndarray:
    """A hit within +-1 bin (circular): the slot's hit."""
    h = np.asarray(hits, bool)
    return h | np.roll(h, 1) | np.roll(h, -1)


def same_slot_twice(hits: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The hits the snap left beside a hit bin that expects a hit more (higher p, the snap's own test; circular): the
    snap would have moved each there but for that bin's own hit, so the cycle hit that bin's slot twice (A7: this
    cycle's kick at bin 0 and the next kick a bin early at the last bin, while the phase follows a displacement).
    S3's scoring credits such a hit to that bin (its +-1 tolerance); it is no evidence of a new slot."""
    h = np.asarray(hits, bool)
    p = np.asarray(p, float)
    return h & ((np.roll(h, 1) & (np.roll(p, 1) > p)) | (np.roll(h, -1) & (np.roll(p, -1) > p)))


def slot_step(g: np.ndarray, hits: np.ndarray, alpha: np.ndarray, beta: np.ndarray,
              h: int | None = None) -> tuple[np.ndarray, bool]:
    """One learned cycle of the new-slot CUSUM: the statistic after it (int) and whether it alarms (any slot at h or
    above; None: SLOT_H). hits: the cycle's hits as S3 learns them (snapped); alpha, beta: the counts before learning
    them. A hit beside a hit bin that expects a hit more is that bin's slot hit twice (same_slot_twice), not a new
    slot's hit."""
    h = SLOT_H if h is None else h
    quiet = quiet_slots(alpha, beta)
    p = (np.asarray(alpha, float) + PRIOR) / (np.asarray(alpha, float) + np.asarray(beta, float) + 2 * PRIOR)
    new = np.asarray(hits, bool) & ~same_slot_twice(hits, p)
    step = np.where(dilate(new), SLOT_W_HIT, -SLOT_W_MISS)
    g = np.where(quiet, np.maximum(0, np.asarray(g, int) + step), 0).astype(int)
    return g, bool((g >= h).any())


GATE_REF = "confirmed"   # the reference rate's bins: weighted by confirmed events ("busiest": before 2026-12-07)


def gate_keep(c, n) -> np.ndarray:
    """The kick gate per bin from whole counts c, n (module docstring), exact in integers: rho_j = (c_j + 1/2)/(n_j + 1)
    at least half rho* = (C2 + 1/2)/(N2 + 1), C2 = sum c_j^2, N2 = sum c_j n_j (each bin's rate weighted by its confirmed
    events: the rate a confirmed event's slot shows; plan 4.25 as redesigned 2026-12-07)."""
    c = [int(x) for x in c]
    n = [int(x) for x in n]
    if GATE_REF == "busiest":     # the rule until 2026-12-07 (the bins holding at least half the most events)
        nmax = max(n) if n else 0
        C = sum(ci for ci, ni in zip(c, n) if 2 * ni >= nmax)
        N = sum(ni for ni in n if 2 * ni >= nmax)
    else:
        C = sum(ci * ci for ci in c)
        N = sum(ci * ni for ci, ni in zip(c, n))
    return np.array([2 * (2 * ci + 1) * (N + 1) >= (ni + 1) * (2 * C + 1) for ci, ni in zip(c, n)], bool)


def snap_dest(hits: np.ndarray, p: np.ndarray, nh: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """snap(), with each raw hit's destination bin (dest[b] for a hit at b; -1 elsewhere). The destinations are read off
    snap()'s result (a hit stays, or moves one bin to a bin no hit held), so a replaced snap() is followed too. nh: the
    heard bins (snap())."""
    hits = np.asarray(hits, bool)
    out = snap(hits, p) if nh is None else snap(hits, p, nh)
    return snap_dest_from(hits, np.asarray(out, bool), p)


def snap_dest_from(hits: np.ndarray, out: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(out, each raw hit's destination) from a snapped mask, in the snap's own order: a hit stays where out holds it,
    else takes, of the neighbours that out holds, no hit held and no earlier hit took, the one that expects it more
    (higher p; a tie to b - 1, as snap() scans). When both neighbours end up held (the other taken by a later hit), the
    snap chose by p, so the first one alone would misread it."""
    hits = np.asarray(hits, bool)
    out = np.asarray(out, bool)
    nb = len(hits)
    dest = np.full(nb, -1, int)
    taken = set()
    for b in np.flatnonzero(hits):
        if out[b]:
            dest[b] = b
            continue
        for nbr in ((b - 1) % nb, (b + 1) % nb):
            if out[nbr] and not hits[nbr] and nbr not in taken and (dest[b] < 0 or p[nbr] > p[dest[b]]):
                dest[b] = nbr
        if dest[b] < 0:
            raise AssertionError(f"snap moved the hit at {b} more than one bin")
        taken.add(int(dest[b]))
    return out, dest


def cycle_conf(times: np.ndarray, flags, start: float, cycle_s: float, nb: int, end_s: float | None = None,
               nh: int | None = None) -> np.ndarray:
    """cycle_hits' bins of the events flagged confirmed (a bin is confirmed if any of its events is): the kick gate's
    conf, aligned with cycle_hits(times, start, cycle_s, nb, end_s, nh)."""
    t = np.asarray(times, float)
    f = np.asarray(flags, bool)
    return cycle_hits(t[f], start, cycle_s, nb, end_s, nh)


def snap(hits: np.ndarray, p: np.ndarray, nh: int | None = None) -> np.ndarray:
    """Hits jittered by one bin go to the bin that already expects them. Events sit on 16 ms frame times while cycle
    starts are fractional, so an event near a bin edge alternates between two neighbours and each would learn part of
    it (synthetic A1 after plan 4g). A hit in bin b moves to b-1 or b+1 when that neighbour isn't hit and expects a hit
    more than b: the bin score() credits it to (the max of p over b-1..b+1), so the memory learns the bin it scores
    with. No floor on p: a slot hit on half the cycles or fewer (a backbeat on a beat cycle) splits as a kick does, and
    with a floor (p > 0.5, until plan 10 item 7's fix) its halves never joined and fell below the reading's 0.4, so its
    prediction came and went with sub-frame shifts of the cycle starts. Ties stay; a pattern that moves two or more
    bins still migrates. nh: the heard bins of a cycle cut short by the next start (None: all); a hit never moves into
    a bin after them, which the cycle doesn't learn."""
    out = hits.copy()
    nb = len(hits)
    nh = nb if nh is None else nh
    for b in np.flatnonzero(hits):
        best, pb = b, p[b]
        for nbr in ((b - 1) % nb, (b + 1) % nb):
            if nbr < nh and not hits[nbr] and not out[nbr] and p[nbr] > pb:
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
    new_slot: bool | int = False   # the section reset on a new slot (module docstring; an int: its threshold h); off:
    #                                today's S3
    alpha: np.ndarray = field(init=False)
    beta: np.ndarray = field(init=False)
    g: np.ndarray = field(init=False)   # the new-slot CUSUM per bin (whole numbers)
    c: np.ndarray = field(init=False)   # the kick gate's slot counts per bin (whole events): confirmed ...
    n: np.ndarray = field(init=False)   # ... and all
    quiet_s: float = 0.0        # time since the last hit
    frozen_s: float = 0.0       # time spent frozen in this quiet stretch
    ema: float = float("nan")   # repPred's slow average
    below: int = 0              # consecutive scored cycles below ema - margin
    cycles_scored: int = 0
    last_alarm_bins: tuple = ()  # the slots of the last new-slot alarm (a diagnosis reads them)
    lock_s: float = 0.0         # the lock the cycle was set against (0: none; follow_lock)
    lock_k: float = 0.0         # the cycle's multiple of it (0: none)
    lock_sw: int | None = None  # its identity (Lock.sw; None: a plain value, compared by value)

    @property
    def slot_h(self) -> int:
        """The new-slot CUSUM's alarm threshold: SLOT_H for new_slot=True, else new_slot itself."""
        return SLOT_H if self.new_slot is True else int(self.new_slot)

    def __post_init__(self) -> None:
        self.alpha = np.zeros(self.nb)
        self.beta = np.zeros(self.nb)
        self.g = np.zeros(self.nb, int)
        self.c = np.zeros(self.nb, int)
        self.n = np.zeros(self.nb, int)

    @property
    def lam(self) -> float:
        return 1.0 if self.t_half_s is None else 0.5 ** (self.cycle_s / self.t_half_s)

    def step(self, hits: np.ndarray, conf: np.ndarray | None = None, nh: int | None = None) -> dict:
        """Score this cycle, then update. conf: the kick gate's per-bin confirmation (None: every event confirmed).
        nh: the heard bins of a cycle cut short by the next start (heard_bins; None: all): only they score and learn,
        the rest are neither hit nor miss. Returns {"rep": repPred or nan, "scored", "frozen", "novelty", "n", "keep",
        "score_hits"} (score_hits: the kept hits the cycle was scored on; None when frozen)."""
        out = {"rep": float("nan"), "scored": False, "frozen": False, "novelty": False, "reset": False,
               "new_slot": False, "n": float((self.alpha + self.beta).mean()), "keep": None, "score_hits": None}
        quiet = self.silence(bool(hits.any()), self.cycle_s)
        if quiet:
            out["frozen"], out["reset"] = True, quiet == "reset"
            return out
        raw = np.asarray(hits, bool)
        conf = np.ones(len(raw), bool) if conf is None else np.asarray(conf, bool)
        nh = len(raw) if nh is None or not HEARD_ONLY else int(nh)
        heard = np.arange(len(raw)) < nh

        def snapped():
            if self.tol:
                return snap_dest(raw, self.p(), nh) if nh < len(raw) else snap_dest(raw, self.p())
            return raw.copy(), np.where(raw, np.arange(len(raw)), -1)

        def verdicts(dest):
            keep_bin = gate_keep(self.c, self.n)          # before this cycle is counted
            keep_hit = np.zeros(len(raw), bool)
            for b in np.flatnonzero(raw):
                keep_hit[b] = keep_bin[dest[b]]
            return keep_bin, keep_hit
        # scored on its kept hits, the events the memory learns as hits, with the snap and the gate read on the counts
        # before this cycle (fixed 2026-12-08: every event was scored, so each gated one cost about 8.6 bits against
        # the miss learned for it and the gate drove repPred below 0 on steady tracks); a novelty cycle reads them
        # again below, on the quartered counts it is learned into
        _, dest0 = snapped()
        _, scored_hits = verdicts(dest0)
        out["score_hits"] = scored_hits
        if self.alpha.sum() + self.beta.sum() > 0 and raw.any():
            # a whole cycle calls score() as it always did (its replacements in the mutation tests take 4 arguments)
            rep, _, _ = (score(self.alpha, self.beta, scored_hits, self.tol) if nh >= len(raw)
                         else score(self.alpha, self.beta, scored_hits, self.tol, nh))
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
                    self.c //= 4
                    self.n //= 4
        hits, dest = snapped()
        if self.new_slot:
            g, _ = slot_step(self.g, hits, self.alpha, self.beta, self.slot_h)
            self.g = np.where(heard, g, self.g)   # a slot after the next start: neither hit nor miss
            alarm = bool((self.g >= self.slot_h).any())
            if alarm:
                self.last_alarm_bins = tuple(int(b) for b in np.flatnonzero(self.g >= self.slot_h))
                # a new slot: a new section; the cycle is learned into the fresh counts (snap against them moves
                # nothing: no bin's p exceeds 1/2)
                self.reset()
                out["reset"] = out["new_slot"] = True
                hits, dest = snapped()
        keep_bin, keep_hit = verdicts(dest)
        conf_l = np.zeros(len(raw), bool)
        for b in np.flatnonzero(raw):
            conf_l[dest[b]] = conf[b]
        out["keep"] = keep_hit
        learned = hits & keep_bin
        self.n = self.n + hits
        self.c = self.c + (hits & conf_l)
        lam = self.lam
        # the heard bins learn (all of them for a whole cycle); the rest keep their counts
        self.alpha = np.where(heard, lam * self.alpha + learned, self.alpha)
        self.beta = np.where(heard, lam * self.beta + ~learned, self.beta)
        over = (self.alpha + self.beta) > COUNT_CEIL
        self.alpha[over] *= 0.5
        self.beta[over] *= 0.5
        self.c[over] //= 2
        self.n[over] //= 2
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
        self.g = np.zeros(self.nb, int)
        self.c = np.zeros(self.nb, int)
        self.n = np.zeros(self.nb, int)
        self.ema, self.below = float("nan"), 0

    def p(self) -> np.ndarray:
        return (self.alpha + PRIOR) / (self.alpha + self.beta + 2 * PRIOR)

    def follow_lock(self, lock_s: float | None, family_tol: float = 0.04) -> None:
        """Record the lock this cycle was set against and the cycle's multiple of it (RhythmSignals::followLock): the
        callers that follow S1's lock call it wherever the cycle is set (formation, a remap or a reset)."""
        self.lock_s = lock_s if lock_s and lock_s > 0 else 0.0
        self.lock_k = lock_multiple(self.cycle_s, self.lock_s, family_tol)
        self.lock_sw = lock_id(lock_s)

    def remap(self, cycle_s: float, family_tol: float = 0.04, lock_s: float | None = None) -> str:
        """The locked cycle changed to cycle_s. Within a family (x2 or x4 longer or shorter) the counts follow
        the pattern exactly, keeping the evidence per second: a longer cycle has m times the bins and tiles the
        old counts divided by m; a shorter one has 1/m the bins, each the sum of the old cycle's m matching bins. Across families the counts reset (and the bin
        count is set afresh). Returns "same", "remap" or "reset".

        lock_s: S1's lock at the cycle's start (None: no lock). S3 follows the lock (plan 4.7): with the same lock as
        the one the old cycle was set against (follow_lock; within family_tol) m is the change of the cycle's multiple
        of the lock, so the counts reset only when the lock changes family. Otherwise (no lock, a lock change) m
        compares the new cycle with the old one, as it always did until 2026-12-07: in-family steps of up to 4% each
        then chained past the tolerance with the lock unchanged (A3, plan 11). The lock is recorded (follow_lock)."""
        how = self._remap(cycle_s, family_tol, lock_s)
        if how != "same":
            self.g = np.zeros(self.nb, int)     # the new-slot CUSUM restarts on the new bins
        self.follow_lock(lock_s, family_tol)
        return how

    def same_lock(self, lock_s: float, family_tol: float = 0.04) -> bool:
        """lock_s is the lock the cycle was set against: the same identity (Lock.sw: no S1 switch since; the chip's
        rule, RhythmSignals::s3Remap), or for plain values (no identity known) within family_tol of it. Until 2026-12-08
        the chip's rule was the value's: S1's lock drifts with its in-family decisions, the record moved with every
        remap, and the drift chained past the tolerance with no switch (reggaeton-fuego-lento's breakdown: 19.58
        recorded, then 20.38 frames, 4.1% off, reset the counts)."""
        if SAME_LOCK_BY_ID and lock_id(lock_s) is not None and self.lock_sw is not None:
            return lock_id(lock_s) == self.lock_sw
        hi, lo = max(lock_s, self.lock_s), min(lock_s, self.lock_s)
        return abs(hi - lo) <= family_tol * lo

    def _remap(self, cycle_s: float, family_tol: float, lock_s: float | None = None) -> str:
        old_nb, old_s = self.nb, self.cycle_s
        k_new = lock_multiple(cycle_s, lock_s or 0.0, family_tol)
        if k_new and self.lock_k and self.same_lock(lock_s, family_tol):
            m = k_new / self.lock_k             # a power of two, exact
            m = m if m in (1.0, 2.0, 4.0, 0.5, 0.25) else None
        else:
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
            self.c, self.n = np.tile(self.c, k) // k, np.tile(self.n, k) // k
        else:
            k = int(round(1 / m))
            self.nb = old_nb // k
            # Each new position was observed k times per old cycle: the counts add (p averages by weight).
            self.alpha = self.alpha.reshape(k, self.nb).sum(axis=0)
            self.beta = self.beta.reshape(k, self.nb).sum(axis=0)
            self.c = self.c.reshape(k, self.nb).sum(axis=0)
            self.n = self.n.reshape(k, self.nb).sum(axis=0)
            self._ceil_summed()
        return "remap"

    def _ceil_summed(self) -> None:
        """A summed bin over COUNT_CEIL halves (p unchanged) until it isn't, as RhythmSignals' remap does: up to four
        bins add, so one halving at the next step() could leave it over (2 s -> 0.5 s at 180 a bin is 720)."""
        while True:
            over = (self.alpha + self.beta) > COUNT_CEIL
            if not over.any():
                return
            self.alpha, self.beta = np.where(over, self.alpha * 0.5, self.alpha), np.where(over, self.beta * 0.5, self.beta)
            self.c, self.n = np.where(over, self.c // 2, self.c), np.where(over, self.n // 2, self.n)   # the gate's


def q8(x):
    """The chip's Q8 storage after a division: down to whole 1/256ths (x * 256 is exact in float64)."""
    return np.floor(np.asarray(x, float) * 256.0) / 256.0


def prob(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + PRIOR) / (a + b + 2 * PRIOR)


def read(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Predicted hits of a circular pattern of counts: learned as a hit (a > 0), >= left, > right, p >= PEAK_MIN. A bin
    seen only as misses is never predicted (since 2026-12-08: a novelty quarter or a x4 remap could take its b to 1/4
    or less, p = 0.5 / (b + 1) >= 0.4)."""
    p = prob(np.asarray(a, float), np.asarray(b, float))
    learned = np.asarray(a) > 0
    return learned & (p >= np.roll(p, 1)) & (p > np.roll(p, -1)) & (p >= PEAK_MIN)


class Q8Repetition(Repetition):
    """S3's reference with the chip's Q8 storage as a separate rounding step: every division truncates to whole
    1/256ths (RhythmSignals keeps uint16 Q8 counts and divides them as integers). Repetition's own updates are
    unchanged; this floors after them. Exact: floor((x + c) / 2) = floor((floor(x) + c) / 2) for whole c, so flooring
    once after an update equals the chip's flooring at each division within it. A remap to a shorter cycle halves a
    summed bin while it is over the ceiling (Repetition._ceil_summed), here on the Q8 counts with each halving floored,
    as RhythmSignals does."""

    def step(self, hits, conf=None, nh=None):
        o = super().step(hits, conf, nh)
        self.alpha, self.beta = q8(self.alpha), q8(self.beta)
        return o

    def _ceil_summed(self):
        a, b = q8(self.alpha), q8(self.beta)
        while True:
            over = a + b > COUNT_CEIL
            if not over.any():
                break
            a, b = np.where(over, q8(a * 0.5), a), np.where(over, q8(b * 0.5), b)
            self.c, self.n = np.where(over, self.c // 2, self.c), np.where(over, self.n // 2, self.n)   # the gate's
        self.alpha, self.beta = a, b

    def remap(self, cycle_s, family_tol=0.04, lock_s=None):
        how = super().remap(cycle_s, family_tol, lock_s)
        self.alpha, self.beta = q8(self.alpha), q8(self.beta)
        return how
