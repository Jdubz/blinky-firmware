"""L1 for the two-cycle memory's form (b), the pattern-sequence table (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.18):
known answers on synthetic cycle sequences, run on the reference (pattern_sequence_ref.py: M1's BarSequence with
S3's rules), every expected value derived here from the sequence itself. tests/unit/test_rhythm_signals.cpp runs the
same cases on the chip's code; test_pattern_sequence_parity.py checks the C++ against this reference.

Each check returns its failures, so the mutants (plan 3.3: named wrong variants kept as must-fail cases) run through
the same checks and must fail at least one.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pattern_sequence_ref as R
import repetition as REP

BAR_S = 4 * 60 / 124          # A11's bar at 124 BPM
NB = REP.n_bins(BAR_S)        # 64 bins of ~30 ms
STEP = NB // 16               # bins per 16th


def bar(*steps: int, nb: int = NB) -> np.ndarray:
    m = np.zeros(nb, bool)
    m[[s * (nb // 16) for s in steps]] = True
    return m


A11_A, A11_B = bar(0, 8, 10), bar(0, 3, 8)       # synth.TWO_BAR's kicks: bar 2 moves step 10 to step 3
BREAK, FILL = bar(0, 6, 10), bar(0)               # A5: breakbeat kicks, the fill bar's kicks (synth.FILL)
FOUR = bar(0, 4, 8, 12)
EMPTY = np.zeros(NB, bool)


def predicted(p: np.ndarray) -> np.ndarray:
    """M1's reading of a probability pattern (pattern_loss_study.peaks at ceiling_study.PEAK_MIN) as a bin mask."""
    import ceiling_study as CS
    from pattern_loss_study import peaks
    m = np.zeros(len(p), bool)
    m[peaks(p, CS.PEAK_MIN)] = True
    return m


def f_of(pred: np.ndarray, hits: np.ndarray) -> float:
    """F at +-1 bin, derived here: every hit of these patterns is at least 3 bins from the next, so a prediction
    meets a hit when they are within one bin."""
    ph, hh = list(np.flatnonzero(pred)), list(np.flatnonzero(hits))
    m = sum(1 for h in hh if any(min(abs(h - q), len(hits) - abs(h - q)) <= 1 for q in ph))
    return 2 * m / (len(ph) + len(hh)) if ph or hh else 1.0


# --- implementations: the reference and its mutants ---------------------------------------------------------------


class Ref(R.FixedCycle):
    pass


class NoPredecessor(R.FixedCycle):
    """The table ignores which pattern came last: the next cycle is the stored patterns' overall mixture."""

    def __init__(self, nb, cycle_s):
        super().__init__(nb, cycle_s)
        t = self.table

        def weights(h=1):
            if t.bs.prev is None:
                return None
            n = np.array([b[0] + a[0] for a, b in zip(t.bs.alpha, t.bs.beta)])   # cycles learned per pattern
            return (n + 0.5) / (n.sum() + 0.5 * len(n))
        t.weights = weights
        t.predict = lambda h=1: (None if weights() is None else
                                 np.sum([w * p for w, p in zip(weights(), t.bs.protos())], axis=0))
        t.bs.predict = lambda: t.predict(1)


class AliasesOnto1x(R.FixedCycle):
    """The table's prediction is S3's own 1x counts (no sequence at all)."""

    def __init__(self, nb, cycle_s):
        super().__init__(nb, cycle_s)
        self.table.predict = lambda h=1: self.rep.p() if self.table.bs.prev is not None else None
        self.table.bs.predict = lambda: self.table.predict(1)


class SeesItsCycle(R.FixedCycle):
    """Learns the cycle before predicting it (look-ahead)."""

    def step(self, hits, conf=None):
        self._seen = np.asarray(hits, bool)
        return super().step(hits, conf)

    def predict_for(self, hits, h=1):
        t = R.TableRef(self.table.bs.nb, self.table.bs.bar_s)
        t.bs = __import__("copy").deepcopy(self.table.bs)
        t.learn(np.asarray(hits, bool))
        return t.predict(h)


class TiesToTable(R.FixedCycle):
    """Ties go to the table, not to the shorter hypothesis."""

    def __init__(self, nb, cycle_s):
        super().__init__(nb, cycle_s)
        t = self.table
        orig = t.choose

        def choose(rep1, rep_ps, novelty):
            orig(rep1, rep_ps, novelty)
            t.choice = 2 if t.sum_ps >= t.sum1 - R.CHOICE_TIE and (t.sum_ps or t.sum1) else t.choice
        t.choose = choose


class NoCrossFamilyReset(R.FixedCycle):
    """A cross-family change of cycle keeps the stored patterns and the table."""

    def remap(self, cycle_s):
        how = self.rep.remap(cycle_s)
        if how == "remap":
            self.table.remap(cycle_s)
        return how


class TableKeptOnRemap(R.FixedCycle):
    """A remap within the family keeps the table and the chain."""

    def remap(self, cycle_s):
        table, prev = self.table.bs.table.copy(), self.table.bs.prev
        how = super().remap(cycle_s)
        if how == "remap":
            self.table.bs.table, self.table.bs.prev = table, prev
        return how


class NoCeiling(R.FixedCycle):
    def __init__(self, nb, cycle_s):
        super().__init__(nb, cycle_s)
        t = self.table

        def learn(hits, keep=None):
            j = t.bs.learn(hits, keep)
            return -1 if j is None else j
        t.learn = learn


class LearnsWhileFrozen(R.FixedCycle):
    """The table learns the cycles S3 freezes (empty cycles past 2 s of silence)."""

    def step(self, hits, conf=None):
        out = super().step(hits, conf)
        if out["frozen"] and not out["reset"]:
            out["j"] = self.table.learn(np.asarray(hits, bool))
            out.update(stored=self.table.stored)
        return out


def _patched(attrs: dict):
    """A FixedCycle whose every step runs with ceiling_study's attributes patched (a module-level rule changed)."""
    import ceiling_study as CS

    class Patched(R.FixedCycle):
        def step(self, hits, conf=None):
            old = {k: getattr(CS, k) for k in attrs}
            for k, v in attrs.items():
                setattr(CS, k, v)
            try:
                return super().step(hits, conf)
            finally:
                for k, v in old.items():
                    setattr(CS, k, v)
    return Patched


def _circular_bin_f(hits, pred):
    hb, pb = list(np.flatnonzero(hits)), set(int(x) for x in np.flatnonzero(pred))
    if not hb and not pb:
        return 1.0
    n, used, m = len(hits), set(), 0
    for b in hb:
        for d in (0, -1, 1):
            q = (b + d) % n
            if q in pb and q not in used:
                used.add(q)
                m += 1
                break
    return 2 * m / (len(hb) + len(pb))


def _circular_snap_dest(hits, p):
    out = REP.snap(np.asarray(hits, bool), np.asarray(p, float))
    return REP.snap_dest_from(hits, out, p)


class LearnsRawHits(R.FixedCycle):
    """The table learns every hit, ignoring the kick gate's verdicts (as before 2026-12-07)."""

    def __init__(self, nb, cycle_s):
        super().__init__(nb, cycle_s)
        orig = self.table.learn
        self.table.learn = lambda hits, keep=None: orig(hits, None)


MUTANTS = {
    "founds_any_outlier": _patched({"PS_ADMIT": False}),
    "never_replaces": _patched({"PS_EVICT": False}),
    "circular_match": _patched({"bin_f": _circular_bin_f}),
    "circular_snap": _patched({"_segment_snap_dest": _circular_snap_dest}),
    "learns_raw_hits": LearnsRawHits,
    "no_predecessor": NoPredecessor,
    "aliases_onto_1x": AliasesOnto1x,
    "sees_its_cycle": SeesItsCycle,
    "ties_to_table": TiesToTable,
    "no_cross_family_reset": NoCrossFamilyReset,
    "table_kept_on_remap": TableKeptOnRemap,
    "no_ceiling": NoCeiling,
    "learns_while_frozen": LearnsWhileFrozen,
}


def prediction(model, h=1, next_hits=None):
    """What the model predicts for the coming cycle (SeesItsCycle peeks at it)."""
    if isinstance(model, SeesItsCycle) and next_hits is not None:
        return model.predict_for(next_hits, h)
    return model.predict(h)


# --- checks (each returns its failures) ---------------------------------------------------------------------------


def abab_closed_form(n_cycles: int) -> list[tuple[float, float]]:
    """repPred of S3's 1x counts and of the table on cycle i of A B A B (A11's kicks, bar cycle), derived from the
    counts alone (the table's repPred nan where it has no prediction). S3 learns every cycle: before cycle i, steps 0
    and 8 hit i times, A's step 10 ceil(i/2), B's step 3 floor(i/2), every other bin 0 (no snap: no hit has a neighbour
    above it). The table (founding revised 2026-12-07: a pattern is founded when it is seen twice): cycles 0 and 1 are
    held as outliers (nothing learned, no chain); cycle 2 founds A from cycles 0 and 2, cycle 3 founds B from 1 and 3,
    so before cycle i >= 4 A has learned ceil(i/2) cycles and B floor(i/2), each without a miss on its bins. The chain
    starts at cycle 2: before cycle 3 only A is stored (weight 1); before an odd i >= 5 the table has seen (i - 1)/2 - 1
    A->B transitions, before an even i >= 4, i/2 - 2 B->A, each weight (t + 0.5) / (t + 0.5 K). Both are scored as
    repPred against S3's base rate r = (3i + 0.5) / (64i + 1): each of the 3 hits at p of its bin (its neighbours are
    lower), the bins more than one bin from a hit as gaps (55 for S3's circular tolerance; 56 for the table's, inside the
    bar since 2026-12-07)."""
    nb = NB
    a_bins, b_bins = {0, 8 * STEP, 10 * STEP}, {0, 3 * STEP, 8 * STEP}
    out = []
    for i in range(1, n_cycles):
        hits = a_bins if i % 2 == 0 else b_bins
        near = {(h + d) % nb for h in hits for d in (-1, 0, 1)}
        gaps = [b for b in range(nb) if b not in near]
        near_t = {h + d for h in hits for d in (-1, 0, 1) if 0 <= h + d < nb}   # the table's tolerance: inside the bar
        gaps_t = [b for b in range(nb) if b not in near_t]                      # (bin 63 is a gap beside bin 0's hit)
        r = (3 * i + 0.5) / (64 * i + 1)

        def p1(b):
            a = i if b in (0, 8 * STEP) else (i + 1) // 2 if b == 10 * STEP else i // 2 if b == 3 * STEP else 0
            return (a + 0.5) / (i + 1)
        n_a, n_b = (i + 1) // 2, (i // 2 if i >= 4 else 0)

        def p_pat(bins, n, b):
            return (n + 0.5) / (n + 1) if b in bins else 0.5 / (n + 1)
        if i < 3:
            w_a = w_b = None
        elif n_b == 0:
            w_a, w_b = 1.0, 0.0
        elif i % 2 == 1:
            t = (i - 1) // 2 - 1
            w_b = (t + 0.5) / (t + 1)
            w_a = 1 - w_b
        else:
            t = i // 2 - 2
            w_a = (t + 0.5) / (t + 1)
            w_b = 1 - w_a

        def pm(b):
            return w_a * p_pat(a_bins, n_a, b) + (w_b * p_pat(b_bins, n_b, b) if n_b else 0.0)
        rep = []
        for p, g in ((p1, gaps), (pm, gaps_t)):
            if p is pm and w_a is None:
                rep.append(float("nan"))
                continue
            ic0 = -math.log2(r) * 3 - math.log2(1 - r) * len(g)
            ic = -sum(math.log2(p(b)) for b in hits) - sum(math.log2(1 - p(b)) for b in g)
            rep.append(1 - ic / ic0)
        out.append((rep[0], rep[1]))
    return out


def check_abab(cls) -> list[str]:
    """A B A B (A11's kicks on a bar cycle). The table predicts exactly the next bar's kicks (F 1) from the 6th cycle
    (cycle 5: B founded at cycle 3, the first A->B transition then), and after the run's last B gives A the weight
    (t + 0.5) / (t + 1), t its B->A transitions; S3's 1x counts hold the shared kicks (steps 0, 8) at p ~ 1 and each
    moved kick at ~0.5, which M1's 0.4 reads as 4 kicks in every bar: F 6/7. The choice follows plan 4.18's rule
    (repPred summed over the cycles both scored, ties to 1x), and both repPreds and the cycle where the table's sum first
    passes S3's are derived in closed form (abab_closed_form)."""
    f = []
    m = cls(NB, BAR_S)
    n = 100
    derived = abab_closed_form(n)
    s1 = sp = 0.0
    want_at = None
    for i, (r1, rp) in enumerate(derived, start=1):
        if not math.isnan(rp):
            s1, sp = s1 + r1, sp + rp
        if want_at is None and sp > s1 + R.CHOICE_TIE:
            want_at = i
    chosen_at = None
    for i in range(n):
        nxt = A11_A if i % 2 == 0 else A11_B
        if i >= 3:
            p_tab = prediction(m, 1, nxt)
            if p_tab is None:
                f.append(f"no table prediction at cycle {i}")
            elif i >= 5 and f_of(predicted(p_tab), nxt) != 1.0:
                f.append(f"table F at cycle {i}: {f_of(predicted(p_tab), nxt):.3f} (want 1)")
            if i >= 8:
                f1 = f_of(predicted(m.rep.p()), nxt)
                if abs(f1 - 6 / 7) > 1e-12:
                    f.append(f"1x F at cycle {i}: {f1:.4f} (want 6/7)")
        o = m.step(nxt)
        if i >= 1:
            r1, rp = derived[i - 1]
            if abs(o["rep"] - r1) > 1e-9 or not (abs(o["ps"] - rp) <= 1e-9 or (math.isnan(rp) and math.isnan(o["ps"]))):
                f.append(f"cycle {i}: repPred 1x {o['rep']:.6f} table {o['ps']:.6f} (derived {r1:.6f}, {rp:.6f})")
        if o["choice"] == 2 and chosen_at is None:
            chosen_at = i
        if chosen_at is not None and o["choice"] != 2:
            f.append(f"table chosen at {chosen_at} but not at {i}")
    if chosen_at != want_at:
        f.append(f"table chosen at cycle {chosen_at} (derived {want_at})")
    t_ba = (n - 2) // 2 - 1          # B->A transitions: the A cycles 4, 6, ..., n - 2
    w = m.table.weights(1)
    want_a = (t_ba + 0.5) / (t_ba + 1)
    if w is None or m.table.stored != 2 or abs(w[0] - want_a) > 1e-12:
        f.append(f"after B: weights {w} stored {m.table.stored} (want A {want_a})")
    w2 = m.table.weights(2)
    if w2 is None or not w2[1] > 0.9:
        f.append(f"horizon 2 after B: {w2} (want B)")
    return f[:6]


def check_abac(cls) -> list[str]:
    """A B A C (M1's PS L0, plan 4.13), with the founding of 2026-12-07: A is founded at cycle 2 (from cycles 0 and 2),
    C's first cycle (3) is an outlier held while B's first still is, and joins its nearest pattern, A, so cycles 3 and
    4 both follow an A (two A->A transitions); B is founded at cycle 5 and C at cycle 7. 81 cycles end on A (i = 80):
    row A holds 19 A->B, 19 A->C and the two A->A, so B and C each get (19 + 0.5) / (40 + 1.5) (0.5 per cell over the 3
    stored patterns), both -> 0.5; after B (19 B->A), A gets (19 + 0.5) / (19 + 1.5) -> 1."""
    f = []
    B2, C2 = bar(0, 4, 12), bar(0, 6, 14)
    m = cls(NB, BAR_S)
    seq = [A11_A, B2, A11_A, C2]
    for i in range(81):
        m.step(seq[i % 4])
    w = m.table.weights(1)
    if w is None or m.table.stored != 3:
        return [f"stored {m.table.stored}, weights {w}"]
    want = (19 + 0.5) / (40 + 1.5)
    if abs(w[1] - want) > 1e-12 or abs(w[2] - want) > 1e-12:
        f.append(f"after A: B {w[1]:.6f}, C {w[2]:.6f} (want {want:.6f} each)")
    m.step(B2)
    w = m.table.weights(1)
    want_a = (19 + 0.5) / (19 + 0.5 * 3)   # the row's 0.5 per cell over the 3 stored patterns
    if abs(w[0] - want_a) > 1e-12:
        f.append(f"after B: A {w[0]:.6f} (want {want_a:.6f})")
    return f


def check_steady_ties_to_1x(cls) -> list[str]:
    """One steady pattern on a bar cycle: the first cycle is held, the second founds the one stored pattern from both,
    learned exactly as S3's counts, so from the third the table's mixture (weight 1) is S3's p. Off the bar's edges
    (kicks on steps 2, 6, 10, 14) its repPred equals S3's on every cycle: a tie, which goes to 1x on every cycle. With a
    kick on bin 0 (A1's four on the floor) the table scores that p with the tolerance inside the bar (bin 63 beside
    the kick is a gap; S3's is circular; equal until 2026-12-07): pattern_sequence_ref.mixture_rep, and 1x again."""
    f = []
    for pat, tie in ((bar(2, 6, 10, 14), True), (FOUR, False)):
        m = cls(NB, BAR_S)
        for i in range(100):
            p1, r = m.rep.p(), R.base_rate(m.rep)
            o = m.step(pat)
            if m.table.stored != (1 if i >= 1 else 0):
                f.append(f"cycle {i}: stored {m.table.stored}")
            want = o["rep"] if tie else R.mixture_rep(p1, r, pat)
            if i >= 2 and not math.isnan(o["rep"]) and not abs(o["ps"] - want) <= 1e-12:
                f.append(f"cycle {i}: table repPred {o['ps']} (want {want}{', the tie' if tie else ''})")
            if o["choice"] != 1:
                f.append(f"cycle {i}: choice {o['choice']} (want 1x)")
    return f[:5]


def check_fills(cls) -> list[str]:
    """A5's kicks: breakbeat bars with a kick-only fill bar (step 0) every 8th bar. Neither hypothesis resets (no
    silence, one family), the fill founds its own pattern, and a fill doesn't make the table win: S3 scores the bar
    after a fill as well as the table does, and the fill bar's extra misses cost both. 1x is chosen on every cycle."""
    f = []
    m = cls(NB, BAR_S)
    n_prev = 0.0
    for i in range(200):
        o = m.step(FILL if i % 8 == 7 else BREAK)
        if o["reset"]:
            f.append(f"cycle {i}: reset")
        n = float((m.rep.alpha + m.rep.beta).mean())
        if i > 0 and not n >= min(n_prev, REP.COUNT_CEIL / 2):
            f.append(f"cycle {i}: S3's counts fell {n_prev} -> {n}")
        n_prev = n
        if o["choice"] != 1:
            f.append(f"cycle {i}: choice {o['choice']} (want 1x)")
    if m.table.stored != 2:
        f.append(f"stored {m.table.stored} (want 2: the bar and the fill)")
    return f[:5]


def check_causality(cls) -> list[str]:
    """The prediction for cycle n + 1 depends only on cycles up to n: two sequences that differ only from cycle n + 1
    on give the same predictions up to it (M1's L0 causality case)."""
    rng = np.random.default_rng(3)
    pats = [A11_A, A11_B, BREAK, FOUR]
    ks = rng.integers(0, 4, 30)
    seq = [pats[k] for k in ks]
    alt = seq[:20] + [pats[(k + 1) % 4] for k in ks[20:]]
    out = []
    for s in (seq, alt):
        m = cls(NB, BAR_S)
        preds = []
        for i in range(21):
            p = prediction(m, 1, s[i])
            preds.append(None if p is None else p.copy())
            m.step(s[i])
        out.append(preds)
    bad = [i for i, (a, b) in enumerate(zip(*out)) if (a is None) != (b is None) or (a is not None and not np.array_equal(a, b))]
    return [f"predictions differ at cycles {bad}"] if bad else []


def check_remap(cls) -> list[str]:
    """S3's remap within the family: a beat cycle's patterns follow it to the bar (x4) exactly as S3's counts do (each
    bar bin tiles its beat bin, the counts divided by 4: repetition.Repetition.remap), and back (x1/4: each beat bin
    sums the bar's 4 matching bins). The table's transitions were between beat cycles: it and the chain restart, and
    the choice starts a new section."""
    f = []
    beat_s = BAR_S / 4
    nb = REP.n_bins(beat_s)
    on, off = np.zeros(nb, bool), np.zeros(nb, bool)
    on[0] = True
    m = cls(nb, beat_s)
    for i in range(24):
        m.step(on if i % 2 == 0 else off)   # kick every other beat: the table holds the alternation
    before = [(a.copy(), b.copy()) for a, b in zip(m.table.bs.alpha, m.table.bs.beta)]
    if m.remap(BAR_S) != "remap":
        return ["x4 not a remap"]
    t = m.table
    for (a, b), a2, b2 in zip(before, t.bs.alpha, t.bs.beta):
        if not (np.array_equal(a2, np.tile(a, 4) / 4) and np.array_equal(b2, np.tile(b, 4) / 4)):
            f.append("x4: stored pattern not tiled / 4")
    if t.bs.table.any() or t.bs.prev is not None or t.choice != 1 or t.sum1 or t.sum_ps:
        f.append(f"x4: table {t.bs.table.sum()}, chain {t.bs.prev}, choice {t.choice} (want all restarted)")
    tiled = [(a.copy(), b.copy()) for a, b in zip(t.bs.alpha, t.bs.beta)]
    if m.remap(beat_s) != "remap":
        return f + ["x1/4 not a remap"]
    for (a, b), a2, b2 in zip(tiled, t.bs.alpha, t.bs.beta):
        if not (np.allclose(a2, a.reshape(4, nb).sum(axis=0)) and np.allclose(b2, b.reshape(4, nb).sum(axis=0))):
            f.append("x1/4: stored pattern not the sum of the bar's 4 beat slices")
    return f


def check_cross_family_reset(cls) -> list[str]:
    """A change of cycle outside the family (x3/2) resets S3's counts, the stored patterns and the table."""
    m = cls(NB, BAR_S)
    for i in range(10):
        m.step(A11_A if i % 2 == 0 else A11_B)
    how = m.remap(BAR_S * 1.5)
    t = m.table
    if how != "reset" or t.stored != 0 or t.bs.table.any() or t.bs.prev is not None:
        return [f"x3/2: {how}, stored {t.stored}, table {t.bs.table.sum()}, chain {t.bs.prev} (want all reset)"]
    return []


def check_silence(cls) -> list[str]:
    """S3's clock: the first empty cycles are learned (missed hits) until 2 s without kicks; from then the cycles are
    frozen: nothing learned, the chain kept. 30 s frozen resets everything; 20 s doesn't. Cycles of BAR_S (1.935 s):
    the 1st empty cycle is quiet 1.935 s (learned), the 2nd 3.87 s (frozen), and the reset comes on the empty cycle
    whose frozen time reaches 30 s."""
    f = []
    for silent_s, want_reset in ((20.0, False), (35.0, True)):
        m = cls(NB, BAR_S)
        for i in range(10):
            m.step(A11_A if i % 2 == 0 else A11_B)
        m.step(EMPTY)                                     # learned: 1.935 s < 2 s
        snap = ([a.copy() for a in m.table.bs.alpha], m.table.bs.table.copy(), m.table.bs.prev, m.table.stored)
        n_empty = int(silent_s // BAR_S)
        reset = False
        for _ in range(n_empty - 1):
            o = m.step(EMPTY)
            reset |= o["reset"]
            if not reset and (m.table.stored != snap[3] or m.table.bs.prev != snap[2]
                              or not np.array_equal(m.table.bs.table, snap[1])
                              or any(not np.array_equal(a, b) for a, b in zip(m.table.bs.alpha, snap[0]))):
                f.append(f"{silent_s} s: the table changed while frozen")
                break
        frozen_s = (n_empty - 1) * BAR_S
        derived_reset = frozen_s >= REP.FREEZE_MAX_S + 0.0 and True
        if want_reset != derived_reset:
            f.append(f"test setup: {silent_s} s gives frozen {frozen_s:.1f} s")
        if reset != want_reset or (want_reset and m.table.stored != 0):
            f.append(f"{silent_s} s: reset {reset}, stored {m.table.stored} (want reset {want_reset})")
    return f


def check_ceiling(cls) -> list[str]:
    """10,000 cycles of one pattern whose 4th kick is hit 3 cycles in 4 (it still joins: F 6/7 against the pattern's
    4 predicted kicks). No stored pattern's alpha + beta and no table row ever exceeds the ceiling. Halving keeps the
    ratio alpha / (alpha + beta): 1 exactly at the bins always hit, 0 at the bins never hit, and the mixed bin within
    one cycle's evidence of 0.75 (2 / (ceiling / 2)), as S3's ceiling test (test_repetition.py); p stays within
    0.5 / (n + 1) of the ratio (halving doubles the prior's weight)."""
    f = []
    m = cls(NB, BAR_S)
    halved = 0
    mixed = 12 * STEP
    for i in range(10000):
        h = FOUR.copy()
        if i % 4 == 3:
            h[mixed] = False
        n_before = m.table.bs.alpha[0][0] + m.table.bs.beta[0][0] if m.table.stored else 0.0
        m.step(h)
        if not m.table.stored:      # the first cycle is held as an outlier (founding since 2026-12-07)
            continue
        a, b = m.table.bs.alpha[0], m.table.bs.beta[0]
        n = a[0] + b[0]
        halved += n < n_before
        if np.any(a + b > REP.COUNT_CEIL) or np.any(m.table.bs.table.sum(axis=1) > REP.COUNT_CEIL):
            f.append(f"cycle {i}: over the ceiling ({n}, table {m.table.bs.table.sum(axis=1)})")
            break
        p = (a + 0.5) / (a + b + 1)
        if np.any(np.abs(p - a / (a + b)) > 0.5 / (n + 1) + 1e-12):
            f.append(f"cycle {i}: p strayed from the ratio by more than 0.5 / (n + 1)")
            break
    a, b = m.table.bs.alpha[0], m.table.bs.beta[0]
    ratio = a / (a + b)
    pure = [i for i in range(NB) if i != mixed]
    want = np.where(FOUR, 1.0, 0.0)
    if halved == 0:
        f.append("never halved")
    if not np.array_equal(ratio[pure], want[pure]):
        f.append("a pure bin's ratio moved")
    if abs(ratio[mixed] - 0.75) > 2.0 / (REP.COUNT_CEIL / 2):
        f.append(f"the mixed bin's ratio {ratio[mixed]:.4f} (want 0.75 within one cycle)")
    if m.table.stored != 1:
        f.append(f"stored {m.table.stored} (want 1)")
    return f


def check_noise_founds_nothing(cls) -> list[str]:
    """A B alternation (A11's bars) with one false event on each of the B cycles 3, 5, 7 and 9, each at its own step
    (13, 5, 15, 1: far from each other and from B's kicks), then clean. Founding since 2026-12-07: A is founded at cycle
    2, B at cycle 3 (B + 13 matches the held B of cycle 1 at F 0.8); B + 5, B + 15 and B + 1 match no stored pattern at
    0.8 (F 2/3 against B's 0, 3, 8 and 13) nor each other (F 1/2), so each is held and joins B, its nearest. Two
    patterns are stored from cycle 3 on, and on the clean tail (from cycle 30) the table predicts each bar exactly.
    Founding at once (before 2026-12-07) fills the slots with B + 13, B + 5 ... (cycles 3-7)."""
    f = []
    m = cls(NB, BAR_S)
    extra = {3: 13, 5: 5, 7: 15, 9: 1}
    for i in range(60):
        h = (A11_A if i % 2 == 0 else A11_B).copy()
        if i in extra:
            h[extra[i] * STEP] = True
        nxt = A11_A if i % 2 == 0 else A11_B
        if i >= 30:
            p = prediction(m, 1, nxt)
            if p is None or f_of(predicted(p), nxt) != 1.0:
                f.append(f"cycle {i}: table F {None if p is None else f_of(predicted(p), nxt)} (want 1)")
        m.step(h)
        if i >= 3 and m.table.stored != 2:
            f.append(f"cycle {i}: stored {m.table.stored} (want 2)")
    return f[:5]


def check_a_new_section_replaces_the_least_used(cls) -> list[str]:
    """Three sections of 30 bars, each an alternation of two patterns of its own (A B, C D, E F, every pair below F 0.8).
    A to D fill the 4 slots. E (cycle 62) and F (cycle 63) are seen twice and replace the patterns matched least
    recently: A, last matched at cycle 28, then B, at cycle 29 (E's and F's first bars join a nearest pattern as outliers,
    which isn't a match); C and D were matched at cycles 58 and 59. On the last 20 bars the table predicts each E and F
    bar exactly, from slots 0 and 1. Never replacing (before 2026-12-07), E and F join the nearest of A to D and are
    never stored."""
    f = []
    pats = [(A11_A, A11_B), (bar(0, 4, 12), bar(0, 6, 14)), (bar(2, 10), bar(5, 9, 13))]
    m = cls(NB, BAR_S)
    for i in range(90):
        nxt = pats[i // 30][i % 2]
        if i >= 70:
            p = prediction(m, 1, nxt)
            if p is None or f_of(predicted(p), nxt) != 1.0:
                f.append(f"cycle {i}: table F {None if p is None else f_of(predicted(p), nxt)} (want 1)")
        m.step(nxt)
    if m.table.stored != 4:
        f.append(f"stored {m.table.stored}")
    else:
        for slot, want in ((0, pats[2][0]), (1, pats[2][1])):
            if not np.array_equal(predicted(m.table.bs.protos()[slot]), want):
                f.append(f"slot {slot} does not hold the new section's pattern")
    return f[:5]


def check_snap_and_match_inside_the_cycle(cls) -> list[str]:
    """A pattern with kicks on bins 63 and 32 (10 bars), then a bar with kicks on bins 0 and 32. Bin 0 is a bar away
    from bin 63 in time (the next bar's pattern follows this one), so the bar matches the pattern at F 1/2 (only 32
    meets 32), not F 1: an outlier, held, and joins its nearest pattern, the one stored. There the snap leaves the kick
    on bin 0 (bin 1 expects no more; bin -1 is the previous bar's): bin 0 gains a hit and bin 63 a miss. Circular, the
    match would be F 1 and the snap would move the kick to bin 63, a whole bar later."""
    f = []
    P = np.zeros(NB, bool)
    P[[NB - 1, 32]] = True
    Q = np.zeros(NB, bool)
    Q[[0, 32]] = True
    m = cls(NB, BAR_S)
    for _ in range(10):
        m.step(P)
    a63, n = m.table.bs.alpha[0][NB - 1], m.table.bs.alpha[0][NB - 1] + m.table.bs.beta[0][NB - 1]
    m.step(Q)
    bs = m.table.bs
    if len(bs.buf) != 1:
        f.append(f"outliers held {len(bs.buf)} (want 1: the bar is an outlier)")
    if not (bs.alpha[0][0] == 1 and bs.alpha[0][NB - 1] == a63 and bs.alpha[0][NB - 1] + bs.beta[0][NB - 1] == n + 1):
        f.append(f"bin 0 {bs.alpha[0][0]}, bin 63 {bs.alpha[0][NB - 1]} (want 1 and {a63}: no snap across the bar)")
    return f


def check_learns_the_gates_hits(cls) -> list[str]:
    """Kicks on bin 0 (confirmed) and a bass note on bin 32 (never confirmed) every bar, S3 learning through the kick
    gate (test_kick_gate's derived case: the bass is dropped from the second cycle). The table takes the verdicts: cycle
    0's kept hits (0 and 32: the first cycle keeps everything) and cycle 1's (0) are held, cycle 2 matches cycle 1 and
    founds the pattern from bin 0 alone, and every later bass note is learned as a miss: after 30 bars the table never
    predicts bin 32 (p = 0.5 / (n + 1)). Learning the raw hits it founds the bass with the kick and predicts it."""
    f = []
    h = np.zeros(NB, bool)
    h[[0, 32]] = True
    conf = np.zeros(NB, bool)
    conf[0] = True
    m = cls(NB, BAR_S)
    for _ in range(30):
        m.step(h, conf)
    p = m.predict(1)
    n = m.table.bs.alpha[0][0] + m.table.bs.beta[0][0]
    if p is None or m.table.stored != 1 or abs(p[32] - 0.5 / (n + 1)) > 1e-12 or not predicted(p)[0]:
        f.append(f"stored {m.table.stored}, p at the bass {None if p is None else p[32]} (want {0.5 / (n + 1)})")
    return f


CHECKS = {
    "noise_founds_nothing": check_noise_founds_nothing,
    "new_section_replaces": check_a_new_section_replaces_the_least_used,
    "inside_the_cycle": check_snap_and_match_inside_the_cycle,
    "gates_hits": check_learns_the_gates_hits,
    "abab": check_abab, "abac": check_abac, "steady_ties_to_1x": check_steady_ties_to_1x, "fills": check_fills,
    "causality": check_causality, "remap": check_remap, "cross_family_reset": check_cross_family_reset,
    "silence": check_silence, "ceiling": check_ceiling,
}


@pytest.mark.parametrize("name", list(CHECKS))
def test_reference(name):
    assert CHECKS[name](Ref) == []


@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_mutant_is_caught(mutant):
    """Plan 3.3: each named wrong variant fails at least one check."""
    caught = [n for n, c in CHECKS.items() if c(MUTANTS[mutant])]
    assert caught, f"{mutant} passed every check"


def test_the_reference_core_is_m1s_ps():
    """The table's core is ceiling_study.BarSequence itself (M1's PS, tested by test_ceiling_study.py), not a copy:
    on a fixed cycle with no silence, no ceiling reached and no remap, its predictions are BarSequence's."""
    import ceiling_study as CS
    rng = np.random.default_rng(7)
    pats = [A11_A, A11_B, BREAK, FILL, FOUR]
    seq = [pats[k] for k in rng.integers(0, 5, 60)]
    m, bs = Ref(NB, BAR_S), CS.BarSequence(NB, BAR_S)
    for s in seq:
        p_ref, p_m1 = m.predict(1), CS.ps_step(bs, s)
        assert (p_ref is None) == (p_m1 is None)
        if p_ref is not None:
            assert np.array_equal(p_ref, p_m1)
        m.step(s)


def test_horizons_step_the_table():
    """Horizon h is the table's row stepped h - 1 times. A B C A B C (period 3), 61 cycles ending on A: the first three
    are held as outliers and A, B, C are founded at cycles 3, 4, 5, so 19 transitions each of A->B, B->C, C->A: every
    row gives its successor 19.5 / 20.5 and the others 0.5 / 20.5 each; the weights h cycles after A are that row
    multiplied h - 1 more times, written out here."""
    C3 = bar(0, 6, 14)
    m = Ref(NB, BAR_S)
    for i in range(61):
        m.step([A11_A, A11_B, C3][i % 3])
    hi, lo = 19.5 / 20.5, 0.5 / 20.5
    rows = [[lo, hi, lo], [lo, lo, hi], [hi, lo, lo]]
    w = rows[0][:]
    want = {1: w[:]}
    for h in range(2, 5):
        w = [sum(w[j] * rows[j][k] for j in range(3)) for k in range(3)]
        want[h] = w[:]
    for h in (1, 2, 4):
        assert np.allclose(m.table.weights(h), want[h], atol=1e-12), (h, m.table.weights(h), want[h])
    assert [int(np.argmax(want[h])) for h in (1, 2, 4)] == [1, 2, 1]
