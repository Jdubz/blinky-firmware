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

    def step(self, hits):
        self._seen = np.asarray(hits, bool)
        return super().step(hits)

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

        def learn(hits):
            return t.bs.learn(hits)
        t.learn = learn


class LearnsWhileFrozen(R.FixedCycle):
    """The table learns the cycles S3 freezes (empty cycles past 2 s of silence)."""

    def step(self, hits):
        out = super().step(hits)
        if out["frozen"] and not out["reset"]:
            out["j"] = self.table.learn(np.asarray(hits, bool))
            out.update(stored=self.table.stored)
        return out


MUTANTS = {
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
    counts alone. Before cycle i, i cycles are learned: ceil(i/2) A, floor(i/2) B. S3: steps 0 and 8 hit i times,
    A's step 10 ceil(i/2), B's step 3 floor(i/2), every other bin 0 (no snap: no hit has a neighbour above 0.5). The
    table: A learned nA = ceil(i/2) times, B nB = floor(i/2), each without a miss on its bins; after A it has seen
    (i - 1)/2 A->B transitions (i odd), after B i/2 - 1 B->A (i even), each weight (t + 0.5) / (t + 0.5 K). Both are
    scored as repPred against S3's base rate r = (3i + 0.5) / (64i + 1): each of the 3 hits at p of its bin (its
    neighbours are lower), the 55 bins more than one bin from a hit as gaps."""
    nb = NB
    a_bins, b_bins = {0, 8 * STEP, 10 * STEP}, {0, 3 * STEP, 8 * STEP}
    out = []
    for i in range(1, n_cycles):
        hits = a_bins if i % 2 == 0 else b_bins
        near = {(h + d) % nb for h in hits for d in (-1, 0, 1)}
        gaps = [b for b in range(nb) if b not in near]
        r = (3 * i + 0.5) / (64 * i + 1)
        ic0 = -math.log2(r) * 3 - math.log2(1 - r) * len(gaps)

        def p1(b):
            a = i if b in (0, 8 * STEP) else (i + 1) // 2 if b == 10 * STEP else i // 2 if b == 3 * STEP else 0
            return (a + 0.5) / (i + 1)
        n_a, n_b = (i + 1) // 2, i // 2

        def p_pat(bins, n, b):
            return (n + 0.5) / (n + 1) if b in bins else 0.5 / (n + 1)
        if n_b == 0:
            w_a, w_b = 1.0, 0.0
        elif i % 2 == 1:
            t = (i - 1) // 2
            w_b = (t + 0.5) / (t + 1)
            w_a = 1 - w_b
        else:
            t = i // 2 - 1
            w_a = (t + 0.5) / (t + 1)
            w_b = 1 - w_a

        def pm(b):
            return w_a * p_pat(a_bins, n_a, b) + (w_b * p_pat(b_bins, n_b, b) if n_b else 0.0)
        rep = []
        for p in (p1, pm):
            ic = -sum(math.log2(p(b)) for b in hits) - sum(math.log2(1 - p(b)) for b in gaps)
            rep.append(1 - ic / ic0)
        out.append((rep[0], rep[1]))
    return out


def check_abab(cls) -> list[str]:
    """A B A B (A11's kicks on a bar cycle). The table predicts exactly the next bar's kicks (F 1) from the 5th cycle,
    and after 2m learned cycles ending in B gives A the weight (m - 1 + 0.5) / (m); S3's 1x counts hold the shared
    kicks (steps 0, 8) at p ~ 1 and each moved kick at ~0.5, which M1's 0.4 reads as 4 kicks in every bar: F 6/7.
    The choice follows plan 4.18's rule (repPred summed over the section, ties to 1x), and both repPreds and the
    cycle where the table's sum first passes S3's are derived in closed form (abab_closed_form): the table learns
    each pattern from half the cycles, so its repPred passes S3's only at cycle ~22 and its sum at cycle ~73."""
    f = []
    m = cls(NB, BAR_S)
    n = 100
    derived = abab_closed_form(n)
    s1 = sp = 0.0
    want_at = None
    for i, (r1, rp) in enumerate(derived, start=1):
        s1, sp = s1 + r1, sp + rp
        if want_at is None and sp > s1 + R.CHOICE_TIE:
            want_at = i
    chosen_at = None
    for i in range(n):
        nxt = A11_A if i % 2 == 0 else A11_B
        if i >= 2:
            p_tab = prediction(m, 1, nxt)
            if p_tab is None:
                f.append(f"no table prediction at cycle {i}")
            elif i >= 4 and f_of(predicted(p_tab), nxt) != 1.0:
                f.append(f"table F at cycle {i}: {f_of(predicted(p_tab), nxt):.3f} (want 1)")
            if i >= 8:
                f1 = f_of(predicted(m.rep.p()), nxt)
                if abs(f1 - 6 / 7) > 1e-12:
                    f.append(f"1x F at cycle {i}: {f1:.4f} (want 6/7)")
        o = m.step(nxt)
        if i >= 1:
            r1, rp = derived[i - 1]
            if abs(o["rep"] - r1) > 1e-9 or abs(o["ps"] - rp) > 1e-9:
                f.append(f"cycle {i}: repPred 1x {o['rep']:.6f} table {o['ps']:.6f} (derived {r1:.6f}, {rp:.6f})")
        if o["choice"] == 2 and chosen_at is None:
            chosen_at = i
        if chosen_at is not None and o["choice"] != 2:
            f.append(f"table chosen at {chosen_at} but not at {i}")
    if chosen_at != want_at:
        f.append(f"table chosen at cycle {chosen_at} (derived {want_at})")
    mm = n // 2
    w = m.table.weights(1)
    want_a = (mm - 1 + 0.5) / (mm - 1 + 1)
    if w is None or m.table.stored != 2 or abs(w[0] - want_a) > 1e-12:
        f.append(f"after B: weights {w} stored {m.table.stored} (want A {want_a})")
    w2 = m.table.weights(2)
    if w2 is None or not w2[1] > 0.9:
        f.append(f"horizon 2 after B: {w2} (want B)")
    return f[:6]


def check_abac(cls) -> list[str]:
    """A B A C: after A the table has seen n A->B and n A->C, so B and C each get (n + 0.5) / (2n + 1.5) (0.5 per cell
    over the 3 stored patterns), both -> 0.5; after B, A gets (n + 0.5) / (n + 1.5) -> 1. (M1's PS L0, plan 4.13.)"""
    f = []
    B2, C2 = bar(0, 4, 12), bar(0, 6, 14)
    m = cls(NB, BAR_S)
    seq = [A11_A, B2, A11_A, C2]
    for i in range(81):   # ends on A (i = 80): 20 A->B and 20 A->C transitions
        m.step(seq[i % 4])
    w = m.table.weights(1)
    if w is None or m.table.stored != 3:
        return [f"stored {m.table.stored}, weights {w}"]
    want = (20 + 0.5) / (40 + 1.5)
    if abs(w[1] - want) > 1e-12 or abs(w[2] - want) > 1e-12:
        f.append(f"after A: B {w[1]:.6f}, C {w[2]:.6f} (want {want:.6f} each)")
    m.step(B2)
    w = m.table.weights(1)
    want_a = (20 + 0.5) / (20 + 0.5 * 3)   # the row's 0.5 per cell over the 3 stored patterns
    if abs(w[0] - want_a) > 1e-12:
        f.append(f"after B: A {w[0]:.6f} (want {want_a:.6f})")
    return f


def check_steady_ties_to_1x(cls) -> list[str]:
    """A1's kicks on a bar cycle: one stored pattern, learned exactly as S3's counts, so the table's mixture (weight 1)
    is S3's p and its repPred equals S3's on every cycle: a tie, which goes to 1x on every cycle."""
    f = []
    m = cls(NB, BAR_S)
    for i in range(100):
        o = m.step(FOUR)
        if m.table.stored != 1:
            f.append(f"cycle {i}: stored {m.table.stored}")
        if not math.isnan(o["rep"]) and not abs(o["ps"] - o["rep"]) <= 1e-12:
            f.append(f"cycle {i}: table repPred {o['ps']} != S3's {o['rep']}")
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


CHECKS = {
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
    """Horizon h is the table's row stepped h - 1 times. A B C A B C (period 3), 61 cycles ending on A: 20 transitions
    each of A->B, B->C, C->A, so every row gives its successor 20.5 / 21.5 and the others 0.5 / 21.5 each; the weights
    h cycles after A are that row multiplied h - 1 more times, written out here."""
    C3 = bar(0, 6, 14)
    m = Ref(NB, BAR_S)
    for i in range(61):
        m.step([A11_A, A11_B, C3][i % 3])
    hi, lo = 20.5 / 21.5, 0.5 / 21.5
    rows = [[lo, hi, lo], [lo, lo, hi], [hi, lo, lo]]
    w = rows[0][:]
    want = {1: w[:]}
    for h in range(2, 5):
        w = [sum(w[j] * rows[j][k] for j in range(3)) for k in range(3)]
        want[h] = w[:]
    for h in (1, 2, 4):
        assert np.allclose(m.table.weights(h), want[h], atol=1e-12), (h, m.table.weights(h), want[h])
    assert [int(np.argmax(want[h])) for h in (1, 2, 4)] == [1, 2, 1]
