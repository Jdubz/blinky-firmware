"""L1 for the kick gate (plan 4.25, owner-approved 2026-12-06, reference rate redesigned 2026-12-07): S3
(repetition.Repetition with conf) and the cycle choice (cycle_choice_ref, keep) learn each kick event as a hit only where
its slot confirms at least half the reference rate, each bin's confirmation rate weighted by its confirmed events. Known
answers derived here from the definition (2 (2 c_j + 1)(N2 + 1) >= (n_j + 1)(2 C2 + 1), C2 = sum c^2, N2 = sum c n,
whole counts), and the must-fail mutants (plan 3.3).
"""

from __future__ import annotations

import numpy as np

import cycle_choice_ref as R
import cycle_choice_xref as CX
import repetition as REP

NB = 16
T = 0.5


def mask(idx, nb=NB):
    m = np.zeros(nb, bool)
    m[list(idx)] = True
    return m


def keep_exact(c, n):
    """rho_j >= rho* / 2 with rho = (c + 1/2) / (n + 1) and rho* = (sum c^2 + 1/2) / (sum c n + 1), in fractions."""
    from fractions import Fraction as Fr
    star = (Fr(sum(x * x for x in c)) + Fr(1, 2)) / (sum(x * y for x, y in zip(c, n)) + 1)
    return [(Fr(c[j]) + Fr(1, 2)) / (n[j] + 1) >= star / 2 for j in range(len(n))]


def test_gate_keep_equals_the_definition():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = rng.integers(0, 40, 12)
        c = np.array([rng.integers(0, x + 1) for x in n])
        assert REP.gate_keep(c, n).tolist() == keep_exact(c.tolist(), n.tolist())
    assert REP.gate_keep([0] * 4, [0] * 4).all()          # nothing seen: every bin keeps


def test_every_event_confirmed_keeps_every_bin():
    """c = n everywhere: 2 (2n + 1)(N + 1) - (n + 1)(2N + 1) = 2nN + 3n + 1 > 0."""
    rng = np.random.default_rng(1)
    for _ in range(2000):
        n = rng.integers(0, 200, 16)
        assert REP.gate_keep(n, n).all()


def test_all_confirmed_learns_exactly_as_before():
    """conf all True (or None) gives the counts of S3 without the gate, through novelty, remaps and the ceiling."""
    rng = np.random.default_rng(2)
    a, b = CX.Q8Repetition(NB, T, None), CX.Q8Repetition(NB, T, None)
    for t in range(3000):
        if t == 1000:
            assert a.remap(2 * T) == b.remap(2 * T)
        if t == 2000:
            assert a.remap(T) == b.remap(T)
        nb = a.nb
        h = rng.random(nb) < (0.3 if t % 500 < 400 else 0.05)
        oa, ob = a.step(h), b.step(h, np.ones(nb, bool))
        assert np.array_equal(a.alpha, b.alpha) and np.array_equal(a.beta, b.beta)
        assert oa["novelty"] == ob["novelty"] and (ob["keep"] is None or ob["keep"][h].all())


def test_a_never_confirmed_slot_is_gated_from_the_derived_cycle():
    """Kicks at bin 0 (confirmed) and bass at bin 8 (unconfirmed) every cycle. Cycle 1: no counts, every bin keeps.
    Cycle 2: c0 = n0 = n8 = 1, C2 = 1, N2 = 1: bin 8 is gated (2 x 1 x 2 = 4 < 2 x 3 = 6), and on every later cycle."""
    rep = REP.Repetition(NB, T, None)
    keeps = []
    for _ in range(30):
        o = rep.step(mask([0, 8]), mask([0]))
        keeps.append((bool(o["keep"][0]), bool(o["keep"][8])))
    assert keeps[0] == (True, True)
    assert all(k == (True, False) for k in keeps[1:])
    assert rep.alpha[8] == 1 and rep.beta[8] == 29 and rep.alpha[0] == 30
    assert rep.n[8] == 30 and rep.c[8] == 0 and rep.c[0] == rep.n[0] == 30


def test_a_steady_cycle_with_gated_bass_scores_as_repeating():
    """Kicks on bins 0, 4, 8, 12 (confirmed) and bass notes on bins 2, 6, 10 (never confirmed) every cycle: a perfectly
    repeating cycle. The bass bins are gated from cycle 2 (c 0 against the kicks' c = n) and learned as misses, so
    the memory predicts them absent. The cycle is scored on its kept hits (2026-12-08): every cycle after the first
    20 repPred >= 0.9, as without the bass (scoring every event charged each bass note -log2 p against the miss the
    memory had learned for it, and repPred fell below 0). The kept hits scored are the kicks; ungated, the bass counts."""
    kicks, bass = [0, 4, 8, 12], [2, 6, 10]
    gated, clean, ungated = (REP.Repetition(NB, T, None) for _ in range(3))
    for t in range(60):
        og = gated.step(mask(kicks + bass), mask(kicks))
        oc = clean.step(mask(kicks), mask(kicks))
        ou = ungated.step(mask(kicks + bass))
        if t >= 1:
            assert np.flatnonzero(og["score_hits"]).tolist() == kicks
        assert np.flatnonzero(ou["score_hits"]).tolist() == sorted(kicks + bass)
        if t >= 20:
            assert og["rep"] >= 0.9, (t, og["rep"])
            assert abs(og["rep"] - oc["rep"]) < 0.05, (t, og["rep"], oc["rep"])
            assert ou["rep"] >= 0.9


def test_the_table_scores_the_kept_hits():
    """pattern_sequence_ref.FixedCycle on the same stream: the table's repPred of the cycle (ps) is scored on S3's kept
    hits too, so it stays with S3's on a steady cycle."""
    import pattern_sequence_ref as PR
    kicks, bass = [0, 4, 8, 12], [2, 6, 10]
    fc = PR.FixedCycle(NB, T)
    for t in range(60):
        o = fc.step(mask(kicks + bass), mask(kicks))
        if t >= 20 and not np.isnan(o["ps"]):
            assert o["ps"] >= 0.85, (t, o["ps"])


def dense_bass(n_cycles):
    """Kicks on bin 0 of a beat cycle, always confirmed; bass notes on bins 4, 8 and 12 of every cycle (three times the
    kicks' events: trance's off-beat 16ths), bass bin 4k confirmed on the cycles t = k mod 4 (a quarter of them)."""
    for t in range(n_cycles):
        conf = [0] + [4 * k for k in (1, 2, 3) if t % 4 == k]
        yield mask([0, 4, 8, 12]), mask(conf)


def test_a_bass_line_denser_than_the_kicks_is_gated():
    """dense_bass: every bin holds the same number of events, so "the busiest bins" (the rule until 2026-12-07) are all
    four, and the pooled reference rho* = (C + 1/2)/(N + 1) tends to (1 + 3/4)/4 = 0.4375, half of it 0.219, below the
    bass's own 1/4: kept for ever. Weighted by confirmed events, rho* tends to (1 + 3/16)/(1 + 3/4) = 0.679, half of it
    0.339 > 1/4: gated. Every verdict is checked against the definition on hand-kept counts (in fractions), and from
    cycle 40 every bass event is gated while every kick keeps."""
    rep = REP.Repetition(NB, T, None)
    c, n = [0] * NB, [0] * NB
    late = []
    for t, (h, cf) in enumerate(dense_bass(200)):
        want = keep_exact(c, n)
        o = rep.step(h, cf)
        for b in (0, 4, 8, 12):
            assert bool(o["keep"][b]) == want[b], (t, b)
            n[b] += 1
            c[b] += int(cf[b])
        if t >= 40:
            late.append([bool(o["keep"][b]) for b in (0, 4, 8, 12)])
    assert all(v == [True, False, False, False] for v in late)


def tolerance(theta_k, theta_b, share_k):
    """The weighted reference's half, in the limit, for kick slots confirming theta_k and holding share_k of the events,
    and bass slots confirming theta_b: the bass is gated while theta_b is below it."""
    return 0.5 * (share_k * theta_k ** 2 + (1 - share_k) * theta_b ** 2) / (share_k * theta_k + (1 - share_k) * theta_b)


def test_the_weighted_reference_tolerates_denser_bass_than_the_busiest_bins():
    """The limits in closed form (the plan records them): kicks confirming 0.9, bass 0.2. Weighted, the bass is gated up
    to nine times the kicks' events (share 0.1: half rho* 0.217 > 0.2). Pooled over equally busy bins, half the rate is
    0.5 (0.9 s + 0.2 (1 - s)), at 0.2 when s = 2/7: the bass is kept once it holds 2.5 times the kicks' events (share
    0.2: 0.17 < 0.2; share 0.5: 0.275 > 0.2)."""
    assert tolerance(0.9, 0.2, 0.5) > 0.2 and tolerance(0.9, 0.2, 0.1) > 0.2
    pooled = lambda k, b, s: 0.5 * (s * k + (1 - s) * b)   # noqa: E731
    assert pooled(0.9, 0.2, 0.2) < 0.2 < pooled(0.9, 0.2, 0.5)
    # and where the bins don't separate (every rate within a factor of 2), nothing is gated
    assert tolerance(0.6, 0.35, 0.3) < 0.35


def test_novelty_quarters_the_counts_before_the_gate_reads_them():
    """The verdicts of a novelty cycle read the quartered counts (as the chip's gateKeep(novel)). 40 cycles of a kick on
    bin 0 (confirmed) with a bass note on bin 8 at cycles 10, 20 and 30 (rejected, rejected, confirmed): c0 = n0 = 40,
    c8 = 1, n8 = 3. Then two cycles of a new pattern (bins 4 and 12, confirmed; the second also bin 8, rejected) drop
    repPred more than 0.3 below its average twice: novelty on the second. Its counts quartered: c0 = n0 = 10, c4 = n4 =
    c12 = n12 = 0, c8 = n8 = 0, so C2 = N2 = 100 and bin 8 keeps (2 x 1 x 101 = 202 >= 1 x 201). Read before the quarter
    (C2 = 1603, N2 = 1605) it would be gated (2 x 3 x 1606 = 9636 < 4 x 3207 = 12828)."""
    def run(rep):
        out = None
        for t in range(40):
            h = mask([0, 8]) if t in (10, 20, 30) else mask([0])
            rep.step(h, mask([0, 8]) if t == 30 else mask([0]))
        o1 = rep.step(mask([4, 12]), mask([4, 12]))
        o2 = rep.step(mask([4, 8, 12]), mask([4, 12]))
        out = (o1["novelty"], o2["novelty"], bool(o2["keep"][8]))
        return out
    assert run(REP.Repetition(NB, T, None)) == (False, True, True)


class _GateBeforeQuarter(REP.Repetition):
    """The mutant: the gate reads the counts as they were before this cycle's novelty quarter."""

    def step(self, hits, conf=None):
        pre = (self.c.copy(), self.n.copy())
        orig = REP.gate_keep
        REP.gate_keep = lambda c, n: orig(*pre)
        try:
            return super().step(hits, conf)
        finally:
            REP.gate_keep = orig


def test_mutant_gate_before_the_novelty_quarter_fails():
    rep = _GateBeforeQuarter(NB, T, None)
    for t in range(40):
        h = mask([0, 8]) if t in (10, 20, 30) else mask([0])
        rep.step(h, mask([0, 8]) if t == 30 else mask([0]))
    rep.step(mask([4, 12]), mask([4, 12]))
    o2 = rep.step(mask([4, 8, 12]), mask([4, 12]))
    assert o2["novelty"] and not o2["keep"][8]


def test_mutant_busiest_bins_keeps_the_dense_bass():
    """The reference rate of the rule until 2026-12-07 (the bins with at least half the most events) keeps
    dense_bass's bass for ever."""
    orig = REP.GATE_REF
    REP.GATE_REF = "busiest"
    try:
        rep = REP.Repetition(NB, T, None)
        late = [bool(rep.step(h, cf)["keep"][8]) for t, (h, cf) in enumerate(dense_bass(200))][40:]
    finally:
        REP.GATE_REF = orig
    assert all(late)


def test_an_events_own_flag_doesnt_set_its_verdict():
    """Flipping the flag of the third cycle's bass (where the derived case gates it) changes no verdict up to and
    including that cycle; it moves the next one's counts."""
    def run(flip):
        rep = REP.Repetition(NB, T, None)
        out = []
        for t in range(6):
            out.append(rep.step(mask([0, 8]), mask([0, 8] if (flip and t == 2) else [0]))["keep"].tolist())
        return out, rep.c.tolist()
    (a, ca), (b, cb) = run(False), run(True)
    assert a[:3] == b[:3] and not a[2][8] and ca != cb


def test_the_slot_counts_follow_the_section_rules_and_fit_uint8():
    rep = CX.Q8Repetition(NB, T, None)
    rng = np.random.default_rng(3)
    for t in range(10000):
        rep.step(mask([0, 4, 8]), mask([0] + ([4] if rng.random() < 0.5 else [])))
        assert rep.n.max() <= 201 and (rep.c <= rep.n).all()
    c, n = rep.c.copy(), rep.n.copy()
    assert rep.remap(2 * T) == "remap"
    assert np.array_equal(rep.c, np.tile(c, 2) // 2) and np.array_equal(rep.n, np.tile(n, 2) // 2)
    rep.reset()
    assert not rep.c.any() and not rep.n.any()


def test_the_cycle_choice_learns_the_gates_hits():
    """A candidate fed hits [0, 8] with keep only at 0: bin 0 learns a hit, bin 8 a miss; with keep None both hit."""
    a, b = R.Candidate(4, 64), R.Candidate(4, 64)
    a.learn(mask([0, 8]), mask([0]))
    b.learn(mask([0, 8]))
    assert a.a[0] == 1 and a.b[8] == 1 and a.a[8] == 0
    assert b.a[0] == 1 and b.a[8] == 1


def test_a_dropped_hit_still_takes_part_in_the_snap():
    """Bin 4 expects a hit (p > 1/2); a hit at 5 snaps to 4 and is dropped: bin 4 learns a miss, bin 5 a miss."""
    c = R.Candidate(4, 64)
    for _ in range(5):
        c.learn(mask([4]))
    before = (c.a[4], c.b[4], c.a[5], c.b[5])
    c.learn(mask([5]), np.zeros(NB, bool))
    assert (c.a[4], c.b[4], c.a[5], c.b[5]) == (before[0], before[1] + 1, before[2], before[3] + 1)


# --- mutants (plan 3.3) ----------------------------------------------------------------------------------------------


def test_mutant_quarter_threshold_fails_the_derived_cycle():
    """A gate at a quarter of rho* keeps the bass at cycle 2 (4 x 1 x 2 = 8 >= 6)."""
    orig = REP.gate_keep

    def quarter(c, n):
        c, n = [int(x) for x in c], [int(x) for x in n]
        C = sum(ci * ci for ci in c)
        N = sum(ci * ni for ci, ni in zip(c, n))
        return np.array([4 * (2 * ci + 1) * (N + 1) >= (ni + 1) * (2 * C + 1) for ci, ni in zip(c, n)], bool)
    REP.gate_keep = quarter
    try:
        rep = REP.Repetition(NB, T, None)
        keeps = [bool(rep.step(mask([0, 8]), mask([0]))["keep"][8]) for _ in range(3)]
    finally:
        REP.gate_keep = orig
    assert keeps[1]


def test_mutant_counting_before_reading_fails_causality():
    """The event counted before its verdict (it votes for itself): the second cycle's flipped flag keeps its bass (c0 =
    n0 = 2, c8 = 1, n8 = 2: C2 = 5, N2 = 6, 2 x 3 x 7 = 42 >= 3 x 11 = 33), where the real gate drops it whatever its own
    flag (c8 = 0, n8 = 1: 2 x 1 x 2 = 4 < 2 x 3 = 6)."""
    class First(REP.Repetition):
        def step(self, hits, conf=None):
            self.c = self.c + (np.asarray(hits) & np.asarray(conf))
            self.n = self.n + np.asarray(hits)
            o = super().step(hits, conf)
            self.c = self.c - (np.asarray(hits) & np.asarray(conf))
            self.n = self.n - np.asarray(hits)
            return o

    def run(cls, flip):
        rep = cls(NB, T, None)
        return [rep.step(mask([0, 8]), mask([0, 8] if (flip and t == 1) else [0]))["keep"].tolist() for t in range(6)]
    assert run(REP.Repetition, False)[:2] == run(REP.Repetition, True)[:2]
    assert run(First, False)[:2] != run(First, True)[:2]
