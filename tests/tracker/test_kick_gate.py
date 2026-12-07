"""L1 for the kick gate (plan 4.25, owner-approved 2026-12-06): S3 (repetition.Repetition with conf) and the cycle
choice (cycle_choice_ref, keep) learn each kick event as a hit only where its slot confirms at least half the busiest
slots' rate. Known answers derived here from the definition (2 (2 c_j + 1)(N + 1) >= (n_j + 1)(2 C + 1) over the bins
with 2 n >= max n, whole counts), and the must-fail mutants (plan 3.3).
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
    nmax = max(n)
    top = [i for i in range(len(n)) if 2 * n[i] >= nmax]
    C, N = sum(c[i] for i in top), sum(n[i] for i in top)
    # rho_j >= rho* / 2 with rho = (c + 1/2) / (n + 1), in fractions
    from fractions import Fraction as Fr
    star = (Fr(C) + Fr(1, 2)) / (N + 1)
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
    Cycle 2: c0 = n0 = n8 = 1, T = {0, 8}, C = 1, N = 2: bin 8 keeps at the edge (2 x 1 x 3 = 6 >= 2 x 3 = 6). Cycle 3:
    C = 2, N = 4: 2 x 1 x 5 = 10 < 3 x 5 = 15, gated, and on every later cycle."""
    rep = REP.Repetition(NB, T, None)
    keeps = []
    for _ in range(30):
        o = rep.step(mask([0, 8]), mask([0]))
        keeps.append((bool(o["keep"][0]), bool(o["keep"][8])))
    assert keeps[0] == (True, True) and keeps[1] == (True, True)
    assert all(k == (True, False) for k in keeps[2:])
    assert rep.alpha[8] == 2 and rep.beta[8] == 28 and rep.alpha[0] == 30
    assert rep.n[8] == 30 and rep.c[8] == 0 and rep.c[0] == rep.n[0] == 30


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
    """A gate at a quarter of rho* keeps the bass at cycle 3 (2 x 2 x 1 x 5 = 20 >= 15)."""
    orig = REP.gate_keep

    def quarter(c, n):
        c, n = [int(x) for x in c], [int(x) for x in n]
        nmax = max(n)
        C = sum(ci for ci, ni in zip(c, n) if 2 * ni >= nmax)
        N = sum(ni for ni in n if 2 * ni >= nmax)
        return np.array([4 * (2 * ci + 1) * (N + 1) >= (ni + 1) * (2 * C + 1) for ci, ni in zip(c, n)], bool)
    REP.gate_keep = quarter
    try:
        rep = REP.Repetition(NB, T, None)
        keeps = [bool(rep.step(mask([0, 8]), mask([0]))["keep"][8]) for _ in range(3)]
    finally:
        REP.gate_keep = orig
    assert keeps[2]


def test_mutant_counting_before_reading_fails_causality():
    """The event counted before its verdict (it votes for itself): the third cycle's flipped flag keeps its bass (c8 = 1,
    n8 = 3, C = 4, N = 6: 2 x 3 x 7 = 42 >= 4 x 9 = 36)."""
    class First(REP.Repetition):
        def step(self, hits, conf=None):
            self.c = self.c + (np.asarray(hits) & np.asarray(conf))
            self.n = self.n + np.asarray(hits)
            o = super().step(hits, conf)
            self.c = self.c - (np.asarray(hits) & np.asarray(conf))
            self.n = self.n - np.asarray(hits)
            return o

    def run(flip):
        rep = First(NB, T, None)
        return [rep.step(mask([0, 8]), mask([0, 8] if (flip and t == 2) else [0]))["keep"].tolist() for t in range(6)]
    assert run(False)[:3] != run(True)[:3]
