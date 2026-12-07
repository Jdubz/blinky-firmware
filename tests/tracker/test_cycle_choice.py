"""L1 for the cycle choice's reference (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24): known answers on synthetic kick
times, and the must-fail mutants (plan 3.3), each running the real reference with one rule changed.

Expected values are derived here from the inputs, not read from the reference: for a pattern whose kicks all fall
on bin 0 of a beat cycle, a predictor that has seen a bin j times with k kicks holds p = (k + 1/2) / (j + 1) there and
1/2 / (j + 1) elsewhere, so it predicts that bin (and only it) once j >= 1 and p >= 0.4; a prediction and a hit in
the same bin match. The choice's arithmetic (leaky sums, the 0.05 margin, 4.5 s of lead) is then applied to those
hand-derived (matches, hits + predictions) sequences.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import pytest

import cycle_choice_ref as R
import repetition as REP

T = 0.5                 # beat cycle (s): 31.25 frames, 16 bins
NB = 16


def kick_cycles_bar(n_bars, mult=4, slot=0):
    return [b * mult + slot for b in range(n_bars)]


def analytic(kick_cycles, mult, n):
    """(m, d) per cycle 0..n-1 for a predictor whose cycle is `mult` beat cycles (1 = S3's 1x), kicks on bin 0 of
    the listed beat cycles only (see the module docstring)."""
    kicks = set(kick_cycles)
    out = []
    for t in range(n):
        same = [u for u in range(t) if u % mult == t % mult]
        j, k = len(same), sum(u in kicks for u in same)
        pred = j >= 1 and (k + 0.5) / (j + 1) >= 0.4
        hit = t in kicks
        out.append((int(pred and hit), int(hit) + int(pred)))
    return out


def analytic_bins(cycle_bins, mult, n):
    """analytic() for patterns with kicks in several bins at least 3 apart (so no +-1 interaction, and a bin with
    no kicks never peaks): cycle_bins[t] = the kicked bins of beat cycle t. Each bin follows the module docstring's
    formula on its own; matches and d add over the bins."""
    bins = sorted({b for c in cycle_bins for b in c})
    out = []
    for t in range(n):
        same = [u for u in range(t) if u % mult == t % mult]
        m = d = 0
        for b in bins:
            j, k = len(same), sum(b in cycle_bins[u] for u in same)
            pred = j >= 1 and k > 0 and (k + 0.5) / (j + 1) >= 0.4
            hit = b in cycle_bins[t]
            m += pred and hit
            d += int(hit) + int(pred)
        out.append((m, d))
    return out


def expected_choice(seqs, lengths, T, n):
    """The choice's rule on given (m, d) sequences: the incumbent per cycle. One lead time per predictor (plan 4.24 as
    fixed 2026-12-07): it grows by T while the predictor's F leads the incumbent's by more than the margin and restarts
    otherwise; the first at 4.5 s takes over (several at once: the highest F, ties to the shorter), and every lead
    restarts."""
    K = len(seqs)
    M, D = [0.0] * K, [0.0] * K
    lam = math.exp(-T / R.TAU_S)
    inc, lead, out = 0, [0.0] * K, []
    for t in range(n):
        for k in range(K):
            m, d = seqs[k][t]
            M[k], D[k] = lam * M[k] + m, lam * D[k] + d
        f = [2 * M[k] / D[k] if D[k] > 0 else 0.0 for k in range(K)]
        due = []
        for k in range(K):
            lead[k] = lead[k] + T if (k != inc and f[k] > f[inc] + R.MARGIN) else 0.0
            if lead[k] >= R.DWELL_S:
                due.append(k)
        if due:
            inc = max(due, key=lambda k: (f[k], -lengths[k]))
            lead = [0.0] * K
        out.append(inc)
    return out


def drive(kicks, n, period=T):
    d = R.Driver(np.asarray(kicks, float))
    return d, d.run_grid(period, n)


# Predictor indices: 0 = 1x, 1 = x4, 2 = x2, 3 = x3 (allocation order).
X4, X2, X3 = 1, 2, 3
LENGTHS = [NB, 4 * NB, 2 * NB, 3 * NB]


# --- the pool ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nb,want", [(16, [64, 32, 48]), (24, [96, 48, 72]), (32, [128, 64, None]),
                                     (56, [None, 112, None])])
def test_pool_allocation(nb, want):
    c = R.CycleChoiceRef()
    c.form(nb)
    assert [x.n if x is not None else None for x in c.cands] == want
    assert sum(x.n for x in c.cands if x is not None) <= R.POOL


# --- reading and matching ------------------------------------------------------------------------------------------


def test_reading_known_cases():
    a = np.array([0, 3, 3, 0, 1, 0, 0, 0], float)
    b = np.array([2, 1, 1, 2, 1, 0, 0, 0], float)
    # p: .167 .7 .7 .167 .5 | .5 .5 .5 (unlearned). Bin 2 (>= left, > right), bin 4 (p .5 >= .4, > .167? its
    # right is unlearned .5: not >). Unlearned bins never predict.
    assert list(np.flatnonzero(R.read(a, b))) == [2]
    # p exactly 0.4: (a + .5) / (n + 1) = .4 with a = .5, n = 1.5; it predicts (>=)
    a2, b2 = np.array([0.5, 0, 0], float), np.array([1.0, 2, 2], float)
    assert R.read(a2, b2)[0]


def test_matching_known_cases():
    def mm(h, p, n=8):
        hh, pp = np.zeros(n, bool), np.zeros(n, bool)
        hh[h], pp[p] = True, True
        return R.max_matching(hh, pp)
    assert mm([3], [3]) == 1
    assert mm([3], [4]) == 1 and mm([3], [2]) == 1 and mm([3], [5]) == 0
    assert mm([2, 3], [3]) == 1                      # one to one
    assert mm([2, 3], [1, 3]) == 2                   # 2-1 and 3-3, not 2-3
    assert mm([3, 4], [3, 5]) == 2                   # greedy-on-own-bin would take 3-3 and 4-5 too; and
    assert mm([2, 4], [3, 5]) == 2                   # 2-3, 4-5 (a hit taking its right neighbour)
    assert mm([0], [7]) == 0                         # not circular: a cycle apart


# --- known answers -------------------------------------------------------------------------------------------------


def test_beat_periodic_one_bar_pattern_keeps_1x():
    n = 80
    kc = list(range(n))
    _, evs = drive(np.arange(n) * T, n)
    for k, mult in ((0, 1), (X4, 4), (X2, 2), (X3, 3)):
        assert [e["scored"][k] for e in evs] == analytic(kc, mult, n), k
    assert all(e["chosen"] == 0 and e["challenger"] == -1 for e in evs)


def test_bar_only_pattern_chooses_x4_at_the_derived_cycle():
    n = 80
    kc = kick_cycles_bar(n // 4)
    _, evs = drive(np.asarray(kc) * T, n)
    seqs = [analytic(kc, m, n) for m in (1, 4, 2, 3)]
    for k in range(4):
        assert [e["scored"][k] for e in evs] == seqs[k], k
    # x4 first predicts a kick at cycle 4 (F > 0 = the 1x's F + margin), so its lead runs from there: 9 cycles of
    # 0.5 s reach 4.5 s at cycle 12. 1x predicts only at cycles 1, 2 and 5 (its p is 0.75, 0.5 and 0.417 there).
    assert [t for t in range(n) if seqs[0][t][1] and seqs[0][t][0] == 0 and t not in kc] == [1, 2, 5]
    want = expected_choice(seqs, LENGTHS, T, n)
    assert want.index(X4) == 12
    assert [e["chosen"] for e in evs] == want
    assert evs[-1]["F"][X4] > 0.95 and evs[-1]["F"][0] == 0.0


def test_x3_meter_chooses_x3():
    n = 60
    kc = list(range(0, n, 3))
    _, evs = drive(np.asarray(kc) * T, n)
    seqs = [analytic(kc, m, n) for m in (1, 4, 2, 3)]
    for k in range(4):
        assert [e["scored"][k] for e in evs] == seqs[k], k
    want = expected_choice(seqs, LENGTHS, T, n)
    assert want.index(X3) == 11            # x3 predicts its first kick at cycle 3; 9 cycles of lead
    assert [e["chosen"] for e in evs] == want
    assert set(want[11:]) == {X3}


def test_section_change_chooses_x4_within_the_derived_bars():
    n = 320
    kc = list(range(32)) + list(range(32, n, 4))
    _, evs = drive(np.asarray(kc) * T, n)
    assert not any(e["novelty"] for e in evs)   # every bar's kick on bin 0 is expected: S3 sees no surprise
    seqs = [analytic(kc, m, n) for m in (1, 4, 2, 3)]
    for k in range(4):
        assert [e["scored"][k] for e in evs] == seqs[k], k
    want = expected_choice(seqs, LENGTHS, T, n)
    first = want.index(X4)
    # x4's empty slots hold 8 kicks in 8 visits at the change: they keep predicting until (8.5)/(9 + j) < 0.4,
    # j = 13 misses, so x4 is exact from the 14th bar after the change; 1x keeps predicting every beat for 32 bars.
    assert 32 + 4 * 13 < first < 32 + 4 * 20
    assert [e["chosen"] for e in evs] == want


def test_a11_two_bar_kicks_on_two_beat_cycles_choose_the_two_bar_candidate_at_cycle_13():
    """A11's kicks (synth.TWO_BAR: bar 1 on 16ths 0, 8, 10; bar 2 on 0, 3, 8) at 124 BPM on exact two-beat cycles (32
    bins, 4 per 16th): cycle by cycle the kicked bins are {0}, {0, 8}, {0, 12}, {0}, repeating. The 1x predicts bin 0
    from cycle 1 and bin 8 once (cycle 2, at p 0.5), then misses the extra kick every other cycle (F -> 0.8). The
    x4 candidate (8 beats, two bars) predicts nothing in its first pass (cycles 0-3: d = the hits) and every kick
    after it (F -> 1). Its leaky F first leads the 1x's by more than 0.05 at cycle 9 (its first pass's misses still
    weigh exp(-T k / 16 s)); 5 cycles of 0.968 s reach 4.5 s at cycle 13. (The 15 s bound first written in the L2
    test assumed the lead starts at cycle 4, when x4 first predicts: wrong, it ignored the leaky sums.)"""
    period = 2 * 60 / 124
    pat = [[0], [0, 8], [0, 12], [0]]
    n = 40
    cb = [pat[t % 4] for t in range(n)]
    kicks = [period * t + b / 32 * period for t in range(n) for b in cb[t]]
    d = R.Driver(np.asarray(kicks))
    evs = d.run_grid(period, n)
    assert [c.n if c else None for c in d.cc.cands] == [128, 64, None]
    seqs = [analytic_bins(cb, m, n) for m in (1, 4, 2)]
    for k in range(3):
        assert [e["scored"][k] for e in evs] == seqs[k], k
    want = expected_choice(seqs, [32, 128, 64], period, n)
    assert want.index(X4) == 13
    assert [e["chosen"] for e in evs] == want


def test_a_fill_keeps_the_bar():
    n = 120
    kc = [b * 4 for b in range(n // 4) if b != 10] + [42]    # bar 10's kick moved from beat 1 to beat 3
    _, evs = drive(np.asarray(kc) * T, n)
    assert not any(e["novelty"] or e["reset"] for e in evs)
    assert all(e["chosen"] == X4 for e in evs[12:])


def test_phase_alignment_through_a_freeze():
    """Frozen cycles advance the pointers: 3 bars without kicks at 0.4 s cycles (4 learned empty cycles, then frozen
    ones, a count that is no multiple of 4), and the first kick after the gap is predicted by x4."""
    P = 0.4
    kc = [b * 4 for b in range(30) if b not in (6, 7, 8)]
    d, evs = drive(np.asarray(kc) * P, 120, P)
    frozen = sum(e["frozen"] for e in evs)
    assert frozen and frozen % 4
    back = 9 * 4
    assert evs[back]["scored"][X4] == (1, 2)


def test_phase_alignment_through_an_off_lock_cycle():
    """An off-lock cycle of 1.5 S3 cycles advances the pointers by 24 bins: the bars follow time. The kick at 6 s then
    lands at bin 8 of the cycle that began at 5.75 s, and x4 predicts it there."""
    kicks = np.arange(0, 40) * 4 * T
    d = R.Driver(kicks)
    for i in range(10):
        d.cycle(i * T, T)
    e = d.cycle(10 * T, 1.5 * T, on_lock=False)
    assert e["ptr"][0] == (160 + 24) % 64
    e = d.cycle(5.75, T)
    assert e["hits"][8] and e["scored"][X4] == (1, 2)


def test_phase_alignment_through_a_phase_correction():
    """The tracker's phase moves: after cycle 40 the next cycle starts 0.1 s late (3.2 bins). The pointer steps by the
    time to the next start (19 bins, not 16), so the bar keeps time: the kick at 22 s lands at bin 13 of the cycle that
    began at 21.6 s, and x4 predicts it there (bar bin 0 = 22 s mod 2 s). Counted by wraps, x4 would place it at
    bin 16, outside that cycle."""
    kicks = np.arange(0, 40) * 4 * T
    d = R.Driver(kicks)
    for i in range(40):
        d.cycle(i * T, T)
    e = d.cycle(40 * T, T, next_start=40 * T + T + 0.1)
    assert e["ptr"][0] == (41 * 16 + 3) % 64
    e = d.cycle(20.6, T)
    e = d.cycle(21.1, T)
    e = d.cycle(21.6, T)
    assert e["hits"][13] and e["scored"][X4] == (1, 2)


def test_remap_keeps_candidates_and_a_dormant_incumbent_hands_back():
    # kicks every 2 beats: x2 predicts exactly, 1x at p ~ 0.5 every beat (F 2/3); x2 and x4 tie, x2 is shorter
    kicks = np.arange(0, 100) * 2 * T
    d = R.Driver(kicks)
    evs = d.run_grid(T, 30)
    assert evs[-1]["chosen"] == X2
    x4 = d.cc.cands[0]
    a4, b4 = x4.a.copy(), x4.b.copy()
    e = d.cycle(30 * T, 2 * T)            # S3 remaps x2 longer (32 bins): x2 (32 bins) is dormant
    assert e["remap"] == "remap" and d.rep.nb == 32
    assert e["chosen"] == 0 and d.cc.M[X2] == 0.0 and d.cc.D[X2] == 0.0
    assert [c.n for c in d.cc.cands] == [64, 32, 48]                       # lengths fixed in time
    idx = (np.arange(32) + 30 * 16) % 64                                    # x4 learned 32 bins at its pointer
    rest = np.setdiff1d(np.arange(64), idx)
    assert np.array_equal(x4.a[rest], a4[rest]) and np.array_equal(x4.b[rest], b4[rest])
    assert e["scored"][X4] == (1, 2) and e["scored"][X3] is not None


def test_a_dormant_incumbent_hands_back_on_a_frozen_cycle_too():
    """S3's cycle can grow past the chosen candidate on a cycle it doesn't learn (a remap on a frozen cycle): the
    choice hands back to the 1x there, so the reported cycle is never shorter than S3's. Found on the chip (L6,
    2026-12-05: ccm 0.5) after both the chip and this reference applied the rule only on learned cycles."""
    kicks = np.arange(0, 15) * 2 * T            # a kick every other beat to 14 s, then silence
    d = R.Driver(kicks)
    evs = d.run_grid(T, 30)
    assert evs[-1]["chosen"] == X2
    for i in range(30, 36):                     # 3 s without kicks: frozen from 2 s
        e = d.cycle(i * T, T)
    assert e["frozen"]
    e = d.cycle(36 * T, 2 * T)                  # remap x2 longer on a frozen cycle: x2 (32 bins) is dormant
    assert e["frozen"] and d.rep.nb == 32
    assert e["chosen"] == 0 and d.cc.chosen_mult(d.rep.nb) == 1.0


def test_cross_family_reset_and_long_silence_reform():
    kicks = np.arange(0, 40) * 4 * T
    d = R.Driver(kicks)
    d.run_grid(T, 20)
    e = d.cycle(20 * T, 0.75)             # x1.5: across the family, S3 resets on 24 bins
    assert e["remap"] == "reset" and e["formed"]
    assert [c.n for c in d.cc.cands] == [96, 48, 72]
    assert all(c.a.sum() == 0 or c.a.sum() == e["hits"].sum() for c in d.cc.cands)   # only this cycle learned
    assert d.cc.chosen == 0
    # 35 s without kicks resets S3 (2 s freeze + 30 s): the candidates re-form
    d2 = R.Driver(np.arange(0, 10) * 4 * T)
    evs = d2.run_grid(T, 120)
    assert any(e["reset"] and e["formed"] for e in evs)
    last = [i for i, e in enumerate(evs) if e["formed"]][-1]
    assert all(c.a.sum() == 0 and c.b.sum() == 0 for c in d2.cc.cands)
    assert last > 60


def test_novelty_quarters_the_counts_and_restarts_the_section():
    # 30 beats of a kick on bin 0, then the kicks move to bin 8 (half a beat): S3's repPred collapses
    kicks = np.r_[np.arange(30) * T, np.arange(30, 60) * T + T / 2]
    d = R.Driver(kicks)
    before = None
    for i in range(60):
        cands = [(c.a.copy(), c.b.copy(), c.ptr) if c is not None else None for c in d.cc.cands]
        e = d.cycle(i * T, T)
        if e["novelty"]:
            before = cands
            break
    assert before is not None
    assert d.cc.chosen == 0 and d.cc.M == [0.0] * 4 and d.cc.D == [0.0] * 4
    for c, (a, b, ptr) in zip(d.cc.cands, before):
        idx = (ptr + np.arange(NB)) % c.n
        h = R.segment_snap(e["hits"], R.prob(a * 0.25, b * 0.25)[idx])
        a2, b2 = a * 0.25, b * 0.25
        a2[idx] += h
        b2[idx] += ~h
        assert np.allclose(c.a, a2) and np.allclose(c.b, b2)


def test_ceiling_holds_over_10000_cycles():
    n = 10000
    kicks = np.arange(0, n // 4 + 1) * 4 * T
    d = R.Driver(kicks)
    d.run_grid(T, n)
    for c in d.cc.cands:
        assert np.all(c.a + c.b <= REP.COUNT_CEIL + 1e-9)
    x4 = d.cc.cands[0]
    assert x4.a[0] / (x4.a[0] + x4.b[0]) == 1.0 and x4.a[1:].sum() == 0


def test_hysteresis_margin_dwell_and_ties():
    c = R.CycleChoiceRef()
    c.form(NB)
    def step(m0, m1, k=X4):  # noqa: E306
        c.M = [m0, 0, 0, 0]
        c.D = [1.0, 0, 0, 0]
        c.M[k], c.D[k] = m1, 1.0
        c.choose(NB, T)
        return c.chosen
    # a lead of 0.06 for 8 cycles (4.0 s) then gone: no switch; again for 9 (4.5 s): switch on the 9th
    assert [step(0.25, 0.28) for _ in range(8)] == [0] * 8 and step(0.25, 0.25) == 0 and c.lead == 0.0
    assert [step(0.25, 0.28) for _ in range(9)] == [0] * 8 + [X4]
    # exactly 0.05 never switches (F 0.55 vs 0.5)
    c.form(NB)
    assert all(step(0.25, 0.275) == 0 for _ in range(30))
    # ties go to the shorter cycle: x2 and x4 at the same F both lead for 4.5 s, and x2 takes over
    c.form(NB)
    for _ in range(9):
        c.M, c.D = [0.25, 0.4, 0.4, 0.0], [1.0, 1.0, 1.0, 0.0]
        c.choose(NB, T)
    assert c.chosen == X2


def test_each_predictor_keeps_its_own_lead():
    """x4 and x2 trade the best F every cycle (0.60 / 0.58 against the 1x's 0.50), both leading by more than 0.05 on
    every cycle. Each has its own lead time, so both reach 4.5 s on the 9th cycle (9 x 0.5 s) and the higher F of that
    cycle (x4: odd cycles favour it) takes over. A single timer that restarts when the best challenger changes (before
    2026-12-07) never switches."""
    c = R.CycleChoiceRef()
    c.form(NB)
    out = []
    for t in range(1, 41):
        f4, f2 = (0.60, 0.58) if t % 2 else (0.58, 0.60)
        c.M, c.D = [0.25, f4 / 2, f2 / 2, 0.0], [1.0, 1.0, 1.0, 0.0]
        c.choose(NB, T)
        out.append(c.chosen)
    assert out[:8] == [0] * 8 and out[8] == X4, out[:12]


def test_scoring_reads_the_kept_hits():
    """Kicks on every beat (bin 0) and a bass note on beat 2 of each bar (bin 8 of every 4th beat cycle). Phase 1 (40
    cycles): every hit kept, so x4 learns and predicts the bass and is chosen. Phase 2 (80 cycles): the bass is still
    there but the kick gate drops it. x4 keeps predicting it while its p stays at 0.4 or more, which after phase 1's 9-10
    bass hits takes about 16 more bars; scored on the kept hits those are false predictions, so x4's F falls below the
    1x's (which predicts the kicks alone, F 1) by more than 0.05 and the 1x takes the choice back within phase 2.
    Scored on every hit (the mutant: before 2026-12-07), x4 predicts the dropped bass "correctly" and keeps the choice."""
    c = R.CycleChoiceRef()
    c.form(NB)
    s3a, s3b = np.zeros(NB), np.zeros(NB)
    chosen = []
    for t in range(120):
        hits = np.zeros(NB, bool)
        hits[0] = True
        hits[8] = t % 4 == 1
        keep = np.ones(NB, bool) if t < 40 else ~np.eye(NB, dtype=bool)[8]
        c.cycle(hits, s3a, s3b, T * R.FPS, False, NB, keep)
        learned = hits & keep
        s3a, s3b = s3a + learned, s3b + ~learned
        chosen.append(c.chosen)
    assert chosen[39] == X4 and chosen[-1] == 0, (chosen[39], chosen[-1])


def test_pointer_follows_an_anchor_through_jittered_starts():
    """A steady beat cycle of 0.5 s (16 bins) whose starts jitter by up to +-0.6 frame (+-0.31 bin; plan 4.24, revised
    2026-12-07), kicks on every beat. Each step spans 16 bins plus the difference of two jitters (up to +-0.61 bin), so
    rounded on its own it is sometimes 15 or 17, and the error random-walks. From the anchor (the first start), the
    k-th start's position is k x 16 plus its own jitter (under half a bin), so it rounds to k x 16 exactly: every
    candidate's pointer is k x 16 mod its length on every cycle, and x4's prediction of every cycle from the second
    bar matches the kick (m = 1, d = 2)."""
    rng = np.random.default_rng(5)
    n = 200
    jit = rng.uniform(-0.6, 0.6, n + 1) / R.FPS
    starts = np.arange(n + 1) * T + 0.25 + jit
    d = R.Driver(np.arange(n + 4) * T + 0.25)
    log = [d.cycle(starts[i], T, next_start=starts[i + 1]) for i in range(n)]
    for k, ev in enumerate(log):
        assert ev["ptr"] == [((k + 1) * NB) % m for m in (4 * NB, 2 * NB, 3 * NB)], (k, ev["ptr"])
    assert all(ev["scored"][X4] == (1, 2) for ev in log[5:])


def test_pointer_reanchors_at_a_remap():
    """S3's cycle doubles at cycle 40 (a remap to two beats, 32 bins of the same width): the pointers re-anchor at the
    first two-beat cycle's start, so from there each step is 32 bins, and the bars keep their phase: x4 (64 bins, two
    two-beat cycles) predicts every two-beat cycle's kick on bin 0 after one pass, as before the remap."""
    d = R.Driver(np.arange(400) * T + 0.25)
    log = [d.cycle(0.25 + i * T, T) for i in range(40)]
    log += [d.cycle(0.25 + 40 * T + j * 2 * T, 2 * T) for j in range(40)]
    ptrs = [ev["ptr"][0] for ev in log[40:]]
    assert all(p % 32 == 0 for p in ptrs), ptrs[:8]
    assert all(ev["scored"][X4][0] == ev["hits"][[0, 16]].sum() for ev in log[44:] if X4 in ev["scored"])


def biased_run(n: int, bias: float, jitter_f: float = 0.0, seed: int = 7) -> list[dict]:
    """A steady tracker whose starts are T apart (each jittered by up to +-jitter_f frames) while S3's stored cycle is
    T (1 + bias) and never changes, so nothing re-anchors; kicks exactly on the grid at 0.25 s + k T."""
    rng = np.random.default_rng(seed)
    starts = np.arange(n + 1) * T + 0.25 + rng.uniform(-jitter_f, jitter_f, n + 1) / R.FPS
    d = R.Driver(np.arange(n + 4) * T + 0.25)
    return [d.cycle(starts[i], T * (1 + bias), next_start=starts[i + 1]) for i in range(n)]


def x4_f(log: list[dict], first: int = 5) -> float:
    sc = [ev["scored"][X4] for ev in log[first:] if ev["scored"] and X4 in ev["scored"]]
    return 2 * sum(m for m, _ in sc) / sum(d for _, d in sc)


def test_a_biased_stored_period_doesnt_drift():
    """Known answer (plan 4.24, revised 2026-12-08; it failed on the anchored rule): S3's stored cycle 0.2% longer than
    the start spacing for 200 cycles. The clock fits the spacing from the starts. On exact starts u = 0..k the fit's
    slope is 1.002 T less 0.002 T x S / (W0 + S), S = (k + 1)((k + 1)^2 - 1) / 12 (the starts' own weight), and its
    intercept takes the rest, so the k-th start sits 16 x 0.002 x W0 (k - k/2) / (W0 + S) bins off k x 16 (derived
    below: under 0.1 bin, never near the half bin that would round it away). So every pointer is (k + 1) x 16 exactly,
    and x4 predicts every kick (F 1). With the stored cycle alone (the anchored rule) the 47th start was a bin behind."""
    worst = max(16 * 0.002 * R.FIT_W0 * (k - k / 2) / (R.FIT_W0 + (k + 1) * ((k + 1) ** 2 - 1) / 12)
                for k in range(1, 200))
    assert worst < 0.1
    log = biased_run(200, 0.002)
    assert [ev["ptr"][0] for ev in log] == [((k + 1) * NB) % (4 * NB) for k in range(200)]
    assert x4_f(log) == 1.0


def test_jitter_of_1_3_frames_keeps_bar_f_1():
    """Known answer (2026-12-08; 0.875 on the anchored rule): starts jittered by up to +-1.3 frames (+-0.67 bin) over
    2000 cycles, kicks exactly on the grid. Each kick sits at its own bin on the fitted clock, which lies within a
    small fraction of a bin of the grid once a few starts are fitted, so every bar bin holds its kick on every pass; a
    kick is in exactly one segment, so none is lost or counted twice when a start jitters past half a bin (S3's window
    lost one and doubled the next). The pointer is the start's own bin, within one of k x 16, and never drifts."""
    log = biased_run(2000, 0.0, 1.3)
    assert x4_f(log) == 1.0
    assert all(abs(((ev["ptr"][0] - (k + 1) * NB + 32) % 64) - 32) <= 1 for k, ev in enumerate(log))
    kicks = sum(int(ev["seg"].sum()) for ev in log if ev.get("seg") is not None)
    assert kicks == len(log), kicks           # one kick a cycle, each in exactly one segment


def test_bias_and_jitter_together():
    """Both at once, either sign: 0.2% long or 0.5% short with +-1.3-frame jitter, 400 cycles: x4's F is 1."""
    for bias, seed in ((0.002, 1), (0.002, 2), (-0.005, 3)):
        assert x4_f(biased_run(400, bias, 1.3, seed)) == 1.0, (bias, seed)


def test_a_phase_correction_doesnt_tilt_the_clock():
    """The tracker's starts move 0.1 s (3.2 bins) late from cycle 40 and stay there; the kicks don't move. The moved
    starts lie more than 1.5 bins off the fitted line, so they don't join the fit (GATE): the clock keeps the spacing
    and the kicks keep their bins (the bars keep time), so x4 predicts every kick after the move. Fitted, the 3.2-bin
    step would tilt the line and carry the kicks' bins away."""
    kicks = np.arange(0, 400) * T
    d = R.Driver(kicks)
    starts = [i * T + (0.1 if i >= 40 else 0.0) for i in range(201)]
    log = [d.cycle(starts[i], T, next_start=starts[i + 1]) for i in range(200)]
    assert d.clock.n == 40                   # the anchor and the 39 starts before the move
    assert x4_f(log[45:], 0) == 1.0


def test_every_kick_in_one_segment_through_remaps_and_jitter():
    """Jittered starts (+-1.3 frames) with S3's cycle doubling and halving every 11 cycles (each remap re-anchors the
    clock; the segment's edge carries over): the segments tile time exactly, each starting where the last one ended,
    so every kick between the first edge and the last lands in exactly one segment. An edge started afresh at a remap's
    anchor (half a bin before a jittered start) leaves a gap or an overlap there."""
    rng = np.random.default_rng(4)
    kicks = np.arange(800) * T + 0.25
    d = R.Driver(kicks)
    t, edges, placed = 0.25, [], 0
    for i in range(300):
        per = 2 * T if (i // 11) % 2 else T
        nxt = t + per + rng.uniform(-1.3, 1.3) / R.FPS
        ev = d.cycle(t, per, next_start=nxt)
        edges.append(ev["edges"])
        placed += int(ev["seg"].sum())
        t = nxt
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
    kq8 = np.floor(kicks * R.FPS * 256 + 0.5)
    assert placed == int(np.sum((kq8 >= edges[0][0]) & (kq8 < edges[-1][1]))), placed


def test_clock_known_answers():
    """BarClock alone, in Q8 frames: exact starts 8000 Q8 apart (31.25 frames, 16 bins of 500): each start's bin is
    16 k, each edge half a bin before it, an event at a segment's first and last half-bin lands in it; a start 1.6 bins
    off the line doesn't join the fit (GATE: 1.5 bins); the fit holds the spacing exactly."""
    c = R.BarClock()
    c.anchor(1000 * 256, 8000, 16, True)
    assert c.edge == -250
    for k in range(1, 11):
        step, seg = c.step(1000 * 256 + k * 8000)
        assert step == 16 and seg[1] == 16 * k and seg[3] == 16 * k * 500 - 250
    assert c.n == 11 and c.fit() == (0, 8000 * 256)
    lo, hi, elo, ehi = seg
    assert c.place(1000 * 256 + elo, seg) == 0 and c.place(1000 * 256 + ehi - 1, seg) == 15
    assert c.place(1000 * 256 + ehi, seg) is None and c.place(1000 * 256 + elo - 1, seg) is None
    step, _ = c.step(1000 * 256 + 11 * 8000 + 800)     # 1.6 bins late: not fitted, its bin 176 + 1.6 -> 178
    assert c.n == 11 and step == 18
    step, _ = c.step(1000 * 256 + 12 * 8000 + 200)     # 0.4 bin late: fitted
    assert c.n == 12 and step == 14


def test_causality():
    """Changing the kicks from cycle k on changes nothing the choice held before cycle k."""
    rng = np.random.default_rng(3)
    base = np.sort(rng.choice(np.arange(200), 70, replace=False)) * T
    k = 120
    alt = np.r_[base[base < (k - 0.5) * T], (np.arange(k, 200, 3) * T)]
    _, e1 = drive(base, 200)
    _, e2 = drive(alt, 200)
    for a, b in zip(e1[:k - 1], e2[:k - 1]):
        assert a["scored"] == b["scored"] and a["chosen"] == b["chosen"] and a["F"] == b["F"]


def test_horizons_read_further_along_the_bar():
    kc = kick_cycles_bar(10)
    d, _ = drive(np.asarray(kc) * T, 33)     # 33 cycles: x4's pointer at slot 1
    x4 = d.cc.cands[0]
    assert x4.ptr == 16
    got = [x4.predict(NB, h).any() for h in (1, 2, 3, 4)]
    assert got == [False, False, False, True]   # the next cycle is slot 1; slot 0 (the kick) is 4 cycles ahead
    assert x4.predict(NB, 4)[0]


def test_snap_stays_inside_the_cycle():
    """A hit on a segment's first bin whose same-cycle last bin expects a hit is not moved there: they are a cycle
    apart (S3's 1x snap would wrap; the candidates' doesn't)."""
    c = R.Candidate(4, 64)
    c.a[15], c.b[15] = 5.0, 0.0          # bin 15 (the segment's last) expects a hit strongly
    hits = np.zeros(NB, bool)
    hits[0] = True
    c.learn(hits)
    assert c.a[0] == 1.0 and c.a[15] == 5.0


# --- mutants (plan 3.3) --------------------------------------------------------------------------------------------


def _checks():
    out = {}
    for name, fn in [("beat", test_beat_periodic_one_bar_pattern_keeps_1x),
                     ("bar", test_bar_only_pattern_chooses_x4_at_the_derived_cycle),
                     ("x3", test_x3_meter_chooses_x3),
                     ("section", test_section_change_chooses_x4_within_the_derived_bars),
                     ("fill", test_a_fill_keeps_the_bar),
                     ("freeze", test_phase_alignment_through_a_freeze),
                     ("off_lock", test_phase_alignment_through_an_off_lock_cycle),
                     ("phase_correction", test_phase_alignment_through_a_phase_correction),
                     ("remap", test_remap_keeps_candidates_and_a_dormant_incumbent_hands_back),
                     ("dormant_frozen", test_a_dormant_incumbent_hands_back_on_a_frozen_cycle_too),
                     ("reset", test_cross_family_reset_and_long_silence_reform),
                     ("novelty", test_novelty_quarters_the_counts_and_restarts_the_section),
                     ("hysteresis", test_hysteresis_margin_dwell_and_ties),
                     ("own_leads", test_each_predictor_keeps_its_own_lead),
                     ("kept_scoring", test_scoring_reads_the_kept_hits),
                     ("jittered_starts", test_pointer_follows_an_anchor_through_jittered_starts),
                     ("reanchor", test_pointer_reanchors_at_a_remap),
                     ("bias", test_a_biased_stored_period_doesnt_drift),
                     ("jitter_1_3", test_jitter_of_1_3_frames_keeps_bar_f_1),
                     ("bias_and_jitter", test_bias_and_jitter_together),
                     ("no_tilt", test_a_phase_correction_doesnt_tilt_the_clock),
                     ("one_segment", test_every_kick_in_one_segment_through_remaps_and_jitter),
                     ("matching", test_matching_known_cases),
                     ("snap", test_snap_stays_inside_the_cycle)]:
        try:
            fn()
            out[name] = True
        except (AssertionError, KeyError, TypeError):   # a mutant without the clock's segments fails the check too
            out[name] = False
    return out


@contextmanager
def _patch(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def _non_causal(self, hits, s3a, s3b, period_f, novel, to_next=None, keep=None, seg=None, seg_keep=None):
    """Learns the cycle before scoring it."""
    hits = np.asarray(hits, bool)
    seg = hits if seg is None else np.asarray(seg, bool)
    nb, L = len(hits), len(seg)
    for c in self.cands:
        if c is not None and c.awake(nb) and self.fits(c, L):
            c.learn(seg)
    scored = {}
    lam = math.exp(-period_f / R.FPS / R.TAU_S)
    for k, pred in self.predictions(np.asarray(s3a, float), np.asarray(s3b, float), nb).items():
        h = hits
        if k:
            if not self.fits(self.cands[k - 1], L):
                continue
            pred, h = self.cands[k - 1].predict(L), seg
        m, d = R.max_matching(h, pred), int(h.sum() + pred.sum())
        self.M[k], self.D[k] = lam * self.M[k] + m, lam * self.D[k] + d
        scored[k] = (m, d)
    self.choose(nb, period_f / R.FPS)
    if novel:
        self.novelty()
    self.advance(nb if to_next is None else to_next)
    return scored


_orig_form = R.CycleChoiceRef.form


def _form_half_off(self, nb0):
    _orig_form(self, nb0)
    for c in self.cands:
        if c is not None:
            c.ptr = nb0 // 2


def _form_keeps(self, nb0):
    if not self.formed:
        _orig_form(self, nb0)


_orig_novelty = R.CycleChoiceRef.novelty


def _novelty_no_section(self):
    for c in self.cands:
        if c is not None:
            c.a *= 0.25
            c.b *= 0.25


def _circular_matching(hits, pred):
    n = len(hits)
    hs, ps = list(np.flatnonzero(hits)), list(np.flatnonzero(pred))
    used, m = set(), 0
    for h in hs:
        for q in ps:
            if q not in used and min(abs(q - h), n - abs(q - h)) <= 1:
                used.add(q)
                m += 1
                break
    return m


_orig_length = R.CycleChoiceRef.length
_orig_cycle = R.CycleChoiceRef.cycle


def _wrap_counted(self, hits, s3a, s3b, period_f, novel, to_next=None, keep=None, seg=None, seg_keep=None):
    """The pointer counts wraps (S3's bins per cycle) instead of following time, and learns S3's hits."""
    return _orig_cycle(self, hits, s3a, s3b, period_f, novel, None, keep)


_orig_anchor = R.BarClock.anchor


def _anchor_fresh(self, start_q8, cq, nb, fresh):
    """Every re-anchor starts the edge afresh at the new anchor (a remap's carried edge dropped)."""
    _orig_anchor(self, start_q8, cq, nb, True)


MUTANTS = {
    "non_causal": lambda: _patch(R.CycleChoiceRef, "cycle", _non_causal),
    "not_phase_aligned": lambda: _patch(R.CycleChoiceRef, "form", _form_half_off),
    "no_advance_frozen_or_off_lock": lambda: _patch(R.CycleChoiceRef, "advance", lambda self, bins: None),
    "wrap_counted_pointer": lambda: _patch(R.CycleChoiceRef, "cycle", _wrap_counted),
    "dormancy_on_learned_cycles_only": lambda: _patch(R.CycleChoiceRef, "skip",
                                                      lambda self, nb, bins: self.advance(bins)),
    "no_hysteresis": lambda: _multi([(R, "DWELL_S", 0.0), (R, "MARGIN", 0.0)]),
    "ties_to_longer": lambda: _patch(R.CycleChoiceRef, "length", lambda self, k, nb: -_orig_length(self, k, nb)),
    "circular_matching": lambda: _patch(R, "max_matching", _circular_matching),
    "snap_wraps_the_cycle": lambda: _patch(R, "segment_snap", lambda h, p: REP.snap(h, p)),
    "no_reform_at_s3_reset": lambda: _patch(R.CycleChoiceRef, "form", _form_keeps),
    "novelty_keeps_the_section": lambda: _patch(R.CycleChoiceRef, "novelty", _novelty_no_section),
    "scores_every_hit": lambda: _patch(R, "SCORE_KEPT", False),
    "one_lead_timer": lambda: _patch(R, "SEPARATE_LEADS", False),
    "pointer_rounds_each_step": lambda: _multi([(R, "PLACEMENT", "anchored"), (R, "ANCHORED", False)]),
    "stored_period_placement": lambda: _patch(R, "PLACEMENT", "anchored"),
    "no_fit": lambda: _patch(R, "FIT_GATE", 0),
    "no_fit_gate": lambda: _patch(R, "FIT_GATE", 10 ** 9),
    "edge_not_carried": lambda: _patch(R.BarClock, "anchor", _anchor_fresh),
}


@contextmanager
def _multi(patches):
    olds = [(o, n, getattr(o, n)) for o, n, _ in patches]
    for o, n, v in patches:
        setattr(o, n, v)
    try:
        yield
    finally:
        for o, n, v in olds:
            setattr(o, n, v)


def test_all_checks_pass_unmutated():
    assert all(_checks().values())


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_fails(name):
    with MUTANTS[name]():
        res = _checks()
    assert not all(res.values()), f"{name} passed every check: {res}"
