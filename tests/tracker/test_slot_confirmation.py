"""L1 for candidate 2's reference (slot_confirmation.py; KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md section 3.2): known
answers on synthetic hit, flag and count sequences, and the must-fail mutants (plan 3.3), each running the real
reference with one rule changed.

Expected values are derived here from the definitions (rho_b = (c + 1/2) / (n + 1), rho* the pooled rate of the bins
with at least half the most events, w = min(1, rho_b / rho*), exact fractions), never read from the reference.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import cycle_choice_xref as CX
import kick_choice_whatif as W
import repetition as REP
import slot_confirmation as SL

P = 30.0          # a beat cycle of 30 frames (0.48 s): 16 bins of 30 ms
NB = 16


def mask(idx, nb=NB):
    m = np.zeros(nb, bool)
    m[list(idx)] = True
    return m


def w_exact(c: list[float], n: list[float], b: int) -> Fraction:
    """The weight of an event in bin b from the definition, as a fraction (before Q8)."""
    nmax = max(n)
    top = [i for i in range(len(n)) if nmax == 0 or 2 * n[i] >= nmax]
    C, N = sum(Fraction(c[i]) for i in top), sum(Fraction(n[i]) for i in top)
    rho = (Fraction(c[b]) + Fraction(1, 2)) / (Fraction(n[b]) + 1)
    star = (C + Fraction(1, 2)) / (N + 1)
    return min(Fraction(1), rho / star)


def q8_of(fr: Fraction) -> int:
    return math.floor(fr * 256)


# --- the snap with destinations ----------------------------------------------------------------------------------------


def test_snap_dest_equals_s3s_snap():
    rng = np.random.default_rng(3)
    for _ in range(2000):
        nb = int(rng.choice([8, 16, 24]))
        h = rng.random(nb) < 0.3
        p = rng.random(nb)
        out, dest = SL.snap_dest(h, p)
        assert np.array_equal(out, REP.snap(h, p))
        assert sorted(dest.values()) == sorted(np.flatnonzero(out).tolist())
        assert all(abs((d - b + nb // 2) % nb - nb // 2) <= 1 for b, d in dest.items())


def test_segment_snap_dest_equals_the_choices_snap():
    import cycle_choice_ref as R
    rng = np.random.default_rng(4)
    for _ in range(1000):
        h = rng.random(16) < 0.3
        p = rng.random(16)
        out, dest = SL.segment_snap_dest(h, p)
        assert np.array_equal(out, R.segment_snap(h, p)) and all(0 <= d < 16 for d in dest.values())


# --- the weights -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("c,n", [
    ([0, 0, 0, 0], [0, 0, 0, 0]),                    # nothing seen: every weight 1
    ([10, 0, 0, 0], [10, 0, 5, 0]),                  # a confirmed bin and a never-confirmed one (in T)
    ([10, 0, 0, 1], [10, 0, 4, 1]),                  # a bin under half the most events is outside T
    ([0, 0, 0, 0], [20, 3, 12, 0]),                  # nothing confirmed anywhere: every weight 1
    ([5.25, 2.5, 0.75, 0], [10.5, 9.0, 3.0, 0]),     # fractional Q8 counts (novelty quarters)
    ([1, 0, 0, 0], [1, 0, 0, 0]),                    # one lucky event
])
def test_weights_known_answers(c, n):
    w = SL.weights_q8(np.array(c, float), np.array(n, float), "slot")
    assert w.tolist() == [q8_of(w_exact(c, n, b)) for b in range(len(c))]


def test_a_bin_whose_events_are_all_confirmed_is_the_reference_and_weighs_one():
    # one bin holds the most events, all confirmed; the others hold under half: rho_b = rho* exactly
    w = SL.weights_q8(np.array([12.0, 0, 1, 0]), np.array([12.0, 0, 5, 0]), "slot")
    assert w[0] == 256


def test_a_never_confirmed_bin_weighs_its_derived_share():
    # bins 0 (kicks, all confirmed, 20) and 8 (bass, never, 10) both in T: rho* = (20 + 1/2) / (30 + 1)
    c, n = np.zeros(16), np.zeros(16)
    c[0], n[0], n[8] = 20, 20, 10
    w = SL.weights_q8(c, n, "slot")
    want = Fraction(1, 2) / 11 / (Fraction(41, 2) / 31)
    assert w[8] == q8_of(want) and w[0] == 256


def test_gated_variant_and_its_edge():
    c, n = np.zeros(16), np.zeros(16)
    c[0], n[0], n[8] = 20, 20, 10
    g = SL.weights_q8(c, n, "gated")
    assert g[0] == 256 and g[8] == 0 and set(g.tolist()) <= {0, 256}
    # rho_b exactly rho* / 2 (derived): T = {0} with c0 = n0 = 3/2, so rho* = 2 / 2.5 = 0.8; bin 1 with c = 0 and
    # n = 1/4 (under half the most, so outside T): rho_1 = 0.5 / 1.25 = 0.4 = rho* / 2. The edge goes to 1; a Q8 step
    # more events in bin 1 drops it to 0
    edge = SL.weights_q8(np.array([1.5, 0.0]), np.array([1.5, 0.25]), "gated")
    assert edge[1] == 256
    assert SL.weights_q8(np.array([1.5, 0.0]), np.array([1.5, 0.25 + 1 / 256]), "gated")[1] == 0


# --- learning: expected counts, the link to S3 -------------------------------------------------------------------------


def test_expected_counts():
    rep = SL.WeightedRepetition(NB, P / 62.5, None, mode="given")
    wg = np.full(NB, 256)
    wg[3] = 64
    rep.step(mask([3]), conf=np.zeros(NB, bool), wgiven=wg)
    assert rep.alpha[3] == 0.25 and rep.beta[3] == 0.75
    assert np.all(rep.alpha[np.arange(NB) != 3] == 0) and np.all(rep.beta[np.arange(NB) != 3] == 1)
    assert rep.n[3] == 1 and rep.c[3] == 0


def synthetic_stream(seed: int, n_beats: int = 600):
    """Kick frames with jitter, a bass event between kicks half the time, a tempo step (x2 cycle: a remap), a 4 s gap
    (a freeze), a 35 s silence (a reset); and the cycles (start, period) covering them."""
    rng = np.random.default_rng(seed)
    kicks, cycles, t = [], [], 0.0
    for i in range(n_beats):
        per = P if i < 300 else 2 * P
        gap = 300 <= i < 309 or 420 <= i < 465
        if not gap:
            kicks.append(int(round(t + rng.integers(-1, 2))))
            if rng.random() < 0.5:
                kicks.append(int(round(t + per * 0.5)))
        cycles.append((t, per))
        t += per
    return kicks, cycles


def drive_compare(kicks, cycles, replays) -> list:
    """Step the replays on the cycles; after each, collect any state that differs from the first one."""
    lock = W.Lockstep(replays, {k: kicks for k in replays})
    bad = []
    names = list(replays)
    ref = replays[names[0]]
    prev = None
    for i, (s, per) in enumerate(cycles):
        frame, back = int(round(s)), float(round(s) - s)
        if prev is not None:
            lock.cycle(prev[0] - prev[1], prev[2], 0.0, (prev[0], prev[1]), (frame, back))
            for k in names[1:]:
                rp = replays[k]
                if (ref.rep is None) != (rp.rep is None):
                    bad.append((i, k, "active"))
                    continue
                if ref.rep is None:
                    continue
                if not (np.array_equal(ref.rep.alpha, rp.rep.alpha) and np.array_equal(ref.rep.beta, rp.rep.beta)):
                    bad.append((i, k, "s3"))
                for a, b in zip(ref.cc.cands, rp.cc.cands):
                    if (a is None) != (b is None) or (a is not None and not (
                            np.array_equal(a.a, b.a) and np.array_equal(a.b, b.b) and a.ptr == b.ptr)):
                        bad.append((i, k, "cand"))
                if (ref.cc.chosen, ref.cc.challenger) != (rp.cc.chosen, rp.cc.challenger):
                    bad.append((i, k, "choice"))
        prev = (frame, back, per)
    return bad


def test_every_weight_one_reproduces_s3_and_the_cycle_choice_count_for_count():
    kicks, cycles = synthetic_stream(5)
    ev_none = {k: (False, 256) for k in kicks}
    reps = {"ref": CX.Replay(), "none": SL.WeightedReplay(ev_none, "none"),
            "given1": SL.WeightedReplay({k: (False, 256) for k in kicks}, "given")}
    assert drive_compare(kicks, cycles, reps) == []
    log = reps["ref"].log
    assert any(e.get("remap") == "remap" for e in log) and any(e["frozen"] for e in log)
    assert any(e["formed"] for e in log[1:]) and any(e["novelty"] for e in log)


def test_slot_weights_change_the_counts_where_events_go_unconfirmed():
    kicks, cycles = synthetic_stream(6)
    beat = {int(round(s)) for s, _ in cycles}
    ev = {k: (any(abs(k - b) <= 1 for b in beat), 256) for k in kicks}
    reps = {"ref": CX.Replay(), "slot": SL.WeightedReplay(ev, "slot")}
    assert drive_compare(kicks, cycles, reps)


# --- the section rules ---------------------------------------------------------------------------------------------


def test_section_rules_follow_s3():
    per_s = P / 62.5
    rep = SL.WeightedRepetition(NB, per_s, None, mode="slot")
    for i in range(30):
        rep.step(mask([0, 8]), conf=mask([0]))
    assert rep.n[0] == 30 and rep.c[0] == 30 and rep.n[8] == 30 and rep.c[8] == 0
    c0, n0 = rep.c.copy(), rep.n.copy()
    # a sustained change: novelty quarters c and n with alpha and beta (Q8), then counts the cycle
    fired = None
    for k in range(6):
        cb, nb_ = rep.c.copy(), rep.n.copy()
        o = rep.step(mask([3, 11]), conf=mask([3]))
        if o["novelty"]:
            fired = (cb, nb_)
            break
    assert fired is not None
    cb, nb_ = fired
    want_c = SL.q8(cb * 0.25)
    want_c[3] += 1
    want_n = SL.q8(nb_ * 0.25)
    want_n[3] += 1
    want_n[11] += 1
    assert np.array_equal(rep.c, want_c) and np.array_equal(rep.n, want_n)
    # frozen cycles leave them; a long silence resets them
    c1, n1 = rep.c.copy(), rep.n.copy()
    outs = [rep.step(np.zeros(NB, bool)) for _ in range(10)]
    assert any(o["frozen"] for o in outs) and np.array_equal(rep.c, c1) and np.array_equal(rep.n, n1)
    for _ in range(int(32 / per_s) + 2):
        rep.step(np.zeros(NB, bool))
    assert not rep.c.any() and not rep.n.any()
    assert c0.any() and n0.any()


def test_remap_tiles_and_sums_the_slot_counts():
    rep = SL.WeightedRepetition(NB, P / 62.5, None, mode="slot")
    for _ in range(9):
        rep.step(mask([0, 8]), conf=mask([0]))
    c, n = rep.c.copy(), rep.n.copy()
    assert rep.remap(2 * P / 62.5) == "remap" and rep.nb == 2 * NB
    assert np.array_equal(rep.c, SL.q8(np.tile(c, 2) / 2)) and np.array_equal(rep.n, SL.q8(np.tile(n, 2) / 2))
    c2, n2 = rep.c.copy(), rep.n.copy()
    assert rep.remap(P / 62.5) == "remap" and rep.nb == NB
    assert np.array_equal(rep.c, c2.reshape(2, NB).sum(axis=0)) and np.array_equal(rep.n, n2.reshape(2, NB).sum(axis=0))


def test_the_ceiling_over_10000_cycles():
    rng = np.random.default_rng(8)
    rep = SL.WeightedRepetition(NB, P / 62.5, None, mode="slot")
    for _ in range(10000):
        rep.step(mask([0, 8]), conf=mask([0] + ([8] if rng.random() < 0.1 else [])))
    assert np.all(rep.alpha + rep.beta <= REP.COUNT_CEIL) and np.all(rep.n <= REP.COUNT_CEIL)
    assert np.all(rep.c <= rep.n)
    assert abs(rep.c[8] / rep.n[8] - 0.1) < 0.05 and rep.c[0] == rep.n[0]


# --- causality and the mixed slot --------------------------------------------------------------------------------------


def run_weights(rep_cls, flags_by_cycle, hits_by_cycle):
    rep = rep_cls(NB, P / 62.5, None, mode="slot")
    out = []
    for h, f in zip(hits_by_cycle, flags_by_cycle):
        rep.step(mask(h), conf=mask(f))
        out.append(dict(rep.last_w))
    return out


def causal_case():
    """Kicks in bin 0 (confirmed), bass in bin 8 (unconfirmed), 20 cycles; the flag of cycle 12's bass is flipped."""
    hits = [[0, 8]] * 20
    a = [[0]] * 20
    b = [[0]] * 12 + [[0, 8]] + [[0]] * 7
    return hits, a, b


def check_causal(rep_cls) -> bool:
    hits, a, b = causal_case()
    wa, wb = run_weights(rep_cls, a, hits), run_weights(rep_cls, b, hits)
    return wa[:13] == wb[:13] and wa[13:] != wb[13:]


def test_an_events_own_flag_doesnt_set_its_weight():
    assert check_causal(SL.WeightedRepetition)


def check_mixed(rep_cls) -> bool:
    """Bin 0 kicks always confirmed, bin 4 kicks confirmed half the time (soft attacks), bin 8 bass never: after 60
    cycles the mixed slot keeps weight >= 0.95, the bass slot under 0.1 (derived: rho_8 = 1/2 / 61 against rho* about
    1/2)."""
    rng = np.random.default_rng(2)
    rep = rep_cls(NB, P / 62.5, None, mode="slot")
    for _ in range(60):
        rep.step(mask([0, 4, 8]), conf=mask([0] + ([4] if rng.random() < 0.5 else [])))
    w = SL.weights_q8(rep.c, rep.n, "slot") if rep_cls is SL.WeightedRepetition else rep.weights_now()
    return w[4] >= 0.95 * 256 and w[8] < 0.1 * 256


def test_the_mixed_slot_keeps_its_kicks_and_the_bass_slot_is_down_weighted():
    assert check_mixed(SL.WeightedRepetition)


# --- mutants (plan 3.3): each must fail its case ---------------------------------------------------------------------


class CountsFirst(SL.WeightedRepetition):
    """Mutant: the event is counted before its weight is read (it votes for itself)."""

    def weighted_step(self, hits, conf=None, wgiven=None):
        self._conf = conf
        return super().weighted_step(hits, conf, wgiven)

    def weights_for(self, dest, wgiven):
        c, n = self.c.copy(), self.n.copy()
        for b, d in dest.items():
            n[d] += 1
            c[d] += 1 if self._conf[b] else 0
        w = SL.weights_q8(c, n, self.mode)
        return {b: int(w[d]) for b, d in dest.items()}


class TrackRate(SL.WeightedRepetition):
    """Mutant: one rate per track (the kcf proxy) instead of per bin."""

    def weights_now(self):
        C, N = self.c.sum(), self.n.sum()
        rho = (C + 0.5) / (N + 1)
        ci, ni = SL.to_q8_int(self.c), SL.to_q8_int(self.n)
        Ct, Nt = SL.reference(ci, ni)
        star = (Ct / 256 + 0.5) / (Nt / 256 + 1)
        return np.full(self.nb, min(256, int(256 * rho / star)))

    def weights_for(self, dest, wgiven):
        w = self.weights_now()
        return {b: int(w[d]) for b in dest for d in [dest[b]]}


class HitsOnly(SL.WeightedRepetition):
    """Mutant: alpha += w at a hit, beta unchanged there (not the expected counts)."""

    def weighted_step(self, hits, conf=None, wgiven=None):
        b0 = self.beta.copy()
        o = super().weighted_step(hits, conf, wgiven)
        h = np.asarray(hits, bool)
        self.beta[h] = b0[h]
        return o


def test_mutant_counting_first_fails_causality():
    assert not check_causal(CountsFirst)


def test_mutant_track_rate_fails_the_mixed_slot():
    assert not check_mixed(TrackRate)


def test_mutant_hits_only_fails_the_expected_counts():
    rep = HitsOnly(NB, P / 62.5, None, mode="given")
    wg = np.full(NB, 256)
    wg[3] = 64
    rep.step(mask([3]), conf=np.zeros(NB, bool), wgiven=wg)
    assert not (rep.alpha[3] == 0.25 and rep.beta[3] == 0.75)


def test_p_weight_control_known_answers():
    beta = 1541
    assert SL.p_weight_q8(beta, beta) == 128                 # at beta: 1/2
    assert SL.p_weight_q8(0, beta) == 0 and SL.p_weight_q8(-500, beta) == 0
    assert SL.p_weight_q8(beta * 3 // 2, beta) == 255 or SL.p_weight_q8(beta * 3 // 2, beta) == 256
    assert SL.p_weight_q8(2 * beta, beta) == 256
    assert SL.p_weight_q8(beta // 2, beta) == 0                     # half of beta: clipped at 0
    assert SL.p_weight_q8(1155, beta) == math.floor((256 * 1155 - 128 * beta) / beta) == 63   # 3/4 of beta: 1/4
