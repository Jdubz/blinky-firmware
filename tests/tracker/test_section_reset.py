"""L1 for the section reset on a new slot (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.7, "The section reset on a new
slot", 2026-12-06): repetition.Repetition(new_slot=True), and the cycle choice's driver over it. Known answers on
synthetic hit masks and event times, and the must-fail mutants (plan 3.3), each running the real reference with one
rule changed.

Expected values are derived here from the inputs and the rule's constants, never read from the reference:
  - a slot (bin b and its +-1 neighbours) is quiet while 1 - prod (1 - p_j) < 1/4, p_j = (alpha_j + 1/2) /
    (alpha_j + beta_j + 1);
  - on a quiet slot each learned cycle adds 7 for a hit within +-1 bin and subtracts 4 otherwise, floored at 0; a hit
    the snap left beside a hit bin that expects a hit more is that bin's slot hit twice, not a new slot's hit;
  - at 29 the counts reset and the cycle is learned into the fresh counts.

The case the design is for (techno-dub-groove on the chip's snare events, plan section 9): sparse false positives in
a snare-free intro keep S3's silence clock from ever freezing or resetting, so the memory learns ~40 s of "no snare",
and the backbeat that follows can't lift any p to the 0.4 a prediction needs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import cycle_choice_ref as R
import repetition as REP

NB = 16
T = 0.488                   # techno-dub-groove's beat (s): 16 bins of 30.5 ms
INTRO = 85                  # cycles of sparse false positives (41.5 s)
BACKBEAT_BIN = 8


# --- helpers -----------------------------------------------------------------------------------------------------------


def mask(*bins, nb=NB):
    m = np.zeros(nb, bool)
    m[list(bins)] = True
    return m


def fp_intro(n=INTRO, seed=3, avoid_last=(5, 6, 7, 8, 9, 10, 11), quiet_tail=4, avoid_all=()):
    """Sparse false positives: one every 3 or 4 cycles (0.5-0.7 per s, about techno-dub-groove's 1-3 per 5 s and
    never 2 s apart, so the silence clock never freezes), each in a seeded random bin; none near the backbeat's bin
    in the last `quiet_tail` cycles, so the slot's statistic is 0 when the backbeat starts (it drains 4 a cycle).
    `avoid_last` reaches two bins past the backbeat's slot (7-10): a false positive one bin outside can snap into the
    bin beside it, whose +-1 then touches the slot. avoid_all: bins no false positive ever lands in."""
    rng = np.random.default_rng(seed)
    out, t = [], 0
    while len(out) < n:
        gap = int(rng.integers(3, 5))
        for _ in range(gap - 1):
            out.append(mask())
        b = int(rng.integers(0, NB))
        while b in avoid_all:
            b = int(rng.integers(0, NB))
        if len(out) >= n - quiet_tail:
            while b in avoid_last:
                b = int(rng.integers(0, NB))
        out.append(mask(b))
        t += gap
    return out[:n]


def backbeat(n, jitter=True):
    """A hit every other cycle from the first, alternating bins 8 and 9 when jittered (a kick near a bin edge, as the
    chip's 16 ms event times against fractional cycle starts give: plan 4.7's snap)."""
    out = []
    for i in range(n):
        if i % 2 == 0:
            b = BACKBEAT_BIN + ((i // 2) % 2 if jitter else 0)
            out.append(mask(b))
        else:
            out.append(mask())
    return out


def run(cycles, new_slot=True, rep=None):
    rep = rep or REP.Repetition(NB, T, None, new_slot=new_slot)
    log = []
    for h in cycles:
        o = rep.step(h)
        log.append({**o, "p": rep.p().copy(), "g": rep.g.copy()})
    return rep, log


def pi_slot(alpha, beta, b):
    p = (alpha + 0.5) / (alpha + beta + 1.0)
    nb = len(p)
    return 1.0 - np.prod([1.0 - p[(b + d) % nb] for d in (-1, 0, 1)])


# --- the rule's constants --------------------------------------------------------------------------------------------


def test_weights_are_the_log_likelihood_ratio_rounded():
    """Reynolds & Stoumbos' Bernoulli CUSUM for a step from 1/4 to 1/2: hit ln(2), miss ln(1.5); 7 : 4 is within 3% of
    their ratio; the drift is negative at any tested rate (below 1/4) and positive at 1/2; 29 is one more than a
    one-bar fill on a beat cycle (4 consecutive hits)."""
    assert REP.SLOT_P0 == (1, 4)
    ratio = math.log(2.0) / math.log(1.5)
    assert abs(REP.SLOT_W_HIT / REP.SLOT_W_MISS - ratio) / ratio < 0.03
    assert 0.25 * REP.SLOT_W_HIT - 0.75 * REP.SLOT_W_MISS < 0
    assert 0.5 * REP.SLOT_W_HIT - 0.5 * REP.SLOT_W_MISS > 0
    assert REP.SLOT_H == 4 * REP.SLOT_W_HIT + 1


def test_quiet_slots_known_answers():
    nb = 8
    a, b = np.zeros(nb), np.full(nb, 30.0)        # p = 1/62 everywhere: pi = 1 - (61/62)^3 = 0.047
    assert REP.quiet_slots(a, b).all()
    a2 = a.copy()
    a2[3] = 30.0                                  # p 0.5 at bin 3: the slots of bins 2, 3, 4 aren't quiet
    assert REP.quiet_slots(a2, b).tolist() == [True, True, False, False, False, True, True, True]
    e = np.zeros(nb)                              # nothing learned: p = 1/2, pi = 7/8
    assert not REP.quiet_slots(e, e).any()
    # the circular neighbours: a loud bin 0 makes the slots of bins 7, 0 and 1 loud
    a3 = a.copy()
    a3[0] = 30.0
    assert REP.quiet_slots(a3, b).tolist() == [False, False, True, True, True, True, True, False]


def test_quiet_slots_exact_against_the_formula():
    """On random Q8 counts the exact test equals 1 - prod(1 - p) < 1/4 in float wherever the float is unambiguous;
    and the Fraction path (counts with no power-of-two denominator) equals it too."""
    rng = np.random.default_rng(7)
    n_cmp = 0
    for _ in range(300):
        nb = int(rng.integers(4, 40))
        a = np.floor(rng.uniform(0, 6, nb) * 256) / 256
        b = np.floor(rng.uniform(0, 60, nb) * 256) / 256
        q = REP.quiet_slots(a, b)
        for i in range(nb):
            pi = pi_slot(a, b, i)
            if abs(pi - 0.25) > 1e-9:
                assert q[i] == (pi < 0.25)
                n_cmp += 1
        thirds = a + 1.0 / 3.0                        # not dyadic: the Fraction path
        q3 = REP.quiet_slots(thirds, b)
        for i in range(nb):
            pi = pi_slot(thirds, b, i)
            if abs(pi - 0.25) > 1e-9:
                assert q3[i] == (pi < 0.25)
    assert n_cmp > 3000


def test_quiet_slots_at_the_boundary_is_exact():
    """A slot exactly at pi = 1/4 isn't quiet (the test is strict). Built from exact rationals, 1 - p = (beta + 1/2) /
    (alpha + beta + 1) with alpha 0: beta 7 gives 15/16, beta 3.5 gives 8/9, beta 4 gives 9/10, and 15/16 x 8/9 x 9/10
    = 3/4 exactly, so pi = 1/4. One Q8 step more of misses at bin 0 puts it just below."""
    nb = 3
    a = np.zeros(nb)
    b = np.array([7.0, 3.5, 4.0])
    assert math.isclose(pi_slot(a, b, 1), 0.25, rel_tol=0, abs_tol=1e-15)
    assert not REP.quiet_slots(a, b).any()        # exactly 1/4: not below it
    b2 = b.copy()
    b2[0] = 7.0 + 1.0 / 256                       # one Q8 step more of misses: just below 1/4
    assert REP.quiet_slots(a, b2).all()


def test_off_by_default():
    rep = REP.Repetition(NB, T, None)
    assert rep.new_slot is False
    _, log = run(fp_intro() + backbeat(60), new_slot=False)
    assert not any(o["new_slot"] for o in log)


# --- the case the design is for: sparse false positives, then a backbeat -----------------------------------------------


def expected_alarm_cycle(seq_hits):
    """The backbeat's slot statistic from 0, cycle by cycle (7 on a hit within +-1 bin, -4 otherwise, floored), and the
    first cycle it reaches 29 (the slot stays quiet throughout: asserted by the caller)."""
    g = 0
    for i, h in enumerate(seq_hits):
        g = max(0, g + (7 if h else -4))
        if g >= 29:
            return i
    return None


def test_sparse_false_positives_then_a_backbeat_today_never_predicts():
    """Today's S3 (no new-slot reset): the silence clock never freezes in the intro (no gap of 2 s), so the counts
    learn every intro cycle. The backbeat's jittered hits (bins 8 and 9) join in whichever of the two held more hits at
    its start (the snap: the bin beside a hit that expects it more takes it; here bin 9, asserted from the counts),
    which gains 1 in alpha per hit and 1 in beta per other cycle, while the other bin only learns misses: p never
    reaches 0.4 in 60 cycles (derived from the counts at the backbeat's start)."""
    intro = fp_intro()
    rep, log = run(intro + backbeat(60), new_slot=False)
    assert not any(o["frozen"] or o["reset"] for o in log)
    a0 = log[INTRO - 1]["p"] * (INTRO + 1) - 0.5           # alpha at the backbeat's start (every bin learned INTRO times)
    assert round(a0[9]) > round(a0[8]) and round(a0[9]) >= round(a0[10])
    hits = 0
    for i, h in enumerate(backbeat(60)):
        hits += int(h.any())
        n = INTRO + i + 1
        p9, p8 = (a0[9] + hits + 0.5) / (n + 1), (a0[8] + 0.5) / (n + 1)
        assert math.isclose(log[INTRO + i]["p"][9], p9, rel_tol=1e-9)
        assert math.isclose(log[INTRO + i]["p"][8], p8, rel_tol=1e-9)
        assert p9 < 0.4
    assert all(o["p"].max() < 0.4 for o in log[INTRO:])     # nothing predicted: S3's 1x reads p >= 0.4


def test_sparse_false_positives_then_a_backbeat_resets_at_the_derived_cycle():
    """With the new-slot reset: the slots of bins 8 and 9 (bins 7-10) are quiet when the backbeat starts (asserted from
    the counts) and see a hit within +-1 bin every other cycle (the jittered hits at 8 and 9 are both inside), so
    their statistic follows 7, 3, 10, 6, 13, ...: 29 at backbeat cycle 16. The counts reset there and learn that
    cycle: from then every bin's alpha + beta is the number of cycles since the alarm (the intro's misses are gone)."""
    intro = fp_intro()
    bb = backbeat(60)
    rep, log = run(intro + bb)
    pre = log[INTRO - 1]
    assert (pre["g"][7:11] == 0).all()
    p0 = pre["p"]
    for b in (8, 9):
        assert 1 - np.prod([1 - p0[(b + d) % NB] for d in (-1, 0, 1)]) < 0.25
    want = expected_alarm_cycle([h[7:11].any() for h in bb])
    assert want == 16
    alarms = [i - INTRO for i, o in enumerate(log) if o["new_slot"]]
    assert alarms == [want]
    assert not any(o["new_slot"] for o in log[:INTRO])         # never in the intro
    rep2, log2 = run(intro + bb[:want + 1])
    assert np.allclose(rep2.alpha + rep2.beta, 1.0)            # exactly the alarm cycle learned


def test_after_the_reset_the_backbeat_is_predicted():
    """Unjittered (jittered, the backbeat joins bin 9 by the snap: test_jittered_backbeat_is_predicted_after_the_reset):
    after the alarm the backbeat's bin holds p >= 1/2
    on every cycle (alternating hit and miss from a hit: (j + 1/2) / (2j + 1) and (j + 1/2) / 2j), so S3's 1x
    predicts it (p >= 0.4)."""
    intro = fp_intro()
    bb = backbeat(60, jitter=False)
    _, log = run(intro + bb)
    want = expected_alarm_cycle([h[7:10].any() for h in bb])
    assert [i - INTRO for i, o in enumerate(log) if o["new_slot"]] == [want] == [16]
    for i in range(want, 60):
        assert log[INTRO + i]["p"][BACKBEAT_BIN] >= 0.5, i
    _, base = run(intro + bb, new_slot=False)
    assert all(o["p"].max() < 0.4 for o in base[INTRO:])


def test_jittered_backbeat_is_predicted_after_the_reset():
    """Jittered (bins 8 and 9 alternating, as the chip's 16 ms events against fractional cycle starts give): the alarm
    cycle's hit is at bin 8 (backbeat cycle 16, an even pair) and is learned into the fresh counts; every later hit at 9
    has bin 8 beside it expecting more (it holds every hit so far, 9 none) and joins it, so bin 8 alternates hit and
    miss from a hit, p >= 1/2, and S3's 1x predicts it (bin 8 a circular local maximum at p >= 0.4). Until plan 10
    item 7's fix the snap needed p > 1/2 and the backbeat split into two bins of about 1/4 that nothing predicted."""
    intro = fp_intro()
    bb = backbeat(60)
    rep, log = run(intro + bb)
    want = expected_alarm_cycle([h[7:11].any() for h in bb])
    assert want == 16 and bb[want][8]
    for i in range(want, 60):
        p = log[INTRO + i]["p"]
        assert p[8] >= 0.5 and p[9] < 0.5, (i, p[8], p[9])
    a, b = rep.alpha, rep.beta
    assert np.flatnonzero(R.read(a, b)).tolist() == [8]


def test_a_slot_spread_over_its_neighbours_resets():
    """The slot is bin b with its +-1 neighbours: hits alternating between bins 7 and 9, two bins apart (the snap moves
    a hit one bin, and here neither neighbour expects more: no false positive ever lands in 5-11), are both inside bin
    8's slot, whose statistic follows 7, 3, 10, 6, ...: 29 at backbeat cycle 16, as the jittered backbeat's. Per bin
    they come every 4th cycle (7, -4, -4, -4: no alarm), so the rule needs the slot (mutant no_dilation)."""
    intro = fp_intro(avoid_all=(5, 6, 7, 8, 9, 10, 11))
    bb = [mask(7 if (i // 2) % 2 == 0 else 9) if i % 2 == 0 else mask() for i in range(60)]
    rep, log = run(intro + bb)
    pre = log[INTRO - 1]
    assert (pre["g"][6:11] == 0).all()
    assert 1 - np.prod([1 - pre["p"][b] for b in (7, 8, 9)]) < 0.25
    want = expected_alarm_cycle([h[7:10].any() for h in bb])
    assert want == 16
    assert [i - INTRO for i, o in enumerate(log) if o["new_slot"]] == [want]


def test_partial_reset_is_not_enough():
    """Why a full reset: S3's novelty quarter (x0.25) at the same alarm leaves about a quarter of the intro's misses,
    and p stays under 0.4 for most of the remaining backbeat (mutant: must fail the derived-cycle test)."""
    orig = REP.Repetition.reset

    def quarter(self):
        self.alpha *= REP.NOVELTY_KEEP
        self.beta *= REP.NOVELTY_KEEP
        self.g = np.zeros(self.nb, int)
    REP.Repetition.reset = quarter
    try:
        with pytest.raises(AssertionError):
            test_after_the_reset_the_backbeat_is_predicted()
        with pytest.raises(AssertionError):
            test_sparse_false_positives_then_a_backbeat_resets_at_the_derived_cycle()
    finally:
        REP.Repetition.reset = orig


def test_false_positives_continuing_through_the_backbeat():
    """The same with the false positives continuing over the backbeat: the alarm still comes (within 30 cycles: the
    other slots' false positives don't touch the backbeat's statistic unless they land within +-1 bin of it)."""
    intro = fp_intro()
    bb = backbeat(60)
    more = fp_intro(n=60, seed=11, avoid_last=(), quiet_tail=0)
    seq = [x | y for x, y in zip(bb, more)]
    _, log = run(intro + seq)
    alarms = [i - INTRO for i, o in enumerate(log) if o["new_slot"]]
    assert alarms and 0 <= alarms[0] <= 30


def test_sparse_false_positives_alone_never_reset():
    """The null: 20 minutes of the intro's false positives (one every 3-4 cycles, random bins) never alarm. A slot
    sees a hit within +-1 bin at about 3/16 of the false-positive rate (under 0.07 a cycle), far below the 1/4 the
    weights are set at."""
    _, log = run(fp_intro(n=2460, seed=5, avoid_last=(), quiet_tail=0))
    assert not any(o["new_slot"] for o in log)


def test_the_memory_forms_today_and_with_the_reset():
    """The cycle choice over S3 (cycle_choice_ref.Driver, event times on a beat grid): today, no predictor predicts a
    backbeat hit in the 50 cycles after the intro (S3's 1x as above; a x2 candidate formed at activation has learned
    the intro's ~42 cycles at its bin as misses and needs more than 25 hits to reach p 0.4); with the reset the
    candidates re-form at the alarm and a predictor that folds the backbeat (x2 or x4) predicts its hits."""
    intro = fp_intro()
    bb = backbeat(50, jitter=False)
    times = [i * T + (b + 0.0) * T / NB for i, h in enumerate(intro + bb) for b in np.flatnonzero(h)]
    for new_slot in (False, True):
        d = R.Driver(np.asarray(times), new_slot=new_slot)
        evs = d.run_grid(T, INTRO + 50)
        m_after = sum(ev["scored"][ev["chosen"]][0] for ev in evs[INTRO:] if ev["scored"])
        if not new_slot:
            assert m_after == 0
            assert not any(ev.get("new_slot") for ev in evs)
        else:
            alarm = [i for i, ev in enumerate(evs) if ev.get("new_slot")]
            assert alarm == [INTRO + 16]            # the same derived cycle (no jitter: bins 7-9 see each hit)
            assert m_after >= 10
            late = evs[INTRO + 35:]
            assert any(ev["chosen"] != 0 for ev in late)   # a bar candidate chosen by the end
            assert sum(ev["scored"][ev["chosen"]][0] for ev in late if ev["scored"]) >= 6


# --- kicks: the same change must not reset steady patterns ------------------------------------------------------------


def four_floor(n, drop=0.2, jitter=True, seed=1, fp_rate=0.0):
    """A kick per beat cycle at bin 0 (jittered to bin 1 on alternate kicks), 20% dropped, plus optional bass-like
    false positives at random bins."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        m = mask()
        if rng.random() >= drop:
            m[1 if (jitter and i % 2) else 0] = True
        if fp_rate and rng.random() < fp_rate:
            m[int(rng.integers(0, NB))] = True
        out.append(m)
    return out


def test_steady_kicks_never_reset():
    """10 minutes of four-on-the-floor with 20% drops and one-bin jitter: the kick's slot is never quiet (p near 1),
    its neighbours' slots include it, the jittered kicks snap to bin 0 before the test; no alarm."""
    _, log = run(four_floor(1230))
    assert not any(o["new_slot"] for o in log)


def test_steady_kicks_with_bass_false_positives_never_reset():
    _, log = run(four_floor(1230, fp_rate=0.25, seed=2))
    assert not any(o["new_slot"] for o in log)


@pytest.fixture
def no_novelty(monkeypatch):
    """S3's own novelty (repPred below its average, x0.25) off: the new-slot rule alone (novelty is tested in
    test_repetition.py). The tests with it on are beside each of these."""
    monkeypatch.setattr(REP, "NOVELTY_CYCLES", 10 ** 9)


def fill_stream():
    seq = []
    for bar in range(40):
        for beat in range(4):
            m = mask(0)
            if bar % 8 == 7:
                m[[4, 8, 12]] = True
            seq.append(m)
    return seq


def test_one_bar_fill_every_8_bars_never_resets(no_novelty):
    """Kicks on every beat; every 8 bars a one-bar fill puts hits at bins 4, 8 and 12 on 4 consecutive beat cycles
    (a 16th-note roll). Each fill slot reaches 4 x 7 = 28 < 29 and drains before the next fill (28 cycles x 4)."""
    _, log = run(fill_stream())
    assert not any(o["new_slot"] for o in log)
    assert max(int(o["g"].max()) for o in log) == 28


def test_one_bar_fill_with_novelty_on_never_resets():
    """With S3's novelty on, the fill's surprise fires it (x0.25): the fill slots' p rises past the gate, their
    statistic goes to 0, and no new-slot reset follows (the two rules don't stack)."""
    _, log = run(fill_stream())
    assert any(o["novelty"] for o in log)
    assert not any(o["new_slot"] for o in log)


def test_two_bar_fill_resets_the_limit(no_novelty):
    """The limit, documented: 8 consecutive cycles of new hits reset at the 5th (35 >= 29)."""
    seq = [mask(0) for _ in range(64)] + [mask(0, 8) for _ in range(8)] + [mask(0) for _ in range(8)]
    _, log = run(seq)
    assert [i - 64 for i, o in enumerate(log) if o["new_slot"]] == [4]


def straddling_kicks(n):
    """A kick per beat cycle at bin 0 while the cycle starts run late against the kicks by about half a bin (synthetic
    A7 after its 40 ms kick displacement, while the phase follows it: plan section 9, the overshoot): on two cycles in
    three the next kick arrives a bin early, at bin 15, beside this cycle's own kick at bin 0 (circularly), and the
    cycle after it then starts with no kick of its own. The sequence of A7's chip cycles at 26.8-31.5 s on loop-jitter
    seed 1 (#385)."""
    return [mask(0) for _ in range(64)] + [mask(0, NB - 1), mask(0, NB - 1), mask()] * (n // 3)


def test_the_next_kick_a_bin_early_is_not_a_new_slot():
    """The snap can't move the early kick to bin 0 (bin 0 already holds this cycle's kick), so it stays at bin 15, where
    S3's scoring credits it to bin 0 (its +-1 tolerance) but slot 14 (bins 13-15, quiet) would count it as a new slot:
    7, 14, 10, 17, 24, 20, 27, 34, an alarm at the 8th cycle (derived below), though nothing new is there. A hit the snap
    left beside a hit bin that expects a hit more (higher p) is that bin's slot hit twice in one cycle, not a new slot
    (repetition.same_slot_twice): no alarm in 10 minutes, and slot 14's statistic never rises."""
    seq = straddling_kicks(1170)
    today = expected_alarm_cycle([h[13:16].any() for h in seq[64:]])
    assert today == 7                                      # what counting every hit gives (the mutant below)
    _, log = run(seq)
    assert not any(o["new_slot"] or o["reset"] for o in log)
    assert max(int(o["g"][NB - 2]) for o in log) == 0


def test_a_steady_slot_at_two_fifths_never_resets():
    """A pattern element the memory already half-expects (bin 8 hit on 2 cycles in 5, p near 0.4) is never tested
    (pi >= 1/4), whatever its order: no alarm in 10 minutes."""
    seq = [mask(0, 8) if i % 5 in (0, 2) else mask(0) for i in range(1230)]
    _, log = run(seq)
    assert not any(o["new_slot"] for o in log)


def test_breakdown_then_the_same_pattern_never_resets():
    """Kicks, 15 s of nothing (frozen after 2 s), the same kicks: the kick slots aren't quiet; no alarm."""
    seq = [mask(0) for _ in range(64)] + [mask() for _ in range(31)] + [mask(0) for _ in range(64)]
    _, log = run(seq)
    assert any(o["frozen"] for o in log)
    assert not any(o["new_slot"] or o["reset"] for o in log)


def section_change():
    return [mask(0) for _ in range(64)] + [mask(0), mask(8), mask(8), mask()] * 8


def test_section_change_resets_at_the_derived_cycle(no_novelty):
    """A4 on hit masks: 64 cycles of a kick per beat at bin 0, then a breakbeat (beat 1 at bin 0, beats 2 and 3 at bin
    8, beat 4 empty). Bins 7-9 are quiet (64 misses each). Their statistic from the change: 0, 7, 14, 10, 6, 13, 20,
    16, 12, 19, 26, 22, 18, 25, 32: the alarm at cycle 14 after the change (bar 4)."""
    seq = section_change()
    _, log = run(seq)
    want = expected_alarm_cycle([h[7:10].any() for h in seq[64:]])
    assert want == 14
    alarms = [i - 64 for i, o in enumerate(log) if o["new_slot"]]
    assert alarms[:1] == [want]
    assert not any(o["new_slot"] for o in log[:64])


def test_section_change_with_novelty_on():
    """With S3's novelty on, the memory that predicted the old pattern sees the change as a repPred drop and quarters
    its counts (S3's partial reset, plan 4.7) before the new slot's statistic gets there; the quarter lifts the new
    slot past the gate and no new-slot reset follows. The new rule is for the memory that predicted nothing."""
    _, log = run(section_change())
    assert any(o["novelty"] for o in log[64:])
    assert not any(o["new_slot"] for o in log)


def expected_frozen(seq):
    """S3's silence clock on a hit sequence (0.488 s cycles): frozen once 2 s pass without a hit."""
    quiet, out = 0.0, []
    for h in seq:
        quiet = 0.0 if h.any() else quiet + T
        out.append(quiet >= REP.FREEZE_S)
    return out


def test_frozen_cycles_hold_the_statistic():
    """The backbeat with a 3.9 s gap (its last hit, then 8 empty cycles) inside it: the statistic is held
    over the frozen cycles, so the alarm comes after the same learned cycles' evidence. Derived: S3's silence clock on
    the hits gives the frozen cycles; the learned cycles' hit sequence gives the alarm."""
    intro = fp_intro()
    bb = backbeat(14) + [mask() for _ in range(7)] + backbeat(40)
    rep, log = run(intro + bb)
    frozen = [o["frozen"] for o in log[INTRO:]]
    assert frozen == expected_frozen(bb) and sum(frozen) == 4
    assert log[INTRO + 16]["g"][8] == 9 and log[INTRO + 20]["g"][8] == 9   # 25 at the last hit, 4 misses, then held
    learned = [h[7:11].any() for h, fz in zip(bb, frozen) if not fz]
    want_learned = expected_alarm_cycle(learned)
    idx = [i for i, fz in enumerate(frozen) if not fz][want_learned]
    assert [i - INTRO for i, o in enumerate(log) if o["new_slot"]] == [idx]


def test_remap_and_reset_zero_the_statistic():
    rep, _ = run(fp_intro() + backbeat(10))
    assert rep.g.max() > 0
    rep.remap(2 * T)
    assert rep.nb == 2 * NB and not rep.g.any() and rep.g.shape == (2 * NB,)
    rep2, _ = run(fp_intro() + backbeat(10))
    rep2.reset()
    assert not rep2.g.any()


# --- mutants (plan 3.3): each must fail at least one test above ----------------------------------------------------------


class _patch:
    def __init__(self, obj, name, value):
        self.obj, self.name, self.value = obj, name, value

    def __enter__(self):
        self.old = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.value)

    def __exit__(self, *a):
        setattr(self.obj, self.name, self.old)


def _per_bin_gate(alpha, beta):
    p = (alpha + 0.5) / (alpha + beta + 1.0)
    return p < 0.25


def _frozen_updates(self, hits):
    """S3's step, but the new-slot statistic also counts frozen cycles as misses."""
    o = _orig_step(self, hits)
    if o["frozen"] and self.new_slot:
        self.g = np.where(REP.quiet_slots(self.alpha, self.beta), np.maximum(0, self.g - REP.SLOT_W_MISS), 0)
    return o


_orig_step = REP.Repetition.step


def _no_reset_step(self, hits):
    orig = self.reset
    self.reset = lambda: setattr(self, "g", np.zeros(self.nb, int))
    try:
        return _orig_step(self, hits)
    finally:
        self.reset = orig


MUTANTS = {
    "no_dilation": (lambda: _patch(REP, "dilate", lambda h: np.asarray(h, bool)), test_a_slot_spread_over_its_neighbours_resets),
    "per_bin_gate": (lambda: _patch(REP, "quiet_slots", _per_bin_gate), test_steady_kicks_never_reset),
    "no_misses": (lambda: _patch(REP, "SLOT_W_MISS", 0), test_sparse_false_positives_alone_never_reset),
    "threshold_28": (lambda: _patch(REP, "SLOT_H", 28), "fill_no_novelty"),
    "detect_without_reset": (lambda: _patch(REP.Repetition, "step", _no_reset_step),
                             test_after_the_reset_the_backbeat_is_predicted),
    "frozen_cycles_count": (lambda: _patch(REP.Repetition, "step", _frozen_updates),
                            test_frozen_cycles_hold_the_statistic),
    "gate_at_one_half": (lambda: _patch(REP, "SLOT_P0", (1, 2)), test_a_steady_slot_at_two_fifths_never_resets),
}


def _unsnapped_step(self, hits):
    """The CUSUM on the raw hits (before the snap): a jittered kick one bin off the kick's bin counts at its own slot."""
    orig = REP.snap
    REP.snap = lambda h, p: h.copy()
    try:
        # learning still snaps: only the statistic sees the raw hits
        g_before = self.g.copy()
        a, b = self.alpha.copy(), self.beta.copy()
        REP.snap = orig
        o = _orig_step(self, hits)
        if self.new_slot and not o["frozen"] and not o["new_slot"]:
            self.g, alarm = REP.slot_step(g_before, hits, a, b)
            if alarm:
                self.reset()
                o["new_slot"] = o["reset"] = True
        return o
    finally:
        REP.snap = orig


MUTANTS["every_hit_counts"] = (lambda: _patch(REP, "same_slot_twice", lambda hits, p: np.zeros(len(hits), bool)),
                               test_the_next_kick_a_bin_early_is_not_a_new_slot)
MUTANTS["unsnapped_hits"] = (lambda: _patch(REP.Repetition, "step", _unsnapped_step), test_steady_kicks_never_reset)


def _floor_snap(hits, p):
    """The snap before plan 10 item 7's fix: the neighbour must also expect a hit, p > 1/2."""
    import test_subframe
    return test_subframe.floor_snap(hits, p)


MUTANTS["snap_floor"] = (lambda: _patch(REP, "snap", _floor_snap), test_jittered_backbeat_is_predicted_after_the_reset)


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_fails(name, monkeypatch):
    make, test = MUTANTS[name]
    if test == "fill_no_novelty":
        monkeypatch.setattr(REP, "NOVELTY_CYCLES", 10 ** 9)
        test = lambda: test_one_bar_fill_every_8_bars_never_resets(None)  # noqa: E731
    with make():
        with pytest.raises(AssertionError):
            test()
