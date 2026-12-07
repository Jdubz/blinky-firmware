"""L0 tests of M1, the ceiling decomposition (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.13), on synthetic labels with
known answers, its regression against phase 0 on the current complete reviews, and its mutation checks (plan 3.3).
Expected values are derived here from how each case is built.
"""

import json

import numpy as np
import pytest

import ceiling_study as M
import phase2_study as P2
import repetition as REP
import synth as S

BPM = 124.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
STEP = BAR / 16


def times_of(bars, origin=0.0):
    """Hit times from per-bar step lists (16 steps a bar)."""
    return np.array([origin + b * BAR + s * STEP for b, steps in enumerate(bars) for s in steps], float)


def end_of(bars):
    return len(bars) * BAR


def score(bars, **kw):
    return M.score_class(times_of(bars), 0.0, BAR, end_of(bars), **kw)


# --- known answers --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", [S.FOUR_FLOOR["K"], S.BREAKBEAT["K"]])
def test_steady_one_bar_pattern_every_predictor_is_one(pattern):
    r = score([pattern] * 64)
    assert r["bars_scored"] == 60                        # from the 5th bar
    for name in M.PREDICTORS:
        assert r[name]["f"] == pytest.approx(1.0), name
    assert r["breaks"] == []
    for name in M.HORIZON_PREDICTORS:
        for h in (1, 2, 4):
            assert r[name]["horizons"][h] == pytest.approx(1.0), (name, h)


def a11_bars(cls, n=64):
    return [S.TWO_BAR[b % 2][cls] for b in range(n)]


def expected_p1_two_bar(n_bars, a_steps, b_steps, h=1, first_target=4):
    """P1 folds A11's two bars on one. Its memory at bar n's start (0-based, A on even n) has seen ceil(n/2) A bars and
    floor(n/2) B bars, without forgetting. A step in both bars has p -> 1; a step only in A or only in B has p =
    (count + 1/2) / (n + 1) with count ceil(n/2) or floor(n/2): 0.5, or 0.5 -+ 0.5/(n + 1), at least 0.4 from n = 4 on.
    So from the scored bars on, P1 predicts both bars' steps in every bar, at every horizon (the memory at bar
    T - h + 1 is past n = 4 too). F per bar from the matches, mean over the target bars."""
    a, b = set(a_steps), set(b_steps)
    f = []
    for T in range(first_target, n_bars):
        assert T - h + 1 >= 4
        actual = a if T % 2 == 0 else b
        pred = a | b
        m = len(actual & pred)
        f.append(2 * m / (len(actual) + len(pred)))
    return float(np.mean(f))


def test_two_bar_pattern_needs_two_bar_memory():
    """A11's kicks (bar 2 moves the kick on step 10 to step 3): P2 and P4 predict every bar; P1 doesn't. PS predicts
    every bar but the first scored one (bar 4): with PS's founding of 2026-12-07 (a pattern founded when seen twice) B is
    founded at bar 3, so before bar 4 the table has seen no B->A and splits A and B half and half: A's 3 kicks plus B's
    step 3, one extra prediction: F 6/7 there, 1 on the others, mean over the bars scored."""
    r = score(a11_bars("K"))
    for name in ("P2", "P4"):
        assert r[name]["f"] == pytest.approx(1.0), name
    n = r["bars_scored"]
    assert r["PS"]["f"] == pytest.approx((n - 1 + 6 / 7) / n, abs=1e-12)
    exp = expected_p1_two_bar(64, S.TWO_BAR[0]["K"], S.TWO_BAR[1]["K"])
    assert exp == pytest.approx(6 / 7)                     # every bar: its 3 kicks among the 4 predicted
    assert r["P1"]["f"] == pytest.approx(exp, abs=1e-9)
    assert r["P1"]["f"] < 1.0


def test_two_bar_snare_pickup():
    """A11's snares (B adds a pickup on step 14): the same derivation predicts 4, 12 and 14 in every bar: A bars 4/5,
    B bars 1."""
    r = score(a11_bars("S"))
    exp = expected_p1_two_bar(64, S.TWO_BAR[0]["S"], S.TWO_BAR[1]["S"])
    assert exp == pytest.approx(0.9)
    assert r["P1"]["f"] == pytest.approx(exp, abs=1e-9)
    assert r["P2"]["f"] == pytest.approx(1.0)


def test_two_bar_pattern_horizons():
    """P2 at horizon h predicts bar T from the memory at bar T - h + 1, whose slot for T holds the bars of T's parity
    before it: exact at every horizon. P1 at horizon h: the derivation above, on the bars every horizon reaches (from
    the 4th bar after the first scored one): 6/7 at every horizon (its one slot doesn't age)."""
    r = score(a11_bars("K"))
    first_target = 4 + max((1, 2, 4)) - 1
    for h in (1, 2, 4):
        assert r["P2"]["horizons"][h] == pytest.approx(1.0), h
        exp = expected_p1_two_bar(64, S.TWO_BAR[0]["K"], S.TWO_BAR[1]["K"], h, first_target)
        assert r["P1"]["horizons"][h] == pytest.approx(exp, abs=1e-9), h
    assert expected_p1_two_bar(64, S.TWO_BAR[0]["K"], S.TWO_BAR[1]["K"], 4, first_target) == pytest.approx(6 / 7)


def fill_bars(n, every, fill=(0, 3), first_fill=None):
    """Breakbeat kicks with a fill bar (kicks on `fill`) every `every` bars: bars first_fill, first_fill + every, ..."""
    first_fill = every - 1 if first_fill is None else first_fill
    return [list(fill) if (b - first_fill) % every == 0 and b >= first_fill else S.BREAKBEAT["K"] for b in range(n)]


def test_a_fill_bar_breaks_and_the_next_bar_does_not():
    """The fill's kicks (0 and 3) against the predicted breakbeat (0, 6, 10): 1 match, F = 2/5 < 0.5. The fill's step 3
    stays below p 0.5, so the bar after it is predicted right."""
    r = score(fill_bars(64, 8))
    f = r["P1"]["f_bar"]
    assert f[7] == pytest.approx(0.4) and f[15] == pytest.approx(0.4)
    assert f[8] == pytest.approx(1.0) and f[16] == pytest.approx(1.0)
    assert r["breaks"] == list(range(7, 64, 8))


def phrase(bars, markers_bars):
    return M.phrase_part(times_of(bars), 0.0, BEAT, end_of(bars), [m * BAR for m in markers_bars])


def test_fill_every_8_bars_breaks_at_the_last_bar_of_the_phrase():
    ph = phrase(fill_bars(64, 8), [0])
    h8, h16 = ph["mod8"], ph["mod16"]
    assert h8["breaks"] == [0] * 7 + [8]                  # bars 7, 15, ..., 63
    assert h16["breaks"][7] == 4 and h16["breaks"][15] == 4 and sum(h16["breaks"]) == 8
    assert h8["met"] and h16["met"]


def test_fill_every_7_bars_spreads_over_the_positions():
    """Fills at bars 6, 13, ..., 111: (7k - 1) mod 8 runs through every position twice. The share at position 7 is
    1/8, not the 2/8 the rule asks for."""
    ph = phrase(fill_bars(116, 7), [0])
    assert ph["mod8"]["breaks"] == [2] * 8
    assert ph["mod8"]["last_share"] == pytest.approx(1 / 8)
    assert not ph["mod8"]["met"]


def test_a_marker_one_bar_later_shifts_the_histogram_by_one():
    base = phrase(fill_bars(64, 8), [0])["mod8"]["breaks"]
    moved = phrase(fill_bars(64, 8), [1])["mod8"]["breaks"]
    assert moved == list(np.roll(base, -1))


def extra_bar_track():
    """Four 8-bar phrases (fills on their 8th bar), one extra bar before the next section (Rocha 2013), then four more
    8-bar phrases from bar 33, fills on their 8th bars (40, 48, 56, 64). Markers at 0 and 33."""
    bars = fill_bars(32, 8) + [S.BREAKBEAT["K"]] + fill_bars(32, 8)
    return bars, [0, 33]


def test_an_extra_bar_before_a_section_doesnt_move_the_histogram():
    bars, markers = extra_bar_track()
    ph = phrase(bars, markers)
    assert ph["breaks"] == [7, 15, 23, 31, 40, 48, 56, 64]
    assert ph["mod8"]["breaks"] == [0] * 7 + [8]


def test_phrase_bars_are_phased_at_the_first_marker():
    """track_grid's origin may be any beat: a marker on beat 3 of the origin's bar re-phases the bars to it."""
    assert M.phrase_origin(0.0, BEAT, 2 * BEAT) == pytest.approx(2 * BEAT)
    assert M.phrase_origin(0.0, BEAT, 9 * BAR) == pytest.approx(0.0)
    idx, off = M.marker_bars([9 * BAR + 0.01], 0.0, BAR)
    assert idx == [9] and off[0] == pytest.approx(0.01 / BAR)


def test_ps_learns_which_bar_follows_which():
    """A B A C repeating (mutually dissimilar bars): after B and after C it predicts A with p -> 1; after A, B and C at
    0.5 each. B is founded at its second repeat (seen twice: PS's founding since 2026-12-07), so with PS's prior over
    the 3 stored patterns, when B is the n-th repeat's B it has been followed by A n - 2 times:
    p(A | B) = (n - 2 + 1/2) / (n - 2 + 3/2)."""
    nb = REP.n_bins(BAR)
    pats = {"A": [0, 8], "B": [4, 12], "C": [2, 6, 10, 14]}
    mask = {k: REP.cycle_hits(times_of([v]), 0.0, BAR, nb) for k, v in pats.items()}
    model = M.BarSequence(nb, BAR)
    seen = {}
    n = 50
    for _ in range(n):
        for name in "ABAC":
            model.learn(mask[name])
            seen[name] = model.next_probs()
    a, b, c = 0, 1, 2                                     # stored in order of first appearance
    assert len(model.alpha) == 3
    assert seen["B"][a] == pytest.approx((n - 1.5) / (n - 0.5), abs=1e-9) and seen["B"][a] > 0.95
    assert seen["C"][a] > 0.95
    assert seen["A"][b] == pytest.approx(0.5, abs=0.02) and seen["A"][c] == pytest.approx(0.5, abs=0.02)


def test_ps_holds_at_most_four_patterns():
    """Eight patterns, each bar seen twice in a row: the first four are founded on their second bars; the next four find
    every slot matched within the last PS_STALE bars, so none replaces one, and four stay stored. Seen once each, none
    is founded."""
    nb = REP.n_bins(BAR)
    model = M.BarSequence(nb, BAR)
    for steps in ([0], [4], [8], [12], [2], [6], [10], [14]):
        for _ in range(2):
            model.learn(REP.cycle_hits(times_of([steps]), 0.0, BAR, nb))
    assert len(model.alpha) == M.PS_CLUSTERS
    once = M.BarSequence(nb, BAR)
    for steps in ([0], [4], [8], [12], [2], [6], [10], [14]):
        once.learn(REP.cycle_hits(times_of([steps]), 0.0, BAR, nb))
    assert len(once.alpha) == 0


def random_bars(seed, n=48):
    rng = np.random.default_rng(seed)
    pool = [[0, 4, 8, 12], [0, 6, 10], [0, 3, 8], [0, 8, 10, 14], [0, 2, 8]]
    return [pool[i] for i in rng.integers(0, len(pool), n)]


def all_predictions(bars):
    t = times_of(bars)
    probs, mem = M.predictions(t, 0.0, BAR, 0, len(bars) - 1)
    hz = {(name, T, h): mem[name].p(T - h + 1, h) for name in M.HORIZON_PREDICTORS
          for T in range(3, len(bars)) for h in (1, 2, 4)}
    return probs, hz


def check_causal(seed):
    bars = random_bars(seed)
    n = 20
    later = bars[n + 1:]
    shuffled = bars[: n + 1] + [later[i] for i in np.random.default_rng(seed + 9).permutation(len(later))]
    assert shuffled != bars
    p0, h0 = all_predictions(bars)
    p1, h1 = all_predictions(shuffled)
    for name in M.PREDICTORS:
        for b in range(0, n + 2):
            if b in p0[name] or b in p1[name]:
                assert np.array_equal(p0[name][b], p1[name][b]), (name, b)
    for (name, T, h), v in h0.items():
        if T <= n + 1:
            assert np.array_equal(v, h1[(name, T, h)]), (name, T, h)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_causality_shuffling_later_bars_changes_no_earlier_prediction(seed):
    check_causal(seed)


def test_scored_bars_skip_breakdowns_but_count_a_drop_out():
    """A one-bar drop-out (no kicks, kicks either side) is scored (F 0: everything predicted is missed); no bar of a
    16-bar gap is, nor the empty bar after the music ends."""
    bars = [S.FOUR_FLOOR["K"]] * 20 + [[]] + [S.FOUR_FLOOR["K"]] * 10 + [[]] * 16 + [S.FOUR_FLOOR["K"]] * 10
    r = score(bars)
    f = r["P1"]["f_bar"]
    assert f[20] == 0.0
    assert all(b not in f for b in range(31, 47))
    assert max(f) == len(bars) - 1 and r["last"] == len(bars)


def test_a_hit_just_across_a_bar_line_meets_its_prediction():
    """One downbeat kick 20 ms early: it is collected in the bar before (more than half a bin before the line), but
    matched globally it still meets the next bar's downbeat prediction (+-50 ms), so neither bar loses it. Matched per
    bar it would be a missed kick in one and a false prediction in the other."""
    t = times_of([S.FOUR_FLOOR["K"]] * 32)
    t[np.isclose(t, 20 * BAR)] -= 0.020
    assert M.bar_of([20 * BAR - 0.020], 0.0, BAR)[0] == 19
    r = M.score_class(t, 0.0, BAR, 32 * BAR)
    assert r["P1"]["f_bar"][19] == pytest.approx(1.0) and r["P1"]["f_bar"][20] == pytest.approx(1.0)
    assert r["P1"]["f"] == pytest.approx(1.0)


def test_cycle_memory_is_s3s_section_memory():
    """P1 and P2's predictions are phase2_study.section_memory's on the same cycles (no lock)."""
    bars = random_bars(4)
    t = times_of(bars)
    for m in (1, 2, 4):
        mem = M.CycleMemory(t, 0.0, BAR, 0, len(bars) - 1, m)
        cyc = [(c * m * BAR, m * BAR, None, None, m * BAR * 62.5) for c in range(len(mem.alpha))]
        ref = P2.section_memory(cyc, t, None)
        for c, r in enumerate(ref):
            a, b = mem.alpha[c], mem.beta[c]
            assert np.array_equal((a + REP.PRIOR) / (a + b + 2 * REP.PRIOR), r["p"]), (m, c)


def test_p1_reppred_is_repetition_step_s():
    """P1's repPred per bar equals what Repetition.step scores on that bar (the same counts, the same hits)."""
    bars = random_bars(5)
    t = times_of(bars)
    mem = M.CycleMemory(t, 0.0, BAR, 0, len(bars) - 1, 1)
    rep = REP.Repetition(REP.n_bins(BAR), BAR, None)
    for n in range(len(bars)):
        o = rep.step(REP.cycle_hits(t, n * BAR, BAR, rep.nb))
        assert (np.isnan(o["rep"]) and np.isnan(mem.rep_pred(n))) or o["rep"] == mem.rep_pred(n)


try:
    import blinky_scoring.sections  # noqa: F401
    HAVE_SECTIONS = True
except ImportError:
    HAVE_SECTIONS = False


@pytest.mark.skipif(not HAVE_SECTIONS, reason="needs blinky_scoring.sections (blinky-corpus main)")
def test_reader_takes_only_reviewed_markers(tmp_path):
    base = {"complete": True, "onsets": []}
    cases = {
        "none": base,
        "unreviewed": {**base, "sections_reviewed": False, "sections": [{"time": 1.0, "type": "drop"}]},
        "reviewed": {**base, "sections_reviewed": True,
                     "sections": [{"time": 2.0, "type": "intro"}, {"time": 30.5, "type": None}]},
        "malformed": {**base, "sections_reviewed": True, "sections": [{"time": 30.5}]},
    }
    paths = {}
    for k, d in cases.items():
        paths[k] = tmp_path / f"{k}.drums.json"
        paths[k].write_text(json.dumps(d))
    assert M.read_sections(paths["none"]) == (False, [])
    assert M.read_sections(paths["unreviewed"]) == (False, [])    # drafts never stand in for markers
    assert M.read_sections(paths["reviewed"]) == (True, [2.0, 30.5])   # untyped markers are phrase boundaries
    with pytest.raises(ValueError):                                # no silent fallback on a bad marker
        M.read_sections(paths["malformed"])


def test_bin_f():
    a = np.zeros(16, bool)
    b = np.zeros(16, bool)
    assert M.bin_f(a, b) == 1.0
    a[[0, 8]] = True
    assert M.bin_f(a, b) == 0.0
    b[[1, 15]] = True                                      # 1 next to 0 (and 15, circularly, but one to one)
    assert M.bin_f(a, b) == pytest.approx(0.5)


# --- mutation checks (plan 3.3) --------------------------------------------------------------------------------------


def test_mutant_p2_folding_at_one_bar_fails_the_two_bar_case():
    r = score(a11_bars("K"), cycles={"P1": 1, "P2": 1, "P4": 4})
    assert r["P2"]["f"] != pytest.approx(1.0)


def test_mutant_phrase_from_the_track_start_fails(monkeypatch):
    monkeypatch.setattr(M, "phrase_anchor", lambda n, anchors: 0)      # bar 0: the track's first bar here
    bars, markers = extra_bar_track()
    assert phrase(bars, markers)["mod8"]["breaks"] != [0] * 7 + [8]
    base = phrase(fill_bars(64, 8), [0])["mod8"]["breaks"]
    moved = phrase(fill_bars(64, 8), [1])["mod8"]["breaks"]
    assert moved == base                                   # the moved marker doesn't move anything: fails that case too


def test_mutant_one_based_phrase_index_fails(monkeypatch):
    monkeypatch.setattr(M, "phrase_position", lambda n, a, mod: ((n - a) % mod + 1) % mod)
    ph = phrase(fill_bars(64, 8), [0])
    assert not ph["mod8"]["met"]


def test_mutant_ps_seeing_the_bar_it_predicts_fails(monkeypatch):
    def peek(model, hits):
        model.learn(hits)
        return model.predict()
    monkeypatch.setattr(M, "ps_step", peek)
    with pytest.raises(AssertionError):
        check_causal(0)


# --- L0 regression against phase 0 on the current complete reviews ---------------------------------------------------


def _reviews():
    try:
        import repetition_labels_study as RL
        return RL, RL.reviewed()
    except (ImportError, SystemExit):
        return None, []


RL, REVIEWS = _reviews()


@pytest.mark.skipif(not REVIEWS, reason="needs blinky-corpus main (complete reviews and adtof_refine)")
def test_p1_reppred_equals_phase_0_on_every_review():
    """On the complete reviews, P1's mean repPred per class equals repetition_labels' no-forgetting value within 0.01
    (the same tracker, bars and warm-up)."""
    assert M.WARMUP_BARS == RL.WARMUP_BARS
    for stem in REVIEWS:
        ref = RL.study_track(stem)
        got = M.study_track(stem)
        for cls in ("kick", "snare"):
            if ref[cls] is None:
                assert got[cls] is None
                continue
            want = ref[cls]["sweep"]["inf"]["rep_mean"]
            have = got[cls]["P1"]["rep"]
            assert (want is None and have is None) or abs(want - have) <= 0.01, (stem, cls, want, have)


def test_report_renders_waiting_and_reviewed_tracks():
    def row(name, sections, markers=None):
        r = score(fill_bars(64, 8))
        if markers is not None:
            r["phrase"] = phrase(fill_bars(64, 8), markers)
        for p in M.PREDICTORS:
            r[p].pop("f_bar")
        return {"track": name, "bpm": BPM, "grid_fit_12ms": 0.99, "bar_s": BAR, "kicks": 1, "snares": 0,
                "sections": sections, "kick": r, "snare": None}
    text = M.report([row("w", "waiting"), row("v", "reviewed", [0])])
    assert "Waiting for reviewed section markers: w." in text
    assert "| v | kick | 8 |" in text
    assert M.report([row("w", "waiting")]).count("Waiting: no track has reviewed section markers") == 1


ALTERNATING = {"even": ([0, 8], [0]), "odd": ([0], [0, 8])}


@pytest.mark.parametrize("phase", sorted(ALTERNATING))
def test_an_every_other_bar_hit_reads_the_same_whichever_bar_comes_first(phase):
    """A kick on step 0 every bar and one on step 8 every other bar, starting with or without it. P1 holds step 8 at
    p within one count of 0.5, and the reading (p >= PEAK_MIN, 0.4) predicts it in every bar from the warm-up on either
    way: bars with both kicks score 1, bars with one 2 x 1 / (2 + 1) = 2/3, mean 5/6 over the 60 scored bars (30 of
    each). At 0.5 the prediction flipped with the parity of the bars seen, in lockstep with the pattern: 5/6 one way
    round, 2/3 the other (the first M1 run read a dubstep kick on every other grid bar as F 0.04 that way)."""
    a, b = ALTERNATING[phase]
    r = score([a if i % 2 == 0 else b for i in range(64)])
    assert r["P1"]["f"] == pytest.approx(5 / 6, abs=1e-9)
    assert r["P2"]["f"] == pytest.approx(1.0)


def test_a_kick_every_other_bar_is_half_for_p1_and_whole_for_p2():
    """Kicks only on alternate bars (the bars between are one-bar drop-outs, scored): P1 predicts the kick every bar
    (F 1 where it comes, 0 where it doesn't: 0.5), P2 only where it comes (1)."""
    r = score([[0] if i % 2 == 0 else [] for i in range(64)])
    assert r["P1"]["f"] == pytest.approx(0.5, abs=0.02)
    assert r["P2"]["f"] == pytest.approx(1.0)


def test_mutant_reading_at_half_fails_the_parity_case(monkeypatch):
    monkeypatch.setattr(M, "PEAK_MIN", 0.5)
    a, b = ALTERNATING["odd"]
    r = score([a if i % 2 == 0 else b for i in range(64)])
    assert r["P1"]["f"] != pytest.approx(5 / 6, abs=0.01)
