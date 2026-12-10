"""L0 for the pattern lock score (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26): the scorer on synthetic tracker output,
no harness. Every expected value is derived here from how the case is built (where each prediction lands against each
anchor), never read back from the scorer; the plan's table is checked against the derivation.

Fixtures (4.26): 120 BPM (16th 125 ms, bar 2 s), bar cycles of nb = 16, 64 bars, lag 0, T3's windows (4 s, 1 s hop,
after warm-up). Pattern 4/4: kicks on 0, 4, 8, 12 and snares on 4, 12 (4 anchors a bar after deduplication); pattern
brk: kicks on 0, 6, 10 and snares on 4, 12 (5 anchors a bar). Every 4 s window holds two bars' worth of each half bar,
so F is the same in every window.

The chance level that decides (owner's decision 2026-12-08): rot-16ths, each cycle rotated by a uniform whole number
of the music's 16ths (C.deciding_phases). With bar cycles of 16 16ths, shift k moves the predictions onto other 16ths,
so a bar matches |A and (B + k)| anchors, and over the 16 shifts each anchor-prediction pair lines up once:
E[M0] = |A| |B| / 16 a bar. Per window F = 2M / (|A| + |B|) (2M + U_a + U_p = |A| + |B|), linear in the matches,
so E[F0] = 2 |A| |B| / (16 (|A| + |B|)). Every 16th is then exactly at chance (F0 = F), as is any grid on the 16ths.

Beside it, a diagnostic only (the grid and timing alignment margin): the continuous rotation (C.null_phases), which
lands a prediction on a given 16th within +-50 ms with probability 2 tol / bar = 0.05, so E[F0] = 2 x 0.05 |A| |B| /
(|A| + |B|): the plan's original table, checked against it within 0.03.

The must-fail mutants (plan 3.3) are at the end: each is a plausible wrong version of one rule, and each fails at least
one of the checks above it.
"""

from __future__ import annotations

import inspect
import json
import math
import textwrap

import numpy as np
import pytest

import confidence_study as C
import verdict as V

STEP, BAR, NB, NBARS = 0.125, 2.0, 16, 64
DUR = NBARS * BAR
P44 = {"K": [0, 4, 8, 12], "S": [4, 12]}
BRK = {"K": [0, 6, 10], "S": [4, 12]}
STARTS = C.span_window_starts(DUR)
PK = 2 * C.PL_TOL / BAR                      # a continuously rotated prediction's chance of landing on a given 16th


def deciding(cyc, rng):
    return C.deciding_phases(cyc, rng, STEP)


def hits(pat: dict, bars) -> tuple[np.ndarray, np.ndarray]:
    k = [b * BAR + s * STEP for b in bars for s in pat["K"]]
    s = [b * BAR + x * STEP for b in bars for x in pat["S"]]
    return np.asarray(k, float), np.asarray(s, float)


def anchors(pat: dict, bars=range(NBARS)) -> C.Anchors:
    return C.pattern_anchors(*hits(pat, bars))


def cycles(bins, bars=range(NBARS), nb: int = NB) -> list:
    """One bar cycle per bar: (start, period, predicted times, nb). bins: the same bins every bar, or bar -> bins."""
    out = []
    for b in bars:
        bb = bins(b) if callable(bins) else bins
        out.append((b * BAR, BAR, C.place(b * BAR, BAR, np.asarray(bb, int), nb), nb))
    return out


def phases(cyc, fn=None, seed: int = C.SEED, draws: int = C.NULL_DRAWS) -> list:
    rng = np.random.default_rng(seed)
    return [(fn or deciding)(cyc, rng) for _ in range(draws)]


def lock(cyc, at, h: int = 1, ph=None, starts=STARTS, end: float = DUR, boundaries=(), weights=None,
         dontcare=None) -> dict:
    return C.pattern_lock(cyc, at, list(boundaries), starts, end, h, phases(cyc) if ph is None else ph, weights,
                          dontcare=dontcare)


def fin(v) -> np.ndarray:
    a = np.asarray(v, float)
    return a[np.isfinite(a)]


def wmean(v) -> float:
    a = fin(v)
    assert len(a) > 10
    return float(a.mean())


def expected_null(n_anchors: int, n_pred: int) -> float:
    """The continuous rotation's chance level (diagnostic)."""
    return 2 * PK * n_anchors * n_pred / (n_anchors + n_pred)


def expected_grid_null(n_anchors: int, n_pred: int) -> float:
    """rot-16ths' chance level (deciding) on bar cycles of 16 16ths."""
    return 2 * n_anchors * n_pred / (NB * (n_anchors + n_pred))


def passes(check) -> bool:
    try:
        check()
    except Exception:  # noqa: BLE001 - a mutant that crashes fails the check too
        return False
    return True


# --- (a) the table ------------------------------------------------------------------------------------------------

BINS = {"perfect44": [0, 4, 8, 12], "sixteenths": list(range(16)), "bass": [0, 4, 6, 10, 12, 14],
        "perfectbrk": [0, 4, 6, 10, 12], "kicks": [0, 6, 10], "beats": [0, 4, 8, 12]}
# (bins, fixture, F exactly, the plan's F0 and PL: the continuous null's, now a diagnostic)
TABLE = {
    "perfect on 4/4": ("perfect44", P44, 1.0, 0.19, 0.81),
    "every 16th on 4/4": ("sixteenths", P44, 0.4, 0.30, 0.10),
    "bass not on the accents on 4/4": ("bass", P44, 0.6, 0.23, 0.37),
    "perfect on brk": ("perfectbrk", BRK, 1.0, 0.26, 0.74),
    "bass doubling the accents on brk": ("bass", BRK, 10 / 11, 0.27, 0.64),
    "kicks only on brk": ("kicks", BRK, 0.75, 0.19, 0.56),
    "every beat on brk": ("beats", BRK, 2 / 3, 0.22, 0.44),
    "every 16th on brk": ("sixteenths", BRK, 10 / 21, 0.36, 0.12),
}
_CACHE: dict = {}


def table_row(name: str) -> dict:
    """F (per window), the deciding PL (micro, both readings, and the window mean) and the continuous diagnostic of one
    table row, with the derived chance levels."""
    if name not in _CACHE:
        key, pat, _, _, _ = TABLE[name]
        an = anchors(pat)
        cyc = cycles(BINS[key])
        r = lock(cyc, an.t)
        rc = lock(cyc, an.t, ph=phases(cyc, C.null_phases))
        n_a = len(set(pat["K"]) | set(pat["S"]))
        _CACHE[name] = {"F": fin(r["real"]["F_f"]), "F0": r["micro"]["f"]["F0"], "PL": r["micro"]["f"]["PL"],
                        "PLu": r["micro"]["u"]["PL"], "PLw": wmean(r["PL_f"]),
                        "exp0": expected_grid_null(n_a, len(BINS[key])),
                        "F0c": rc["micro"]["f"]["F0"], "PLc": rc["micro"]["f"]["PL"],
                        "exp0c": expected_null(n_a, len(BINS[key]))}
    return _CACHE[name]


@pytest.mark.parametrize("name", list(TABLE))
def test_table_f_is_exact(name):
    _, _, f, _, _ = TABLE[name]
    r = table_row(name)
    assert len(r["F"]) == len(STARTS) and np.allclose(r["F"], f, rtol=0, atol=1e-12), (r["F"].min(), r["F"].max())


@pytest.mark.parametrize("name", list(TABLE))
def test_table_deciding_null_is_the_derived_chance_level(name):
    _, _, f, _, _ = TABLE[name]
    r = table_row(name)
    assert r["F0"] == pytest.approx(r["exp0"], abs=0.03)
    assert r["PL"] == pytest.approx(f - r["exp0"], abs=0.03)
    assert r["PLu"] == pytest.approx(r["PL"], abs=1e-12)              # every window holds anchors: the readings agree
    # the same F in every window, so micro and the window mean differ only by the null's per-window counts (a
    # rotation moves predictions between a window's half bars)
    assert r["PLw"] == pytest.approx(r["PL"], abs=0.01)


@pytest.mark.parametrize("name", list(TABLE))
def test_table_continuous_margin_is_the_plans_table(name):
    """The diagnostic: the continuous null gives the plan's original F0 and PL (its grid credit included)."""
    _, _, f, f0_plan, pl_plan = TABLE[name]
    r = table_row(name)
    assert r["exp0c"] == pytest.approx(f0_plan, abs=0.03)             # the derivation against the plan's table
    assert r["F0c"] == pytest.approx(r["exp0c"], abs=0.03)
    assert r["PLc"] == pytest.approx(pl_plan, abs=0.045)


def check_dense_grid_cant_win():
    pl = {n: table_row(n)["PL"] for n in TABLE}
    for n in ("every 16th on 4/4", "every 16th on brk"):
        assert abs(pl[n]) <= 1e-12, (n, pl[n])                         # exactly at chance under rot-16ths
        assert all(pl[n] < v for m, v in pl.items() if "every 16th" not in m), pl


def test_a_dense_grid_cant_win():
    check_dense_grid_cant_win()


def check_dense_grid_pays_for_its_false_predictions():
    """Every 16th on 4/4, one 4 s window (two bars): 8 anchors all matched and 24 false predictions, F = 16 / 40. A
    score without precision would read 1."""
    an = anchors(P44, range(4))
    pred, span = C.horizon_predictions(cycles(BINS["sixteenths"], range(4)), 1)
    w = C.lock_windows(an.t, pred, span, [2.0])
    assert w["F_f"] == [pytest.approx(0.4, abs=1e-12)] and (w["m"], w["ua"], w["up"]) == ([8], [0], [24])


def test_every_sixteenth_is_exactly_at_chance_under_whole_bin_rotation():
    """rot-bins (a diagnostic): every bin of a 16-bin cycle predicted is the same grid at any whole-bin rotation."""
    an = anchors(P44)
    cyc = cycles(BINS["sixteenths"])
    r = lock(cyc, an.t, ph=phases(cyc, C.bin_phases))
    assert np.allclose(fin(r["PL_f"]), 0.0, atol=1e-12)


def test_every_beat_loses_on_the_syncopated_fixture_and_ties_on_four_on_the_floor():
    pl = {n: table_row(n)["PL"] for n in TABLE}
    for other in ("perfect on brk", "bass doubling the accents on brk", "kicks only on brk"):
        assert pl["every beat on brk"] < pl[other], other
    # on 4/4 every beat is the perfect predictor: the same bins, the same score
    assert BINS["beats"] == BINS["perfect44"]


def t3_of(bins, pat) -> float:
    k, _ = hits(pat, range(NBARS))
    pred, span = C.horizon_predictions(cycles(bins), 1)
    return wmean(C.t3_windows(pred, span, k, STARTS)[0])


def test_locking_to_a_bass_line_that_doubles_the_accents_is_a_win():
    """On brk the bass line beats a perfect kick-only predictor on PL (derived 10/11 - 0.341 = 0.568 against 0.75 -
    0.234 = 0.516), and on T3, against the kicks alone, the ranking flips (2 x 3 / (2 x 3 + 3) = 0.667 against 1).
    The same bass line not on the accents (4/4) loses to the perfect predictor by (1 - 0.25) - (0.6 - 0.3) = 0.45."""
    pl = {n: table_row(n)["PL"] for n in TABLE}
    assert pl["bass doubling the accents on brk"] > pl["kicks only on brk"]
    assert t3_of(BINS["bass"], BRK) == pytest.approx(2 / 3, abs=1e-12)
    assert t3_of(BINS["kicks"], BRK) == pytest.approx(1.0, abs=1e-12)
    assert pl["perfect on 4/4"] - pl["bass not on the accents on 4/4"] == pytest.approx(0.45, abs=0.03)


def check_deciding_null_ignores_the_bins():
    """Every 16th as every bin of 16 and as every other bin of 32: rot-16ths moves either by whole 16ths, the same
    grid, so both are exactly at chance (PL 0). Deciding on the predictor's own bins (rot-bins: the 32-bin grid keeps
    half its score at random, PL 0.2) or on the continuous phase (PL about 0.1, the grid credit) fails."""
    an = anchors(P44)
    for cyc in (cycles(BINS["sixteenths"]), cycles(list(range(0, 32, 2)), nb=32)):
        r = lock(cyc, an.t)
        for rd in ("f", "u"):
            assert abs(r["micro"][rd]["PL"]) <= 1e-12, r["micro"]


def test_the_deciding_null_doesnt_depend_on_the_bins():
    check_deciding_null_ignores_the_bins()


def test_the_continuous_null_on_a_32_bin_grid_is_its_16_bin_value():
    """The diagnostic: every other bin of 32 gets every 16th's continuous chance level (F0 0.32 derived)."""
    an = anchors(P44)
    cyc = cycles(list(range(0, 32, 2)), nb=32)
    r = lock(cyc, an.t, ph=phases(cyc, C.null_phases))
    assert r["micro"]["f"]["F0"] == pytest.approx(expected_null(4, 16), abs=0.03)


def shuffled_case(pat, seed: int):
    rng = np.random.default_rng(1000 + seed)
    draws_bins = [np.sort(rng.choice(NB, 5, replace=False)) for _ in range(NBARS)]
    return cycles(lambda b: draws_bins[b]), anchors(pat)


def pl_and_se(r: dict) -> tuple[float, float]:
    """A track's micro PL_f and its standard error from the draws' spread: sd of the draws' micro F x sqrt(1 + 1 /
    draws) (the predictor's own realisation spreads as a draw does)."""
    se = float(np.std([C.micro_f(d) for d in r["draws"]], ddof=1)) * math.sqrt(1 + 1 / len(r["draws"]))
    return r["micro"]["f"]["PL"], se


@pytest.mark.parametrize("seed", range(1, 6))
@pytest.mark.parametrize("pat", [P44, BRK], ids=["4/4", "brk"])
def test_a_shuffled_pattern_sits_at_chance(pat, seed):
    """5 uniform random bins of 16 in each cycle, independent of the pattern: PL 0 within 3 standard errors under the
    deciding null (rot-16ths) and under rot-bins. Under the continuous phase (the diagnostic) it is the grid credit
    instead, derived: a random on-grid bin is on a given 16th with probability 1 / 16, a continuously rotated one 0.05,
    so E[PL] = 2 |A| |B| (1 / 16 - 2 tol / bar) / (|A| + |B|) (+0.056 on 4/4, +0.0625 on brk)."""
    cyc, an = shuffled_case(pat, seed)
    n_a = len(set(pat["K"]) | set(pat["S"]))
    for fn, want in ((deciding, 0.0), (C.bin_phases, 0.0), (C.null_phases, 2 * n_a * 5 * (1 / NB - PK) / (n_a + 5))):
        pl, se = pl_and_se(lock(cyc, an.t, ph=phases(cyc, fn)))
        assert abs(pl - want) <= 3 * se, (getattr(fn, "__name__", fn), pl, want, se)


# --- swing, and periods that aren't whole 16ths ---------------------------------------------------------------------

TWO_STEP = {"K": [0, 7, 10], "S": [4, 12]}      # a 2-step bar: the kick on 7 is a swung (odd) 16th


def swung(step: int, delta: float) -> float:
    return step * STEP + (delta if step % 2 else 0.0)


def swing_case(delta: float, seed: int):
    """2-step on a swung grid (odd 16ths delta s late), and a shuffled predictor: 5 random swung 16ths a bar."""
    k = [b * BAR + swung(x, delta) for b in range(NBARS) for x in TWO_STEP["K"]]
    sn = [b * BAR + swung(x, delta) for b in range(NBARS) for x in TWO_STEP["S"]]
    rng = np.random.default_rng(77)
    picks = [np.sort(rng.choice(NB, 5, replace=False)) for _ in range(NBARS)]
    cyc = [(b * BAR, BAR, np.asarray([b * BAR + swung(int(x), delta) for x in picks[b]]), NB) for b in range(NBARS)]
    return C.pattern_anchors(k, sn), cyc, picks


HEAVY, LIGHT = 0.07, 0.025       # swing delays (s): beyond the tolerance (and the 55 ms to the next 16th), within it


def test_rot16_keeps_the_swing_on_even_shifts_and_breaks_it_on_odd_ones():
    """A perfect 2-step predictor on a heavy swing (70 ms, more than the tolerance): rotated by an even number of 16ths
    it lands on the swung grid again (even steps on even, odd on odd), by an odd number on the straight grid, 70 ms
    from every swung 16th and 55 ms from the next straight one: no match. A light swing (25 ms; 2-step's 62% at 130 BPM
    delays the odd 16ths by about 28 ms) stays within the tolerance at every shift: the straight grid's matches."""
    for delta in (HEAVY, LIGHT):
        an, _, _ = swing_case(delta, 0)
        perfect = [(b * BAR, BAR, np.asarray([b * BAR + swung(x, delta) for x in (0, 4, 7, 10, 12)]), NB)
                   for b in range(NBARS)]
        for k in range(NB):
            rot = C.rotate_cycles(perfect, [k * STEP] * NBARS)
            pred, span = C.horizon_predictions(rot, 1)
            n = C.lock_windows(an.t, pred, span, STARTS)["n_matches"]
            on_grid = len({(x + k) % NB for x in (0, 4, 7, 10, 12)} & {0, 4, 7, 10, 12}) * NBARS
            assert n == (on_grid if k % 2 == 0 or delta == LIGHT else 0), (delta, k, n, on_grid)


def test_a_shuffled_pattern_on_a_swung_grid():
    """A light swing: every rot-16ths shift keeps the swung grid within the tolerance, so a shuffled pattern (on the
    swung grid) sits at chance, PL 0 within 3 standard errors. A heavy swing (beyond the tolerance; at 66% swing that
    needs a tempo under about 96 BPM): odd shifts match nothing, so the null only lines up same-parity pairs (anchor
    and prediction both on even or both on odd 16ths, each once over the 8 even shifts): per bar E[M0] = (|A_e| |B_e| +
    |A_o| |B_o|) / 16 and F0 = 2 E[M0] / (|A| + |B|), about half the real F, and the shuffled pattern sits ABOVE chance
    (PL about +0.16). Flagged in plan 4.26, not tuned away: rot-16ths on a heavily swung track credits any prediction on
    the swung grid."""
    an, cyc, picks = swing_case(LIGHT, 0)
    pl, se = pl_and_se(lock(cyc, an.t))
    assert abs(pl) <= 3 * se, (pl, se)
    an, cyc, picks = swing_case(HEAVY, 0)
    r = lock(cyc, an.t)
    a_e, a_o = 4, 1                                     # 2-step's anchors on even (0, 4, 10, 12) and odd (7) 16ths
    f0 = float(np.mean([2 * (a_e * int((p % 2 == 0).sum()) + a_o * int((p % 2 == 1).sum())) / (NB * 10)
                        for p in picks]))
    assert r["micro"]["f"]["F0"] == pytest.approx(f0, abs=0.03)
    assert r["micro"]["f"]["PL"] > 0.1, r["micro"]


def test_a_period_that_isnt_whole_16ths():
    """A 2.05 s cycle of 125 ms 16ths: rot-16ths draws k in [0, round(16.4) = 16), and a prediction that wraps lands
    |P - 16 q| = 50 ms off the grid: 15 q rotated by 2 q is 0.075 s, not the 16th at 0.125 s."""
    assert C.wrap_remainder(2.05, STEP) == pytest.approx(0.05, abs=1e-12)
    assert C.wrap_remainder(2.0, STEP) == 0.0 and C.wrap_remainder(0.06, STEP) == pytest.approx(0.065)
    cyc = [(0.0, 2.05, np.array([15 * STEP]), 16)]
    assert C.rotate_cycles(cyc, [2 * STEP])[0][2][0] == pytest.approx(STEP - 0.05, abs=1e-12)
    rng = np.random.default_rng(0)
    ks = {round(C.grid_phases(cyc, rng, STEP)[0] / STEP, 9) for _ in range(400)}
    assert ks == set(float(k) for k in range(16))


# --- deduplication ------------------------------------------------------------------------------------------------


def check_dedup_perfect():
    an = anchors(P44)
    assert len(an.t) == 4 * NBARS
    r = lock(cycles(BINS["perfect44"]), an.t)
    assert np.allclose(fin(r["real"]["F_f"]), 1.0, atol=1e-12)


def test_dedup_perfect_scores_one_and_raw_hits_would_not():
    check_dedup_perfect()
    k, s = hits(P44, range(NBARS))
    raw = np.sort(np.concatenate([k, s]))                     # no deduplication: the snares on 4, 12 are extra anchors
    r = lock(cycles(BINS["perfect44"]), raw)
    assert np.allclose(fin(r["real"]["R"]), 4 / 6, atol=1e-12)
    assert np.allclose(fin(r["real"]["F_f"]), 0.8, atol=1e-12)


def test_a_flam_is_one_anchor():
    an = C.pattern_anchors([1.0], [1.03])
    assert an.t.tolist() == [1.0] and an.kick.tolist() == [True] and an.snare.tolist() == [True]


def check_no_chaining():
    an = C.pattern_anchors([0.0, 0.08], [0.04])
    assert an.t.tolist() == [0.0, 0.08]
    assert an.kick.tolist() == [True, True] and an.snare.tolist() == [True, False]


def test_three_hits_40_ms_apart_make_two_anchors():
    check_no_chaining()


# --- (b) re-lock: A3's shape ----------------------------------------------------------------------------------------

BREAK_BARS = range(16, 24)
R_BARS = list(range(16)) + list(range(24, 40))
R_DUR = 40 * BAR
R_STARTS = C.span_window_starts(R_DUR)
RET = 48.0
P = BINS["perfect44"]


def relock_fixture():
    an = anchors(P44, R_BARS)
    k, _ = hits(P44, R_BARS)
    return an, k


def bars_bins(fn) -> list:
    """Cycles over all 40 bars from bar -> bins (the break's bars predict nothing unless fn says)."""
    return cycles(lambda b: fn(b) if fn(b) is not None else [], range(40))


CASES = {   # name: bar -> bins (None: nothing)
    "holds": lambda b: P,
    "abstains 2 cycles": lambda b: None if b in BREAK_BARS or b in (24, 25) else P,
    "a 16th late for 3 cycles": lambda b: None if b in BREAK_BARS else ([x + 1 for x in P] if b in (24, 25, 26) else P),
    "never right again": lambda b: P if b < 16 else (None if b in BREAK_BARS else [x + 2 for x in P]),
    "one chance match": lambda b: None if b in BREAK_BARS or b == 25 else ([4] if b == 24 else P),
    "extra predictions": lambda b: None if b in BREAK_BARS else (P + [x + 2 for x in P] if b in (24, 25) else P),
}
WANT = {"holds": (0.0, True, 0, True), "abstains 2 cycles": (4.0, True, 8, False),
        "a 16th late for 3 cycles": (6.0, True, 12, False), "never right again": (30.0, False, None, False),
        "one chance match": (4.0, True, 8, False), "extra predictions": (4.0, True, 8, True)}


def relock_of(case: str, boundaries=None, end: float = R_DUR) -> dict:
    an, k = relock_fixture()
    bt = C.label_breaks(k) if boundaries is None else boundaries
    r = lock(bars_bins(CASES[case]), an.t, starts=R_STARTS, end=end, boundaries=bt)
    recs = [x for x in r["relock"] if x is not None and x["entry"] == RET]
    assert len(recs) == 1
    return recs[0]


def test_the_label_break_is_the_returning_kick():
    _, k = relock_fixture()
    assert C.label_breaks(k) == [RET]                   # the gap 31.5 -> 48 s (16.5 s >= 6 s)
    assert C.label_breaks(k, gap=17.0) == []


@pytest.mark.parametrize("case", list(CASES))
def test_relock(case):
    tau, locked, before, entry_hit = WANT[case]
    rec = relock_of(case)
    assert rec["entry"] == RET
    assert rec["tau"] == pytest.approx(tau, abs=1e-12)
    assert rec["locked"] is locked and rec["before"] == before and rec["entry_hit"] is entry_hit


@pytest.mark.parametrize("case", list(CASES))
def test_relock_from_an_owner_marker_is_the_same(case):
    """The returning kick as an owner marker on a reviewed track (both sources merged, or the marker alone), and a
    marker 1 s before the first hit: tau counts from the entry anchor, so all give the label break's result."""
    want = relock_of(case)
    for b in (C.lock_boundaries([RET], [(RET, "drop")]), C.lock_boundaries([], [(RET - 1.0, "drop")])):
        assert len(b) == 1
        rec = relock_of(case, [x.t for x in b])
        assert (rec["tau"], rec["locked"], rec["before"]) == (want["tau"], want["locked"], want["before"])


def check_tau_from_the_entry():
    rec = relock_of("abstains 2 cycles", [RET - 1.0])
    assert rec["tau"] == pytest.approx(4.0, abs=1e-12)


def check_k_is_three():
    assert relock_of("one chance match")["tau"] == pytest.approx(4.0, abs=1e-12)    # K = 1 would lock at 48.5 s


def check_runs_see_strays():
    assert relock_of("extra predictions")["tau"] == pytest.approx(4.0, abs=1e-12)   # ignoring them: 0


def check_tau_capped():
    rec = relock_of("never right again")
    assert rec["tau"] == pytest.approx(30.0, abs=1e-12) and not rec["locked"]


def test_the_cap_is_the_next_boundary_or_the_end():
    rec = relock_of("never right again", [RET, 60.0])
    assert rec["tau"] == pytest.approx(12.0, abs=1e-12)              # the next boundary, 12 s after the entry
    rec = relock_of("never right again", end=70.0)
    assert rec["tau"] == pytest.approx(22.0, abs=1e-12)              # the end of the track


def test_boundary_sources_merge_within_3_s():
    b = C.lock_boundaries([48.0, 90.0], [(46.0, "drop"), (60.0, None), (93.5, "breakdown")])
    assert [(x.t, x.sources, x.type) for x in b] == [(46.0, ("label", "owner"), "drop"), (60.0, ("owner",), None),
                                                     (90.0, ("label",), None), (93.5, ("owner",), "breakdown")]
    assert [x.sources for x in C.lock_boundaries([10.0], [(13.0, None)])] == [("label", "owner")]  # 3 s inclusive


def break_case():
    """80 predictions at random times in the 16 s break, perfect outside it."""
    rng = np.random.default_rng(7)
    times = np.sort(rng.uniform(32.0, 48.0, 80))
    cyc = []
    for b in range(40):
        t0 = b * BAR
        t = times[(times >= t0) & (times < t0 + BAR)] if b in BREAK_BARS else C.place(t0, BAR, np.asarray(P), NB)
        cyc.append((t0, BAR, t, NB))
    return cyc


def check_pl_u_leaves_out_windows_without_anchors():
    an, k = relock_fixture()
    r = lock(break_case(), an.t, starts=R_STARTS, end=R_DUR, boundaries=C.label_breaks(k))
    perfect = lock(bars_bins(CASES["holds"]), an.t, starts=R_STARTS, end=R_DUR)
    inside = [i for i, w0 in enumerate(R_STARTS) if w0 >= 32.0 and w0 + C.WIN_S <= 48.0]
    outside = [i for i, w0 in enumerate(R_STARTS) if w0 + C.WIN_S <= 32.0 or w0 >= 48.0]
    assert len(inside) == 13 and len(outside) > 40
    for i in inside:
        assert math.isnan(r["real"]["F_u"][i]) and r["real"]["F_f"][i] == 0.0
    for i in outside:
        for rd in ("F_f", "F_u"):
            assert r["real"][rd][i] == perfect["real"][rd][i]
    assert r["relock"][0]["tau"] == 0.0
    n, sec = r["break"]
    assert (n, sec) == (80, 16.0) and n / sec == 5.0


def test_predictions_in_a_break():
    check_pl_u_leaves_out_windows_without_anchors()


def check_drumless_predictions_are_charged():
    """Two predictors, identical but for the break (bars 16-23, 32-48 s, no anchor): A predicts the pattern in bars
    18-21 (36-44 s, only in windows that hold no anchor), B is silent there. Counted per track (micro, C.pair_micro),
    PL_f charges A for those predictions and PL_u leaves them out. Derived: B is the perfect predictor outside the break,
    F 1 and rot-16ths F0 2 x 4 x 4 / (16 x 8) = 0.25, PL 0.75 on both readings; A's PL_f is 0.75 x 2S / (2S + U), S the
    windowed matches, U the windowed predictions in the break (the null's matches scale the same way), and its PL_u
    is B's exactly (the break's cycles rotate within the break). A mean of per-window PL on shared windows (the mutant)
    drops the break's windows for both (B's are 0/0): A and B tie."""
    an, k = relock_fixture()
    a = lock(bars_bins(lambda b: P if b not in BREAK_BARS or b in (18, 19, 20, 21) else None), an.t,
             starts=R_STARTS, end=R_DUR)
    b = lock(bars_bins(lambda b: None if b in BREAK_BARS else P), an.t, starts=R_STARTS, end=R_DUR)
    sc, anc = np.asarray(a["real"]["scored"]), np.asarray(a["real"]["anchored"])
    two_s = 2 * float(np.asarray(a["real"]["Mw"])[sc].sum())
    u = float(np.asarray(a["real"]["up"])[sc & ~anc].sum())
    assert u > 0 and np.asarray(a["real"]["up"])[sc & anc].sum() == 0
    got = C.pair_micro(a, b)
    assert got["f"][1] == pytest.approx(0.75, abs=0.03) and got["u"][1] == pytest.approx(got["f"][1], abs=1e-12)
    assert got["f"][0] == pytest.approx(0.75 * two_s / (two_s + u), abs=0.03), (got, two_s, u)
    assert got["f"][0] < got["f"][1]
    assert got["u"][0] == pytest.approx(got["u"][1], abs=1e-12), got


def test_drumless_predictions_are_charged_per_track():
    check_drumless_predictions_are_charged()


def test_micro_f_sums_the_windows_counts():
    """Two scored windows (M 1 + 0, U_a 2 + 3, U_p 1 + 1) and one unscored: F = 2 / (2 + 5 + 2) on both, 2 / (2 + 2 +
    1) on the first alone; with the second window anchor-free, reading u counts the first only."""
    rec = {"scored": [True, True, False], "anchored": [True, True, False], "Mw": [1.0, 0.0, 0.0],
           "Uaw": [2.0, 3.0, 0.0], "up": [1, 1, 0]}
    assert C.micro_f(rec) == pytest.approx(2 / 9) and C.micro_f(rec, reading="u") == pytest.approx(2 / 9)
    assert C.micro_f(rec, [True, False, True]) == pytest.approx(0.4)
    rec2 = {**rec, "anchored": [True, False, False], "Mw": [1.0, 0.0, 0.0], "Uaw": [2.0, 0.0, 0.0]}
    assert C.micro_f(rec2) == pytest.approx(2 / 6) and C.micro_f(rec2, reading="u") == pytest.approx(0.4)
    assert math.isnan(C.micro_f({**rec, "scored": [False] * 3}))
    with pytest.raises(ValueError):
        C.micro_f(rec, reading="x")
    with pytest.raises(ValueError):
        C.micro_f(rec, [True])


def test_minor_hits_come_from_the_corpus_loader_or_say_absent():
    """The don't-care set (the owner's minor hits) through one interface: load_drum_labels' minor_kicks and
    minor_snares when the pinned corpus has them (merged, sorted, the source named), else an empty set whose source
    says it is absent (never silently empty)."""
    from types import SimpleNamespace
    t, src = C.minor_hits(SimpleNamespace(kicks=[1.0], snares=[2.0]))
    assert len(t) == 0 and src.startswith("absent")
    t, src = C.minor_hits(SimpleNamespace(kicks=[1.0], snares=[2.0], minor_kicks=[3.0], minor_snares=[0.5, 2.5]))
    assert t.tolist() == [0.5, 2.5, 3.0] and "(3)" in src
    t, src = C.minor_hits(SimpleNamespace(minor_kicks=[], minor_snares=[]))
    assert len(t) == 0 and not src.startswith("absent")


# --- the entry-weighted sensitivity row ---------------------------------------------------------------------------


def test_entry_weighted_row():
    """brk with an 8-bar break: w_E = the anchors per human bar = 5. In the window [48, 52) (bars 24, 25: 10 anchors,
    the entry at 48 s weighted 5): kicks only matches 6 (the entry among them) -> M = 5 + 5, U_a = 4: F_w = 20 / 24.
    Missing only the entry costs what missing 5 ordinary anchors costs there: both M = 9, U_a = 5 (F_w = 18 / 23)."""
    an = anchors(BRK, R_BARS)
    w_e = C.anchors_per_bar(an.t, BAR / 4, 0.0)
    assert w_e == 5.0
    w = C.entry_weights(an.t, [RET], w_e)
    assert w.sum() == len(an.t) + 4
    i = R_STARTS.index(48.0)

    def f_at(fn):
        return lock(bars_bins(fn), an.t, starts=R_STARTS, end=R_DUR, weights=w)["real"]["F_f"][i]
    full = BINS["perfectbrk"]
    assert f_at(lambda b: None if b in BREAK_BARS else (BINS["kicks"] if b >= 24 else full)) == pytest.approx(20 / 24)
    no_entry = f_at(lambda b: None if b in BREAK_BARS else ([4, 6, 10, 12] if b == 24 else full))
    five = f_at(lambda b: None if b in BREAK_BARS else ([0] if b == 24 else [4, 6, 10, 12] if b == 25 else full))
    assert no_entry == pytest.approx(18 / 23) and five == pytest.approx(no_entry)


# --- abstention, horizons, the four-on-the-floor flag ----------------------------------------------------------------


def test_an_always_empty_predictor_scores_zero_never_below():
    an = anchors(P44)
    r = lock(cycles([]), an.t)
    for k in ("F_f", "F_u"):
        assert np.array_equal(fin(r["real"][k]), np.zeros(len(STARTS)))
    assert np.array_equal(fin(r["F0_f"]), np.zeros(len(STARTS)))
    assert np.array_equal(fin(r["PL_f"]), np.zeros(len(STARTS)))


H_STARTS = list(np.arange(C.WARMUP_S, 60.0 - C.WIN_S - 4.0, C.HOP_S))
LONG = 1.04


def long_period():
    """test_scorer_extensions' 4%-period case on the anchors: kicks every 0.5 s, cycles of 1 s with two beats each,
    the tracker's period 4% long. Prediction p of a wrap lands ((h - 1) + p) x 0.04 s late; per cycle m of 2 match:
    F = m / 2 (1, 0.5, 0 at h = 1, 2, 4)."""
    an = C.pattern_anchors(np.arange(0.0, 60.0, 0.5), [])
    cyc = [(s, LONG, C.place(s, LONG, np.array([0, 1]), 2), 2) for s in np.arange(0.0, 60.0, 1.0)]
    return an, cyc


def expected_long(h: int) -> float:
    return sum(((h - 1) + p) * (LONG - 1.0) <= C.PL_TOL + 1e-12 for p in (0.0, 0.5)) / 2


def check_horizons():
    an, cyc = long_period()
    for h in C.HORIZONS:
        r = C.pattern_lock(cyc, an.t, [], H_STARTS, 60.0, h, [])
        assert wmean(r["real"]["F_f"]) == pytest.approx(expected_long(h), abs=1e-9), h


def test_horizons():
    assert {h: expected_long(h) for h in C.HORIZONS} == {1: 1.0, 2: 0.5, 4: 0.0}
    check_horizons()
    an = C.pattern_anchors(np.arange(0.0, 60.0, 0.5), [])
    perfect = [(s, 1.0, s + np.array([0.0, 0.5]), 2) for s in np.arange(0.0, 60.0, 1.0)]
    for h in C.HORIZONS:
        assert np.allclose(fin(C.pattern_lock(perfect, an.t, [], H_STARTS, 60.0, h, [])["real"]["F_f"]), 1.0)


def test_four_on_the_floor_flag():
    beat = BAR / 4
    k44, _ = hits(P44, range(60))
    kbrk, _ = hits(BRK, range(60))
    assert C.four_on_the_floor(k44, beat, 0.0) == (1.0, True)
    assert C.four_on_the_floor(kbrk, beat, 0.0) == (0.0, False)
    thin = [t for t in k44 if not (int(t // BAR) % 10 < 3 and round((t % BAR) / STEP) == 8)]   # 30% lose beat 3
    assert len(k44) - len(thin) == 18
    share, flag = C.four_on_the_floor(thin, beat, 0.0)
    assert share == pytest.approx(0.7) and not flag


# --- don't-care events (the owner's ghost snares, 2026-12-08: PASCAL VOC's "difficult") ----------------------------

GHOST = 11   # a quiet snare a 16th before brk's snare on 12


def ghost_times(bars=range(NBARS)) -> np.ndarray:
    return np.asarray([b * BAR + GHOST * STEP for b in bars], float)


def check_dontcare():
    """brk with a ghost before each snare on 12. A predictor that lights the ghost too: with the ghosts as don't-care
    its extra prediction is neither a hit nor false (F = 1, unbroken runs); without, it is false (F = 10 / 11). A
    predictor that skips the ghost loses nothing either way (it was never an anchor). A prediction 20 ms from both a
    real hit and a ghost 40 ms before it is the real hit's."""
    an = anchors(BRK)
    g = ghost_times()
    with_ghost = cycles(BINS["perfectbrk"] + [GHOST])
    r = lock(with_ghost, an.t, dontcare=g, ph=[])
    assert np.allclose(fin(r["real"]["F_f"]), 1.0, atol=1e-12)
    assert len(r["real"]["ignored"]) == NBARS and len(r["real"]["unmatched"]) == 0
    assert r["lock_share"] == (len(an.t), len(an.t))
    r0 = lock(with_ghost, an.t, ph=[])
    assert np.allclose(fin(r0["real"]["F_f"]), 10 / 11, atol=1e-12)
    assert len(r0["real"]["unmatched"]) == NBARS
    # a stray before every snare on 12 splits the runs (12, 0, 4, 6, 10 across the bar line); only the last anchor's
    # run (the final 12) is shorter than K
    assert r0["lock_share"] == (len(an.t) - 1, len(an.t))
    skip = lock(cycles(BINS["perfectbrk"]), an.t, dontcare=g, ph=[])
    assert np.allclose(fin(skip["real"]["F_f"]), 1.0, atol=1e-12)
    w = C.lock_windows([1.00], [0.98], (0.0, 8.0), [0.0], dontcare=[0.96])
    assert w["n_matches"] == 1 and w["F_f"] == [1.0] and len(w["ignored"]) == 0


def test_dontcare_events_are_neither_hits_nor_false():
    check_dontcare()


# --- the owner's section markers: reviewed only, never the seeds (plan 4.20) ----------------------------------------


def sections_corpus(tmp_path, reviewed: bool):
    pytest.importorskip("blinky_scoring.sections")
    edm = tmp_path / "edm"
    (edm / "drums_human").mkdir(parents=True)
    (edm / "section_seeds").mkdir()
    (edm / "t.mp3").write_bytes(b"")
    doc = {"track": "t", "complete": True, "onsets": [], "sections": [{"time": 5.0, "type": "drop"}],
           "sections_reviewed": reviewed}
    (edm / "drums_human" / "t.drums.json").write_text(json.dumps(doc))
    (edm / "section_seeds" / "t.json").write_text(json.dumps({"seeds": [{"time": 7.0, "type": "breakdown"}]}))
    return edm


def check_owner_markers(fn, tmp_path):
    assert fn(sections_corpus(tmp_path / "a", True), "t") == [(5.0, "drop")]
    assert fn(sections_corpus(tmp_path / "b", False), "t") is None


def test_owner_markers_only_from_reviewed_sections(tmp_path):
    check_owner_markers(C.owner_markers, tmp_path)


def owner_markers_reading_seeds(edm, stem):
    """Mutant: the markers or, when the sections aren't reviewed, the seeds."""
    got = C.owner_markers(edm, stem)
    if got is not None:
        return got
    seeds = json.loads((edm / "section_seeds" / f"{stem}.json").read_text())["seeds"]
    return [(float(m["time"]), m["type"]) for m in seeds]


def test_mutant_reading_seeds_fails(tmp_path):
    assert not passes(lambda: check_owner_markers(owner_markers_reading_seeds, tmp_path))


# --- verdict.py: the two-sided p, Holm and BH ----------------------------------------------------------------------


def test_two_sided_sign_flip():
    assert V.sign_flip_p2(np.ones(5)) == pytest.approx(2 / 32)
    assert V.sign_flip_p2(-np.ones(5)) == pytest.approx(2 / 32)
    assert V.sign_flip_p2(np.array([1.0, -1.0])) == 1.0
    d = np.array([0.3, -0.1, 0.2, 0.05])
    n = 0
    for s in range(16):
        sg = np.array([1 - 2 * ((s >> i) & 1) for i in range(4)])
        n += abs((sg * d).mean()) >= abs(d.mean()) - 1e-9
    assert V.sign_flip_p2(d) == pytest.approx(n / 16)
    assert V.summarize({"a": 0.1, "b": 0.2})["p_two_sided"] == pytest.approx(0.5)


def check_holm():
    adj = V.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adj == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    step = V.holm({"x": 0.01, "y": 0.02, "z": 0.04})          # only step-down rejects all three (Bonferroni: .03 .06 .12)
    assert all(v <= V.ALPHA for v in step.values())


def check_bh():
    q = V.bh({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert q == pytest.approx({"d": 0.02, "a": 0.02, "c": 0.04, "b": 0.04})
    up = V.bh({"x": 0.04, "y": 0.045})                         # step-up rejects both; step-down neither (0.08)
    assert up == pytest.approx({"x": 0.045, "y": 0.045})


def test_holm_and_bh_known_answers():
    check_holm()
    check_bh()
    assert V.holm({"a": 0.01, "b": 0.01, "c": 0.04}) == pytest.approx({"a": 0.03, "b": 0.03, "c": 0.04})
    assert V.bh({"a": 0.01, "b": 0.01, "c": 0.04}) == pytest.approx({"a": 0.015, "b": 0.015, "c": 0.04})
    assert V.holm({"a": 0.2}) == {"a": 0.2} and V.bh({"a": 0.2}) == {"a": 0.2}
    nanrows = {"a": 0.01, "b": None, "c": float("nan")}
    assert V.holm(nanrows) == {"a": 0.01, "b": None, "c": None} and V.bh(nanrows) == {"a": 0.01, "b": None, "c": None}
    assert V.holm({"a": 0.6, "b": 0.7}) == pytest.approx({"a": 1.0, "b": 1.0})


def gain(mean: float = 0.1) -> dict:
    return {"mean": mean, "reading": "gain" if mean > 0 else "loss"}


def check_primary_needs_both_readings():
    assert V.primary_reading(gain(), gain(), 0.01, 0.02) == "gain"
    assert V.primary_reading(gain(-0.1), gain(-0.1), 0.01, 0.02) == "loss"
    assert V.primary_reading(gain(), {"mean": 0.02, "reading": "up, within noise"}, 0.01, 0.2) == \
        "decided by drumless stretches"
    assert V.primary_reading(gain(), gain(), 0.01, 0.06) == "decided by drumless stretches"    # PL_u's Holm p > 0.05
    assert V.primary_reading(gain(), gain(), 0.06, 0.07) == "within noise (PL_f up, PL_u up)"


def test_primary_rows():
    check_primary_needs_both_readings()


def test_secondary_rows_never_read_gain_or_loss():
    for s in (gain(), gain(-0.1), {"mean": 0.0, "reading": "flat"}):
        r = V.secondary_reading(s, 0.001)
        assert "gain" not in r and "loss" not in r and "BH q 0.001" in r


# --- cycles in report order: a start before its predecessor's (4.26, "Cycles in report order") ----------------------
# T3's rule (confidence_study.score_windows, t3_windows): the tracker's reports as they come, each predicting its own
# times; the predictions pooled and matched one-to-one over the track; the span from the first report's start to the
# last report's end. A cycle that starts before the previous one is kept as reported: not reordered, dropped or
# clipped. The case is breakbeat-drive's at 8.9 s (staging 9b0e271): bar 20's cycle reported 60 ms late, then again 2
# frames (32 ms) earlier, 28 ms late.

LATE, BACK_S, BACK_BAR = 0.060, 2 / 62.5, 20


def backward_cycles(last: bool = False) -> list:
    """4/4 bar cycles predicting the anchors; bar BACK_BAR's reported LATE, then restated BACK_S earlier (the restated
    cycle starting before its predecessor). last: the restatement is the last report."""
    out = []
    for c in cycles(BINS["perfect44"], range(BACK_BAR + 1 if last else NBARS)):
        if c[0] != BACK_BAR * BAR:
            out.append(c)
            continue
        for s in (c[0] + LATE, c[0] + LATE - BACK_S):
            out.append((s, BAR, C.place(s, BAR, np.asarray(BINS["perfect44"]), NB), NB))
    return out


def check_backward_cycle_kept():
    """Bar 20's anchors are matched by the restated cycle (28 ms off) and the late cycle's 4 predictions are false
    (60 ms off, every anchor 500 ms apart): per window F = 2m / (2m + up), m the window's anchors and up the late
    times in it; micro F from the same counts; PL_f = PL_u (every window holds anchors). With the kicks alone as
    anchors (no snares: the anchors are the kicks) the per-window F is T3's (t3_windows) on the same cycles."""
    cyc = backward_cycles()
    assert cyc[BACK_BAR + 1][0] < cyc[BACK_BAR][0]                 # the restated cycle starts before its predecessor
    an = anchors(P44)
    r = lock(cyc, an.t, ph=[])
    late = BACK_BAR * BAR + LATE + np.asarray(BINS["perfect44"]) * STEP
    m_tot = up_tot = 0
    for w0, f, m in zip(STARTS, r["real"]["F_f"], r["real"]["m"]):
        if not np.isfinite(f):
            continue
        up = int(((late >= w0) & (late < w0 + C.WIN_S)).sum())
        assert m == int(((an.t >= w0) & (an.t < w0 + C.WIN_S)).sum())
        assert f == pytest.approx(2 * m / (2 * m + up), abs=1e-12), w0
        m_tot, up_tot = m_tot + m, up_tot + up
    assert up_tot == 4 * 4                                          # 4 late times, each in 4 windows
    assert r["micro"]["f"]["F"] == pytest.approx(2 * m_tot / (2 * m_tot + up_tot), abs=1e-12)
    assert r["micro"]["u"]["F"] == r["micro"]["f"]["F"]
    kicks = hits(P44, range(NBARS))[0]
    rk = lock(cyc, kicks, ph=[])
    t3 = C.t3_windows(rk["pred"], rk["span"], kicks, STARTS)[0]
    assert np.allclose(rk["real"]["F_f"], t3, equal_nan=True, atol=1e-12)


def check_span_in_report_order():
    """The span runs from the first report's start to the last report's end, in report order, as T3's: here the last
    report starts 32 ms before its predecessor, so the span ends 32 ms before that predecessor's end."""
    cyc = backward_cycles(last=True)
    pred, span = C.horizon_predictions(cyc, 1)
    assert span == (cyc[0][0], cyc[-1][0] + cyc[-1][1])
    assert span[1] == pytest.approx(BACK_BAR * BAR + LATE - BACK_S + BAR, abs=1e-12)
    assert len(pred) == 4 * len(cyc)                                # every report predicts, the restated one too


def test_a_cycle_that_starts_before_its_predecessor_is_kept():
    check_backward_cycle_kept()
    check_span_in_report_order()


def drop_backward(cyc: list) -> list:
    """Mutant: a cycle starting before the last kept one is dropped."""
    out = []
    for c in cyc:
        if not out or c[0] >= out[-1][0]:
            out.append(c)
    return out


def clip_backward(cyc: list) -> list:
    """Mutant: a cycle starting before its predecessor is moved to the predecessor's start, its predictions with it."""
    out = []
    for c in cyc:
        if out and c[0] < out[-1][0]:
            d = out[-1][0] - c[0]
            c = (c[0] + d, c[1], np.asarray(c[2], float) + d, *c[3:])
        out.append(c)
    return out


def refuse_backward(cyc: list) -> list:
    """Mutant: the reference's rule until 2026-12-09, a start before the previous one's is malformed."""
    for a, b in zip(cyc, cyc[1:]):
        if b[0] < a[0]:
            raise ValueError(f"start {b[0]} before the previous cycle's {a[0]}")
    return cyc


def sort_by_start(cyc: list) -> list:
    """Mutant: the cycles sorted by start (the span then ends at the latest-starting cycle's end)."""
    return sorted(cyc, key=lambda c: c[0])


# --- must-fail mutants (plan 3.3) ----------------------------------------------------------------------------------


def mutate(mod, fn, *edits):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        assert old in src, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(mod))
    exec(compile(src, f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def bh_step_down(p: dict) -> dict:
    """Mutant: BH's adjustment made step-down (a running maximum from the smallest p up)."""
    items = sorted((v, k) for k, v in p.items() if v is not None and math.isfinite(v))
    m, run, out = len(items), 0.0, {k: None for k in p}
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, m * v / (i + 1)))
        out[k] = run
    return out


MUTANTS = {
    "no deduplication": (C, "pattern_anchors", [("x - first <= dedup + EPS_T", "False")], check_dedup_perfect),
    "chaining clusters": (C, "pattern_anchors", [("snare[-1] |= c == 1\n            continue",
                                                  "snare[-1] |= c == 1\n            first = x\n            continue")],
                          check_no_chaining),
    "precision dropped (R alone)": (C, "lock_windows", [("den = 2 * M + Ua + up", "den = 2 * M + Ua")],
                                    check_dense_grid_pays_for_its_false_predictions),
    "PL_u scores every window": (C, "lock_windows", [('out["F_u"].append(f if a.any() else nan)',
                                                      'out["F_u"].append(f)')],
                                 check_pl_u_leaves_out_windows_without_anchors),
    "micro F without precision": (C, "micro_f", [("den = 2 * M + Ua + Up", "den = 2 * M + Ua")],
                                  check_drumless_predictions_are_charged),
    "micro PL_u counts every window": (C, "micro_f", [('sel = sel & np.asarray(rec["anchored"], bool)', "sel = sel")],
                                       check_drumless_predictions_are_charged),
    "a primary row on one reading": (V, "primary_reading", [("if a is not None and a == b:", "if a is not None:")],
                                     check_primary_needs_both_readings),
    "runs ignore unmatched predictions": (C, "lock_index", [("and not stray(un, at[j], at[j + k - 1])", "")],
                                          check_runs_see_strays),
    "tau from the marker": (C, "relock", [("tau=float(at[j]) - a0", "tau=float(at[j]) - b")],
                            check_tau_from_the_entry),
    "tau uncapped": (C, "relock", [("tau=limit - a0, before=None", "tau=float('inf'), before=None")],
                     check_tau_capped),
    "Bonferroni for Holm": (V, "holm", [("run = max(run, min(1.0, (m - i) * v))", "run = min(1.0, m * v)")],
                            check_holm),
    "don't-care matches counted as false": (C, "lock_match", [("ign[j] = True", "pass")], check_dontcare),
    "don't-care matched before the anchors": (C, "lock_match", [
        ("for i, j in pair_index(at[idx], est, tol):",
         "for _, j in pair_index(np.sort(np.asarray([] if dontcare is None else dontcare, float)), est, tol):\n"
         "        used[j] = True\n    for i, j in pair_index(at[idx], est[~used], tol):")], check_dontcare),
}


def test_the_real_functions_pass_every_mutants_check():
    for _, (_, _, _, check) in MUTANTS.items():
        assert passes(check)


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_fails(name, monkeypatch):
    mod, fn, edits, check = MUTANTS[name]
    monkeypatch.setattr(mod, fn, mutate(mod, getattr(mod, fn), *edits))
    try:
        assert not passes(check), f"mutant {name} passed its check"
    finally:
        _CACHE.clear()


@pytest.mark.parametrize("null", ["continuous", "own bins"])
def test_mutant_deciding_on_another_null_fails(null, monkeypatch):
    """Deciding on the continuous phase (the grid credit: every 16th PL about 0.1) or on the predictor's own bins (a
    32-bin grid keeps half its score) instead of rot-16ths."""
    fn = (lambda cyc, rng, q: C.null_phases(cyc, rng)) if null == "continuous" else (
        lambda cyc, rng, q: C.bin_phases(cyc, rng))
    monkeypatch.setattr(C, "deciding_phases", fn)
    try:
        assert not passes(check_deciding_null_ignores_the_bins)
    finally:
        _CACHE.clear()


def pair_mean_of_windows(a: dict, b: dict, mask=None) -> dict:
    """Mutant: each reading as the mean of per-window PL on the windows both score finitely (verdict.shared), a
    window with no anchor where one predictor is silent (0/0) dropping for both."""
    out = {}
    for r in ("f", "u"):
        sh = V.shared({"a": list(a[f"PL_{r}"]), "b": list(b[f"PL_{r}"])})
        out[r] = (float(np.nanmean(sh["a"])), float(np.nanmean(sh["b"])))
    return out


def test_mutant_per_window_mean_fails(monkeypatch):
    monkeypatch.setattr(C, "pair_micro", pair_mean_of_windows)
    assert not passes(check_drumless_predictions_are_charged)


def test_mutant_k_one_fails(monkeypatch):
    monkeypatch.setattr(C, "LOCK_K", 1)
    assert not passes(check_k_is_three)


def test_mutant_lookahead_horizon_fails(monkeypatch):
    from test_scorer_extensions import horizon_lookahead
    monkeypatch.setattr(C, "horizon_predictions", horizon_lookahead)
    assert not passes(check_horizons)


def test_mutant_bh_step_down_fails(monkeypatch):
    monkeypatch.setattr(V, "bh", bh_step_down)
    assert not passes(check_bh)


@pytest.mark.parametrize("mutant,check", [(drop_backward, check_backward_cycle_kept),
                                          (clip_backward, check_backward_cycle_kept),
                                          (refuse_backward, check_backward_cycle_kept),
                                          (sort_by_start, check_span_in_report_order)])
def test_mutant_backward_cycle_rules_fail(mutant, check, monkeypatch):
    """4.26's rule for a cycle that starts before its predecessor (T3's): dropping it, clipping it to its
    predecessor's start, refusing it (the reference until 2026-12-09) or sorting the cycles by start each fail."""
    real = C.horizon_predictions
    monkeypatch.setattr(C, "horizon_predictions", lambda cyc, h: real(mutant(list(cyc)), h))
    assert not passes(check)
