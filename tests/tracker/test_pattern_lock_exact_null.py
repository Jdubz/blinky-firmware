"""The exact chance level (confidence_study.expected_lock_windows; 2026-12-22): known answers by brute force.

The null rotates every group (a tracker cycle for rot-16ths, a music bar for the bar null) by a uniform whole number of
16ths, independently, so its expectation is the mean over every joint rotation. On small synthetic tracks that mean is
enumerated outright (lock_windows on each joint rotation) and the sweep must equal it exactly, with cycles that overlap,
gaps, anchors two groups can reach, and don't-care events. One 4 s window holds everything, so the scorer's choice
among equal-size matchings can't move a count between windows. Must-fail mutant: the groups scored one at a time (each
group's rotations against the anchors alone, the first prototype), which counts an anchor two groups can reach twice.
"""
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import confidence_study as C  # noqa: E402

TOL = C.PL_TOL


def track(seed: int, n_cyc: int = 9, period: float = 0.5, jitter: float = 0.06, overlap: float = 0.0):
    """Cycles of about `period` s from 0 with starts jittered (overlaps and gaps; `overlap` s more of each cycle under
    the next), 1-3 predictions each, anchors near a jittered grid and two don't-care events."""
    rng = np.random.default_rng(seed)
    cyc, s = [], 0.0
    for _ in range(n_cyc):
        p = period * (1 + rng.uniform(-0.08, 0.08))
        t = np.sort(s + rng.uniform(0, p, rng.integers(1, 4)))
        cyc.append((s, p, t, 8))
        s += p - overlap + rng.uniform(-jitter, jitter)
    end = cyc[-1][0] + cyc[-1][1]
    grid = np.arange(0.0, end, 0.125)
    at = np.sort((grid + rng.normal(0, 0.012, len(grid)))[rng.random(len(grid)) < 0.4])
    dc = np.sort(rng.uniform(0, end, 2))
    return cyc, at, dc


def brute(groups, at, span, starts, q, dc, h_groups=None):
    """The null's mean over every joint rotation: lock_windows on each."""
    ns = [max(1, int(round(g[1] / q))) for g in groups]
    acc = {k: np.zeros(len(starts)) for k in ("Mw", "Uaw", "up")}
    combos = list(itertools.product(*[range(n) for n in ns]))
    for ks in combos:
        rot = C.rotate_cycles(groups, [k * q for k in ks])
        pred = np.sort(np.concatenate([np.asarray(g[2], float) for g in rot])) if rot else np.zeros(0)
        w = C.lock_windows(at, pred, span, starts, dontcare=dc)
        for k in acc:
            acc[k] += np.asarray(w[k], float)
    return {k: v / len(combos) for k, v in acc.items()}


def one_at_a_time(groups, at, span, starts, q, dc):
    """Mutant: each group's rotations scored against the anchors alone, summed over the groups."""
    pa = np.zeros(len(at))
    up_t, up_p = [], []
    for g in groups:
        n = max(1, int(round(g[1] / q)))
        for k in range(n):
            x = C.rotate_cycles([g], [k * q])[0][2]
            _, matched, un, _ = C.lock_match(at, np.sort(x), span, TOL, dc)
            pa += matched / n
            up_t += list(un)
            up_p += [1.0 / n] * len(un)
    ins = (at >= span[0]) & (at < span[1])
    w0 = starts[0]
    a = ins & (at >= w0) & (at < w0 + C.WIN_S)
    ut, upp = np.asarray(up_t), np.asarray(up_p)
    return {"Mw": np.array([pa[a].sum()]), "Uaw": np.array([(1 - pa[a]).sum()]),
            "up": np.array([upp[(ut >= w0) & (ut < w0 + C.WIN_S)].sum()])}


def same(a, b, tol=1e-9):
    return all(np.allclose(np.asarray(a[k], float), np.asarray(b[k], float), atol=tol) for k in ("Mw", "Uaw", "up"))


@pytest.mark.parametrize("seed", range(6))
def test_rot16_equals_the_enumeration(seed):
    cyc, at, dc = track(seed)
    q = 0.25                                       # n = 2 per cycle: 2^9 joint rotations
    span, starts = (0.0, cyc[-1][0] + cyc[-1][1]), [0.0]
    ex = C.expected_lock_windows(cyc, at, span, starts, q, dontcare=dc)
    br = brute(cyc, at, span, starts, q, dc)
    assert same(ex, br), (seed, {k: (ex[k], br[k]) for k in br})


@pytest.mark.parametrize("seed", range(4))
def test_overlapping_cycles(seed):
    """Restated cycles (a third of the tracker's transitions move by over a 16th): each cycle runs 0.15 s under the
    next, so an anchor two groups can reach is common. 13 cycles, so the overlapped track still spans the 4 s window
    (with 9 it ended at about 3.2 s, the window was unscored and the test compared zeros until 2026-12-24)."""
    cyc, at, dc = track(300 + seed, n_cyc=13, overlap=0.15)
    q = 0.25
    span, starts = (0.0, cyc[-1][0] + cyc[-1][1]), [0.0]
    br = brute(cyc, at, span, starts, q, dc)
    assert span[1] >= C.WIN_S and br["Mw"][0] > 0 and br["Uaw"][0] > 0, (span, br)
    assert same(C.expected_lock_windows(cyc, at, span, starts, q, dontcare=dc), br)


@pytest.mark.parametrize("seed", range(3))
def test_more_rotations_per_cycle(seed):
    cyc, at, dc = track(100 + seed, n_cyc=4, period=1.0, jitter=0.1)   # n = 4 per cycle: 4^4
    q = 0.25
    span, starts = (0.0, cyc[-1][0] + cyc[-1][1]), [0.0]
    assert same(C.expected_lock_windows(cyc, at, span, starts, q, dontcare=dc), brute(cyc, at, span, starts, q, dc))


@pytest.mark.parametrize("seed", range(3))
def test_bar_null_equals_the_enumeration(seed):
    cyc, at, dc = track(200 + seed, n_cyc=9)
    span, starts = (0.0, cyc[-1][0] + cyc[-1][1]), [0.0]
    beat = 0.5
    bars = C.bar_cycles(cyc, 1, 0.0, beat)        # 2 s bars, 16 rotations each
    q = beat / 4
    bars = [b for b in bars if len(b[2])]
    assert len(bars) <= 3
    assert same(C.expected_lock_windows(bars, at, span, starts, q, dontcare=dc), brute(bars, at, span, starts, q, dc))


def test_one_rotation_is_the_real_score():
    """n = 1 for every group: the sweep's counts are lock_windows' on the predictions themselves, window by window."""
    cyc, at, dc = track(7, n_cyc=30)
    pred, span = C.horizon_predictions(cyc, 1)
    starts = C.span_window_starts(span[1])
    starts = [s for s in starts if s >= span[0]]
    real = C.lock_windows(at, pred, span, starts, dontcare=dc)
    ex = C.expected_lock_windows(cyc, at, span, starts, 1e9, dontcare=dc)
    assert same(ex, real)


def test_pattern_lock_reads_it_at_horizons_1_and_2():
    cyc, at, dc = track(11)
    q = 0.25
    starts = [0.0]
    for h in (1, 2):
        pred, span = C.horizon_predictions(cyc, h)
        st = [s for s in starts if s >= span[0] and s + C.WIN_S <= span[1]] or [span[0]]
        res = C.pattern_lock(cyc, at, [], st, span[1], h, [], dontcare=dc, exact_q=q)
        br = brute(C.null_groups(cyc, h), at, span, st, q, dc)
        f0 = 2 * br["Mw"][0] / (2 * br["Mw"][0] + br["Uaw"][0] + br["up"][0])
        assert math.isclose(res["micro"]["f"]["F0"], f0, abs_tol=1e-9), (h, res["micro"]["f"]["F0"], f0)


def test_the_draws_converge_to_it():
    """The 20-draw chance level is a sample of the same null: its mean over many draws approaches the exact one."""
    cyc, at, dc = track(13, n_cyc=9)
    q = 0.25
    pred, span = C.horizon_predictions(cyc, 1)
    rng = np.random.default_rng(0)
    ph = [C.grid_phases(cyc, rng, q) for _ in range(4000)]
    mc = C.pattern_lock(cyc, at, [], [0.0], span[1], 1, ph, dontcare=dc)
    ex = C.pattern_lock(cyc, at, [], [0.0], span[1], 1, [], dontcare=dc, exact_q=q)
    assert abs(mc["micro"]["f"]["F0"] - ex["micro"]["f"]["F0"]) < 0.01


@pytest.mark.parametrize("seed", range(3))
def test_past_the_state_bound_it_samples_the_same_null(seed):
    """Past max_states the expectation is estimated from draws of the same joint rotations (2026-12-24: a run of
    switches on a chip capture, 10^7 joint rotations). Cycles overlapping 0.15 s, with the bound forced to 4: the
    sampled counts equal the enumeration within their sampling error (4000 draws; the counts are summed over one
    window of a few anchors, so 0.05), and it says so. Unforced, the same input is swept exactly."""
    cyc, at, dc = track(500 + seed, n_cyc=13, overlap=0.15)
    q = 0.25
    span, starts = (0.0, cyc[-1][0] + cyc[-1][1]), [0.0]
    br = brute(cyc, at, span, starts, q, dc)
    ex = C.expected_lock_windows(cyc, at, span, starts, q, dontcare=dc)
    sm = C.expected_lock_windows(cyc, at, span, starts, q, dontcare=dc, max_states=4)
    assert ex["null"] == "exact" and ex["states"] == 0 and same(ex, br)
    assert sm["null"] == f"sampled:{C.EXACT_SAMPLED_DRAWS}" and sm["states"] > 4
    assert span[1] >= C.WIN_S and br["Mw"][0] > 0 and br["Uaw"][0] > 0, (span, br)
    assert same(sm, br, tol=0.05), {k: (sm[k], br[k]) for k in ("Mw", "Uaw", "up")}
    assert not same(sm, br), "the sampled counts equal the sweep's to 1e-9: the bound did not stop it"


def test_mutant_one_group_at_a_time_fails():
    """Scoring each group alone counts an anchor two overlapping cycles can reach twice: it misses the enumeration."""
    bad = 0
    for seed in range(6):
        cyc, at, dc = track(300 + seed, overlap=0.15)
        span, starts = (0.0, cyc[-1][0] + cyc[-1][1]), [0.0]
        if not same(one_at_a_time(cyc, at, span, starts, 0.25, dc), brute(cyc, at, span, starts, 0.25, dc)):
            bad += 1
    assert bad >= 3, f"the mutant matched the enumeration on {6 - bad} of 6 tracks"


def test_bar_null_through_pattern_lock_and_record():
    """pattern_lock with null_cycles and exact_q gives the enumeration's F0; contribution_study.record reads its one
    row of expected counts (the same windows as the real score)."""
    import contribution_study as CS
    cyc, at, dc = track(400, n_cyc=12)
    beat = 0.5
    bars = [b for b in C.bar_cycles(cyc, 1, 0.0, beat) if len(b[2])]
    pred, span = C.horizon_predictions(cyc, 1)
    res = C.pattern_lock(cyc, at, [], [0.0], span[1], 1, [], dontcare=dc, null_cycles=bars, exact_q=beat / 4)
    br = brute(bars, at, span, [0.0], beat / 4, dc)
    f0 = 2 * br["Mw"][0] / (2 * br["Mw"][0] + br["Uaw"][0] + br["up"][0])
    assert math.isclose(res["micro"]["f"]["F0"], f0, abs_tol=1e-9)
    rec = CS.record(res)
    assert rec["draws"].shape == (1, 3, 1)
    assert math.isclose(CS.micro_pl(rec, np.ones(1), "f"), res["micro"]["f"]["PL"], abs_tol=1e-12)
