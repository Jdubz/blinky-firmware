"""L1 for the pattern lock score (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26): the confidence_study mirror against
pattern_lock_ref.py, the reference written from the plan alone by another hand (standard library, plain loops,
augmenting paths, runs counted anchor by anchor). Integer outputs (matches, counts, run lengths, lock indices, "not
locked") must be equal exactly, floats within 1e-12, nan where the other is nan.

Checked on the L0 fixtures (test_pattern_lock's), and on 200 random fixtures: random patterns and grids, cycles
jittered by up to one frame, period jumps, cycles starting before their predecessor, random breaks, abstaining cycles, flams, owner markers, don't-care events, weights and
null phases (continuous and on the 16th grid, drawn here and passed to both, so neither draws its own), and the
micro F on a mask and the wrap remainder. The study runs the same comparison on its real
predictor outputs before scoring anything (pattern_lock_study --parity-only).
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

import confidence_study as C
import pattern_lock_ref as R
import test_pattern_lock as L

FLOAT_TOL = 1e-12
FRAME_S = 1.0 / 62.5


def same(a, b, path: str = "") -> None:
    """a (mirror) equals b (reference): every key of b, element by element; ints and bools exactly."""
    if isinstance(b, dict):
        for k in b:
            assert k in a, f"{path}: the mirror has no {k!r}"
            same(a[k], b[k], f"{path}.{k}")
        return
    if isinstance(b, (list, tuple)):
        a = list(a)
        assert len(a) == len(b), f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
        return
    if b is None:
        assert a is None, f"{path}: {a!r} != None"
        return
    if isinstance(b, bool):
        assert isinstance(a, (bool, np.bool_)) and bool(a) == b, f"{path}: {a!r} != {b!r}"
        return
    if isinstance(b, int):
        assert isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_)), f"{path}: {a!r} not an int"
        assert int(a) == b, f"{path}: {a} != {b}"
        return
    if isinstance(b, str):
        assert a == b, f"{path}: {a!r} != {b!r}"
        return
    assert isinstance(a, (float, int, np.floating, np.integer)) and not isinstance(a, (bool, np.bool_)), \
        f"{path}: {a!r} is not a number"
    x, y = float(a), float(b)
    if math.isnan(y):
        assert math.isnan(x), f"{path}: {x} != nan"
    else:
        assert abs(x - y) <= FLOAT_TOL, f"{path}: {x!r} != {y!r}"


def ref_cycles(cycles) -> list:
    return [(float(c[0]), float(c[1]), [float(t) for t in c[2]]) for c in cycles]


def check_all(fx: dict) -> None:
    """Every function of the score, mirror against reference, on one fixture."""
    kicks, snares = fx["kicks"], fx["snares"]
    an = C.pattern_anchors(kicks, snares)
    ra = R.anchors(kicks, snares)
    same([(t, k, s) for t, k, s in zip(an.t, an.kick, an.snare)], ra, "anchors")
    at = [x[0] for x in ra]

    br = C.label_breaks(kicks)
    same(br, R.label_breaks(kicks), "label_breaks")
    bnd = C.lock_boundaries(br, fx["owner"])
    same([tuple(b) for b in bnd], R.boundaries(br, fx["owner"]), "boundaries")
    bt = [b.t for b in bnd]

    cyc = fx["cycles"]
    rc = ref_cycles(cyc)
    for h in C.HORIZONS:
        p, s = C.horizon_predictions(cyc, h)
        same((list(p), s), R.predictions(rc, h), f"predictions h{h}")
    for ph in fx["phases"]:
        same([(c[0], c[1], list(c[2])) for c in C.rotate_cycles(cyc, ph)], R.rotate(rc, ph), "rotate")

    starts, end, w, dc = fx["starts"], fx["end"], fx["weights"], fx["dontcare"]
    for h in C.HORIZONS:
        m = C.pattern_lock(cyc, at, bt, starts, end, h, fx["phases"], weights=w, dontcare=dc)
        r = R.pattern_lock(rc, at, bt, starts, end, h, fx["phases"], weights=w, dontcare=dc)
        same(m, r, f"pattern_lock h{h}")
        mask = [bool((i * 7 + h) % 3) for i in range(len(starts))]
        for rd in ("f", "u"):
            same(C.micro_f(m["real"], mask, rd), R.micro(r["real"], mask, rd), f"micro {rd} h{h}")
        if h == 1:
            for k in C.LOCK_KS:
                real = m["real"]
                same(C.relock(at, real["inside"], real["matched"], real["unmatched"], bt, end, k),
                     R.relock(at, list(real["inside"]), list(real["matched"]), list(real["unmatched"]), bt, end, k),
                     f"relock k{k}")
                same(C.lock_share(at, real["inside"], real["matched"], real["unmatched"], k),
                     R.lock_share(at, list(real["inside"]), list(real["matched"]), list(real["unmatched"]), k),
                     f"lock_share k{k}")
    q = fx["beat"] / 4
    same([C.wrap_remainder(c[1], q) for c in cyc], [R.wrap_remainder(c[1], q) for c in rc], "wrap_remainder")
    same(C.four_on_the_floor(kicks, fx["beat"], fx["origin"]), R.four_on_the_floor(kicks, fx["beat"], fx["origin"]),
         "four_on_the_floor")
    same(C.anchors_per_bar(at, fx["beat"], fx["origin"]), R.anchors_per_bar(at, fx["beat"], fx["origin"]),
         "anchors_per_bar")


# --- the L0 fixtures -----------------------------------------------------------------------------------------------


def l0_fixture(cyc, kicks, snares, dur: float, owner=(), dontcare=None, weights=False) -> dict:
    rng = np.random.default_rng(C.SEED)
    phases = [C.null_phases(cyc, rng) for _ in range(3)]
    at = C.pattern_anchors(kicks, snares).t
    w = None
    if weights:
        w = list(C.entry_weights(at, C.label_breaks(kicks), C.anchors_per_bar(at, L.BAR / 4, 0.0)))
    return {"kicks": [float(x) for x in kicks], "snares": [float(x) for x in snares], "owner": list(owner),
            "cycles": cyc, "phases": phases, "starts": C.span_window_starts(dur), "end": dur, "weights": w,
            "dontcare": dontcare, "beat": L.BAR / 4, "origin": 0.0}


L0 = {f"table: {n}": (lambda n=n: l0_fixture(L.cycles(L.BINS[L.TABLE[n][0]]), *L.hits(L.TABLE[n][1], range(L.NBARS)),
                                             L.DUR))
      for n in L.TABLE}
L0.update({f"relock: {n}": (lambda n=n: l0_fixture(L.bars_bins(L.CASES[n]), *L.hits(L.P44, L.R_BARS), L.R_DUR,
                                                    owner=[(L.RET - 1.0, "drop")]))
           for n in L.CASES})
L0["break predictions"] = lambda: l0_fixture(L.break_case(), *L.hits(L.P44, L.R_BARS), L.R_DUR)
L0["entry weighted"] = lambda: l0_fixture(L.bars_bins(lambda b: None if b in L.BREAK_BARS else L.BINS["kicks"]),
                                          *L.hits(L.BRK, L.R_BARS), L.R_DUR, weights=True)
L0["don't-care"] = lambda: l0_fixture(L.cycles(L.BINS["perfectbrk"] + [L.GHOST]), *L.hits(L.BRK, range(L.NBARS)),
                                      L.DUR, dontcare=[float(x) for x in L.ghost_times()])
L0["abstains"] = lambda: l0_fixture(L.cycles([]), *L.hits(L.P44, range(L.NBARS)), L.DUR)
L0["a cycle before its predecessor"] = lambda: l0_fixture(L.backward_cycles(), *L.hits(L.P44, range(L.NBARS)), L.DUR)
L0["the last report before its predecessor"] = lambda: l0_fixture(L.backward_cycles(last=True),
                                                                   *L.hits(L.P44, range(L.NBARS)), L.DUR)


@pytest.mark.parametrize("name", list(L0))
def test_parity_on_the_l0_fixtures(name):
    check_all(L0[name]())


# --- random fixtures -----------------------------------------------------------------------------------------------


def random_fixture(seed: int) -> dict:
    r = random.Random(seed)
    bar = r.choice([1.6, 1.875, 1.92, 2.0, 2.4])
    step = bar / 16
    nbars = r.randint(16, 40)
    kp = sorted(r.sample(range(16), r.randint(1, 5)))
    sp = sorted(r.sample(range(16), r.randint(0, 3)))
    gap = set()
    for _ in range(r.randint(0, 2)):                      # breaks: whole bars with no hits
        g0 = r.randint(2, max(2, nbars - 6))
        gap |= set(range(g0, g0 + r.randint(2, 6)))
    kicks, snares, ghosts = [], [], []
    for b in range(nbars):
        if b in gap:
            continue
        for x in kp:
            if r.random() < 0.9:
                kicks.append(round(b * bar + x * step + r.uniform(-0.015, 0.015), 6))
        for x in sp:
            if r.random() < 0.9:
                t = b * bar + x * step + r.uniform(-0.015, 0.015)
                snares.append(round(t, 6))
                if r.random() < 0.2:                       # a flam: a second snare 20-60 ms later
                    snares.append(round(t + r.uniform(0.02, 0.06), 6))
                if r.random() < 0.3:
                    ghosts.append(round(t - step * r.choice([1, 2]) + r.uniform(-0.01, 0.01), 6))
    kicks.sort()
    snares.sort()
    nb = r.choice([12, 16, 24])
    period = bar * r.choice([1.0, 1.0, 1.0 + r.uniform(-0.04, 0.04), 2.0])
    cyc, s = [], r.uniform(0.0, 0.2)
    while s + period <= nbars * bar + 2 * bar:
        start = max(0.0, s + r.choice([-1, 0, 1]) * FRAME_S)
        p = period
        if cyc and r.random() < 0.05:
            # a period jump, sometimes restating the cycle before: a start before its predecessor's (4.26, "Cycles in
            # report order"), as the chip's snaps to another period reported until 2026-12-09
            p = period * r.choice([0.25, 0.5, 2.0, 4.0])
            if r.random() < 0.5:
                start = max(0.0, cyc[-1][0] - r.uniform(0.0, 0.35))
        if r.random() < 0.1:
            bins = []                                         # abstains
        else:
            bins = sorted(r.sample(range(nb), r.randint(1, min(nb, 8))))
        times = np.asarray([start + bi / nb * p for bi in bins], float)
        cyc.append((start, p, times, nb))
        s = max(s, start) + p
    end_t = nbars * bar
    owner = sorted({(round(r.uniform(0, end_t), 3), r.choice([None, "drop", "breakdown", "build"]))
                    for _ in range(r.randint(0, 3))}, key=lambda m: m[0])
    q = bar / 16
    phases = [[r.uniform(0.0, c[1]) if r.random() < 0.5 else r.randrange(max(1, round(c[1] / q))) * q for c in cyc]
              for _ in range(r.randint(0, 4))]
    at = R.anchors(kicks, snares)
    weights = None if r.random() < 0.5 else [r.choice([1.0, 1.0, 1.0, r.uniform(1.0, 8.0)]) for _ in at]
    dontcare = None if r.random() < 0.4 else sorted(ghosts)
    end = r.choice([end_t, end_t - r.uniform(0, 10)])
    return {"kicks": kicks, "snares": snares, "owner": owner, "cycles": cyc, "phases": phases,
            "starts": C.span_window_starts(end_t), "end": end, "weights": weights, "dontcare": dontcare,
            "beat": bar / 4, "origin": r.uniform(-0.05, 0.05)}


@pytest.mark.parametrize("seed", range(200))
def test_parity_on_random_fixtures(seed):
    check_all(random_fixture(seed))


def test_the_random_fixtures_hold_cycles_before_their_predecessor():
    """The random fixtures exercise 4.26's rule: some cycles start before their predecessor's."""
    n = sum(any(b[0] < a[0] for a, b in zip(fx["cycles"], fx["cycles"][1:]))
            for fx in (random_fixture(seed) for seed in range(200)))
    assert n >= 20, n


def test_the_comparison_sees_a_difference():
    """The checker itself: a float off by 1e-9, an int, a bool, a nan, a missing key and a length all fail."""
    for a, b in ((1.0 + 1e-9, 1.0), (2, 3), (np.bool_(True), False), (1.0, float("nan")), ({}, {"x": 1}),
                 ([1.0], [1.0, 2.0]), (1.0, 1), (None, 0.0)):
        with pytest.raises(AssertionError):
            same(a, b)
    same(np.float64("nan"), float("nan"))
    same(np.array([1, 2]), [1, 2])


def test_mutant_mirror_chaining_is_caught(monkeypatch):
    """A mirror that chains clusters disagrees with the reference on a fixture with 40 ms steps."""
    mutant = L.mutate(C, C.pattern_anchors, ("snare[-1] |= c == 1\n            continue",
                                             "snare[-1] |= c == 1\n            first = x\n            continue"))
    monkeypatch.setattr(C, "pattern_anchors", mutant)
    fx = l0_fixture(L.cycles(L.BINS["perfect44"]), [0.0, 0.08, 20.0], [0.04], L.DUR)
    with pytest.raises(AssertionError):
        check_all(fx)


def test_mutant_mirror_greedy_matching_is_caught(monkeypatch):
    """The mirror's maximum matching replaced by greedy closest pairs alone: one case where it is not maximum."""
    def greedy(ref, est, tol):
        cand = sorted((abs(e - x), i, j) for i, x in enumerate(ref) for j, e in enumerate(est)
                      if x - tol - 1e-12 <= e <= x + tol + 1e-12)
        ur, ue, out = set(), set(), []
        for _, i, j in cand:
            if i not in ur and j not in ue:
                ur.add(i)
                ue.add(j)
                out.append((i, j))
        return out
    monkeypatch.setattr(C, "pair_index", greedy)
    # anchors 1.00 and 1.06, predictions 1.04 and 1.10: greedy takes the closest pair (1.06, 1.04) first and 1.00 is
    # left with nothing within 50 ms; the maximum matching pairs (1.00, 1.04) and (1.06, 1.10).
    w = C.lock_windows([1.00, 1.06], [1.04, 1.10], (0.0, 8.0), [0.0])
    r = R.score([1.00, 1.06], None, [1.04, 1.10], (0.0, 8.0), [0.0])
    assert r["n_matches"] == 2
    with pytest.raises(AssertionError):
        same(w, r)
