"""The section reset's CUSUM sized by its average run lengths (coupled-rhythm plan 4.7; review of 2026-12-07).

The reset (repetition.py, new_slot) runs Page's CUSUM per tested slot: g <- max(0, g + 7) on a slot hit, max(0, g - 4)
on a miss, an alarm at g >= h. Its threshold h = 29 came from a fill heuristic (the smallest a one-bar fill on a beat
cycle can't reach). The textbook way to size a CUSUM's threshold is by its average run length (ARL): ARL0, the
expected cycles to a false alarm while the slot stays at its in-control rate, and ARL1, the expected cycles to the alarm
after a rise (Page 1954; for the Bernoulli CUSUM, Reynolds & Stoumbos 1999, J. Quality Technology 31(1), as restated
by Ross et al. 2012). With integer weights the statistic lives on the whole numbers 0..h-1, so the run length is a
finite absorbing Markov chain and its ARL and distribution are exact (Brook & Evans 1972's method, which needs a
discretisation only when the weights aren't integers).

Here:
  arl            ARL from g = 0 at a hit rate p (exact: (I - Q)^-1 1 over the transient states)
  arl_exact      the same in rational arithmetic (the tests' known answers)
  run_length_cdf P(alarm within T cycles) from g = 0
  fwer           the family-wise false-alarm probability of many slots tested at once, each at its own measured rate for
                 its own number of tested cycles (Sidak's product: the slots overlap by their +-1-bin dilation, so they
                 are positively dependent and the product bounds the family's rate from above)
  choose_h       the smallest h at or above the fill bound (SLOT_H) whose mean per-track family-wise rate is at most
                 the target

Under the design's null a tested slot's rate is below the gate's 1/4 (repetition.SLOT_P0). Slots measured at or above
it while tested are rises (or the memory's lag behind a real one) and are counted apart, never as the null.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

UP, DOWN = 7, 4               # repetition.SLOT_W_HIT, SLOT_W_MISS
H_FILL = 29                   # repetition.SLOT_H: the fill bound (4 consecutive hits on a beat cycle reach 28)
NULL_MAX = 0.25               # repetition.SLOT_P0: a tested slot's in-control rate is below it
FWER_TARGET = 0.05            # the family-wise false-alarm probability per review aimed at (the convention)
H_MAX = 400


def transient(h: int, p: float, up: int = UP, down: int = DOWN) -> np.ndarray:
    """The CUSUM's transition matrix over its transient states 0..h-1 at hit rate p (rows: from; an alarm leaves)."""
    if h < 1:
        raise ValueError("h must be >= 1")
    Q = np.zeros((h, h))
    for g in range(h):
        if g + up < h:
            Q[g, g + up] += p
        Q[g, max(0, g - down)] += 1.0 - p
    return Q


def arl(h: int, p: float, up: int = UP, down: int = DOWN) -> float:
    """Expected cycles to the alarm from g = 0 at hit rate p (inf at p = 0)."""
    if p <= 0.0:
        return float("inf")
    Q = transient(h, p, up, down)
    return float(np.linalg.solve(np.eye(h) - Q, np.ones(h))[0])


def arl_exact(h: int, p: Fraction, up: int = UP, down: int = DOWN) -> Fraction:
    """arl in rational arithmetic (Gauss-Jordan on (I - Q) L = 1): the tests' known answers."""
    p = Fraction(p)
    n = h
    A = [[Fraction(0)] * n + [Fraction(1)] for _ in range(n)]
    for g in range(n):
        A[g][g] += 1
        if g + up < h:
            A[g][g + up] -= p
        A[g][max(0, g - down)] -= 1 - p
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        inv = 1 / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return A[0][n]


def run_length_cdf(h: int, p: float, T: int, up: int = UP, down: int = DOWN) -> float:
    """P(the alarm comes within T cycles) from g = 0 at hit rate p."""
    if T <= 0 or p <= 0.0:
        return 0.0
    Q = transient(h, p, up, down)
    v = np.zeros(h)
    v[0] = 1.0
    for _ in range(int(T)):
        v = v @ Q
    return float(1.0 - v.sum())


def fwer(h: int, slots: list[tuple[float, int]], up: int = UP, down: int = DOWN) -> float:
    """The family-wise false-alarm probability of slots tested at once: slots = [(rate, tested cycles)], each from
    g = 0 (Sidak's product over the slots)."""
    keep = 1.0
    cache: dict = {}
    for r, T in slots:
        k = (round(float(r), 6), int(T))
        if k not in cache:
            cache[k] = run_length_cdf(h, k[0], k[1], up, down)
        keep *= 1.0 - cache[k]
    return 1.0 - keep


def null_slots(groups: list[dict], null_max: float = NULL_MAX) -> tuple[list[tuple[float, int]], int]:
    """A track's slots under the null from its slot trials (snare_memory_study.slot_trials: per run of unchanged bins,
    each bin's tested cycles and its hits while tested): [(rate, tested cycles)] for the bins tested at least once
    whose rate is below null_max, and the count of bins at or above it (rises, left out of the null)."""
    out, rises = [], 0
    for gp in groups:
        for T, H in zip(gp["tested"], gp["hits"]):
            if T <= 0:
                continue
            r = H / T
            if r < null_max:
                out.append((r, int(T)))
            else:
                rises += 1
    return out, rises


def choose_h(tracks: dict[str, list[tuple[float, int]]], target: float = FWER_TARGET, h_min: int = H_FILL,
             h_max: int = H_MAX) -> tuple[int | None, dict[int, float]]:
    """The smallest h in [h_min, h_max] whose mean over tracks of the family-wise false-alarm probability is at most
    target. Returns (h or None, {h tried: mean rate})."""
    tried: dict[int, float] = {}
    for h in range(h_min, h_max + 1):
        m = float(np.mean([fwer(h, s) for s in tracks.values()])) if tracks else 0.0
        tried[h] = m
        if m <= target:
            return h, tried
    return None, tried
