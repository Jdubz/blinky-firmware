"""Independent reference for the accent fold at the fractional period (docs/COUPLED_RHYTHM_PLAN_2026_12.md, 4g).

The firmware (AudioTracker, accent position) folds rhythm source 0's snapshot over epochs that start at multiples
of the fractional period periodF before the newest one, reading between samples. Its L3 check so far was the ACF
equivalence gate against acf_reference.h, which the 4g PR changed to copy the firmware's fold, so it can't catch a
mistake the two share. This is the fold written from its definition instead, in numpy:

    fold[j] = sum_k w_k * x(n - P + j - k * periodF),   w_k = exp(-decay * k),   for every k with a start >= 0

where x(t) is the snapshot linearly interpolated (np.interp) and P the integer period; the accent is the fold's
first maximum, refined by a parabola through its circular neighbours (clamped to +-0.5 bin), kept only when the
fold has two epochs and a peak above its mean (otherwise the firmware keeps its earlier accent, which isn't
compared). test_fold_reference.py checks this reference on known answers, then the firmware against it on the
harness's --acf-snapshots.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def fold(x: np.ndarray, period: int, period_f: float, decay: float, fractional: bool = True) -> tuple[np.ndarray, int]:
    """(fold over the period's bins, epochs). Epoch k starts k periods before the newest one, which starts at
    n - period: at the fractional period (4g), or at the integer one (the pre-4g fold)."""
    x = np.asarray(x, float)
    n = len(x)
    step = period_f if fractional else float(period)
    idx = np.arange(n, dtype=float)
    out = np.zeros(period)
    k = 0
    while True:
        start = (n - period) - k * step
        if start < 0:
            break
        out += np.exp(-decay * k) * np.interp(start + np.arange(period), idx, x)
        k += 1
    return out, k


def accent(f: np.ndarray, epochs: int) -> float | None:
    """The fold's peak bin, parabola-refined; None when the fold has fewer than 2 epochs or no peak above its mean."""
    if epochs < 2 or not len(f):
        return None
    p = len(f)
    j = int(np.argmax(f))
    if not f[j] > f.mean() + 1e-6:
        return None
    a, b, c = f[(j - 1) % p], f[j], f[(j + 1) % p]
    den = a - 2 * b + c
    r = float(j)
    if abs(den) > 1e-9:
        r += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        if r < 0:
            r += p
    return r


def read_snapshots(path: Path) -> list[dict]:
    """--acf-snapshots rows: snap frame, period, periodF, the firmware's accent, decay, count, then the snapshot."""
    out = []
    for line in Path(path).read_text().splitlines():
        v = line.split(",")
        n = int(v[5])
        out.append({"snap": int(v[0]), "period": int(v[1]), "period_f": float(v[2]), "accent": float(v[3]),
                    "decay": float(v[4]), "x": np.asarray([float(t) for t in v[6:6 + n]])})
    return out


def circ(a: float, b: float, p: int) -> float:
    d = abs(a - b) % p
    return min(d, p - d)


def compare(snaps: list[dict], fractional: bool = True, tol: float = 1e-3) -> dict:
    """The firmware's accent against the reference's on each snapshot whose fold the firmware read (2 epochs in the
    window: count >= 2 * period) and whose reference fold has a peak. Differences beyond tol bins are listed.
    tol: the firmware sums in single precision over at most 132 bins and ~12 epochs; 1e-3 bin is 16 us."""
    n = skipped = 0
    bad = []
    for s in snaps:
        if len(s["x"]) < 2 * s["period"]:
            skipped += 1
            continue
        f, ep = fold(s["x"], s["period"], s["period_f"], s["decay"], fractional)
        a = accent(f, ep)
        if a is None:
            skipped += 1
            continue
        n += 1
        d = circ(a, s["accent"], s["period"])
        if not np.isfinite(d) or d > tol:   # a nan or infinite firmware accent is a difference, not a match
            bad.append({"snap": s["snap"], "period": s["period"], "period_f": round(s["period_f"], 4),
                        "firmware": round(s["accent"], 4), "reference": round(a, 4), "diff": round(d, 4)})
    return {"compared": n, "skipped": skipped, "differ": bad}
