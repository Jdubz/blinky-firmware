"""Trust Q for the LED gate (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.11, phase 4a), reference.

Q is built only from signals that earned a vote on the reviews (plan section 9): fold peakiness and S3's repPred.
Each gets a monotone map to P(the next cycle's kicks are predicted) (T3 >= 0.5), fitted by isotonic regression on
other tracks (leave one track out in the study). The maps combine by min (failure flags pull Q down) or product,
and Q then falls at once and rises with a time constant (TAU_RISE_S), as the plan specifies.
"""

from __future__ import annotations

import math

import numpy as np

TAU_RISE_S = 2.0


def pav_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic (non-decreasing) regression of y on x by pool-adjacent-violators: (block upper x, block value).
    Equal x values are pooled first (their weighted mean y), so the fit is a function of x and doesn't depend on the
    order of tied samples."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if not len(x):
        return np.array([np.inf]), np.array([np.nan])
    ux, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    uy = np.bincount(inv, weights=y, minlength=len(ux)) / cnt
    vals, wts, ends = [], [], []
    for xi, yi, wi in zip(ux, uy, cnt):
        vals.append(float(yi))
        wts.append(float(wi))
        ends.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:], wts[-2:], ends[-2:] = [v], [w], [ends[-1]]
    return np.array(ends), np.array(vals)


def pav_predict(model: tuple[np.ndarray, np.ndarray], x) -> np.ndarray:
    """The fitted step function at x (nan in, nan out); beyond the last block, the last value."""
    ends, vals = model
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    idx = np.clip(np.searchsorted(ends, x[ok], side="left"), 0, len(vals) - 1)
    out[ok] = vals[idx]
    return out


def combine(parts: list[np.ndarray], how: str = "min") -> np.ndarray:
    """Per sample, the min or product of the available (finite) parts; nan if none."""
    m = np.vstack([np.asarray(p, float) for p in parts])
    fin = np.isfinite(m)
    if how == "min":
        out = np.where(fin, m, np.inf).min(axis=0)
    else:
        out = np.where(fin, m, 1.0).prod(axis=0)
    out[~fin.any(axis=0)] = np.nan
    return out


def dynamics(target: np.ndarray, t: np.ndarray, tau_rise: float = TAU_RISE_S) -> np.ndarray:
    """Q follows a falling target at once and a rising one with time constant tau_rise (s); nan holds."""
    q = np.full(len(target), np.nan)
    cur, last_t = math.nan, None
    for i, (x, ti) in enumerate(zip(target, t)):
        if np.isfinite(x):
            if math.isnan(cur) or x <= cur:
                cur = float(x)
            else:
                dt = 0.0 if last_t is None else ti - last_t
                cur += (1.0 - math.exp(-dt / tau_rise)) * (float(x) - cur)
        q[i] = cur
        last_t = ti
    return q


def compress(model: tuple[np.ndarray, np.ndarray], x_train: np.ndarray, knots: int = 16) -> tuple[list, list]:
    """The fitted step function as `knots` (x, y) points for the firmware: x at quantiles of the training data, y the
    fit there (non-decreasing). Between knots the firmware takes the left knot's y (a step, like the fit)."""
    x = np.asarray(x_train, float)
    x = x[np.isfinite(x)]
    xs = np.unique(np.quantile(x, np.linspace(0, 1, knots)))
    ys = np.maximum.accumulate(pav_predict(model, xs))
    return [round(float(v), 4) for v in xs], [round(float(v), 4) for v in ys]


def lut(xs: list, ys: list, x: float) -> float:
    """The firmware lookup: y of the last knot at or below x (the first knot's y below it); nan in, nan out."""
    if not np.isfinite(x):
        return float("nan")
    i = int(np.searchsorted(np.asarray(xs), x, side="right")) - 1
    return float(ys[max(0, i)])
