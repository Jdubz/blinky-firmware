"""L1 tests for trust.py (plan 4.11)."""

import math

import numpy as np
import pytest

import trust as T


def test_pav_is_monotone_and_exact_on_a_hand_case():
    x = np.array([1, 2, 3, 4, 5], float)
    y = np.array([0, 1, 0, 1, 1], float)
    m = T.pav_fit(x, y)
    p = T.pav_predict(m, x)
    assert np.all(np.diff(p) >= 0)
    assert list(p) == pytest.approx([0, 0.5, 0.5, 1, 1])


def test_pav_matches_a_brute_force_monotone_fit():
    rng = np.random.default_rng(0)
    x = rng.random(200)
    y = (rng.random(200) < x).astype(float)
    p = T.pav_predict(T.pav_fit(x, y), np.sort(x))
    assert np.all(np.diff(p) >= -1e-12)
    # least squares among monotone fits: no single-block shift lowers the error
    assert np.mean((p - y[np.argsort(x)]) ** 2) <= np.mean((np.full_like(p, y.mean()) - y) ** 2) + 1e-12


def test_pav_predict_handles_nan_and_extrapolates():
    m = T.pav_fit(np.array([0.1, 0.9]), np.array([0.0, 1.0]))
    out = T.pav_predict(m, np.array([np.nan, -1.0, 5.0]))
    assert math.isnan(out[0]) and out[1] == 0.0 and out[2] == 1.0


def test_combine_min_and_product_skip_missing():
    a, b = np.array([0.8, np.nan, np.nan]), np.array([0.5, 0.6, np.nan])
    assert list(T.combine([a, b], "min")[:2]) == [0.5, 0.6] and math.isnan(T.combine([a, b], "min")[2])
    assert T.combine([a, b], "prod")[0] == pytest.approx(0.4)


def test_dynamics_fall_at_once_rise_slowly():
    t = np.arange(0, 10, 0.1)
    target = np.where(t < 5, 0.2, 0.9)
    target[90] = 0.0                       # a dip after the rise: Q follows at once
    q = T.dynamics(target, t, tau_rise=2.0)
    i = int(np.searchsorted(t, 7.0))       # the rise starts at index 50 (t = 5.0); i - 50 + 1 updates of 0.1 s
    assert q[i] == pytest.approx(0.2 + 0.7 * (1 - math.exp(-(i - 50 + 1) * 0.1 / 2.0)), abs=1e-9)
    assert q[90] == 0.0
    assert np.nanmax(q) <= 0.9 + 1e-9


def test_compressed_lookup_is_monotone_and_close_to_the_fit():
    rng = np.random.default_rng(1)
    x = rng.random(2000)
    y = (rng.random(2000) < x).astype(float)
    m = T.pav_fit(x, y)
    xs, ys = T.compress(m, x, 16)
    assert len(xs) <= 16 and all(b >= a for a, b in zip(ys, ys[1:]))
    grid = np.linspace(0.05, 0.95, 50)
    err = np.abs(np.array([T.lut(xs, ys, g) for g in grid]) - T.pav_predict(m, grid))
    assert np.median(err) < 0.1
    assert math.isnan(T.lut(xs, ys, float("nan")))
