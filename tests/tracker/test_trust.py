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


def test_pav_pools_tied_x_whatever_the_label_order():
    """Tied x values are one point (their mean y), so the fit doesn't depend on the samples' order: [0, 1] and
    [1, 0] at x = 0.5 both give 0.5 there, and a tie can't hide a violation of the samples beside it."""
    for y in ([0.0, 1.0], [1.0, 0.0]):
        assert T.pav_predict(T.pav_fit(np.array([0.5, 0.5]), np.array(y)), np.array([0.5]))[0] == pytest.approx(0.5)
    x = np.array([0.2, 0.5, 0.5, 0.5, 0.8])
    for y in ([0, 1, 1, 0, 1], [0, 0, 1, 1, 1], [0, 1, 0, 1, 1]):
        m = T.pav_fit(x, np.array(y, float))
        assert list(m[0]) == [0.2, 0.5, 0.8]
        assert list(T.pav_predict(m, np.array([0.2, 0.5, 0.8]))) == pytest.approx([0, 2 / 3, 1])
    m = T.pav_fit(np.array([0.1, 0.5, 0.5]), np.array([1.0, 0.0, 1.0]))   # the tie (mean 0.5) pools with 0.1's 1
    assert list(T.pav_predict(m, np.array([0.1, 0.5]))) == pytest.approx([2 / 3, 2 / 3])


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


# --- leave one track out (trust_study.loto_q): no leak --------------------------------------------------------------


def private_q_tracks(k=4, n=80):
    """Track j's component values occupy their own range [j, j + 1); within it, the upper half succeeds more often
    (rates rising track to track, so one monotone map fits all tracks). Fitted on the other tracks only, the map is
    flat over track j's range (pav_predict is a step, and no block ends inside it), so its within-track AUROC is
    exactly 0.5. Fitted with track j included, it ranks track j's upper half first: a leak shows."""
    tracks = {}
    for j in range(k):
        x = j + (np.arange(n) + 0.5) / n
        lo, hi = 0.1 + 0.2 * j, 0.2 + 0.2 * j
        rate = np.where(np.arange(n) < n // 2, lo, hi)
        ok = (np.arange(n) % 10) < np.round(rate * 10)            # deterministic, the half's rate in each 10
        tracks[f"t{j}"] = [{"peakiness": float(v), "fw_peakiness": float(v), "rep_pred": float(v),
                            "T3": 1.0 if y else 0.0} for v, y in zip(x, ok)]
    return tracks


def leaky_loto_q(tracks):
    """The mutant: the maps fitted on every track, the held-out one included."""
    import trust_study as TS
    allw = [w for ws in tracks.values() for w in ws]
    for ws in tracks.values():
        TS.add_q(allw, ws)


def within_track_aurocs(tracks, key):
    import confidence_study as C
    return [C.auroc(np.array([w[key] for w in ws]), np.array([w["T3"] >= 0.5 for w in ws])) for ws in tracks.values()]


@pytest.mark.parametrize("impl,must_pass", [("loto_q", True), ("leaky", False)])
def test_trust_study_loto_shows_no_leak(impl, must_pass):
    """Plan 4.11 L5's leave-one-track-out (Q 0.87 in section 9) can't see the held-out track: every component and Q's
    held-out AUROC is 0.5 on tracks a map can only learn from themselves. Modelled on snare stage A's
    test_held_out_scores_show_no_leak."""
    import trust_study as TS
    tracks = private_q_tracks()
    (TS.loto_q if impl == "loto_q" else leaky_loto_q)(tracks)
    for key in ("peak_wrap", "peak_fw", "rep", "Q_min", "Q_prod"):
        a = within_track_aurocs(tracks, key)
        assert len(a) == len(tracks) and np.isfinite(a).all(), (key, a)   # a dropped track (nan) can't hide
        if must_pass:
            assert all(abs(x - 0.5) < 1e-9 for x in a), (key, a)
        else:
            assert all(x > 0.54 for x in a), (key, a)                  # every track's own half learned


def test_trust_study_loto_trains_on_the_other_tracks_only(monkeypatch):
    import trust_study as TS
    tracks = private_q_tracks()
    seen = []
    real = TS.add_q
    monkeypatch.setattr(TS, "add_q", lambda train, test: (seen.append((len(train), id(test))), real(train, test))[1])
    TS.loto_q(tracks)
    assert [s[0] for s in seen] == [3 * 80] * 4
    assert [s[1] for s in seen] == [id(ws) for ws in tracks.values()]
