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
    monkeypatch.setattr(TS, "add_q", lambda train, test, target="T3": (seen.append((len(train), id(test))),
                                                                         real(train, test, target))[1])
    TS.loto_q(tracks)
    assert [s[0] for s in seen] == [3 * 80] * 4
    assert [s[1] for s in seen] == [id(ws) for ws in tracks.values()]


# --- the refit judged by the pattern lock (plan 4.11, pre-registered 2026-12-09) -------------------------------------


def test_compiled_maps_are_the_headers_and_monotone():
    """The comparison is always against what the chip compiles: 16 knots per array, read from RhythmSignals.h, x
    rising and y non-decreasing (the firmware lookup's assumptions), and the lookup at each knot gives its y."""
    import trust_study as TS
    maps = TS.compiled_maps()
    src = TS.HEADER.read_text()
    for name, (xs, ys) in maps.items():
        assert len(xs) == len(ys) == 16
        assert all(b > a for a, b in zip(xs, xs[1:])) and all(b >= a for a, b in zip(ys, ys[1:]))
        assert all(T.lut(xs, ys, x) == y for x, y in zip(xs, ys))
        assert f"{xs[0]}f" in src and f"{xs[-1]}f" in src, name   # read from the source, not a copy


def test_compiled_maps_fail_on_a_missing_or_short_array(tmp_path):
    import trust_study as TS
    good = TS.HEADER.read_text()
    bad = tmp_path / "h.h"
    bad.write_text(good.replace("PEAK_Y[TRUST_KNOTS]", "PEAK_Z[TRUST_KNOTS]"))
    with pytest.raises(ValueError):
        TS.compiled_maps(bad)
    bad.write_text(good.replace("0.5191f, ", ""))
    with pytest.raises(ValueError):
        TS.compiled_maps(bad)


def test_lock_ok_reads_the_windows_pl():
    import trust_study as TS
    assert TS.lock_ok({"PL_f": 0.2}) == 1.0 and TS.lock_ok({"PL_f": 0.0}) == 0.0 and TS.lock_ok({"PL_f": -0.1}) == 0.0
    assert math.isnan(TS.lock_ok({"PL_f": float("nan")})) and math.isnan(TS.lock_ok({}))
    assert TS.lock_ok({"PL_f": -1.0, "PL_u": 0.3}, "u") == 1.0


def _cycles_on(anchor_bins, bars=40, bar=2.0, nb=16, shift_bins=0):
    """Tracker cycles of one bar each (harness clock = label clock: lag 0), each holding a pattern with peaks at
    `anchor_bins` moved by shift_bins."""
    import confidence_study as C
    pat = np.zeros(nb)
    pat[[(b + shift_bins) % nb for b in anchor_bins]] = 1.0
    fps = C.FPS_SPECTRAL
    return [C.TrackerCycle(int(round((4.0 + i * bar) * fps)), 0.0, bar * fps, pat.copy()) for i in range(bars)]


def test_fold_lock_per_window_known_answers():
    """The fold's per-window PL: a fold on the anchors keeps its lock (PL_w > 0) in every scored window; one an 8th
    off (2 of 16 bins) misses every anchor and sits at or under chance (PL_w <= 0); an empty pattern abstains, F = F0
    = 0, so PL_w = 0: lost, never below."""
    import confidence_study as C
    import trust_study as TS
    bins = [0, 4, 8, 12]
    anchors = np.array([4.0 + i * 2.0 + b / 16 * 2.0 for i in range(40) for b in bins])
    starts = C.span_window_starts(80.0)
    good = TS.fold_lock(_cycles_on(bins), 0.0, anchors, [], starts, 84.0, 0.125)
    off = TS.fold_lock(_cycles_on(bins, shift_bins=2), 0.0, anchors, [], starts, 84.0, 0.125)
    nul = TS.fold_lock([c._replace(pattern=np.zeros(16)) for c in _cycles_on(bins)], 0.0, anchors, [], starts, 84.0,
                       0.125)
    sc = np.isfinite(good["f"])
    assert sc.sum() > 30
    assert (good["f"][sc] > 0.4).all() and (good["u"][sc] > 0.4).all()
    assert (off["f"][sc] <= 0).all()
    assert np.allclose(nul["f"][sc], 0.0)


def _pl_tracks(n_tracks=8, n=40, refit_good=True):
    """Windows where Q_min ranks the lock perfectly and the compiled Q is flat (AUROC 0.5); Q_min_pl the reverse when
    refit_good is False (the mutant: a refit that ranks the lock backwards)."""
    tracks = {}
    for j in range(n_tracks):
        ok = (np.arange(n) % 2) == 0
        x = np.where(ok, 0.8, 0.2) + 0.001 * np.arange(n)
        tracks[f"t{j}"] = [{"PL_f": 0.2 if o else -0.1, "PL_u": 0.2 if o else -0.1, "T3": 0.6 if o else 0.1,
                            "Q_compiled": 0.5, "Q_min": float(v), "Q_min_pl": float(v if refit_good else 1 - v)}
                           for o, v in zip(ok, x)]
    return tracks


def test_refit_rows_read_a_consistent_gain_and_loss():
    import trust_study as TS
    good = TS.refit_rows(_pl_tracks())
    assert good["refit_T3"]["f"]["mean"] == pytest.approx(0.5) and good["refit_T3"]["reading"] == "gain"
    assert good["refit_PL"]["reading"] == "gain"
    bad = TS.refit_rows(_pl_tracks(refit_good=False))
    assert bad["refit_PL"]["f"]["mean"] == pytest.approx(-0.5) and bad["refit_PL"]["reading"] == "loss"
    assert bad["refit_T3"]["reading"] == "gain"


def test_refit_rows_need_both_readings():
    """A refit that ranks PL_f's lock but not PL_u's (here PL_u says every window kept its lock, so no AUROC) is not
    a gain: plan 4.26's rule, both readings must decide."""
    import trust_study as TS
    tr = _pl_tracks()
    for ws in tr.values():
        for w in ws:
            w["PL_u"] = 0.3
    rows = TS.refit_rows(tr)
    assert rows["refit_T3"]["f"]["reading"] == "gain" and rows["refit_T3"]["reading"] != "gain"


def test_track_auroc_is_within_track_not_pooled():
    """The mutant a pooled AUROC would be: two tracks whose Q levels differ by track but rank nothing within either
    give 0.5 per track, though pooled they separate perfectly."""
    import trust_study as TS
    tr = {"a": [{"PL_f": 0.2 if i % 2 else -0.2, "Q_compiled": 0.9} for i in range(20)],
          "b": [{"PL_f": 0.2 if i % 2 else -0.2, "Q_compiled": 0.1} for i in range(20)]}
    assert [TS.track_auroc(ws, "Q_compiled", "f") for ws in tr.values()] == [0.5, 0.5]
    tr2 = {"a": [{"PL_f": 0.2, "Q_compiled": 0.9}] * 10, "b": [{"PL_f": -0.2, "Q_compiled": 0.1}] * 10}
    assert math.isnan(TS.track_auroc(tr2["a"], "Q_compiled", "f"))
    assert TS.pl_eval(tr2, ["Q_compiled"])[0]["auroc"] == 1.0


@pytest.mark.parametrize("impl,must_pass", [("loto", True), ("leaky", False)])
def test_trust_study_pl_target_loto_shows_no_leak(impl, must_pass):
    """The PL-target refit's leave-one-track-out, as the T3 one's leak test: the label is the lock (PL_f > 0)."""
    import trust_study as TS
    tracks = private_q_tracks()
    for ws in tracks.values():
        for w in ws:
            w["PL_f"] = 0.1 if w["T3"] >= 0.5 else -0.1
    if impl == "loto":
        TS.loto_q(tracks, "PL")
    else:
        allw = [w for ws in tracks.values() for w in ws]
        for ws in tracks.values():
            TS.add_q(allw, ws, "PL")
    for key in ("peak_wrap_pl", "rep_pl", "Q_min_pl"):
        a = [TS.track_auroc(ws, key, "f") for ws in tracks.values()]
        assert np.isfinite(a).all(), (key, a)
        if must_pass:
            assert all(abs(x - 0.5) < 1e-9 for x in a), (key, a)
        else:
            assert all(x > 0.54 for x in a), (key, a)


def test_add_compiled_applies_the_firmware_lookup_and_min():
    import trust_study as TS
    maps = {"peak_wrap": ([0.0, 0.5], [0.1, 0.9]), "rep": ([0.0, 0.5], [0.2, 0.6])}
    tr = {"t": [{"peakiness": 0.6, "rep_pred": 0.6}, {"peakiness": 0.1, "rep_pred": float("nan")},
                {"peakiness": float("nan"), "rep_pred": float("nan")}]}
    TS.add_compiled(tr, maps)
    assert tr["t"][0]["Q_compiled"] == pytest.approx(0.6) and tr["t"][1]["Q_compiled"] == pytest.approx(0.1)
    assert math.isnan(tr["t"][2]["Q_compiled"])
