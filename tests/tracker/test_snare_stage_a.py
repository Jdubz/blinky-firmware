"""Known-answer tests for snare_stage_a_study.py (SNARE_DETECTION_RESEARCH_2026_12.md stage A; plan R9: a
measurement made with an untested tool is not a result). Pure functions on synthetic data; the last test needs
the host harness (TRACKER_HARNESS=build/tracker_harness) and is skipped without it.
"""

import ast
import os
from pathlib import Path

import numpy as np
import pytest

import repetition as REP
import snare_stage_a_study as S
import synth

SRC = Path(S.__file__).read_text()


# --- synthetic frame dumps ---------------------------------------------------------------------------------

COLS = ["t", "pulse", "act", "superflux", "flux", "bassflux", "rawflux", "flat", "crest", "cent", "roll", "hfc"] + \
    [f"{k}{b}" for b in range(S.NB) for k in ("e", "f")] + ["highflux"]


def dump(n_frames: int, base: float = 0.01) -> np.ndarray:
    fr = np.zeros(n_frames, dtype=[(c, float) for c in COLS])
    fr["t"] = (np.arange(n_frames) + 1) / 62.5
    for b in range(S.NB):
        fr[f"e{b}"] = base
    return fr


def set_bands(fr, i, bands, value):
    for b in bands:
        fr[f"e{b}"][i] = value


def feat(fr, n):
    names, X = S.features(fr, np.atleast_1d(n))
    return dict(zip(names, X[0]))


# --- candidates ---------------------------------------------------------------------------------------------


def test_candidate_frames_take_the_first_frame_of_each_onset():
    assert list(S.candidate_frames([0, 1, 0, 0, 2, 3, 0, 1])) == [1, 4, 7]
    assert len(S.candidate_frames(np.zeros(10))) == 0


# --- features -----------------------------------------------------------------------------------------------


def test_noise_attack_is_the_db_rise_of_the_noise_bands():
    fr = dump(10)
    set_bands(fr, 5, S.NOISE_BANDS, 0.1)          # x10 in amplitude = +20 dB
    set_bands(fr, 6, S.NOISE_BANDS, 0.1)
    set_bands(fr, 7, S.NOISE_BANDS, 0.01)
    f = feat(fr, 5)
    assert f["noise_attack1"] == pytest.approx(20.0, abs=0.01)
    assert f["noise_attack2"] == pytest.approx(20.0, abs=0.01)
    assert f["body_rise1"] == pytest.approx(0.0, abs=1e-6)
    assert f["body_x_noise"] == pytest.approx(0.0, abs=1e-6)      # min of the two: no body, no co-occurrence
    assert f["decay2_noise"] == pytest.approx(-20.0, abs=0.01)
    assert f["attack1_b7"] == pytest.approx(20.0, abs=0.01) and f["attack1_b0"] == pytest.approx(0.0, abs=1e-6)


def test_attack2_reaches_the_peak_one_frame_later():
    fr = dump(10)
    set_bands(fr, 5, S.BODY_BANDS, 0.1)
    set_bands(fr, 6, S.BODY_BANDS, 1.0)            # the peak is in the next frame
    f = feat(fr, 5)
    assert f["body_rise1"] == pytest.approx(20.0, abs=0.01)
    assert f["body_rise2"] == pytest.approx(40.0, abs=0.01)


def test_body_and_noise_together():
    fr = dump(10)
    set_bands(fr, 5, S.NOISE_BANDS, 0.1)           # +20 dB
    set_bands(fr, 5, S.BODY_BANDS, 0.03162278)     # +10 dB
    assert feat(fr, 5)["body_x_noise"] == pytest.approx(10.0, abs=0.01)


def test_band_shares_use_band_totals():
    fr = dump(10, base=0.0)
    set_bands(fr, 5, [0], 1.0)                     # 2 bins x 1
    set_bands(fr, 5, [6], 1.0)                     # 8 bins x 1
    f = feat(fr, 5)
    assert f["low_share"] == pytest.approx(2 / 10, abs=1e-4)
    assert f["noise_share"] == pytest.approx(8 / 10, abs=1e-4)
    assert f["body_share"] == pytest.approx(0.0, abs=1e-6)


def test_spectral_percentile_known_answers():
    one_band = np.zeros((1, S.NB))
    one_band[0, 8] = 5.0                           # 2500-3500 Hz
    assert S.spectral_percentile(one_band, 0.5)[0] == pytest.approx(3000.0)
    assert S.spectral_percentile(one_band, 0.25)[0] == pytest.approx(2750.0)
    flat = (S.WIDTHS * 1.0)[None, :]               # the same energy in every bin, 62.5-8000 Hz
    mid = 62.5 + 0.5 * (8000 - 62.5)
    assert S.spectral_percentile(flat, 0.5)[0] == pytest.approx(mid, abs=1.0)


def test_features_need_context():
    with pytest.raises(ValueError):
        S.features(dump(10), np.array([1]))
    with pytest.raises(ValueError):
        S.features(dump(10), np.array([8]))


# --- normalisation ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_running_quantile_converges_at_any_scale(scale):
    rng = np.random.default_rng(1)
    rq = S.RunningQuantile(level=0.75)
    qs = [rq.update(s) for s in rng.random(3000) * scale]
    assert np.mean(qs[-1000:]) == pytest.approx(0.75 * scale, rel=0.06)


def test_normaliser_anchors_on_the_strong_candidates():
    """Anchors (strength >= its running 75th percentile) carry x = 10, the rest x = 0: z converges to 0 for anchors
    and to (0 - 10) / (1.25 x E|x - 10|) = -10 / (1.25 x 7.5) for the rest."""
    rng = np.random.default_rng(2)
    s = rng.random(4000)
    X = np.where(s >= 0.75, 10.0, 0.0)[:, None]
    Z, deg = S.normalise(X, s)
    late = slice(2000, None)
    zs, ss = Z[late, 0], s[late]
    assert np.median(zs[ss >= 0.85]) == pytest.approx(0.0, abs=0.15)
    assert np.median(zs[ss < 0.6]) == pytest.approx(-10 / (1.25 * 7.5), abs=0.15)
    assert deg[0] == 0


def test_normaliser_is_track_relative():
    """Scaling or shifting a feature for the whole track leaves its z unchanged."""
    rng = np.random.default_rng(3)
    s, x = rng.random(500), rng.normal(size=(500, 1))
    z1, _ = S.normalise(x, s)
    z2, _ = S.normalise(100 * x + 7, s)
    ok = ~np.isnan(z1)
    assert np.allclose(z1[ok], z2[ok], atol=1e-6)


def test_normaliser_is_causal_and_warms_up():
    rng = np.random.default_rng(4)
    s, x = rng.random(300), rng.normal(size=(300, 2))
    z1, _ = S.normalise(x, s)
    assert np.isnan(z1[: S.MIN_SEEN]).all() and not np.isnan(z1[S.MIN_SEEN:]).any()
    x2 = x.copy()
    x2[200:] += 50                                  # the future changes ...
    z2, _ = S.normalise(x2, s)
    assert np.array_equal(z1[:200], z2[:200], equal_nan=True)       # ... the past doesn't
    assert not np.array_equal(z1[200], z2[200])
    assert np.nanmax(np.abs(z2)) == S.Z_CLIP          # the +50 jump is clipped


def test_normaliser_counts_a_constant_feature():
    s = np.random.default_rng(5).random(50)
    Z, deg = S.normalise(np.ones((50, 1)), s)
    assert deg[0] == 50 - S.MIN_SEEN and np.all(Z[S.MIN_SEEN:] == 0.0)


# --- metrics ------------------------------------------------------------------------------------------------


def test_auroc_known_answers():
    y = np.array([0, 0, 1, 1], bool)
    assert S.auroc(np.array([1, 2, 3, 4.0]), y) == 1.0
    assert S.auroc(np.array([4, 3, 2, 1.0]), y) == 0.0
    assert S.auroc(np.ones(4), y) == 0.5
    assert S.auroc(np.array([1, 3, 2, 4.0]), y) == 0.75


def test_prf_is_one_to_one():
    r = S.prf(np.array([1.0]), np.array([0.99, 1.01]))
    assert (r["tp"], r["p"], r["r"]) == (1, 0.5, 1.0) and r["f"] == pytest.approx(2 / 3)
    r = S.prf(np.array([1.0, 2.0]), np.array([1.04, 2.06]))   # the second is outside +-50 ms
    assert r["tp"] == 1
    r = S.prf(np.array([1.0]), np.array([]))
    assert np.isnan(r["p"]) and r["r"] == 0.0 and r["f"] == 0.0


def test_coverage_counts_any_candidate_near():
    ref = np.array([1.0, 2.0, 3.0])
    assert S.coverage(ref, np.array([1.03])) == pytest.approx(1 / 3)
    assert S.coverage(ref, np.array([1.03, 1.97, 3.2])) == pytest.approx(2 / 3)   # not one-to-one, but +-50 ms
    assert list(S.near(np.array([0.5, 1.049, 1.051]), np.array([1.0]))) == [False, True, False]


def test_window_mask_respects_reviewed_ranges():
    t = np.array([5.0, 12.0, 30.0, 45.0, 70.0])
    assert list(S.window_mask(t, [[0, 40], [44, 100]], 10.0, 60.0)) == [False, True, True, True, False]


# --- logistic regression and leave one track out ------------------------------------------------------------


def test_logistic_separates_separable_data():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(400, 3))
    y = X[:, 1] - 0.5 * X[:, 2] > 0.2
    w = S.fit_logistic(X, y, lam=0.01)
    assert w[2] > 0 and w[3] < 0 and abs(w[1]) < 0.2 * w[2]
    assert ((S.predict(w, X) >= 0.5) == y).mean() >= 0.98
    with pytest.raises(ValueError):
        S.fit_logistic(X, y, lam=0.0)


def test_logistic_matches_the_closed_form_base_rate():
    """No informative feature: the bias alone gives the base rate."""
    X = np.zeros((100, 2))
    y = np.arange(100) < 20
    w = S.fit_logistic(X, y, lam=1.0)
    assert S.predict(w, X)[0] == pytest.approx(0.2, abs=1e-6)


def private_tracks(k=4, n=300, seed=7):
    """Track j's labels depend only on feature j (noise elsewhere): a model that never saw track j can't predict
    it; one that did can."""
    rng = np.random.default_rng(seed)
    out = []
    for j in range(k):
        Z = rng.normal(size=(n, k))
        y = Z[:, j] > 0.5
        t = np.arange(n) * 0.5
        out.append({"name": f"t{j}", "Z": Z, "y": y, "t": t, "snares": t[y]})
    return out


def fixed_chooser(train):
    return {"w": S.fit_logistic(np.vstack([t["Z"] for t in train]), np.concatenate([t["y"] for t in train]), 1.0),
            "lam": 1.0, "tau": 0.5}


def test_loto_never_sees_the_held_out_track():
    tracks = private_tracks()
    seen = []
    S.loto(tracks, lambda tr: (seen.append([t["name"] for t in tr]), fixed_chooser(tr))[1])
    assert [sorted(s) for s in seen] == [sorted(t["name"] for t in tracks if t["name"] != f"t{k}") for k in range(4)]


def leaky_loto(tracks, chooser):
    """A broken variant (the mutation): trains on every track, the held-out one included."""
    m = chooser(tracks)
    return [{"name": t["name"], "p": S.predict(m["w"], t["Z"]), "tau": m["tau"]} for t in tracks]


@pytest.mark.parametrize("impl,must_pass", [(S.loto, True), (leaky_loto, False)])
def test_held_out_scores_show_no_leak(impl, must_pass):
    """The check that a leak would fail: on private_tracks, a held-out AUROC near 0.5 means no leak."""
    tracks = private_tracks()
    aucs = [S.auroc(f["p"], t["y"]) for f, t in zip(impl(tracks, fixed_chooser), tracks)]
    assert (max(aucs) < 0.65) == must_pass, aucs


def test_choose_fits_inside_the_training_tracks_only(monkeypatch):
    tracks = private_tracks(k=3, n=120)
    sizes = []
    real = S.fit_logistic
    monkeypatch.setattr(S, "fit_logistic", lambda X, y, lam: (sizes.append(len(X)), real(X, y, lam))[1])
    m = S.choose(tracks, lambdas=(0.1, 1.0), taus=(0.3, 0.5))
    assert m["lam"] in (0.1, 1.0) and m["tau"] in (0.3, 0.5)
    assert sizes[:-1] == [240] * 6 and sizes[-1] == 360   # inner fits leave one of three out; the final fit has all


# --- the pattern --------------------------------------------------------------------------------------------


def test_occupancy_known_answers():
    step, origin = 0.125, 0.0                       # 120 BPM 16ths
    bar = 16 * step
    snares = np.array([b * bar + s * step for b in range(8) for s in (4, 12)])
    occ = S.occupancy(snares, origin, step, list(range(8)))
    assert occ[4] == 1.0 and occ[12] == 1.0 and occ.sum() == 2.0
    half = np.array([b * bar + 4 * step for b in range(0, 8, 2)] + [20 * bar + 5 * step])   # bar 20 not counted
    occ2 = S.occupancy(half, origin, step, list(range(8)))
    assert occ2[4] == 0.5 and occ2[5] == 0.0
    assert S.l1(occ, occ2) == pytest.approx(0.5 + 1.0)
    with pytest.raises(ValueError):
        S.occupancy(snares, origin, step, [])


def test_top_slot_match_is_circular_within_one():
    a = np.zeros(16)
    a[0] = 1
    for s, ok in ((15, True), (1, True), (2, False), (8, False)):
        b = np.zeros(16)
        b[s] = 1
        assert S.top_slot_match(a, b) == ok


# --- repetition ---------------------------------------------------------------------------------------------


def test_tol0_scores_a_one_bin_miss_as_a_miss():
    alpha, beta = np.zeros(8), np.zeros(8)
    alpha[2], beta[:] = 10, 10
    beta[2] = 0
    hits = np.zeros(8, bool)
    hits[3] = True                                  # one bin late
    r1, _, _ = REP.score(alpha, beta, hits, tol=1)
    r0, _, _ = REP.score(alpha, beta, hits, tol=0)
    assert r1 > 0.5 and r0 < 0
    with pytest.raises(ValueError):
        REP.score(alpha, beta, hits, tol=2)


def test_rep_forms_on_a_backbeat_and_on_random_times():
    beat, origin = 0.5, 0.0
    bar = 4 * beat
    backbeat = np.array([b * bar + s * beat for b in range(60) for s in (1, 3)])
    rf = S.rep_forms(backbeat, origin, beat, 0.0, 60 * bar)
    for k in ("s3_inf", "table_inf"):
        assert rf[k]["mean"] > 0.75 and rf[k]["cycles"] > 10, (k, rf[k])   # the Beta prior keeps p below 1
    for k in ("s3_8", "table_8"):   # 8 s of memory holds only a few cycles of counts: lower, still well above 0
        assert rf[k]["mean"] > 0.4, (k, rf[k])
    rng = np.random.default_rng(8)
    rnd = np.sort(rng.random(120) * 60 * bar)
    rr = S.rep_forms(rnd, origin, beat, 0.0, 60 * bar)
    assert rr["s3_inf"]["mean"] < 0.2 and rr["table_inf"]["mean"] < 0.2, rr


# --- the high-band baseline ---------------------------------------------------------------------------------


def test_high_events_need_presence():
    fr = dump(400)
    for i in range(50, 400, 30):
        fr["highflux"][i] = 1.0
    assert len(S.high_events(fr)) == 0              # no un-biased SuperFlux onset: no music, no events
    fr["superflux"][40] = 100.0
    ev = S.high_events(fr)
    assert len(ev) and ev.min() >= fr["t"][40] and ev.max() <= fr["t"][40] + 2.0


# --- R3: the study runs the harness with the pattern bias off -----------------------------------------------


def harness_calls_ok(src: str) -> bool:
    """Every run_harness call in the source passes harness_extra(...) as its extra options, and harness_extra
    switches the bias off."""
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", None)) == "run_harness"]
    if not calls:
        return False
    for c in calls:
        extra = c.args[6] if len(c.args) > 6 else next((k.value for k in c.keywords if k.arg == "extra"), None)
        if not (isinstance(extra, ast.Call) and getattr(extra.func, "id", None) == "harness_extra"):
            return False
    return True


def test_study_runs_the_harness_with_the_bias_off():
    assert "--onset-pattern-bias=0" in S.harness_extra(Path("x.csv"))
    assert "--onset-pattern-bias=0" in S.harness_extra(Path("x.csv"), exact=True)
    assert "--frame-features-exact=1" in S.harness_extra(Path("x.csv"), exact=True)
    assert "--frame-features-exact=1" not in S.harness_extra(Path("x.csv"))   # stages A and B: the rounded dump
    assert harness_calls_ok(SRC)


@pytest.mark.parametrize("mutant", [
    'run_harness(exe, pcm, tmpd / f"{tag}.csv", fps, 0.25, 1, harness_extra(ff, exact))',
])
def test_r3_check_fails_on_a_run_without_harness_extra(mutant):
    assert mutant in SRC
    assert not harness_calls_ok(SRC.replace(mutant, 'run_harness(exe, pcm, tmpd / f"{tag}.csv", fps, 0.25, 1, '
                                                     '[f"--frame-features={ff}"])'))


# --- L2: the harness on synthetic snares --------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_synthetic_breakbeat_snares_are_covered_and_sound_like_snares(tmp_path):
    tr = synth.Track(40, seed=0)
    tr.bars(synth.BREAKBEAT, 128, 0.0, 21)
    pcm = tmp_path / "bb.pcm"
    tr.render().tofile(pcm)
    fr = S.harness_frames(EXE, pcm, tmp_path, "bb", 60.0)
    n, names, X, Z, _ = S.track_candidates(fr)
    t = fr["t"].astype(float)[n]
    snares, kicks = np.asarray(tr.truth.snares), np.asarray(tr.truth.kicks)
    near = [c - snares[np.argmin(abs(snares - c))] for c in t]
    lag = float(np.median([x for x in near if abs(x) < 0.1]))
    t = t - lag
    w = t >= S.WARMUP_S
    sn = snares[snares >= S.WARMUP_S]
    assert S.coverage(sn, t[w]) >= 0.9
    is_s, is_k = S.near(t[w], sn), S.near(t[w], kicks) & ~S.near(t[w], sn)
    j = names.index("noise_share")
    sel = is_s | is_k
    assert S.auroc(X[w][sel, j], is_s[sel]) >= 0.8
    assert S.auroc(Z[w][sel, j], is_s[sel]) >= 0.8


# --- the lag --------------------------------------------------------------------------------------------------


def test_nearest_offset_is_signed():
    assert list(S.nearest_offset(np.array([0.9, 1.04, 1.6]), np.array([1.0, 2.0]))) == pytest.approx([-0.1, 0.04, -0.4])


def test_refine_lag_recentres_an_off_centre_start():
    """The trance-goa-mantra case: the search's lag is 34 ms off, every match still inside +-50 ms."""
    rng = np.random.default_rng(9)
    hits = np.sort(rng.random(200) * 100)
    cand = np.sort(np.concatenate([hits + 0.014 + rng.normal(0, 0.003, 200), rng.random(300) * 100]))
    assert S.refine_lag(cand, hits, -0.020) == pytest.approx(0.014, abs=0.002)
    assert S.refine_lag(cand, hits, 0.014) == pytest.approx(0.014, abs=0.002)
    with pytest.raises(ValueError):
        S.refine_lag(np.array([50.0]), np.array([1.0]), 0.0)


def test_choose_raw_scales_each_inner_split_on_its_own_training_tracks(monkeypatch):
    """Every fit choose_raw makes standardises its own rows only: each inner split's the rest's (the held-out track's
    statistics never reach the scaler of the model that scores it), the final fit all of train's."""
    tracks = private_tracks(k=3, n=50)
    tracks[2]["Z"] = tracks[2]["Z"] * 100.0 + 1000.0          # the third track's features far off the others'
    seen = []
    real = S.fit_standardised
    monkeypatch.setattr(S, "fit_standardised", lambda X, y, lam: (seen.append(np.asarray(X).copy()), real(X, y, lam))[1])
    S.choose_raw(tracks, lambdas=(1.0,), taus=(0.5,))
    rest = [np.vstack([t["Z"] for k, t in enumerate(tracks) if k != j]) for j in range(3)]
    assert len(seen) == 4
    for X, want in zip(seen[:3], rest):
        assert np.array_equal(X, want)
    assert np.array_equal(seen[3], np.vstack([t["Z"] for t in tracks]))
    assert seen[0].max() > 500 and seen[1].max() > 500 and seen[2].max() < 500   # split 3's scaler never saw track 3


def test_fit_standardised_predicts_as_the_standardised_fit():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3)) * np.array([100.0, 0.01, 5.0]) + np.array([3.0, -2.0, 50.0])
    y = X[:, 0] > 3.0
    mu, sd = X.mean(0), X.std(0)
    w0 = S.fit_logistic((X - mu) / sd, y, 1.0)
    assert np.allclose(S.predict(S.fit_standardised(X, y, 1.0), X), S.predict(w0, (X - mu) / sd))


def test_choose_raw_maps_weights_back_to_the_raw_scale():
    """Standardising inside the fold and mapping back gives the same predictions on raw features."""
    tracks = private_tracks(k=3, n=150)
    scaled = [{**t, "Z": t["Z"] * np.array([100.0, 0.01, 5.0]) + np.array([3.0, -2.0, 50.0])} for t in tracks]
    m = S.choose_raw(scaled[:2])
    m0 = S.choose(tracks[:2])
    assert m["tau"] == m0["tau"]
    assert S.predict(m["w"], scaled[2]["Z"]) == pytest.approx(S.predict(m0["w"], tracks[2]["Z"]), abs=0.05)
