"""Known-answer tests for snare_stage_b_study.py (SNARE_DETECTION_RESEARCH_2026_12.md stage B; plan R9: a
measurement made with an untested tool is not a result). Pure functions on synthetic data, the R3 checks with their
mutations, and one L2 test on the snare-role kit that needs the host harness (TRACKER_HARNESS=build/tracker_harness)
and the committed weights (snare_stage_b_weights.json, written by the study's CI run).
"""

import ast
import inspect
import math
import os
from pathlib import Path

import numpy as np
import pytest

import snare_stage_a_study as S
import snare_stage_b_study as B
import synth
from test_snare_stage_a import dump, private_tracks, set_bands

SRC = Path(B.__file__).read_text()


def featb(fr, n):
    names, X = B.features_b(fr, np.atleast_1d(n))
    return dict(zip(names, X[0]))


# --- features ------------------------------------------------------------------------------------------------------


def test_features_b_extends_stage_a_in_order():
    fr = dump(20)
    na, Xa = S.features(fr, np.array([5, 9]))
    nb, Xb = B.features_b(fr, np.array([5, 9]))
    assert nb[: len(na)] == na and tuple(nb[len(na):]) == B.NEW_FEATURES
    assert np.array_equal(Xb[:, : len(na)], Xa)


def test_hat_band_features():
    fr = dump(20, base=0.0)
    set_bands(fr, 10, S.NOISE_BANDS, 0.01)
    set_bands(fr, 10, [B.TOP_BAND], 0.1)
    f = featb(fr, 10)
    noise_t = 0.01 * S.WIDTHS[S.NOISE_BANDS].sum()
    top_t = 0.1 * S.WIDTHS[B.TOP_BAND]
    assert f["top_share"] == pytest.approx(top_t / (noise_t + top_t), abs=1e-4)
    assert f["noise_vs_top_db"] == pytest.approx(20 * math.log10((noise_t + S.EPS) / (top_t + S.EPS)), abs=1e-6)


def test_flatness_is_one_for_flat_and_low_for_peaked():
    fr = dump(20, base=0.02)
    f = featb(fr, 10)
    assert f["band_flatness"] == pytest.approx(1.0, abs=1e-6)
    assert f["noise_flatness"] == pytest.approx(1.0, abs=1e-6)
    set_bands(fr, 10, [7], 2.0)
    f = featb(fr, 10)
    assert f["noise_flatness"] < 0.5 and f["band_flatness"] < 0.5


def test_spread_and_p75():
    fr = dump(20, base=0.0)
    set_bands(fr, 10, [8], 1.0)                 # all energy in 2500-3500 Hz
    f = featb(fr, 10)
    assert f["spread_hz"] == pytest.approx(0.0, abs=0.01)
    assert f["p75_hz"] == pytest.approx(3250.0)
    set_bands(fr, 10, [2], 1.0 * S.WIDTHS[8] / S.WIDTHS[2])   # the same total at band 2's centre
    f = featb(fr, 10)
    c2, c8 = B.BAND_HZ[2], B.BAND_HZ[8]
    assert f["spread_hz"] == pytest.approx((c8 - c2) / 2, rel=1e-4)


def test_decays_and_noise_flux():
    fr = dump(20)
    set_bands(fr, 10, S.NOISE_BANDS, 0.1)
    set_bands(fr, 11, S.NOISE_BANDS, 0.01)      # -20 dB a frame later
    fr["e10"][10], fr["e10"][12] = 0.1, 0.001   # top band: -40 dB two frames later
    for b in S.NOISE_BANDS:
        fr[f"f{b}"][10] = 0.25
    fr["rawflux"][10] = 3.5
    f = featb(fr, 10)
    assert f["decay1_noise"] == pytest.approx(-20.0, abs=0.01)
    assert f["decay2_top"] == pytest.approx(-40.0, abs=0.01)
    assert f["noise_flux"] == pytest.approx(1.0)
    assert f["rawflux"] == 3.5


def test_prominence_is_against_the_second_before_and_causal():
    fr = dump(200, base=0.01)
    set_bands(fr, 100, range(S.NB), 0.1)        # x10 every band: +20 dB over the mean of the frames before
    f = featb(fr, 100)
    assert f["prominence_db"] == pytest.approx(20.0, abs=0.01)
    assert f["noise_prominence_db"] == pytest.approx(20.0, abs=0.01)
    fr2 = fr.copy()
    set_bands(fr2, 150, range(S.NB), 5.0)       # the future changes, the feature doesn't
    assert featb(fr2, 100)["prominence_db"] == f["prominence_db"]
    set_bands(fr2, 100 - B.PROM_FRAMES - 1, range(S.NB), 5.0)   # outside the second before: no effect
    assert featb(fr2, 100)["prominence_db"] == pytest.approx(f["prominence_db"])
    set_bands(fr2, 99, range(S.NB), 5.0)                         # inside it: lowers the prominence
    assert featb(fr2, 100)["prominence_db"] < f["prominence_db"] - 3


def test_prior_mean_at_the_track_start():
    x = np.arange(10, dtype=float)
    assert list(B._prior_mean(x, np.array([0, 1, 3]), k=2)) == [0.0, 0.0, 1.5]


# --- R3: timbre only --------------------------------------------------------------------------------------------------


def test_features_are_timbre_only_and_a_position_feature_is_refused():
    names, _ = B.features_b(dump(20), np.array([5]))
    B.assert_timbre_only(names)
    for bad in ("slot16", "beat_phase", "occupancy_at_slot", "bar_pos", "pattern_strength"):
        with pytest.raises(ValueError):
            B.assert_timbre_only(names + [bad])


def test_a_feature_function_that_adds_position_is_refused(monkeypatch):
    """Mutation: a features() that appends a slot column fails inside features_b."""
    real = S.features

    def with_slot(fr, n):
        names, X = real(fr, n)
        return names + ["slot16"], np.hstack([X, np.zeros((len(X), 1))])
    monkeypatch.setattr(S, "features", with_slot)
    with pytest.raises(ValueError):
        B.features_b(dump(20), np.array([5]))


def test_a_rule_reading_anything_but_its_scores_is_refused():
    p = np.full(40, 0.4)
    B.trajectories("otsu", p, {"tau": 0.3, "pi": 0.2})
    with pytest.raises(ValueError):
        B.trajectories("otsu", p, {"tau": 0.3, "pi": 0.2, "origin": 1.0})


def test_rules_take_only_scores_and_the_fold_context():
    for name, fn in B.RULES.items():
        assert list(inspect.signature(fn).parameters) == ["s", "ctx"], name


# The score path: everything between the candidates' features and the snare events. None of it may touch the grid,
# the occupancy, the repetition or the labels' context.
SCORE_PATH = ["features_b", "variant_matrix", "logit", "running_quantile_thr", "median_mad_thr", "_otsu", "_kittler",
              "histogram_thr", "prior_shift", "_rule_global", "_rule_quantile", "_rule_median_mad", "_rule_hist",
              "_rule_prior_em", "trajectories", "decide", "pick_hyper", "choose_b", "loto_b", "apply_rules",
              "model_tracks", "final_model", "fixed_chooser", "score_with"]
PATTERN_NAMES = {"slot_bar", "occupancy", "track_grid", "occ_human", "_ctx", "origin", "grid", "pattern", "rep_forms",
                 "top_slot_match", "bars"}


def score_path_ok(src: str) -> bool:
    tree = ast.parse(src)
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in SCORE_PATH:
        if name not in fns:
            return False
        for node in ast.walk(fns[name]):
            ident = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else \
                node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
            if ident in PATTERN_NAMES:
                return False
    return True


def test_the_score_path_never_reads_the_pattern():
    assert score_path_ok(SRC)


@pytest.mark.parametrize("old,new", [
    ('    p = S.predict(model["w"], track["Z"])\n',
     '    p = S.predict(model["w"], track["Z"]) * (1 + 0 * track["_ctx"]["origin"])\n'),
    ('    s = logit(p)\n    g = float(logit(ctx["tau"]))\n',
     '    s = logit(p) + S.occupancy(p, 0.0, 0.125, [0]).sum()\n    g = float(logit(ctx["tau"]))\n'),
])
def test_the_pattern_check_fails_on_a_score_that_reads_the_pattern(old, new):
    assert old in SRC
    assert not score_path_ok(SRC.replace(old, new))


def harness_calls(src: str) -> set[str]:
    """Names of the calls in the source that run the harness, directly or through stage A."""
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in ("run_harness", "harness_frames", "study_track", "subprocess", "run", "Popen"):
                out.add(name if not isinstance(f, ast.Attribute) else f"{getattr(f.value, 'id', '?')}.{name}")
    return out


def test_every_harness_run_goes_through_stage_a_with_the_bias_off():
    """R3: stage B never runs the harness itself; stage A's harness_frames (held to harness_extra, the bias off, by
    test_snare_stage_a.py) and study_track are the only ways in."""
    assert harness_calls(SRC) == {"S.harness_frames", "S.study_track"}
    assert "--onset-pattern-bias=0" in S.harness_extra(Path("x.csv"))


def test_the_harness_check_fails_on_a_direct_run_with_the_bias_on():
    """Mutation: a run with the picker's pattern bias left on (the biased picks) is caught."""
    old = '    fr = S.harness_frames(exe, pcm, tmp, f"kit{int(-level)}", fps, exact)\n'
    assert old in SRC
    bad = SRC.replace(old, '    fr = run_harness(exe, pcm, tmp / "k.csv", fps, 0.25, 1, ["--onset-pattern-bias=0.3"])\n')
    assert harness_calls(bad) != {"S.harness_frames", "S.study_track"}


# --- decision rules ---------------------------------------------------------------------------------------------------


def test_logit_is_clipped():
    assert B.logit(np.array([0.5]))[0] == 0.0
    assert B.logit(np.array([0.0, 1.0])).tolist() == [-B.LOGIT_CLIP, B.LOGIT_CLIP]


def test_running_quantile_thr_is_stage_as_quantile_before_each_sample():
    rng = np.random.default_rng(1)
    s = rng.normal(size=200)
    rq = S.RunningQuantile(level=0.7)
    assert np.array_equal(B.running_quantile_thr(s, 0.7), [rq.update(float(x)) for x in s])


def test_median_mad_on_a_constant_and_a_step():
    med, dev = B.median_mad_thr(np.full(50, 2.0))
    assert np.allclose(med, 2.0) and np.allclose(dev, 0.0)
    rng = np.random.default_rng(2)
    s = rng.normal(0, 1, 3000)
    med, dev = B.median_mad_thr(s)
    assert np.mean(med[-1000:]) == pytest.approx(0.0, abs=0.1)
    assert np.mean(dev[-1000:]) == pytest.approx(math.sqrt(2 / math.pi), abs=0.1)   # E|x| of a unit normal


def between_var(h, cen, k):
    w0, w1 = h[: k + 1].sum(), h[k + 1:].sum()
    if w0 == 0 or w1 == 0:
        return None
    m0, m1 = (h[: k + 1] * cen[: k + 1]).sum() / w0, (h[k + 1:] * cen[k + 1:]).sum() / w1
    return w0 * w1 * (m0 - m1) ** 2


def test_otsu_matches_a_brute_force_search():
    """The chosen split has the largest between-class variance (splits next to an empty bin tie exactly)."""
    rng = np.random.default_rng(3)
    cen = np.arange(16.0)
    for _ in range(20):
        h = rng.random(16) * (rng.random(16) > 0.4)
        best = max(v for k in range(15) if (v := between_var(h, cen, k)) is not None)
        assert between_var(h, cen, B._otsu(h, cen)) == pytest.approx(best, rel=1e-9)
    assert B._otsu(np.eye(16)[3], cen) is None


@pytest.mark.parametrize("method", ["otsu", "ki"])
def test_histogram_split_lands_between_two_clusters(method):
    rng = np.random.default_rng(4)
    s = np.where(rng.random(600) < 0.3, rng.normal(3, 0.5, 600), rng.normal(-3, 0.5, 600))
    thr = B.histogram_thr(s, 1 / 64, method)
    assert np.isnan(thr[0])                          # empty histogram: undefined
    late = thr[300:]
    assert np.all((late > -2) & (late < 2)), (late.min(), late.max())


def test_ki_handles_unequal_spreads_better_than_otsu():
    """The minimum-error split sits nearer the narrow class's edge when the classes' spreads differ (its reason to
    exist, Kittler & Illingworth 1986): a wide negative class, a narrow positive one."""
    rng = np.random.default_rng(5)
    s = np.where(rng.random(3000) < 0.2, rng.normal(4, 0.3, 3000), rng.normal(-2, 2.0, 3000))
    o = np.nanmean(B.histogram_thr(s, 1 / 256, "otsu")[1500:])
    k = np.nanmean(B.histogram_thr(s, 1 / 256, "ki")[1500:])
    assert k > o


def test_histogram_split_is_causal():
    rng = np.random.default_rng(6)
    s = rng.normal(size=300)
    s2 = s.copy()
    s2[200:] += 5
    a, b = B.histogram_thr(s, 1 / 32), B.histogram_thr(s2, 1 / 32)
    assert np.array_equal(a[:201], b[:201], equal_nan=True) and not np.array_equal(a[201:], b[201:])


def test_prior_em_recovers_a_shifted_prior():
    """Saerens et al. 2002's known answer: a score calibrated at the training prior 0.3, applied to a track whose
    prior is 0.1 (same class-conditional distributions), re-estimates the prior near 0.1."""
    rng = np.random.default_rng(7)
    pi_tr, pi_te = 0.3, 0.1
    y = rng.random(6000) < pi_te
    x = np.where(y, rng.normal(1, 1, 6000), rng.normal(-1, 1, 6000))
    s = math.log(pi_tr / (1 - pi_tr)) + 2 * x        # the exact posterior logit at prior pi_tr
    shift = B.prior_shift(s, pi_tr, 1 / 256)
    pi_hat = 1 / (1 + math.exp(-(np.mean(shift[-2000:]) + math.log(pi_tr / (1 - pi_tr)))))
    assert pi_hat == pytest.approx(pi_te, abs=0.03)
    assert B.prior_shift(s, pi_tr, 1 / 256)[0] == 0.0


def test_trajectories_use_the_global_threshold_while_warming_up():
    rng = np.random.default_rng(8)
    p = rng.random(100)
    g = float(B.logit(0.3))
    for rule in B.RULES:
        for thr in B.trajectories(rule, p, {"tau": 0.3, "pi": 0.25}).values():
            assert np.all(thr[: B.WARM] == g) and not np.isnan(thr).any(), rule
    (glob,) = B.trajectories("global", p, {"tau": 0.3, "pi": 0.25}).values()
    assert np.array_equal(B.decide(p, glob), p >= 0.3)


def test_fast_f_is_the_matched_f():
    dec = np.array([1, 1, 0, 1, 0], bool)
    y = np.array([1, 0, 1, 1, 0], bool)
    assert B.fast_f(dec, y, 4) == pytest.approx(2 * 2 / (4 + 3))
    assert math.isnan(B.fast_f(np.zeros(3, bool), np.zeros(3, bool), 0))


def test_pick_hyper_prefers_the_hyper_that_wins_on_training_tracks():
    """Snares are the top 20% of scores on every track, at different score levels: the running quantile at 0.8
    picks them where no single threshold can."""
    tracks, probs = [], []
    rng = np.random.default_rng(9)
    for off in (-2.0, 0.0, 2.0):
        s = rng.normal(off, 1, 400)
        y = s > np.quantile(s, 0.8)
        tracks.append({"y": y, "snares": np.arange(y.sum())})
        probs.append(S.sigmoid(s))
    assert B.pick_hyper("quantile", tracks, probs, {"tau": 0.5, "pi": 0.2}) == (0.8,)


# --- the score ---------------------------------------------------------------------------------------------------------


def test_choose_b_reproduces_stage_a_on_normalised_features():
    tracks = private_tracks(k=3, n=120)
    m0 = S.choose(tracks)
    m = B.choose_b(tracks, std=False, rules=("global",))
    assert (m["lam"], m["tau"]) == (m0["lam"], m0["tau"])
    assert np.allclose(m["w"], m0["w"])
    assert m["hyper"] == {"global": ()}


def test_choose_b_reproduces_stage_a_on_raw_features():
    tracks = private_tracks(k=3, n=120)
    scaled = [{**t, "Z": t["Z"] * np.array([100.0, 0.01, 5.0]) + np.array([3.0, -2.0, 50.0])} for t in tracks]
    m0 = S.choose_raw(scaled)
    m = B.choose_b(scaled, std=True, rules=("global",))
    assert (m["lam"], m["tau"]) == (m0["lam"], m0["tau"])
    assert np.allclose(S.predict(m["w"], scaled[0]["Z"]), S.predict(m0["w"], scaled[0]["Z"]))


def test_loto_b_never_sees_the_held_out_track():
    tracks = private_tracks(k=4, n=60)
    seen = []
    B.loto_b(tracks, False, lambda tr, std: seen.append(sorted(t["name"] for t in tr)))
    assert seen == [sorted(t["name"] for t in tracks if t["name"] != f"t{k}") for k in range(4)]


def leaky_matched_job(job):
    """A broken variant of the study's _matched_job (the mutation): one model chosen on every track, the held-out one
    included, and applied to each."""
    tracks, std = job
    m = B.choose_b(tracks, std)
    return [m] * len(tracks), [B.apply_rules(m, t) for t in tracks]


@pytest.mark.parametrize("std", [False, True])
@pytest.mark.parametrize("impl,must_pass", [(B._matched_job, True), (leaky_matched_job, False)])
def test_held_out_scores_show_no_leak(impl, must_pass, std):
    """Stage A's leak test for stage B's path (_matched_job: the outer folds, the inner choice of the L2 weight, the
    threshold and every rule's hyper-parameters, then the rules on the held-out track): on private_tracks, where
    track j's labels depend only on feature j, a held-out AUROC near 0.5 means no leak. The leaky variant, trained on
    the held-out track too, ranks it well and fails. The from-50 path (evaluate) applies these same -50 dB folds."""
    tracks = private_tracks(k=3, n=120)
    _, applied = impl((tracks, std))
    aucs = [a["auroc"] for a in applied]
    assert (max(aucs) < 0.65) == must_pass, aucs


def test_apply_rules_global_is_stage_as_threshold():
    tracks = private_tracks(k=3, n=200)
    m = B.choose_b(tracks[:2], std=False, rules=("global", "otsu"))
    out = B.apply_rules(m, tracks[2], ("global", "otsu"))
    p = S.predict(m["w"], tracks[2]["Z"])
    assert out["global"]["f"] == S.prf(tracks[2]["snares"], tracks[2]["t"][p >= m["tau"]])["f"]
    assert out["oracle_f"] >= out["global"]["f"] and 0.0 <= out["otsu"]["f"] <= 1.0


def full_stream_track(seed=5):
    """A track whose candidates run from 0 s, scored only after 10 s (in_w): before it, 80 candidates the model scores
    high, which an adaptive rule running over the whole stream has seen by the window and a cropped one hasn't."""
    rng = np.random.default_rng(seed)
    n0, n1 = 80, 200
    Zf = np.vstack([rng.normal(2.0, 0.3, (n0, 1)), rng.normal(0.0, 1.0, (n1, 1))])
    tf = np.concatenate([np.linspace(0.0, 9.9, n0), 10.0 + np.arange(n1) * 0.25])
    in_w = tf >= 10.0
    y = Zf[in_w, 0] > 1.0
    return {"name": "full", "Z": Zf[in_w], "y": y, "t": tf[in_w], "snares": tf[in_w][y],
            "Z_full": Zf, "t_full": tf, "in_w": in_w}


def test_rules_run_over_the_whole_candidate_stream():
    """apply_rules runs a rule over every candidate (warm-up and unreviewed stretches included, as a running detector
    would) and scores only the window's decisions; without the full stream it runs on the window alone. On this track
    the high-scoring candidates before the window raise the running quantile, so the two differ."""
    tr = full_stream_track()
    m = {"w": np.array([0.0, 2.0]), "tau": 0.5, "pi": 0.2, "hyper": {"quantile": (0.8,), "global": ()}}
    out = B.apply_rules(m, tr, ("quantile", "global"))
    pf = S.predict(m["w"], tr["Z_full"])
    thr = B.trajectories("quantile", pf, {"tau": 0.5, "pi": 0.2})[(0.8,)]
    want = tr["t_full"][B.decide(pf, thr) & tr["in_w"]]
    assert np.array_equal(out["quantile"]["events"], want)
    crop = {k: v for k, v in tr.items() if k not in ("Z_full", "t_full", "in_w")}
    assert not np.array_equal(B.apply_rules(m, crop, ("quantile",))["quantile"]["events"], want)
    p = S.predict(m["w"], tr["Z"])                  # the stateless global rule is the same either way
    assert np.array_equal(out["global"]["events"], tr["t"][p >= 0.5])


def test_pick_hyper_scores_the_window_of_the_full_stream():
    tr = full_stream_track()
    pf = S.predict(np.array([0.0, 2.0]), tr["Z_full"])
    ctx = {"tau": 0.5, "pi": 0.2}
    h = B.pick_hyper("quantile", [tr], [pf], ctx)
    best = max(B.trajectories("quantile", pf, ctx).items(),
               key=lambda kv: B.fast_f(B.decide(pf, kv[1])[tr["in_w"]], tr["y"], len(tr["snares"])))
    assert B.fast_f(B.decide(pf, B.trajectories("quantile", pf, ctx)[h])[tr["in_w"]], tr["y"], len(tr["snares"])) == \
        B.fast_f(B.decide(pf, best[1])[tr["in_w"]], tr["y"], len(tr["snares"]))


def test_fixed_chooser_fits_only_the_weights():
    tracks = private_tracks(k=3, n=100)
    m = B.fixed_chooser(1.0, 0.4, "otsu", (1 / 64, 0.5))(tracks, True)
    assert (m["tau"], m["hyper"]) == (0.4, {"otsu": (1 / 64, 0.5)})
    w = S.fit_logistic(np.vstack([t["Z"] for t in tracks]), np.concatenate([t["y"] for t in tracks]), 1.0)
    assert np.allclose(S.predict(m["w"], tracks[0]["Z"]), S.predict(w, tracks[0]["Z"]), atol=0.05)


def test_variants():
    X, Z = np.arange(6.0).reshape(2, 3), -np.arange(6.0).reshape(2, 3)
    names = ["a", "hfc", "b"]                         # hfc is an absolute magnitude
    assert B.variant_matrix(X, Z, "both", names).shape == (2, 6)
    assert B.variant_names(names, "both") == names + ["z_a", "z_hfc", "z_b"]
    assert np.array_equal(B.variant_matrix(X, Z, "inv", names), X[:, [0, 2]])
    assert B.variant_names(names, "inv") == ["a", "b"]
    assert B.variant_names(names, "inv_both") == ["a", "b", "z_a", "z_hfc", "z_b"]
    assert B.variant_matrix(X, Z, "inv_both", names).shape == (2, 5)
    with pytest.raises(KeyError):
        B.variant_matrix(X, Z, "pattern", names)
    with pytest.raises(ValueError):
        B.variant_matrix(X, Z, "raw", names[:2])


def test_level_dependent_features_exist():
    names, _ = B.features_b(dump(20), np.array([5]))
    assert set(B.LEVEL_DEPENDENT) <= set(names)


def test_level_shift_measures_a_scaled_feature():
    rng = np.random.default_rng(10)
    base = rng.normal(0, 1, (200, 2))
    rows = {L: [{"cand": {"X": (base * [1, 1] + [0, 0.5 * (L + 50) / 10]).tolist()}}] for L in B.LEVELS}
    sh = B.level_shift(rows, ["still", "moves"])
    assert sh["still"] == pytest.approx(0.0, abs=1e-9) and sh["moves"] == pytest.approx(1.0 / base[:, 1].std(), rel=1e-6)


def test_kit_ranking():
    cls = np.array(["snare"] * 3 + ["clap+snare"] * 3 + ["hat"] * 3 + ["tom"] * 3 + ["bass"] * 3)
    p = np.array([0.9, 0.8, 0.7, 0.85, 0.75, 0.95, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.3, 0.2, 0.1])
    r = B.kit_ranking(p, cls)
    assert r["ranked"] and r["auroc"] == 1.0 and r["count"]["hat"] == 3
    p2 = p.copy()
    p2[6:9] = 0.99                                    # hats above the snares
    assert not B.kit_ranking(p2, cls)["ranked"]
    assert not B.kit_ranking(p[:12], cls[:12])["ranked"]   # no bass candidate: not shown, so not ranked


def test_pattern_on_a_backbeat():
    beat = 0.5
    rows = [{"_ctx": {"origin": 0.0, "step": beat / 4, "bars": list(range(40)), "start": 0.0, "end": 80.0},
             "occ_human": np.eye(16)[4].tolist(), "grid": {"beat_s": beat}}]
    ev = np.array([b * 2.0 + s * beat for b in range(40) for s in (1, 3)])
    (pt,) = B.pattern(rows, [ev])
    assert pt["top"] and pt["at_top"] == 1.0 and pt["l1"] == pytest.approx(1.0)
    assert pt["rep"]["s3_inf"]["mean"] > 0.75


def test_preport_band_baseline_is_named():
    """The pre-port bands baseline is phase 2's f6-f10 band-sum picker at delta 0.02 whichever branch lands first."""
    fr = dump(400)
    for i in range(50, 400, 30):
        for b in (6, 7, 8, 9, 10):
            fr[f"f{b}"][i] = 0.05
    fr["superflux"][45] = 100.0
    ev = B.band_events_preport(fr)
    assert len(ev) and ev.min() >= fr["t"][45]


def test_json_clean_keeps_scalar_precision_and_drops_probability_vectors():
    x = {"global": {"p": 0.8, "r": 0.5, "f": 0.6}, "p": np.array([0.1, 0.9]), "_model": 1,
         "per": [{"p": [0.2, 0.3], "otsu": {"p": np.float64(0.7)}}]}
    assert B.json_clean(x) == {"global": {"p": 0.8, "r": 0.5, "f": 0.6}, "per": [{"otsu": {"p": 0.7}}]}


# --- the synthetic kit -------------------------------------------------------------------------------------------------


def test_kit_track_truth_and_levels():
    tr = synth.kit_track(seconds=8.0)
    assert set(tr.truth.others) == {"B", "C", "CS", "T", "N"}
    assert len(tr.truth.kicks) == 4 and len(tr.truth.others["CS"]) == 2 and len(tr.truth.others["B"]) == 4
    a, b = tr.render(-60.0).astype(float), tr.render(-40.0).astype(float)
    ratio = 20 * math.log10(np.sqrt(np.mean(b ** 2)) / np.sqrt(np.mean(a ** 2)))
    assert ratio == pytest.approx(20.0, abs=0.3)
    assert synth.kit_track(seconds=8.0).render().tobytes() == tr.render().tobytes()


def band_db(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / synth.SR)
    P = np.abs(np.fft.rfft(x)) ** 2
    return 10 * math.log10(P[(f >= lo) & (f < hi)].sum() + 1e-12)


def test_kit_sounds_have_the_properties_the_research_names():
    rng = np.random.default_rng(0)
    sn, tm, cl, bn = synth.snare_bp(rng), synth.tom(rng), synth.clap(rng), synth.bass_note(rng)
    hat = synth.hat(rng)
    assert band_db(sn, 1250, 5000) > band_db(sn, 5000, 8000) + 10       # snare noise sits below the hats' band
    assert band_db(sn, 150, 400) > band_db(sn, 400, 1000)               # and has a body
    assert band_db(hat, 5000, 8000) > band_db(hat, 1250, 5000)          # hats live above 5 kHz
    for tonal in (tm, bn):                                              # no noise in the snare band
        assert band_db(tonal, 1250, 5000) < band_db(tonal, 40, 1000) - 20
    assert band_db(cl, 800, 3000) > band_db(cl, 40, 400) + 20           # clap: band noise, no body


# --- L2: the harness on the snare-role kit ---------------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
@pytest.mark.parametrize("level", B.LEVELS)
def test_synthetic_kit_snares_outrank_hats_toms_and_bass(level, tmp_path):
    """The committed stage-B score (snare_stage_b_weights.json, fitted on the reviews) ranks the snare and the layered
    clap+snare above the hat, the tom and the bass note, at every level, and its committed rule decides them: every
    snare and clap+snare fires, no hat, tom or bass note does (section 5, stage B, L2)."""
    w = B.load_weights()
    k = B.kit_candidates(EXE, level, tmp_path)
    p = B.score_with(w, k["X"], k["Z"], k["names"])
    r = B.kit_ranking(p, k["cls"])
    assert r["ranked"], r
    assert r["auroc"] >= 0.9, r
    thr = B.trajectories(w["rule"], p, {"tau": w["tau"], "pi": w["pi"]})[tuple(w["hyper"])]
    dec = B.decide(p, thr)
    for c in B.SNARE_LIKE + B.NOT_SNARE:
        on = dec[k["cls"] == c]
        assert len(on) and (on.all() if c in B.SNARE_LIKE else not on.any()), (c, int(on.sum()), len(on), r)
