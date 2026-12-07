"""Known-answer tests for snare stage D's reference (snare_stage_d_ref.py; SNARE_DETECTION_RESEARCH_2026_12.md section
9, D.8 L1). The streaming reference, written from the design in the chip's order, must equal the vectorised study code
(snare_stage_a_study / snare_stage_b_study) on any frame dump; named wrong variants must fail (section 3.3 of the
coupled-rhythm plan). Pure Python, no harness.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import snare_stage_a_study as S
import snare_stage_b_study as B
import snare_stage_d_ref as R
from test_snare_stage_a import COLS, set_bands

WEIGHTS = B.load_weights()


# --- random frame dumps -----------------------------------------------------------------------------------------------


def random_dump(n_frames: int = 1500, seed: int = 0, gap2: bool = True) -> np.ndarray:
    """A frame dump with log-uniform band energies (some exactly 0, some below EPS), random fluxes and globals, and
    pulses in short runs: candidates 2, 3 and more frames apart (gap2 forces some exactly 2 apart)."""
    rng = np.random.default_rng(seed)
    cols = COLS + ["upulse"]
    fr = np.zeros(n_frames, dtype=[(c, float) for c in cols])
    fr["t"] = (np.arange(n_frames) + 1) / 62.5
    for b in range(S.NB):
        e = 10 ** rng.uniform(-7, 0, n_frames)
        e[rng.random(n_frames) < 0.03] = 0.0
        fr[f"e{b}"] = e
        fr[f"f{b}"] = np.where(rng.random(n_frames) < 0.4, 0.0, 10 ** rng.uniform(-6, -1, n_frames))
    for c in ("act", "flat", "crest"):
        fr[c] = rng.random(n_frames)
    for c in ("superflux", "flux", "bassflux", "rawflux", "hfc", "highflux"):
        fr[c] = 10 ** rng.uniform(-5, 1, n_frames)
    fr["cent"] = rng.uniform(100, 4000, n_frames)
    fr["roll"] = rng.uniform(100, 8000, n_frames)
    pulse = np.zeros(n_frames)
    i = 3
    while i < n_frames:
        run = int(rng.integers(1, 3))
        pulse[i:i + run] = rng.uniform(0.05, 1.0)
        gap = 2 if (gap2 and rng.random() < 0.3) else int(rng.integers(2, 12))
        i += max(run + 1, gap)
    fr["pulse"] = pulse
    fr["upulse"] = pulse
    return fr


def dump(n_frames: int, base: float = 0.01) -> np.ndarray:
    """test_snare_stage_a's flat dump with the shadow-pulse column."""
    fr = np.zeros(n_frames, dtype=[(c, float) for c in COLS + ["upulse"]])
    fr["t"] = (np.arange(n_frames) + 1) / 62.5
    for b in range(S.NB):
        fr[f"e{b}"] = base
    return fr


def random_weights(variant: R.Variant, seed: int = 1, tau: float = 0.3) -> dict:
    rng = np.random.default_rng(seed)
    cols = variant.columns()
    w = rng.normal(0, 0.05, len(cols) + 1)
    w[0] = -0.5
    return {"feature_names": cols, "w": w.tolist(), "tau": tau, "normalise": WEIGHTS["normalise"]}


def vectorised(fr: np.ndarray, weights: dict, variant: R.Variant):
    """The study's path (stage A/B code): candidates, features_b at the variant's window, normalise, the variant's
    columns, predict. Returns (frames, X dict per row, Z, p) for the candidates with z values."""
    n = S.candidate_frames(fr["pulse"])
    n = n[(n >= 2) & (n <= len(fr) - 3)]
    names, X = B.features_b(fr, n, prom_frames=variant.k or B.PROM_FRAMES)
    Z, _ = S.normalise(X, fr["pulse"].astype(float)[n])
    zs = ~np.isnan(Z).any(axis=1)
    ix = {f: j for j, f in enumerate(names)}
    M = np.hstack([X[:, [ix[f] for f in variant.raw_names()]], Z[:, [ix[f] for f in variant.z_names()]]])
    p = np.full(len(n), np.nan)
    p[zs] = S.predict(np.asarray(weights["w"], float), M[zs])
    return n, names, X, Z, p


def compare(fr, weights, variant, ref_cls=R.SnareRef, rtol=1e-9):
    """The streaming reference against the vectorised path: the same candidates, features, z and p."""
    n, names, X, Z, p = vectorised(fr, weights, variant)
    out = ref_cls(weights, variant).run(fr)
    assert [o["n"] for o in out] == n.tolist()
    assert [o["decided"] for o in out] == (n + 2).tolist()
    for i, o in enumerate(out):
        for j, f in enumerate(names):
            if f in o["x"]:
                assert o["x"][f] == pytest.approx(X[i, j], rel=rtol, abs=1e-9), (i, f)
        for f, z in o["z"].items():
            if not math.isnan(Z[i, names.index(f)]):
                assert z == pytest.approx(Z[i, names.index(f)], rel=rtol, abs=1e-9), (i, f)
        assert o["scored"] == (not math.isnan(p[i]))
        if o["scored"]:
            assert o["p"] == pytest.approx(p[i], rel=rtol, abs=1e-12), i
            assert o["event"] == (p[i] >= weights["tau"])
    return out


# --- constants ---------------------------------------------------------------------------------------------------------


def test_constants_match_the_studies():
    assert list(R.EDGES) == S.EDGES.tolist() and R.NB == S.NB and list(R.WIDTHS) == S.WIDTHS.tolist()
    assert list(R.NOISE) == S.NOISE_BANDS and list(R.BODY) == S.BODY_BANDS and list(R.LOW) == S.LOW_BANDS
    assert R.TOP == B.TOP_BAND and R.EPS == S.EPS and R.PROM_FRAMES == B.PROM_FRAMES
    assert list(R.BAND_HZ) == pytest.approx(B.BAND_HZ.tolist())
    assert R.LEVEL_DEPENDENT == B.LEVEL_DEPENDENT
    assert list(R.BASE_FEATURES) == WEIGHTS["base_feature_names"]
    names, _ = B.features_b(dump(20), np.array([5]))
    assert list(R.BASE_FEATURES) == names


def test_full_variant_is_the_committed_models_columns():
    assert R.FULL.columns() == WEIGHTS["feature_names"]
    assert R.FULL.columns() == B.variant_names(list(R.BASE_FEATURES), "inv_both")


def test_variants_are_timbre_only_and_select_what_they_name():
    for v in R.TRIMS:
        B.assert_timbre_only([c.removeprefix("z_") for c in v.columns()])
        assert not set(v.dropped()) & set(c.removeprefix("z_") for c in v.columns())
        assert not set(R.LEVEL_DEPENDENT) & set(v.raw_names())
    assert R.Variant("none", "none", 0).columns() == [f for f in R.BASE_FEATURES if f not in R.LEVEL_DEPENDENT
                                                     and f not in R.PROMINENCES]
    assert set(R.Variant("level6", "noise", 62).z_names()) == set(R.LEVEL_DEPENDENT)   # in the base order
    assert "prominence_db" not in R.Variant("all", "noise", 62).columns()
    assert "z_noise_prominence_db" in R.Variant("all", "noise", 62).columns()
    assert len(R.TRIMS) == 15 and len(set(R.TRIMS)) == 15
    with pytest.raises(ValueError):
        R.Variant("all", "none", 62)
    with pytest.raises(ValueError):
        R.Variant("some", "both", 62)


def test_ram_model_known_values():
    """sizeof(SnareScoreT) as laid out (D.5): fixed part, both rings, the normaliser; empty arrays keep one element."""
    assert R.FULL.ram() == R.BYTES_FIXED + 4 * 62 * 2 + 8 * 50
    assert R.Variant("none", "none", 0).ram() == R.BYTES_FIXED + 4 + 4 + 8
    assert R.Variant("level6", "noise", 62).ram() == R.BYTES_FIXED + 4 + 4 * 62 + 8 * 6
    assert R.Variant("all", "none", 0).ram() == R.BYTES_FIXED + 4 + 4 + 8 * 48   # no prominences to normalise
    assert R.Variant("all", "both", 16).ram() == R.BYTES_FIXED + 4 * 16 * 2 + 8 * 50
    assert 1000 <= R.FULL.ram() <= 1100                                          # D.5's ~1.03 KB


# --- L1: the streaming reference equals the study code ----------------------------------------------------------------


@pytest.mark.parametrize("variant", R.TRIMS, ids=lambda v: v.name)
def test_streaming_reference_equals_the_study_code(variant):
    fr = random_dump(seed=11)
    out = compare(fr, random_weights(variant), variant)
    assert sum(o["scored"] for o in out) > 100
    assert any(b["n"] - a["n"] == 2 for a, b in zip(out, out[1:]))     # candidates exactly 2 frames apart occurred


def test_committed_weights_through_both_paths():
    fr = random_dump(seed=12)
    out = compare(fr, WEIGHTS, R.FULL)
    assert len({o["event"] for o in out if o["scored"]}) == 2          # both decisions occur


def test_candidates_are_run_starts_only():
    fr = random_dump(200, seed=3)
    fr["pulse"][:] = 0
    fr["pulse"][[10, 11, 12, 40, 50, 51]] = 0.5
    assert [o["n"] for o in R.run(fr, random_weights(R.FULL), R.FULL)] == [10, 40, 50]


def test_no_score_for_the_first_min_seen_candidates():
    fr = random_dump(seed=4)
    out = R.run(fr, random_weights(R.FULL), R.FULL)
    k = WEIGHTS["normalise"]["min_seen"]
    assert [o["scored"] for o in out[:k + 2]] == [False] * k + [True, True]
    assert not any(o["event"] for o in out[:k])


def test_z_is_clipped_and_zero_for_a_constant_feature():
    fr = random_dump(seed=5)
    fr["act"] = 0.0                                    # a constant feature: MAD exactly 0 (a nonzero constant leaves
    #                                                    rounding-sized MADs in both paths: a parity hazard L3 counts)
    late = [o["n"] for o in R.run(fr, random_weights(R.FULL), R.FULL) if o["scored"]][50]
    fr["hfc"][late] = 1e6                              # a huge outlier at one scored candidate: clipped
    out = R.run(fr, random_weights(R.FULL), R.FULL)
    sc = [o for o in out if o["scored"]]
    assert all(o["z"]["act"] == 0.0 for o in sc)
    zh = {o["n"]: o["z"]["hfc"] for o in sc}
    clip = WEIGHTS["normalise"]["z_clip"]
    assert zh[late] == clip and all(abs(z) <= clip for z in zh.values())


def test_prominence_is_the_k_frames_before_and_fewer_at_the_start():
    for k in (16, 31, 62):
        v = R.Variant("all", "both", k)
        fr = dump(200, base=0.01)
        set_bands(fr, 100, range(S.NB), 0.1)            # x10 at the candidate: +20 dB over the frames before
        fr["pulse"][100] = 0.5
        o = R.run(fr, random_weights(v), v)[0]
        assert o["x"]["prominence_db"] == pytest.approx(20.0, abs=0.01)
        set_bands(fr, 100 - k - 1, range(S.NB), 5.0)    # outside the window: no effect
        assert R.run(fr, random_weights(v), v)[0]["x"]["prominence_db"] == pytest.approx(20.0, abs=0.01)
        set_bands(fr, 100 - k, range(S.NB), 5.0)        # the oldest frame inside it: lowers the prominence
        assert R.run(fr, random_weights(v), v)[0]["x"]["prominence_db"] < 20.0 - 1.0
    fr = dump(20, base=0.01)                            # at the start: the 4 frames there are
    set_bands(fr, 4, range(S.NB), 0.1)
    fr["pulse"][4] = 0.5
    assert R.run(fr, random_weights(R.FULL), R.FULL)[0]["x"]["prominence_db"] == pytest.approx(20.0, abs=0.01)


def test_decision_includes_exactly_tau_and_equals_the_logit_form():
    fr = random_dump(seed=6)
    out = R.run(fr, random_weights(R.FULL, tau=0.5), R.FULL)
    lt = 0.0                                            # logit(0.5)
    for o in out:
        if o["scored"]:
            assert o["event"] == (o["logit"] >= lt)
    assert R.sigmoid(0.0) == 0.5
    assert R.sigmoid(-800.0) == 0.0 and R.sigmoid(800.0) == 1.0   # no overflow either way


def test_a_candidate_never_waits_behind_another():
    """Candidates are >= 2 frames apart (run starts), so one pending slot suffices: dense dumps never trip the guard."""
    for seed in range(5):
        R.run(random_dump(800, seed=seed), random_weights(R.FULL), R.FULL)


def test_shadow_pulse_column_is_read_when_named():
    fr = random_dump(400, seed=8)
    fr["upulse"] = np.roll(fr["pulse"], 3)
    a = R.SnareRef(random_weights(R.FULL), R.FULL, pulse="upulse").run(fr)
    b = R.SnareRef(random_weights(R.FULL), R.FULL, pulse="pulse").run(fr)
    assert [o["n"] for o in a] == [o["n"] + 3 for o in b if o["n"] + 3 < len(fr) - 2]


def test_weights_must_match_the_variant():
    with pytest.raises(ValueError):
        R.SnareRef(WEIGHTS, R.Variant("level6", "both", 62))


# --- mutation (must fail) ----------------------------------------------------------------------------------------------


class LookAhead(R.SnareRef):
    """The normaliser learns a feature before giving its z."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        z0 = self.norm.z

        def z(f, x):
            self.norm.learn(f, x)
            return z0(f, x)
        self.norm.z = z


class DelayedAtN(R.SnareRef):
    """The decays read at n + 1 instead of n + 2."""
    def _finish(self, p, d_noise2, d_body2, d_top2):
        return super()._finish(p, p["d_noise1"], d_body2, d_top2)


class PromIncludesN(R.SnareRef):
    """The prominence window includes the candidate's own frame."""
    def _start(self, row, n, s, E, T, allT, noise, body, top):
        self._push(allT, noise)
        super()._start(row, n, s, E, T, allT, noise, body, top)
        self.ring_all.pop()
        self.ring_noise.pop()


class StartBeforeFinish(R.SnareRef):
    """A candidate at n + 2 starts before the pending one is finished (and replaces it)."""
    def step(self, row):
        if self.pending is not None and self.pending["stage"] == 2 and float(row[self.pulse]) > 0 \
                and not self.prev_pulse > 0:
            self.pending = None
        return super().step(row)


class EveryPulseFrame(R.SnareRef):
    """Every pulse frame is a candidate, not only run starts."""
    def _is_candidate(self, pulse, n):
        return pulse > 0 and n >= 2 and self.prev_T is not None and self.pending is None


class AnchorAfterUpdate(R.SnareRef):
    """The anchor flag judged against the quantile after its update."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        b0 = self.norm.begin

        def begin(s):
            r = b0(s)
            self.norm._anchor = s >= self.norm.q
            return r
        self.norm.begin = begin


def mutant_dump():
    fr = random_dump(seed=21)
    fr["pulse"][195:210] = 0.0
    fr["pulse"][200:204] = 0.6                         # a run of four pulses (EveryPulseFrame starts a second at 202)
    return fr


MUTANTS = [LookAhead, DelayedAtN, PromIncludesN, StartBeforeFinish, EveryPulseFrame, AnchorAfterUpdate]


@pytest.mark.parametrize("mutant", MUTANTS, ids=lambda m: m.__name__)
def test_mutant_fails_the_equality(mutant):
    fr = mutant_dump()
    with pytest.raises(AssertionError):
        compare(fr, random_weights(R.FULL), R.FULL, ref_cls=mutant)


def test_mutant_eps_fails(monkeypatch):
    fr = random_dump(seed=22)
    monkeypatch.setattr(R, "EPS", 1e-6)
    with pytest.raises(AssertionError):
        compare(fr, random_weights(R.FULL), R.FULL)


def test_the_real_reference_passes_the_mutants_dump():
    fr = mutant_dump()
    compare(fr, random_weights(R.FULL), R.FULL)


def test_weights_file_is_valid_json_with_the_full_columns():
    d = json.loads(Path(B.WEIGHTS_FILE).read_text())
    assert len(d["w"]) == len(R.FULL.columns()) + 1


# --- L0 of the study (snare_stage_d_study.py) --------------------------------------------------------------------------

import snare_stage_d_study as D  # noqa: E402
from test_snare_stage_a import private_tracks  # noqa: E402


def study_row(fr, level=-50.0, name="x"):
    """A study row from a frame dump, built as one_track builds it (every candidate in the window, labels at random)."""
    n = S.candidate_frames(fr["pulse"])
    n = n[(n >= 2) & (n <= len(fr) - 3)]
    feats = {}
    for k in D.WINDOWS:
        names, X = B.features_b(fr, n, prom_frames=k)
        Z, _ = S.normalise(X, fr["pulse"].astype(float)[n])
        zs = ~np.isnan(Z).any(axis=1)
        feats[k] = (X[zs], Z[zs])
    y = np.random.default_rng(0).random(len(feats[62][0])) < 0.3
    t = fr["t"].astype(float)[n][zs]
    return {"track": name, "level": level, "names": names, "feats": feats, "y": y, "t": t, "snares": t[y]}


@pytest.mark.parametrize("variant", R.TRIMS, ids=lambda v: v.name)
def test_variant_track_columns_are_the_references(variant):
    """The study's columns for a variant give, with any weights, the streaming reference's p."""
    fr = random_dump(seed=31)
    row = study_row(fr)
    w = random_weights(variant)
    p = S.predict(np.asarray(w["w"], float), D.variant_track(row, variant)["Z"])
    ref = [o["p"] for o in R.run(fr, w, variant) if o["scored"]]
    assert np.allclose(p, ref, rtol=1e-9, atol=1e-12)


def leaky_fit_job(job):
    """The mutation: one model chosen on every track, the held-out one included."""
    tracks, = job
    return [D.global_chooser(tracks, True)] * len(tracks)


@pytest.mark.parametrize("impl,must_pass", [(D.fit_job, True), (leaky_fit_job, False)])
def test_fit_job_shows_no_leak(impl, must_pass):
    """Stage A's leak test on stage D's fit path: on private_tracks a held-out AUROC near 0.5 means no leak."""
    tracks = private_tracks(k=3, n=120)
    folds = impl((tracks,))
    aucs = [B.apply_rules(m, t, D.RULE)["auroc"] for m, t in zip(folds, tracks)]
    assert (max(aucs) < 0.65) == must_pass, aucs


def test_fit_job_uses_only_the_global_rule():
    folds = D.fit_job((private_tracks(k=3, n=100),))
    assert all(set(m["hyper"]) == {"global"} for m in folds)


def fake_summ(rows):
    return {v: {"ram": ram, "mean": mean, "worst": mean, "per_level": {}, "auroc": 0.9} for v, ram, mean in rows}


def test_choose_nrf_best_within_budget_ties_to_cheaper_none_when_nothing_fits():
    a, b, c = R.TRIMS[0], R.TRIMS[1], R.TRIMS[2]
    summ = fake_summ([(a, 1000, 0.65), (b, 700, 0.60), (c, 500, 0.60)])
    assert D.choose_nrf(summ, 732) == c                 # b and c tie on F: the cheaper
    assert D.choose_nrf(summ, 2000) == a
    assert D.choose_nrf(summ, 400) is None
    summ[b]["mean"] = 0.61
    assert D.choose_nrf(summ, 732) == b


def test_final_weights_load_into_the_reference():
    rows = [study_row(random_dump(800, seed=s), name=f"t{s}") for s in range(3)]
    for v in (R.FULL, R.Variant("level6", "noise", 62)):
        fw = D.final_weights(rows, v)
        assert fw["feature_names"] == v.columns() and fw["rule"] == "global" and fw["ram"] == v.ram()
        R.SnareRef(fw, v)                               # accepted: the columns are the variant's


def test_study_runs_every_review_on_the_exact_dump_with_the_bias_off():
    import ast
    src = Path(D.__file__).read_text()
    calls = [c for c in ast.walk(ast.parse(src)) if isinstance(c, ast.Call)
             and getattr(c.func, "attr", None) in ("study_track", "kit_candidates")]
    assert len(calls) == 2
    for c in calls:
        assert any(k.arg == "exact" and getattr(k.value, "value", None) is True for k in c.keywords)
    assert "--onset-pattern-bias=0" in S.harness_extra(Path("x"), exact=True)


def test_every_harness_run_goes_through_stage_a_with_the_bias_off():
    """R3: stage D never runs the harness itself; stage A's study_track and stage B's kit_candidates (through stage A's
    harness_frames, held to harness_extra and the bias off) are the only ways in."""
    from test_snare_stage_b import harness_calls
    src = Path(D.__file__).read_text()
    assert harness_calls(src) == {"S.study_track"}
    bad = src.replace("r = S.study_track(", "r = run_harness(")
    assert harness_calls(bad) != {"S.study_track"}


# --- the harness's exact dump (needs TRACKER_HARNESS) -------------------------------------------------------------------

import os  # noqa: E402

import synth  # noqa: E402

EXE = os.environ.get("TRACKER_HARNESS")


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_harness_exact_dump_rounds_to_the_old_one_and_feeds_both_paths(tmp_path):
    """--frame-features-exact=1 changes only the digits: rounded, it is the old dump (same rows, every column within its
    old format's half-step), and it carries more digits. On it the streaming reference equals the study code."""
    tr = synth.kit_track(seconds=12.0)
    pcm = tmp_path / "kit.pcm"
    tr.render(-50.0).tofile(pcm)
    old = S.harness_frames(EXE, pcm, tmp_path, "old", 60.0)
    new = S.harness_frames(EXE, pcm, tmp_path, "new", 60.0, exact=True)
    assert old.dtype.names == new.dtype.names and len(old) == len(new)
    for c in old.dtype.names:
        a, b = old[c].astype(float), new[c].astype(float)
        step = 1e-4 if c in ("t", "pulse", "act", "flat", "crest", "cent", "roll", "upulse") else 1e-5
        if (c[0] == "r" and c[1:].isdigit()) or c == "highflux":   # %.6g and %.6f
            assert np.allclose(a, b, rtol=1e-5, atol=1e-6), c
        else:
            assert np.all(np.abs(a - b) <= step / 2 + 1e-12), c
    assert any(np.any(np.abs(new[f"e{b}"] - np.round(new[f"e{b}"], 5)) > 0) for b in range(S.NB))
    if "upulse" in new.dtype.names:      # the shadow picker's column (the firmware's): equal to pulse at bias 0
        assert np.array_equal(new["upulse"], new["pulse"])
        fr = new
    else:
        fr = np.zeros(len(new), dtype=new.dtype.descr + [("upulse", float)])
        for c in new.dtype.names:
            fr[c] = new[c]
        fr["upulse"] = fr["pulse"]
    out = compare(fr, WEIGHTS, R.FULL)
    assert len(out) > 20


# --- the review's fixes (2026-12-07): the L2 grid past 10, the known lag ------------------------------------------------


def test_the_l2_grid_runs_past_stage_as_top(monkeypatch):
    """The 15-review fits chose stage A's top (10) in 12 of 15 folds and every final model: a capped grid. Stage D's
    chooser (the folds, the final models, the memory study's held-out folds) takes LAMBDAS, stage A's grid plus
    30-1000. Mutant: the chooser on stage A's grid."""
    assert set(S.LAMBDAS) < set(D.LAMBDAS) and max(D.LAMBDAS) == 1000.0 and list(D.LAMBDAS) == sorted(D.LAMBDAS)
    got = {}
    monkeypatch.setattr(B, "choose_b", lambda train, std, rules, lambdas=S.LAMBDAS, taus=S.TAUS:
                        got.setdefault("lambdas", lambdas) and {"hyper": {}})
    D.global_chooser([], True)
    assert got["lambdas"] == D.LAMBDAS


def test_a_fold_that_wants_more_than_10_gets_it():
    """On tracks with one informative feature among 60 noise features and few candidates, the inner leave-one-track-out
    prefers a strong L2 weight: the choice is above stage A's top, which the old grid couldn't give."""
    rng = np.random.default_rng(3)
    tracks = []
    for k in range(4):
        n = 60
        Z = rng.normal(size=(n, 61))
        y = (Z[:, 0] + rng.normal(scale=1.5, size=n)) > 1.0
        t = np.arange(n) * 0.5 + 100 * k
        tracks.append({"name": f"t{k}", "Z": Z, "y": y, "t": t, "snares": t[y]})
    m = D.global_chooser(tracks, True)
    assert m["lam"] > max(S.LAMBDAS), m["lam"]


def test_at_grid_edge_counts():
    assert D.at_grid_edge([10.0, 1000.0, 1000.0, 0.01]) == {"n": 4, "top": 2, "bottom": 1}
    assert D.at_grid_edge([]) == {"n": 0, "top": 0, "bottom": 0}


def test_stage_d_takes_the_candidates_known_lag():
    """Stage D's candidates sit at harness_lag.CANDIDATE_S (the search a cross-check), not stage A's per-track search."""
    import ast
    src = Path(D.__file__).read_text()
    calls = [c for c in ast.walk(ast.parse(src)) if isinstance(c, ast.Call) and getattr(c.func, "attr", None) == "study_track"]
    assert calls and all(any(k.arg == "known_lag_s" and ast.unparse(k.value) == "HL.CANDIDATE_S" for k in c.keywords)
                         for c in calls)


# --- the normaliser across tracks (2026-12-07): the chip's new-track signal restarts it --------------------------------


def with_sframe(fr: np.ndarray, start: int = 500) -> np.ndarray:
    out = np.zeros(len(fr), dtype=fr.dtype.descr + [("sframe", float)])
    for c in fr.dtype.names:
        out[c] = fr[c]
    out["sframe"] = np.arange(len(fr)) + start
    return out


def _restart_case(seed=41):
    fr = with_sframe(random_dump(1500, seed=seed))
    base = R.run(fr, WEIGHTS, R.FULL, "upulse")
    k = 60                                         # well past the warm-up
    return fr, base, k


def test_restart_starts_the_normaliser_afresh_at_the_next_candidate():
    """After a new-track signal the candidates' z are the study's normaliser (stage A's normalise, an independent
    implementation) run on those candidates alone: the warm-up again, then the same z. Before it, the run is unchanged."""
    fr, base, k = _restart_case()
    sf = fr["sframe"].astype(int)
    sig = int(sf[base[k]["n"]]) - 1               # the signal one frame before candidate k
    out = R.run(fr, WEIGHTS, R.FULL, "upulse", restarts=[sig])
    assert [o["p"] for o in out[:k] if o["scored"]] == [o["p"] for o in base[:k] if o["scored"]]
    after = out[k:]
    assert [o["scored"] for o in after[:12]] == [False] * 8 + [True] * 4
    names = list(R.BASE_FEATURES)
    X = np.array([[o["x"][f] for f in names] for o in after])
    Z, _ = S.normalise(X, X[:, names.index("strength")])
    for i, o in enumerate(after):
        if o["scored"]:
            assert np.allclose([o["z"][f] for f in names], Z[i], rtol=1e-9, atol=1e-12), i


def test_restart_waits_for_the_next_candidate_and_spares_a_pending_one():
    """A signal at a candidate's own frame takes effect at the next candidate (the chip's order: the snare step of a
    frame comes before onCycle's signal); a candidate pending at the signal finishes on the old state. Mutant: the
    restart at frames at or after the signal (>=) restarts the candidate at the signal's frame."""
    fr, base, k = _restart_case()
    sf = fr["sframe"].astype(int)
    at = int(sf[base[k]["n"]])
    out = R.run(fr, WEIGHTS, R.FULL, "upulse", restarts=[at])
    assert out[k]["scored"] and out[k]["p"] == base[k]["p"]                 # candidate k: the old state
    assert not out[k + 1]["scored"]                                         # the next one: the new track's first
    pend = R.run(fr, WEIGHTS, R.FULL, "upulse", restarts=[at + 1])          # candidate k pending at the signal
    assert pend[k]["p"] == base[k]["p"] and not pend[k + 1]["scored"]
    src = Path(R.__file__).read_text()
    assert src.count('int(row["sframe"]) > self.restarts[0]') == 2
    bad = src.replace('int(row["sframe"]) > self.restarts[0]', 'int(row["sframe"]) >= self.restarts[0]')
    ns: dict = {}
    exec(compile(bad, "<mutant>", "exec"), ns)
    mut = ns["run"](fr, WEIGHTS, ns["FULL"], "upulse", restarts=[at])
    assert not mut[k]["scored"]                                            # what the test above refuses


def test_no_restarts_is_todays_reference():
    fr, base, _ = _restart_case(seed=43)
    ps = lambda out: np.array([o["p"] for o in out])  # noqa: E731
    assert np.array_equal(ps(R.run(fr, WEIGHTS, R.FULL, "upulse", restarts=[])), ps(base), equal_nan=True)
    late = int(fr["sframe"][-1]) + 10                                       # a signal after the last candidate
    assert np.array_equal(ps(R.run(fr, WEIGHTS, R.FULL, "upulse", restarts=[late])), ps(base), equal_nan=True)
