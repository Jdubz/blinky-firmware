"""Known answers for verdict.py, the shared verdict helper (plan section 6, owner 2026-12-07): the paired bootstrap
interval, the exact sign-flip p, the leave-one-track-out minimum, the per-track noise flag, the reading, and the shared
windows. Each must-fail mutant is a plausible wrong version of one of them (plan 3.3)."""

import inspect
import itertools
import json
import math
import textwrap

import numpy as np
import pytest

import verdict as V


def brute_p(d):
    obs = np.mean(d)
    hits = [np.mean(np.array(s) * d) >= obs - 1e-9 for s in itertools.product((1, -1), repeat=len(d))]
    return sum(hits) / len(hits)


# --- the sign-flip p --------------------------------------------------------------------------------------------------


def test_sign_flip_known_answers():
    assert V.sign_flip_p(np.ones(5)) == pytest.approx(1 / 32)          # only all-plus reaches the mean
    assert V.sign_flip_p(np.zeros(4)) == 1.0                            # no effect: every assignment ties
    assert V.sign_flip_p(np.array([1.0, -1.0])) == pytest.approx(0.75)  # derived in the module docstring's sense
    assert V.sign_flip_p(-np.ones(3)) == 1.0                            # one-sided: a loss is never significant


@pytest.mark.parametrize("seed", range(5))
def test_sign_flip_matches_enumeration(seed):
    d = np.round(np.random.default_rng(seed).normal(0.01, 0.03, 9), 3)
    assert V.sign_flip_p(d) == pytest.approx(brute_p(d))


def test_sign_flip_monte_carlo_beyond_exact():
    d = np.full(V.EXACT_MAX_N + 2, 0.01)
    assert V.sign_flip_p(d) < 1e-4


# --- the bootstrap interval --------------------------------------------------------------------------------------------


def test_bootstrap_constant_deltas_collapse():
    assert V.bootstrap_ci(np.full(15, 0.03)) == pytest.approx((0.03, 0.03))


def test_bootstrap_interval_brackets_the_mean_and_scales_with_spread():
    d = np.random.default_rng(1).normal(0.02, 0.05, 15)
    lo, hi = V.bootstrap_ci(d)
    assert lo < d.mean() < hi
    # the percentile interval's half-width is about 1.96 SE (within the bootstrap's own bias at n = 15)
    se = d.std(ddof=1) / math.sqrt(len(d))
    assert (hi - lo) / 2 == pytest.approx(1.96 * se, rel=0.2)
    lo2, hi2 = V.bootstrap_ci(d * 2)
    assert hi2 - lo2 == pytest.approx(2 * (hi - lo), rel=1e-9)
    assert V.bootstrap_ci(d) == (lo, hi)                                 # seeded: reproducible


# --- summarize ----------------------------------------------------------------------------------------------------------


def diffs_of(vals):
    return {f"t{i:02d}": v for i, v in enumerate(vals)}


def test_leave_one_out_drops_the_top_track():
    s = V.summarize(diffs_of([0.30, 0.0, 0.0, 0.0, -0.01]))
    assert s["loo_top"] == "t00" and s["loo_min"] == pytest.approx(-0.0025)
    assert s["mean"] == pytest.approx(0.058)
    assert s["reading"] in ("up, within noise", "up, rests on its top track")   # never "gain": it rests on t00


def test_reading_known_cases():
    assert V.reading(0.03, 0.01, 0.05, 0.02) == "gain"
    assert V.reading(0.03, -0.01, 0.07, 0.02) == "up, within noise"
    assert V.reading(0.03, 0.001, 0.07, -0.01) == "up, rests on its top track"
    assert V.reading(-0.03, -0.05, -0.01, -0.04) == "loss"
    assert V.reading(-0.01, -0.03, 0.02, -0.02) == "down, within noise"
    assert V.reading(0.0, -0.01, 0.01, 0.0) == "flat"


def test_counts_median_and_missing():
    s = V.summarize({"a": 0.02, "b": -0.01, "c": 0.0, "d": None, "e": float("nan"), "f": 0.04})
    assert s["n"] == 4 and s["up"] == 2 and s["down"] == 1
    assert s["median"] == pytest.approx(0.01)
    assert V.summarize({})["reading"] == "not measured" and V.line(V.summarize({})) == "not measured"


def test_noise_flag_uses_each_tracks_own_noise_floored_at_the_old_drop():
    d = {"noisy": -0.05, "quiet": -0.03, "unknown": -0.025, "small": -0.015}
    s = V.summarize(d, noise={"noisy": 0.10, "quiet": 0.005})
    assert s["down_beyond_noise"] == {"quiet": -0.03, "unknown": -0.025}   # noisy within its 0.10; quiet floored to 0.02
    assert s["noise"]["quiet"] == 0.02 and s["noise"]["noisy"] == 0.10
    assert s["down_more_than_0_02"] == {"noisy": -0.05, "quiet": -0.03, "unknown": -0.025}
    assert not s["old_met"]
    # exactly the old drop (rounded deltas) is not "more than"
    assert V.summarize({"a": -0.02, "b": 0.05})["old_met"]


def test_line_has_every_number():
    s = V.summarize(diffs_of([0.01, 0.02, -0.01, 0.03]))
    t = V.line(s)
    for k in ("mean", "95%", "sign-flip p", "without top", "median", "up/down", "own noise", "reading", "old"):
        assert k in t


def test_noise_table_is_the_complete_reviews():
    tab = json.loads(V.NOISE_PATH.read_text())
    assert len(tab["spread"]) >= 15 and "run" in tab["source"]
    for t, v in tab["spread"].items():
        assert v["chip_kick"]["chosen"] is not None and 0 <= v["chip_kick"]["chosen"] <= 1
    assert V.load_noise("nrf_snare", "chosen")


# --- shared windows ------------------------------------------------------------------------------------------------------


def test_shared_masks_every_table_to_the_common_windows():
    nan = float("nan")
    t = {"all": {("1x", 1): [0.5, 0.5, nan, 1.0, 0.2]},
         "confirmed": {("1x", 1): [nan, 0.6, 0.7, 0.9, 0.3, 0.4]},
         "human": None}
    s = V.shared(t)
    assert np.allclose(s["all"][("1x", 1)], [nan, 0.5, nan, 1.0, 0.2], equal_nan=True)
    assert np.allclose(s["confirmed"][("1x", 1)], [nan, 0.6, nan, 0.9, 0.3], equal_nan=True)
    assert s["human"] is None
    # the means differ from the per-stream means by exactly the windows only one covers
    assert V.window_mean(s["all"][("1x", 1)]) == pytest.approx(0.567, abs=1e-3)
    assert V.window_mean(t["all"][("1x", 1)]) == pytest.approx(0.55, abs=1e-3)


def test_shared_ignores_a_stream_that_scores_nothing():
    nan = float("nan")
    s = V.shared({"a": [0.5, 0.6], "none": [nan, nan], "b": [nan, 0.4]})
    assert np.allclose(s["a"], [nan, 0.6], equal_nan=True) and np.isnan(s["none"]).all()


def test_shared_records_pair_variants_by_window_start():
    nan = float("nan")
    wins = {"today": [{"t0": 8.0, "T3": 0.2}, {"t0": 9.0, "T3": 0.4}, {"t0": 10.0, "T3": nan}],
            "shadow": [{"t0": 9.0, "T3": 0.6}, {"t0": 10.0, "T3": 0.9}, {"t0": 11.0, "T3": 0.1}]}
    m = V.shared_records(wins, ["T3", "T1"])
    assert m["today"]["T3"] == 0.4 and m["shadow"]["T3"] == 0.6       # only t0 = 9 is scored by both
    assert m["today"]["T1"] is None


def test_shared_of_nothing():
    assert V.shared({}) == {}
    assert V.window_mean([]) is None and V.window_mean([float("nan")]) is None


# --- must-fail mutants (plan 3.3) ------------------------------------------------------------------------------------


def mutate(fn, *edits):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        assert old in src, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(V))
    exec(compile(src, f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


MUTANTS = {
    "two-sided p": (V.sign_flip_p, [(">= obs - EPS).sum()", ">= abs(obs) - EPS).sum() * 2")]),
    "p counts strictly greater": (V.sign_flip_p, [(">= obs - EPS).sum()", "> obs + EPS).sum()")]),
    "loo drops the worst track": (V.leave_one_out, [("np.argmax(d)", "np.argmin(d)")]),
    "noise not floored": (V.summarize, [("max(old_drop, float(noise.get(t, old_drop)))",
                                         "float(noise.get(t, old_drop))")]),
    "noise ignored": (V.summarize, [("max(old_drop, float(noise.get(t, old_drop)))", "old_drop")]),
    "shared is the union": (V.shared, [("np.all(", "np.any(")]),
    "bootstrap unpaired (resamples a constant)": (V.bootstrap_ci, [("d[rng.integers(0, len(d), (n_boot, len(d)))]",
                                                                    "np.full((n_boot, len(d)), d.mean())")]),
}


def checks(fns):
    """Every known answer above, through the (possibly mutated) functions; True when all hold."""
    sp, lo, sm, sh, bs = fns
    try:
        assert sp(np.ones(5)) == pytest.approx(1 / 32)
        assert sp(np.zeros(4)) == 1.0
        assert sp(np.array([1.0, -1.0])) == pytest.approx(0.75)
        assert sp(-np.ones(3)) == 1.0
        assert lo(["a", "b", "c"], np.array([0.3, 0.0, -0.1]))[1] == "a"
        s = sm({"noisy": -0.05, "quiet": -0.03, "tiny": -0.015}, noise={"noisy": 0.10, "quiet": 0.01, "tiny": 0.005})
        assert s["down_beyond_noise"] == {"quiet": -0.03}
        nan = float("nan")
        m = sh({"a": [1.0, nan], "b": [1.0, 1.0]})
        assert math.isnan(m["b"][1])
        d = np.random.default_rng(1).normal(0.02, 0.05, 15)
        a, b = bs(d)
        assert b - a > 0.01
    except AssertionError:
        return False
    return True


def test_the_real_functions_pass_the_checks():
    assert checks((V.sign_flip_p, V.leave_one_out, V.summarize, V.shared, V.bootstrap_ci))


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_fails(name):
    target, edits = MUTANTS[name]
    m = mutate(target, *edits)
    fns = [V.sign_flip_p, V.leave_one_out, V.summarize, V.shared, V.bootstrap_ci]
    fns = [m if f is target else f for f in fns]
    assert not checks(tuple(fns)), f"mutant {name} passed every check"


# --- every study's bar reports the verdict (a source check: no bar prints a bare mean) --------------------------------

BARS = {"kick_evidence_study": ["bar_check", "onchip_bar"], "cycle_choice_study": ["bar_check"],
        "pattern_sequence_study": ["bar_check"], "pumping_study": ["bar_check"],
        "snare_memory_study": ["bar_check", "_pairs_bar"], "phase_filter_study": ["bar"], "tatum_study": ["bar"],
        "subframe_study": ["gate_gain"]}


@pytest.mark.parametrize("mod", list(BARS))
def test_every_bar_reports_the_verdict(mod):
    import importlib
    m = importlib.import_module(mod)
    for fn in BARS[mod]:
        assert "V.summarize(" in inspect.getsource(getattr(m, fn)), f"{mod}.{fn} has no verdict"


def test_kick_evidence_bar_check_verdict_is_the_paired_mean():
    import kick_evidence_study as KS
    rows = [{"track": t, "T3": {"all": {"chosen_h1": a}, "confirmed": {"chosen_h1": b}}}
            for t, a, b in (("x", 0.40, 0.45), ("y", 0.50, 0.49), ("z", 0.30, 0.36))]
    v = KS.bar_check(rows)["verdict"]
    assert v["mean"] == pytest.approx(0.1 / 3, abs=1e-4) and v["up"] == 2 and v["down"] == 1 and v["loo_top"] == "z"
