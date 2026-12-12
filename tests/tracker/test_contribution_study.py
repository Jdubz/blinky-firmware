"""L0 for the feature contribution study (contribution_study.py, plan 4.28): every statistic on made-up per-window
counts with known answers, its agreement with the pattern lock scorer it reads (confidence_study.pattern_lock), and
must-fail mutants (plan 3.3): a causal rule that reads windows still running at its decision, a hindsight oracle passed
off as causal, and a bootstrap that resamples windows one by one."""

from __future__ import annotations

import math

import numpy as np
import pytest

import confidence_study as C
import contribution_study as CS
import rhythm_xref as _X

BAR, NB = 2.0, 16


# --- fixtures -------------------------------------------------------------------------------------------------------


def lock_fixture(pred_bins, bars: int = 40, gap: tuple[int, int] | None = None):
    """120 BPM bar cycles of 16 bins: kicks on 0, 4, 8, 12, snares on 4 and 12 (4 anchors a bar), none in the bars of
    `gap`; one predictor at pred_bins every bar. Returns (pattern_lock result at h = 1 with 20 rot-16ths draws, starts)."""
    q = BAR / NB
    kicks, snares = [], []
    for b in range(bars):
        if gap and gap[0] <= b < gap[1]:
            continue
        kicks += [b * BAR + k * q for k in (0, 4, 8, 12)]
        snares += [b * BAR + k * q for k in (4, 12)]
    an = C.pattern_anchors(kicks, snares)
    cyc = [(b * BAR, BAR, C.place(b * BAR, BAR, np.asarray(pred_bins), NB), NB) for b in range(bars)]
    end = bars * BAR
    starts = C.span_window_starts(end)
    rng = np.random.default_rng(3)
    ph = [C.deciding_phases(cyc, rng, q) for _ in range(20)]
    return C.pattern_lock(cyc, an.t, [], starts, end, 1, ph), starts


def rec(cnt, draws=None, scored=None, anchored=None):
    cnt = np.asarray(cnt, float)
    w = cnt.shape[1]
    if draws is None:     # one draw with no match and a false prediction per window: F0 = 0
        draws = np.zeros((1, 3, w))
        draws[0, 2] = 1.0
    return {"cnt": cnt, "draws": np.asarray(draws, float),
            "scored": np.ones(w, bool) if scored is None else np.asarray(scored, bool),
            "anchored": np.ones(w, bool) if anchored is None else np.asarray(anchored, bool)}


def cols(*triples):
    return np.array(triples, float).T


def track(name: str, recs: dict, n: int | None = None, conditions: dict | None = None) -> dict:
    n = n if n is not None else len(next(iter(recs.values()))["scored"])
    return {"track": name, "starts": [10.0 + k for k in range(n)], "conditions": conditions or {},
            "shifts": {0.0: {"features": {k: {"rec": v} for k, v in recs.items()}}}}


# --- agreement with the scorer --------------------------------------------------------------------------------------


@pytest.mark.parametrize("bins", [(0, 4, 8, 12), (0, 4, 6, 10, 12, 14), tuple(range(16)), (2, 7)])
def test_micro_pl_is_the_scorers(bins):
    res, starts = lock_fixture(bins, gap=(15, 20))
    r = CS.record(res)
    rng = np.random.default_rng(1)
    for mask in (None, rng.random(len(starts)) < 0.5):
        want = C.lock_micro(res, mask)
        m = np.ones(len(starts), bool) if mask is None else mask
        for rd in CS.READINGS:
            got = CS.micro_pl(r, m, rd)
            assert got == pytest.approx(want[rd]["PL"], abs=1e-12, nan_ok=True)


def test_window_pl_is_the_scorers():
    res, _ = lock_fixture((0, 4, 6, 10, 12, 14), gap=(15, 20))
    r = CS.record(res)
    for rd in CS.READINGS:
        got, want = CS.window_pl(r, rd), np.asarray(res[f"PL_{rd}"], float)
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.allclose(got[np.isfinite(got)], want[np.isfinite(want)], atol=1e-12)


def test_pair_on_shared_windows_is_pair_micro():
    a, _ = lock_fixture((0, 4, 6, 10, 12, 14), gap=(15, 20))
    b, _ = lock_fixture((0, 8), gap=(15, 20))
    ra, rb = CS.record(a), CS.record(b)
    want = C.pair_micro(a, b)
    for rd in CS.READINGS:
        m = CS.usable(ra, rd) & CS.usable(rb, rd)
        assert CS.micro_pl(ra, m, rd) == pytest.approx(want[rd][0], abs=1e-12)
        assert CS.micro_pl(rb, m, rd) == pytest.approx(want[rd][1], abs=1e-12)


def test_micro_pl_many_rows_are_micro_pl():
    res, starts = lock_fixture((0, 4, 6, 10, 12, 14), gap=(15, 20))
    r = CS.record(res)
    w = np.random.default_rng(2).integers(0, 3, size=(7, len(starts))).astype(float)
    for rd in CS.READINGS:
        many = CS.micro_pl_many(r, w, rd)
        for i in range(len(w)):
            assert many[i] == pytest.approx(CS.micro_pl(r, w[i], rd), abs=1e-12, nan_ok=True)


def test_drumless_windows_read_u_leaves_them_out():
    """A predictor firing in windows with no anchor: PL_f charges it there, PL_u doesn't count them."""
    r = rec(cols((4, 0, 0), (0, 0, 3), (4, 0, 0)), anchored=[True, False, True])
    assert CS.micro_pl(r, np.ones(3), "f") == pytest.approx(16 / 19)
    assert CS.micro_pl(r, np.ones(3), "u") == pytest.approx(1.0)


# --- the oracle, causal rules and marginal contributions -------------------------------------------------------------


def two_halves():
    """A wins windows 0 and 2, B windows 1 and 3; each alone F = 2/3 (F0 = 0 by the draws)."""
    a = rec(cols((4, 0, 0), (0, 4, 0), (4, 0, 0), (0, 4, 0)))
    b = rec(cols((0, 4, 0), (4, 0, 0), (0, 4, 0), (4, 0, 0)))
    return a, b


def test_hindsight_oracle_takes_the_best_feature_per_window():
    a, b = two_halves()
    r = {"A": a, "B": b}
    m = np.ones(4, bool)
    assert CS.micro_pl(a, m, "f") == pytest.approx(2 / 3)
    ch = CS.hindsight_choice(r, ["A", "B"], m, "f")
    assert ch.tolist() == [0, 1, 0, 1]
    assert CS.combined(r, ["A", "B"], ch, m, "f") == pytest.approx(1.0)


def test_combined_with_one_choice_is_that_feature():
    res, starts = lock_fixture((0, 4, 6, 10, 12, 14), gap=(15, 20))
    res2, _ = lock_fixture((0, 8))
    r = {"A": CS.record(res), "B": CS.record(res2)}
    m = CS.common_mask(r, ["A", "B"], "f")
    for k, n in enumerate(("A", "B")):
        assert CS.combined(r, ["A", "B"], np.where(m, k, -1), m, "f") == pytest.approx(CS.micro_pl(r[n], m, "f"),
                                                                                       abs=1e-12)


def test_marginal_contributions():
    """Removing A or B drops the oracle's mean per-window PL from 1 to 1/2 and the micro PL of its choice from 1 to
    2/3; a duplicate of A makes A's own contribution 0."""
    a, b = two_halves()
    t = track("x", {"fold": b, "A": a})
    m = CS.marginal_track(t, ["fold", "A"], "f", lookback=None)
    assert m["A"]["hindsight"] == pytest.approx(1 / 2) and m["fold"]["hindsight"] == pytest.approx(1 / 2)
    assert m["A"]["hindsight_micro"] == pytest.approx(1 / 3) and m["fold"]["hindsight_micro"] == pytest.approx(1 / 3)
    t2 = track("x", {"fold": b, "A": a, "A2": {k: (v.copy() if hasattr(v, "copy") else v) for k, v in a.items()}})
    m2 = CS.marginal_track(t2, ["fold", "A", "A2"], "f", lookback=None)
    assert m2["A"]["hindsight"] == pytest.approx(0.0) and m2["A"]["hindsight_micro"] == pytest.approx(0.0)
    assert m2["fold"]["hindsight"] == pytest.approx(1 / 2)


def test_hindsight_marginal_never_negative_though_the_micro_one_can_be():
    """Ties go to the fold, whose tied windows pool worse counts: without it the micro PL of the oracle's choice
    rises (a negative micro marginal), while the oracle's own objective, the mean per-window PL, cannot."""
    fold = rec(cols((1, 0, 0), (0, 10, 0)))
    a = rec(cols((10, 0, 0), (0, 1, 0)))
    m = CS.marginal_track(track("x", {"fold": fold, "A": a}), ["fold", "A"], "f", lookback=None)
    assert m["fold"]["hindsight_micro"] < -0.5 and m["fold"]["hindsight"] == pytest.approx(0.0)
    rng = np.random.default_rng(7)
    for _ in range(20):
        recs = {n: rec(rng.integers(0, 5, size=(3, 12))) for n in ("fold", "A", "B", "C")}
        mg = CS.marginal_track(track("x", recs), list(recs), "f", lookback=None)
        assert all(v["hindsight"] >= -1e-12 for v in mg.values())


def test_chip_trust_skips_unmeasured_calls():
    """The trust Q's mean over the window's calls where the trace measures it (nan: not yet)."""
    fps = 62.5
    lines = []
    for k, q in enumerate(["nan", "nan", "0.4", "0.8"]):
        o = ["0"] * 12
        o[CS.X.O_TRUST] = q
        lines.append(f"C,{round((10.25 + 0.5 * k + CS.HL.ONSET_S) * fps)},0,32|" + ",".join(o))
    q = CS.chip_trust(lines, [10.0, 10.0 - 3.0], fps)
    assert q[0] == pytest.approx(0.6) and np.isnan(q[1])


def test_s1_locked_share_reads_the_locked_flag_per_call():
    """Calls every 0.5 s on the label clock (a quarter second off the window edges), S1 locked from 12 s: the window
    at 10 s holds 8 calls, 4 locked."""
    fps = CS.FPS                                             # spectral frames, whatever the harness's --fps
    assert fps == 62.5
    lines = []
    for k in range(20):
        t = 10.25 + 0.5 * k
        frame = round((t + CS.HL.ONSET_S) * fps)
        o = ["0"] * 12
        o[CS.X.O_L] = "32"                                   # a period in force throughout: not what the flag says
        o[CS.X.O_LOCKED] = "1" if t >= 12.0 else "0"
        lines.append(f"C,{frame},0,32|" + ",".join(o))
    ls = CS.s1_locked_share(lines, [10.0, 12.0, 30.0], fps)
    assert ls[0] == pytest.approx(0.5) and ls[1] == pytest.approx(1.0) and np.isnan(ls[2])


def test_causal_rule_picks_the_best_past_feature_once_a_window_has_ended():
    """starts 1 s apart, 4 s windows: window 4 is the first with a window ended by its start (window 0); before it the
    fold (the first name)."""
    n = 12
    fold = rec(np.tile(np.array([[1.0], [3.0], [0.0]]), n))
    a = rec(np.tile(np.array([[4.0], [0.0], [0.0]]), n))
    starts = [10.0 + k for k in range(n)]
    ch = CS.causal_choice({"fold": fold, "A": a}, ["fold", "A"], np.ones(n, bool), starts, None, "f")
    assert ch.tolist() == [0, 0, 0, 0] + [1] * (n - 4)


def test_causal_lookback_forgets():
    """A was best only in the first 6 windows, the fold after: with an 8 s lookback the rule returns to the fold once
    A's windows are out of reach; with no lookback A's lead lasts longer."""
    n = 30
    fa = np.array([[4.0] * 6 + [0.0] * (n - 6), [0.0] * 6 + [4.0] * (n - 6), [0.0] * n])
    ff = np.array([[2.0] * n, [2.0] * n, [0.0] * n])
    r = {"fold": rec(ff), "A": rec(fa)}
    starts = [10.0 + k for k in range(n)]
    m = np.ones(n, bool)
    short = CS.causal_choice(r, ["fold", "A"], m, starts, 8.0, "f")
    assert short[-1] == 0 and short[8] == 1
    first_fold_short = int(np.flatnonzero((short == 0) & (np.arange(n) > 4))[0])
    longer = CS.causal_choice(r, ["fold", "A"], m, starts, None, "f")
    first_fold_long = int(np.flatnonzero((longer == 0) & (np.arange(n) > 4))[0])
    assert first_fold_short < first_fold_long


def causality_violations(choose, seed: int = 0) -> int:
    """For each window k, the choice there with every window still running at k's start (or later) replaced: a causal
    rule's choice can't change. Returns how many choices changed."""
    rng = np.random.default_rng(seed)
    n = 40
    names = ["fold", "A", "B"]
    base = {nm: rec(rng.integers(0, 5, size=(3, n))) for nm in names}
    starts = [10.0 + k for k in range(n)]
    m = np.ones(n, bool)
    ch0 = choose(base, names, m, starts)
    bad = 0
    for k in range(5, n):
        late = np.asarray(starts) + C.WIN_S > starts[k] + C.EPS_T
        alt = {}
        for nm in names:
            c = base[nm]["cnt"].copy()
            c[:, late] = rng.integers(0, 5, size=(3, int(late.sum())))
            if nm == "B":
                c[:, late] = np.array([[6.0], [0.0], [0.0]])   # B perfect wherever the future is changed
            alt[nm] = rec(c, base[nm]["draws"])
        bad += int(choose(alt, names, m, starts)[k] != ch0[k])
    return bad


def test_causal_rule_reads_no_window_still_running():
    for lb in CS.LOOKBACKS_S:
        assert causality_violations(lambda r, n, m, s, lb=lb: CS.causal_choice(r, n, m, s, lb, "f")) == 0


def test_mutant_causal_rule_reading_running_windows_fails(monkeypatch):
    monkeypatch.setattr(CS, "PAST_RULE", "overlap")
    assert causality_violations(lambda r, n, m, s: CS.causal_choice(r, n, m, s, 16.0, "f")) > 0


def test_mutant_hindsight_passed_off_as_causal_fails():
    assert causality_violations(lambda r, n, m, s: CS.hindsight_choice(r, n, m, "f")) > 0


def test_ceilings_on_a_made_up_track():
    a, b = two_halves()
    t = track("x", {"fold": b, "A": a})
    c = CS.ceilings_track(t, ["fold", "A"], "f", lookbacks=(None,))
    assert c["single"]["fold"] == pytest.approx(2 / 3) and c["hindsight"] == pytest.approx(1.0)
    assert c["hindsight_share"] == {"fold": 0.5, "A": 0.5}


# --- correlation, bootstrap, cells -----------------------------------------------------------------------------------


def test_correlation_identical_opposite_and_exact():
    rng = np.random.default_rng(4)
    n = 60
    m_ = rng.integers(0, 5, size=n).astype(float)
    a = rec(np.array([m_, 4 - m_, np.zeros(n)]))
    b = rec(np.array([4 - m_, m_, np.zeros(n)]))
    c = rec(rng.integers(0, 5, size=(3, n)))
    t = track("x", {"A": a, "B": b, "C": c})
    cr = CS.correlations([t], ["A", "B", "C"])
    assert cr["r"][0][0] == pytest.approx(1.0, abs=1e-5)   # Fisher z clips |r| at 0.999999
    assert cr["r"][0][1] < -0.9
    assert cr["r"][0][2] == pytest.approx(cr["r"][2][0])
    want = np.corrcoef(CS.window_score(a, "f"), CS.window_score(c, "f"))[0, 1]
    assert cr["r"][0][2] == pytest.approx(want, abs=1e-6)


def test_block_indices_are_runs_of_consecutive_windows():
    idx = CS.block_indices(50, 8, 30, np.random.default_rng(0))
    assert idx.shape == (30, 50)
    for row in idx:
        for j in range(0, 48, 8):   # each block of 8 is consecutive
            blk = row[j:j + 8]
            assert np.array_equal(np.diff(blk), np.ones(len(blk) - 1))
    w = CS.block_weights(50, 8, 30, np.random.default_rng(0))
    assert np.allclose(w.sum(axis=1), 50)


def test_mutant_window_by_window_bootstrap_fails():
    """Resampling single windows (block 1) breaks every run: the consecutive-block test fails."""
    idx = CS.block_indices(50, 1, 30, np.random.default_rng(0))
    assert not all(np.array_equal(np.diff(r[0:8]), np.ones(7)) for r in idx)


def test_pair_cell_constant_delta_and_min_windows():
    n = 20
    a = rec(np.tile(np.array([[4.0], [0.0], [0.0]]), n))
    f = rec(np.tile(np.array([[2.0], [2.0], [0.0]]), n))
    tracks = [track("t1", {"fold": f, "A": a}), track("t2", {"fold": f, "A": a}),
              track("t3", {"fold": f, "A": a})]
    c = CS.pair_cell(tracks, "A", "fold", lambda t: np.ones(len(t["starts"]), bool), "f", boots=50)
    want = 1.0 - 8 / 12
    assert c["n"] == 3 and c["mean"] == pytest.approx(want)
    assert c["lo"] == pytest.approx(want) and c["hi"] == pytest.approx(want)
    few = CS.pair_cell(tracks, "A", "fold", lambda t: np.arange(n) < CS.MIN_WINDOWS - 1, "f", boots=50)
    assert few["n"] == 0 and few["mean"] is None


# --- stability ---------------------------------------------------------------------------------------------------------


def test_lock_state_counts_what_lock_share_counts():
    rng = np.random.default_rng(5)
    for _ in range(30):
        at = np.sort(rng.uniform(0, 60, 80))
        inside = rng.random(80) < 0.95
        matched = rng.random(80) < 0.7
        un = np.sort(rng.uniform(0, 60, 15))
        st = CS.lock_state(at, inside, matched, un)
        assert int(st.sum()) == C.lock_share(at, inside, matched, un)[0]


def test_flips_and_unlocked_stretch():
    """Anchors every 0.5 s: 6 matched, 3 missed, 6 matched: locked, unlocked, locked; 2 flips; the unlocked stretch
    runs from the first missed anchor (3.0 s) to the next locked one (4.5 s)."""
    at = np.arange(15) * 0.5
    matched = np.array([True] * 6 + [False] * 3 + [True] * 6)
    st = CS.lock_state(at, np.ones(15, bool), matched, [])
    s = CS.stability(at, np.ones(15, bool), st, (0.0, 60.0))
    assert s["flips"] == 2 and s["flips_per_min"] == pytest.approx(2.0)
    assert s["unlocked_s"] == pytest.approx([1.5])


def test_a_stray_breaks_the_lock():
    """All 8 anchors matched, a stray prediction between the 2nd and the 3rd: the first two make no run of 3."""
    at = np.arange(8) * 0.5
    st = CS.lock_state(at, np.ones(8, bool), np.ones(8, bool), [0.75])
    assert st.tolist() == [False, False] + [True] * 6


# --- conditions --------------------------------------------------------------------------------------------------------


def test_kick_precision():
    starts = [10.0, 20.0, 30.0]
    ev = [10.5, 11.0, 11.5, 12.0, 20.5]
    kicks = [10.52, 11.0, 20.8]
    kp = CS.kick_precision(starts, ev, kicks)
    assert kp[0] == pytest.approx(0.5) and kp[1] == pytest.approx(0.0) and math.isnan(kp[2])


def test_window_conditions():
    starts = [10.0, 11.0, 30.0, 50.0]
    at = np.concatenate([np.arange(10, 15, 0.5), [30.0, 32.0], np.arange(50, 54, 0.25)])
    nan = math.nan
    c = CS.window_conditions(starts, at, 0.5, [30.0], t1=[0.8, 0.2, nan, 1.0], t2=[0.5, 0.1, 0.3, nan],
                             lock_share=[1.0, 0.0, 0.6, nan], kick_prec=[0.9, 0.1, nan, 0.5], fotf=False)
    assert c["period"] == ["period right", "period wrong", "", "period right"]
    assert c["T2"] == ["phase stable", "phase unstable", "phase stable", ""]
    assert c["lock"] == ["S1 lock", "no lock", "S1 lock", ""]
    assert c["kicks"] == ["kicks clean", "bass-heavy", "", "kicks clean"]
    # anchors per beat (0.5 s): 8 in 4 s = 1.0 medium; window 2: 2 anchors / 8 beats sparse; window 3: 16 / 8 dense
    assert c["density"] == ["medium", "medium", "sparse", "dense"]
    # window 2's centre (32) is 2 s after the entry at 30; window 3's (52) 22 s after
    assert c["relock"] == ["steady", "steady", "relock 0-8 s", "relock 8-30 s"]
    assert c["4otf"] == ["not 4otf"] * 4


def test_drumless_window():
    c = CS.window_conditions([10.0], np.array([20.0]), 0.5, [], [1.0], [1.0], [1.0], [1.0], True)
    assert c["relock"] == ["drumless"] and c["density"] == ["sparse"]


# --- the audio shift, the registry, the restored readers --------------------------------------------------------------


def test_shift_pcm(tmp_path):
    src = tmp_path / "a.pcm"
    x = np.arange(1, 1001, dtype="<i2")
    x.tofile(src)
    assert CS.shift_samples(0.25) == 64 and CS.shift_samples(-0.5) == -128
    s = CS.shift_pcm(src, tmp_path / "b.pcm", 64)
    y = np.fromfile(tmp_path / "b.pcm", dtype="<i2")
    assert s == pytest.approx(0.004) and len(y) == 1064 and not y[:64].any() and np.array_equal(y[64:], x)
    s = CS.shift_pcm(src, tmp_path / "c.pcm", -128)
    y = np.fromfile(tmp_path / "c.pcm", dtype="<i2")
    assert s == pytest.approx(-0.008) and np.array_equal(y, x[128:])


def test_the_brief_features_are_registered():
    want = {"fold", "sfold_kicks", "sfold_kicks_ng", "sfold_onsets", "sfold_snareD", "sfold_pump", "1x", "1x_ng",
            "1x_slot", "1x_pump", "fold_pf", "fold_H2", "1x_H2", "fold_int", "cc_chosen", "ps_table", "ps_chosen",
            "1x_snareD", "ps_table_snareD", "cc_snareD", "oracle"}
    assert want <= set(CS.FEATURES)
    assert next(iter(CS.FEATURES)) == CS.BASE
    assert "oracle" not in CS.candidates(CS.FEATURES)


def test_a_variant_plugs_in_with_one_function():
    try:
        @CS.feature("test_variant", lag="kick", group="test", doc="a test")
        def _(ctx):
            return [(1.0, 0.5, np.ones(4, bool))]
        assert CS.FEATURES["test_variant"].fn(None)[0][:2] == (1.0, 0.5)
        assert "test_variant" in CS.candidates(CS.FEATURES)
        with pytest.raises(ValueError):
            CS.feature("test_variant", lag="kick", group="test", doc="again")(lambda c: [])
        with pytest.raises(ValueError):
            CS.feature("test_bad_lag", lag="beat", group="test", doc="bad")
    finally:
        CS.FEATURES.pop("test_variant", None)


def test_read_restored_dump(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("100,0.5,32,1,4|1000|1010|0010|0.5,2,1,0,1,0.7,0.6\n"
                 "132,0.25,32,0,0||||nan,1,0,-1,1,nan,nan\n")
    rows = CS.read_restored_dump(p)
    assert [r["frame"] for r in rows] == [100, 132] and rows[0]["nb"] == 4 and not rows[1]["active"]
    assert rows[0]["masks"]["cc_chosen"].tolist() == [True, False, False, False]
    assert rows[0]["masks"]["ps_chosen"].tolist() == [False, False, True, False]
    assert rows[1]["fields"] == ["nan", "1", "0", "-1", "1", "nan", "nan"]
    m = CS.restored_masks(rows)
    assert m["ps_table"][0][0] == pytest.approx(C.report_start(100, 0.5)) and m["ps_table"][0][1] == pytest.approx(
        32 / 62.5)
    assert m["ps_table"][1][2].tolist() == [False]                      # S3 off: an empty prediction
    bad = tmp_path / "bad.csv"
    bad.write_text("100,0.5,32,1,4|100|1010|0010|0.5,2,1,0,1,0.7,0.6\n")
    with pytest.raises(ValueError):
        CS.read_restored_dump(bad)


def c_line(frame, o12, extra=(), ke=(0,) * 8, new=False):
    """A signals-trace C line: the mirror's 12 outputs, then (pre-#402) the 7 removed fields, then the kick evidence."""
    o = [str(x) for x in o12] + ([] if new else [str(x) for x in extra]) + [str(x) for x in ke]
    return f"C,{frame},0,32|" + ",".join(o)


F3 = [["0.5", "1", "1", "0", "1", "0.7", "0.6"], ["0.6", "2", "2", "1", "2", "0.8", "0.6"],
      ["0.7", "2", "2", "1", "2", "0.9", "0.6"]]


def test_pre402_compare_stops_where_the_inputs_differ():
    """The removed fields are compared while the structures' inputs agree; the first call where they differ ends the
    comparison (the fixes since #402 change some cycles) and says what differed. Outputs they don't read may differ."""
    o = list(range(12))
    old = [c_line(10, o, F3[0]), c_line(42, o, F3[1]), c_line(74, o, F3[2])]
    new = [c_line(10, o, new=True), c_line(42, o, new=True), c_line(75, o, new=True)]   # the third call differs
    r = CS.pre402_compare(old, new, F3)
    assert r["compared"] == 2 and r["calls"] == 3 and not r["mismatch"] and r["stopped"] == {"call": 2,
                                                                                             "differs": ["call"]}
    o2 = o[:5] + [99] + o[6:]                                           # S3's repPred differs at the second call
    r = CS.pre402_compare(old, [c_line(10, o, new=True), c_line(42, o2, new=True), c_line(74, o, new=True)], F3)
    assert r["compared"] == 1 and r["stopped"]["differs"] == ["rep_pred"]
    o3 = o[:10] + [99] + o[11:]                                         # the trust Q: not an input, no stop
    r = CS.pre402_compare(old, [c_line(10, o3, new=True), c_line(42, o3, new=True), c_line(74, o3, new=True)], F3)
    assert r["compared"] == 3 and r["stopped"] is None
    r = CS.pre402_compare(old, [c_line(10, o, new=True), c_line(42, o, new=True, ke=(1,) * 8),
                                c_line(74, o, new=True)], F3)
    assert r["compared"] == 1 and r["stopped"]["differs"] == ["kick_evidence"]
    wrong = [F3[0], ["0.6", "1", "2", "1", "2", "0.8", "0.6"], F3[2]]
    r = CS.pre402_compare(old, [c_line(f, o, new=True) for f in (10, 42, 74)], wrong)
    assert r["compared"] == 3 and [m[0] for m in r["mismatch"]] == [1]


def test_mutant_late_fields_fail():
    o = list(range(12))
    old = [c_line(10, o, F3[0]), c_line(42, o, F3[1])]
    new = [c_line(10, o, new=True), c_line(42, o, new=True)]
    assert not CS.pre402_compare(old, new, F3[:2])["mismatch"]
    assert CS.pre402_compare(old, new, F3[:2], late=1)["mismatch"]
    same = [F3[0], F3[0], F3[0]]                          # fields that never change: the mutant can't be caught
    old3 = [c_line(f, o, x) for f, x in zip((10, 42, 74), same)]
    new3 = [c_line(f, o, new=True) for f in (10, 42, 74)]
    r = CS.pre402_compare(old3, new3, same, late=1)
    assert r["compared"] == 3 and not r["mismatch"]       # the last call's index runs past the dump: not a mismatch


def test_flicker_counts_changes_at_an_unchanged_period():
    m = lambda *b: np.isin(np.arange(4), b)                         # noqa: E731
    cyc = [(0.0, 1.0, m(0)), (1.0, 1.0, m(0)), (2.0, 1.01, m(0, 2)), (3.0, 1.5, m(1)), (4.5, 1.5, m(1))]
    assert CS.flicker(cyc) == pytest.approx(1 / 3)                  # 3 comparable pairs (1.0 -> 1.5 isn't), 1 change
    assert CS.flicker(cyc[:1]) is None
    assert CS.flicker([(0.0, 1.0, m(0)), (1.0, 1.0, np.isin(np.arange(8), [0]))]) is None   # other bin counts


def test_read_pl_dump(tmp_path):
    p = tmp_path / "pl.csv"
    p.write_text("100,32,32,8,0,0,0,0|\n132,32,32,8,1,3,4,0|0,4\n")
    c = CS.read_pl_dump(p)
    assert [x["lock"] for x in c] == [False, True] and c[1]["hits"] == 3 and c[1]["n"] == 4
    assert not c[0]["mask"].any() and np.flatnonzero(c[1]["mask"]).tolist() == [0, 4] and len(c[1]["mask"]) == 8
    s, per, mask = CS.pl_masks(c)[1]
    assert s == pytest.approx((132 - 32) / 62.5) and per == pytest.approx(32 / 62.5)
    calls = [(0, 100, 32.0000004, 32.0000004), (5, 132, 32.0000004, 32.0000004)]
    s2, per2, _ = CS.pl_masks(c, calls)[1]
    assert s2 == (132 - 32.0000004) / 62.5 and per2 == 32.0000004 / 62.5      # the trace's precision
    with pytest.raises(ValueError):
        CS.pl_masks(c, [(0, 100, 32.0, 32.0), (5, 133, 32.0, 32.0)])


# --- the snare memory rows and the group marginals (plan 4.28, 7 items 5 and 8) ---------------------------------------


def test_snare_memory_rows_are_registered_and_the_references_stay_out_of_the_pool():
    forms = {"1x_snareD", "ps_table_snareD", "cc_snareD"}
    refs = {"1x_high", "ps_table_high", "cc_high", "1x+cc_snareD", "1x+1x_snareD", "K+cc_snareD"}
    assert forms | refs <= set(CS.FEATURES)
    assert forms <= set(CS.pool(CS.FEATURES)) and not refs & set(CS.pool(CS.FEATURES))
    assert refs <= set(CS.candidates(CS.FEATURES))          # label-free: scored and paired, just not pooled
    assert {CS.FEATURES[n].lag for n in forms} == {"candidate"}   # snare D's events sit at their candidate frames
    for a, b in list(CS.SNARE_PRIMARY.values()) + list(CS.SNARE_SECONDARY.values()):
        assert a in CS.FEATURES and b in CS.FEATURES


def test_families_partition_the_pool():
    """Every pool feature in exactly one family, and every family name a registered pool feature."""
    pl = CS.pool(CS.FEATURES)
    members = [n for v in CS.FAMILIES.values() for n in v]
    assert sorted(members) == sorted(pl)
    assert len(members) == len(set(members))


def test_union_masks_on_the_common_grid():
    a = [(1.0, 2.0, np.isin(np.arange(8), [0, 4]))]
    b = [(1.0, 2.0, np.isin(np.arange(3), [1]))]
    (s, p, u), = CS.union_masks(a, b)
    assert (s, p) == (1.0, 2.0) and len(u) == 24 and np.flatnonzero(u).tolist() == [0, 8, 12]
    assert C.place(s, p, np.flatnonzero(u), len(u)).tolist() == pytest.approx([1.0, 1 + 2 / 3, 2.0])
    with pytest.raises(ValueError):
        CS.union_masks(a, [(1.5, 2.0, b[0][2])])
    with pytest.raises(ValueError):
        CS.union_masks(a, a + a)


def _dup(r):
    return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in r.items()}


def test_group_marginal_removes_the_whole_family():
    """A and its duplicate A2 in family X, B (the fold) in family Y: leaving A out alone costs nothing (A2 covers it),
    the family X out costs what A brings (the oracle's mean per-window PL 1 -> 1/2); X alone and Y alone 1/2 each, the
    two together 1: complementarity 1/2. A third family Z holding another copy of A adds nothing beside X."""
    a, b = two_halves()
    t = track("x", {"fold": b, "A": a, "A2": _dup(a), "A3": _dup(a)})
    fams = {"Y": ["fold"], "X": ["A", "A2"], "Z": ["A3"]}
    g = CS.group_marginal_track(t, fams, "f", lookback=None)
    assert g["full"]["hindsight"] == pytest.approx(1.0)
    assert g["removed"]["X"]["hindsight"] == pytest.approx(0.0)          # Z's copy of A remains
    assert g["alone"]["X"]["hindsight"] == pytest.approx(0.5) and g["alone"]["Y"]["hindsight"] == pytest.approx(0.5)
    assert g["pair"]["Y + X"] == pytest.approx(0.5) and g["pair"]["X + Z"] == pytest.approx(0.0)
    g2 = CS.group_marginal_track(t, {"Y": ["fold"], "X": ["A", "A2", "A3"]}, "f", lookback=None)
    assert g2["removed"]["X"]["hindsight"] == pytest.approx(0.5)
    assert g2["removed"]["X"]["hindsight_micro"] == pytest.approx(1 / 3)
    assert CS.marginal_track(t, ["fold", "A", "A2", "A3"], "f", lookback=None)["A"]["hindsight"] == pytest.approx(0.0)


def test_mutant_leave_one_out_passed_off_as_group_removal_fails(monkeypatch):
    """A family removal that drops only one member (the leave-one-out row) reads 0 where the family brings 1/2."""
    a, b = two_halves()
    t = track("x", {"fold": b, "A": a, "A2": _dup(a)})
    fams = {"Y": ["fold"], "X": ["A", "A2"]}
    real = CS.group_marginal_track(t, fams, "f", lookback=None)
    monkeypatch.setattr(CS, "family_rest", lambda here, members: [n for n in here if n != members[0]])
    mutant = CS.group_marginal_track(t, fams, "f", lookback=None)
    assert real["removed"]["X"]["hindsight"] == pytest.approx(0.5)
    assert mutant["removed"]["X"]["hindsight"] == pytest.approx(0.0)


def test_group_marginal_uses_one_window_mask():
    """A feature that counts only some windows narrows the mask for every set alike (the ceilings' rule)."""
    a, b = two_halves()
    c = rec(cols((4, 0, 0), (4, 0, 0), (4, 0, 0), (4, 0, 0)), scored=[True, True, False, False])
    g = CS.group_marginal_track(track("x", {"fold": b, "A": a, "C": c}), {"Y": ["fold"], "X": ["A"], "W": ["C"]}, "f",
                                lookback=None)
    assert g["windows"] == 2


def _snare_tracks(n):
    return [{"track": f"t{i}", "four_on_the_floor": i % 2 == 0} for i in range(n)]


def test_snare_rows_primary_family_is_holm_over_both_rows(monkeypatch):
    """Both primary rows up on 6 of 6 tracks in both readings: each raw two-sided p is 2/64 = 0.031, Holm over the two
    rows 0.0625, so neither reads gain (a mutant without the adjustment would). On 8 of 8 (p 0.0078, Holm 0.016) both
    read gain. A row PL_u doesn't decide reads "decided by drumless stretches"."""
    monkeypatch.setattr(CS, "pair_deltas", lambda tracks, a, b, rd: {t["track"]: 0.05 for t in tracks})
    names = list(CS.FEATURES)
    six = CS.snare_rows(_snare_tracks(6), names)
    for r in six["primary"].values():
        assert r["f"]["p_two_sided"] == pytest.approx(2 / 64) and r["adj_f"] == pytest.approx(2 * 2 / 64)
        assert r["reading"].startswith("within noise")
        assert r["down"] == [] and r["non_4otf_mean_f"] == pytest.approx(0.05)
    eight = CS.snare_rows(_snare_tracks(8), names)
    assert all(r["reading"] == "gain" for r in eight["primary"].values())
    sec = eight["secondary"]
    assert len(sec) == len(CS.SNARE_SECONDARY)
    assert all("gain" not in r["reading"]["f"] and "BH q" in r["reading"]["f"] for r in sec.values())
    monkeypatch.setattr(CS, "pair_deltas",
                        lambda tracks, a, b, rd: {t["track"]: (0.05 if rd == "f" else (-1) ** i * 0.05)
                                                  for i, t in enumerate(tracks)})
    mixed = CS.snare_rows(_snare_tracks(8), names)
    assert all(r["reading"] == "decided by drumless stretches" for r in mixed["primary"].values())


def test_snare_rows_need_their_features():
    assert CS.snare_rows(_snare_tracks(3), [n for n in CS.FEATURES if n != "cc_snareD"]) is None


def test_vote_rows_screen_rule_and_holm(monkeypatch):
    """Plan 4.29: both candidates against K_snare, Holm over the two; a candidate goes to the box only when both of its
    means are above K_snare's."""
    up = {("V_eq", "f"): 0.05, ("V_eq", "u"): 0.05, ("V_share", "f"): 0.05, ("V_share", "u"): -0.01}
    monkeypatch.setattr(CS, "pair_deltas", lambda tracks, a, b, rd: {t["track"]: up[b, rd] for t in tracks})
    v = CS.vote_rows(_snare_tracks(6), list(CS.FEATURES))
    assert [(r["a"], r["b"]) for r in v["primary"].values()] == [("K_snare", "V_eq"), ("K_snare", "V_share")]
    assert all(r["adj_f"] == pytest.approx(4 / 64) for r in v["primary"].values())
    assert v["to_the_box"] == ["V_eq"]
    assert any("to the box: V_eq" in ln for ln in CS.report_vote(v))
    assert CS.vote_rows(_snare_tracks(3), ["fold", "K_snare", "V_eq"]) is None
    assert not {"V_eq", "V_share"} & set(CS.pool(list(CS.FEATURES)))


def test_read_pl_dump_reads_the_votes_weights(tmp_path):
    p = tmp_path / "pl.csv"
    p.write_text("10,1,4,4,1,3,5,0|0,2\n14,1,4,4,0,3,5,0||0.1,0.2,0.3,0.4\n")
    a, b = CS.read_pl_dump(p)
    assert a["mask"].tolist() == [True, False, True, False] and a["w"] is None
    assert not b["mask"].any() and b["w"] == [0.1, 0.2, 0.3, 0.4]


def _sig_line(kind, frame, outs, ke):
    return f"{kind},{frame},0,32|" + ",".join(str(x) for x in outs) + "," + ",".join(str(x) for x in ke)


def test_s3_source_differs_lets_only_s3s_own_outputs_move(tmp_path):
    outs = list(range(12))
    ke = [1, 2, 3, 4, 5, 6, 7, 8]
    base = {k: tmp_path / f"base_{k}" for k in CS.S3_SAME_FILES + ("vote",)}
    for p in base.values():
        p.write_text("x\n")
    files = {k: tmp_path / f"var_{k}" for k in base}
    for p in files.values():
        p.write_text("x\n")
    bs, vs = tmp_path / "bsig", tmp_path / "vsig"
    bs.write_text(_sig_line("C", 10, outs, ke) + "\n")

    def moved(o=outs, k=ke, kind="C", frame=10, ev="snare"):
        vs.write_text(_sig_line(kind, frame, o, k) + "\n")
        return CS.s3_source_differs(bs, vs, base, files, ev)
    own = list(outs)
    for j in (X_REP, X_REPN, X_PEAK, X_AGREE, X_AGREE_L, X_TRUST):
        own[j] = 99
    assert moved(own) == []                                   # S3's, S2's and the trust Q's outputs may move
    for j in CS.S3_SAME_FIELDS:
        o = list(outs)
        o[j] = 99
        assert moved(o) == ["S1 or the event totals"]
    assert moved(k=ke[:-1] + [9]) == ["kick evidence"]
    assert moved(frame=11) == ["trace inputs"]
    files["vote"].write_text("y\n")
    assert moved() == [] and moved(ev="high") == ["vote"]     # the vote reads the snare events only under "snare"
    files["pl"].write_text("y\n")
    assert moved() == ["pl"]


X_REP, X_REPN, X_PEAK, X_AGREE, X_AGREE_L, X_TRUST = _X.O_REP, _X.O_REPN, _X.O_PEAK, _X.O_AGREE, _X.O_AGREE_L, _X.O_TRUST
