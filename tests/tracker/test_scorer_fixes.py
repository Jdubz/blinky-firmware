"""The scorer fixes of the measurement review (2026-12-07; plan sections 4.0 and 6), each with its known answer and a
must-fail mutant (plan 3.3):
  - low_quartile_ratio breaks ties by rank (a tied 0/1 signal gave inf);
  - t3_windows counts unmatched predictions by index (np.setdiff1d by value dropped duplicates from the false ones);
  - pair_index is a maximum matching (closest-first alone under-counted conflicting pairs);
  - evaluate's pooled numbers leave out tracks whose grid fits poorly (section 6's rule, now in the code);
  - a T3 pair straddling a window edge, dense and conflicting matching, and the 0.4 read threshold's cliff."""

import contextlib
import inspect
import io
import itertools
import math
import textwrap

import numpy as np
import pytest

import confidence_study as C
import cycle_choice_ref as R
import pattern_sequence_study as PS
import rhythm_xref as X
import snare_memory_study as M


def mutate(fn, *edits):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        assert old in src, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(C))
    exec(compile(src, f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


# --- low_quartile_ratio ----------------------------------------------------------------------------------------------


def lqr_checks(f) -> bool:
    try:
        s = np.arange(8.0)
        ok = np.array([0, 0, 1, 1, 1, 1, 1, 0], bool)
        assert f(s, ok) == pytest.approx(6.0)                      # the hand case: 2/2 fail low, 1/6 above
        flag = np.array([0.0] * 12 + [1.0] * 4)                    # a 0/1 flag, mostly 0: no bottom quartile exists
        okf = np.array([True] * 6 + [False] * 6 + [True] * 4)
        assert math.isnan(f(flag, okf))
        # n = 12, the quartile is ranks <= 3: the tied 0s (mean rank 1.5) are in it; the tied 1s straddle its edge
        # (ranks 3 and 4, mean 3.5) and stay out whole. Low: 2 of 2 fail; the rest: 2 of 10.
        t = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9], float)
        okt = np.array([0, 0, 0, 1] + [1] * 7 + [0], bool)
        assert f(t, okt) == pytest.approx(1 / (2 / 10))
    except AssertionError:
        return False
    return True


def test_low_quartile_ratio_ties_by_rank():
    assert lqr_checks(C.low_quartile_ratio)


def test_mutant_low_quartile_by_percentile_fails():
    m = mutate(C.low_quartile_ratio, ("lo = avg_ranks(s) <= len(s) / 4", "lo = s <= np.percentile(s, 25)"),
               ("if not lo.any() or lo.all():\n        return float(\"nan\")", ""))
    assert not lqr_checks(m)


# --- pair_index: a maximum matching ----------------------------------------------------------------------------------


def brute_max(ref, est, tol):
    best = 0
    edges = [(i, j) for i in range(len(ref)) for j in range(len(est)) if abs(ref[i] - est[j]) <= tol]
    for k in range(len(edges), 0, -1):
        for sub in itertools.combinations(edges, k):
            if len({i for i, _ in sub}) == k and len({j for _, j in sub}) == k:
                return k
    return best


def test_conflicting_pairs_are_all_matched():
    ref, est = np.array([0.0, 0.05]), np.array([0.03, 0.09])
    # closest-first takes (0.05, 0.03) at 20 ms first, which leaves 0.0 and 0.09 unmatched. Max is 2.
    p = C.pair_index(ref, est, 0.05)
    assert len(p) == 2 and sorted(p) == [(0, 0), (1, 1)]


def test_dense_matching_is_maximum_and_one_to_one():
    rng = np.random.default_rng(3)
    for _ in range(40):
        ref = np.sort(rng.uniform(0, 1.0, rng.integers(1, 7)))
        est = np.sort(rng.uniform(0, 1.0, rng.integers(1, 7)))
        p = C.pair_index(ref, est, 0.1)
        assert len({i for i, _ in p}) == len(p) == len({j for _, j in p})
        assert all(abs(ref[i] - est[j]) <= 0.1 for i, j in p)
        assert len(p) == brute_max(ref, est, 0.1)


def test_closest_pairs_still_win_when_nothing_conflicts():
    ref, est = np.array([1.0, 2.0]), np.array([0.99, 1.03, 2.04])
    assert C.pair_index(ref, est, 0.05) == [(0, 0), (1, 2)]


def test_mutant_greedy_only_fails():
    m = mutate(C.pair_index, ("for i0 in range(len(ref)):", "for i0 in range(0):"))
    assert len(m(np.array([0.0, 0.05]), np.array([0.03, 0.09]), 0.05)) == 1


# --- t3_windows: unmatched by index; a pair straddling a window edge ------------------------------------------------


def test_duplicate_predictions_count_as_false_ones():
    hits = np.array([10.5])
    pred = np.array([10.5, 10.5, 11.5, 11.5])        # two cycles predict each time; 10.5 matched once
    t3, _ = C.t3_windows(pred, (8.0, 14.0), hits, [8.0])
    # m = 1, unmatched: one 10.5 and two 11.5 = 3: F = 2 / 5
    assert t3[0] == pytest.approx(2 / 5)


def test_mutant_setdiff_by_value_fails():
    m = mutate(C.t3_windows, ("un_pred, un_act = est[~used_e], act_all[~used_a]",
                              "un_pred, un_act = np.setdiff1d(est, est[used_e]), np.setdiff1d(act_all, pair_t)"))
    t3, _ = m(np.array([10.5, 10.5, 11.5, 11.5]), (8.0, 14.0), np.array([10.5]), [8.0])
    assert t3[0] != pytest.approx(2 / 5)


def test_t3_pair_straddling_a_window_edge_is_one_hit():
    """A kick 10 ms before a window's end, predicted 20 ms late: the pair counts in the kick's window (a hit), not as
    a miss there plus a false prediction in the next window."""
    k = np.arange(8.49, 30.0, 1.0)                    # each kick 10 ms before a whole second (a window edge)
    t3, _ = C.t3_windows(k + 0.020, (8.0, 30.0), k, [8.0, 9.0, 10.0, 11.0])
    assert t3 == [1.0, 1.0, 1.0, 1.0]


# --- evaluate: the grid-fit exclusion ---------------------------------------------------------------------------------


def win(sig, t3):
    return {"T1": 1.0, "T3": t3, "T2": 0.0, "T4_precision": 0.5, "T4_kick_recall": 0.5, "x": sig}


def test_pooled_numbers_leave_out_a_poor_grid_fit():
    good = [{"track": f"g{i}", "grid_fit_12ms": 0.99,
             "windows": [win(s, t) for s, t in zip(np.linspace(0, 1, 20), [0.2] * 10 + [0.8] * 10)]} for i in range(3)]
    bad = {"track": "poor", "grid_fit_12ms": 0.90,      # inverted, and big enough to flip the pooled AUROC
           "windows": [win(s, t) for s, t in zip(np.linspace(0, 1, 200), [0.8] * 100 + [0.2] * 100)]}
    r = C.evaluate(good + [bad], ["x"])[0]
    assert r["T3_auroc"] == pytest.approx(1.0) and r["left_out_of_pool"] == ["poor"]
    assert r["T3_tracks_pos_neg"] == [3, 1]             # within-track counts still read every track
    nofit = [{k: v for k, v in tr.items() if k != "grid_fit_12ms"} for tr in good]
    assert C.evaluate(nofit, ["x"])[0]["T3_auroc"] == pytest.approx(1.0)   # no recorded fit: kept


def test_mutant_no_exclusion_fails():
    m = mutate(C.evaluate, ('allw = [w for tr in pooled_tracks(tracks) for w in tr["windows"]]',
                            'allw = [w for tr in tracks for w in tr["windows"]]'))
    good = [{"track": f"g{i}", "grid_fit_12ms": 0.99,
             "windows": [win(s, t) for s, t in zip(np.linspace(0, 1, 20), [0.2] * 10 + [0.8] * 10)]} for i in range(3)]
    bad = {"track": "poor", "grid_fit_12ms": 0.90,
           "windows": [win(s, t) for s, t in zip(np.linspace(0, 1, 200), [0.8] * 100 + [0.2] * 100)]}
    assert m(good + [bad], ["x"])[0]["T3_auroc"] < 0.9


# --- the 0.4 read threshold: a cliff between a slot hit 1 cycle in 3 and 1 in 2 ---------------------------------------

S0, P = 100.37, 29.3


def steady_run(n):
    o = (P, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    tr = [("D", [0.0], o)]
    for i in range(n):
        s = S0 + i * P
        f = math.ceil(s)
        tr.append(("C", [float(f), f - s, P], o))
    return X.Run(trace=tr, frames=None, acf=None, pats=[], rows_path=None)


def one_x_t3(every: int, n: int = 240) -> float:
    """S3's 1x on perfect evidence: a hit at 0.3 of every `every`-th cycle on a steady tracker; T3 at h = 1."""
    import cycle_choice_study as CS
    t = np.asarray([S0 + i * P + 0.3 * P for i in range(0, n, every)])
    wraps = M.choice_wraps(steady_run(n), M.constant([int(round(x)) for x in t]), P)
    with contextlib.redirect_stdout(io.StringIO()):
        tab = CS.t3_table(wraps, t / 62.5, PS.window_starts((S0 + n * P) / 62.5), 0.0, ("1x",))
    return float(np.nanmean(tab[("1x", 1)]))


def test_read_threshold_cliff():
    """p settles near the hit rate: 1/2 >= 0.4 is predicted every cycle (F = 2 (n/2) / (n + n/2) = 2/3); 1/3 < 0.4 is
    never predicted (F 0). The whole T3 of such a slot turns on which side of 0.4 its rate sits."""
    assert one_x_t3(2) == pytest.approx(2 / 3, abs=0.03)
    assert one_x_t3(3) == pytest.approx(0.0, abs=0.03)


def test_read_threshold_lowered_predicts_the_third(monkeypatch):
    """The sensitivity, measured: at 0.3 the 1-in-3 slot is predicted every cycle (F = 2 (n/3) / (n + n/3) = 1/2)."""
    monkeypatch.setattr(R, "PEAK_MIN", 0.3)
    assert one_x_t3(3) == pytest.approx(0.5, abs=0.03)


# --- offset_check names the track (the pattern-sequence and cycle-choice tables' flags said only "bar h=1") ----------


def test_offset_check_names_the_track(capsys):
    k = np.arange(10.0, 40.0, 0.5)
    tok = C.TRACK.set("techno-x")
    try:
        chk = C.offset_check(k + 0.030, (10.0, 40.0), k, "bar h=1")
    finally:
        C.TRACK.reset(tok)
    assert chk.disagrees and "techno-x bar h=1" in capsys.readouterr().out
    C.offset_check(k + 0.030, (10.0, 40.0), k, "bar h=1")      # no track set: the message as before
    assert "techno-x" not in capsys.readouterr().out


@pytest.mark.parametrize("mod", ["cycle_choice_study", "pattern_sequence_study", "kick_evidence_study",
                                 "snare_memory_study", "pumping_study", "phase_filter_study", "tatum_study"])
def test_every_table_study_sets_the_track(mod):
    import importlib
    m = importlib.import_module(mod)
    assert "@C.names_track()" in inspect.getsource(m.study_track)


def test_names_track_resets_after_the_call():
    @C.names_track("synthetic {}")
    def f(name):
        return C.TRACK.get()
    assert f("A1") == "synthetic A1" and C.TRACK.get() == ""
    with pytest.raises(ZeroDivisionError):
        C.names_track()(lambda name: 1 / 0)("x")
    assert C.TRACK.get() == ""
