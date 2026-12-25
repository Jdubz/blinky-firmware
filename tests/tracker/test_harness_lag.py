"""Known-answer tests for harness_lag.py: the reviews are scored at the harness's known detection lag, with the search
as a cross-check only (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.0 and 10 item 7).
"""

import inspect
import textwrap

import numpy as np
import pytest

import harness_lag as HL


def labels_spread(n=118, seed=5):
    """Hits 400-700 ms apart, irregular: no lag a beat away can reuse a pairing (sorted, s)."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.uniform(0.4, 0.7, n)) + 1.0


def two_peaks():
    """techno-minimal-01's case: half the hits detected 10 ms early, the other half 220 ms late, 59 against 58, so the
    search's match count has two peaks McNemar can't tell apart and its 0 ms prior takes -10 ms."""
    ref = labels_spread()
    a, b = ref[::2], ref[1::2]
    det = np.sort(np.r_[a - 0.010, b[:58] + 0.220])
    return det, ref, float(ref[-1] + 1.0)


# --- known answers -----------------------------------------------------------------------------------------------------


def check_known_lag_is_used_exactly(known=HL.known):
    """Detections exactly the known lag late: that lag, exactly, and the search agrees."""
    ref = labels_spread()
    chk = known(ref + HL.ONSET_S, ref, float(ref[-1] + 1.0), HL.ONSET_S, "exact")
    assert chk.lag_s == HL.ONSET_S
    assert chk.search_s == pytest.approx(HL.ONSET_S, abs=0.002)
    assert not chk.disagrees and not chk.ambiguous


def check_ambiguous_two_peaks_take_the_known_lag(known=HL.known):
    """The search is ambiguous and its prior picks -10 ms: the known lag is used, and the disagreement flagged."""
    det, ref, dur = two_peaks()
    chk = known(det, ref, dur, HL.ONSET_S, "two peaks")
    assert chk.ambiguous
    assert chk.search_s == pytest.approx(-0.010, abs=0.003)          # the old answer: the prior's side
    assert chk.runner_up_s == pytest.approx(0.220, abs=0.005)
    assert chk.lag_s == HL.ONSET_S
    assert chk.disagrees


def check_an_unambiguous_search_never_replaces_the_known_lag(known=HL.known):
    """Every detection 80 ms late, so the search is clear (80 ms): still scored at the known lag, flagged."""
    ref = labels_spread()
    chk = known(ref + 0.080, ref, float(ref[-1] + 1.0), HL.ONSET_S, "clear")
    assert not chk.ambiguous
    assert chk.search_s == pytest.approx(0.080, abs=0.002)
    assert chk.lag_s == HL.ONSET_S
    assert chk.disagrees


def check_no_lag_from_the_music_is_flagged(known=HL.known):
    """Detections nowhere near a hit: the search gives none; the known lag is used and the run is flagged."""
    ref = labels_spread()
    chk = known(np.array([0.5, 0.6]), ref, float(ref[-1] + 1.0), HL.ONSET_S, "none")
    assert chk.search_s is None
    assert chk.lag_s == HL.ONSET_S
    assert chk.disagrees


CHECKS = [check_known_lag_is_used_exactly, check_ambiguous_two_peaks_take_the_known_lag,
          check_an_unambiguous_search_never_replaces_the_known_lag, check_no_lag_from_the_music_is_flagged]


@pytest.mark.parametrize("check", CHECKS, ids=lambda f: f.__name__[6:])
def test_known_answer(check):
    check()


def test_the_two_peak_case_is_what_the_old_search_chose():
    """The fixture reproduces the bug: blinky_scoring's search alone (what the studies used) lands on -10 ms."""
    det, ref, dur = two_peaks()
    est = HL._search(det, ref, dur)
    assert est.ambiguous and est.lag_ms == pytest.approx(-10.0, abs=3.0)


def test_a_disagreement_is_printed(capsys):
    det, ref, dur = two_peaks()
    HL.known(det, ref, dur, HL.ONSET_S, "techno-minimal-01 onsets")
    out = capsys.readouterr().out
    assert "lag check, techno-minimal-01 onsets" in out and "ambiguous" in out and "23.7 ms" in out


def test_an_agreement_prints_nothing(capsys):
    ref = labels_spread()
    HL.known(ref + HL.ONSET_S, ref, float(ref[-1] + 1.0), HL.ONSET_S, "exact")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("shift, flagged", [(0.015, False), (-0.015, False), (0.030, True), (-0.030, True)])
def test_the_disagreement_threshold(shift, flagged):
    """DISAGREE_S (20 ms): the calibration's per-track spread (up to 10.5 ms) passes; 30 ms off is flagged."""
    ref = labels_spread()
    chk = HL.known(ref + HL.ONSET_S + shift, ref, float(ref[-1] + 1.0), HL.ONSET_S, "shift")
    assert chk.disagrees is flagged and chk.lag_s == HL.ONSET_S


def test_as_dict_round_trips():
    det, ref, dur = two_peaks()
    chk = HL.known(det, ref, dur, HL.ONSET_S, "x")
    back = HL.LagCheck.from_dict(chk.as_dict(), "x")
    assert back.lag_s == pytest.approx(chk.lag_s, abs=5e-5) and back.disagrees == chk.disagrees
    assert back.ambiguous == chk.ambiguous and back.search_s == pytest.approx(chk.search_s, abs=5e-5)


def test_summary_flags_a_stale_known_lag_and_lists_disagreements():
    def c(what, search, amb=False):
        return HL.LagCheck(what, HL.ONSET_S, search, amb, None, search is None or abs(search - HL.ONSET_S) > HL.DISAGREE_S)
    fresh = [c("a", 0.022), c("b", 0.025), c("c", 0.024), c("d", -0.010, True)]
    lines = HL.summary(fresh)
    assert "median over the 3 unambiguous tracks 24.0 ms" in lines[0] and "STALE" not in lines[0]
    assert "d -10.0 ms (ambiguous)" in lines[1]
    stale = [c("a", 0.031), c("b", 0.030), c("c", 0.032)]
    assert "STALE" in HL.summary(stale)[0]
    assert len(HL.summary(stale)) == 1                           # nothing over DISAGREE_S


def test_searched_is_the_search_and_refuses_no_lag():
    ref = labels_spread()
    assert HL.searched(ref + 0.011, ref, float(ref[-1] + 1.0), "synthetic") == pytest.approx(0.011, abs=0.002)
    with pytest.raises(ValueError, match="no lag"):
        HL.searched(np.array([0.5, 0.6]), ref, float(ref[-1] + 1.0), "synthetic")


def test_the_known_lags_are_the_calibration_medians():
    """The constants are the medians the docstring derives (drum_errors run 47318408887, ducking run 47391929368)."""
    onsets = [22.036, 21.044, 27.819, 28.989, 29.184, 26.816, 21.560, 23.994, 27.109, 23.370, 22.603, 20.0, 26.139,
              22.465]                                            # the 14 reviews other than techno-minimal-01
    kick_events = [17.5, 16.9, 24.9, 23.5, 32.2, 17.2, 22.4, 18.0, 18.7, 16.0, 22.6, 22.8, 25.6, 21.7, 19.0]
    assert HL.ONSET_S == pytest.approx(round(float(np.median(onsets)), 1) / 1000.0, abs=1e-12)
    assert HL.KICK_EVENT_S == pytest.approx(round(float(np.median(kick_events)), 1) / 1000.0, abs=1e-12)
    # the nRF52840's snare events (frame clock) against the human snares, snare_memory run 47782416278
    candidates = [13.6, 12.7, 18.5, 18.4, 21.2, 15.5, 17.5, 16.8, 16.8, 17.4, 15.9, 16.7, 13.7, 15.6, 12.5]
    assert HL.CANDIDATE_S == pytest.approx(round(float(np.median(candidates)), 1) / 1000.0, abs=1e-12)


# --- mutation checks (plan 3.3): each wrong variant of `known` fails a known-answer check ------------------------------


def mutate(edits):
    """`known` recompiled with the cross-check it reports through (cross_check, shared with T3's offset check since
    2026-12-05), each (old, new) edit applied once across the two."""
    src = textwrap.dedent(inspect.getsource(HL.known)) + "\n\n" + textwrap.dedent(inspect.getsource(HL.cross_check))
    for old, new in edits:
        assert src.count(old) == 1, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(HL))
    exec(compile(src, "<mutant known>", "exec"), ns)
    return ns["known"]


MUTANTS = {
    # the bug itself: the search's lag used whenever it gives one
    "falls_back_to_the_search": [("lag_s=known_s,", "lag_s=known_s if search_s is None else search_s,")],
    # the search trusted when it is clear, the known lag only on a tie
    "search_when_unambiguous": [("lag_s=known_s,", "lag_s=search_s if search_s is not None and not ambiguous else known_s,")],
    # the known lag only as the search's tie-break (a prior), the old design with a better prior
    "known_as_a_prior": [("lag_s=known_s,",
                          "lag_s=(search_s if not ambiguous else known_s) if search_s is not None else known_s,")],
    # disagreement never flagged
    "no_disagreement": [("disagrees = search_s is None or abs(search_s - known_s) > DISAGREE_S", "disagrees = search_s is None")],
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_fails_a_known_answer_check(name):
    m = mutate(MUTANTS[name])
    failed = []
    for check in CHECKS:
        try:
            check(known=m)
        except AssertionError:
            failed.append(check.__name__)
    assert failed, f"mutant {name} passed every known-answer check"
