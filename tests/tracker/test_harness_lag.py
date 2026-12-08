"""Known-answer tests for harness_lag.py: the studies score the reviews at the harness's known detection lag, with the
search as a cross-check only (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.0 and 10 item 7).
"""

import inspect
import re
import textwrap
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C
import harness_lag as HL

HERE = Path(__file__).resolve().parent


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


def test_confidence_study_detection_lag_takes_the_known_lag():
    """confidence_study.detection_lag (the studies' entry point) on the two-peak case, through DrumLabels."""
    from blinky_scoring.types import DrumLabels
    det, ref, dur = two_peaks()
    det = det + C.WARMUP_S
    labels = DrumLabels(list(ref[::2] + C.WARMUP_S), list(ref[1::2] + C.WARMUP_S), [])
    chk = C.detection_lag(det, labels, dur + C.WARMUP_S, HL.ONSET_S, "two peaks")
    assert chk.lag_s == HL.ONSET_S and chk.ambiguous and chk.disagrees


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


# --- every study that scores the reviews takes its lag from harness_lag ----------------------------------------------

# Studies that still estimate a lag themselves, and why that isn't this search on the reviews' picked onsets or events.
NOT_KNOWN_LAG = {
    "snare_stage_a_study.py": "its candidates (stage A's own detector) re-centred by the median offset (refine_lag)",
    "snare_stage_b_study.py": "stage A's prepare",
    "frame_phase_study.py": "every corpus track, against kick_weighted labels where there is no review",
    "pattern_bias_study.py": "every corpus track, against kick_weighted labels where there is no review",
}
REVIEW_STUDIES = {
    "confidence_study.py": "HL.ONSET_S", "drum_errors_study.py": "HL.ONSET_S", "diagnostics_study.py": "HL.ONSET_S",
    "pattern_loss_study.py": "HL.ONSET_S", "phase2_study.py": "HL.ONSET_S", "trust_study.py": "HL.ONSET_S",
    "pattern_sequence_study.py": "HL.KICK_EVENT_S", "ducking_study.py": "HL.KICK_EVENT_S",
    "cycle_choice_study.py": "HL.KICK_EVENT_S", "tatum_study.py": "HL.ONSET_S",
    "snare_stage_d_study.py": "HL.CANDIDATE_S", "snare_memory_study.py": "HL.CANDIDATE_S",
    "before_after_study.py": "HL.ONSET_S",
}
SEARCH = re.compile(r"score_drums\(|estimate_lag\(|\.lag_ms or 0")


def test_review_studies_take_the_known_lag():
    for name, const in REVIEW_STUDIES.items():
        src = (HERE / name).read_text()
        assert const in src, f"{name} doesn't use {const}"
        assert not SEARCH.search(src), f"{name} searches a lag itself: {SEARCH.search(src).group(0)}"


def test_no_other_study_searches_a_lag():
    for p in sorted(HERE.glob("*_study.py")):
        if p.name in NOT_KNOWN_LAG or p.name in REVIEW_STUDIES:
            continue
        m = SEARCH.search(p.read_text())
        assert not m, f"{p.name} searches a lag itself ({m.group(0)}): take harness_lag's known lag"


def snare_event_lags(sources: dict[str, str]) -> list[tuple[str, int, str]]:
    """(file, line, the known lag passed) of every harness_lag.known call on snare events (its `what` names them) in
    the given study sources."""
    import ast
    out = []
    for name, src in sources.items():
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            fname = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if fname == "known" and len(node.args) >= 5 and "snare event" in ast.unparse(node.args[4]):
                out.append((name, node.lineno, ast.unparse(node.args[3])))
    return out


def check_snare_events_on_the_frame_clock(sources: dict[str, str]) -> list[tuple[str, int, str]]:
    """The calls that place the chip's snare events (frame-clock events: RhythmSignals' frame / 62.5) at any lag but
    harness_lag.CANDIDATE_S."""
    return [c for c in snare_event_lags(sources) if c[2] != "HL.CANDIDATE_S"]


STUDY_SOURCES = {p.name: p.read_text() for p in sorted(HERE.glob("*_study.py"))}


def test_snare_events_sit_at_the_frame_clocks_lag():
    """Every study places the chip's snare events at harness_lag.CANDIDATE_S, the frame clock's known lag, as
    snare_memory_study does (plan 10 item 7; the subframe, phase-filter and tatum studies used ONSET_S, the rows'
    clock, until 2026-12-08). The four studies that score them are all found."""
    found = {c[0] for c in snare_event_lags(STUDY_SOURCES)}
    assert {"snare_memory_study.py", "subframe_study.py", "phase_filter_study.py", "tatum_study.py"} <= found, found
    assert not check_snare_events_on_the_frame_clock(STUDY_SOURCES)


@pytest.mark.parametrize("study", ["subframe_study.py", "phase_filter_study.py", "tatum_study.py"])
def test_mutant_snare_events_at_the_onset_lag_fail(study):
    """The old placement (ONSET_S, the rows' clock) is caught in each study that had it."""
    src = dict(STUDY_SOURCES)
    src[study] = src[study].replace("HL.CANDIDATE_S", "HL.ONSET_S")
    assert [c[0] for c in check_snare_events_on_the_frame_clock(src)] == [study]


def test_every_detection_lag_call_passes_a_known_lag():
    """confidence_study.detection_lag (and pattern_loss_study's wrapper) take the known lag as their 4th argument: a
    study still calling the old three-argument form (the search's lag) is caught here, not at run time."""
    import ast
    bad = []
    for p in sorted(HERE.glob("*_study.py")):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if name == "detection_lag" and len(node.args) < 4 and "known_s" not in {k.arg for k in node.keywords}:
                    bad.append(f"{p.name}:{node.lineno}")
    assert not bad, f"detection_lag without a known lag: {bad}"
