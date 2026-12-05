"""L0 tests of the study-vs-chip S1 comparison (rhythm_xref.chip_decisions, study_decisions, compare_decisions;
lock_parity_study), no harness: hand-built traces and study results with known differences, and the wrong variants
the comparison must catch (plan 3.3)."""

import math

import pytest

import lock_parity_study as LP
import rhythm_xref as X

NAN = math.nan


def out(L=0.0, locked=0, rep=NAN, kicks=0):
    """A traced output tuple (rhythm_signals_ref.parse_trace order)."""
    return (L, locked, NAN, NAN, NAN, rep, NAN, NAN, 0, kicks, NAN, 0)


def trace_case():
    """Frames 0..399; kick events at 10, 50 and 300; cycles at 100, 130, 160, 190, 220 (the two at 190 and 220 score
    repPred < 0); decisions every 50 frames from 60, today's period 30, the lock 30 after the first."""
    tr, kicks, k = [], {10, 50, 300}, 0
    reps = {100: NAN, 130: 0.5, 160: 0.4, 190: -0.2, 220: -0.1}
    for fr in range(400):
        k += fr in kicks
        tr.append(("F", [fr, 0.0, 0.0, 0.0], out(30.0 if fr > 60 else 0.0, int(fr > 60), kicks=k)))
        if fr in reps:
            tr.append(("C", [fr, 0.0, 30.0], out(30.0, 1, rep=reps[fr], kicks=k)))
        if fr >= 60 and fr % 50 == 10:
            tr.append(("D", [fr, 30.0, 30, 30, 30, 0.5, 0.5, 0.5], out(30.0, 1, kicks=k)))
    return X.Run(trace=tr, frames=None, acf=None, pats=[], rows_path=None)


def test_chip_decisions_known_answer():
    d = X.chip_decisions(trace_case())
    assert [x["frame"] for x in d] == [60, 110, 160, 210, 260, 310, 360]
    # evidence: a kick at most 125 frames back (50 -> up to 175; 300 -> 300..425)
    assert [x["evidence"] for x in d] == [True, True, True, False, False, True, True]
    # re-open: evidence and the last two ended cycles scored < 0 (190, 220: from 220 on)
    assert [x["reopen"] for x in d] == [False, False, False, False, False, True, True]
    assert [x["bounds"] for x in d] == [0, 1, 2, 1, 1, 0, 0]
    assert all(x["L"] == 30.0 for x in d)


def test_study_decisions_counts_reports_since_the_previous_decision():
    sig = {"dec": [{"t": t, "g": 30.0, "L": 30.0, "events": True, "reopen": False, "reports_before": n}
                   for t, n in ((0.96, 0), (1.76, 1), (2.56, 3), (3.36, 4))]}
    d = X.study_decisions(sig)
    assert [x["frame"] for x in d] == [60, 110, 160, 210]
    assert [x["bounds"] for x in d] == [0, 1, 2, 1]


def test_reports_of_a_trace():
    """reports_of: each C call's (frame, back, period) and the decisions before it, as phase2_study.tracker_reports."""
    r = X.reports_of(trace_case())
    assert [x[0] for x in r] == [100, 130, 160, 190, 220]
    assert [x[3] for x in r] == [1, 2, 2, 3, 4]          # decisions at 60, 110, 160 (after the C at 160), 210


def dec(frame, L=30.0, g=30.0, ev=True, ro=False, b=0):
    return {"frame": frame, "g": g, "evidence": ev, "reopen": ro, "bounds": b, "L": L, "locked": True}


def test_compare_finds_the_first_lock_difference_and_the_inputs_before_it():
    chip = [dec(60 + 6 * i) for i in range(20)]
    study = [dec(60 + 6 * i) for i in range(20)]
    study[5]["reopen"] = True            # an input difference
    study[8]["bounds"] = 1
    for i in range(10, 20):
        study[i]["L"] = 45.0             # x1.5: another family
    c = X.compare_decisions(chip, study)
    assert (c["reopen"], c["bounds"], c["evidence"], c["g"], c["frame"]) == (1, 1, 0, 0, 0)
    assert c["lock"] == 10 and c["lock_family"] == 10
    assert c["first_lock_diff"] == (10, 120, 30.0, 45.0) and c["first_family_diff"] == (10, 120, 30.0, 45.0)
    assert [x[0] for x in c["inputs_before_first_lock_diff"]] == [5, 8]


def test_compare_a_same_family_lock_counts_as_a_lock_but_not_a_family_difference():
    chip = [dec(60), dec(66)]
    study = [dec(60), dec(66, L=60.0)]   # x2: same family, another value
    c = X.compare_decisions(chip, study)
    assert c["lock"] == 1 and c["lock_family"] == 0 and c["first_family_diff"] is None


def test_compare_no_lock_on_one_side_differs():
    c = X.compare_decisions([dec(60, L=None)], [dec(60, L=30.0)])
    assert c["lock"] == 1 and c["lock_family"] == 1


def test_compare_identical_is_clean():
    d = [dec(60 + 6 * i, b=i % 2) for i in range(10)]
    c = X.compare_decisions(d, [dict(x) for x in d])
    assert all(c[k] == 0 for k in ("frame", "g", "evidence", "reopen", "bounds", "lock", "lock_family"))


def test_mutant_family_blind_compare_fails():
    """A comparison that checked only the value would call a x2 lock a family difference."""
    chip, study = [dec(60)], [dec(60, L=60.0)]
    c = X.compare_decisions(chip, study)
    with pytest.raises(AssertionError):
        assert c["lock_family"] == c["lock"]


def test_t1_share_known_answer():
    decs = [dec(0, L=None), dec(10, L=30.0), dec(20, L=60.0), dec(30, L=45.0), dec(40, L=15.2)]
    s = LP.t1_share(decs, 30.0)
    assert s == {"right": 0.75, "none": 1, "n": 5}         # 30, 60, 15.2 (x1/2 within 4%) right; 45 wrong
    assert LP.t1_share(decs, 30.0, after_frame=25) == {"right": 0.5, "none": 0, "n": 2}


def test_diff_runs_and_the_one_decision_shift():
    """A switch applied one decision later on the study's side (its boundary fell after the decision) is a run of 1;
    a lock held differently for 5 decisions is a run of 5, and fails the L3 rule (rhythm_xref.STUDY_LOCK_SHIFT)."""
    chip = [dec(60 + 6 * i, L=30.0 if i < 10 else 45.0) for i in range(30)]
    study = [dec(60 + 6 * i, L=30.0 if i < 11 else 45.0) for i in range(30)]
    c = X.compare_decisions(chip, study)
    assert c["diff_runs"] == [(10, 120, 1)] and c["max_diff_run"] == 1
    assert c["max_diff_run"] <= X.STUDY_LOCK_SHIFT
    for i in range(20, 25):
        study[i]["L"] = 67.5                # x1.5 of the chip's 45 for 5 decisions
    c = X.compare_decisions(chip, study)
    assert c["diff_runs"] == [(10, 120, 1), (20, 180, 5)] and c["max_diff_run"] == 5 > X.STUDY_LOCK_SHIFT


def test_diff_run_reaching_the_end_is_counted():
    chip = [dec(60 + 6 * i) for i in range(10)]
    study = [dec(60 + 6 * i, L=30.0 if i < 7 else 60.0) for i in range(10)]
    assert X.compare_decisions(chip, study)["diff_runs"] == [(7, 102, 3)]


def test_failures_report_a_long_divergence():
    """rhythm_xref.failures fails on a study lock that differs for more than one decision in a row, and on different
    decision counts; a one-decision shift passes."""
    base = {k: {"unexplained": [], "only_fw": [], "only_ref": []} for k in ("kick_exact", "high_exact", "kick_study", "high_study")}
    x = {"contiguous": True, "f_rows": 1, "frame_dump_rows": 1, "d_rows": 1, "acf_rows": 1, **base,
         "s1": {"lock_mismatch": [], "locked_mismatch": [], "switches_fw": 0, "switches_ref": 0, "window_overflow": 0,
                "support_check": {"n": 0}},
         "s2_sources": {"mismatch": []}, "s2": {"agree_mismatch": [], "agree_lock_mismatch": []},
         "s3": {"rep_mismatch": [], "repn_mismatch": [], "scored_fw": 0, "scored_ref": 0, "ring_bound": 0},
         "peakiness": {"exact_mismatch": []}}
    chip = [dec(60 + 6 * i) for i in range(10)]
    ok = X.compare_decisions(chip, [dec(60 + 6 * i, L=30.0 if i != 4 else 45.0) for i in range(10)])
    bad = X.compare_decisions(chip, [dec(60 + 6 * i, L=30.0 if i < 4 else 45.0) for i in range(10)])
    assert X.failures({**x, "s1_study": ok}) == []
    f = X.failures({**x, "s1_study": bad})
    assert len(f) == 1 and f[0].startswith("S1 study")
    short = X.compare_decisions(chip, chip[:9])
    assert X.failures({**x, "s1_study": short})[0].startswith("S1 study")
