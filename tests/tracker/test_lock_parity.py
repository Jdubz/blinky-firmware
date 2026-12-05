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


def test_study_decisions_counts_wraps_up_to_each_decision():
    sig = {"cycles": [(1.6,), (2.08,), (2.56,), (3.04,), (3.52,)],
           "dec": [{"t": t, "g": 30.0, "L": 30.0, "events": True, "reopen": False} for t in (0.96, 1.76, 2.56, 3.36)]}
    d = X.study_decisions(sig)
    assert [x["frame"] for x in d] == [60, 110, 160, 210]
    assert [x["bounds"] for x in d] == [0, 1, 2, 1]        # a wrap exactly at a decision counts before it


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
