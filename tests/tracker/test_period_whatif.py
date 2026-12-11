"""L1 for the period what-if (plan 4.5, 7 item 8; period_whatif.py): the filter's keep, the causal per-frame series,
S1's and the vote's series, the stability counts. No harness. Each rule has a must-fail mutant."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import confidence_study as C
import period_whatif as W


# --- keep ---------------------------------------------------------------------------------------------------------------


def test_family_keeps_x1_x2_x4_both_ways_and_drops_x1p5_x3():
    P = 30.0
    per = [30, 60, 120, 15, 31, 45, 90, 20]
    k, act = W.keep(per, P, 1)
    assert k == [True, True, True, True, True, False, False, False] and act == "filter"


def test_family_edges_are_inclusive_and_cross_multiplied():
    """Exactly 4% (26 against 25, 52 against 25, 104 against 25) is in; a hair past is out (rhythm_ref.within)."""
    assert W.keep([26, 52, 104], 25.0, 1)[0] == [True, True, True]
    assert W.keep([27, 50], 25.0, 1) == ([False, True], "filter")
    assert W.keep([26.0001 * 2, 50], 25.0, 1)[0] == [False, True]


def test_exact_keeps_the_own_multiple_then_falls_back_to_the_family():
    assert W.keep([30, 60, 45], 30.0, 2) == ([True, False, False], "filter")
    assert W.keep([60, 120, 45], 30.0, 2) == ([True, True, False], "family")
    assert W.keep([45, 90], 30.0, 2) == ([True, True], "abstain")


def test_absent_off_and_abstain_keep_everything():
    assert W.keep([30, 45], 0.0, 1) == ([True, True], "absent")
    assert W.keep([30, 45], 30.0, 0) == ([True, True], "off")
    assert W.keep([45, 90], 30.0, 1) == ([True, True], "abstain")


@pytest.mark.parametrize("mutant", ["ratio_family", "x3_family"])
def test_keep_mutants_fail(mutant, monkeypatch):
    """A family test by the ratio |r - 1| <= 0.04 (float-rounded edges), or one that admits x3, must fail a known case."""
    if mutant == "ratio_family":
        monkeypatch.setattr(W, "within", lambda x, y: abs(x / y - 1.0) < 0.04)
        assert W.keep([26, 50], 25.0, 1)[0] != [True, True]
    else:
        monkeypatch.setattr(W, "same_family", lambda a, b: any(W.within(max(a, b), m * min(a, b))
                                                               for m in (1.0, 2.0, 3.0, 4.0)))
        assert W.keep([90, 45], 30.0, 1)[0] != [False, False]


# --- the series ---------------------------------------------------------------------------------------------------------


def test_per_frame_reads_the_newest_decision_strictly_before():
    s = [(10, 30.0), (16, 31.0), (22, 0.0)]
    v = W.per_frame(s, 30)
    assert list(v[:11]) == [0.0] * 11            # frame 10 itself still reads nothing (its own decision isn't before it)
    assert v[11] == 30.0 and v[16] == 30.0 and v[17] == np.float32(31.0) and v[22] == np.float32(31.0)
    assert v[23] == 0.0 and v[29] == 0.0


def test_mutant_series_reading_its_own_decision_fails():
    """A series that a snapshot at the decision's frame would read (frame <= f) is not causal: it differs at the
    decision frames."""
    s = [(10, 30.0), (16, 31.0)]
    leaky = np.zeros(20, np.float32)
    for k, (f, val) in enumerate(s):
        leaky[f:(s[k + 1][0] if k + 1 < len(s) else 20)] = val
    assert not np.array_equal(leaky, W.per_frame(s, 20))


def test_family_file_round_trips_float32(tmp_path):
    v = np.array([0.0, 29.296875, 31.123456], np.float32)
    p = tmp_path / "f.txt"
    W.write_family_file(p, v)
    back = np.array([float(line.split(",")[1]) for line in p.read_text().splitlines()], np.float32)
    assert np.array_equal(back, v) and p.read_text().splitlines()[1].startswith("1,")


def test_s1_series_is_the_lock_only_while_locked():
    out = (0.0,) * 12
    tr = [("D", [100, 30.0, 0, 0, 0, 0, 0, 0], (30.0, 0) + out[2:]),
          ("F", [101, 0, 0, 0], out),
          ("D", [106, 31.0, 0, 0, 0, 0, 0, 0], (30.5, 1) + out[2:])]
    assert W.s1_series(tr) == [(100, 0.0), (106, 30.5)]


def _vote_dump(tmp_path, rows):
    p = tmp_path / "vote.csv"
    p.write_text("frame,evidence,vote\n" + "".join(f"{f},{e},{v}\n" for f, e, v in rows))
    return p


def _dtrace(frames):
    return [("D", [f, 30.0, 0, 0, 0, 0.0, 0.0, 0.0], None) for f in frames]


def test_vote_series_reads_the_chips_vote_with_its_evidence_gate(tmp_path):
    """The vote series is the harness's --vote-dump (the chip's RhythmSignals::kickHighVote; its known answers are in
    tests/unit/test_rhythm_signals.cpp): the vote where the evidence gate holds and the vote is positive, else 0."""
    p = _vote_dump(tmp_path, [(100, 1, 15.0), (106, 0, 15.0), (112, 1, 0.0), (118, 1, 30.5)])
    assert W.vote_series(p, _dtrace([100, 106, 112, 118])) == [(100, 15.0), (106, 0.0), (112, 0.0), (118, 30.5)]


def test_vote_series_refuses_a_dump_that_isnt_the_traces_decisions(tmp_path):
    p = _vote_dump(tmp_path, [(100, 1, 15.0), (106, 1, 15.0)])
    with pytest.raises(ValueError):
        W.vote_series(p, _dtrace([100, 112]))
    with pytest.raises(ValueError):
        W.vote_series(p, _dtrace([100, 106, 112]))


def test_mutant_vote_reader_without_the_evidence_gate_fails(tmp_path, monkeypatch):
    """A reader that ignores the evidence column keeps the vote at 106, which the gate removes."""
    p = _vote_dump(tmp_path, [(100, 1, 15.0), (106, 0, 15.0)])
    real = np.genfromtxt

    def no_gate(*a, **k):
        r = real(*a, **k)
        r["evidence"] = 1
        return r
    monkeypatch.setattr(W.np, "genfromtxt", no_gate)
    assert dict(W.vote_series(p, _dtrace([100, 106])))[106] != 0.0


# --- stability, masks, actions ------------------------------------------------------------------------------------------


def _run(periods, gap=6, cycles=()):
    tr = [("D", [100 + gap * i, p, 0, 0, 0, 0, 0, 0], None) for i, p in enumerate(periods)]
    return SimpleNamespace(trace=tr, cycles=list(cycles))


def test_stability_counts_family_flips_and_jumps():
    r = _run([30, 60, 30, 45, 30, 0, 30.5])   # 0: no candidate, skipped
    s = W.stability(r)
    minutes = 36 / W.FPS / 60
    assert s["decisions"] == 6
    assert s["family_flips_per_min"] == pytest.approx(2 / minutes)
    assert s["jumps_per_min"] == pytest.approx(4 / minutes)


def test_beat_share_and_actions():
    assert W.beat_share(_run([30, 60, 45, 15]), 30.0) == pytest.approx(0.75)
    f = np.array([(5, 30.0, 1, "filter", 0, 30, 1, 0, 1), (5, 30.0, 1, "filter", 1, 45, 1, 0, 0),
                  (11, 0.0, 1, "absent", 0, 30, 1, 0, 1)],
                 dtype=[("sframe", int), ("tau", float), ("mode", int), ("action", "U8"), ("i", int), ("period", int),
                        ("mult", int), ("derived", int), ("keep", int)])
    assert W.actions(f) == {"absent": 0.5, "filter": 0.5}


def test_variant_masks_are_the_fold_predictor():
    pat = np.zeros(16)
    pat[[0, 4, 8, 12]] = 1.0
    cyc = [C.TrackerCycle(625, 5.0, 30.0, pat), C.TrackerCycle(655, 0.0, 30.0, np.zeros(0))]
    m = W.variant_masks(_run([], cycles=cyc))
    assert m[0][0] == pytest.approx((625 - 5) / 62.5) and m[0][1] == pytest.approx(30 / 62.5)
    assert list(np.flatnonzero(m[0][2])) == [0, 4, 8, 12]
    assert len(m[1][2]) == 1 and not m[1][2].any()
