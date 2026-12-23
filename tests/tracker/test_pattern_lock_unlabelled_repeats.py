"""The pattern lock's unlabelled repeats (owner, 2026-12-22): a prediction on a real onset the labels don't name, which
repeats at 1, 2 or 4 beats, is neither a hit nor false. Known answers, the named wrong variants (each must fail one),
the match through lock_windows, and parity with today's set when there is no consensus."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import confidence_study as C  # noqa: E402

BEAT = 0.5   # 120 BPM


def repeats(onsets, labelled, **kw):
    return C.unlabelled_repeats(onsets, labelled, BEAT, **kw).tolist()


def test_isolated_onset_is_not_a_repeat():
    # a crash at 10.3 with nothing 1, 2 or 4 beats from it
    assert repeats([10.3], []) == []


@pytest.mark.parametrize("beats", [1, 2, 4])
def test_repeat_at_each_lag(beats):
    t0 = 10.3
    other = t0 + beats * BEAT
    assert repeats([t0, other], []) == [t0, other]


def test_repeat_before_and_after_both_count():
    # a hat whose repeat is only before it, and one whose repeat is only after it: both in
    assert repeats([10.0, 10.5], []) == [10.0, 10.5]


def test_repeat_within_tolerance_and_not_beyond():
    t0 = 10.3
    assert repeats([t0, t0 + BEAT + 0.049], []) == [t0, t0 + BEAT + 0.049]
    assert repeats([t0, t0 + BEAT + 0.051], []) == []


def test_three_beats_is_not_a_lag():
    # REPEAT_BEATS is 1, 2, 4: an onset whose only partner is 3 beats away is not a repeat
    t0 = 10.3
    assert repeats([t0, t0 + 3 * BEAT], []) == []


def test_onsets_near_a_labelled_hit_are_left_to_the_anchors():
    # the consensus onset at a labelled kick (within 50 ms) is the anchor's, not a don't-care event; its neighbour a
    # beat later still repeats against the labelled kick
    kick = 10.0
    out = repeats([kick + 0.02, kick + BEAT], [kick])
    assert out == [kick + BEAT]


def test_a_labelled_hit_is_a_repeat_partner():
    # an unlabelled onset one bar after a labelled snare repeats it
    assert repeats([12.0], [10.0]) == [12.0]


def test_no_consensus_is_empty():
    assert repeats([], [1.0, 2.0]) == []


def test_bad_beat_raises():
    with pytest.raises(ValueError):
        C.unlabelled_repeats([1.0], [], 0.0)


# --- the named wrong variants: each must fail a known answer above ---------------------------------------------------

def wrong_no_repetition(onsets, labelled):
    """Every unlabelled onset passes, repeating or not."""
    on = np.asarray(onsets, float)
    lab = np.asarray(labelled, float)
    return [t for t in on if not np.any(np.abs(lab - t) <= C.PL_TOL)]


def wrong_anchors_kept(onsets, labelled):
    """The labelled hits' own onsets stay in the set."""
    return C.unlabelled_repeats(onsets, [], BEAT).tolist() if labelled else repeats(onsets, labelled)


def wrong_every_onset(onsets, labelled):
    return sorted(float(t) for t in onsets)


@pytest.mark.parametrize("wrong", [wrong_no_repetition, wrong_anchors_kept, wrong_every_onset])
def test_each_wrong_variant_fails_a_known_answer(wrong):
    cases = [([10.3], []), ([10.02, 10.5], [10.0])]
    assert any(wrong(o, lab) != repeats(o, lab) for o, lab in cases), wrong.__name__


# --- through the match -----------------------------------------------------------------------------------------------

def test_prediction_on_a_repeat_is_neither_hit_nor_false():
    kicks = [10.0, 12.0]                       # anchors a bar apart
    hats = [10.5, 11.0, 11.5]                  # unlabelled, repeating each beat
    crash = [11.27]                            # unlabelled, isolated
    dc = C.unlabelled_repeats(hats + crash, kicks, BEAT)
    assert dc.tolist() == hats
    pred = [10.0, 10.5, 11.27, 12.0]           # both kicks, one hat, the crash
    span, starts = (9.0, 14.0), [9.0]
    w = C.lock_windows(kicks, pred, span, starts, dontcare=dc)
    assert w["m"] == [2] and w["ua"] == [0]
    assert w["up"] == [1]                      # the crash is false
    assert w["ignored"].tolist() == [10.5]     # the hat counts nowhere
    w0 = C.lock_windows(kicks, pred, span, starts)
    assert w0["up"] == [2]                     # today's scorer: the hat was false too


def test_dontcare_events_unions_minor_hits_and_repeats(tmp_path):
    p = tmp_path / "x.onsets_consensus.json"
    p.write_text(json.dumps({"onsets": [{"time": 10.5}, {"time": 11.0}, {"time": 20.3}]}))
    labels = SimpleNamespace(kicks=[10.0], snares=[], minor_kicks=[30.0], minor_snares=[])
    t, src = C.dontcare_events(labels, p, BEAT)
    assert t.tolist() == [10.5, 11.0, 30.0]
    assert "unlabelled repeats" in src and "(2)" in src


def test_dontcare_events_without_consensus_is_todays_set():
    labels = SimpleNamespace(kicks=[10.0], snares=[], minor_kicks=[30.0], minor_snares=[])
    t, src = C.dontcare_events(labels, None, BEAT)
    m, _ = C.minor_hits(labels)
    assert t.tolist() == m.tolist() and "no onset consensus" in src


def test_missing_consensus_file_raises(tmp_path):
    labels = SimpleNamespace(kicks=[], snares=[], minor_kicks=[], minor_snares=[])
    with pytest.raises(FileNotFoundError):
        C.dontcare_events(labels, tmp_path / "absent.json", BEAT)


def test_malformed_consensus_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"count": 3}))
    with pytest.raises(ValueError):
        C.consensus_onsets(p)
