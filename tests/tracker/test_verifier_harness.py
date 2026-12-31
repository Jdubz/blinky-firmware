"""The onset verifier on the chip's C++ in the host harness (owner 2026-12-24: SnareScore::pHit carried to each picked
onset; docs/ONSET_VERIFIER_DESIGN_2026_12.md; RhythmSignals::onPick, reported only). --verifier-dump writes each
settled pick (frame, status 0 scored / 1 warm-up / 2 no candidate, phit); the run fails if a pick is lost or settled
twice.

  L2  every pick is a candidate's, whatever the pattern bias refuses or delays (ghost hats, where it moves picks): none
      is unmatched except in the score's first 2 frames (it starts a candidate only with 2 frames before it). Each
      scored pick carries exactly the snare dump's pHit for the candidate at its frame, and the picks are the onsets the
      rows report, at most the picker's gap after their candidates.
  L4  (tests/tracker/test_synchrony_harness.py's scenes) the verifier changes no other output: the row columns before
      ver_p are those of a harness built without it (checked by the PR's L4 run, not here).
The known answers and the must-fail variants are C++ (tests/unit/test_rhythm_signals.cpp, VER_MUTANT 1-4). Needs the
host harness: TRACKER_HARNESS=build/tracker_harness.
"""
import os
import subprocess

import numpy as np
import pytest

import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
_cache: dict = {}


def run(name, tmp_path_factory, extra=()):
    key = (name, tuple(extra))
    if key not in _cache:
        d = tmp_path_factory.mktemp(name)
        pcm, _ = (S.ghost_hats().render(), None) if name == "ghosts" else S.scenario(name)
        pcm.tofile(d / "in.pcm")
        subprocess.run([EXE, str(d / "in.pcm"), str(d / "r.csv"), "60", "0.25", "1", f"--verifier-dump={d}/v.csv",
                        f"--snare-dump={d}/sn.csv", f"--frame-features={d}/ff.csv", *extra],
                       check=True, capture_output=True)
        v = np.genfromtxt(d / "v.csv", delimiter=",", names=True)
        sn = np.genfromtxt(d / "sn.csv", delimiter=",", names=True, usecols=(0, 2, 7))
        rows = np.genfromtxt(d / "r.csv", delimiter=",", names=True)
        _cache[key] = (np.atleast_1d(v), np.atleast_1d(sn), rows, d)
    return _cache[key]


@pytest.mark.parametrize("extra", [(), ("--onset-pattern-bias=0",)])
@pytest.mark.parametrize("name", ["A1", "A5", "A12h", "ghosts"])
def test_every_pick_has_its_candidate(name, extra, tmp_path_factory):
    v, _, _, _ = run(name, tmp_path_factory, extra)
    assert len(v) > 100
    un = v[v["status"] == 2]
    assert (un["frame"] < 2).all(), un
    assert (v["status"] == 0).sum() >= len(v) - 12


@pytest.mark.parametrize("name", ["A1", "A12h"])
def test_scored_picks_carry_the_candidates_phit(name, tmp_path_factory):
    v, sn, _, _ = run(name, tmp_path_factory)
    sc = v[v["status"] == 0]
    by = {int(f): (int(s), p) for f, s, p in zip(sn["frame"], sn["scored"], sn["phit"])}
    assert len(sc) > 100
    for f, p in zip(sc["frame"], sc["phit"]):
        s, want = by[int(f)]
        assert s == 1 and p == pytest.approx(want, rel=1e-6, abs=1e-12)
    assert 0.0 < sc["phit"].min() < sc["phit"].max() < 1.0
    warm = v[v["status"] == 1]
    assert len(warm) == 8 and warm["frame"].max() < sc["frame"].min()   # the normaliser's warm-up (MIN_SEEN 8)


def test_picks_are_the_pickers_onsets(tmp_path_factory):
    """Every frame the picker fires on (the frame dump's pulse) is one pick, settled in order (the last may wait)."""
    v, _, _, d = run("A1", tmp_path_factory, ("--verifier-vote=off",))   # the dump's pulse is the emitted one
    ff = np.genfromtxt(d / "ff.csv", delimiter=",", names=True)
    picked = ff["sframe"][ff["pulse"] > 0].astype(int)
    got = v["frame"].astype(int)
    late = picked[:len(got)] - got
    assert len(picked) > 100 and (late >= 0).all() and (late <= 2).all() and 0 <= len(picked) - len(got) <= 2


def test_the_bias_delays_some_picks(tmp_path_factory):
    """Where the bias refuses a candidate's first step and lets a later one through, the pick keeps the candidate's frame."""
    v, _, _, d = run("ghosts", tmp_path_factory, ("--verifier-vote=off",))
    ff = np.genfromtxt(d / "ff.csv", delimiter=",", names=True)
    fired, cand = ff["sframe"][ff["pulse"] > 0], ff["sframe"][ff["upulse"] > 0]
    got = v["frame"][:len(fired)]
    late = fired[:len(got)] - got
    assert np.isin(got, cand).all() and (late >= 0).all() and (late <= 2).all() and (late > 0).any()


def test_ver_p_column_is_the_last_scored_pick(tmp_path_factory):
    v, _, rows, _ = run("A1", tmp_path_factory)
    sc = v[v["status"] == 0]
    col = rows["ver_p"]
    fin = col[np.isfinite(col)]
    assert len(fin) and set(np.round(fin, 5)) <= set(np.round(sc["phit"], 5))
    assert col[-1] == pytest.approx(sc["phit"][-1], abs=1e-5)
