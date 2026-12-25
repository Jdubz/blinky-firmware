"""S5, phase synchrony, on the chip's C++ in the host harness (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.8; RhythmSignals'
Synchrony, reported only). The harness's --s5-dump gives every placed kick event: frame, sync, dph_ms (the running
signed offset) and offset_ms (the event's own offset from the nearest kick position the fold predicts); every frame
checks S5's range and the run fails on a violation.

  L2  A1: synchrony >= 0.9 once locked. A7 (the kicks move 40 ms late at t0): the raw offset shows most of the step on
      the first events and the tracker's overshoot after, and settles; dph moves toward it by part of the step (the
      tracker follows within a few events), sees the overshoot as a negative excursion and returns. A3: no update in
      the 15 s without drums, and the first after continues from the state before (no clock).
  R3  its outputs are byte-identical with the picker's pattern bias at 0.3 and at 0 on A1 with graded ghost hats, where
      the bias moves picks: S5 reads the un-biased kick events and the bass-flux fold only.
The known answers and the must-fail variants are C++ (tests/unit/test_rhythm_signals.cpp,
test_pattern_lock_signal.cpp's PL_MUTANT 32-33). Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
ETA, CAP, CLAMP = 0.2, 0.95, 100.0
_cache: dict = {}


def ghost_hats():
    """A1 with off-pattern ghost hats near the picker's threshold, where the pattern bias moves picks (as
    test_phase2_harness.ghost_hats)."""
    tr = S.Track(60, seed=0)
    tr.bars(S.FOUR_FLOOR, 128, 0.0, 32)
    rng = np.random.default_rng(5)
    step = 60 / 128 / 4
    for b in range(32):
        for st in rng.choice([1, 3, 5, 7, 9, 11, 13, 15], 2, replace=False):
            tr.hit("H", b * 16 * step + st * step, float(10 ** rng.uniform(-1.5, 0.0)))
    return tr.render(), tr.truth


def s5(name, tmp_path_factory, extra=()):
    key = (name, tuple(extra))
    if key not in _cache:
        d = tmp_path_factory.mktemp(name)
        pcm, truth = ghost_hats() if name == "ghosts" else S.scenario(name)
        pcm.tofile(d / "in.pcm")
        subprocess.run([EXE, str(d / "in.pcm"), str(d / "r.csv"), "60", "0.25", "1", f"--s5-dump={d}/s5.csv", *extra],
                       check=True, capture_output=True)
        text = (d / "s5.csv").read_text()
        rows = np.array([[float(v) for v in line.split(",")] for line in text.splitlines()])
        hdr = (d / "r.csv").read_text().splitlines()
        k = hdr[0].split(",").index("onset")
        onsets = [line.split(",")[k] for line in hdr[1:]]
        _cache[key] = (truth, rows, text, onsets)
    return _cache[key]


def cols(rows):
    return rows[:, 0] / FPS, rows[:, 1], rows[:, 2], rows[:, 3]


def test_synchrony_high_on_steady(tmp_path_factory):
    _, rows, _, _ = s5("A1", tmp_path_factory)
    t, s, _, _ = cols(rows)
    assert len(rows) > 50 and s[t > 15].mean() >= 0.9, s[t > 15].mean()


def test_raw_offset_sees_the_displaced_kicks_and_the_tracker_realigns(tmp_path_factory):
    truth, rows, _, _ = s5("A7", tmp_path_factory)
    t0, t1 = truth.sections
    t, _, _, off = cols(rows)
    before = np.median(off[(t > t0 - 8) & (t < t0)])
    first = off[(t > t0) & (t < t0 + 1.0)]
    hunting = off[(t > t0 + 1) & (t < t0 + 8)]
    settled = np.median(off[(t > t1 - 6) & (t < t1)])
    assert first.max() - before >= 30.0, (before, first)
    assert np.abs(hunting).max() >= 20.0, hunting
    assert abs(settled - before) <= 12.0, (before, settled)


def test_dphase_follows_the_displacement_until_the_tracker_does(tmp_path_factory):
    truth, rows, _, _ = s5("A7", tmp_path_factory)
    t0, t1 = truth.sections
    t, _, dph, _ = cols(rows)
    before = np.median(dph[(t > t0 - 8) & (t < t0)])
    first = dph[(t > t0) & (t < t0 + 1.5)]
    hunting = dph[(t > t0 + 1) & (t < t0 + 10)]
    settled = np.median(dph[(t > t1 - 6) & (t < t1)])
    assert first.max() - before >= 10.0, (before, first)
    assert hunting.min() - before <= -5.0, (before, hunting)
    assert abs(settled - before) <= 8.0, (before, settled)


def test_synchrony_holds_through_the_breakdown(tmp_path_factory):
    truth, rows, _, _ = s5("A3", tmp_path_factory)
    start, back = truth.sections
    t, s, dph, off = cols(rows)
    assert not ((t > start + 1.0) & (t < back - 0.1)).any()
    i = int(np.argmax(t >= back - 0.1))
    u = max(-1.0, min(1.0, off[i] / CLAMP))
    want_s = min(CAP, s[i - 1] - ETA * (s[i - 1] - math.cos(math.pi * u)))
    want_d = dph[i - 1] + ETA * (u * CLAMP - dph[i - 1])
    assert s[i - 1] >= 0.8 and (s[i], dph[i]) == pytest.approx((want_s, want_d), abs=1e-5)


def test_r3_synchrony_ignores_the_pattern_bias(tmp_path_factory):
    """The bias moves the delivered onsets on this scene (checked here, so the test can fail); S5 must not move."""
    _, _, biased, on_b = s5("ghosts", tmp_path_factory)
    _, _, unbiased, on_u = s5("ghosts", tmp_path_factory, ("--onset-pattern-bias=0",))
    assert on_b != on_u, "the bias moved no onset: this scene can't test R3"
    assert biased and biased == unbiased
