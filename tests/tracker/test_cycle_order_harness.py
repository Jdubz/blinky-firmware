"""An accent is counted once: the tracker's cycles start in order (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26, "Cycles
in report order"; AudioTracker::correctPlpPhase, PhaseClock::newAccent).

The tracker reports a cycle (the --signals-trace C call: frame, back, period) at each accent its beat counter counts,
so each report's start, (frame - back) / 62.5 s, comes after the one before. Until 2026-12-09 a phase snap to another
period (a period jump, gain 1) could read as a forward crossing of the accent although the cycle it implied began
before the last one counted, or within 50 ms after it: the same accent, counted again (beatCount ticked twice for it,
and S3 learned the kicks between the two starts twice). Staging 9b0e271 did so 21 times on 10 of the 18 reviews: 12
starts before their predecessor (breakbeat-drive's at 8.9 s stopped pattern_lock_parity, tracker-study 48455813461)
and 9 within 50 ms after it, every one at a snap.

  - every complete review: each start more than PhaseClock::SAME_ACCENT_FRAMES (50 ms) after the one before;
  - A2d (128 BPM, then 60 BPM from 30 s): the same across a period jump the tracker snaps at (the phase trace's
    decision with its jump flag set after the step).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")

SAME_ACCENT_S = 0.050          # PhaseClock::SAME_ACCENT_FRAMES / 62.5


def run(pcm: Path, d: Path) -> tuple[list[C.TrackerCycle], list[tuple[int, float, bool]]]:
    """The harness on one PCM: the tracker's cycle reports and the phase trace's decisions (frame, period, snapped)."""
    sig, pt = d / "sig.csv", d / "phase.csv"
    subprocess.run([EXE, str(pcm), str(d / "rows.csv"), "60", "0.25", "1", f"--signals-trace={sig}",
                    f"--phase-trace={pt}"], check=True, stdout=subprocess.DEVNULL)
    dec = []
    for line in pt.read_text().splitlines():
        v = line.split(",")
        if v[0] == "D":
            dec.append((int(v[1]), float(v[3]), float(v[4]) != 0.0))
    return C.tracker_cycles(sig), dec


def out_of_order(cycles: list[C.TrackerCycle]) -> list[tuple[int, float, float]]:
    """(index, start, previous start) of each report starting at most SAME_ACCENT_S after the one before."""
    s = [C.report_start(c.frame, c.back) for c in cycles]
    return [(i, round(s[i], 6), round(s[i - 1], 6)) for i in range(1, len(s)) if s[i] - s[i - 1] <= SAME_ACCENT_S]


def reviewed_or_skip() -> list[str]:
    from drum_errors_study import reviewed
    try:
        return reviewed()
    except SystemExit:
        pytest.skip("no complete human reviews in this corpus checkout (tracker-study.yml reads corpus main)")


def track_order(stem: str) -> tuple[str, int, list]:
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode, find_ffmpeg
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        pcm = d / "in.pcm"
        decode(find_ffmpeg(None), CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
        cycles, _ = run(pcm, d)
    return stem, len(cycles), out_of_order(cycles)


def test_every_review_counts_each_accent_once():
    """On every complete review, each cycle starts more than 50 ms after the one before (21 did not on 10 reviews at
    staging 9b0e271, all at a snap to another period)."""
    import parallel
    res = list(parallel.map_tracks(track_order, reviewed_or_skip()))
    assert all(n > 50 for _, n, _ in res), [(s, n) for s, n, _ in res]
    bad = [(s, b) for s, _, b in res if b]
    assert not bad, bad


def test_a2d_counts_each_accent_once_across_a_period_jump(tmp_path):
    """A2d's step from 128 to 60 BPM: the tracker snaps (a decision with its jump flag after 30 s) and every cycle
    still starts more than 50 ms after the one before."""
    import synth as S
    pcm, truth = S.scenario("A2d")
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    cycles, dec = run(p, tmp_path)
    step_f = truth.sections[0] * C.FPS_SPECTRAL
    assert any(snap and f > step_f for f, _, snap in dec), "no snap after the tempo step: A2d no longer covers a jump"
    assert len(cycles) > 50
    assert not out_of_order(cycles), out_of_order(cycles)


def test_the_order_check_sees_a_repeat():
    """The checker itself: a report 2 frames before its predecessor and one 2 frames after it (32 ms) are caught, one 4
    frames after (64 ms) is not."""
    cyc = [C.TrackerCycle(558, 0.8096, 80.0, np.zeros(0), 0), C.TrackerCycle(572, 16.8543, 80.0, np.zeros(0), 0)]
    assert [i for i, *_ in out_of_order(cyc)] == [1]
    assert out_of_order([cyc[0], cyc[0]._replace(frame=560)]) != []
    assert out_of_order([cyc[0], cyc[0]._replace(frame=562)]) == []
