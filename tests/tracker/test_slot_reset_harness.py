"""The slot cache's reset on a tempo jump fires in either direction (coupled-rhythm plan 11, the second behaviour item;
the rule is BpmJump::resetsSlots, its unit tests tests/unit/test_bpm_jump.cpp). On the harness, on audio:

- every tempo decision that moves the held BPM past the factor (2 at the default smoothing), up or down, resets the
  slots in that update, and no other decision does;
- a drop from 128 BPM four-on-the-floor to 50 BPM kicks makes such a decision going down, and it resets the slots
  (the old check could not fire on a decrease: the mutant this fails).

The decisions are read from the rows' bpm column: bpm_ moves only at a decision, to s * held + (1 - s) * decision
(s = tempoSmoothing, 0.85), so decision = (bpm - s * held) / (1 - s). The column has two decimals, so decisions within
3% of the factor are left out. Needs the host harness: TRACKER_HARNESS=build/tracker_harness."""

import os
import subprocess

import numpy as np
import pytest

import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")

SMOOTHING = 0.85                       # AudioTracker::tempoSmoothing's default
FACTOR = 1.0 + 0.15 / (1.0 - SMOOTHING)  # BpmJump::factor at it: 2
MARGIN = 0.03
KICKS_ONLY = {"K": [0, 4, 8, 12], "S": [], "H": []}


def drop_scenario() -> np.ndarray:
    """128 BPM four-on-the-floor with hats for 30 s, then kicks alone at 50 BPM (a decision 0.39 of the held BPM if the
    tracker follows the kicks)."""
    tr = S.Track(60, 0)
    end = tr.bars(S.FOUR_FLOOR, 128, 0.0, 16)
    tr.section(end)
    tr.bars(KICKS_ONLY, 50, end, 6)
    return tr.render()


def run(pcm: np.ndarray, tmp) -> np.ndarray:
    p = tmp / "in.pcm"
    pcm.tofile(p)
    subprocess.run([EXE, str(p), str(tmp / "out.csv"), "60", "0.25", "1"], check=True, stdout=subprocess.DEVNULL)
    return np.genfromtxt(tmp / "out.csv", delimiter=",", names=True)


def decisions(rows: np.ndarray) -> list[tuple[float, float, bool]]:
    """(t s, decision / held, slots reset in that row) for every row whose bpm moved."""
    b, r, t = rows["bpm"], rows["slot_resets"], rows["t_ms"] / 1000.0
    out = []
    for i in range(1, len(rows)):
        if b[i] != b[i - 1]:
            d = (b[i] - SMOOTHING * b[i - 1]) / (1.0 - SMOOTHING)
            out.append((float(t[i]), float(d / b[i - 1]), bool(r[i] > r[i - 1])))
    return out


def check(rows: np.ndarray) -> dict:
    """Every clear jump resets, every clear non-jump doesn't. Returns the counts (jumps down / up, resets)."""
    down = up = 0
    for t, ratio, reset in decisions(rows):
        if ratio * FACTOR * (1 + MARGIN) < 1.0:
            down += 1
            assert reset, f"{t:.2f} s: a decision {ratio:.3f} of the held BPM didn't reset the slots"
        elif ratio > FACTOR * (1 + MARGIN):
            up += 1
            assert reset, f"{t:.2f} s: a decision {ratio:.3f} of the held BPM didn't reset the slots"
        elif ratio * FACTOR * (1 - MARGIN) > 1.0 and ratio < FACTOR * (1 - MARGIN):
            assert not reset, f"{t:.2f} s: a decision {ratio:.3f} of the held BPM reset the slots"
    resets = int(rows["slot_resets"][-1])
    assert resets >= down + up
    return {"down": down, "up": up, "resets": resets}


def test_a_tempo_drop_resets_the_slots(tmp_path):
    rows = run(drop_scenario(), tmp_path)
    n = check(rows)
    assert n["down"] >= 1, n            # the scenario exercises the decrease (else it tests nothing)
    t = rows["t_ms"] / 1000.0
    c = rows["slot_resets"]
    assert c[t > 30.0][-1] > c[t <= 30.0][-1], "no slot reset after the drop"


@pytest.mark.parametrize("name", ["A1", "A2", "A2d", "A3"])
def test_resets_follow_the_rule(name, tmp_path):
    """On the plan's scenarios: whatever decisions the tracker makes, the resets are exactly the jumps."""
    pcm, _ = S.scenario(name)
    check(run(pcm, tmp_path))
