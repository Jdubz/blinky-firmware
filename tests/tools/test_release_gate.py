"""The release gate's beat-pace arithmetic (#258): beats counted vs the tempo's prediction."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from release_gate import beat_pace  # noqa: E402


def steady(bpm: float, seconds: int, start: int = 0, lag: float = 0.0) -> list:
    """One sample a second; `lag` = fraction of beats the phase falls behind."""
    return [(float(t), bpm, int(start + bpm / 60 * t * (1 - lag)) % 65536)
            for t in range(seconds + 1)]


def test_a_phase_that_keeps_absolute_time_matches_the_tempo() -> None:
    p = beat_pace(steady(125.0, 60))
    assert p["counted"] == 125 and p["expected"] == 125.0 and p["error"] == 0.0


def test_a_phase_that_falls_behind_is_measured() -> None:
    p = beat_pace(steady(125.0, 60, lag=0.2))  # 20 % of frames' phase lost under load
    assert p["counted"] == 100 and p["error"] == pytest.approx(0.2)


def test_the_uint16_beat_count_wraps() -> None:
    samples = steady(120.0, 30, start=65530)
    assert samples[-1][2] == 54  # the firmware's count wrapped past 65535
    assert beat_pace(samples)["counted"] == 60


def test_a_drifting_tempo_is_integrated_over_time() -> None:
    samples, beats = [], 0.0
    for t in range(61):  # 100 to 160 BPM, 1 a second
        samples.append((float(t), 100.0 + t, int(beats)))
        beats += (100.5 + t) / 60
    p = beat_pace(samples)
    assert p["jumps"] == 0 and p["error"] < 0.01


def test_a_tempo_jump_is_reported_and_not_judged() -> None:
    a = steady(116.0, 25)
    b = [(t + 26, bpm, c + 60) for t, bpm, c in steady(58.0, 25)]  # 10 beats too many at the jump
    p = beat_pace(a + b)
    assert p["jumps"] == 1 and p["steady_s"] == 50.0 and p["bpm_range"] == [58.0, 116.0]
    assert abs(p["counted"] - p["expected"]) <= 2
    lost = beat_pace(steady(116.0, 25, lag=0.2) + [(t + 26, 58.0, c) for t, _, c in steady(58.0, 25, lag=0.2)])
    assert lost["error"] > 0.15  # a slow clock still shows


def test_a_tempo_that_never_holds_is_not_judged() -> None:
    p = beat_pace([(float(t), 116.0 if t // 6 % 2 else 38.0, t) for t in range(61)])
    assert p["steady_s"] == 0.0 and p["jumps"] == 10 and "error" not in p


def test_no_tempo_or_too_few_samples_is_no_result() -> None:
    assert beat_pace([(0.0, 120.0, 0)]) is None
    assert beat_pace([(0.0, 0.0, 0), (10.0, 0.0, 0)]) is None
