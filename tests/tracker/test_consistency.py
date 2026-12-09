"""Repetition consistency (#340) on synthetic audio whose repeats are known."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import SR, _match, consistency, find_repetition  # noqa: E402

LOOP_S = 2.0
HITS = [0.0, 0.5, 0.75, 1.0, 1.5]  # one bar's hits, seconds into the loop
N_LOOPS = 12


def looped(seed: int = 0) -> np.ndarray:
    """A 2 s bar of decaying tone bursts over a pad, repeated N_LOOPS times, plus faint noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(LOOP_S * SR)) / SR
    bar = 0.05 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * t / LOOP_S))
    for k, h in enumerate(HITS):
        d = t - h
        on = d >= 0
        f = 60.0 if k % 2 == 0 else 1800.0
        bar[on] += np.exp(-d[on] / 0.06) * np.sin(2 * np.pi * f * d[on])
    x = np.tile(bar, N_LOOPS)
    return x + 1e-3 * rng.standard_normal(len(x))


def detections(loops: range, strength=lambda loop, k: 1.0, jitter=lambda loop, k: 0.0):
    times, strengths = [], []
    for n in loops:
        for k, h in enumerate(HITS):
            times.append(n * LOOP_S + h + jitter(n, k))
            strengths.append(strength(n, k))
    return np.array(times), np.array(strengths)


@pytest.fixture(scope="module")
def rep():
    return find_repetition(looped())


def score(rep, times, strengths):
    return consistency(times, strengths, rep, 2.0, N_LOOPS * LOOP_S)


def test_the_repeat_lag_is_the_loop_length(rep) -> None:
    assert rep.lag_s / LOOP_S == pytest.approx(round(rep.lag_s / LOOP_S), abs=0.01)


def test_looped_audio_is_almost_all_repeated_region(rep) -> None:
    t, s = detections(range(N_LOOPS))
    assert score(rep, t, s)["coverage"] > 0.8


def test_audio_that_never_repeats_has_no_repeated_region() -> None:
    noise = np.random.default_rng(1).standard_normal(int(24 * SR)) * 0.1
    r = find_repetition(noise)
    t = np.arange(2.0, 24.0, 0.5)
    assert consistency(t, np.ones_like(t), r, 2.0, 24.0)["coverage"] < 0.1


def test_the_same_hits_every_bar_score_one(rep) -> None:
    out = score(rep, *detections(range(N_LOOPS)))
    assert out["rep"] == pytest.approx(1.0)
    assert out["rep_s"] == pytest.approx(1.0)


def test_a_hit_that_fires_only_in_alternate_bars_costs(rep) -> None:
    # Hit 2 fires in even bars only: in every pair of repeats it shows once.
    t, s = detections(range(N_LOOPS))
    keep = np.array([not (k == 2 and n % 2) for n in range(N_LOOPS) for k in range(len(HITS))])
    full = score(rep, t, s)
    flaky = score(rep, t[keep], s[keep])
    assert flaky["rep"] < full["rep"] - 0.1
    assert flaky["rep_s"] < full["rep_s"] - 0.1


def test_same_hits_at_alternating_strengths_cost_only_strength(rep) -> None:
    t, s = detections(range(N_LOOPS), strength=lambda n, k: 1.0 if n % 2 == 0 else 0.5)
    out = score(rep, t, s)
    assert out["rep"] == pytest.approx(1.0)
    assert out["rep_s"] == pytest.approx(0.5, abs=0.01)


def test_a_one_frame_shift_still_counts_as_the_same_hit(rep) -> None:
    t, s = detections(range(N_LOOPS), jitter=lambda n, k: 0.016 * (n % 2))
    assert score(rep, t, s)["rep"] == pytest.approx(1.0)


def test_a_peak_at_the_end_of_the_lag_range_is_not_the_lag() -> None:
    # A 1.2 s loop: the similarity is still rising at the 1.5 s floor (towards
    # 2.4 s), so only an interior peak (2.4 s) is a repeat, never the floor itself.
    rng = np.random.default_rng(2)
    bar = rng.standard_normal(int(1.2 * SR)) * np.exp(-np.arange(int(1.2 * SR)) / SR / 0.3)
    r = find_repetition(np.tile(bar, 20) + 1e-3 * rng.standard_normal(20 * len(bar)))
    assert r.lag_s / 1.2 == pytest.approx(round(r.lag_s / 1.2), abs=0.01)
    assert round(r.lag_s / 1.2) >= 2


def test_no_detections_is_not_a_score(rep) -> None:
    out = score(rep, np.array([]), np.array([]))
    assert np.isnan(out["rep"]) and np.isnan(out["rep_s"])


def test_match_is_a_maximum_matching() -> None:
    """a = [0, 0.050], b = [0.030, 0.080] at 32 ms: both pairs exist ((0, 0) and (1, 1)); closest first took (1, 0)
    alone."""
    assert _match(np.array([0.0, 0.05]), np.array([0.03, 0.08]), 0.032) == [(0, 0), (1, 1)]
    assert _match(np.array([1.0]), np.array([0.5, 1.02, 1.5]), 0.032) == [(0, 1)]


def test_digital_silence_is_not_a_repeat() -> None:
    """Three silent loops inside the looped audio: where a patch and the patch one lag later are both digital silence
    they correlate at 0, not 1, so the silence is not a repeated region (per-band centering made it -mean, a pattern
    that "repeats" perfectly)."""
    x = looped()
    a, b = int(4 * LOOP_S * SR), int(7 * LOOP_S * SR)
    x[a:b] = 0.0
    r = find_repetition(x)
    t = np.arange(len(r.mask)) * r.frame_s
    both_silent = (t >= 4 * LOOP_S + 0.3) & (t + r.lag_s <= 7 * LOOP_S - 0.3)
    assert both_silent.sum() > 100 and not r.mask[both_silent].any()
