"""The flux picker's delta follows the ODF's recent peaks (blinky-things/audio/OnsetPeakLevel.h; plan 7a), through the
shipped C++ in the host harness. Needs TRACKER_HARNESS=build/tracker_harness.

The constructions are the failures the design could have:
- steady noise: an adaptive baseline once settled on it and fired 3-6/s (AUDIO_ARCHITECTURE.md, "Don't retry");
- kicks with little contrast, where the fixed delta of 8 lost them (the nRF52840's dubstep): each test's kicks are first
  shown to reach less than 8 above the ODF between them, so the case is the one claimed;
- one loud bang, which must not silence the picker for more than its time constant.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
BEAT = 60 / 128


def run(tmp_path: Path, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Onset times, and the frame dump's (t, SuperFlux)."""
    p, out, fr = tmp_path / "in.pcm", tmp_path / "o.csv", tmp_path / "f.csv"
    np.clip(np.round(x), -32768, 32767).astype("<i2").tofile(p)
    subprocess.run([EXE, str(p), str(out), "60", "0.25", "1", f"--frame-features={fr}",
                    "--verifier-vote=off"], check=True)   # the picker's own onsets: the vote drops some of them
    rows = np.genfromtxt(out, delimiter=",", names=True)
    f = np.genfromtxt(fr, delimiter=",", names=True)
    return rows["t_ms"][rows["onset"] > 0] / 1000, f["t"], f["superflux"]


def noise(kind: str, seconds: float, rms: float, seed: int = 1) -> np.ndarray:
    n = int(seconds * S.SR)
    rng = np.random.default_rng(seed)
    x = S.pink(n, rng) if kind == "pink" else rng.standard_normal(n)
    return x / np.sqrt(np.mean(x**2)) * rms


def kick_times(seconds: float) -> np.ndarray:
    return np.arange(2.0, seconds - 0.5, BEAT)


def with_kicks(bed: np.ndarray, times: np.ndarray, peak: float) -> np.ndarray:
    x = bed.copy()
    k = S.kick(np.random.default_rng(0))
    k = k / np.abs(k).max() * peak
    for t in times:
        i = int(t * S.SR)
        x[i:i + len(k)] += k[:len(x) - i]
    return x


def recall(hits: np.ndarray, times: np.ndarray) -> float:
    return float(np.mean([np.any((hits >= t - 0.02) & (hits <= t + 0.08)) for t in times]))


@pytest.mark.parametrize("kind", ["white", "pink"])
@pytest.mark.parametrize("rms", [1.0, 33.0, 1036.0])
def test_steady_noise_fires_nothing(tmp_path, kind, rms):
    """60 s at -90, -60 and -30 dBFS: nothing after the noise starts."""
    hits, _, _ = run(tmp_path, noise(kind, 60.0, rms))
    assert (hits > 1.0).sum() == 0, hits


def test_noise_after_music_fires_nothing_either(tmp_path):
    """The level decays to the floor over 30 s of noise after loud kicks, and the floor holds."""
    x = noise("pink", 60.0, 33.0)
    hits, _, _ = run(tmp_path, with_kicks(x, kick_times(20.0), 12000.0))
    assert recall(hits, kick_times(20.0)) >= 0.95
    assert (hits > 21.0).sum() == 0, hits[hits > 21.0]


@pytest.mark.parametrize("peak_over_rms", [8.0, 10.0, 12.0])
def test_low_contrast_kicks_are_heard(tmp_path, peak_over_rms):
    """Kicks barely over a pink bed: under 3 above the ODF between them, and still there. Before each band was measured
    against its own noise floor (plan 5.3o), 56% of them were heard at a peak of 8 times the bed's RMS."""
    rms = 100.0
    times = kick_times(40.0)
    hits, ft, sf = run(tmp_path, with_kicks(noise("pink", 40.0, rms), times, peak_over_rms * rms))
    at = np.array([sf[(ft >= t - 0.02) & (ft <= t + 0.08)].max() for t in times])
    between = np.median(sf[(ft > 2.0)])
    assert 0.5 < np.median(at) - between < 3.0, (np.median(at), between)   # the construction
    late = times[times > 6.0]
    assert recall(hits, late) >= 0.9, recall(hits, late)


def test_a_bang_is_forgotten(tmp_path):
    """A full-scale burst over quiet kicks: the kicks are back within two time constants (8 s), and stay."""
    rms = 33.0
    times = kick_times(40.0)
    x = with_kicks(noise("pink", 40.0, rms), times, 20 * rms)
    i = int(15.2 * S.SR)
    x[i:i + 1600] += noise("white", 0.1, 9000.0, 3)
    hits, _, _ = run(tmp_path, x)
    assert recall(hits, times[(times > 6) & (times < 15)]) >= 0.95
    assert recall(hits, times[times > 23.2]) >= 0.95
