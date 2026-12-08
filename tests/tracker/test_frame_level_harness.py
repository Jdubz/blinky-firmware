"""Rhythm source 2 is each spectral frame's own level (coupled-rhythm plan 11, the first behaviour item): a frame's
level is AdaptiveMic's normalizer applied to the mean |sample| of exactly the 256 samples that frame analysed, so the
frames processed in one update() each carry their own. Until 2026-12-07 source 2 was mic_.getLevel(): one value per
update(), from the samples the mic had just consumed, written into every frame of a multi-frame update.

The harness's --level-dump writes, per frame, source 2 as the frame wrote it (`level`), the mic's level at that update
(`mic_level`: exactly what the old code wrote, so it is the mutant here), the normalizer's window (valley, peak) and
the update the frame came in (`loop`). Needs the host harness: TRACKER_HARNESS=build/tracker_harness."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")

FRAME = 256                # SpectralConstants::FFT_SIZE: frames are back-to-back 256-sample windows
SR = 16000
WARM_S = 2.0
MIC_H = Path(__file__).resolve().parents[2] / "blinky-things" / "inputs" / "AdaptiveMic.h"


def min_range() -> np.float32:
    m = re.search(r"MIN_NORMALIZATION_RANGE\s*=\s*([0-9.eE+-]+)f", MIC_H.read_text())
    assert m, "MicConstants::MIN_NORMALIZATION_RANGE not found"
    return np.float32(float(m.group(1)))


def run(pcm: np.ndarray, tmp: Path, fps: float) -> np.ndarray:
    p = tmp / "in.pcm"
    pcm.astype("<i2").tofile(p)
    dump = tmp / f"level_{fps:g}.csv"
    subprocess.run([EXE, str(p), str(tmp / "out.csv"), str(fps), "0.25", "1", f"--level-dump={dump}"],
                   check=True, stdout=subprocess.DEVNULL)
    d = np.genfromtxt(dump, delimiter=",", names=True)
    assert len(d) > 100, len(d)
    return d


def own_level(pcm: np.ndarray, d: np.ndarray) -> np.ndarray:
    """AdaptiveMic::normalizeLevel of each frame's own samples [end - 256, end), in float32 as the firmware computes
    it (the sum is exact: at most 256 x 32768 < 2^24)."""
    ends = d["end_sample"].astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(np.abs(pcm.astype(np.int64)))])
    x = (((cs[ends] - cs[ends - FRAME]).astype(np.float32) / np.float32(FRAME)) / np.float32(32768.0))
    valley, peak = d["valley"].astype(np.float32), d["peak"].astype(np.float32)
    rng = np.maximum(min_range(), (peak - valley).astype(np.float32))
    return np.clip(((x - valley) / rng).astype(np.float32), np.float32(0.0), np.float32(1.0))


def scored(d: np.ndarray) -> np.ndarray:
    """Frames after warm-up whose window is contiguous with the previous one (no overrun dropped samples inside it),
    so their samples are exactly [end - 256, end) of the input."""
    e = d["end_sample"].astype(np.int64)
    ok = np.zeros(len(e), bool)
    ok[1:] = np.diff(e) == FRAME
    return ok & (e >= WARM_S * SR)


def own_level_error(pcm: np.ndarray, d: np.ndarray, col: str) -> float:
    m = scored(d)
    return float(np.max(np.abs(d[col][m] - own_level(pcm, d)[m])))


def multi_frame_updates(d: np.ndarray) -> float:
    """The share of scored frames that came in an update() with another frame."""
    m = scored(d)
    loops, n = np.unique(d["loop"][m], return_counts=True)
    return float(n[n > 1].sum() / n.sum())


def alternating(seconds: float = 20.0) -> np.ndarray:
    """Noise whose level alternates frame by frame (frame k = samples [256 k, 256 (k + 1))): loud on even frames,
    ten times quieter on odd ones."""
    rng = np.random.default_rng(3)
    n = int(seconds * SR) // FRAME * FRAME
    amp = np.where((np.arange(n) // FRAME) % 2 == 0, 3000.0, 300.0)
    return np.clip(np.round(rng.normal(0.0, 1.0, n) * amp), -32768, 32767).astype("<i2")


def loud_over_quiet(d: np.ndarray, col: str) -> float:
    """Among adjacent scored frames that came in the same update(), the share where the loud frame's value is above
    the quiet frame's."""
    m = scored(d)
    k = d["end_sample"].astype(np.int64) // FRAME - 1          # the frame's index in the input
    v, lp = d[col], d["loop"]
    good = tot = 0
    for i in range(1, len(d)):
        if m[i] and m[i - 1] and lp[i] == lp[i - 1]:
            a, b = (v[i - 1], v[i]) if k[i - 1] % 2 == 0 else (v[i], v[i - 1])   # (loud, quiet)
            good += a > b
            tot += 1
    assert tot > 100, tot
    return good / tot


@pytest.mark.parametrize("fps", [20.0, 60.0])
def test_each_frame_carries_its_own_level(fps, tmp_path):
    """A1 at device level: every frame's source 2 is the normalizer applied to its own samples, at a loop rate where
    most updates hold several frames (20 fps) and at the device's (60 fps)."""
    pcm, _ = S.scenario("A1")
    d = run(pcm, tmp_path, fps)
    assert own_level_error(pcm, d, "level") <= 1e-5


def test_the_old_per_update_level_fails_the_known_answer(tmp_path):
    """The mutant: the mic's level at the update (what source 2 was until 2026-12-07) is not each frame's own level
    when updates hold several frames, so the check above can fail."""
    pcm, _ = S.scenario("A1")
    d = run(pcm, tmp_path, 20.0)
    assert multi_frame_updates(d) > 0.5, multi_frame_updates(d)
    assert own_level_error(pcm, d, "mic_level") > 0.05


def test_frames_in_one_update_keep_their_own_levels(tmp_path):
    """Loud and quiet frames alternating: within an update the loud frame's level is above the quiet frame's (the
    old per-update level gave both the same value), and the mutant fails it."""
    pcm = alternating()
    d = run(pcm, tmp_path, 20.0)
    assert loud_over_quiet(d, "level") >= 0.95
    assert loud_over_quiet(d, "mic_level") <= 0.05
