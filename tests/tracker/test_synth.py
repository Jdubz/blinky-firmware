"""Tests of the synthetic audio fixture itself (docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.2)."""

import numpy as np
import pytest

import synth as S

ALL = [f"A{i}" for i in range(1, 11)]


@pytest.mark.parametrize("name", ALL)
def test_deterministic(name):
    a, ta = S.scenario(name, seed=1)
    b, tb = S.scenario(name, seed=1)
    assert a.tobytes() == b.tobytes()
    assert ta == tb


def test_seed_changes_the_noise():
    assert S.scenario("A1", seed=1)[0].tobytes() != S.scenario("A1", seed=2)[0].tobytes()


def onset_s(pcm, t, lo=0.005, hi=0.030):
    """First sample at or above 10% of the local peak, near t."""
    x = np.abs(pcm.astype(float))
    i0, i1 = int((t - lo) * S.SR), int((t + hi) * S.SR)
    seg = x[max(0, i0):i1]
    return (max(0, i0) + int(np.argmax(seg >= 0.1 * seg.max()))) / S.SR


@pytest.mark.parametrize("name", ["A1", "A2", "A7", "A10"])
def test_truth_kicks_match_the_audio(name):
    pcm, tr = S.scenario(name)
    err = [abs(onset_s(pcm, k) - k) for k in tr.kicks if k + 0.05 < tr.duration]
    assert np.median(err) <= 0.001 and max(err) <= 0.002


def test_level_is_the_device_level():
    pcm, _ = S.scenario("A1")
    rms_dbfs = 20 * np.log10(np.sqrt(np.mean(pcm.astype(float) ** 2)) / 32768)
    assert rms_dbfs == pytest.approx(S.MIX_RMS_DBFS + S.DEVICE_LEVEL_DB, abs=0.5)


def test_scenario_truths():
    _, a1 = S.scenario("A1")
    assert len(a1.kicks) == 128 and a1.beat_s == pytest.approx(60 / 128) and not a1.snares
    _, a2 = S.scenario("A2")
    assert a2.sections == [pytest.approx(30.0)]
    assert np.diff(a2.kicks)[-1] == pytest.approx(60 / 132, abs=1e-4)
    _, a3 = S.scenario("A3")
    gap = np.diff(a3.kicks).max()
    assert gap == pytest.approx(15.0 + 60 / 128, abs=1e-3)
    _, a4 = S.scenario("A4")
    assert a4.snares and min(a4.snares) >= 30.0 - 1e-6
    _, a7 = S.scenario("A7")
    grid = 60 / 128
    off = [((k + grid / 2) % grid) - grid / 2 for k in a7.kicks]
    shifted = [o for k, o in zip(a7.kicks, off) if a7.sections[0] <= k < a7.sections[1]]
    plain = [o for k, o in zip(a7.kicks, off) if k < a7.sections[0]]
    assert np.allclose(shifted, 0.040, atol=1e-4) and np.allclose(plain, 0.0, atol=1e-4)
    _, a8 = S.scenario("A8")
    assert not a8.kicks and not a8.snares and a8.hats
    _, a10 = S.scenario("A10")
    assert 0.7 * 128 < len(a10.kicks) < 0.9 * 128


def test_noise_scenario_has_no_events():
    pcm, a9 = S.scenario("A9")
    assert not a9.kicks and not a9.snares and not a9.hats
    assert np.sqrt(np.mean(pcm.astype(float) ** 2)) > 0
