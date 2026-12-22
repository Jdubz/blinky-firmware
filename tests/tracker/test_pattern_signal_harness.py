"""L2 for the pattern lock signal (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27): the candidates and the lock rule through
the host harness on the synthetic scenarios (tests/tracker/synth.py), with the study's real-output parity on each.
Needs the host harness: TRACKER_HARNESS=build/tracker_harness."""

from __future__ import annotations

import os

import numpy as np
import pytest

import harness_lag as HL
import pattern_signal_study as S
import synth as SY

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = S.FPS


def synthetic(name: str, tmp_path, shift: int = 0, seed: int = 1):
    pcm, truth = SY.scenario(name)
    p = S.shifted_pcm(pcm, shift, tmp_path / f"in_{shift}_{seed}.pcm")
    run = S.run_harness(EXE, p, tmp_path / f"o_{shift}_{seed}", seed, 60.0)
    sh = shift / S.SAMPLE_RATE
    oracle = (np.asarray(truth.kicks) + HL.KICK_EVENT_S + sh) * FPS
    cc = S.candidate_cycles(run, oracle, parity_ref=(shift == 0 and seed == 1))
    sig = {p_: S.signal_of(cc["cycles"][p_], cc["known"]) for p_ in S.PREDICTORS}
    if shift == 0 and seed == 1:
        assert S.parity(cc, sig) > 0
    return truth, cc, sig, sh


def locked_share(sig: dict, t_from: float, t_to: float, sh: float = 0.0) -> float:
    times = sig["frames"] / FPS - sh
    g = np.arange(t_from, t_to, 0.1)
    return float(S.state_on(times, sig["locked"], g).mean())


def preds_s(cyc, sh: float = 0.0) -> np.ndarray:
    """Every cycle's h = 1 predictions in seconds on the audio clock, less the kick events' known lag."""
    out = [s + np.flatnonzero(m) * (p / len(m)) for _f, s, p, m in cyc]
    return np.sort(np.concatenate(out)) / FPS - HL.KICK_EVENT_S - sh if out else np.zeros(0)


def test_a1_steady_four_on_the_floor_locks_and_holds(tmp_path):
    truth, cc, sig, _ = synthetic("A1", tmp_path)
    assert locked_share(sig["K"], 10.0, 58.0) >= 0.9
    assert S.flips_per_min(sig["K"]["frames"], sig["K"]["locked"], 10 * FPS, 58 * FPS) <= 1.0
    for p in ("K_freeze", "K_hold"):                    # without a break or a pattern change they are K
        assert [list(c[3]) for c in cc["cycles"][p][200:]] == [list(c[3]) for c in cc["cycles"]["K"][200:]], p


def test_a3_freeze_predicts_the_entry_and_the_lock_returns(tmp_path):
    """8 bars of breakdown (15 s) from 30 s: longer than the fold's 12.7 s, so K has nothing to fold at the return
    (plan 4.26's L2 finding) and K_freeze, which skips the silent epochs, predicts the returning kick's beat. The lock
    goes off in the break (8 misses) and is back within 4 s of the return.
    (2026-12-21, #531) Within a beat, not 50 ms: until the lag-20 seed, the break's last decision was source 1's
    lag-20 flank peak x 3 = 60 frames (2.05 beats, plan 4.6), held through the gap, and its cycle put three predictions
    in the entry's beat, one 32 ms from it. With the true 3-beat cycle (87 frames against 87.9) the frozen fold drifts
    about 0.9 frame a cycle over the 15 s gap and predicts the return 192 ms early: the memory holds, the grid doesn't."""
    truth, cc, sig, _ = synthetic("A3", tmp_path)
    entry = min(k for k in truth.kicks if k > 40.0)
    near = lambda pr: bool((np.abs(pr - entry) <= 60 / 128).any())    # noqa: E731  (A3 is 128 BPM: a beat)
    assert not near(preds_s(cc["cycles"]["K"]))
    assert near(preds_s(cc["cycles"]["K_freeze"]))
    assert locked_share(sig["K"], 38.0, entry - 0.5) == 0.0
    assert locked_share(sig["K"], entry + 4.0, entry + 10.0) == 1.0


def test_a9_room_noise_never_locks(tmp_path):
    _, cc, sig, _ = synthetic("A9", tmp_path)
    for p in S.CANDIDATES:
        assert not sig[p]["locked"].any(), p


def test_a10_dropped_kicks_keep_the_lock(tmp_path):
    """20% of the kicks dropped: three misses in a row are rare, eight rarer; the lock holds."""
    _, cc, sig, _ = synthetic("A10", tmp_path)
    assert locked_share(sig["K"], 15.0, 58.0) >= 0.9


def test_a1_signal_repeats_under_a_quarter_frame_shift(tmp_path):
    """64 samples of silence before A1: a sub-frame shift, nothing audible. The predicted times and the lock state
    must repeat (the agreement at 25 ms and the lock agreement at least 0.9)."""
    _, cc0, sig0, _ = synthetic("A1", tmp_path)
    _, cc1, sig1, sh = synthetic("A1", tmp_path, shift=64)
    a, b = preds_s(cc0["cycles"]["K"]), preds_s(cc1["cycles"]["K"], sh)
    assert S.agreement(a, b, (12.0, 58.0), S.AGREE_TOL) >= 0.9
    g = np.arange(12.0, 58.0, 0.1)
    st0 = S.state_on(sig0["K"]["frames"] / FPS, sig0["K"]["locked"], g)
    st1 = S.state_on(sig1["K"]["frames"] / FPS - sh, sig1["K"]["locked"], g)
    assert float((st0 == st1).mean()) >= 0.9
