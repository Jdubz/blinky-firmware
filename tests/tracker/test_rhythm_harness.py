"""L2 tests: the harness's coupled-rhythm hooks and diagnostics on synthetic audio with known truth
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.1, 4.1-4.3). Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C
import diagnostics_study as D
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def run(tmp: Path, pcm: np.ndarray, tag: str, extra=()):
    p = tmp / "in.pcm"
    pcm.tofile(p)
    out, pd, ff = tmp / f"{tag}.csv", tmp / f"{tag}_pat.csv", tmp / f"{tag}_frames.csv"
    subprocess.run([EXE, str(p), str(out), "60", "0.25", "1", f"--pattern-dump={pd}", f"--frame-features={ff}",
                    *extra], check=True)
    return (np.genfromtxt(out, delimiter=",", names=True), C.read_patterns(pd),
            np.genfromtxt(ff, delimiter=",", names=True), out.read_bytes())


def lag_of(det, kicks):
    near = [d - kicks[np.argmin(abs(kicks - d))] for d in det]
    near = [x for x in near if abs(x) < 0.1]
    return float(np.median(near)) if near else 0.0


def scored(rows, pats, truth, extra_lag=None):
    det, _ = C.edges(rows)
    k = np.asarray(truth.kicks)
    lag = lag_of(det, k) if extra_lag is None else extra_lag
    end = float(rows["t_ms"][-1] / 1000.0)
    return C.score_windows(rows, pats, k, np.asarray(truth.snares), det - lag, lag, truth.beat_s, end), lag


@pytest.fixture(scope="module")
def a1(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("a1")
    pcm, truth = S.scenario("A1")
    return tmp, pcm, truth, run(tmp, pcm, "base")


def test_harness_is_deterministic(a1):
    tmp, pcm, _, base = a1
    assert run(tmp, pcm, "again")[3] == base[3]


def test_oracle_hook_passthrough_is_byte_identical(a1):
    """The hook installed but overriding no source changes nothing."""
    tmp, pcm, truth, base = a1
    of = tmp / "o.txt"
    np.savetxt(of, np.asarray(truth.kicks), fmt="%.6f")
    assert run(tmp, pcm, "pass", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources="])[3] == base[3]


def test_a1_baseline_tracker_is_right(a1):
    """A steady four-on-the-floor at 128 BPM: the plan's baseline that must be right."""
    _, _, truth, (rows, pats, _, _) = a1
    (wins, _, _), _ = scored(rows, pats, truth)
    assert np.nanmean([w["T1"] for w in wins]) >= 0.9
    assert np.nanmean([w["T3"] for w in wins]) >= 0.7


def test_oracle_on_true_kicks_locks(a1):
    tmp, pcm, truth, (rows, _, frames, _) = a1
    det, _ = C.edges(rows)
    lag = lag_of(det, np.asarray(truth.kicks))
    delay = D.bassflux_delay(frames, np.asarray(truth.kicks))
    of = tmp / "o2.txt"
    np.savetxt(of, D.oracle_times(np.asarray(truth.kicks), delay), fmt="%.6f")
    r, p, _, _ = run(tmp, pcm, "o2", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources=012"])
    (wins, _, _), _ = scored(r, p, truth, extra_lag=lag)
    assert np.nanmean([w["T1"] for w in wins]) >= 0.95
    assert np.nanmean([w["T3"] for w in wins]) >= 0.9


def test_oracle_shift_moves_the_T3_offset(a1):
    tmp, pcm, truth, (rows, _, frames, _) = a1
    det, _ = C.edges(rows)
    k = np.asarray(truth.kicks)
    lag = lag_of(det, k)
    delay = D.bassflux_delay(frames, k)
    offs = []
    for shift in (0.0, 0.040):
        of = tmp / f"os{shift}.txt"
        np.savetxt(of, D.oracle_times(k + shift, delay), fmt="%.6f")
        r, p, _, _ = run(tmp, pcm, f"os{shift}", [f"--rhythm-oracle={of}", "--rhythm-oracle-sources=012"])
        (_, off, _), _ = scored(r, p, truth, extra_lag=lag)
        offs.append(off)
    assert offs[1] - offs[0] == pytest.approx(0.040, abs=0.010)


def test_offset_decomposition_on_a1(a1):
    """D3's arithmetic: T3 offset (output phase) ~= kick->bass-flux delay - detection lag, within a frame."""
    _, _, truth, (rows, pats, frames, _) = a1
    (_, off, _), lag = scored(rows, pats, truth)
    delay = D.bassflux_delay(frames, np.asarray(truth.kicks))  # audio clock, shared by harness and truth
    assert off == pytest.approx(delay - lag, abs=0.016), f"offset {off:.4f} delay {delay:.4f} lag {lag:.4f}"


def test_bias_only_removes_detections(a1):
    tmp, pcm, _, (rows_on, _, _, _) = a1
    rows_off = run(tmp, pcm, "off", ["--onset-pattern-bias=0"])[0]
    on, _ = C.edges(rows_on)
    off, _ = C.edges(rows_off)
    kept = [np.min(abs(off - d)) <= 0.020 for d in on] if len(off) else []
    assert len(on) <= len(off)
    assert np.mean(kept) >= 0.99


def test_fractional_fold_puts_the_accent_on_the_bass_flux_peak(tmp_path_factory):
    """Plan 4g: with the accent and pattern folded at the fractional period, the D3 residual is within a frame
    at tempos whose period sits far from an integer (it was 14-30 ms with the integer fold); and the harness's
    --plp-fold-integer=1 brings the old shift back, so the A/B switch is real."""
    tmp = tmp_path_factory.mktemp("frac")
    new = {r["bpm"]: r for r in D.mode_fractional(EXE, 60.0, tmp)}
    old = {r["bpm"]: r for r in D.mode_fractional(EXE, 60.0, tmp, ("--plp-fold-integer=1",))}
    for bpm in (122.0, 126.7, 131.3, 135.0):
        assert abs(new[bpm]["residual_ms"]) <= 16.0, (bpm, new[bpm])
        assert abs(old[bpm]["residual_ms"]) > abs(new[bpm]["residual_ms"]), (bpm, old[bpm], new[bpm])
