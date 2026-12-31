"""Phase 3 tests of the on-chip RhythmSignals (docs/COUPLED_RHYTHM_PLAN_2026_12.md):

  L2 high band    the firmware's own high-band events (the frames where its traced count steps) land on the
                  synthetic snares: until 2026-12-03 HIGH_DELTA was 0.02 and the picker never fired on getHighFlux
  L4 no influence with the signals switched off (--no-rhythm-signals=1) the tempo, the phase and the audio front end
                  are byte-identical (the pattern is the signals' own, so what reads it is not)

on the synthetic scenarios A1-A10. Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os
import subprocess

import pytest

import numpy as np

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 11)]
# what doesn't read the pattern (plp_pulse, plp_conf, plp_value and pattern_len are it; the picks read it as their bias,
# and pulse, onset and rhythm follow the picks and its confidence)
TRACKER_COLUMNS = ("t_ms", "phase", "beat_count", "bpm", "period_f", "frames", "level", "energy", "act", "periodicity",
                   "acf_peak", "source", "accent_phase", "plp_phase")


def run(tmp, name, extra=()):
    pcm, _ = S.scenario(name)
    p = tmp / "in.pcm"
    pcm.tofile(p)
    files = {k: tmp / f"{k}.csv" for k in ("rows", "pat", "frames", "acf", "sig")}
    subprocess.run([EXE, str(p), str(files["rows"]), "60", "0.25", "1", f"--pattern-dump={files['pat']}",
                    f"--frame-features={files['frames']}", f"--acf-trace={files['acf']}",
                    f"--signals-trace={files['sig']}", G.PICKER_ONLY, *extra], check=True)
    return files


@pytest.mark.parametrize("name", SCENARIOS)
def test_signals_do_not_influence_the_tracker(name, tmp_path):
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    on = run(tmp_path / "on", name)
    off = run(tmp_path / "off", name, ("--no-rhythm-signals=1",))

    def kept(path):
        lines = [line.split(",") for line in path.read_text().splitlines()]
        at = [lines[0].index(c) for c in TRACKER_COLUMNS]
        return [[row[i] for i in at] for row in lines]

    a, b = kept(on["rows"]), kept(off["rows"])
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    assert len(a) == len(b) and diff is None, (diff, diff is not None and (a[diff], b[diff]))
    for k in ("frames", "acf"):
        assert on[k].read_bytes() == off[k].read_bytes(), k


@pytest.mark.parametrize("name", ["A4", "A5", "A6"])
def test_firmware_high_band_events_find_the_snares(name, tmp_path):
    """The chip's high-band events at its real input scale. Hats share the band, so only recall is asked of them."""
    f = run(tmp_path, name)
    _, truth = S.scenario(name)
    trace = G.parse_trace(f["sig"])
    frames, prev = [], 0
    for kind, ins, out in trace:
        if kind == "F" and out[11] > prev:
            frames.append(ins[0])
        if kind == "F":
            prev = out[11]
    snares = np.asarray([s for s in truth.snares if s >= 0.1])
    assert len(frames) > 0, "the high-band picker never fired"
    sc = G.event_score(np.asarray(frames) / G.FPS, snares)
    assert sc["recall"] >= 0.9, sc
