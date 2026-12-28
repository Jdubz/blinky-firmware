"""Phase 3 tests of the on-chip RhythmSignals (docs/COUPLED_RHYTHM_PLAN_2026_12.md):

  L2 high band    the firmware's own high-band events (the frames where its traced count steps) land on the
                  synthetic snares: until 2026-12-03 HIGH_DELTA was 0.02 and the picker never fired on getHighFlux
  L4 no influence with the signals switched off (--no-rhythm-signals=1) every pre-existing output is byte-identical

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
PRE_EXISTING_COLUMNS = 24   # t_ms .. plp_phase; the signal columns are appended after them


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
    def prefix(path):  # noqa: E306
        return [",".join(line.split(",")[:PRE_EXISTING_COLUMNS]) for line in path.read_text().splitlines()]
    assert prefix(on["rows"]) == prefix(off["rows"])
    for k in ("pat", "frames", "acf"):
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
