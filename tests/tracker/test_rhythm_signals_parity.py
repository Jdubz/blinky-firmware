"""Phase 3 tests of the on-chip RhythmSignals (docs/COUPLED_RHYTHM_PLAN_2026_12.md):

  L3 parity       the harness traces every call the tracker makes into RhythmSignals; the Python mirror
                  (rhythm_signals_ref.py) replays them and must give the same outputs after every call
  L4 no influence with the signals switched off (--no-rhythm-signals=1) every pre-existing output is byte-identical

on the synthetic scenarios A1-A10. Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os
import subprocess

import pytest

import rhythm_signals_ref as M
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
                    f"--signals-trace={files['sig']}", *extra], check=True)
    return files


@pytest.mark.parametrize("name", SCENARIOS)
def test_firmware_matches_the_mirror(name, tmp_path):
    f = run(tmp_path, name)
    trace = M.parse_trace(f["sig"])
    assert any(k == "D" for k, _, _ in trace) and any(k == "C" for k, _, _ in trace)
    res = M.compare(trace, M.replay(trace))
    assert all(v == 0 for v in res["mismatches"].values()), res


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
