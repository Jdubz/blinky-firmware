"""L4 and the phase trace (plan 4.17): the full harness on synthetic audio with --phase-trace.

Asserted:
  L4            --phase-trace leaves the rows, signals trace, pattern dump, frame dump and ACF trace byte-identical (A1, A7)
  the trace     each cycle's pattern in the phase trace is the signals trace's P call, from the cycle's start (A1, A5, A7, A12)

Needs the host harness: TRACKER_HARNESS=build/tracker_harness. Each test prints what it measured.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
_cache: dict = {}


def scen(name, tmp_path_factory):
    """(the run with --phase-trace, its phase trace, the PCM, the run's directory) for a scenario."""
    if name not in _cache:
        pcm, _ = S.scenario(name)
        d = tmp_path_factory.mktemp(f"pf_{name}")
        p = d / f"{name}.pcm"
        pcm.tofile(p)
        pt = d / "run" / "phase.csv"
        run = G.load(G.harness(EXE, p, d / "run", [f"--phase-trace={pt}"]))
        _cache[name] = (run, G.read_phase_trace(pt), p, d)
    return _cache[name]


# --- L4 and the trace ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["A1", "A7"])
def test_l4_the_phase_trace_changes_no_output(name, tmp_path_factory):
    run, _, pcm, d = scen(name, tmp_path_factory)
    off = d / "off"
    off.mkdir(exist_ok=True)
    f = {k: off / f"{k}.csv" for k in ("rows", "pat", "frames", "acf", "sig")}
    subprocess.run([EXE, str(pcm), str(f["rows"]), "60", "0.25", "1", f"--pattern-dump={f['pat']}",
                    f"--frame-features={f['frames']}", f"--acf-trace={f['acf']}", f"--signals-trace={f['sig']}", G.PICKER_ONLY],
                   check=True)
    for k, p in f.items():
        assert Path(run.files[k]).read_bytes() == p.read_bytes(), k


@pytest.mark.parametrize("name", ["A1", "A5", "A7", "A12"])
def test_the_phase_trace_holds_the_trackers_pattern(name, tmp_path_factory):
    run, phase, _, _ = scen(name, tmp_path_factory)
    chk = G.pattern_check(run, phase)
    print(name, chk)
    assert chk["patterns"] > 50 and chk["mismatches"] == 0
