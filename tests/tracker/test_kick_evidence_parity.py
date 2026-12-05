"""L3 for the kick evidence's header alone (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25): blinky-things/audio/KickEvidence.h
driven directly (the harness's --ke-driver) against kick_evidence_ref on random band streams, exact; the level table
in the header equal to the reference's; and the levels over 12 decades.

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import kick_evidence_ref as R

EXE = os.environ.get("TRACKER_HARNESS")
HEADER = Path(__file__).resolve().parents[2] / "blinky-things" / "audio" / "KickEvidence.h"
F = np.float32


def test_header_table_is_the_reference_table():
    """Runs without the harness: the header's log2 table, scaling constant and band edges are the reference's."""
    src = HEADER.read_text()
    tab = re.search(r"LOG2_TAB\[[^\]]*\]\s*=\s*\{([^}]*)\}", src).group(1)
    assert [int(x) for x in tab.replace("\n", " ").split(",") if x.strip()] == R.LOG2_TAB
    assert int(re.search(r"DB_Q8_PER_LOG2_Q16_Q24 = (\d+);", src).group(1)) == R.DB_Q8_PER_LOG2_Q16_Q24
    edges = re.search(r"EDGES\[NB \+ 1\]\s*=\s*\{([^}]*)\}", src).group(1).replace("LAST_BIN_END", "128")
    assert tuple(int(x) for x in edges.split(",")) == R.EDGES
    for name, val in (("K", R.K), ("BETA_Q8", R.BETA_Q8), ("U0", R.UPPER[0]), ("PEAK", R.PEAK)):
        assert int(re.search(rf"static constexpr int(?:32_t)? {name} = (\d+);", src).group(1)) == val, name
    assert re.search(r"FLOOR_Q8 = 60 \* 256;", src) and R.FLOOR_Q8 == 60 * 256


needs = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def driver(lines: list[str]) -> list[str]:
    r = subprocess.run([EXE, "--ke-driver"], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    return r.stdout.splitlines()


def stream(seed: int, n: int = 3000):
    """Random band means with structure: a background that drifts, sustained notes (steps lasting 2-12 frames),
    impulses in some bands, silent and empty stretches, and kick events at least 3 frames apart."""
    rng = np.random.default_rng(seed)
    db = np.full((n, 11), -45.0) + np.cumsum(rng.normal(0, 0.3, (n, 11)), axis=0) * 0.2
    db[:, :3] += 25.0
    i = 0
    while i < n:
        kind = rng.integers(0, 4)
        if kind == 0:      # a note
            ln = int(rng.integers(2, 13))
            db[i:i + ln, rng.integers(0, 11, rng.integers(3, 11))] += rng.uniform(5, 30)
        elif kind == 1:    # an impulse in some bands
            db[i, rng.choice(11, rng.integers(1, 12), replace=False)] += rng.uniform(3, 35)
        elif kind == 2 and rng.random() < 0.1:   # silence / empty upper bands
            db[i:i + 20, 3:] = -200.0
        i += int(rng.integers(1, 8))
    ev = np.zeros(n, bool)
    j = 5
    while j < n:
        ev[j] = True
        j += int(rng.integers(3, 15))
    mags = np.where(db < -190, 0.0, 10 ** (db / 20)).astype(F)
    return mags, ev


def fmt(v) -> str:
    return "nan" if math.isnan(v) else f"{v:.9g}"


@needs
@pytest.mark.parametrize("seed", range(6))
def test_driver_matches_the_reference(seed):
    mags, ev = stream(seed)
    cmds, want = [], []
    ke = R.KickEvidence()
    for i, (m, e) in enumerate(zip(mags, ev)):
        cmds.append("F %d %d " % (i, int(e)) + " ".join(f"{float(x):.9g}" for x in m))
        ds = ke.push(i, np.asarray([float(f"{float(x):.9g}") for x in m], F), bool(e))
        head = "-" if not ds else f"{ds[-1].frame},{ds[-1].p},{ds[-1].n},{int(ds[-1].kick)}"
        conf = float(ke.conf) if ke.have_conf else math.nan
        want.append((head, ke.decided, ke.confirmed, ke.abstained, conf))
        if i == 1500:      # a reset in the middle
            cmds.append("X")
            ke.reset()
            want.append(("ok",))
    got = driver(cmds)
    assert len(got) == len(want)
    for k, (g, w) in enumerate(zip(got, want)):
        if w == ("ok",):
            assert g == "ok", k
            continue
        parts = g.split(",")
        head = parts[0] if parts[0] == "-" else ",".join(parts[:4])
        rest = parts[1:] if parts[0] == "-" else parts[4:]
        assert head == w[0] and tuple(int(x) for x in rest[:3]) == w[1:4], (k, g, w)
        c = float(rest[3])
        assert (math.isnan(c) and math.isnan(w[4])) or abs(c - w[4]) <= 1e-6, (k, g, w)
    assert sum(1 for w in want if w[0] not in ("-", "ok")) > 200


@needs
def test_driver_levels_are_the_reference_levels():
    rng = np.random.default_rng(11)
    m = np.concatenate([(np.float32(10.0) ** rng.uniform(-9, 9, 5000)).astype(F), np.array([0.0, 1e-40, 1.0, 2.0], F)])
    got = [int(x) for x in driver([f"Q {float(x):.9g}" for x in m])]
    assert got == [R.q8_db(float(f"{float(x):.9g}")) for x in m]
