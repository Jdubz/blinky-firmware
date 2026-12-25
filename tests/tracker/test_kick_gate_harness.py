"""The kick gate in the full harness (plan 4.25, owner-approved 2026-12-06): S3 learns each kick event as a hit only
where its slot confirms at least half the busiest slots' rate.

  L4  with the gate off (--no-kick-gate=1) every output outside S3's, the trust Q's and the pattern lock signal's is
      byte-identical (gate_support.gate_l4_check), on scenarios where the kick evidence rejects events (A12h, A12p,
      A15, A15c, A16, the kit) and where it doesn't (A1); with no event rejected everything is identical; the gate
      really acts somewhere

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os

import pytest

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = ["A1", "A12h", "A12p", "A15", "A15c", "A16", "kit"]
_cache: dict = {}


def runs(name, tmp_path_factory):
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"kg_{name}")
        if name == "kit":
            pcm = S.kit_track().render()
        else:
            pcm, _ = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        on = G.harness(EXE, p, tmp / "on")
        off = G.harness(EXE, p, tmp / "off", ["--no-kick-gate=1"])
        _cache[name] = (on, off, G.kick_decisions(on["sig"]))
    return _cache[name]


def rejected(decisions) -> int:
    """The kick events the chip's kick evidence rejected (its traced decisions)."""
    return sum(not k for _, _, k in decisions)


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_gate_off_changes_nothing_else(name, tmp_path_factory):
    on, off, decisions = runs(name, tmp_path_factory)
    r = G.gate_l4_check(on, off)
    print(f"\n{name}: {r}")
    assert G.gate_l4_failures(r) == [], r
    if rejected(decisions) == 0:      # no event rejected: the gate keeps every bin, so nothing differs at all
        assert r["gate_lines_differ"] == 0, r


def test_the_gate_acts(tmp_path_factory):
    acted = {n: G.gate_l4_check(*runs(n, tmp_path_factory)[:2])["gate_lines_differ"] for n in SCENARIOS}
    print(f"\ntrace lines where S3 or the trust differ with the gate: {acted}")
    assert sum(v > 0 for v in acted.values()) >= 2, acted
