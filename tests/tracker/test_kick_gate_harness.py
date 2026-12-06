"""The kick gate in the full harness (plan 4.25, owner-approved 2026-12-06): S3 and the cycle choice learn each kick
event as a hit only where its slot confirms at least half the busiest slots' rate.

  L3  the chip against the references with the gate, on the chip's kick-evidence decisions as of each cycle call
      (rhythm_xref.kick_decisions): the mirror (rhythm_signals_ref.replay), S3 and the cycle choice
      (cycle_choice_xref.replay, exact Q8 counts) and the table (pattern_sequence_xref.replay), on scenarios where the
      kick evidence rejects events (A12h, A12p, A15, A15c, A16, the kit) and where it doesn't (A1)
  L4  with the gate off (--no-kick-gate=1) every output outside S3's, the trust Q's, the table's and the cycle choice's
      is byte-identical (rhythm_xref.gate_l4_check); with no event rejected (A1) everything is identical; the gate
      really acts somewhere
  mutants  a gate at a quarter of the reference rate, the decisions read a cycle late, and the cycle choice learning
      every hit: each fails the parity where the gate acts. (Reading them at the end of the run, a look-ahead, differs
      only where an event still pending at its cycle call is later rejected; on A16 none was, so it can't be a
      must-fail case there.)

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import cycle_choice_ref as R
import cycle_choice_xref as CX
import pattern_sequence_xref as PX
import repetition as REP
import rhythm_signals_ref as M
import rhythm_xref as X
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
        cc, ps = tmp / "cc_on.csv", tmp / "ps_on.csv"
        on = X.harness(EXE, p, tmp / "on", [f"--cc-dump={cc}", f"--ps-dump={ps}"])
        off = X.harness(EXE, p, tmp / "off", ["--no-kick-gate=1"])
        _cache[name] = (on, off, X.load(on), cc, ps)
    return _cache[name]


def rejected(run) -> int:
    return sum(not k for _, _, k in run.decisions)


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_chip_matches_the_references_with_the_gate(name, tmp_path_factory):
    on, _, run, cc, ps = runs(name, tmp_path_factory)
    mirror = M.compare(run.trace, M.replay(run.trace, run.decisions))
    assert all(v == 0 for v in mirror["mismatches"].values()), mirror
    x = CX.replay(run, on["sig"], cc)
    assert x["cycles"] > 10 and CX.failures(x) == [], CX.failures(x)
    y = PX.replay(run, on["sig"], ps)
    assert PX.failures(y) == [], PX.failures(y)
    print(f"\n{name}: decisions {len(run.decisions)}, rejected {rejected(run)}, cycles {x['cycles']}")


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_gate_off_changes_nothing_else(name, tmp_path_factory):
    on, off, run, _, _ = runs(name, tmp_path_factory)
    r = X.gate_l4_check(on, off)
    print(f"\n{name}: {r}")
    assert X.gate_l4_failures(r) == [], r
    if rejected(run) == 0:      # no event rejected: the gate keeps every bin, so nothing differs at all
        assert r["gate_lines_differ"] == 0, r


def test_the_gate_acts(tmp_path_factory):
    acted = {n: X.gate_l4_check(*runs(n, tmp_path_factory)[:2])["gate_lines_differ"] for n in SCENARIOS}
    print(f"\ntrace lines where S3, the trust, the table or the choice differ with the gate: {acted}")
    assert sum(v > 0 for v in acted.values()) >= 2, acted


def acting(tmp_path_factory) -> str:
    return max(SCENARIOS, key=lambda n: X.gate_l4_check(*runs(n, tmp_path_factory)[:2])["gate_lines_differ"])


def _quarter(c, n):
    c, n = [int(x) for x in c], [int(x) for x in n]
    nmax = max(n) if n else 0
    C = sum(ci for ci, ni in zip(c, n) if 2 * ni >= nmax)
    N = sum(ni for ni in n if 2 * ni >= nmax)
    return np.array([4 * (2 * ci + 1) * (N + 1) >= (ni + 1) * (2 * C + 1) for ci, ni in zip(c, n)], bool)


class _patch(X._patch):
    pass


def test_mutant_quarter_threshold_fails_parity(tmp_path_factory):
    name = acting(tmp_path_factory)
    on, _, run, cc, _ = runs(name, tmp_path_factory)
    with _patch(REP, "gate_keep", _quarter):
        assert CX.failures(CX.replay(run, on["sig"], cc)), name


def test_mutant_decisions_read_a_cycle_late_fail_parity(tmp_path_factory):
    """Each decision read only from the cycle call after the one it preceded (the gate a cycle behind the kick
    evidence): the cycle's own rejected events are read as confirmed."""
    name = acting(tmp_path_factory)
    on, _, run, cc, _ = runs(name, tmp_path_factory)
    calls = [i for i, (k, _, _) in enumerate(run.trace) if k == "C"]

    def next_call(i):
        nxt = [c for c in calls if c > i]
        return nxt[1] if len(nxt) > 1 else len(run.trace)
    late = [(next_call(i), f, k) for i, f, k in run.decisions]
    orig = run.decisions
    run.decisions = late
    try:
        fails = CX.failures(CX.replay(run, on["sig"], cc))
    finally:
        run.decisions = orig
    assert fails, name


def test_mutant_cycle_choice_learns_every_hit_fails_parity(tmp_path_factory):
    name = acting(tmp_path_factory)
    on, _, run, cc, _ = runs(name, tmp_path_factory)
    orig = R.CycleChoiceRef.cycle

    def no_keep(self, hits, s3a, s3b, period_f, novel, to_next=None, keep=None):
        return orig(self, hits, s3a, s3b, period_f, novel, to_next, None)
    with _patch(R.CycleChoiceRef, "cycle", no_keep):
        assert CX.failures(CX.replay(run, on["sig"], cc)), name
