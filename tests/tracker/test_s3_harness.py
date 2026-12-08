"""S3, the section memory (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.7, with the kick gate of 4.25), in the full harness:

  L3  the firmware's counts against the reference's (s3_xref.replay: repetition.Q8Repetition over the firmware's
      cycles, lock, kick events and kick-evidence decisions), bin for bin, after every cycle call on A1-A13; its
      mutants must fail it. rhythm_xref's parity compares the traced repPred and repN; this compares the counts.

Until 2026-12-08 the pattern-sequence table's and the cycle choice's harness tests (now removed with them) carried this
comparison beside their own.

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os

import pytest

import rhythm_xref as X
import s3_xref as SX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 14)]
_cache: dict = {}


def runs(name, tmp_path_factory):
    """(Run, s3-dump path) for a scenario."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"s3_{name}")
        pcm, _ = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        dump = tmp / "s3dump.csv"
        on = X.harness(EXE, p, tmp / "on", [f"--s3-dump={dump}"])
        _cache[name] = (X.load(on), dump)
    return _cache[name]


@pytest.mark.parametrize("name", SCENARIOS)
def test_firmware_matches_the_reference(name, tmp_path_factory):
    run, dump = runs(name, tmp_path_factory)
    x = SX.replay(run, dump)
    assert x["cycles"] > 10 and x["dumps"] == x["cycles"] + 1 and x["active"] > 10, x["cycles"]
    assert SX.failures(x) == [], SX.failures(x)


@pytest.mark.parametrize("mutant", list(SX.MUTANTS))
def test_mutant_is_caught(mutant, tmp_path_factory):
    caught = []
    for n in SCENARIOS:
        run, dump = runs(n, tmp_path_factory)
        if SX.mutant_failures(run, dump, mutant):
            caught.append(n)
            break
    assert caught, f"{mutant} ({SX.MUTANTS[mutant]}) passed parity on every scenario"
