"""R3 and L4 of the firmware's RhythmSignals on the synthetic scenarios A1-A13 (docs/COUPLED_RHYTHM_PLAN_2026_12.md
3.1, 4.4): its events and inputs are unbiased (byte-identical with the pattern bias at 0.3 and 0, and the bias does
move the picks, so the check isn't vacuous; its named wrong variant, events from the biased picks, fails it), and with
the signals off (at bias 0: the bias reads the pattern, which is the signals') every output but the pattern's is
byte-identical.

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os

import pytest

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 14)] + ["A1+room", "ghosts"]   # these two lock: the bias has a pattern to act on
_cache: dict = {}


def runs(name, tmp_path_factory):
    """(base files, bias-0 files, signals-off files at bias 0) for a scenario, one harness pass each."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(name)
        pcm = S.ghost_hats().render() if name == "ghosts" else S.scenario(name)[0]
        p = tmp / "in.pcm"
        pcm.tofile(p)
        base = G.harness(EXE, p, tmp / "base", ["--onset-pattern-bias=0.3"])
        bias0 = G.harness(EXE, p, tmp / "bias0", ["--onset-pattern-bias=0"])
        off = G.harness(EXE, p, tmp / "off", [G.L4_BIAS, "--no-rhythm-signals=1"])
        _cache[name] = (base, bias0, off)
    return _cache[name]


@pytest.mark.parametrize("name", SCENARIOS)
def test_events_are_unbiased(name, tmp_path_factory):
    """R3: kick and high-band events (and every per-frame input of RhythmSignals) byte-identical with the pattern
    bias at 0.3 and at 0."""
    base, bias0, _ = runs(name, tmp_path_factory)
    r = G.r3_check(base, bias0)
    assert r["inputs_identical"] and r["events_identical"], r
    k = G.ke_r3_check(base, bias0)   # and the kick evidence's decisions (plan 4.25)
    assert k["kick_evidence_identical"], k


def test_the_bias_changes_the_picks_so_r3_is_not_vacuous(tmp_path_factory):
    """The bias must change the delivered onsets somewhere, or the R3 test above compares two identical runs."""
    changed = [n for n in SCENARIOS if G.r3_check(*runs(n, tmp_path_factory)[:2])["bias_changed_onsets"]]
    assert "ghosts" in changed and len(changed) >= 5, changed


@pytest.mark.parametrize("name", SCENARIOS)
def test_signals_do_not_influence_the_tracker(name, tmp_path_factory):
    """L4: with the signals off, every row column but theirs and the pattern's, the frame dump (picks included) and the
    acf trace are byte-identical."""
    _, bias0, off = runs(name, tmp_path_factory)
    r = G.l4_check(bias0, off)
    assert all(v for k, v in r.items() if k.endswith("_identical")), r


def test_r3_mutant_is_caught(tmp_path_factory):
    """Plan 4.4: events read from the biased picks fail the R3 check (on the ghost hats, where the bias moves picks)."""
    base, bias0, _ = runs("ghosts", tmp_path_factory)
    assert G.r3_mutant_check(base, bias0)
