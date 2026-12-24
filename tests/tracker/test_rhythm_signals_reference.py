"""L3 parity of the firmware's RhythmSignals against the independent phase 2 references, R3 and L4, on the synthetic
scenarios A1-A13 (docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.1, 4.4-4.10). rhythm_xref.py says what each comparison
checks and which firmware-only choices it allows for; rhythm_signals_corpus.py runs the same on every corpus track.

test_rhythm_signals_parity.py checks the C++ against its mirror; a mirror copies the C++'s mistakes (the dead high
band passed it). These tests check the C++ against code written before the port. Each comparison has a named wrong
variant that must fail it (plan 3.3, test_mutant_is_caught).

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

import os

import pytest

import kick_evidence_xref as KX
import rhythm_xref as X
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 14)]
_cache: dict = {}


def runs(name, tmp_path_factory):
    """(base files, bias-0 files, signals-off files, base Run) for a scenario, one harness pass each."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(name)
        pcm, _ = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        base = X.harness(EXE, p, tmp / "base", ["--onset-pattern-bias=0.3"])
        bias0 = X.harness(EXE, p, tmp / "bias0", ["--onset-pattern-bias=0"])
        off = X.harness(EXE, p, tmp / "off", ["--onset-pattern-bias=0.3", "--no-rhythm-signals=1"])
        _cache[name] = (base, bias0, off, X.load(base))
    return _cache[name]


@pytest.mark.parametrize("name", SCENARIOS)
def test_firmware_matches_the_independent_reference(name, tmp_path_factory):
    """Kick and high-band events identical to rhythm_ref's picker on the same inputs and within one frame of
    phase2_study's; S1's lock sequence, lockSupport's closed form, S2's agree, S3's repPred/repN and peakiness as the
    references compute them from the firmware's own inputs."""
    run = runs(name, tmp_path_factory)[3]
    x = X.cross_reference(run)
    assert X.failures(x) == [], X.summary(x)


@pytest.mark.parametrize("name", SCENARIOS)
def test_events_are_unbiased(name, tmp_path_factory):
    """R3: kick and high-band events (and every per-frame input of RhythmSignals) byte-identical with the pattern
    bias at 0.3 and at 0."""
    base, bias0, _, _ = runs(name, tmp_path_factory)
    r = X.r3_check(base, bias0)
    assert r["inputs_identical"] and r["events_identical"], r
    k = KX.r3_check(base, bias0)                 # and the kick evidence's decisions (plan 4.25)
    assert k["kick_evidence_identical"], k


def test_the_bias_changes_the_picks_so_r3_is_not_vacuous(tmp_path_factory):
    """The bias must change the delivered onsets somewhere, or the R3 test above compares two identical runs."""
    changed = [n for n in SCENARIOS if X.r3_check(*runs(n, tmp_path_factory)[:2])["bias_changed_onsets"]]
    assert "A1" in changed and len(changed) >= 5, changed


@pytest.mark.parametrize("name", SCENARIOS)
def test_signals_do_not_influence_the_tracker(name, tmp_path_factory):
    """L4: with the signals off, the pre-existing rows' columns, the pattern dump, the frame dump and the acf trace are
    byte-identical."""
    base, _, off, _ = runs(name, tmp_path_factory)
    r = X.l4_check(base, off)
    assert all(v for k, v in r.items() if k.endswith("_identical")), r


# Every mutant but two has a scenario that catches it: s1_x2_other_family needs decisions that move between multiples,
# which A12's bass line gives (A1-A10 hold one period). s3_lock_rule_before (the study's S3 lock rule until 2026-12-05)
# changes the study's lock only through a re-open that differs before S1's first lock or at a switch, which no scenario
# has. s1_switch_mid_cycle needs a switch the supervisor takes inside a cycle: A12's and A16's were switches to a
# 176-frame cycle (six beats, a derived bar 4 x 44 from the 1.5-beat peak) over music that repeats every four beats,
# which the bar strengths' one estimator removes (2026-12-23, plan 9 "The candidates' strength: one estimator"); the
# corpus catches it on 10 of 18 tracks. The corpus has them all (with the old rule on both sides the study's lock
# diverged on reggaeton, amapiano, dnb-energetic and garage, run 47460010612), and rhythm_signals_corpus.py fails when a
# mutant is caught on no track.
CORPUS_ONLY_MUTANTS = {"s3_lock_rule_before", "s1_switch_mid_cycle"}
SYNTHETIC_MUTANTS = [m for m in X.MUTANTS if m not in CORPUS_ONLY_MUTANTS]


@pytest.mark.parametrize("mutant", SYNTHETIC_MUTANTS)
def test_mutant_is_caught(mutant, tmp_path_factory):
    """Plan 3.3: each named wrong variant fails the parity on at least one scenario."""
    caught = [n for n in SCENARIOS if X.mutant_failures(runs(n, tmp_path_factory)[3], mutant)]
    assert caught, f"{mutant} ({X.MUTANTS[mutant]}) passed parity on every scenario"


def test_r3_mutant_is_caught(tmp_path_factory):
    """Plan 4.4: events read from the biased picks fail the R3 check (on A1, where the bias moves picks)."""
    base, bias0, _, _ = runs("A1", tmp_path_factory)
    assert X.r3_mutant_check(base, bias0)


@pytest.mark.parametrize("name", ["A1", "A6", "A12", "A13"])
def test_source_vote_is_the_best_beat_lag(name, tmp_path):
    """Plan 4.6, S2's source votes, against a Python definition: on every valid decision, source 0's snapshot (the
    harness's --acf-snapshots) gives rhythm_ref.best_beat_lag, and both the study's vote (the acf trace) and the chip's
    (its D call) are that lag, the values equal within float precision. A13's sparse breakbeat puts the largest ACF
    values off the beat, A12's bass line adds a second family."""
    import fold_reference as FR
    import rhythm_ref as RR
    pcm, _ = S.scenario(name)
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    files = X.harness(EXE, p, tmp_path / "run", [f"--acf-snapshots={tmp_path / 'snap.csv'}"])
    run = X.load(files)
    snaps = {s["snap"]: s["x"] for s in FR.read_snapshots(tmp_path / "snap.csv")}
    d_rows = [ins for k, ins, _ in run.trace if k == "D"]
    checked = 0
    for ins, a in zip(d_rows, run.acf):
        x = snaps.get(int(a["snap_frame"]))
        if x is None or int(a["new_valid"]) != 1:
            continue
        lag, r = RR.best_beat_lag(x)
        assert (int(a["src0_lag"]), float(a["src0_r"])) == (lag, pytest.approx(r, abs=1e-6)), (int(a["snap_frame"]), lag, r)
        tol = X.SRC_TIE + float(a["src0_rtol"])
        if r > 0.05 + tol and r - float(a["src0_r2"]) > 2 * tol:   # a clear vote (not a precision tie)
            assert int(ins[2]) == lag and abs(ins[5] - r) <= tol, (int(a["snap_frame"]), ins[2], ins[5], lag, r, tol)
        checked += 1
    assert checked > 100


def test_support_check_fails_a_non_finite_firmware_support():
    """lockSupport traced as NaN after a lock (support unmeasured) is a mismatch, not skipped by max()."""
    rows = [(100, 1.0, 1.0, True), (110, float("nan"), 1.0, True), (120, 1.0, 1.0, True)]
    assert X._support_check(rows)["ema_max_err"] == float("inf")
    assert X._support_check([(100, 1.0, 1.0, True), (120, 1.0, 1.0, True)])["ema_max_err"] < 1e-12
