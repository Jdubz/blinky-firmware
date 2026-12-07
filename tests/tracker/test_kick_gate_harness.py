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
      every hit: each fails the parity where the gate acts. Reading them at the end of the run (a look-ahead) differs
      only where an event still pending at its cycle call is later rejected, which no scenario guarantees (on A16 none
      was); the pending rule's driver case below (tracker_harness --rs-driver, a constructed call trace) is built so
      that it does, and the look-ahead fails there (restored 2026-12-07).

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
    C = sum(ci * ci for ci in c)
    N = sum(ci * ni for ci, ni in zip(c, n))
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

    def no_keep(self, hits, s3a, s3b, period_f, novel, to_next=None, keep=None, seg=None, seg_keep=None):
        return orig(self, hits, s3a, s3b, period_f, novel, to_next, None, seg, None)
    with _patch(R.CycleChoiceRef, "cycle", no_keep):
        assert CX.failures(CX.replay(run, on["sig"], cc)), name


# --- the pending rule, on a constructed call trace (tracker_harness --rs-driver) -------------------------------------

PERIOD = 32          # frames: a 16-bin cycle
START = 100          # the first cycle call (the kick evidence's ring is full by then)
LATE = 29            # the late event's frame in its cycle: decided at +33, after the next cycle's call at +32


def pending_trace(n_cycles: int = 40) -> list[str]:
    """Every cycle (starting a quarter frame before its call): a kick on its first frame and a bass event on frame LATE
    (bin round(29.25 / 2) = 15, inside the cycle's window, which ends half a bin before the next start). The kick evidence (plan 4.25) decides each event 4
    frames later: the kick, a 40 dB impulse over every upper band, is confirmed; the bass, under a 20 dB step held over
    its whole 9-frame window (frames 25-33), reads P = 0 and is rejected, on the frame after the next cycle's call. So
    the chip learns every bass event as confirmed (not rejected yet: the pending rule), and its bin keeps (c = n), where
    reading the final flags (the look-ahead) would gate it from its second cycle."""
    lines = []
    lo, step, kick = 1e-3, 1e-2, 1e-1
    for f in range(START - 20, START + n_cycles * PERIOD + 8):
        k = (f - START) % PERIOD
        is_kick, is_late = f >= START - PERIOD and k == 0, f >= START - PERIOD and k == LATE
        bands = [lo] * 11
        if f >= START - PERIOD and (k >= LATE - 4 or k <= (LATE + 4) - PERIOD):
            bands = [lo] * 3 + [step] * 8
        if is_kick:
            bands = [lo] * 3 + [kick] * 8
        flux = 1.0 if (is_kick or is_late) else 0.0
        lines.append("F," + ",".join(f"{x:.9g}" for x in [f, flux, 0.0, 100.0 if flux else 0.0] + bands))
        if f >= START and k == 0:
            # each cycle began a quarter frame before the call (a fractional start, as the tracker's are: an event
            # exactly half a bin from two bins would bin by float rounding in the references' seconds)
            lines.append(f"C,{f},0.25,{PERIOD}")
    return lines


def pending_run(tmp_path_factory):
    if "pending" not in _cache:
        d = tmp_path_factory.mktemp("kg_pending")
        import subprocess
        subprocess.run([EXE, f"--rs-driver={d}"], input="\n".join(pending_trace()) + "\n", text=True, check=True)
        sig = d / "sig.csv"
        run = X.Run(trace=M.parse_trace(sig), frames=None, acf=None, pats=[], rows_path=None,
                    files={"sig": sig}, decisions=X.kick_decisions(sig))
        _cache["pending"] = (run, sig, d / "cc.csv", d / "ps.csv")
    return _cache["pending"]


def test_pending_rule_driver_case(tmp_path_factory):
    """The constructed trace does what pending_trace says (the bass rejected after its cycle's call, the kicks
    confirmed), the chip keeps the bass bin as hits (S3's alpha at bin 15 grows every cycle), and the mirror, S3's and
    the cycle choice's references and the table's match the chip exactly on it."""
    run, sig, cc, ps = pending_run(tmp_path_factory)
    calls = [i for i, (k, _, _) in enumerate(run.trace) if k == "C"]
    late = [(i, f, k) for i, f, k in run.decisions if (f - START) % PERIOD == LATE]
    kicks = [(i, f, k) for i, f, k in run.decisions if (f - START) % PERIOD == 0]
    assert len(late) > 30 and not any(k for _, _, k in late), late[:3]
    assert len(kicks) > 30 and all(k for _, _, k in kicks), kicks[:3]
    for i, f, _ in late:     # decided after the call that ends its cycle
        end = next(c for c in calls if int(run.trace[c][1][0]) > f)
        assert i > end, (i, f, end)
    mirror = M.compare(run.trace, M.replay(run.trace, run.decisions))
    assert all(v == 0 for v in mirror["mismatches"].values()), mirror
    x = CX.replay(run, sig, cc)
    assert x["cycles"] > 30 and CX.failures(x) == [], CX.failures(x)
    y = PX.replay(run, sig, ps)
    assert PX.failures(y) == [], PX.failures(y)
    s3 = X.replay_section_memory(run)
    assert not s3["rep_mismatch"] and not s3["repn_mismatch"], (s3["rep_mismatch"][:3], s3["repn_mismatch"][:3])
    d = CX.read_dump(cc)[-1]
    assert d.nb == 16 and d.s3a[15] >= 30 and d.s3b[15] == 0, (d.s3a[15], d.s3b[15])


def test_mutant_look_ahead_fails_the_pending_case(tmp_path_factory):
    """Every decision read at the first cycle call (each flag at its final value, as the offline L5 read them): the
    bass reads as rejected when its cycle is learned, gated from its second cycle, and the references part from the
    chip."""
    run, sig, cc, _ = pending_run(tmp_path_factory)
    orig = run.decisions
    run.decisions = [(0, f, k) for _, f, k in orig]
    try:
        fails = CX.failures(CX.replay(run, sig, cc))
        s3 = X.replay_section_memory(run)
    finally:
        run.decisions = orig
    assert fails and s3["rep_mismatch"], (fails, len(s3["rep_mismatch"]))
