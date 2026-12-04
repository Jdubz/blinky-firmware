"""The cycle choice in the full harness (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24):

  L3  the firmware against the reference (cycle_choice_xref.replay: S3's reference and CycleChoiceRef over the
      firmware's cycles, lock and kick events) on A1-A13, after every cycle call; its mutants must fail it
  L4  with the choice off (--no-cycle-choice=1) every other output is byte-identical, the pattern-sequence dump
      included
  L2  per scenario, first recorded: which multiple of the beat S3's cycle is when the candidates form, and the
      candidates' lengths in beats; then A1 (1x on every cycle), A11 (the two-bar candidate where one exists), A4
      (the bar after the change), A5 (fills don't switch the bar away), and the fields' ranges on A1-A13

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

import cycle_choice_ref as R
import cycle_choice_xref as CX
import repetition as REP
import rhythm_xref as X
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 14)]
FPS = 62.5
_cache: dict = {}


def runs(name, tmp_path_factory):
    """(files on, files off, Run on, cc-dump path, ps-dump on, ps-dump off) for a scenario."""
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"cc_{name}")
        pcm, _ = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        dump, ps_on, ps_off = tmp / "ccdump.csv", tmp / "ps_on.csv", tmp / "ps_off.csv"
        on = X.harness(EXE, p, tmp / "on", [f"--cc-dump={dump}", f"--ps-dump={ps_on}"])
        off = X.harness(EXE, p, tmp / "off", ["--no-cycle-choice=1", f"--ps-dump={ps_off}"])
        _cache[name] = (on, off, X.load(on), dump, ps_on, ps_off)
    return _cache[name]


@pytest.mark.parametrize("name", SCENARIOS)
def test_firmware_matches_the_reference(name, tmp_path_factory):
    on, _, run, dump, _, _ = runs(name, tmp_path_factory)
    x = CX.replay(run, on["sig"], dump)
    assert x["cycles"] > 10 and x["dumps"] == x["cycles"] + 1
    assert CX.failures(x) == [], CX.failures(x)


@pytest.mark.parametrize("name", SCENARIOS)
def test_choice_off_changes_nothing_else(name, tmp_path_factory):
    on, off, _, _, ps_on, ps_off = runs(name, tmp_path_factory)
    r = CX.l4_check(on, off, (ps_on, ps_off))
    assert all(v for k, v in r.items() if k.endswith("_identical")) and r["choice_off"], r


def test_choice_is_on_somewhere(tmp_path_factory):
    """L4 isn't vacuous: the choice scores cycles on most scenarios."""
    on_ = [n for n in SCENARIOS if CX.l4_check(*runs(n, tmp_path_factory)[:2])["choice_on"]]
    assert len(on_) >= 8, on_


@pytest.mark.parametrize("mutant", list(CX.MUTANTS))
def test_mutant_is_caught(mutant, tmp_path_factory):
    for n in SCENARIOS:
        on, _, run, dump, _, _ = runs(n, tmp_path_factory)
        if CX.mutant_failures(run, on["sig"], dump, mutant):
            return
    pytest.fail(f"{mutant} ({CX.MUTANTS[mutant]}) passed parity on every scenario")


@pytest.mark.parametrize("name", SCENARIOS)
def test_fields_in_range(name, tmp_path_factory):
    on, _, _, _, _, _ = runs(name, tmp_path_factory)
    for ccm, ccf, cc1 in CX.cc_fields(on["sig"]):
        assert 1.0 <= ccm <= 16.0
        for v in (ccf, cc1):
            assert math.isnan(v) or 0.0 <= v <= 1.0


# --- L2 -----------------------------------------------------------------------------------------------------------


def event_lag(run: X.Run, truth_kicks: np.ndarray) -> float:
    rows = X.fw_event_rows(run, X.O_KICKS)
    if not len(rows):
        return 0.0
    ev = X.frame_numbers(run)[rows] / FPS
    return float(np.median([ev[np.argmin(np.abs(ev - t))] - t for t in truth_kicks]))


def record(name, tmp_path_factory) -> dict:
    """What the scenario exercises, recorded before anything is asserted: S3's cycle in beats when the candidates
    formed (and through the run), the candidates' lengths in beats, and per dump the chosen predictor and the truth
    F of each predictor's prediction of the coming cycle."""
    on, _, run, dump, _, _ = runs(name, tmp_path_factory)
    _, truth = S.scenario(name)
    beat_f = truth.beat_s * FPS
    kicks = np.asarray(truth.kicks, float) + event_lag(run, np.asarray(truth.kicks, float))
    dumps = CX.read_dump(dump)
    rows = []
    formed = []
    prev_nb0 = None
    for d in dumps:
        if not d.active:
            continue
        nb0 = next((c.n // c.mult for c in d.cands if c.on), None)
        if nb0 != prev_nb0 and nb0 is not None:
            formed.append({"t": d.start / FPS, "s3_beats": round(d.cycle / beat_f, 2),
                           "candidates_beats": [round(c.n / d.nb * d.cycle / beat_f, 2) for c in d.cands if c.on]})
        prev_nb0 = nb0
        start, per = d.start / FPS, d.period / FPS
        if abs(d.period / d.cycle - 1.0) > 0.04:
            continue
        hits = REP.cycle_hits(kicks, start, per, d.nb)
        preds = {0: R.read(d.s3a, d.s3b)}
        lens = {0: d.cycle / beat_f}
        for k, c in enumerate(d.cands, start=1):
            if c.on and c.n > d.nb:
                preds[k] = R.read(c.a, c.b)[(c.ptr + np.arange(d.nb)) % c.n]
                lens[k] = c.n / d.nb * d.cycle / beat_f
        sc = {k: (R.max_matching(hits, p), int(hits.sum() + p.sum())) for k, p in preds.items()}
        rows.append({"t": start, "chosen": d.chosen, "beats": lens, "score": sc,
                     "s3_beats": d.cycle / beat_f})
    out = {"scenario": name, "formed": formed, "rows": rows}
    # the chip's own view, every 4th dump: S3's cycle in beats, the choice, challenger and lead, each predictor's F
    for d in dumps[::4]:
        fs = [round(2 * d.M0 / d.D0, 3) if d.D0 > 0 else None] + [
            round(2 * c.M / c.D, 3) if c.on and c.D > 0 else None for c in d.cands]
        print(f"  {name} t={d.start / FPS:.1f} s3={d.cycle / beat_f:.2f}b chosen={d.chosen} ch={d.challenger} "
              f"lead={d.lead:.2f} F={fs}")
    print(json.dumps({"scenario": name, "formed": formed,
                      "chosen_share": round(float(np.mean([r["chosen"] != 0 for r in rows])), 3) if rows else None}))
    return out


def pooled_f(rows, which) -> float:
    """Truth F pooled over rows; which(row) -> predictor index or None (row skipped)."""
    m = d = 0
    for r in rows:
        k = which(r)
        if k is None or k not in r["score"]:
            continue
        m += r["score"][k][0]
        d += r["score"][k][1]
    return 2 * m / d if d else float("nan")


def near(x, y, tol=0.04):
    return abs(x / y - 1.0) <= tol


def test_l2_a1_keeps_1x(tmp_path_factory):
    rec = record("A1", tmp_path_factory)
    assert rec["rows"] and all(r["chosen"] == 0 for r in rec["rows"])


def test_l2_a11_two_bar_candidate(tmp_path_factory):
    """A11 repeats every two bars (8 beats). Where S3's candidates include an 8-beat one (formed on two beats), it is
    chosen on most of the last third of the run and its predictions beat 1x's against the truth by more than the
    margin; formed on a beat, no candidate spans two bars and no gain is expected (the design's limit): then the
    chosen predictions must not lose more than 0.02 F to 1x's."""
    rec = record("A11", tmp_path_factory)
    rows = rec["rows"]
    tail = rows[2 * len(rows) // 3:]
    two_bar = [k for k, b in tail[-1]["beats"].items() if k and near(b, 8.0)]
    f1 = pooled_f(tail, lambda r: 0)
    fc = pooled_f(tail, lambda r: r["chosen"])
    if two_bar:
        k = two_bar[0]
        truth = {j: round(pooled_f(tail, lambda r, j=j: j), 3) for j in range(4)}
        assert np.mean([r["chosen"] == k for r in tail]) >= 0.5, (rec["formed"], truth)
        assert fc > f1 + R.MARGIN, (fc, f1, truth)
    else:
        assert fc >= f1 - 0.02, (fc, f1, rec["formed"])


def test_l2_a4_bar_after_the_change(tmp_path_factory):
    """A4: four-on-the-floor to 30 s (1x on every cycle: every predictor predicts it), then a one-bar breakbeat that
    repeats only at the bar. Where a 4-beat candidate is awake after the change, it is chosen on most cycles from
    45 s (15 s, 8 bars, after the change: S3's novelty restarts the section, the bar learns in one bar and needs
    4.5 s of lead)."""
    rec = record("A4", tmp_path_factory)
    rows = rec["rows"]
    assert all(r["chosen"] == 0 for r in rows if r["t"] < 30.0)
    late = [r for r in rows if r["t"] >= 45.0]
    bar = [k for k, b in late[-1]["beats"].items() if k and near(b, 4.0)] if late else []
    if bar:
        assert np.mean([r["chosen"] == bar[0] for r in late]) >= 0.5, rec["formed"]
        assert pooled_f(late, lambda r: r["chosen"]) > pooled_f(late, lambda r: 0)


def test_l2_a5_fills_dont_switch_the_bar_away(tmp_path_factory):
    """A5: a breakbeat with a one-bar fill every 8 bars. Once a candidate is chosen, the choice goes back to 1x only
    at a new section (S3's novelty or reset) or when the candidate goes dormant, never by a fill's dip alone."""
    on, _, run, dump, _, _ = runs("A5", tmp_path_factory)
    rec = record("A5", tmp_path_factory)
    rp = CX.replay(run, on["sig"], dump)
    log = rp["log"]
    dumps = CX.read_dump(dump)
    # dumps[i + 1] follows log[i] (the first dump precedes any ended cycle)
    for i in range(1, len(log)):
        a, b = dumps[i], dumps[i + 1]
        if a.chosen != 0 and b.chosen == 0:
            dormant = a.cands[a.chosen - 1].n <= b.nb
            assert log[i]["novelty"] or log[i]["formed"] or dormant or not b.active, (i, log[i], rec["formed"])
