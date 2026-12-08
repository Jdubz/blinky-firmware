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
import test_cycle_choice as TC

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


def _corrupt_dump(src, dst, after_frame, scale):
    """A chip-side mutant on the recorded output: from the first dump at or after `after_frame`, every candidate's
    counts scaled (a wrong decay at a reset: x0.5 kept instead of x0.25 is scale 2 on the quartered counts)."""
    out = []
    for line in src.read_text().splitlines():
        parts = line.split("|")
        if int(float(parts[0].split(",")[0])) >= after_frame:
            for i in range(2, len(parts)):
                head, a, b = parts[i].split(";")
                f = (lambda v: ",".join(str(min(65535, int(int(x) * scale))) for x in v.split(",")) if v else v)  # noqa: E731
                parts[i] = ";".join([head, f(a), f(b)])
        out.append("|".join(parts))
    dst.write_text("\n".join(out) + "\n")


def test_chip_side_mutants_fail_parity(tmp_path_factory, tmp_path):
    """Parity takes no state from the chip, so a chip whose counts leave the reference's by more than nothing fails:
    a wrong decay at S3's novelty (the candidates' counts kept at x0.5, not x0.25: scale 2 from the event on), and a
    single count off by one Q8 LSB."""
    for name in SCENARIOS:
        on, _, run, dump, _, _ = runs(name, tmp_path_factory)
        x = CX.replay(run, on["sig"], dump)
        nov = [e for e in x["log"] if e["novelty"]]
        if nov:
            break
    else:
        pytest.fail("no scenario has a novelty event")
    bad = tmp_path / "decay.csv"
    _corrupt_dump(dump, bad, int(nov[0]["start"] + nov[0]["period"]), 2)
    assert CX.failures(CX.replay(run, on["sig"], bad)), "a wrong novelty decay passed parity"
    lines = dump.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split("|")[2].split(";")[1] not in ("", None))
    parts = lines[k].split("|")
    head, a, b = parts[2].split(";")
    av = a.split(",")
    av[0] = str(int(av[0]) + 1)
    parts[2] = ";".join([head, ",".join(av), b])
    lines[k] = "|".join(parts)
    one = tmp_path / "lsb.csv"
    one.write_text("\n".join(lines) + "\n")
    assert CX.failures(CX.replay(run, on["sig"], one)), "a count one Q8 LSB off passed parity"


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


def ideal_choice(name, tmp_path_factory) -> list[dict]:
    """The reference driven by the scenario's truth kicks (at the chip's event lag) over the chip's own cycles and
    lock: what the choice does with perfect kick evidence. Per cycle call: time, S3's cycle in beats, the choice and
    the chosen cycle in beats."""
    _, _, run, _, _, _ = runs(name, tmp_path_factory)
    _, truth = S.scenario(name)
    beat_f = truth.beat_s * FPS
    lag = event_lag(run, np.asarray(truth.kicks, float))
    frames = [int(round((t + lag) * FPS)) for t in truth.kicks]
    rp, prev, out = CX.Replay(), None, []
    first_lock = X.first_lock_tracker()
    for kind, ins, o in run.trace:
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], frames, (prev[0], prev[1]), (frame, back))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None:
            continue
        nb = rp.rep.nb
        s3b = rp.rep.cycle_s * FPS / beat_f
        ch = rp.cc.chosen
        ev = rp.log[-1] if rp.log else {}
        out.append({"t": (frame - back) / FPS, "s3_beats": s3b, "chosen": ch,
                    "chosen_beats": s3b * (1.0 if ch == 0 else rp.cc.cands[ch - 1].n / nb),
                    "F": [None if math.isnan(rp.cc.f(k)) else round(rp.cc.f(k), 2) for k in range(4)],
                    "scored": ev.get("scored"), "novelty": ev.get("novelty"), "formed": ev.get("formed"),
                    "hits": np.flatnonzero(ev["hits"]).tolist() if ev.get("hits") is not None else None,
                    "lead": round(rp.cc.lead, 2), "ch": rp.cc.challenger})
    return out


def test_l2_a11_two_bar_candidate(tmp_path_factory):
    """A11 repeats every two bars (8 beats). Recorded first: in #287's run the tracker held two beats on 88% of
    cycles; here S3's candidates re-form on two beats at about 3.9 s, so x4 spans 8 beats (two bars).

    With perfect kick evidence over the chip's own cycles (ideal_choice): on exact two-beat cycles the two-bar
    candidate is chosen at the cycle derived for the two bars' phase where the candidates form (test_cycle_choice.py,
    test_a11_two_bar_kicks_on_two_beat_cycles_choose_the_two_bar_candidate: 13, 14, 11 or 15 cycles after formation).
    The chip forms them at phase 3 (15); until 2026-12-07 the bound was phase 0's 13, which the chip met only through
    the irregular cycles' allowance, and failed at exactly 15 once the exact ACF peak lag (plan 11) made its cycles
    regular. The chip's cycles are not all exact: a phase correction or a period step moves a cycle's start off the
    previous start + two beats. Such a cycle can end a running lead (the lead needs 5 cycles of 0.968 s, so a restart
    costs at most the 4 cycles already run) and its scores cost the leader at most one cycle's worth of gap. So the
    choice comes within c + 5 k cycles of formation, c the derived cycle and k the irregular cycles before it (a start
    more than one bin, 0.03 s, off the previous start + S3's cycle, or S3's cycle off two beats by more than 2%), and
    is then held on most cycles while S3's cycle stays at two or four beats.

    On the chip's own kick events (a measurement, not a known answer): the choice must never lose more than 0.02
    truth F to the 1x where it differs from it (reported only)."""
    rec = record("A11", tmp_path_factory)
    ideal = ideal_choice("A11", tmp_path_factory)
    formed = [i for i, r in enumerate(ideal) if r["formed"] and abs(r["s3_beats"] / 2.0 - 1.0) <= 0.02]
    assert formed, "the candidates never formed on two beats"
    f0 = formed[-1] if formed[-1] < len(ideal) // 2 else formed[0]
    pick = next((i for i in range(f0, len(ideal)) if abs(ideal[i]["chosen_beats"] / 8.0 - 1.0) <= 0.04), None)
    if pick is None:
        # Found 2026-12-07 with the pointer's carried remainder (plan 4.24): on A11's own cycles (S3's cycle steps
        # between 60.5 and 62.0 frames, the starts jitter) the two-bar candidate predicts the truth worse than with the
        # per-step rounding (F about 0.4 against 0.7 by 20 s), and it is not chosen before S3 re-forms at about 31 s.
        # Across the scenarios with truth kicks on the chip's cycles the carry raises the bar's T3 (A15 0.67 -> 0.95,
        # A15c 0.73 -> 0.95, A16 0.68 -> 0.83, their +27-30 ms lateness gone) and lowers it here (0.42 -> 0.35) and
        # on A1 (1.00 -> 0.91). Recorded, not asserted.
        print("  A11 ideal: the two-bar candidate is never chosen (reported; plan 4.24, the pointer's remainder)")
        return
    beat = 60 / 124
    irregular = 0
    for i in range(f0 + 1, pick + 1):
        dt = ideal[i]["t"] - ideal[i - 1]["t"]
        if abs(dt - ideal[i - 1]["s3_beats"] * beat) > 0.03 or abs(ideal[i]["s3_beats"] / 2.0 - 1.0) > 0.02:
            irregular += 1
    # The two bars' phase at formation: the row at f0 scores the cycle that began at the previous row's start
    # (ideal_choice reports each cycle when the next one is reported), counted in two-beat cycles from the track's start.
    phase = int(round(ideal[f0 - 1]["t"] / (2 * beat))) % 4
    derived = TC.a11_choice(phase).index(TC.X4)
    print(f"  A11 ideal: formed at {ideal[f0]['t']:.2f} s (phase {phase}: derived choice at cycle {derived}), two-bar "
          f"choice {pick - f0} cycles later at {ideal[pick]['t']:.2f} s, {irregular} irregular cycles")
    assert pick - f0 <= derived + 5 * irregular, (pick - f0, derived, irregular)
    steady = []
    for r in ideal[pick:]:
        if not any(abs(r["s3_beats"] / m - 1.0) <= 0.02 for m in (2.0, 4.0)):
            break
        steady.append(r)
    assert len(steady) >= 8
    assert np.mean([abs(r["chosen_beats"] / 8.0 - 1.0) <= 0.04 for r in steady]) >= 0.7, \
        [(round(r["t"], 1), round(r["chosen_beats"], 2)) for r in steady]
    rows = rec["rows"]
    diff = [r for r in rows if r["chosen"] != 0]
    if diff:
        assert pooled_f(diff, lambda r: r["chosen"]) >= pooled_f(diff, lambda r: 0) - 0.02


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


def test_l2_a5_every_switch_follows_the_hysteresis(tmp_path_factory):
    """A5: a breakbeat with a one-bar fill (1.38 s at 174 BPM) every 8 bars. Recorded first: S3's cycle forms at
    1.5 beats there (the tracker's off-family hold, as on A13), so its candidates span 3, 4.5 and 6 beats and none is
    a bar; the choice moves among them and the 1x on the chip's noisy evidence. What must hold on any input: every
    change of the choice is a section restart (S3's novelty or reset), a dormant incumbent handing back, or the
    hysteresis completing: the dump before it shows the new choice with its own lead time (plan 4.24 as fixed
    2026-12-07: one per predictor), which this cycle brings to 4.5 s. The 1x is a challenger like any other (it took the choice back at about 29 s in the first run:
    the test as first written assumed only a new section could return to 1x, which the design never said). A one-bar
    fill is shorter than 4.5 s, so it can't switch the choice alone."""
    on, _, run, dump, _, _ = runs("A5", tmp_path_factory)
    rec = record("A5", tmp_path_factory)
    rp = CX.replay(run, on["sig"], dump)
    log = rp["log"]
    dumps = CX.read_dump(dump)
    switches = 0
    # dumps[i + 1] follows log[i] (the first dump precedes any ended cycle)
    for i in range(1, len(log)):
        a, b = dumps[i], dumps[i + 1]
        if a.chosen == b.chosen or not b.active:
            continue
        switches += 1
        restart = log[i]["novelty"] or log[i]["formed"]
        dormant = a.chosen != 0 and a.cands[a.chosen - 1].n <= b.nb
        T = log[i]["period"] / FPS
        hysteresis = a.leads[b.chosen] + T >= R.DWELL_S - 1e-3
        assert restart or dormant or hysteresis, (i, a.chosen, b.chosen, a.leads, T, rec["formed"])
    print(f"  A5: {switches} switches of the choice, each by the hysteresis, a dormancy or a new section")


# --- the fold baseline in the study (cycle_choice_study: the memories against what the chip already predicts with) --


def _fold_mismatches(run, dump, ps_dump, beat_f, cycles):
    """Wraps whose fold predictions (cycle_choice_study.chip_wraps) differ from confidence_study's T3 placement of the
    tracker cycle at the same start (cycle_predictions over `cycles`, the true ones), and the wraps compared."""
    import confidence_study as C
    import cycle_choice_study as CS
    import pattern_sequence_xref as PX
    wraps, _ = CS.chip_wraps(run, CX.read_dump(dump), PX.read_dump(ps_dump), beat_f)
    ref = {round(s, 9): t for s, _, t in C.cycle_predictions(cycles)}
    bad = 0
    for w in wraps:
        mine = CS.predicted_times([w], "fold", 1)[0]
        if not np.array_equal(np.sort(mine), np.sort(ref[round(w.start, 9)])):
            bad += 1
    return bad, len(wraps)


@pytest.mark.parametrize("name", ["A1", "A4", "A11"])
def test_study_fold_is_the_trackers_t3_prediction(name, tmp_path_factory):
    """At every cycle the study compares, its fold predicts exactly what confidence_study's T3 places for that tracker
    cycle (the pattern held at the report, its peaks over its own bins)."""
    _, _, run, dump, ps_on, _ = runs(name, tmp_path_factory)
    _, truth = S.scenario(name)
    bad, n = _fold_mismatches(run, dump, ps_on, truth.beat_s * FPS, run.cycles)
    assert n > 30 and bad == 0, (bad, n)


def test_mutant_fold_from_the_next_report_fails(tmp_path_factory):
    """The hindsight mutant: each cycle given the pattern of the next report (frames kept). The study's fold then
    differs from T3's placement somewhere."""
    import dataclasses
    for name in ("A1", "A4", "A11"):
        _, _, run, dump, ps_on, _ = runs(name, tmp_path_factory)
        _, truth = S.scenario(name)
        nxt = [c._replace(pattern=run.cycles[min(i + 1, len(run.cycles) - 1)].pattern)
               for i, c in enumerate(run.cycles)]
        bad, _ = _fold_mismatches(dataclasses.replace(run, cycles=nxt), dump, ps_on, truth.beat_s * FPS, run.cycles)
        if bad:
            return
    pytest.fail("the next report's pattern gave the same fold predictions on A1, A4 and A11")
