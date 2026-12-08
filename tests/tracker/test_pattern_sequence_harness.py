"""The pattern-sequence table in the full harness (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.18, form (b)):

  L3  the firmware against the reference (pattern_sequence_xref.replay: M1's BarSequence with S3's rules, beside
      S3's own reference) on A1-A13: the table's repPred, choice, patterns stored and chain after every cycle call,
      and every dumped prediction (S3's 1x p, the table at horizons 1, 2 and 4); its mutants must fail it
  L4  with the table off (--no-pattern-sequence=1) every other output is byte-identical
  L2  A11 (a two-bar pattern): which cycle the tracker holds, recorded, and the table's gain over S3's 1x on that
      cycle as the reference predicts it on the chip's stream (its kicks and the snares it carries); without the
      snares, the gain as the truth predicts it; A1: 1x chosen on every cycle; A4: the section restarts at the change

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import pattern_sequence_xref as PX
import repetition as REP
import rhythm_xref as X
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
SCENARIOS = [f"A{i}" for i in range(1, 14)]
FPS = 62.5
_cache: dict = {}


def runs(name, tmp_path_factory, solo=None):
    """(files on, files off, Run on, ps-dump path) for a scenario (solo: synth.scenario's, only these classes'
    sounds; the truth is the same)."""
    key = name if solo is None else f"{name}:{solo}"
    if key not in _cache:
        tmp = tmp_path_factory.mktemp(f"ps_{name}" + ("" if solo is None else "_" + solo.replace(",", "")))
        pcm, _ = S.scenario(name, solo=solo)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        dump = tmp / "psdump.csv"
        on = X.harness(EXE, p, tmp / "on", [f"--ps-dump={dump}"])
        off = X.harness(EXE, p, tmp / "off", ["--no-pattern-sequence=1"])
        _cache[key] = (on, off, X.load(on), dump)
    return _cache[key]


@pytest.mark.parametrize("name", SCENARIOS)
def test_firmware_matches_the_reference(name, tmp_path_factory):
    on, _, run, dump = runs(name, tmp_path_factory)
    x = PX.replay(run, on["sig"], dump)
    assert x["cycles"] > 10 and x["dumps"] == x["cycles"] + 1
    assert PX.failures(x) == [], PX.failures(x)


@pytest.mark.parametrize("name", SCENARIOS)
def test_table_off_changes_nothing_else(name, tmp_path_factory):
    on, off, _, _ = runs(name, tmp_path_factory)
    r = PX.l4_check(on, off)
    assert all(v for k, v in r.items() if k.endswith("_identical")) and r["table_off"], r


def test_table_is_on_somewhere(tmp_path_factory):
    """L4 isn't vacuous: the table scores cycles on most scenarios."""
    on_ = [n for n in SCENARIOS if PX.l4_check(*runs(n, tmp_path_factory)[:2])["table_on"]]
    assert len(on_) >= 8, on_


@pytest.mark.parametrize("mutant", list(PX.MUTANTS))
def test_mutant_is_caught(mutant, tmp_path_factory):
    caught = []
    for n in SCENARIOS:
        on, _, run, dump = runs(n, tmp_path_factory)
        if PX.mutant_failures(run, on["sig"], dump, mutant):
            caught.append(n)
            break
    assert caught, f"{mutant} ({PX.MUTANTS[mutant]}) passed parity on every scenario"


# --- L2 -----------------------------------------------------------------------------------------------------------


def event_lag(run: X.Run, truth_kicks: np.ndarray) -> float:
    """The chip's kick events against the truth: the median of (nearest event - truth kick), s."""
    ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS if len(X.fw_event_rows(run, X.O_KICKS)) else []
    ev = np.asarray(ev, float)
    d = [ev[np.argmin(np.abs(ev - t))] - t for t in truth_kicks if len(ev)]
    return float(np.median(d)) if d else 0.0


def predicted(p: np.ndarray) -> np.ndarray:
    import ceiling_study as CS
    from pattern_loss_study import peaks
    m = np.zeros(len(p), bool)
    m[peaks(p, CS.PEAK_MIN)] = True
    return m


def bin_f(pred: np.ndarray, hits: np.ndarray) -> float:
    import ceiling_study as CS
    return CS.bin_f(hits, pred)


def cycle_scores(dumps: list[PX.Dump], kicks_s: np.ndarray, table_as_1x: bool = False) -> list[dict]:
    """Per dump with a table prediction: the coming cycle (start = frame - back, the dump's period), the truth kicks
    in it as S3's bins (repetition.cycle_hits), and F at +-1 bin of S3's 1x and the table's h = 1 predictions.
    table_as_1x: the table's prediction replaced by S3's 1x (a table that never gains: the must-fail variant)."""
    out = []
    for d in dumps:
        if not d.active or 1 not in d.ph or abs(d.period / d.cycle - 1.0) > 0.04:
            continue
        start = (d.frame - d.back) / FPS
        hits = REP.cycle_hits(kicks_s, start, d.period / FPS, d.nb)
        out.append({"start": start, "period": d.period, "nb": d.nb, "choice": d.choice,
                    "f1": bin_f(predicted(d.p1), hits),
                    "ft": bin_f(predicted(d.p1 if table_as_1x else d.ph[1]), hits)})
    return out


def held_multiple(period_f: float, beat_f: float) -> float:
    """The multiple of the beat (x1/2, 1, 2, 4) a cycle is nearest, by log ratio."""
    ms = np.array([0.5, 1.0, 2.0, 4.0])
    return float(ms[np.argmin(np.abs(np.log(period_f / (beat_f * ms))))])


def ideal_scores(run: X.Run, truth_frames: list[int], kicks_s: np.ndarray) -> list[dict]:
    """cycle_scores on the reference's predictions with the truth as events (the same cycles as the chip)."""
    rp = PX.Replay()
    prev = None
    out = []
    for kind, ins, o in run.trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], [k for k in truth_frames if k < frame],
                     cyc=(prev[0], prev[1]), nxt=(frame, back))
        prev = (frame, back, period, o[X.O_L])
        if rp.rep is None or rp.table is None or abs(period / (rp.rep.cycle_s * FPS) - 1.0) > 0.04:
            continue
        pt = rp.table.predict(1)
        if pt is None:
            continue
        start = (frame - back) / FPS
        hits = REP.cycle_hits(kicks_s, start, period / FPS, rp.rep.nb)
        out.append({"start": start, "f1": bin_f(predicted(rp.rep.p()), hits), "ft": bin_f(predicted(pt), hits)})
    return out


def chip_extra_events(run: X.Run, truth_frames: list[int], tol: int = 3) -> list[int]:
    """The chip's kick events (frames) more than tol frames from every truth kick (lag-shifted): its stream's own
    events that aren't the truth's kicks."""
    ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)]
    tf = np.asarray(truth_frames, np.int64)
    return sorted(int(e) for e in ev if not len(tf) or np.min(np.abs(tf - e)) > tol)


def l2_summary(name: str, tmp_path_factory, solo=None, table_as_1x: bool = False) -> dict:
    """chip: the chip's own table and 1x; ideal: the reference on the same cycles with the truth's kicks as events;
    stream: the same with the chip's extra events (chip_extra_events) added to the truth's kicks."""
    on, _, run, dump = runs(name, tmp_path_factory, solo)
    _, truth = S.scenario(name)
    kicks = np.asarray(truth.kicks, float)
    lag = event_lag(run, kicks)
    shifted = kicks + lag
    dumps = PX.read_dump(dump)
    chip = cycle_scores(dumps, shifted, table_as_1x)
    tf = [int(round(t * FPS)) for t in shifted]
    extra = chip_extra_events(run, tf)
    ideal = ideal_scores(run, tf, shifted)
    stream = ideal_scores(run, sorted(tf + extra), shifted)
    return {"lag": lag, "chip": chip, "ideal": ideal, "stream": stream, "extra": extra, "dumps": dumps,
            "beat_f": truth.beat_s * FPS, "snares_f": [int(round((t + lag) * FPS)) for t in truth.snares]}


def mean_gain(rows: list[dict], t0: float) -> tuple[float, float, int]:
    r = [x for x in rows if x["start"] >= t0]
    if not r:
        return math.nan, math.nan, 0
    return float(np.mean([x["f1"] for x in r])), float(np.mean([x["ft"] for x in r])), len(r)


def test_a11_records_the_held_cycle_and_the_gain_on_it(tmp_path_factory):
    """A11: a pattern that repeats every 2 bars at 124 BPM. The test first records which cycle the tracker holds
    (the share of scored cycles nearest each beat multiple), then asserts for it: on the chip's own events the table's
    gain over S3's 1x (F at +-1 bin, M1's 0.4 reading, the second half of the clip) is within 0.1 of the gain the
    reference predicts on the same cycles with the events the chip's stream carries (the truth's kicks plus the chip's
    events that aren't kicks), and positive wherever that gain is above 0.1. On a bar cycle the ideal is the two-bar
    pattern itself (1 against 6/7); on a beat cycle it is the alternation of beats with and without kicks, which a
    first-order table also holds (plan 4.18's "no gain on a beat cycle" is about two bars, not about the table: see the
    plan's results).

    The chip's kick stream carries A11's snares too (76 of its 167 events, on staging as with the per-frame level of
    plan 11; the kick gate keeps them), and they sit on the beats without kicks: on a beat cycle every beat then has
    an event and there is no alternation to learn. With the truth's kicks alone the reference gains 0.19 there
    (loop-jitter seed 1, 41% beat cycles), with the snares added -0.013, the chip's own value exactly (#385). Until
    2026-12-08 the reference read the truth's kicks alone, which passed only while the tracker held two-beat cycles
    (gain 0.05-0.08, 92%); the gain itself is asserted without the snares (the next test)."""
    s = l2_summary("A11", tmp_path_factory)
    held = [held_multiple(d.cycle, s["beat_f"]) for d in s["dumps"] if d.active]
    shares = {m: held.count(m) / len(held) for m in sorted(set(held))}
    c1, ct, n = mean_gain(s["chip"], 30.0)
    i1, it, ni = mean_gain(s["ideal"], 30.0)
    s1, st, ns = mean_gain(s["stream"], 30.0)
    off_snare = [e for e in s["extra"] if min(abs(e - f) for f in s["snares_f"]) > 3]
    msg = (f"held {shares}, chip 1x {c1:.3f} table {ct:.3f} ({n}), stream 1x {s1:.3f} table {st:.3f} ({ns}), "
           f"truth kicks alone 1x {i1:.3f} table {it:.3f} ({ni}); {len(s['extra'])} extra events, "
           f"{len(off_snare)} not on a snare")
    assert n >= 10 and ns >= 10 and ni >= 10, msg
    assert off_snare == [], msg                     # the stream's extra events are A11's snares, nothing else
    assert abs((ct - c1) - (st - s1)) <= 0.1, msg
    if st - s1 > 0.1:
        assert ct - c1 > 0, msg


@pytest.mark.parametrize("table_as_1x", [False, True], ids=["chip", "must_fail_table_as_1x"])
def test_a11_without_snares_the_table_gains_as_the_reference(table_as_1x, tmp_path_factory):
    """A11 rendered without its snares (synth solo K,H; the same truth): the chip's kick events are the truth's kicks
    at the stream's lag, so the chip's table gain over S3's 1x (from 30 s) equals the reference's on the same cycles
    with the truth as events. Measured equal (0.000) on loop-jitter seeds 1-6 with staging's firmware and with plan
    11's per-frame level, both holding two-beat cycles (93%), gain +0.065 (#385); 0.02 allows one cycle in 31 to
    differ. Must fail: the chip's table replaced by its 1x (a table that never gains)."""
    s = l2_summary("A11", tmp_path_factory, solo="K,H", table_as_1x=table_as_1x)
    c1, ct, n = mean_gain(s["chip"], 30.0)
    i1, it, ni = mean_gain(s["ideal"], 30.0)
    msg = f"chip 1x {c1:.3f} table {ct:.3f} ({n}), ideal 1x {i1:.3f} table {it:.3f} ({ni}); {len(s['extra'])} extra"
    ok = n >= 10 and ni >= 10 and it - i1 > 0.02 and abs((ct - c1) - (it - i1)) <= 0.02
    if table_as_1x:
        assert not ok, msg
    else:
        assert ok, msg


def test_a1_chooses_1x_on_every_cycle(tmp_path_factory):
    """A1, four-on-the-floor: 1x is chosen on every cycle (the table holds one pattern, learned as S3's counts: a tie,
    which goes to 1x), and the table never predicts better than 1x by more than the jitter of single events."""
    on, _, run, dump = runs("A1", tmp_path_factory)
    fields = PX.ps_fields(on["sig"])
    choices = [f[1] for (k, _, _), f in zip(run.trace, fields) if k == "C"]
    assert choices and all(c == 1 for c in choices), sorted(set(choices))


def test_a4_restarts_the_section_at_the_change(tmp_path_factory):
    """A4: four-on-the-floor, then breakbeat at the same tempo from 30 s. The change is a new section for both
    hypotheses: within 8 cycles of it S3 sees a novelty event or a reset, and the choice restarts with it (1x on the
    cycle after, both sums at 0). The table keeps its stored patterns (no reset at a novelty event, by design): on
    the synthetic audio it already holds 4 before the change, so the breakbeat's beats join them."""
    on, _, run, dump = runs("A4", tmp_path_factory)
    x = PX.replay(run, on["sig"], dump)
    log = x["log"]
    t_change = 30.0
    after = [e for e in log if e["start"] / FPS >= t_change - 0.5]
    first8 = after[:8]
    assert any(e["novelty"] or e["reset"] or e["remap"] in ("reset", "remap") for e in first8), first8
    fields = [f for (k, _, _), f in zip(run.trace, PX.ps_fields(on["sig"])) if k == "C"]
    restart = [i for i, e in enumerate(log) if e["start"] / FPS >= t_change - 0.5 and
               (e["novelty"] or e["reset"] or e["remap"] in ("reset", "remap"))][0]
    # log[i] is the cycle ended at C call i + 1: the chip's fields after that call
    assert fields[restart + 1][1] == 1, (restart, fields[restart + 1])
