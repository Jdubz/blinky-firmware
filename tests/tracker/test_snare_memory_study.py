"""L0 for snare_memory_study.py (coupled-rhythm plan section 7 item 6; SNARE_DETECTION_RESEARCH_2026_12.md section 9,
D.7): the chip's events are causal (an event counts for a cycle only once decided), the role verdict's matching, and
the memories driven through the study's loops equal the studies' own (pattern_sequence_study, cycle_choice_study) on
the same evidence. The last two need the host harness (TRACKER_HARNESS=build/tracker_harness).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import cycle_choice_study as CS
import pattern_sequence_study as PS
import rhythm_xref as X
import snare_memory_study as M
import snare_xref as SX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
needs_harness = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def test_causal_events_need_their_decision():
    ev = [(10, 12), (20, 22), (30, 32)]
    assert M.causal_events(ev, 21) == [10]
    assert M.causal_events(ev, 22) == [10, 20]
    assert M.causal_events(ev, 9) == []
    assert M.provider_of(ev)(32) == [10, 20, 30]


def test_the_memory_waits_for_its_window_to_be_decided():
    """Events decided 2 frames late: the provider at a report frame f holds every candidate up to f (decided by f + 2),
    so an event in the window's last frames (the window ends before the report) is counted; events decided at their own
    frame are read at f itself. Mutant: read at the report (no wait) loses the event one frame before it."""
    ev = [(98, 100), (99, 101), (100, 102), (103, 105)]
    assert M.latency(ev) == 2 and M.provider_of(ev)(100) == [98, 99, 100]
    assert M.latency([(5, 5), (9, 9)]) == 0 and M.provider_of([(5, 5), (9, 9)])(8) == [5]
    assert 99 not in M.causal_events(ev, 100)                      # the mutant: at the report, 99 isn't decided yet


def test_look_ahead_mutant_is_caught():
    """Mutation: a provider that hands over every event, decided or not, gives a different answer at frame 21."""
    ev = [(10, 12), (20, 22)]
    look_ahead = lambda frame: [n for n, _ in ev if n <= frame]  # noqa: E731
    assert look_ahead(21) != M.causal_events(ev, 21)


def test_chip_events_are_decided_two_frames_late():
    dump = np.zeros(3, dtype=[("frame", float), ("event", float)])
    dump["frame"], dump["event"] = [100, 200, 300], [1, 0, 1]
    assert M.chip_events(dump) == [(100, 102), (300, 302)]
    assert M.DECISION_FRAMES == 2


def test_in_pattern_known_answers():
    assert M.in_pattern(np.array([1.01, 1.5, 2.05, 3.0]), np.array([1.0, 2.0])).tolist() == [True, False, True, False]
    assert M.in_pattern(np.array([1.0]), np.array([])).tolist() == [False]
    assert M.in_pattern(np.array([1.051]), np.array([1.0])).tolist() == [False]


def test_chip_evidence_goes_through_the_causal_provider():
    src = Path(M.__file__).read_text()
    assert "prov = provider_of(ev)" in src and "t3s_windows(run, prov," in src and "choice_wraps(run, prov," in src
    import ast
    calls = [c for c in ast.walk(ast.parse(src)) if isinstance(c, ast.Call) and getattr(c.func, "id", None) == "constant"]
    assert calls and all(isinstance(c.args[0], ast.Name) and c.args[0].id == "human" for c in calls)   # human only
    assert "provider_of([(f, f) for f in high])" in src               # the high-band events: decided at their frame


_cache: dict = {}


def run_of(name, tmp_path_factory):
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"mem_{name}")
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        sn = tmp / "snare_full.csv"
        files = X.harness(EXE, p, tmp / "r", [f"--snare-full-dump={sn}"])
        _cache[name] = (X.load(files), truth, SX.read_dump(sn))
    return _cache[name]


@needs_harness
@pytest.mark.parametrize("name", ["A4", "A5", "A6"])
def test_loops_equal_the_studies_on_the_same_evidence(name, tmp_path_factory):
    run, truth, _ = run_of(name, tmp_path_factory)
    frames = [int(round((s + 0.0217) * 62.5)) for s in truth.snares]
    a, b = M.table_wraps(run, M.constant(frames)), PS.snare_wraps(run, frames)
    assert len(a) == len(b) > 10
    for x, y in zip(a, b):
        assert (x.start, x.period, x.nb, x.choice) == (y.start, y.period, y.nb, y.choice)
        assert np.array_equal(x.p1, y.p1) and set(x.ph) == set(y.ph)
    beat_f = truth.beat_s * 62.5
    c, d = M.choice_wraps(run, M.constant(frames), beat_f), CS.snare_wraps(run, frames, beat_f)
    assert len(c) == len(d) > 10
    for x, y in zip(c, d):
        assert (x.start, x.period, x.nb, x.chosen_beats) == (y.start, y.period, y.nb, y.chosen_beats)
        assert all(np.array_equal(x.preds[k][1], y.preds[k][1]) for k in ("1x", "bar", "chosen"))


@needs_harness
def test_causality_is_exercised(tmp_path_factory):
    """Some cycle call falls between a chip event's candidate frame and its decision: the case the rule handles."""
    n = 0
    for name in ("A4", "A5", "A6"):
        run, _, dump = run_of(name, tmp_path_factory)
        calls = [int(ins[0]) for k, ins, _ in run.trace if k == "C"]
        for c, dec in M.chip_events(dump):
            n += sum(c <= f < dec for f in calls)
    assert n > 0


def _rows(pairs):
    return [{"track": t, "T3s": {"high": {"chosen_h1": a}, "nrf": {"chosen_h1": b}}} for t, a, b in pairs]


def test_bar_known_answers():
    met = M.bar_check(_rows([("a", 0.1, 0.3), ("b", 0.2, 0.19), ("c", 0.5, 0.6)]))
    assert met["met"] and met["up"] == 2 and met["down"] == 0 and abs(met["mean_delta"] - 0.0967) < 1e-3
    drop = M.bar_check(_rows([("a", 0.1, 0.5), ("b", 0.4, 0.37)]))   # mean up, one track down by 0.03
    assert not drop["met"] and drop["down_tracks"] == ["b"]
    flat = M.bar_check(_rows([("a", 0.3, 0.3)]))                      # equal is not up
    assert not flat["met"]
    assert M.bar_check([])["n"] == 0


# --- the section reset on a new slot (plan 4.7, 2026-12-06): the study's additions ------------------------------------


@needs_harness
@pytest.mark.parametrize("name", ["A1", "A4"])
def test_kick_provider_reproduces_the_chip(name, tmp_path_factory):
    """Today's memory driven by kick_provider over the chip's cycles is the chip's own: every wrap's 1x and chosen
    predictions equal those read from the chip's dumps (--cc-dump), so the kick T3 'today' is the chip's T3."""
    import cycle_choice_xref as CX
    import pattern_sequence_xref as PX
    tmp = tmp_path_factory.mktemp(f"kp_{name}")
    pcm, truth = S.scenario(name)
    p = tmp / "in.pcm"
    pcm.tofile(p)
    ccd, psd = tmp / "cc.csv", tmp / "ps.csv"
    run = X.load(X.harness(EXE, p, tmp / "r", [f"--cc-dump={ccd}", f"--ps-dump={psd}"]))
    beat_f = truth.beat_s * 62.5
    chip, _ = CS.chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    mine = M.choice_wraps(run, M.kick_provider(run), beat_f, gate=True)   # the chip's S3 learns through the kick gate
    assert len(chip) == len(mine) > 50
    for x, y in zip(chip, mine):
        assert x.start == y.start and x.nb == y.nb
        assert np.array_equal(x.preds["1x"][1], y.preds["1x"][1])
        assert np.array_equal(x.preds["chosen"][1], y.preds["chosen"][1])


@needs_harness
def test_kick_provider_is_causal_and_a_look_ahead_is_not(tmp_path_factory):
    """At every cycle call the provider holds only kick events from frames at or before it, and all of them by the
    last call; a look-ahead provider (every event of the run at every call, the mutant) holds a later one."""
    run, _, _ = run_of("A4", tmp_path_factory)
    kp = M.kick_provider(run)
    calls = [int(ins[0]) for k, ins, _ in run.trace if k == "C"]
    assert all(max(kp(c), default=-1) <= c for c in calls)
    events = list(X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)])
    assert kp(calls[-1]) == [e for e in events if e <= calls[-1]]
    look_ahead = lambda frame: events  # noqa: E731
    assert any(max(look_ahead(c)) > c for c in calls)


@needs_harness
def test_the_reset_runs_over_the_chips_cycles(tmp_path_factory):
    """The loops with the reset on the chip's own cycles: off, no new-slot reset is ever logged; on A1 (steady
    four-on-the-floor) none either (the kick memory's slots are never quiet where kicks land); and the T3 tables
    come out for every form."""
    run, truth, _ = run_of("A1", tmp_path_factory)
    kp = M.kick_provider(run)
    assert M.new_slot_resets(run, kp) == []
    w = M.choice_wraps(run, kp, truth.beat_s * 62.5, new_slot=True)
    assert len(w) > 50


def _krows(pairs):
    return [{"track": t, "T3_kick": {"today": {"chosen_h1": a}, "reset": {"chosen_h1": b}}} for t, a, b in pairs]


def test_kick_bar_known_answers():
    ok = M.kick_bar(_krows([("a", 0.5, 0.52), ("b", 0.4, 0.39)]))     # mean up, a 0.01 drop: not hurt
    assert ok["met"] and not ok["down_tracks"]
    hurt = M.kick_bar(_krows([("a", 0.5, 0.6), ("b", 0.4, 0.37)]))    # mean up, one track down 0.03: hurt
    assert not hurt["met"] and hurt["down_tracks"] == ["b"]
    down = M.kick_bar(_krows([("a", 0.5, 0.49), ("b", 0.4, 0.39)]))   # mean down: hurt
    assert not down["met"]


def test_reset_bar_reads_the_right_streams():
    rows = [{"track": "a", "T3s": {"high": {"chosen_h1": 0.2}}, "T3s_reset": {"high": {"chosen_h1": 0.1},
                                                                             "nrf": {"chosen_h1": 0.25},
                                                                             "nrf_heldout": {"chosen_h1": 0.22}}}]
    assert M.reset_bar(rows, 1, "today")["mean_a"] == 0.2 and M.reset_bar(rows, 1, "reset")["mean_a"] == 0.1
    # the held-out events by default (2026-12-07); the in-sample ones on request
    assert M.reset_bar(rows, 1, "today")["mean_b"] == 0.22 and M.reset_bar(rows, 1, "today")["met"]
    assert M.reset_bar(rows, 1, "today", ev="nrf")["mean_b"] == 0.25
