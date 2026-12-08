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

import cusum_arl as ARL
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


def test_chip_events_carry_their_own_decision_frame():
    """The decision frame is the dump's dframe: 2 frames after the candidate normally, more after an overrun (the clock
    jumps by the frames lost). Mutant: the nominal candidate + 2 loses the jump."""
    dump = np.zeros(3, dtype=[("frame", float), ("event", float), ("dframe", float)])
    dump["frame"], dump["event"], dump["dframe"] = [100, 200, 300], [1, 0, 1], [102, 202, 305]
    assert M.chip_events(dump) == [(100, 102), (300, 305)]
    assert M.provider_of(M.chip_events(dump))(299) == [100]          # latency 5: 305 is decided only at 300 + 5
    nominal = [(int(n), int(n) + M.DECISION_FRAMES) for n in dump["frame"][dump["event"] > 0]]
    assert nominal != M.chip_events(dump)
    with pytest.raises(ValueError, match="dframe"):
        M.chip_events(np.zeros(1, dtype=[("frame", float), ("event", float)]))


def test_in_pattern_known_answers():
    assert M.in_pattern(np.array([1.01, 1.5, 2.05, 3.0]), np.array([1.0, 2.0])).tolist() == [True, False, True, False]
    assert M.in_pattern(np.array([1.0]), np.array([])).tolist() == [False]
    assert M.in_pattern(np.array([1.051]), np.array([1.0])).tolist() == [False]


def _is_causal(prov, events, frames):
    """At every frame the provider hands over exactly the events decided by frame + their latency."""
    lat = M.latency(events)
    return all(sorted(prov(f)) == sorted(n for n, d in events if d <= f + lat) for f in frames)


def test_snare_streams_are_causal_human_constant_high_at_its_frame():
    """snare_streams (every stream study_track and reset_part score): each chip stream's provider hands over exactly the
    events decided by the scored frame plus the stream's latency; the human snares are constant; the high-band events
    are decided at their own frame. Mutants: a look-ahead provider and one that reads one frame beyond the wait."""
    from types import SimpleNamespace
    ev = [(10, 12), (20, 22), (30, 35), (40, 42)]
    rv = SimpleNamespace(human=[11, 21], high=[5, 15, 25], kchk=SimpleNamespace(lag_s=0.02))
    st = M.snare_streams(rv, {"nrf": ev, "nrf_tau": ev[:2]})
    assert set(st) == {"human", "high", "nrf", "nrf_tau"}
    frames = range(0, 60)
    assert _is_causal(st["nrf"][0], ev, frames) and _is_causal(st["nrf_tau"][0], ev[:2], frames)
    assert all(st["human"][0](f) == [11, 21] for f in frames)
    assert all(st["high"][0](f) == [x for x in (5, 15, 25) if x <= f] for f in frames)
    assert st["nrf"][1] == M.HL.CANDIDATE_S and st["human"][1] == 0.02
    look_ahead = lambda f: [n for n, _ in ev]  # noqa: E731
    beyond = lambda f: M.causal_events(ev, f + M.latency(ev) + 1)  # noqa: E731
    assert not _is_causal(look_ahead, ev, frames) and not _is_causal(beyond, ev, frames)


def test_study_track_scores_every_stream_through_snare_streams(monkeypatch):
    """study_track hands the memory loops (t3s_windows, the role's choice_wraps, the slot trials) the providers
    snare_streams builds, for every stream, and nothing else."""
    from types import SimpleNamespace
    built, seen = {}, []
    real = M.snare_streams

    def spy_streams(rv, chip_ev):
        out = real(rv, chip_ev)
        built.update({k: v[0] for k, v in out.items()})
        return out
    monkeypatch.setattr(M, "snare_streams", spy_streams)
    monkeypatch.setattr(M, "t3s_windows", lambda run, prov, *a, **k: seen.append(prov) or {})
    monkeypatch.setattr(M, "choice_wraps", lambda run, prov, *a, **k: seen.append(prov) or [])
    monkeypatch.setattr(M, "slot_trials", lambda run, prov: seen.append(prov) or [])
    monkeypatch.setattr(M, "kick_provider", lambda run: "kick")
    ev = [(700, 702), (800, 803)]
    rv = SimpleNamespace(stem="x", snares=np.arange(20.0, 40.0), end=60.0, warmup=10.0, ranges=[[0, 60]],
                         kchk=SimpleNamespace(lag_s=0.02, as_dict=lambda: {}), human=[1300], high=[650], run=None,
                         beat_f=31.0, kicks=np.zeros(0), starts=[], chip=lambda which: ev,
                         lag_check=lambda e, tag: M.HL.cross_check(None, M.HL.CANDIDATE_S, tag))
    row = M.study_track.__wrapped__(rv)
    assert set(built) == {"human", "high", "s3", "nrf"}
    assert {id(p) for p in seen if p != "kick"} == {id(p) for p in built.values()}
    assert row["slots"]["stream"] == "nrf"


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


@needs_harness
def test_the_study_loop_is_handed_only_decided_events(tmp_path_factory):
    """The real loop (t3s_windows: the table's and the cycle choice's replays over the chip's cycles) on A4-A6's chip
    events, with a recording provider: every event it is handed at a cycle call was decided by that call plus the
    events' latency, and every such event is handed. Mutants through the same loop: a look-ahead provider (every event,
    decided or not) and one reading 8 frames beyond the wait each hand over an undecided event."""
    def recording(prov):
        log = []

        def p(frame):
            out = prov(frame)
            log.append((frame, list(out)))
            return out
        return p, log

    beyond = []
    for name in ("A4", "A5", "A6"):
        run, truth, dump = run_of(name, tmp_path_factory)
        ev = M.chip_events(dump)
        lat = M.latency(ev)
        dec = dict(ev)
        sn = np.asarray(truth.snares, float)
        st = PS.window_starts(truth.duration - M.HL.CANDIDATE_S)
        variants = {"study": M.provider_of(ev), "look_ahead": lambda f: [n for n, _ in ev],
                    "beyond": lambda f: M.causal_events(ev, f + lat + 8)}   # 8 frames past the wait
        bad = {}
        for tag, prov in variants.items():
            rp, log = recording(prov)
            M.t3s_windows(run, rp, sn, st, M.HL.CANDIDATE_S, truth.beat_s * 62.5)
            assert log
            bad[tag] = any(dec[n] > f + lat for f, got in log for n in got)
            if tag == "study":
                assert all(sorted(got) == sorted(n for n, d in ev if d <= f + lat) for f, got in log)
        assert not bad["study"] and bad["look_ahead"], (name, bad)
        beyond.append(bad["beyond"])
    assert any(beyond)          # some event is decided within 8 frames after a call plus the wait


def _rows(pairs):
    return [{"track": t, "T3s": {"high": {"chosen_h1": a}, M.VERDICT_EV: {"chosen_h1": b}}} for t, a, b in pairs]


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
                                                                             "nrf_heldout": {"chosen_h1": 0.22},
                                                                             "nrf_tau": {"chosen_h1": 0.24}}}]
    assert M.reset_bar(rows, 1, "today")["mean_a"] == 0.2 and M.reset_bar(rows, 1, "reset")["mean_a"] == 0.1
    # the held-out events at the T3s tau by default (2026-12-07); the others on request
    assert M.reset_bar(rows, 1, "today")["mean_b"] == 0.24 and M.reset_bar(rows, 1, "today")["met"]
    assert M.reset_bar(rows, 1, "today", ev="nrf_heldout")["mean_b"] == 0.22
    assert M.reset_bar(rows, 1, "today", ev="nrf")["mean_b"] == 0.25


# --- the review's fixes (2026-12-07): the passes' bookkeeping, the slot trials ------------------------------------------


def test_finish_row_compares_today_and_the_reset_on_shared_windows():
    nan = float("nan")
    row = {"track": "a", "_win": {"nrf_tau": {"chosen_h1": [0.5, 0.5, nan]}, "high": {"chosen_h1": [0.1, nan, 0.9]}},
           "_kick_today": {"chosen_h1": [0.4, 0.6]}}
    reset = {"_win": {"nrf_tau": {"chosen_h1": [0.7, 0.3, 0.3]}}, "_kick_reset": {"chosen_h1": [nan, 0.8]},
             "resets": {"nrf_tau": [12.0]}}
    r = M.finish_row(row, reset)
    assert r["T3s"]["nrf_tau"]["chosen_h1"] == 0.5 and r["T3s"]["high"]["chosen_h1"] == 0.1   # window 0 only
    assert r["T3s_reset"]["nrf_tau"]["chosen_h1"] == 0.7
    assert r["T3_kick"]["today"]["chosen_h1"] == 0.6 and r["T3_kick"]["reset"]["chosen_h1"] == 0.8
    assert r["resets"] == {"nrf_tau": [12.0]} and "_win" not in r and "_kick_today" not in r


@needs_harness
def test_slot_trials_on_the_chips_cycles(tmp_path_factory):
    """The slot trials the reset's threshold is sized from: on A1's kick events no tested slot rises (the kicks land
    where the memory already expects them, so their slots aren't quiet); on A14 (sparse snares at random steps, then a
    backbeat) the human snares' backbeat slot shows a rise; every group's hits are at most its tested cycles."""
    run, _, _ = run_of("A1", tmp_path_factory)
    g = M.slot_trials(run, M.kick_provider(run))
    assert g and all(h <= t for x in g for h, t in zip(x["hits"], x["tested"]))
    assert ARL.null_slots(g)[1] == 0
    run14, truth14, _ = run_of("A14", tmp_path_factory)
    g14 = M.slot_trials(run14, M.constant([int(round((s + 0.0217) * 62.5)) for s in truth14.snares]))
    assert ARL.null_slots(g14)[1] >= 1


def test_events_check_pairs_the_streams_per_review():
    """Known answer: per review F(stream) - F(high); a review missing either stream is left out."""
    rows = [{"track": "a", "events": {"nrf_tau": {"f": 0.7}, "high": {"f": 0.4}}},
            {"track": "b", "events": {"nrf_tau": {"f": 0.5}, "high": {"f": 0.6}}},
            {"track": "c", "events": {"high": {"f": 0.6}}}]
    v = M.events_check(rows)
    assert v["n"] == 2 and v["per_track"] == {"a": 0.3, "b": -0.1} and v["mean"] == pytest.approx(0.1)
    assert M.events_check(rows, base="nrf_tau")["mean"] == pytest.approx(0.0)
