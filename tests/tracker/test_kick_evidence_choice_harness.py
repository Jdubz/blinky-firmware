"""L2 for the label-free kick-evidence choice (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md 3.1-3.2; plan 4.25's
what-if): candidate 1 (stream_choice_ref), candidate 2 (slot_confirmation) and the control, driven by the chip's own
kick events, P flags, cycles and lock from the full harness on synthetic audio, against the truth.

  A12h, A12p  percussive kicks over a moving bass: candidate 1 chooses the confirmed stream; candidate 2 weighs the lone
              bass notes under 0.3 and the kicks at least 0.9
  A15         808-style kicks (no click) over a sparse bass line: P rejects the kicks, candidate 1 stays on stream 1 on
              every cycle, and with nothing confirmed candidate 2 weighs every event 1
  A15c        A15 with a click on one kick in four: reported (the doc's "both ways" case; which cycle S3 holds decides it)
  A16         A15 for 21 bars, then A12h: candidate 1 stays on stream 1 before the change and moves to stream 2 within
              tau + the dwell (16 + 4.5 s) after it
  A1          no switch
  truth       the choice driven by the truth's classes (K confirmed, B not) on A12h picks the stream that predicts the
              kicks better (L0 of the study's choice on audio), and every combined prediction is causal

Needs the host harness: TRACKER_HARNESS=build/tracker_harness. Each test prints what it measured.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import kick_evidence_study as KS
import stream_choice_ref as SC
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
_cache: dict = {}


def row(name, tmp_path_factory):
    if name not in _cache:
        _cache[name] = KS.synthetic_row(name, EXE, 60.0, tmp_path_factory.mktemp(f"kc_{name}"))
    return _cache[name]


def show(name, r):
    print(f"\n{name}: events {r['events']}\n  T3 {r['T3']}\n  choice {r['choice']}\n  weights K / lone bass "
          f"{r['weights_K_bass']}")


@pytest.mark.parametrize("name", ["A12h", "A12p"])
def test_percussive_kicks_over_a_moving_bass(name, tmp_path_factory):
    r = row(name, tmp_path_factory)
    show(name, r)
    assert r["lockstep_matches"] and r["_whatif"]["choice_causal"]
    assert r["choice"]["1x"]["share_stream2"] >= 0.5, r["choice"]
    k, b = r["weights_K_bass"]["slot"]
    assert k >= 0.9 and b < 0.3, (k, b)


def test_808_kicks_stay_on_stream_1(tmp_path_factory):
    r = row("A15", tmp_path_factory)
    show("A15", r)
    assert r["events"]["K_confirmed"] is not None and r["events"]["K_confirmed"] <= 0.1   # P rejects the 808s
    assert all(c1 == 0 and ch == 0 for _, c1, ch in r["_whatif"]["choice_log"])
    conf, _ = KS.flags(r["_events"], r["_dec"])
    if not conf:   # nothing confirmed anywhere: every weight is 1 (derived: rho_b / rho* >= 1 for every bin)
        assert r["weights_K_bass"]["slot"][0] == 1.0


def test_808_with_a_layered_click_reported(tmp_path_factory):
    r = row("A15c", tmp_path_factory)
    show("A15c", r)
    assert r["lockstep_matches"]


def test_a16_moves_to_stream_2_after_the_change(tmp_path_factory):
    r = row("A16", tmp_path_factory)
    show("A16", r)
    split = S.scenario("A16")[1].sections[0]
    lag = r["_lag"]
    log = r["_whatif"]["choice_log"]
    before = [c for st, c, _ in log if st / FPS - lag < split]
    after = [(st / FPS - lag, c) for st, c, _ in log if st / FPS - lag >= split]
    print(f"  A16 1x choice before the change {set(before)}; first stream-2 cycle after "
          f"{next((t for t, c in after if c == 1), None)} (change at {split:.2f} s)")
    assert set(before) == {0}
    first = next((t for t, c in after if c == 1), None)
    assert first is not None and first <= split + SC.TAU_S + SC.DWELL_S


def test_a1_no_switch(tmp_path_factory):
    r = row("A1", tmp_path_factory)
    show("A1", r)
    assert r["choice"]["1x"]["share_stream2"] == 0.0 and r["choice"]["chosen"]["share_stream2"] == 0.0


def test_truth_driven_choice_picks_the_better_stream(tmp_path_factory):
    """On A12h with the truth as the flags (K confirmed, B not) and the truth's kicks as stream 2: candidate 1 moves to
    stream 2 (1x) on at least half the cycles, and every combined prediction is causal."""
    import cycle_choice_xref as CX
    import kick_choice_whatif as W
    r = row("A12h", tmp_path_factory)
    run, events, lag = r["_run"], r["_events"], r["_lag"]
    pcm, truth = S.scenario("A12h")
    K, B = KS.human_classes(events, truth.kicks, lag)
    lock = W.Lockstep({"all": CX.Replay(), "confirmed": CX.Replay()}, {"all": events, "confirmed": K})
    c1 = W.Candidate1(("all", "confirmed"), K, B)
    W.drive(run, lock, truth.beat_s * FPS, c1)
    s = c1.summary()
    print(f"\ntruth-driven A12h: {s}")
    assert s["1x"]["share_stream2"] >= 0.5 and all(last is None or last < st - 0.5 for st, last in c1.used)
