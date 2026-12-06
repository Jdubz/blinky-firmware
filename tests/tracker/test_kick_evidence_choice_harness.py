"""L2 for the label-free kick-evidence choice (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md 3.1-3.2; plan 4.25's
what-if): candidate 1 (stream_choice_ref), candidate 2 (slot_confirmation) and the control, driven by the chip's own
kick events, P flags, cycles and lock from the full harness on synthetic audio, against the truth.

Asserted (what holds on audio):
  every run   the lockstep's streams all and confirmed equal the study's streams 1 and 2, and every combined
              prediction was made by a choice that had scored only earlier cycles (causal)
  A1          no switch on either predictor; candidate 2 weighs the kicks at least 0.95, the control 1
  A16         stream 1 on every cycle before the change

Reported (the research's expectations that the first L2 run contradicted, plan 4.25 "What the L2 tests found"):
  A12h, A12p  "candidate 1 chooses the confirmed stream; candidate 2 weighs lone bass notes under 0.3"
  A15         "P rejects the 808s and the choice stays on stream 1" (P confirms about 17% of them, at the beats where
              no bass note sounds, and both candidates follow those confirmations)
  A15c        the layered click on one kick in four
  A16         "the choice moves to stream 2 within tau + the dwell after the change"
  truth       the choice driven by the truth's classes on A12h (the chip's cycles limit A12h: perfect evidence
              predicts no better than the chip's events there)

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


SCENARIOS = ["A1", "A12h", "A12p", "A15", "A15c", "A16"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_the_whatif_is_the_studys_and_causal(name, tmp_path_factory):
    r = row(name, tmp_path_factory)
    show(name, r)
    assert r["lockstep_matches"] and r["_whatif"]["choice_causal"]


def test_a1_no_switch_and_full_weights(tmp_path_factory):
    r = row("A1", tmp_path_factory)
    assert r["choice"]["1x"]["share_stream2"] == 0.0 and r["choice"]["chosen"]["share_stream2"] == 0.0
    assert r["weights_K_bass"]["slot"][0] >= 0.95 and r["weights_K_bass"]["pweight"][0] == 1.0


def test_a16_stays_on_stream_1_before_the_change_and_reports_after(tmp_path_factory):
    r = row("A16", tmp_path_factory)
    split = S.scenario("A16")[1].sections[0]
    lag = r["_lag"]
    log = r["_whatif"]["choice_log"]
    before = [c for st, c, _ in log if st / FPS - lag < split]
    after = [(st / FPS - lag, c) for st, c, _ in log if st / FPS - lag >= split]
    first = next((t for t, c in after if c == 1), None)
    print(f"\nA16 1x choice before the change {set(before)}; first stream-2 cycle after {first} (change at "
          f"{split:.2f} s; the research's bound {split + SC.TAU_S + SC.DWELL_S:.2f} s)")
    assert set(before) == {0}


@pytest.mark.parametrize("name", ["A12h", "A12p", "A15", "A15c"])
def test_reported(name, tmp_path_factory):
    r = row(name, tmp_path_factory)
    t = r["T3"]
    print(f"\n{name} REPORTED: T3 h=1 1x / chosen: " + ", ".join(
        f"{k} {t[k]['1x_h1']} / {t[k]['chosen_h1']}" for k in ("all", "confirmed", "choice", "slot", "gated", "pweight"))
        + f"; stream-2 share 1x / chosen {r['choice']['1x']['share_stream2']} / "
        f"{r['choice']['chosen']['share_stream2']}; weights K / lone bass {r['weights_K_bass']}; "
        f"K confirmed {r['events']['K_confirmed']}")
    assert r["lockstep_matches"]


def test_truth_driven_choice_reported(tmp_path_factory):
    """On A12h with the truth as the flags (K confirmed, B not) and the truth-confirmed events as stream 2: reported
    (the chip's cycles limit A12h), and every combined prediction causal."""
    import cycle_choice_xref as CX
    import kick_choice_whatif as W
    r = row("A12h", tmp_path_factory)
    run, events, lag = r["_run"], r["_events"], r["_lag"]
    _, truth = S.scenario("A12h")
    K, B = KS.human_classes(events, truth.kicks, lag)
    lock = W.Lockstep({"all": CX.Replay(), "confirmed": CX.Replay()}, {"all": events, "confirmed": K})
    c1 = W.Candidate1(("all", "confirmed"), K, B)
    W.drive(run, lock, truth.beat_s * FPS, c1)
    print(f"\ntruth-driven A12h REPORTED: {c1.summary()}")
    assert all(last is None or last < st - 0.5 for st, last in c1.used)
