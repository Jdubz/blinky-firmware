"""L2 for the section reset on a new slot (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.7, 2026-12-06): the memories with
the reset (cycle_choice_xref.Replay and pattern_sequence_xref.Replay with new_slot=True, through snare_memory_study's
loops) over the chip's own cycles and lock on synthetic audio, driven by the chip's kick events, the nRF52840's snare
events and the truth's snares. Needs the host harness (TRACKER_HARNESS=build/tracker_harness).

  A1-A13   no new-slot reset on any stream: steady patterns, a breakdown (A3), a section change the memory had
           predicted (A4: S3's own novelty takes it), fills (A5), drops (A10), a two-bar pattern (A11), moving bass
           (A12), a stably wrong period (A13)
  A14      techno-dub-groove's shape: 21 bars with one snare per bar at a random step, then a backbeat from 39.375 s.
           One reset on the snare streams, at the backbeat's 17th beat cycle (its first hit is on beat 2, and L1's
           derivation puts the alarm 16 cycles after it: 7 + 3k >= 29), within a cycle of 39.375 + 17 x 0.469 s; then
           S3's 1x predicts the backbeat (T3s over the backbeat's windows) where today's memory never does
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import pattern_sequence_study as PS
import rhythm_xref as X
import snare_memory_study as M
import snare_xref as SX
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
BACKBEAT_S = 21 * 4 * 60 / 128          # A14's change: 39.375 s
BEAT_S = 60 / 128
_cache: dict = {}


def run_of(name, tmp_path_factory):
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(f"reset_{name}")
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        sn = tmp / "snare.csv"
        run = X.load(X.harness(EXE, p, tmp / "r", [f"--snare-dump={sn}"]))
        _cache[name] = (run, truth, M.chip_events(SX.read_dump(sn)))
    return _cache[name]


def streams(run, truth, ev):
    out = {"kick": M.kick_provider(run), "snare events": M.provider_of(ev)}
    if len(truth.snares):
        out["snare truth"] = M.constant([int(round((s + 0.0217) * FPS)) for s in truth.snares])
    return out


@pytest.mark.parametrize("name", [f"A{i}" for i in range(1, 14)])
def test_no_new_slot_reset_on_a1_to_a13(name, tmp_path_factory):
    run, truth, ev = run_of(name, tmp_path_factory)
    for tag, prov in streams(run, truth, ev).items():
        assert M.new_slot_resets(run, prov) == [], (name, tag)


def test_a14_resets_once_at_the_derived_cycle(tmp_path_factory):
    run, truth, ev = run_of("A14", tmp_path_factory)
    want = BACKBEAT_S + 17 * BEAT_S
    for tag in ("snare events", "snare truth"):
        r = M.new_slot_resets(run, streams(run, truth, ev)[tag])
        assert len(r) == 1 and abs(r[0] - want) <= BEAT_S, (tag, r, want)
    assert M.new_slot_resets(run, M.kick_provider(run)) == []          # the kicks never change


def test_a14_backbeat_predicted_with_the_reset_not_today(tmp_path_factory):
    """T3s over the backbeat's windows (from 40 s): S3's 1x predicts nothing today (the intro's misses hold every p
    under 0.4) and predicts the backbeat with the reset; the chosen cycle is no worse with it."""
    run, truth, ev = run_of("A14", tmp_path_factory)
    end = len(run.f_rows) / FPS
    sn = np.asarray([s for s in truth.snares if s >= BACKBEAT_S])
    for tag in ("snare events", "snare truth"):
        prov = streams(run, truth, ev)[tag]
        lag = 0.0217 if tag == "snare truth" else 0.03
        starts = [s for s in PS.window_starts(end - lag) if s >= 40.0]
        today = M.t3s(run, prov, sn, starts, lag, truth.beat_s * FPS)
        reset = M.t3s(run, prov, sn, starts, lag, truth.beat_s * FPS, new_slot=True)
        assert today["1x_h1"] <= 0.05, (tag, today)
        assert reset["1x_h1"] >= 0.3, (tag, reset)
        assert reset["chosen_h1"] >= today["chosen_h1"], (tag, today, reset)


def test_a14_mutant_without_the_reset_fails(tmp_path_factory, monkeypatch):
    """Mutation: the reset switched off inside the replays (new_slot ignored) fails the derived-cycle test."""
    import repetition as REP
    monkeypatch.setattr(REP, "SLOT_H", 10 ** 9)
    with pytest.raises(AssertionError):
        test_a14_resets_once_at_the_derived_cycle(tmp_path_factory)


def test_a14_is_the_case(tmp_path_factory):
    """A14 reproduces techno-dub-groove's mechanism on the snare events: they keep coming through the intro (never 4 s
    apart), so the silence clock never runs to its 30 s reset and today's memory learns the intro's misses."""
    run, truth, ev = run_of("A14", tmp_path_factory)
    t = np.asarray([n / FPS for n, _ in ev])
    intro = np.sort(t[(t > 2.0) & (t < BACKBEAT_S)])
    assert len(intro) >= 15 and np.diff(intro).max() < 4.0
