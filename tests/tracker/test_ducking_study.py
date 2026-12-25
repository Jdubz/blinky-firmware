"""Tests of M3, ducking after kicks against bass notes (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.15).

The dip itself is the chip's (blinky-things/audio/Pumping.h), with its known answers and mutants in
tests/unit/test_pumping.cpp (since 2026-12-25; the Python dip was retired once the C++ matched it). Here, M3's analysis:
L0 on synthetic chip dumps (the classes, the AUROC, the lag alignment, the decision rule, the report); L2 the host
harness on the synthetic A12p (a kick-keyed duck on the pad and the bass) and A12 (no sidechain), with
TRACKER_HARNESS=build/tracker_harness. Mutation checks (plan 3.3) run the study's own code with one part replaced.
"""

import math
import os

import numpy as np
import pytest

import ducking_study as D
import harness_lag as HL
import synth as S

FPS = D.FPS
DUR = 60.0
SPACING = 0.5
K_EV = np.arange(1.0, DUR - 1.0, 2 * SPACING)            # K and B alternate, 0.5 s apart
B_EV = K_EV + SPACING


def dump_of(times_h, ducks) -> np.ndarray:
    """A chip --pumping-dump: events at times_h (harness clock, s; on whole frames), each duck (nan: unscored)."""
    fr = np.round(np.asarray(times_h, float) * FPS)
    d = np.asarray(ducks, float)
    out = np.zeros(len(fr), dtype=[(n, float) for n in ("frame", "decided", "scored", "duck", "rejected", "in_force")])
    out["frame"], out["decided"], out["scored"], out["duck"] = fr, fr + 20, np.isfinite(d), d
    return out


def dumps_of(times_h, ducks) -> dict:
    return {band: dump_of(times_h, ducks) for band in D.BANDS}


def k_only(depth=6.0):
    ev = np.sort(np.r_[K_EV, B_EV])
    return ev, dumps_of(ev, [depth if np.isclose(K_EV, t).any() else 0.0 for t in ev])


def test_dips_after_k_only_give_auroc_1():
    """A 6 dB dip after each K event and none after B: every K dip above every B dip."""
    _, dumps = k_only()
    r = D.analyze(dumps, K_EV, lag=0.0, t_min=0.0)
    for band in D.BANDS:
        assert r[band]["auroc"] == 1.0
        assert r[band]["k_median_db"] == 6.0 and r[band]["b_median_db"] == 0.0
    assert r["K"] == len(K_EV) and r["B"] == len(B_EV)


def test_no_dips_auroc_near_half():
    """Dips that ignore the class: the AUROC within three of its own sampling spread of 0.5."""
    rng = np.random.default_rng(7)
    ev = np.sort(np.r_[K_EV, B_EV])
    r = D.analyze(dumps_of(ev, np.abs(rng.normal(0, 1.0, len(ev)))), K_EV, lag=0.0, t_min=0.0)
    p = r["pad"]
    assert p["spread"] == pytest.approx(math.sqrt((p["scored_k"] + p["scored_b"] + 1) / (12 * p["scored_k"] * p["scored_b"])))
    assert abs(p["auroc"] - 0.5) <= 3 * p["spread"], (p["auroc"], p["spread"])


def test_dips_after_both_give_half():
    ev = np.sort(np.r_[K_EV, B_EV])
    assert D.analyze(dumps_of(ev, np.full(len(ev), 6.0)), K_EV, lag=0.0, t_min=0.0)["pad"]["auroc"] == 0.5


def test_unscored_events_count_but_are_not_scored():
    ev = np.sort(np.r_[K_EV, B_EV])
    d = np.where(np.isclose(ev[:, None], K_EV[None, :]).any(1), 6.0, np.nan)
    r = D.analyze(dumps_of(ev, d), K_EV, lag=0.0, t_min=0.0)
    assert r["B"] == len(B_EV) and r["pad"]["scored_b"] == 0 and math.isnan(r["pad"]["auroc"])


def test_the_bands_must_hold_the_same_events():
    ev, dumps = k_only()
    dumps["low"] = dump_of(ev[1:], np.zeros(len(ev) - 1))
    with pytest.raises(ValueError):
        D.analyze(dumps, K_EV, lag=0.0, t_min=0.0)


def lag_case():
    """Kicks every second, a bass pickup 70 ms before every other kick, all detected 30 ms late. Unaligned, a pickup
    (then 40 ms before its kick) would pass for a kick."""
    kicks = np.arange(2.0, DUR - 1.0, 1.0)
    pickups = kicks[::2] - 0.070
    events = np.sort(np.r_[kicks, pickups]) + 0.030
    return kicks, pickups, events


def test_a_known_30ms_lag_puts_the_events_back_and_the_classes_are_right():
    kicks, pickups, events = lag_case()
    r = D.analyze(dumps_of(events, np.zeros(len(events))), kicks, lag=0.030, t_min=0.0)
    assert r["lag_ms"] == 30.0
    assert r["K"] == len(kicks) and r["B"] == len(pickups)


# --- mutation checks ---------------------------------------------------------------------------------------------------


def test_mutant_b_as_all_events_fails_the_auroc_1_case(monkeypatch):
    monkeypatch.setattr(D, "b_mask", lambda is_k: np.ones(len(is_k), bool))
    _, dumps = k_only()
    assert D.analyze(dumps, K_EV, lag=0.0, t_min=0.0)["pad"]["auroc"] < 1.0


def test_mutant_without_lag_alignment_fails_the_lag_case():
    """The same case with the events left on the harness clock (lag 0): a pickup, 40 ms before its kick, passes."""
    kicks, pickups, events = lag_case()
    r = D.analyze(dumps_of(events, np.zeros(len(events))), kicks, lag=0.0, t_min=0.0)
    assert r["B"] != len(pickups)


def test_decision_rule_counts_two_thirds_of_tracks_with_both_classes():
    def row(name, auroc, nk=20, nb=20):
        return {"track": name, "pad": {"auroc": auroc, "scored_k": nk, "scored_b": nb}}
    rows = [row("a", 0.7), row("b", 0.6), row("c", 0.4), row("d", 0.9, nb=3)]
    d = D.decide(rows)
    assert d["tracks"] == 3 and d["up"] == 2 and d["met"]                     # 2 >= ceil(2 x 3 / 3)
    assert not D.decide(rows[:1] + [row("c", 0.4), row("e", 0.5)])["met"]     # 0.5 is not "more": 1 of 3


# --- L2: the harness on synthetic audio --------------------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")
_cache: dict = {}


def harness(name, tmp_path_factory):
    if name not in _cache:
        tmp = tmp_path_factory.mktemp(name)
        pcm, truth = S.scenario(name)
        p = tmp / "in.pcm"
        pcm.tofile(p)
        rows, dumps = D.chip_dumps(EXE, p, tmp, "run")
        ek = dumps[D.DECIDE_BAND]["frame"].astype(float) / FPS
        end = float(rows["t_ms"][-1] / 1000.0)
        lag = HL.searched(ek, truth.kicks, end, name)   # synthetic: exact truth, the detector's own lag (the classes)
        _cache[name] = (truth, D.analyze(dumps, np.asarray(truth.kicks), lag))
    return _cache[name]


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a12p_pad_band_separates_kicks_from_bass_notes(tmp_path_factory):
    truth, r = harness("A12p", tmp_path_factory)
    assert r["pad"]["scored_k"] >= 50 and r["pad"]["scored_b"] >= 20, r["pad"]
    assert r["pad"]["auroc"] >= 0.9, r["pad"]["auroc"]


@pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
def test_l2_a12_without_sidechain_doesnt_separate(tmp_path_factory):
    """Within three of its sampling spreads of 0.5, as the no-dip case at L0, and far below A12p. The chip anchors the
    windows at the kick events' known lag (21.7 ms), as M3 did on the reviews; this test anchored at the searched lag
    (16 ms here) until the port, where the retired Python read 0.592, and 0.612 at the known lag (the chip: 0.606)."""
    truth, r = harness("A12", tmp_path_factory)
    p = r["pad"]
    assert p["scored_k"] >= 50 and p["scored_b"] >= 20, p
    assert abs(p["auroc"] - 0.5) <= 3 * p["spread"], (p["auroc"], p["spread"])
    assert p["auroc"] < harness("A12p", tmp_path_factory)[1]["pad"]["auroc"] - 0.25


def test_report_renders():
    _, dumps = k_only()
    r = {"track": "x", **D.analyze(dumps, K_EV, lag=0.0, t_min=0.0)}
    text = D.report([r])
    assert "| x |" in text and "pad band: K dips more than B on 1 of 1 tracks" in text
