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
    assert "prov = provider_of(ev)" in src and "t3s(run, prov," in src and "choice_wraps(run, prov," in src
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
