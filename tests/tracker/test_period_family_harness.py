"""L2 and L4 for the harness's period family filter (plan 4.5, 7 item 8; PeriodFamily in tracker_harness.cpp): the
full harness on synthetic audio, S1's lock and S2's kick+snare vote from the hook-off run (gate_support.period_whatif),
the filters through --family-filter.

Asserted:
  A2          the tempo step (128 -> 132 BPM at 30 s): with S1 at its own multiple, the median decision after the step
              is within 1% of the new tempo's multiple and before it of the old (the lock tracks the tempo at ratio 1)
  A13         every valid decision after 15 s in the beat's family with S1's family (plan 3.2: today's lock is there)
  L4          --family with --family-filter=0: rows, signals trace, pattern dump, ACF trace and frame dump
              byte-identical to no --family; a filter acting at mode 0 (the mutant: mode 1 standing in) differs
Reported: each variant's actions and decision multiples on A5 (today mostly x1.5).

Needs the host harness: TRACKER_HARNESS=build/tracker_harness.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import gate_support as G
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
_cache: dict = {}


def wi(name, tmp_path_factory):
    if name not in _cache:
        pcm, truth = S.scenario(name)
        d = tmp_path_factory.mktemp(f"per_{name}")
        p = d / f"{name}.pcm"
        pcm.tofile(p)
        _cache[name] = (G.period_whatif(EXE, p, d), truth, p, d)
    return _cache[name]


def mode0(name, tmp_path_factory):
    r, _, p, d = wi(name, tmp_path_factory)
    key = (name, "mode0")
    if key not in _cache:
        _cache[key] = G.period_run_variant(EXE, p, d / "mode0", "mode0", d / "S1.txt", 0)
    return _cache[key]


def test_a2_s1_exact_tracks_the_tempo_step(tmp_path_factory):
    r, truth, _, _ = wi("A2", tmp_path_factory)
    d = G.decisions(r["S1_exact"].run)
    d = d[d[:, 1] > 0]
    b0, b1 = 60 / 128 * FPS, 60 / 132 * FPS
    before = d[(d[:, 0] / FPS > 15) & (d[:, 0] / FPS < 29), 1]
    after = d[d[:, 0] / FPS > 40, 1]

    def near_multiple(med, beat):
        m = 2 ** round(np.log2(med / beat))
        return abs(med / (m * beat) - 1.0)
    e0, e1 = near_multiple(float(np.median(before)), b0), near_multiple(float(np.median(after)), b1)
    print(f"\nA2 S1_exact: median before {np.median(before):.2f} ({e0:.4f} off), after {np.median(after):.2f} "
          f"({e1:.4f} off); actions {G.period_actions(r['S1_exact'].filt)}")
    assert e0 <= 0.01 and e1 <= 0.01


def test_a13_s1_family_stays_in_the_beat_family(tmp_path_factory):
    r, truth, _, _ = wi("A13", tmp_path_factory)
    beat = truth.beat_s * FPS
    d = G.decisions(r["S1"].run)
    d = d[(d[:, 1] > 0) & (d[:, 0] / FPS > 15)]
    share = np.mean([G.same_family(p, beat) for p in d[:, 1]])
    print(f"\nA13 S1: {len(d)} decisions after 15 s, {share:.3f} in the beat's family; {G.period_actions(r['S1'].filt)}")
    assert len(d) > 100 and share == 1.0


def test_a5_reported(tmp_path_factory):
    r, truth, _, _ = wi("A5", tmp_path_factory)
    beat = truth.beat_s * FPS
    for v in ("off",) + tuple(G.PERIOD_VARIANTS):
        d = G.decisions(r[v].run)
        m = d[(d[:, 1] > 0) & (d[:, 0] / FPS > 8), 1] / beat
        q, c = np.unique(np.round(m * 4) / 4, return_counts=True)
        top = sorted(zip(q.tolist(), (c / len(m)).round(3).tolist()), key=lambda x: -x[1])[:4]
        print(f"\nA5 {v}: multiples {top}; stability {G.stability(r[v].run)}"
              + (f"; actions {G.period_actions(r[v].filt)}" if r[v].filt is not None else ""))


def test_l4_hook_off_is_byte_identical(tmp_path_factory):
    r, _, _, _ = wi("A5", tmp_path_factory)
    v = mode0("A5", tmp_path_factory)
    acts = G.period_actions(v.filt)
    assert acts.get("off", 0) > 0 and acts["off"] == sum(acts.values())
    for k in ("rows", "sig", "pat", "acf", "frames"):
        assert Path(v.run.files[k]).read_bytes() == Path(r["off"].run.files[k]).read_bytes(), k


def test_mutant_filter_on_by_default_fails_l4(tmp_path_factory):
    """A filter acting with --family-filter=0 (mode 2 standing in, on the vote) changes the rows on A5."""
    r, _, p, d = wi("A5", tmp_path_factory)
    v = G.period_run_variant(EXE, p, d / "mut", "mut", d / "vote.txt", 2)
    assert Path(v.run.files["rows"]).read_bytes() != Path(r["off"].run.files["rows"]).read_bytes()
