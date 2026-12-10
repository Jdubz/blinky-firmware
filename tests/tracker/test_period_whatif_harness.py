"""L2 and L4 for the period what-if (plan 4.5, 7 item 8): the full harness on synthetic audio, S1's lock and S2's
kick+snare vote from the hook-off run (period_whatif), the filters through --family-filter.

Asserted:
  every run   the dump's keep and action equal period_whatif.keep on the same series and periods (the C++ filter is the
              reference's); the series read is the hook-off run's at the snapshot's frame; the inputs are unchanged
              with the hook on: the frame dump's spectral columns, and the candidate list of every decision (so today's
              decision g, which S1 reads, is the same in every run)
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

import period_whatif as W
import synth as S

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")
FPS = 62.5
SPECTRAL = ("t", "sframe", "bassflux", "highflux", "superflux")
_cache: dict = {}


def wi(name, tmp_path_factory):
    if name not in _cache:
        pcm, truth = S.scenario(name)
        d = tmp_path_factory.mktemp(f"per_{name}")
        p = d / f"{name}.pcm"
        pcm.tofile(p)
        _cache[name] = (W.whatif(EXE, p, d), truth, p, d)
    return _cache[name]


def candidates(filt) -> dict:
    return {int(sf): [int(x) for x in filt[filt["sframe"] == sf]["period"]] for sf in np.unique(filt["sframe"])}


def mode0(name, tmp_path_factory):
    r, _, p, d = wi(name, tmp_path_factory)
    key = (name, "mode0")
    if key not in _cache:
        _cache[key] = W.run_variant(EXE, p, d / "mode0", "mode0", d / "S1.txt", 0)
    return _cache[key]


@pytest.mark.parametrize("name", ["A2", "A5", "A13"])
def test_filter_parity_and_input_identity(name, tmp_path_factory):
    r, _, _, _ = wi(name, tmp_path_factory)
    ref = mode0(name, tmp_path_factory)
    base = candidates(ref.filt)
    for v in W.VARIANTS:
        src, mode = W.VARIANTS[v]
        run = r[v]
        for col in SPECTRAL:
            assert np.array_equal(run.run.frames[col], r["off"].run.frames[col]), (v, col)
        assert candidates(run.filt) == base, v          # the decision's inputs: every candidate list unchanged
        series = r["series"][src]
        bad = 0
        for sf in np.unique(run.filt["sframe"]):
            rows = run.filt[run.filt["sframe"] == sf]
            P = float(series[int(sf)]) if int(sf) < len(series) else 0.0
            assert all(np.float32(x) == np.float32(P) for x in rows["tau"]), (v, int(sf))
            keep, act = W.keep([float(x) for x in rows["period"]], P, mode)
            bad += int(list(rows["keep"].astype(bool)) != keep or rows["action"][0] != act)
        print(f"\n{name} {v}: {len(np.unique(run.filt['sframe']))} decisions, {bad} differ from period_whatif.keep; "
              f"{W.actions(run.filt)}")
        assert bad == 0


def test_a2_s1_exact_tracks_the_tempo_step(tmp_path_factory):
    r, truth, _, _ = wi("A2", tmp_path_factory)
    d = W.decisions(r["S1_exact"].run)
    d = d[d[:, 1] > 0]
    b0, b1 = 60 / 128 * FPS, 60 / 132 * FPS
    before = d[(d[:, 0] / FPS > 15) & (d[:, 0] / FPS < 29), 1]
    after = d[d[:, 0] / FPS > 40, 1]

    def near_multiple(med, beat):
        m = 2 ** round(np.log2(med / beat))
        return abs(med / (m * beat) - 1.0)
    e0, e1 = near_multiple(float(np.median(before)), b0), near_multiple(float(np.median(after)), b1)
    print(f"\nA2 S1_exact: median before {np.median(before):.2f} ({e0:.4f} off), after {np.median(after):.2f} "
          f"({e1:.4f} off); actions {W.actions(r['S1_exact'].filt)}")
    assert e0 <= 0.01 and e1 <= 0.01


def test_a13_s1_family_stays_in_the_beat_family(tmp_path_factory):
    r, truth, _, _ = wi("A13", tmp_path_factory)
    beat = truth.beat_s * FPS
    d = W.decisions(r["S1"].run)
    d = d[(d[:, 1] > 0) & (d[:, 0] / FPS > 15)]
    share = np.mean([W.same_family(p, beat) for p in d[:, 1]])
    print(f"\nA13 S1: {len(d)} decisions after 15 s, {share:.3f} in the beat's family; {W.actions(r['S1'].filt)}")
    assert len(d) > 100 and share == 1.0


def test_a5_reported(tmp_path_factory):
    r, truth, _, _ = wi("A5", tmp_path_factory)
    beat = truth.beat_s * FPS
    for v in ("off",) + tuple(W.VARIANTS):
        d = W.decisions(r[v].run)
        m = d[(d[:, 1] > 0) & (d[:, 0] / FPS > 8), 1] / beat
        q, c = np.unique(np.round(m * 4) / 4, return_counts=True)
        top = sorted(zip(q.tolist(), (c / len(m)).round(3).tolist()), key=lambda x: -x[1])[:4]
        print(f"\nA5 {v}: multiples {top}; stability {W.stability(r[v].run)}"
              + (f"; actions {W.actions(r[v].filt)}" if r[v].filt is not None else ""))


def test_l4_hook_off_is_byte_identical(tmp_path_factory):
    r, _, _, _ = wi("A5", tmp_path_factory)
    v = mode0("A5", tmp_path_factory)
    acts = W.actions(v.filt)
    assert acts.get("off", 0) > 0 and acts["off"] == sum(acts.values())
    for k in ("rows", "sig", "pat", "acf", "frames"):
        assert Path(v.run.files[k]).read_bytes() == Path(r["off"].run.files[k]).read_bytes(), k


def test_mutant_filter_on_by_default_fails_l4(tmp_path_factory):
    """A filter acting with --family-filter=0 (mode 2 standing in, on the vote) changes the rows on A5."""
    r, _, p, d = wi("A5", tmp_path_factory)
    v = W.run_variant(EXE, p, d / "mut", "mut", d / "vote.txt", 2)
    assert Path(v.run.files["rows"]).read_bytes() != Path(r["off"].run.files["rows"]).read_bytes()
