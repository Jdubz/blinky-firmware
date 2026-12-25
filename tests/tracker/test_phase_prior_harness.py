"""The accent's continuity prior (AudioTracker::plpPhasePrior; coupled-rhythm plan section 9, "The beat phase on
off-beat kicks", 2026-12-23).

The clap kit's slot bar (synth.CLAP_SLOT_BAR: kicks on 16ths 0 and 6, claps on 4 and 12, hats on 2, 10 and 14) at
120 BPM puts its kicks on beat 0 and beat 1.5. At the beat period the accent fold has two equal kick peaks, at phases
0 and 1/2 (one kick a bar each), and with the recency weights the newest kick was the largest: the accent flipped
every beat and the cycle starts landed at beats 1.0, 1.75, 2.5 and 3.5 of every bar. Known answers:
  - one grid: after lock every cycle start is within 0.05 beat of one grid (either of the kit's two phases, half a
    beat apart: bass flux can't tell them apart, and the prior keeps the one it holds);
  - it follows: with the kit's content moved a quarter beat later at 30 s (a quarter, not a half: a half beat maps
    this kit onto its other phase, which would pass with a rule that never moves), the starts are on one grid again
    once the old content has left the tempo ACF's buffer (12.7 s, and a bar), a quarter beat (mod a half) from the old one;
  - the wrong variant (--no-phase-prior=1, the fold's largest value) is on no single grid. It must fail the check.
The checks read the beat cycles (31 frames at 120 BPM), at least 90% of each window's cycles, so they read the phase.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_support as G  # noqa: E402
import synth as S  # noqa: E402

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")

BEAT_S = 0.5            # 120 BPM
SHIFT_S = 30.0          # where the shifted run moves the kit's content
SHIFT_BEATS = 0.25
GRID_TOL = 0.05         # beats
# The move upsets the period too (with or without the prior, bar decisions near it) until the old content has left the
# tempo ACF's buffer (792 frames, 12.7 s): settled within that and one bar (measured 2026-12-23: 12.6 s)
SETTLE_S = 792 / 62.5 + 2.0


def _render(shift: bool) -> np.ndarray:
    pcm = S.clap_kit_track("slot", seconds=60.0).render(-50.0)
    if not shift:
        return pcm
    i = int(round(SHIFT_S * S.SR))
    gap = np.zeros(int(round(SHIFT_BEATS * BEAT_S * S.SR)), dtype=pcm.dtype)
    return np.concatenate([pcm[:i], gap, pcm[i:]])[: len(pcm)]


def _starts(pcm: np.ndarray, d: Path, extra=()) -> tuple[np.ndarray, np.ndarray]:
    """(cycle start times s, their periods frames) from the tracker's cycle reports."""
    p = d / "in.pcm"
    pcm.tofile(p)
    run = G.load(G.harness(EXE, p, d / "r", ["--onset-pattern-bias=0.3", *extra]))
    t = np.asarray([(c.frame - c.back) / 62.5 for c in run.cycles], float)
    per = np.asarray([c.period_f for c in run.cycles], float)
    return t, per


def _grid_spread(t: np.ndarray) -> tuple[float, float]:
    """(the circular spread of the starts' beat phase, max distance from their circular mean, beats; that mean)."""
    ph = (t / BEAT_S) % 1.0
    m = np.angle(np.mean(np.exp(2j * np.pi * ph))) / (2 * np.pi) % 1.0
    dev = np.abs(((ph - m) + 0.5) % 1.0 - 0.5)
    return float(dev.max()), float(m)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = {}
    for name, shift, extra in (("prior", False, ()), ("no_prior", False, ("--no-phase-prior=1",)),
                               ("shifted", True, ())):
        out[name] = _starts(_render(shift), tmp_path_factory.mktemp(name), extra)
    return out


def _beat_cycles(t, per, lo, hi):
    """The beat cycles' starts in [lo, hi): at least 90% of the window's cycles (a lone bar decision near the move is
    the period's, not the phase's), and at least 10."""
    win = (t >= lo) & (t < hi)
    beat = win & (np.abs(per - 31.25) < 1.5)
    assert beat.sum() >= 10 and beat.sum() >= 0.9 * win.sum(), \
        f"{beat.sum()} beat cycles of {win.sum()} in {lo}-{hi} s: {sorted(set(np.round(per[win])))}"
    return t[beat]


def test_one_grid_on_the_clap_kit(runs):
    t, per = runs["prior"]
    dev, _ = _grid_spread(_beat_cycles(t, per, 10.0, 60.0))
    assert dev <= GRID_TOL, f"cycle starts up to {dev:.3f} beat off one grid"


def test_without_the_prior_there_is_no_one_grid(runs):
    t, per = runs["no_prior"]
    dev, _ = _grid_spread(_beat_cycles(t, per, 10.0, 60.0))
    assert dev > 0.15, f"the wrong variant (no prior) kept one grid ({dev:.3f} beat): the check would be vacuous"


def test_it_follows_a_quarter_beat_move(runs):
    t, per = runs["shifted"]
    before_dev, before = _grid_spread(_beat_cycles(t, per, 10.0, SHIFT_S))
    after_dev, after = _grid_spread(_beat_cycles(t, per, SHIFT_S + SETTLE_S, 60.0))
    assert before_dev <= GRID_TOL and after_dev <= GRID_TOL, (before_dev, after_dev)
    moved = (after - before) % 0.5
    assert abs(moved - SHIFT_BEATS) <= GRID_TOL, f"moved {moved:.3f} beat (mod 1/2), want {SHIFT_BEATS}"
