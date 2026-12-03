"""L0/L1 tests of phase2_study's pure helpers (no harness)."""

import numpy as np
import pytest

import phase2_study as P


def test_t1_follows_the_period_in_force():
    dec_t = np.array([1.0, 2.0, 3.0])
    rows = np.array([0.5, 1.5, 2.5, 3.5])
    ok = P.t1_of(dec_t, [30.0, 45.0, 60.0], rows, beat_s=30.0 / 62.5)
    assert list(ok) == [False, True, False, True]  # nothing before the first decision; 45 is 1.5x


def test_flips_count_family_changes_only():
    t = list(np.arange(0, 61, 1.0))
    seq = [30.0] * 20 + [60.0] * 20 + [45.0] * 21   # x2 is no flip; to 1.5x is one
    assert P.flips_per_min(seq, t) == pytest.approx(1.0)


def test_event_score_removes_latency():
    kicks = np.arange(1.0, 20.0, 0.5)
    ev = kicks + 0.030
    sc = P.event_score(ev, kicks)
    assert sc["recall"] == 1.0 and sc["precision"] == 1.0 and sc["latency_ms"] == pytest.approx(30.0)
    sc2 = P.event_score(np.concatenate([ev, kicks[:10] + 0.25]), kicks)
    assert sc2["precision"] == pytest.approx(len(ev) / (len(ev) + 10), abs=1e-3)


def _frames(highflux, superflux, bands=0.0):
    n = len(highflux)
    names = ["t", "superflux", "highflux"] + P.HIGH_BANDS
    fr = np.zeros(n, dtype=[(k, float) for k in names])
    fr["t"] = np.arange(n) / 62.5
    fr["highflux"], fr["superflux"] = highflux, superflux
    for b in P.HIGH_BANDS:
        fr[b] = bands
    return fr


def test_high_events_read_the_chips_signal():
    """The chip's high-band picker runs on getHighFlux (the dump's highflux column) at its own scale: a snare at the
    median reviewed track's 99th percentile (0.006) over a 0.0001 floor fires at HIGH_DELTA; the band sum doesn't."""
    n, period = 1500, 30
    hit = (np.arange(n) % period) == period - 1
    fr = _frames(np.where(hit, 0.006, 0.0001), np.where(hit, 20.0, 0.0))
    ev = P.high_events(fr, P.DEFAULT_DELTA_H)
    assert len(ev) == hit.sum()
    assert len(P.high_events_preport(fr)) == 0       # the pre-port reference reads other columns


def test_high_delta_is_the_chips():
    """The study's default high delta, the mirror's and RhythmSignals.h's are one constant (and the kick one too)."""
    import re
    from pathlib import Path

    import rhythm_signals_ref as RSR
    h = (Path(__file__).resolve().parents[2] / "blinky-things/audio/RhythmSignals.h").read_text()
    chip = {k: float(re.search(rf"float {k} = ([0-9.e-]+)f;", h).group(1)) for k in ("KICK_DELTA", "HIGH_DELTA")}
    assert P.DEFAULT_DELTA_H == RSR.HIGH_DELTA
    assert chip["HIGH_DELTA"] == pytest.approx(float(RSR.HIGH_DELTA), rel=1e-6)
    assert chip["KICK_DELTA"] == pytest.approx(float(RSR.KICK_DELTA), rel=1e-6)
    assert P.DEFAULT_DELTA_K == pytest.approx(float(RSR.KICK_DELTA), rel=1e-6)
    assert P.HIGH_DELTA_GRID.min() <= chip["HIGH_DELTA"] <= P.HIGH_DELTA_GRID.max()
