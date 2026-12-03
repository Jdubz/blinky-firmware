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
