"""L0 and L1 for the pattern lock signal (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27): the independent reference
(pattern_signal_ref.py) on known answers, its must-fail mutants (plan 3.3), and the study's mirror
(pattern_signal_study.py) against it on random fixtures. No harness."""

from __future__ import annotations

import math

import numpy as np
import pytest

import memory_loss_study as M
import pattern_signal_ref as R
import pattern_signal_study as S


def train(period: int, bins, n_epochs: int, first: int = 0, skip=()):
    """Events at `bins` of every epoch of `period` frames from frame `first`, except the epochs in skip."""
    return [first + k * period + b for k in range(n_epochs) if k not in skip for b in bins]


# --- the fold (K) --------------------------------------------------------------------------------------------------


def test_fold_of_a_steady_kick_is_its_bin():
    ev = train(32, [0], 30)
    pat, mask = R.fold(ev, 32 * 25, 32)
    assert [j for j, m in enumerate(mask) if m] == [0]
    assert pat[0] == 1.0 and max(pat[1:]) == 0.0


def test_fold_needs_two_epochs():
    assert R.fold(train(32, [0], 3), 40.0, 32)[0] == []          # one epoch (8..40) inside the start


def test_fold_equals_memory_loss_fold_pattern():
    """The reference's fold is memory_loss_study's rule (the measured sfold) on integer-period, integer-start cases,
    where the two compute every position identically."""
    rng = np.random.default_rng(3)
    for _ in range(30):
        ev = sorted(set(int(x) for x in rng.integers(0, 3000, 120)))
        start, P = int(rng.integers(900, 3000)), int(rng.integers(20, 100))
        want = M.fold_pattern(M.impulse_train(ev, start + 4), float(start), float(P))
        pat, _ = R.fold([e for e in ev if e < start], start, P)
        assert len(pat) == len(want) and np.allclose(pat, want, atol=1e-12), (start, P)


def test_fold_never_reads_the_start_or_later():
    ev = train(32, [0, 9], 30)
    a = R.fold([e for e in ev if e < 800], 800, 32)
    b = R.fold([e for e in ev if e < 800] + [800, 801, 805], 800, 32)
    assert a == b


# --- K_freeze ------------------------------------------------------------------------------------------------------


def test_freeze_holds_the_pattern_through_a_break():
    """Kicks every 32 frames to frame 992, silence to the start at 1504: K's 12 epochs (from 1120) are empty, so it
    predicts nothing; K_freeze skips the silent epochs and folds the kicks before the break."""
    ev = [e for e in train(32, [0, 12], 40) if e <= 1000]
    assert not any(R.fold(ev, 1504, 32)[1])
    pat, mask = R.fold(ev, 1504, 32, freeze=True)
    assert [j for j, m in enumerate(mask) if m] == [0, 12]


def test_freeze_reaches_back_30_s_only():
    ev = [e for e in train(32, [0], 20)]                          # kicks to frame 608
    assert not any(R.fold(ev, 608 + 1900, 32, freeze=True)[1])    # every epoch with kicks is more than 30 s back
    assert any(R.fold(ev, 608 + 1600, 32, freeze=True)[1])


def sparse_without_breaks():
    """Epochs 1 and 5 of each 6 empty, the longest silence 56 frames: below the 2 s freeze."""
    return [k * 32 + b for k in range(48) for b in ((0,) if k % 3 == 0 else ()) + ((8,) if k % 2 == 0 else ())]


def test_freeze_changes_nothing_without_a_break():
    """Also at a bar-long cycle, where 12 epochs (1320 frames) would reach past the fold's 792: without a break the
    reach is the fold's."""
    ev = sparse_without_breaks()
    for start in (1200, 1376.4, 1500):
        a, b = R.fold([e for e in ev if e < start], start, 32), R.fold([e for e in ev if e < start], start, 32, True)
        assert a == b
    ev = train(110, [0, 40, 70], 30)
    for start in (2600, 3001.5):
        a = R.fold([e for e in ev if e < start], start, 110.0)
        b = R.fold([e for e in ev if e < start], start, 110.0, True)
        assert a == b and len(a[0]) == 110


def test_freeze_needs_a_two_second_silence():
    """An empty epoch between events 124 frames apart is not in a break; 125 apart it is (inclusive)."""
    for gap, skipped in ((124, False), (125, True)):
        ev = [0.0, 32.0, 64.0, 96.0, 128.0, 128.0 + gap]
        assert R._in_break(ev, 140.0, 1.0, 2000.0) is skipped
        assert S.in_break(np.asarray(ev), 140.0, 1.0, 2000.0) is skipped


def _mutant_skip_every_empty(ev, e0, P, s):
    return not any(e0 - 1 <= e <= e0 + P + 1 for e in ev if e < s)


def test_mutant_freeze_skipping_every_empty_epoch_fails(monkeypatch):
    monkeypatch.setattr(R, "_in_break", _mutant_skip_every_empty)
    with pytest.raises(AssertionError):
        test_freeze_changes_nothing_without_a_break()


# --- K_hold --------------------------------------------------------------------------------------------------------

A = [True] + [False] * 15
B = [False] * 8 + [True] + [False] * 7


def test_same_pattern_within_one_bin_circularly():
    a = [False] * 16
    b = [False] * 16
    a[0], b[15] = True, True
    assert R.same_pattern(a, b) and not R.same_pattern(A, B) and R.same_pattern([False] * 16, [False] * 16)
    assert not R.same_pattern(A, [False] * 16)


def test_hold_waits_for_a_second_sighting():
    seq = [(32.0, A), (32.0, B), (32.0, A), (32.0, B), (32.0, B), (32.0, B)]
    assert R.hold(seq) == [A, A, A, A, B, B]


def test_hold_follows_a_period_change_at_once():
    assert R.hold([(32.0, A), (34.0, B)]) == [A, B]           # 6% apart: not comparable
    assert R.hold([(32.0, A), (33.0, B)]) == [A, A]           # 3%: held


def test_mutant_hold_never_switching_fails(monkeypatch):
    monkeypatch.setattr(R, "hold", lambda seq: [list(seq[0][1])] * len(seq))
    with pytest.raises(AssertionError):
        test_hold_waits_for_a_second_sighting()


def test_mutant_hold_switching_at_once_fails(monkeypatch):
    monkeypatch.setattr(R, "hold", lambda seq: [list(m) for _, m in seq])
    with pytest.raises(AssertionError):
        test_hold_waits_for_a_second_sighting()


def test_flicker_counts_comparable_changes_only():
    assert R.flicker([(32.0, A), (32.0, B), (32.0, B), (40.0, A)]) == 0.5
    assert R.flicker([(32.0, A)]) is None


# --- the lock ------------------------------------------------------------------------------------------------------


def test_outcomes():
    assert R.outcomes([10.0, 20.0], [10.5, 20.0]) == [1, 1]
    assert R.outcomes([10.0, 20.0], [10.0, 15.0]) == [1, 0, 0]          # a stray event at 15, a miss at 20
    assert R.outcomes([10.0], []) == [0] and R.outcomes([], [3.0]) == [0]
    assert R.outcomes([10.0], [13.125]) == [1] and R.outcomes([10.0], [13.2]) == [0, 0]   # +-50 ms inclusive


def cycles_of(n: int, P: float = 32.0, mask=A, first: float = 100.0):
    return [(first + c * P + 1, first + c * P, P, mask) for c in range(n)]


def test_lock_on_after_three_off_after_eight():
    """A kick at each cycle's bin 0 for 6 cycles, then nothing (each cycle a miss), then kicks again."""
    cyc = cycles_of(30)
    hits = [100.0 + c * 32 for c in range(6)] + [100.0 + c * 32 for c in range(20, 30)]
    known = [[h for h in hits if h <= cyc[c][0]] for c in range(30)]
    rs = R.lock_series(cyc, known)
    locked = [r["locked"] for r in rs]
    # cycle c checks cycle c - 1: hits at checks 1..6 (on at check 3), misses from check 7 (off after 8: check 14)
    assert locked[:3] == [False, False, False] and all(locked[3:14]) and not any(locked[14:23])
    assert all(locked[23:])                               # three hits after the return (checks 21, 22, 23)
    assert rs[13]["conf"] == pytest.approx(6 / 13)


def test_mutant_no_hysteresis_fails(monkeypatch):
    monkeypatch.setattr(R, "LOCK_OFF", 1)
    orig = R.lock_series
    monkeypatch.setattr(R, "lock_series", lambda c, k, off=1: orig(c, k, off))
    with pytest.raises(AssertionError):
        test_lock_on_after_three_off_after_eight()


def test_events_a_frame_early_belong_to_the_next_cycle():
    """Kicks one frame before each cycle start: each is checked with the cycle whose bin 0 it hits (the window starts
    TOL before the cycle), so every outcome is a hit."""
    cyc = cycles_of(12)
    hits = [99.0 + c * 32 for c in range(12)]
    rs = R.lock_series(cyc, [[h for h in hits if h <= cyc[c][0]] for c in range(12)])
    assert all(o == 1 for r in rs for o in r["outcomes"]) and rs[-1]["locked"]


def test_mutant_window_without_the_tolerance_fails(monkeypatch):
    def mutant(cycles, known, off=R.LOCK_OFF):
        out = []
        for c in range(len(cycles)):
            oc = []
            if c:
                _, sp, Pp, mp = cycles[c - 1]
                pred = [sp + j * Pp / len(mp) for j in range(len(mp)) if mp[j]]
                oc = R.outcomes(pred, [x for x in known[c] if sp <= x < cycles[c][1]])
            out.append({"outcomes": oc, "locked": False, "n": 0, "conf": None})
        return out
    monkeypatch.setattr(R, "lock_series", mutant)
    with pytest.raises(AssertionError):
        test_events_a_frame_early_belong_to_the_next_cycle()


def test_flips_and_agreements():
    assert R.flips([0, 100, 200, 300], [False, True, True, False], 0, 3750) == pytest.approx(2.0)
    assert R.flips([0, 100, 200], [False, True, False], 150, 3750 + 150) == pytest.approx(1.0)
    assert R.agreement([1.0, 2.0, 3.0], [1.01, 2.03, 9.0], (0.0, 10.0), 0.025) == pytest.approx(2 / 6)
    assert R.agreement([], [], (0.0, 1.0), 0.025) is None
    assert R.lock_agreement([0.0, 1.0], [False, True], [0.0, 1.5], [False, True], [0.5, 1.2, 2.0]) == \
        pytest.approx(2 / 3)


# --- the mirror against the reference (L1) -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(8))
def test_mirror_freeze_fold_equals_the_reference(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        n = 4000
        gaps = rng.choice([0, 1], p=[0.7, 0.3], size=40)
        ev = []
        t = 0
        for g in gaps:                                  # bursts of a pattern, with breaks of 2-12 s between some
            P = 32
            ev += [t + k * P + b for k in range(int(rng.integers(4, 20))) for b in (0, int(rng.integers(5, 28)))]
            t = ev[-1] + (int(rng.integers(125, 750)) if g else int(rng.integers(3, 60)))
        ev = sorted(set(e for e in ev if e < n))
        start = float(rng.uniform(300, n))
        P = float(rng.uniform(20, 100))
        known = [e for e in ev if e < start]
        pat, mask = R.fold(known, start, P, freeze=True)
        mine = S.kick_fold(np.asarray(ev, float), start, P, freeze=True)
        assert len(mine) == len(mask)
        for j in np.flatnonzero(np.asarray(mine) != np.asarray(mask)):
            assert S.tied(pat, int(j)), (start, P, j)


@pytest.mark.parametrize("seed", range(4))
def test_mirror_fold_equals_the_reference(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(25):
        ev = np.sort(np.unique(rng.integers(0, 4000, 300))).astype(float)
        start, P = float(rng.uniform(900, 4000)), float(rng.uniform(20, 140))
        pat, mask = R.fold([e for e in ev if e < start], start, P)
        mine = S.kick_fold(ev, start, P)
        for j in np.flatnonzero(np.asarray(mine) != np.asarray(mask)):
            assert S.tied(pat, int(j)), (start, P, j)


@pytest.mark.parametrize("freeze", [False, True])
@pytest.mark.parametrize("P", [32.5, 37.25, 48.0, 64.125])
def test_mirror_fold_equals_the_reference_where_epochs_tie(P, freeze):
    """A pattern repeating at a period whose fraction recurs (32.5: every 2 epochs, 37.25: every 4), so equal values
    in different epochs are common and decide which epoch the Winsorizing drops. The mirror reads each epoch at the
    reference's absolute positions, so those ties fall the same way (the real-output parity found a K_freeze cycle
    where an offset origin broke one, 2026-12-10). With a break, for the freeze."""
    rng = np.random.default_rng(int(P * 8))
    for trial in range(20):
        t0 = float(rng.uniform(0, P))
        offs = sorted({0, int(rng.integers(3, int(P) - 3)), int(rng.integers(3, int(P) - 3))})
        ev = sorted({int(round(t0 + n * P + b)) for n in range(120) for b in offs})
        if freeze:
            cut = int(rng.integers(1500, 2500))
            ev = [e for e in ev if not cut <= e < cut + int(rng.integers(200, 900))]
        for start in (float(ev[-1]) + float(rng.uniform(1, P)), float(rng.uniform(2600, ev[-1]))):
            pat, mask = R.fold([e for e in ev if e < start], start, P, freeze=freeze)
            mine = S.kick_fold(np.asarray(ev, float), start, P, freeze=freeze)
            assert len(mine) == len(mask)
            for j in np.flatnonzero(np.asarray(mine) != np.asarray(mask)):
                assert S.tied(pat, int(j)), (trial, start, j)


@pytest.mark.parametrize("seed", range(6))
def test_mirror_hold_flicker_lock_equal_the_reference(seed):
    rng = np.random.default_rng(200 + seed)
    pats = [np.asarray(rng.random(16) < 0.2) for _ in range(4)]
    seq, cyc, t = [], [], 50.0
    for c in range(120):
        P = 32.0 if c < 60 else float(rng.choice([32.0, 32.5, 36.0]))
        m = pats[int(rng.integers(0, 4))] if rng.random() < 0.3 else pats[0]
        seq.append((P, m))
        cyc.append((t + 0.7, t, P, m))
        t += P
    assert [list(m) for m in S.hold_masks(seq)] == [list(map(bool, m)) for m in R.hold([(p, list(m)) for p, m in seq])]
    f1, f2 = S.flicker(seq), R.flicker([(p, list(m)) for p, m in seq])
    assert (f1 is None and f2 is None) or f1 == pytest.approx(f2, abs=1e-12)
    ev = np.sort(rng.uniform(50, t, 160)).round()
    known = [ev[ev <= c[0]] for c in cyc]
    for off in (R.LOCK_OFF, R.LOCK_OFF_SENS):
        mine = S.lock_series(cyc, known, off)
        ref = R.lock_series([(a, b, c, list(map(bool, m))) for a, b, c, m in cyc], [list(k) for k in known], off)
        assert mine["locked"].tolist() == [r["locked"] for r in ref]
        assert mine["outcomes"] == [r["outcomes"] for r in ref]
        assert mine["n"].tolist() == [r["n"] for r in ref]
        frames = np.asarray([c[0] for c in cyc])
        a = S.flips_per_min(frames, mine["locked"], 300.0, t)
        b = R.flips(list(frames), [r["locked"] for r in ref], 300.0, t)
        assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_mirror_agreements_equal_the_reference(seed):
    rng = np.random.default_rng(300 + seed)
    a = np.sort(rng.uniform(0, 60, 200))
    keep = rng.random(200) < 0.8
    b = np.sort(np.concatenate([a[keep] + rng.normal(0, 0.015, keep.sum()), rng.uniform(0, 60, 30)]))
    for tol in (S.AGREE_TOL, S.AGREE_TIGHT):
        assert S.agreement(a, b, (5.0, 55.0), tol) == pytest.approx(R.agreement(list(a), list(b), (5.0, 55.0), tol))
    ta, tb = np.sort(rng.uniform(0, 60, 20)), np.sort(rng.uniform(0, 60, 25))
    sa, sb = rng.random(20) < 0.5, rng.random(25) < 0.5
    grid = np.arange(10.0, 60.0, 0.1)
    mine = float((S.state_on(ta, sa, grid) == S.state_on(tb, sb, grid)).mean())
    assert mine == pytest.approx(R.lock_agreement(ta, sa, tb, sb, grid), abs=1e-12)


def test_validity_reads_locked_and_unlocked_windows():
    starts = [float(x) for x in range(10, 40)]
    win_f = [0.9 if w0 >= 25 else 0.3 for w0 in starts]
    v = S.validity(win_f, starts, np.asarray([0.0, 26.0]), np.asarray([False, True]))
    assert v == pytest.approx(0.9 - (0.3 * 15 + 0.9) / 16)
    assert S.validity(win_f, starts, np.asarray([0.0]), np.asarray([True])) is None   # never unlocked


def test_primary_family_is_the_four_candidates():
    assert S.CANDIDATES == ("K", "K_freeze", "K_hold", "K_snare") and S.ORACLE not in S.CANDIDATES
    assert math.isclose(R.TOL, 3.125)
