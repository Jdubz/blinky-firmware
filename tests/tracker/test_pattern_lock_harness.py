"""L2 for the pattern lock score (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26): synthetic audio through the harness, the
truth's anchors as the score's truth. Every comparison is at the chip's own cycles (memory_loss_study.stream_wraps),
so the chip's cycle length is the same on both sides.

  A3   (a 4/4 drop after a 15 s breakdown): the scorer's re-lock for the chip's fold, and for the fold's rule on the
       truth's anchors (sfold), each equal a count by hand from the dumped predictions. sfold's tau is not 0, as the
       plan wrote: the fold reads epochs inside the last 792 frames (12.7 s), all silent at the return, and the
       Winsorized fold drops the one epoch that holds kicks, so it predicts from the second cycle after the entry's.
  A12  (a moving bass line under 4/4 kicks): the chip's bass-flux fold locks below sfold on the truth's anchors.
  A17  (a sparse breakbeat with a backbeat and a bass line doubling its accents): the chip's fold locks above sfold on
       the truth's kicks alone, and scores below it on T3.

Predictions are moved to the truth's clock by their known lag: the chip's fold by harness_lag.ONSET_S, sfold on the
truth by 0 (its events are the truth's own frames).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import confidence_study as C
import harness_lag as HL
import memory_fold_study as CC
import memory_loss_study as M

EXE = os.environ.get("TRACKER_HARNESS")
pytestmark = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def lock_cycles(wraps: list, predictor: str, lag: float) -> list:
    """The predictor's cycles on the truth's clock: (start, period s, predicted times, bins) per wrap, placed as T3
    places them (confidence_study.place at the wrap's start)."""
    out = []
    for w in wraps:
        nb = w.nbs.get(predictor, w.nb)
        s = w.start - lag
        out.append((s, w.period, C.place(s, w.period, np.flatnonzero(w.preds[predictor][1]), nb), nb))
    return out


def run_scenario(name: str, tmp_path, events: str = "anchors"):
    """The scenario through the harness and stream_wraps fed the truth (events: "anchors", the kicks and snares
    deduplicated, or "kicks"). Returns (truth, anchors, wraps, starts, end)."""
    import rhythm_xref as X
    import synth as S
    pcm, truth = S.scenario(name)
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    run = X.load(X.harness(EXE, p, tmp_path / "o"))
    an = C.pattern_anchors(truth.kicks, truth.snares)
    feed = an.t if events == "anchors" else np.asarray(truth.kicks, float)
    fr = list(feed * CC.FPS)
    ws, _ = M.stream_wraps(run, fr, M.impulse_train(fr, len(run.f_rows) + 4))
    end = min(truth.duration, len(run.f_rows) / CC.FPS)
    assert len(ws) > 30
    return truth, an, ws, C.span_window_starts(end), end


def null(cyc) -> list:
    rng = np.random.default_rng(C.SEED)
    return [C.null_phases(cyc, rng) for _ in range(C.NULL_DRAWS)]


def hand_relock(at: np.ndarray, pred: np.ndarray, entry: float, limit: float, k: int = 3,
                tol: float = C.PL_TOL) -> tuple[float, bool]:
    """tau counted by hand from the predictions: anchors more than 2 tol apart (A3's kicks are 469 ms apart), so an
    anchor is hit when any prediction lies within tol of it, and every prediction beyond one per hit anchor is a
    stray. The lock is the first anchor from the entry starting k hits in a row with no stray from its time to the
    k-th's; tau capped at `limit`."""
    assert np.diff(at).min() > 2 * tol
    hit = np.array([bool((np.abs(pred - a) <= tol + 1e-12).any()) for a in at])
    used = np.zeros(len(pred), bool)
    for a in at:
        near = np.flatnonzero(np.abs(pred - a) <= tol + 1e-12)
        if len(near):
            used[near[np.argmin(np.abs(pred[near] - a))]] = True
    strays = pred[~used]
    i0 = int(np.searchsorted(at, entry))
    for j in range(i0, len(at) - k + 1):
        if at[j] >= limit:
            break
        if hit[j:j + k].all() and not ((strays >= at[j]) & (strays <= at[j + k - 1])).any():
            return float(at[j] - entry), True
    return float(limit - entry), False


def test_a3_relock_is_the_hand_count(tmp_path):
    truth, an, ws, starts, end = run_scenario("A3", tmp_path)
    bt = C.label_breaks(truth.kicks)
    assert bt == [pytest.approx(truth.sections[1], abs=1e-3)]          # the returning kick, after the 15 s gap
    entry = bt[0]
    for predictor, lag in (("fold", HL.ONSET_S), ("sfold", 0.0)):
        cyc = lock_cycles(ws, predictor, lag)
        r = C.pattern_lock(cyc, an.t, bt, starts, end, 1, [])
        rec = r["relock"][0]
        assert rec is not None and rec["entry"] == pytest.approx(entry, abs=1e-9)
        limit = rec["entry"] + rec["cap"]
        pred, _ = C.horizon_predictions(cyc, 1)
        tau, locked = hand_relock(an.t, pred, entry, limit)
        assert (rec["tau"], rec["locked"]) == (pytest.approx(tau, abs=1e-9), locked), predictor
        if predictor == "sfold":
            # derived (module docstring): nothing predicted in the entry's cycle or the next, locked in the one after
            w = next(x for x in ws if x.start <= entry < x.start + x.period)
            assert not rec["entry_hit"] and locked
            assert w.period - C.PL_TOL < rec["tau"] <= 2 * w.period + truth.beat_s + C.PL_TOL, (rec["tau"], w.period)


def mean_pl(r: dict, other: dict, key: str) -> tuple[float, float]:
    """Both predictors' window means of key on the windows both score."""
    a, b = np.asarray(r[key], float), np.asarray(other[key], float)
    m = np.isfinite(a) & np.isfinite(b)
    assert m.sum() > 20
    return float(a[m].mean()), float(b[m].mean())


def test_a12_the_bass_flux_fold_locks_below_the_fold_on_the_anchors(tmp_path):
    truth, an, ws, starts, end = run_scenario("A12", tmp_path)
    fold = lock_cycles(ws, "fold", HL.ONSET_S)
    oracle = lock_cycles(ws, "sfold", 0.0)
    rf = C.pattern_lock(fold, an.t, [], starts, end, 1, null(fold))
    ro = C.pattern_lock(oracle, an.t, [], starts, end, 1, null(oracle))
    for key in ("PL_f", "PL_u"):
        f, o = mean_pl(rf, ro, key)
        assert f < o, (key, f, o)


def test_a17_locking_to_the_bass_beats_the_kicks_alone_and_loses_on_t3(tmp_path):
    truth, an, ws, starts, end = run_scenario("A17", tmp_path, events="kicks")
    assert len(an.t) == 5 * 32                                          # kicks and snares, none in unison
    fold = lock_cycles(ws, "fold", HL.ONSET_S)
    kicks = lock_cycles(ws, "sfold", 0.0)
    rf = C.pattern_lock(fold, an.t, [], starts, end, 1, null(fold))
    rk = C.pattern_lock(kicks, an.t, [], starts, end, 1, null(kicks))
    for key in ("PL_f", "PL_u"):
        f, k = mean_pl(rf, rk, key)
        assert f > k, (key, f, k)
    kt = np.asarray(truth.kicks, float)
    t3 = {}
    for name, cyc in (("fold", fold), ("kicks", kicks)):
        pred, span = C.horizon_predictions(cyc, 1)
        t3[name] = np.asarray(C.t3_windows(pred, span, kt, starts)[0], float)
    m = np.isfinite(t3["fold"]) & np.isfinite(t3["kicks"])
    assert m.sum() > 20
    assert t3["fold"][m].mean() < t3["kicks"][m].mean(), (t3["fold"][m].mean(), t3["kicks"][m].mean())
