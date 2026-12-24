"""L2 for the pattern lock score (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26): synthetic audio through the harness, the
truth's anchors as the score's truth. Every comparison is at the chip's own cycles (memory_loss_study.stream_wraps),
so the chip's cycle length is the same on both sides.

  A3   (a 4/4 drop after a 15 s breakdown): the scorer's re-lock for the chip's fold, and for the fold's rule on the
       truth's anchors (sfold), each equal a count by hand from the dumped predictions. sfold's tau is not 0, as the
       plan wrote: the fold reads epochs inside the last 792 frames (12.7 s), all silent at the return, and the
       Winsorized fold drops the one epoch that holds kicks: it can't predict the entry, and locks some cycles later
       (4.2 s on the chip's 0.96 s cycles, 2.05 beats, when first run: the epochs drift against the beat).
  A12  (a moving bass line under 4/4 kicks): the chip's bass-flux fold locks below sfold on the truth's anchors.
  A17  (a sparse breakbeat with a backbeat and a bass line doubling its accents): the fold's rules on the bass line
       lock above the same rules on the kicks alone, and score below them on T3. The plan's form, the chip's fold
       above sfold on the kicks, did not hold when first run (xfail, strict; reported to the owner).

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


def null(cyc, beat_s: float) -> list:
    """The deciding null's draws: rot-16ths on the truth's 16ths."""
    rng = np.random.default_rng(C.SEED)
    return [C.deciding_phases(cyc, rng, beat_s / 4) for _ in range(C.NULL_DRAWS)]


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
            # derived (module docstring): the fold's buffer is silent at the return, so the entry can't be predicted;
            # it locks once enough epochs hold the kicks (how many depends on the chip's cycle against the beat)
            assert not rec["entry_hit"] and locked and rec["tau"] > 0


def pair(a: dict, b: dict, key: str) -> tuple[float, float]:
    """Both predictors' micro PL (C.pair_micro) on the windows both score; key PL_f or PL_u."""
    return C.pair_micro(a, b)[key[-1]]


def test_a12_the_bass_flux_fold_locks_below_the_fold_on_the_anchors(tmp_path):
    truth, an, ws, starts, end = run_scenario("A12", tmp_path)
    fold = lock_cycles(ws, "fold", HL.ONSET_S)
    oracle = lock_cycles(ws, "sfold", 0.0)
    rf = C.pattern_lock(fold, an.t, [], starts, end, 1, null(fold, truth.beat_s))
    ro = C.pattern_lock(oracle, an.t, [], starts, end, 1, null(oracle, truth.beat_s))
    for key in ("PL_f", "PL_u"):
        f, o = pair(rf, ro, key)
        assert f < o, (key, f, o)


def a17_compare(a: list, b: list, an, truth, starts, end) -> dict:
    """PL (both readings) and T3 against the kicks, of predictor a and b on the windows both score."""
    ra = C.pattern_lock(a, an.t, [], starts, end, 1, null(a, truth.beat_s))
    rb = C.pattern_lock(b, an.t, [], starts, end, 1, null(b, truth.beat_s))
    out = {key: pair(ra, rb, key) for key in ("PL_f", "PL_u")}
    kt = np.asarray(truth.kicks, float)
    t3 = [np.asarray(C.t3_windows(*C.horizon_predictions(c, 1), kt, starts)[0], float) for c in (a, b)]
    m = np.isfinite(t3[0]) & np.isfinite(t3[1])
    assert m.sum() > 20
    out["T3"] = (float(t3[0][m].mean()), float(t3[1][m].mean()))
    return out


def a17_streams(tmp_path):
    """A17 through the harness, with the fold's rules on the truth's bass notes and on its kicks alone at the chip's
    cycles."""
    import rhythm_xref as X
    import synth as S
    pcm, truth = S.scenario("A17")
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    run = X.load(X.harness(EXE, p, tmp_path / "o"))
    an = C.pattern_anchors(truth.kicks, truth.snares)
    assert len(an.t) == 5 * 32                                          # kicks and snares, none in unison
    out = {}
    for name, ev in (("bass", truth.others["bass"]), ("kicks", truth.kicks)):
        fr = list(np.asarray(ev, float) * CC.FPS)
        ws, _ = M.stream_wraps(run, fr, M.impulse_train(fr, len(run.f_rows) + 4))
        out[name] = ws
    end = min(truth.duration, len(run.f_rows) / CC.FPS)
    return truth, an, out, C.span_window_starts(end), end


def test_a17_locking_to_the_bass_beats_the_kicks_alone_and_loses_on_t3(tmp_path):
    """The scorer's win case on real audio: the fold's rules on A17's bass line (every accent and one more a bar) lock
    above the same rules on its kicks alone, at the same chip cycles, and score below them on T3."""
    truth, an, ws, starts, end = a17_streams(tmp_path)
    starts_b = {round(w.start, 9) for w in ws["bass"]} & {round(w.start, 9) for w in ws["kicks"]}
    bass = lock_cycles([w for w in ws["bass"] if round(w.start, 9) in starts_b], "sfold", 0.0)
    kicks = lock_cycles([w for w in ws["kicks"] if round(w.start, 9) in starts_b], "sfold", 0.0)
    got = a17_compare(bass, kicks, an, truth, starts, end)
    for key in ("PL_f", "PL_u"):
        assert got[key][0] > got[key][1], (key, got[key])
    assert got["T3"][0] < got["T3"][1], got["T3"]


def test_a17_the_chips_fold_locks_to_the_bass(tmp_path):
    """Plan 4.26's A17 as written: the chip's bass-flux fold above sfold on the truth's kicks alone on PL. A strict
    xfail from 2026-12-08 (PL_f 0.195 against 0.264) until the accent's continuity prior (2026-12-23, plan 9 "The beat
    phase on off-beat kicks"): A17's sparse breakbeat kicks flipped the beat fold's accent between its peaks; with the
    prior 0.541 against 0.467."""
    truth, an, ws, starts, end = a17_streams(tmp_path)
    fold = lock_cycles(ws["kicks"], "fold", HL.ONSET_S)
    kicks = lock_cycles(ws["kicks"], "sfold", 0.0)
    got = a17_compare(fold, kicks, an, truth, starts, end)
    for key in ("PL_f", "PL_u"):
        assert got[key][0] > got[key][1], (key, got[key])
