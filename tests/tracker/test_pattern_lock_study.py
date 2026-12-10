"""L0 and L2 for the pattern lock study (pattern_lock_study.py, plan 4.26 "First use"): its fold on a local train is
the whole track's, its placement and lag, the steady-state windows, the anchor classes, the pre-registered primary rows
(Holm over the 4 candidates, both readings) with their must-fail mutant, and the report on made-up rows; with the
harness, its predictions at the chip's cycles against the memory studies' and the real-output parity on synthetic
audio."""

from __future__ import annotations

import os

import numpy as np
import pytest

import confidence_study as C
import memory_loss_study as M
import pattern_lock_study as PS
import verdict as V


@pytest.mark.parametrize("seed", range(6))
def test_local_fold_is_the_whole_tracks_fold(seed):
    rng = np.random.default_rng(seed)
    n = 6000
    ev = np.sort(rng.uniform(0, n, 400))
    x = M.impulse_train(ev, n + 4)
    for _ in range(40):
        start = float(rng.uniform(5, n - 5))
        period = float(rng.uniform(20, 140))
        want = M.fold_mask(M.fold_pattern(x, start, period))
        assert np.array_equal(PS.local_fold(ev, start, period), want), (start, period)


def test_local_fold_reads_nothing_after_the_start():
    rng = np.random.default_rng(9)
    ev = np.sort(rng.uniform(0, 2000, 120))
    start, period = 1500.4, 37.0
    later = np.concatenate([ev[ev <= 1500], [1501.0, 1503.0, 1530.0]])
    assert np.array_equal(PS.local_fold(ev[ev <= 1500], start, period), PS.local_fold(later, start, period))


def test_lock_cycles_place_at_the_lag():
    m = np.zeros(16, bool)
    m[[0, 4]] = True
    cyc = PS.lock_cycles([(10.0, 2.0, m), (12.0, 2.0, np.zeros(16, bool))], 0.02)
    assert cyc[0][0] == pytest.approx(9.98) and cyc[0][3] == 16
    assert cyc[0][2] == pytest.approx([9.98, 10.48]) and len(cyc[1][2]) == 0


def test_steady_mask_leaves_out_each_boundary_stretch():
    """Anchors every 0.5 s on 0-30 s and 46-80 s, a boundary at 46: the stretch [29.5, 46 + 30) is out; a window
    [w0, w0 + 4) overlapping it is not steady."""
    at = np.concatenate([np.arange(0, 30, 0.5), np.arange(46, 80, 0.5)])
    starts = C.span_window_starts(80.0)
    m = PS.steady_mask(starts, at, [46.0], 80.0)
    for w0, ok in zip(starts, m):
        assert ok == (w0 + C.WIN_S <= 29.5 or w0 >= 76.0), w0


def test_class_hits():
    an = C.pattern_anchors([0.0, 1.0, 2.0], [1.0, 3.0])          # kick, both, kick, snare
    real = {"inside": np.array([True, True, True, True]), "matched": np.array([True, False, False, True])}
    assert PS.class_hits(an, real) == {"kick": 0.5, "snare": 1.0, "both": 0.0}


def rows_of(deltas_f: dict, deltas_u: dict, n: int) -> list[dict]:
    """Made-up tracks: per candidate a constant delta per reading against a fold at 0.2."""
    out = []
    for i in range(n):
        rows = {}
        for c in PS.CANDIDATES + (PS.ORACLE,):
            rows[c] = {"PL_f_h1": (0.2 + deltas_f.get(c, 0.0) * (1 + 0.01 * i), 0.2),
                       "PL_u_h1": (0.2 + deltas_u.get(c, 0.0) * (1 + 0.01 * i), 0.2)}
        out.append({"track": f"t{i}", "rows": rows})
    return out


def check_holm_family():
    """6 tracks, every candidate up on every track on both readings: each two-sided p is 2 / 64 = 0.031, Holm over 4
    gives 0.125, so no row reads gain."""
    d = {c: 0.1 for c in PS.CANDIDATES}
    pr = PS.primary(rows_of(d, d, 6))
    for c in PS.CANDIDATES:
        assert pr[c]["f"]["p_two_sided"] == pytest.approx(2 / 64)
        assert pr[c]["holm_f"] == pytest.approx(0.125)
        assert pr[c]["reading"] == "within noise (PL_f up, PL_u up)"


def test_primary_rows_are_holm_over_four():
    check_holm_family()


def test_primary_rows_read_gain_drumless_and_noise():
    """15 tracks: 1x up on both readings (p 2 / 2^15, Holm 4x: a gain); sfold_kicks up on PL_f only (drumless
    stretches); sfold_onsets flat; the oracle is never in the family."""
    pr = PS.primary(rows_of({"1x": 0.1, "sfold_kicks": 0.1, PS.ORACLE: 0.5}, {"1x": 0.1}, 15))
    assert pr["1x"]["reading"] == "gain"
    assert pr["sfold_kicks"]["reading"] == "decided by drumless stretches"
    assert pr["sfold_onsets"]["reading"].startswith("within noise")
    assert PS.ORACLE not in pr and set(pr) == set(PS.CANDIDATES)


def test_mutant_primary_without_holm_fails(monkeypatch):
    monkeypatch.setattr(V, "holm", lambda p: dict(p))
    with pytest.raises(AssertionError):
        check_holm_family()


def test_the_track_set_is_every_complete_review():
    """No fixed list or count: main takes drum_errors_study.reviewed() (the corpus's complete flag) unless --tracks."""
    import inspect
    src = inspect.getsource(PS.main)
    assert "reviewed()" in src and "15" not in src and "18" not in src


# --- with the harness ----------------------------------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")
harness = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


def synthetic(name: str, tmp_path):
    import rhythm_xref as X
    import s3_xref as SX
    import snare_memory_study as SM
    import snare_stage_a_study as SA
    import snare_xref as SNX
    import synth as S
    pcm, truth = S.scenario(name)
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    s3d, sn = tmp_path / "s3.csv", tmp_path / "sn.csv"
    run = X.load(X.harness(EXE, p, tmp_path / "o", [f"--s3-dump={s3d}", f"--snare-dump={sn}"]))
    an = C.pattern_anchors(truth.kicks, truth.snares)
    fr = run.frames
    streams = {"kicks": X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)].astype(float),
               "onsets": np.asarray(fr["sframe"], float)[SA.candidate_frames(fr["upulse"])],
               "snareD": SM.chip_events(SNX.read_dump(sn)), "oracle": an.t * PS.FPS}
    return run, truth, an, streams, SX.read_dump(s3d)


@harness
def test_chip_masks_are_the_memory_studies(tmp_path):
    """A12: the fold and 1x at every cycle the memory studies compare are theirs (memory_loss_study.chip_wraps), and
    the oracle's fold on the truth's anchors is stream_wraps' sfold on the same events."""
    run, truth, an, streams, s3 = synthetic("A12", tmp_path)
    masks = PS.chip_masks(run, s3, streams)
    assert all(len(v) == len(s3) for v in masks.values())
    by_start = {round(s, 9): i for i, (s, _, _) in enumerate(masks[PS.FOLD])}
    chip, _ = M.chip_wraps(run, s3)
    assert len(chip) > 20
    for w in chip:
        i = by_start[round(w.start, 9)]
        assert np.array_equal(masks[PS.FOLD][i][2], w.preds["fold"][1])
        assert np.array_equal(masks["1x"][i][2], w.preds["1x"][1])
    fr = list(an.t * PS.FPS)
    ws, _ = M.stream_wraps(run, fr, M.impulse_train(fr, len(run.f_rows) + 4))
    assert len(ws) > 20
    for w in ws:
        i = by_start[round(w.start, 9)]
        assert np.array_equal(masks[PS.ORACLE][i][2], w.preds["sfold"][1])


@harness
def test_real_output_parity_and_scores_on_a17(tmp_path):
    """A17 end to end: the study's parity check passes on its own outputs, and every row is computed."""
    from run_tracker_eval import WARMUP_S
    run, truth, an, streams, s3 = synthetic("A17", tmp_path)
    masks = PS.chip_masks(run, s3, streams)
    lags = {p: 0.0 if p == PS.ORACLE else 0.02 for p in PS.PREDICTORS}
    cycles = {p: PS.lock_cycles(masks[p], lags[p]) for p in PS.PREDICTORS}
    end = min(truth.duration, len(run.f_rows) / PS.FPS) - 0.03
    starts = C.span_window_starts(end)
    breaks = C.label_breaks(truth.kicks)
    q = truth.beat_s / 4
    ghost = np.asarray([truth.kicks[3] + 2 * q, truth.kicks[40] + q])     # two minor hits, between the anchors
    for minor in (None, ghost):
        assert PS.parity(cycles, an, truth.kicks, truth.snares, breaks, [], starts, end, q, minor) == \
            2 + 2 * len(PS.PREDICTORS)
    bnd = C.lock_boundaries(breaks, [])
    kicks = np.asarray([k for k in truth.kicks if WARMUP_S <= k <= end])
    snares = np.asarray([s for s in truth.snares if WARMUP_S <= s <= end])
    grid = {"beat_s": truth.beat_s, "origin_s": 0.0}
    sc = PS.score_track(cycles, an, bnd, kicks, snares, starts, end, grid, ghost)
    rows = sc["rows"]
    assert set(rows) == set(PS.CANDIDATES) | {PS.ORACLE}
    assert rows[PS.ORACLE]["PL_f_h1"][0] is not None and rows[PS.ORACLE]["PL_f_h1"][0] > 0.3
    for key in ("PL_u_h1", "PL_f_h4", "steady_f", "rotbins_u", "continuous_f", "w8_f", "T3", "lock_share"):
        assert key in rows["1x"], key
    own = sc["per"][PS.ORACLE]["own"]
    assert set(own) == set(PS.NULLS) and own["rot16"]["f"] is not None
    assert sc["per"][PS.ORACLE]["minor"] is not None


@harness
def test_real_output_parity_across_a_period_jump(tmp_path):
    """A2d (128 BPM, then 60 BPM from 30 s): the chip's cycles change period across the step by more than 10% (a snap),
    and the study's parity check passes on its outputs there (plan 4.26, "Cycles in report order")."""
    run, truth, an, streams, s3 = synthetic("A2d", tmp_path)
    masks = PS.chip_masks(run, s3, streams)
    per = np.asarray([p for _, p, _ in masks[PS.FOLD]])
    t = np.asarray([s for s, _, _ in masks[PS.FOLD]])
    after = t[1:] > truth.sections[0]
    assert (np.abs(per[1:] / per[:-1] - 1.0)[after] > 0.1).any(), "no period jump after the step"
    cycles = {p: PS.lock_cycles(masks[p], 0.0 if p == PS.ORACLE else 0.02) for p in PS.PREDICTORS}
    end = min(truth.duration, len(run.f_rows) / PS.FPS) - 0.03
    starts = C.span_window_starts(end)
    breaks = C.label_breaks(truth.kicks)
    assert PS.parity(cycles, an, truth.kicks, truth.snares, breaks, [], starts, end, truth.beat_s / 4) == \
        2 + 2 * len(PS.PREDICTORS)


def test_cycle_order_counts_repeats():
    """A start 32.7 ms before its predecessor (breakbeat-drive's at 8.9 s) and one 20 ms after its own are counted;
    starts 0.3 s apart are not."""
    got = PS.cycle_order([8.0, 8.3, 8.9150, 8.8823, 8.9023, 9.5])
    assert (got["before"], got["within_50ms"]) == (1, 1)
    assert [w["cycle"] for w in got["where"]] == [3, 4] and got["where"][0]["dt_ms"] == pytest.approx(-32.7)
    assert PS.cycle_order([0.0, 0.3, 0.6]) == {"before": 0, "within_50ms": 0, "where": []}
