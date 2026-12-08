"""L0 for the memory-loss diagnosis (memory_loss_study.py): the fold's rules on an event train (known answers, its
causality, the buffer, the Winsorizing), the forced reading, the chance rotation, the cycle classes, the window masks
and precision/recall; then, with the harness, that its chip loop gives cycle_choice_study's predictions exactly and
that the oracle feed predicts A1's kicks. Expected values derived from the inputs."""

from __future__ import annotations

import os

import numpy as np
import pytest

import cycle_choice_study as CC
import memory_loss_study as M


def train(kicks, n=2000):
    return M.impulse_train(kicks, n)


def test_impulse_train_puts_events_on_their_nearest_frame():
    x = M.impulse_train([10.25, 10.6, 20.0, -3.0], 30)
    assert x[10] == 1.0 and x[11] == 1.0 and x[20] == 1.0 and x.sum() == 3.0


def test_fold_of_a_kick_every_cycle_predicts_bin_0():
    P, s = 32.0, 1000.0
    x = train([s - k * P for k in range(1, 30)])
    pat = M.fold_pattern(x, s, P)
    assert len(pat) == 32
    assert np.flatnonzero(M.fold_mask(pat)).tolist() == [0]
    assert pat[0] == pytest.approx(1.0) and np.allclose(pat[1:], 0.0)


def test_fold_of_a_kick_every_fourth_cycle_still_peaks_at_bin_0():
    """Kicks every 4 periods: epochs 3, 7, 11 hold one (12 epochs fit 792 frames at P 32). Winsorized: epoch 0 (the
    first minimum) and epoch 3 (the first maximum) are dropped in bin 0, leaving 7 and 11; every other bin is 0, so it
    is blended to half the fold's mean, below bin 0."""
    P, s = 32.0, 1000.0
    x = train([s - 4 * k * P for k in range(1, 8)])
    pat = M.fold_pattern(x, s, P)
    assert np.flatnonzero(M.fold_mask(pat)).tolist() == [0]
    w = np.exp(-M.FOLD_DECAY * np.arange(12))
    keep = np.ones(12, bool)
    keep[[0, 3]] = False
    m = (w[7] + w[11]) / w[keep].sum()
    raw0 = m * m + (m / 32) * (1 - m)          # rel = 1 / (1 + cv^2) = m for 0/1 values
    raw_other = (m / 32) * 0.5
    assert raw0 > raw_other


def test_fold_is_causal():
    """Events on frames after the cycle's start change nothing (the epochs end at the start; the newest sample is
    s - P / nb, so interpolation reads frame floor(s) at most)."""
    P, s = 30.5, 900.3
    base = [s - k * P - 7 for k in range(1, 20)]
    a = M.fold_pattern(train(base), s, P)
    b = M.fold_pattern(train(base + [s + 0.7, s + 3, s + P - 1]), s, P)     # frames 901, 903, 930
    assert np.array_equal(a, b)
    # the must-fail case: a fold whose epochs end three periods later sees a kick repeated after s (a single spike
    # would be Winsorized away)
    fut = [s + 3 + k * P for k in range(3)]
    c = M.fold_pattern(train(base + fut), s + 3 * P, P)
    d = M.fold_pattern(train(base), s + 3 * P, P)
    assert not np.array_equal(c, d)


def test_fold_needs_two_epochs_and_stays_in_the_buffer():
    assert len(M.fold_pattern(train([8.0]), 40.0, 32.0)) == 0          # one epoch fits
    # start 1000, P 100: epochs start at 900 ... 300 (7); one at 200 is outside the 792-frame buffer
    pat = M.fold_pattern(train([200.0 + 10]), 1000.0, 100.0)
    assert len(pat) == 100 and not pat.any() and not M.fold_mask(pat).any()
    pat2 = M.fold_pattern(train([300.0 + 10]), 1000.0, 100.0)          # inside: a peak (Winsorizing drops it ...)
    assert not pat2.any()                                               # ... as the first maximum of 7 epochs
    pat3 = M.fold_pattern(train([300.0 + 10, 400.0 + 10]), 1000.0, 100.0)
    assert np.flatnonzero(M.fold_mask(pat3)).tolist() == [10]           # two epochs: one survives the Winsorizing


def test_fold_drops_one_outlier_epoch():
    """A single spike in the newest epoch is the bin's first maximum from 4 epochs on: dropped, the fold is flat."""
    P, s = 32.0, 1000.0
    pat = M.fold_pattern(train([s - P + 3]), s, P)
    assert not pat.any()


def test_forced_read():
    a, b = np.zeros(8), np.full(8, 5.0)
    a[3], b[3] = 1.0, 4.0                       # p = 1.5 / 6 = 0.25: under the 0.4 reading
    assert not CC.R.read(a, b).any()
    assert np.flatnonzero(M.forced_read(a, b)).tolist() == [3]
    a2, b2 = np.zeros(8), np.full(8, 5.0)
    a2[5], b2[5] = 5.0, 0.0
    assert np.array_equal(M.forced_read(a2, b2), CC.R.read(a2, b2))   # today's reading where it predicts
    assert not M.forced_read(np.zeros(8), np.zeros(8)).any()         # nothing learned: nothing


def wrap(start, period, nb, bins, fold_bins=(), fold_nb=None):
    w = CC.Wrap(start=start, period=period, nb=nb)
    m = np.zeros(nb, bool)
    m[list(bins)] = True
    w.preds = {"1x": {h: m for h in CC.HORIZONS}}
    fnb = fold_nb or nb
    fm = np.zeros(fnb, bool)
    fm[list(fold_bins)] = True
    w.preds["fold"] = {h: fm for h in CC.HORIZONS}
    w.nbs["fold"] = fnb
    return w


def test_rotation_keeps_the_count_and_covers_every_phase():
    ws = [wrap(i * 0.5, 0.5, 16, [0, 4]) for i in range(400)]
    r = M.rotated(ws, "1x", np.random.default_rng(1))
    orig = ws[0].preds["1x"][1]
    ks = []
    for w in r:
        m = w.preds["1x"][1]
        k = [k for k in range(16) if np.array_equal(np.roll(orig, k), m)]
        assert len(k) == 1
        ks.append(k[0])
    assert set(ks) == set(range(16))
    assert r[0].start == ws[0].start and r[0].period == ws[0].period


@pytest.mark.parametrize("cyc,cls", [(31.25, 1.0), (62.5, 2.0), (1.03 * 31.25, 1.0), (1.06 * 31.25, None),
                                     (46.875, 1.5), (125.0, 4.0), (15.625, 0.5), (2.5 * 31.25, None)])
def test_ratio_class(cyc, cls):
    assert M.ratio_class(cyc, 31.25) == cls


def test_window_masks_and_prec_rec():
    beat_f = 31.25
    ws = [wrap(10.0 + i * 0.5, 0.5, 16, [0] if i < 8 else []) for i in range(16)]      # predicts 10.0 .. 13.5
    ws[12].period = 0.53                                                               # 1.06 beats: unmetrical
    starts = [10.0, 14.0]
    m = M.window_masks(ws, starts, 0.0, beat_f)
    assert m["predicts"].tolist() == [True, False]
    assert m["metrical"].tolist() == [True, False] and m["unmetrical"].tolist() == [False, True]
    hits = np.array([10.02, 10.5, 30.0])
    pr = M.prec_rec(ws, "1x", hits, 0.0)
    assert pr["P"] == pytest.approx(2 / 8) and pr["R"] == pytest.approx(1.0)    # 30.0 is outside the span
    assert pr["per_cycle"] == pytest.approx(0.5)


def test_t3_h1_shares_windows():
    ws = [wrap(10.0 + i * 0.5, 0.5, 16, [0], fold_bins=[0]) for i in range(20)]
    hits = np.arange(10.0, 20.0, 0.5)
    t = M.t3_h1(ws, ("1x", "fold"), hits, [10.0, 14.0, 30.0], 0.0)
    assert np.isnan(t["1x"][2]) and np.isnan(t["fold"][2])
    assert t["1x"][0] == pytest.approx(1.0) and t["fold"][0] == pytest.approx(1.0)


# --- with the harness ------------------------------------------------------------------------------------------------

EXE = os.environ.get("TRACKER_HARNESS")
harness = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


@harness
@pytest.mark.parametrize("name", ["A1", "A12"])
def test_chip_loop_is_cycle_choice_studys(name, tmp_path):
    import cycle_choice_xref as CX
    import pattern_sequence_xref as PX
    import rhythm_xref as X
    import synth as S
    pcm, truth = S.scenario(name)
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    ccd, psd = tmp_path / "cc.csv", tmp_path / "ps.csv"
    run = X.load(X.harness(EXE, p, tmp_path / "o", [f"--cc-dump={ccd}", f"--ps-dump={psd}"]))
    beat_f = truth.beat_s * CC.FPS
    want, _ = CC.chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    got, n = M.chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    assert len(got) == len(want) > 20
    assert n["calls"] == n.get("inactive", 0) + n.get("off_period", 0) + n["compared"]
    assert n["compared"] == len(got)
    for g, w in zip(got, want):
        assert g.start == w.start and g.period == w.period
        for pr in ("1x", "chosen", "table_chosen", "fold"):
            for h in CC.HORIZONS:
                assert np.array_equal(g.preds[pr][h], w.preds[pr][h])
        if g.preds["1x"][1].any():
            assert np.array_equal(g.preds["1x_forced"][1], g.preds["1x"][1])


@harness
def test_oracle_feed_predicts_a1(tmp_path):
    """A1's truth (a kick every beat) at the chip's own cycles: S3's 1x, the choice, the table and the fold's rules each
    predict the kicks (A1's 1x scores T3 1.0 on the chip's own events, cycle_choice_study's synthetic row)."""
    import rhythm_xref as X
    import synth as S
    from pattern_sequence_study import window_starts
    from run_tracker_eval import WARMUP_S
    pcm, truth = S.scenario("A1")
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    run = X.load(X.harness(EXE, p, tmp_path / "o"))
    fr = [k * CC.FPS for k in truth.kicks]
    x = M.impulse_train(fr, len(run.f_rows) + 4)
    ws, counts = M.stream_wraps(run, fr, truth.beat_s * CC.FPS, x)
    assert len(ws) > 50 and counts["learned"] > 50
    kicks = np.asarray([k for k in truth.kicks if k >= WARMUP_S])
    t = M.t3_h1(ws, ("1x", "chosen", "table", "sfold"), kicks, window_starts(len(run.f_rows) / CC.FPS), 0.0)
    for pr, v in t.items():
        # the table founds its first pattern on the second sighting and predicts nothing before: 0.81 on the first run
        assert M.mmean(v) >= (0.75 if pr == "table" else 0.9), (pr, M.mmean(v))


@harness
def test_the_gated_event_stream_is_the_chips_memory(tmp_path):
    """The chip's own kick events with its kick-evidence decisions, through stream_wraps, give the chip's S3 and choice
    at every compared cycle (A12: a moving bass line, where the gate drops events)."""
    import cycle_choice_xref as CX
    import pattern_sequence_xref as PX
    import rhythm_xref as X
    import synth as S
    pcm, truth = S.scenario("A12")
    p = tmp_path / "in.pcm"
    pcm.tofile(p)
    ccd, psd = tmp_path / "cc.csv", tmp_path / "ps.csv"
    run = X.load(X.harness(EXE, p, tmp_path / "o", [f"--cc-dump={ccd}", f"--ps-dump={psd}"]))
    beat_f = truth.beat_s * CC.FPS
    chip, _ = M.chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)].astype(float)
    x = M.impulse_train(ev, len(run.f_rows) + 4)
    gated, _ = M.stream_wraps(run, list(ev), beat_f, x, run.decisions)
    assert len(gated) == len(chip) > 20
    same_ch = 0
    for g, c in zip(gated, chip):
        assert g.start == c.start
        assert np.array_equal(g.preds["1x"][1], c.preds["1x"][1])
        assert np.array_equal(g.preds["fold"][1], c.preds["fold"][1])
        same_ch += np.array_equal(g.preds["chosen"][1], c.preds["chosen"][1])
    assert same_ch >= 0.99 * len(chip)
    ungated, _ = M.stream_wraps(run, list(ev), beat_f, x, None)
    assert any(not np.array_equal(g.preds["1x"][1], u.preds["1x"][1]) for g, u in zip(gated, ungated))


def test_true_positives():
    ev = np.array([1.00, 1.30, 2.02, 2.04, 5.0])
    kicks = np.array([0.98, 2.0, 3.0])
    tp = M.true_positives(ev, kicks, 0.02)       # ev - lag: 0.98, 1.28, 2.00, 2.02, 4.98
    assert tp.tolist() == [1.00, 2.02]


def test_h1_times_is_cycle_choice_studys_placement():
    ws = [wrap(10.0 + i * 0.53, 0.53, 16, [0, 5], fold_bins=[3], fold_nb=33) for i in range(12)]
    for pr in ("1x", "fold"):
        a, sa = M.h1_times(ws, pr)
        b, sb = CC.predicted_times(ws, pr, 1)
        assert np.array_equal(a, b) and sa == sb
