"""L0 tests of diagnostics_study's pure parts (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.1 D1, 4.2 D2), no harness: the
oracle's frame placement and D2's window split, each with the wrong variants they must catch (plan 3.3)."""

import numpy as np
import pytest

import diagnostics_study as D
from drum_errors_study import match

# --- D1: where the oracle's pulses land -----------------------------------------------------------------------


def ceil_frames(times):
    """The harness before 2026-12-04: the frame holding t."""
    return np.ceil(np.asarray(times, float) * 62.5).astype(int)


def oracle_no_latency(kicks, delay):
    """An oracle builder that forgot the kick -> bass-flux delay."""
    return np.round(np.sort(np.asarray(kicks, float)), 6)


def frames_case():
    """Kicks whose real bass-flux peak, at a constant 37.3 ms latency, lands in frame ceil((k + 0.0373) * 62.5) (the
    frame holding that sample). bassflux_delay measures kick -> peak-frame END, so the median delay sits about half a
    frame above 37.3 ms; the oracle must still put every pulse in the peak's own frame."""
    rng = np.random.default_rng(2)
    kicks = np.sort(rng.uniform(1.0, 30.0, 200))
    true_lat = 0.0373
    peak_frame = np.ceil((kicks + true_lat) * 62.5).astype(int)
    delay = float(np.median(peak_frame / 62.5 - kicks))      # what bassflux_delay reports (frame-end times)
    return kicks, delay, peak_frame


def check_frames(times_fn, frames_fn):
    kicks, delay, peak_frame = frames_case()
    got = frames_fn(times_fn(kicks, delay))
    # Within a frame always; the same frame for all but the kicks within the median delay's error of a frame edge.
    assert np.abs(got - peak_frame).max() <= 1
    assert (got == peak_frame).mean() >= 0.9          # the median's own sampling error moves a few (5% here); ceil ~50%


def test_oracle_frames_hand_cases():
    # round(t * 62.5): 1.000 -> 62.5 -> 63 (half up, as lround); 1.0079 -> 62.99 -> 63; 1.0081 -> 63.01 -> 63;
    # 1.0160 -> 63.5 -> 64; 0.0 -> 0
    assert list(D.oracle_frames(np.array([1.000, 1.0079, 1.0081, 1.016, 0.0]))) == [63, 63, 63, 64, 0]
    assert list(D.oracle_frames(D.oracle_times(np.array([2.0, 1.0]), 0.040))) == [65, 128]  # sorted; (t+40 ms)*62.5


def test_oracle_puts_each_pulse_in_its_peaks_frame():
    check_frames(D.oracle_times, D.oracle_frames)


@pytest.mark.parametrize("times_fn,frames_fn", [(D.oracle_times, ceil_frames), (oracle_no_latency, D.oracle_frames)],
                         ids=["ceil_placement", "no_latency_term"])
def test_oracle_mutants_fail(times_fn, frames_fn):
    with pytest.raises(AssertionError):
        check_frames(times_fn, frames_fn)


def test_no_latency_mutant_moves_every_pulse_by_the_delay():
    kicks, delay, _ = frames_case()
    shift = D.oracle_frames(D.oracle_times(kicks, delay)) - D.oracle_frames(oracle_no_latency(kicks, delay))
    assert np.abs(shift - delay * 62.5).max() <= 1.0


# --- the studies' matcher and the verifier features (drum_errors_study) ---------------------------------------------


def test_match_is_a_maximum_matching():
    """Hits 10.000 and 10.060, detections 9.960 and 10.015, +-50 ms: closest-first takes (10.000, 10.015) and leaves
    two unmatched; both pairs exist (10.000-9.960 and 10.060-10.015), and the matcher finds them."""
    hm, dm = match(np.array([10.0, 10.06]), np.array([9.96, 10.015]), 0.05)
    assert hm.all() and dm.all()


def test_detection_features_come_from_the_frame_that_fired():
    """Three loops after warm-up processing 2, 3 and 2 frames; the second loop's onset fired at its middle frame (dump
    row 3 of 0-based 2..4). The features are that frame's, never a later one's (the old join by time took the first
    frame at or after the loop's time: one the loop hadn't processed)."""
    import drum_errors_study as DE
    W = DE.WARMUP_S
    rows = np.zeros(3, dtype=[("t_ms", float), ("onset", float), ("frames", float)])
    rows["t_ms"] = [(W + 1.0) * 1000, (W + 1.05) * 1000, (W + 1.08) * 1000]
    rows["onset"] = [0.0, 0.7, 0.7]          # one edge, at the second loop
    rows["frames"] = [2, 3, 2]
    fr = np.zeros(7, dtype=[("t", float), ("pulse", float), ("superflux", float)])
    fr["t"] = W + 0.97 + 0.016 * np.arange(7)
    fr["pulse"] = [0, 0, 0, 0.9, 0, 0.5, 0]
    fr["superflux"] = np.arange(7) * 10.0
    assert list(DE.firing_frames(fr, rows)) == [3]
    assert DE.det_features(fr, rows) == [[0.9, 30.0]] and DE.FEATURE_COLS == ["pulse", "superflux"]
    rows["frames"] = [2, 3, 3]
    with pytest.raises(ValueError):          # a dump that doesn't match the rows' frame counts is refused
        DE.firing_frames(fr, rows)


# --- D2: the window split ---------------------------------------------------------------------------------------


def old_split(hits, is_k, is_s, det, good):
    """The split before 2026-12-04: hits and detections matched separately inside each class."""
    hg, dg = D.in_windows(hits, good), D.in_windows(det, good)

    def scores(sel_h, sel_d):
        h, d = hits[sel_h], det[sel_d]
        if not len(h) or not len(d):
            return None
        hm, dm = match(h, d, D.DRUM_TOL_SEC)
        p, r = float(dm.mean()), float(hm.mean())
        return {"drum_f": round(2 * p * r / (p + r), 3) if p + r else 0.0, "precision": round(p, 3),
                "detections": int(len(d)), "matched": int(dm.sum()), "hits": int(len(h))}

    every_h, every_d = np.ones(len(hits), bool), np.ones(len(det), bool)
    return {"all": scores(every_h, every_d), "T3_good": scores(hg, dg), "T3_bad": scores(~hg, ~dg)}


def split_case():
    """Kicks every 0.5 s from 10 s, detected 20 ms late, plus 6 false hits; good windows [10, 14) and [20, 26)."""
    hits = np.arange(10.0, 40.0, 0.5)
    is_k, is_s = np.ones(len(hits), bool), np.zeros(len(hits), bool)
    det = np.sort(np.concatenate([hits + 0.020, [12.25, 15.25, 21.25, 30.25, 33.25, 38.25]]))
    good = [(10.0, 14.0), (20.0, 26.0)]
    return hits, is_k, is_s, det, good


def test_split_puts_each_detection_and_hit_in_one_class():
    sc = D.split_scores(*split_case())
    a, g, b = sc["all"], sc["T3_good"], sc["T3_bad"]
    assert g["detections"] + b["detections"] == a["detections"] == 60 + 6
    assert g["hits"] + b["hits"] == a["hits"] == 60
    assert g["matched"] + b["matched"] == a["matched"] == 60
    # good windows: 8 + 12 kicks, false hits at 12.25 and 21.25
    assert (g["hits"], g["detections"], g["matched"]) == (20, 22, 20)
    assert g["precision"] == pytest.approx(20 / 22, abs=1e-3) and a["precision"] == pytest.approx(60 / 66, abs=1e-3)


def test_split_counts_a_pair_straddling_a_window_edge_as_one_hit():
    """The kick at 13.99 s (good window) detected at 14.01 s (bad side): one hit in the good class."""
    hits = np.array([11.0, 12.0, 13.99, 16.0, 18.0])
    det = hits + 0.020
    sc = D.split_scores(hits, np.ones(5, bool), np.zeros(5, bool), det, [(10.0, 14.0)])
    assert sc["T3_good"]["precision"] == 1.0 and sc["T3_good"]["kick_r"] == 1.0 and sc["T3_good"]["hits"] == 3
    assert sc["T3_bad"]["precision"] == 1.0 and sc["T3_bad"]["kick_r"] == 1.0 and sc["T3_bad"]["detections"] == 2


def test_mutant_old_split_fails_the_edge_case():
    hits = np.array([11.0, 12.0, 13.99, 16.0, 18.0])
    old = old_split(hits, np.ones(5, bool), np.zeros(5, bool), hits + 0.020, [(10.0, 14.0)])
    assert old["T3_good"]["precision"] == 1.0 and old["T3_good"]["drum_f"] < 1.0     # the miss
    assert old["T3_bad"]["precision"] < 1.0                                           # and the false hit


def test_fold_gain_counts_every_complete_epoch():
    """The accent fold reads every complete integer-period epoch of its 792-frame snapshot, not the PLP fold's 12:
    792 // 29 = 27 epochs at 29 frames, so the gain is the 27-term weighted mean of k, near the infinite series'
    e^-0.2 / (1 - e^-0.2) = 4.52, and above the 12-epoch 3.32."""
    w = np.exp(-0.2 * np.arange(27))
    assert D.fold_gain(29) == pytest.approx(float((np.arange(27) * w).sum() / w.sum()), abs=1e-12)
    assert 4.3 < D.fold_gain(29) < 4.52
    assert D.fold_gain(396) == pytest.approx(np.exp(-0.2) / (1 + np.exp(-0.2)))   # two epochs: k = 0 and 1
    assert D.fold_gain(792 // 3) < D.fold_gain(29)


def test_split_keeps_an_empty_sided_class():
    """Hits at 11 and 16, one detection at 11, good window [10, 14): the bad class has the missed hit at 16 and no
    detection. It reports it (kick recall 0, precision undefined) instead of dropping the class, so the classes' counts
    sum to the track's."""
    hits, det = np.array([11.0, 16.0]), np.array([11.0])
    sc = D.split_scores(hits, np.ones(2, bool), np.zeros(2, bool), det, [(10.0, 14.0)])
    g, b, a = sc["T3_good"], sc["T3_bad"], sc["all"]
    assert (b["hits"], b["detections"], b["matched"]) == (1, 0, 0)
    assert b["kick_r"] == 0.0 and b["precision"] is None and b["drum_f"] is None
    assert g["hits"] + b["hits"] == a["hits"] and g["detections"] + b["detections"] == a["detections"]


def test_window_classes_split_overlapping_windows_without_overlap():
    """4 s windows every second: [10, 14) good, [11, 15) bad, [12, 16) undefined, [13, 17) good. Each window's class
    goes to its own slice up to the next start (the last keeps its 4 s), the undefined one to neither; so an event at
    11.5 is bad (the union of good windows called it good) and one at 12.5 is in neither class."""
    wins = [{"t0": 10.0, "T3": 1.0}, {"t0": 11.0, "T3": 0.0}, {"t0": 12.0, "T3": float("nan")}, {"t0": 13.0, "T3": 0.6}]
    good, bad = D.window_classes(wins)
    assert good == [(10.0, 11.0), (13.0, 17.0)] and bad == [(11.0, 12.0)]
    hits = np.array([10.5, 11.5, 12.5, 16.5])
    sc = D.split_scores(hits, np.ones(4, bool), np.zeros(4, bool), hits, good, bad)
    assert sc["T3_good"]["hits"] == 2 and sc["T3_bad"]["hits"] == 1 and sc["all"]["hits"] == 4


def test_split_all_matches_the_old_overall_score():
    """Over the whole track nothing changed: the overall numbers are the old matching's."""
    case = split_case()
    new, old = D.split_scores(*case)["all"], old_split(*case)["all"]
    assert (new["drum_f"], new["precision"], new["matched"]) == (old["drum_f"], old["precision"], old["matched"])


# --- 4g follow-up: which kicks a fold predicts (prediction_detail) ---------------------------------------------

import confidence_study as C  # noqa: E402

LAG = 0.080      # larger than the 50 ms tolerance: a detail that forgot the lag matches nothing
BEAT = 0.5


def beat_cycles(peak_bins, nb=32, t0=10.0, t1=40.0, lag=LAG):
    """Cycles of one beat starting on each kick (harness clock = label clock + lag), each predicting peak_bins."""
    return [(k + lag, BEAT, np.asarray(peak_bins, int), nb) for k in np.arange(t0, t1, BEAT)]


def kicks_case():
    return np.arange(10.0, 40.0, BEAT)


def test_detail_known_answer_extra_peak_halves_precision():
    """One extra predicted kick per beat at the half beat (an off-beat bass note): precision 1/2, recall 1, 2 a
    cycle, both at their cycle positions, only the accent matched."""
    d = D.prediction_detail(beat_cycles([0, 16]), kicks_case(), LAG, 0.0, [12.0, 20.0])
    assert d["precision"] == pytest.approx(0.5) and d["recall"] == pytest.approx(1.0)
    assert d["f"] == pytest.approx(2 / 3)
    assert d["per_cycle"]["mean"] == 2.0 and d["per_cycle"]["share"] == [0.0, 0.0, 1.0, 0.0, 0.0]
    n = len(kicks_case())
    assert d["position"]["predicted"][0] == n and d["position"]["predicted"][8] == n
    assert d["position"]["matched"][0] == n and sum(d["position"]["matched"]) == n
    for w in d["windows"]:
        assert (w["precision"], w["recall"], w["per_cycle"]) == (pytest.approx(0.5), pytest.approx(1.0), 2.0)


def test_detail_known_answer_missing_peak_halves_recall():
    """Kicks on every half beat, one predicted per beat: recall 1/2, precision 1."""
    kicks = np.arange(10.0, 40.0, BEAT / 2)
    d = D.prediction_detail(beat_cycles([0]), kicks, LAG, 0.0, [12.0])
    assert d["precision"] == pytest.approx(1.0) and d["recall"] == pytest.approx(0.5)
    assert d["per_cycle"]["share"] == [0.0, 1.0, 0.0, 0.0, 0.0]


def test_detail_offset_is_removed():
    """Predictions 30 ms late on top of the lag: with T3's offset (0.030) every one matches at +-30 ms."""
    cyc = [(s + 0.030, p, b, nb) for s, p, b, nb in beat_cycles([0])]
    d = D.prediction_detail(cyc, kicks_case(), LAG, 0.030, [12.0], tol=0.010)
    # The span is the cycles' (not moved by the offset, as in t3_windows), so the kick at 10.0 s is outside it and
    # the first prediction is unmatched: 59 of 60.
    assert d["precision"] == pytest.approx(59 / 60) and d["recall"] == pytest.approx(1.0)
    d0 = D.prediction_detail(cyc, kicks_case(), LAG, 0.0, [12.0], tol=0.010)
    assert d0["recall"] == 0.0


def test_detail_matches_t3_windows():
    """The per-window F and the counting are T3's own (t3_windows with the same offset), on a messy case: jittered
    kicks, a missing kick, extra and missing peaks, and a window outside the span."""
    rng = np.random.default_rng(4)
    kicks = np.sort(np.arange(10.0, 40.0, BEAT) + rng.normal(0, 0.02, 60))
    kicks = np.delete(kicks, [7, 30])
    cyc = []
    for i, k in enumerate(np.arange(10.0, 40.0, BEAT)):
        bins = [0] if i % 3 else [0, 16]
        if i % 7 == 0:
            bins = [24]
        cyc.append((k + LAG + 0.004, BEAT, np.asarray(bins), 32))
    starts = [float(x) for x in np.arange(10.0, 37.0, 1.0)] + [60.0]
    d = D.prediction_detail(cyc, kicks, LAG, 0.004, starts)
    pred_h = np.sort(np.concatenate([s + b / nb * p for s, p, b, nb in cyc]))
    span = (cyc[0][0] - LAG, cyc[-1][0] + cyc[-1][1] - LAG)
    t3, _ = C.t3_windows(pred_h - LAG, span, kicks, starts, offset=0.004)
    got = [w["f"] for w in d["windows"]]
    assert np.allclose(got, t3, equal_nan=True)
    assert np.isnan(got[-1])


def detail_without_lag(cyc, kicks, lag, offset, starts, tol=D.DRUM_TOL_SEC):
    """A detail that left the predictions on the harness clock."""
    return D.prediction_detail(cyc, kicks, 0.0, offset, starts, tol)


def detail_per_cycle_peak_one(cyc, kicks, lag, offset, starts, tol=D.DRUM_TOL_SEC):
    """A detail that took one prediction per cycle (the strongest bin) instead of every peak."""
    return D.prediction_detail([(s, p, b[:1], nb) for s, p, b, nb in cyc], kicks, lag, offset, starts, tol)


@pytest.mark.parametrize("fn", [detail_without_lag, detail_per_cycle_peak_one], ids=["no_lag", "one_peak"])
def test_detail_mutants_fail(fn):
    d = fn(beat_cycles([0, 16]), kicks_case(), LAG, 0.0, [12.0])
    with pytest.raises(AssertionError):
        assert d["precision"] == pytest.approx(0.5) and d["recall"] == pytest.approx(1.0)


def test_cycle_predictions_start_at_the_report():
    """A cycle's start is the tracker's report: `back` frames before its frame, as score_windows scores it. (Until
    2026-12-06 this test encoded the pattern dump's start, the dump time minus the row phase there times the period:
    T3's old cycle source, plan 10 item 7.)"""
    pat = np.zeros(32)
    pat[[0, 16]] = 1.0
    (start, period_s, pk, nb), = D.cycle_predictions([C.TrackerCycle(65, 0.625, 31.25, pat)])
    assert period_s == pytest.approx(0.5) and start == pytest.approx((65 - 0.625) / 62.5)
    assert list(pk) == [0, 16] and nb == 32


def test_mean_pattern_takes_the_commonest_length():
    pats = [C.TrackerCycle(0, 0.0, 30.0, np.ones(30)), C.TrackerCycle(31, 0.0, 31.0, np.zeros(31)),
            C.TrackerCycle(62, 0.0, 31.0, np.full(31, 0.5))]
    m = D.mean_pattern(pats)
    assert m["len"] == 31 and m["share"] == pytest.approx(2 / 3, abs=1e-3) and m["mean"] == [0.25] * 31
