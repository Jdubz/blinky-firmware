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


def test_split_all_matches_the_old_overall_score():
    """Over the whole track nothing changed: the overall numbers are the old matching's."""
    case = split_case()
    new, old = D.split_scores(*case)["all"], old_split(*case)["all"]
    assert (new["drum_f"], new["precision"], new["matched"]) == (old["drum_f"], old["precision"], old["matched"])
