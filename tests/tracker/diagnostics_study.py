#!/usr/bin/env python3
"""Coupled-rhythm plan phase 1b diagnostics, on the owner's complete reviews (docs/COUPLED_RHYTHM_PLAN_2026_12.md):

  --mode offset   D3  where the constant T3 offset comes from: the offset search's answer at the tracker's cycles
                      (T3 itself is scored at the known lag since 2026-12-05; the search is its cross-check,
                      confidence_study.offset_check, and D3 explains what it finds) (each start
                      where the internal phase crossed 0, on the frame clock: confidence_study.tracker_cycles;
                      until 2026-12-06 rebuilt from the rows' output and internal phases at the pattern dump's
                      wraps); the delay from each human kick to the bass-flux peak the accent is folded from;
                      the onset detector's latency, which the scorer removes. The harness and the labels share
                      the audio clock, so if the accent sits on the bass-flux peak:
                      offset ~= bass-flux delay - detection latency.
  --mode oracle   D1  input or decisions? The tracker re-run with its rhythm sources replaced by pulses at the
                      human kicks (placed at each track's own kick -> bass-flux delay, so latency is unchanged):
                      O1 source 0, O2 all three sources, O3 kicks and snares into all three. T1-T3 per variant.
  --mode bias     D2  the pattern bias on vs off: drum F, kick and snare recall, precision per track, and
                      the same inside windows where the bias-on run's T3 >= 0.5 and < 0.5.
  --mode fractional   D3 follow-up on synthetic four-on-the-floor tempos: the accent residual against the shift the
                      integer-period fold predicts, with the fractional fold (4g) and the old one.
  --mode fold     4g's before/after on the reviews: T1-T3, the accent residual and drum F with the accent and
                      pattern folded at the fractional vs the integer period.

    python tests/tracker/diagnostics_study.py --mode offset --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
from drum_errors_study import drum_hits, edges, match, reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels  # noqa: E402

PEAK_SEARCH_S = 0.100


def bassflux_delay(frames: np.ndarray, kicks_h: np.ndarray) -> float:
    """Median delay (s) from each kick (harness clock) to the bass-flux maximum within PEAK_SEARCH_S after it."""
    ft = frames["t"].astype(float)
    bf = frames["bassflux"].astype(float)
    d = []
    for k in kicks_h:
        m = (ft >= k) & (ft <= k + PEAK_SEARCH_S)
        if m.sum() >= 2:
            d.append(float(ft[m][np.argmax(bf[m])] - k))
    return float(np.median(d)) if d else float("nan")


def oracle_times(kicks_h: np.ndarray, delay: float) -> np.ndarray:
    """Pulse times for --rhythm-oracle: each kick moved to where its bass-flux peak lands, to the microsecond (the
    file's precision, so oracle_frames of these is what the harness reads)."""
    return np.round(np.sort(np.asarray(kicks_h, float) + delay), 6)


def oracle_frames(times: np.ndarray) -> np.ndarray:
    """The spectral frame (frame-end sample / 256) the harness puts each --rhythm-oracle pulse in: the nearest frame
    end, round(t * 62.5), half up as the harness's lround. `delay` (bassflux_delay) is measured to frame-end times, so
    for a kick at k this is round((k + delay) * 62.5), the frame its real bass-flux peak lands in. (Until 2026-12-04
    the harness took the frame holding t, ceil(t * 62.5): with the median delay that put about half the pulses one
    frame late.)"""
    return np.floor(np.asarray(times, float) * 62.5 + 0.5).astype(int)


def load(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path, extra: list[str], tag: str):
    """One harness run: (rows, the tracker's cycles (confidence_study.tracker_cycles), the frame dump)."""
    pcm = tmpd / f"{stem}.pcm"
    if not pcm.exists():
        decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    st = tmpd / f"{stem}_{tag}_sig.csv"
    ff = tmpd / f"{stem}_{tag}_frames.csv"
    rows = run_harness(exe, pcm, tmpd / f"{stem}_{tag}.csv", fps, 0.25, 1,
                       [f"--signals-trace={st}", f"--frame-features={ff}", *extra])
    cycles = C.tracker_cycles(st)
    st.unlink()
    return rows, cycles, np.genfromtxt(ff, delimiter=",", names=True)


def labels_for(stem: str):
    return load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")


def aligned(rows, labels, what: str):
    """The run's picked onsets moved onto the label clock by the known onset lag (harness_lag.ONSET_S; the search is
    the cross-check only): (end, detections, lag, kicks, snares, the LagCheck)."""
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    det, strength = edges(rows)
    chk = C.detection_lag(det, labels, end, HL.ONSET_S, what)
    lag = chk.lag_s
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    return end, det - lag, lag, kicks, snares, chk


def summary(wins: list[dict]) -> dict:
    out = {}
    for k in ("T1", "T2", "T3", "T4_precision", "T4_kick_recall"):
        v = np.array([w[k] for w in wins], float)
        out[k] = round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None
    return out


def search_offset(chk) -> float:
    """The offset search's answer (s) from score_windows' T3 offset check: D3's measured offset (T3 is scored at the
    known lag; the search is its cross-check). nan when the search had nothing to search."""
    return float("nan") if chk.search_s is None else chk.search_s


def mode_offset(stem, exe, fps, ffmpeg, tmpd) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    labels = labels_for(stem)
    rows, cycles, frames = load(stem, exe, fps, ffmpeg, tmpd, [], "base")
    end, det, lag, kicks, snares, chk = aligned(rows, labels, f"{stem} onsets")
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    # The tracker's cycles start where its internal phase crossed 0, on the frame clock: the rows' phase (output or
    # internal) no longer enters T3, so the output/internal split this mode reported until 2026-12-06 is gone (it
    # found them equal on every track; test_rhythm_harness checks the cycles against both on A1).
    _, t3chk, _ = C.score_windows(rows, cycles, kicks, snares, det, lag, g["beat_s"], end, f"{stem} T3")
    off = search_offset(t3chk)
    # The harness and the labels share the audio clock; `lag` is the onset detector's latency, which the scorer
    # removes from the predictions. So T3's offset = (predicted kick - kick) - lag, and if the accent sits on
    # the bass-flux peak, offset = delay - lag.
    delay = bassflux_delay(frames, kicks)
    return {"track": stem, **chk.as_dict(), "bassflux_delay_ms": round(delay * 1000, 1),
            "offset_ms": round(off * 1000, 1),
            "phase_after_kick_ms": round((off + lag) * 1000, 1), "expected_ms": round((delay - lag) * 1000, 1),
            "residual_ms": round((off - (delay - lag)) * 1000, 1)}


def mode_oracle(stem, exe, fps, ffmpeg, tmpd) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    labels = labels_for(stem)
    rows, cycles, frames = load(stem, exe, fps, ffmpeg, tmpd, [], "base")
    end, det, lag, kicks, snares, chk = aligned(rows, labels, f"{stem} onsets")
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    delay = bassflux_delay(frames, kicks)  # audio clock: labels and harness share it
    out = {"track": stem, "delay_ms": round(delay * 1000, 1), **chk.as_dict()}
    wins, _, _ = C.score_windows(rows, cycles, kicks, snares, det, lag, g["beat_s"], end)
    out["real"] = summary(wins)
    all_k = np.asarray(labels.kicks, float)
    all_ks = np.sort(np.concatenate([all_k, np.asarray(labels.snares, float)]))
    for name, times, srcs in (("O1", all_k, "0"), ("O2", all_k, "012"), ("O3", all_ks, "012")):
        of = tmpd / f"{stem}_{name}.txt"
        np.savetxt(of, oracle_times(times, delay), fmt="%.6f")
        r, cyc, _ = load(stem, exe, fps, ffmpeg, tmpd, [f"--rhythm-oracle={of}", f"--rhythm-oracle-sources={srcs}"], name)
        w, _, _ = C.score_windows(r, cyc, kicks, snares, det, lag, g["beat_s"], end)  # the real run's detections
        out[name] = summary(w)
    return out


def mode_bias(stem, exe, fps, ffmpeg, tmpd) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    labels = labels_for(stem)
    rows_on, cycles_on, _ = load(stem, exe, fps, ffmpeg, tmpd, [], "on")
    end, det_on, lag, kicks, snares, chk = aligned(rows_on, labels, f"{stem} onsets")
    rows_off, _, _ = load(stem, exe, fps, ffmpeg, tmpd, ["--onset-pattern-bias=0"], "off")
    det_off, _ = edges(rows_off)
    det_off = det_off - lag  # same clock alignment as the bias-on run
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    wins, _, _ = C.score_windows(rows_on, cycles_on, kicks, snares, det_on, lag, g["beat_s"], end)
    good, bad = window_classes(wins)
    hits, hcls = drum_hits(kicks, snares)
    is_k = np.array(["kick" in c for c in hcls])
    is_s = np.array(["snare" in c for c in hcls])

    out = {"track": stem, "good_window_share": round(sum(w["T3"] >= 0.5 for w in wins) / max(1, len(wins)), 3),
           **chk.as_dict()}
    for name, det in (("on", det_on), ("off", det_off)):
        out[name] = split_scores(hits, is_k, is_s, det, good, bad)
    return out


def window_classes(wins: list[dict]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(T3-good intervals, T3-bad intervals) that don't overlap: the windows are WIN_S long every HOP_S, so each
    window's class is given to its own slice, from its start to the next window's start (at most WIN_S; the last
    window keeps its whole span). Windows with T3 undefined (nan) are in neither class, and neither is time no window
    scored. (Until 2026-12-08 the union of the overlapping good windows was "good" and everything else "bad", so a bad
    window's events under a good neighbour counted as good, and unscored time as bad.)"""
    t0 = [w["t0"] for w in wins]
    good, bad = [], []
    for i, w in enumerate(wins):
        a = t0[i]
        b = min(t0[i + 1], a + C.WIN_S) if i + 1 < len(wins) else a + C.WIN_S
        if w["T3"] >= 0.5:
            good.append((a, b))
        elif w["T3"] < 0.5:
            bad.append((a, b))
    return good, bad


def in_windows(x: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
    """Per time, whether any [a, b) window holds it."""
    return np.array([any(a <= v < b for a, b in windows) for v in np.asarray(x, float)], bool)


def split_scores(hits: np.ndarray, is_k: np.ndarray, is_s: np.ndarray, det: np.ndarray,
                 good: list[tuple[float, float]], bad: list[tuple[float, float]] | None = None) -> dict:
    """D2's scores of the detections against the human hits, over the track ("all") and split by T3 window class
    ("T3_good": inside a good interval, "T3_bad": inside a bad one; window_classes; bad None: everything outside the
    good intervals). The detections are matched to the hits once, over the whole track (one-to-one, maximum matching,
    +-DRUM_TOL_SEC); each pair then counts in the class of its human hit's time, each unmatched hit or detection in its
    own. So every detection and every hit is in at most one class (exactly one when bad is None), and a pair
    straddling a window edge is one hit, not a miss in one class and a false hit in the other (the flaw matching within
    each class had until 2026-12-04; the scorer's T3 rule, confidence_study.score_windows). A class's counts are always
    reported; only a metric whose own denominator is empty is None (hits but no detections: recall 0, precision
    None)."""
    det = np.sort(np.asarray(det, float))
    hm, dm = np.zeros(len(hits), bool), np.zeros(len(det), bool)
    det_t = det.copy()                  # each detection's class time: its hit's if matched
    for i, j in C.pair_index(hits, det, DRUM_TOL_SEC):
        hm[i], dm[j], det_t[j] = True, True, hits[i]
    hg, dg = in_windows(hits, good), in_windows(det_t, good)
    hb, db = (~hg, ~dg) if bad is None else (in_windows(hits, bad), in_windows(det_t, bad))

    def scores(sel_h, sel_d):
        p = float(dm[sel_d].mean()) if sel_d.any() else None
        r = float(hm[sel_h].mean()) if sel_h.any() else None
        k, s_ = sel_h & is_k, sel_h & is_s
        f_ = None if p is None or r is None else round(2 * p * r / (p + r), 3) if p + r else 0.0
        return {"drum_f": f_, "precision": None if p is None else round(p, 3),
                "kick_r": round(float(hm[k].mean()), 3) if k.any() else None,
                "snare_r": round(float(hm[s_].mean()), 3) if s_.any() else None,
                "detections": int(sel_d.sum()), "matched": int(dm[sel_d].sum()), "hits": int(sel_h.sum())}

    every_h, every_d = np.ones(len(hits), bool), np.ones(len(det), bool)
    return {"all": scores(every_h, every_d), "T3_good": scores(hg, dg), "T3_bad": scores(hb, db)}


FRACTIONAL_BPMS = [120.0, 122.0, 123.0, 125.0, 126.7, 128.0, 131.3, 135.0]
OSS_FRAMES = 792    # AudioTracker::OSS_BUFFER_SIZE: the accent fold's snapshot, full on every decision after 20 s
PLP_DECAY = 0.2     # AudioTracker::plpDecayRate's default: the accent fold's recency decay per epoch


def fold_gain(period: int, n: int = OSS_FRAMES, decay: float = PLP_DECAY) -> float:
    """sum_k k w_k / sum_k w_k over the accent fold's epochs at the integer period: every complete epoch in the n-frame
    snapshot (AudioTracker's accent fold has no epoch cap; the 12-epoch cap, MAX_EPOCHS, is the PLP fold's). Frames of
    accent shift per frame of (fractional - integer) period."""
    ep = (n - period) // period + 1
    w = np.exp(-decay * np.arange(ep))
    return float((np.arange(ep) * w).sum() / w.sum())


def mode_fractional(exe: str, fps: float, tmpd: Path, extra: tuple = ()) -> list[dict]:
    """D3 follow-up on synthetic four-on-the-floor: does the accent's residual follow the gap between the
    fractional period and the integer period the accent fold uses (shift ~ sum_k k w_k / sum w_k * delta)?"""
    import synth as SY
    out = []
    for bpm in FRACTIONAL_BPMS:
        pcm_arr, truth = SY.scenario(f"steady:{bpm}")
        pcm = tmpd / f"steady_{bpm}.pcm"
        pcm_arr.tofile(pcm)
        at, st, ff = tmpd / f"s{bpm}_acf.csv", tmpd / f"s{bpm}_sig.csv", tmpd / f"s{bpm}_frames.csv"
        rows = run_harness(exe, pcm, tmpd / f"s{bpm}.csv", fps, 0.25, 1,
                           [f"--acf-trace={at}", f"--signals-trace={st}", f"--frame-features={ff}", *extra])
        acf = np.atleast_1d(np.genfromtxt(at, delimiter=",", names=True))
        frames = np.genfromtxt(ff, delimiter=",", names=True)
        k = np.asarray(truth.kicks)
        det, _ = edges(rows)
        near = [d - k[np.argmin(abs(k - d))] for d in det]
        near = [x for x in near if abs(x) < 0.1]
        lag = float(np.median(near)) if near else 0.0
        end = float(rows["t_ms"][-1] / 1000.0)
        _, t3chk, _ = C.score_windows(rows, C.tracker_cycles(st), k, np.zeros(0), det - lag, lag, truth.beat_s, end,
                                      f"{bpm} BPM T3")
        off = search_offset(t3chk)
        delay = bassflux_delay(frames, k)
        late = acf[(acf["new_valid"] == 1) & (acf["apply_frame"] / 62.5 > 20.0)]
        dlt = float(np.median(late["new_period_f"] - late["new_period"])) if len(late) else float("nan")
        # each decision's shift from its own period's epoch count (~4.4 frames of shift per frame of delta at 128 BPM)
        shifts = [fold_gain(int(P_)) * (pf - P_) for P_, pf in zip(late["new_period"], late["new_period_f"])]
        shift = float(np.median(shifts)) if shifts else float("nan")
        out.append({"bpm": bpm, "period_f": round(float(np.median(late["new_period_f"])), 3) if len(late) else None,
                    "delta_frames": round(dlt, 3), "predicted_shift_ms": round(-shift / 62.5 * 1000, 1),
                    "residual_ms": round((off - (delay - lag)) * 1000, 1)})
    return out


POS_BINS = 16              # cycle-position histogram of the predicted kicks (fractions of the cycle, accent at 0)


def cycle_predictions(cycles: list[C.TrackerCycle]) -> list[tuple[float, float, np.ndarray, int]]:
    """Per tracker cycle, as score_windows scores them (harness clock): (start s, period s, predicted kick bins, bins).
    The start and period are the tracker's report's (confidence_study.cycle_predictions places T3's predictions at
    them); the predictions are the peaks of the pattern held at the start."""
    placed = C.cycle_predictions(cycles)
    return [(s, p, C.peaks(c.pattern), len(c.pattern)) for (s, p, _), c in zip(placed, cycles)]


def prediction_detail(cyc: list, kicks: np.ndarray, lag: float, offset: float, starts: list[float],
                      tol: float = DRUM_TOL_SEC) -> dict:
    """T3's matching taken apart (confidence_study.t3_windows: predictions on the label clock, minus T3's offset,
    matched one-to-one to the human kicks inside the cycles' span, closest first, +-tol). Returns:
      precision, recall, f       over the whole span (f = 2m / (predictions + kicks), T3's pooled F)
      per_cycle                  predicted kicks per cycle: mean and the share of cycles with 0, 1, 2, 3, 4+
      position                   per cycle-position bin (POS_BINS, accent at 0): predictions, matched ones
      windows                    per window start (T3's windows; nan outside the span): precision, recall, F,
                                 predictions per cycle (the cycles starting in it), each pair in its kick's window
                                 and each unmatched prediction or kick in its own, as t3_windows counts them."""
    if not cyc:
        return {"precision": float("nan"), "recall": float("nan"), "f": float("nan"), "per_cycle": {},
                "position": {}, "windows": []}
    times, pos, cidx = [], [], []
    for i, (start, period_s, pk, nb) in enumerate(cyc):
        for b in pk:
            times.append(start + b / max(1, nb) * period_s - lag - offset)
            pos.append(b / max(1, nb))
            cidx.append(i)
    order = np.argsort(times, kind="mergesort")
    pred, pos = np.asarray(times, float)[order], np.asarray(pos, float)[order]
    span = (cyc[0][0] - lag, cyc[-1][0] + cyc[-1][1] - lag)
    act = np.asarray(kicks, float)
    act = act[(act >= span[0]) & (act < span[1])]
    pi = C.pair_index(act, pred, tol)
    pm = np.zeros(len(pred), bool)
    am = np.zeros(len(act), bool)
    for a, p in pi:
        am[a], pm[p] = True, True
    m = len(pi)
    counts = np.array([len(c[2]) for c in cyc])
    pb = np.minimum((pos * POS_BINS).astype(int), POS_BINS - 1)
    cstart = np.array([c[0] - lag for c in cyc])
    wins = []
    for w0 in starts:
        w1 = w0 + C.WIN_S
        if not (w0 >= span[0] and w1 <= span[1]):
            wins.append({"t0": w0, "precision": float("nan"), "recall": float("nan"), "f": float("nan"),
                         "per_cycle": float("nan")})
            continue
        mw = int(((act >= w0) & (act < w1) & am).sum())
        up = int(((pred >= w0) & (pred < w1) & ~pm).sum())
        ua = int(((act >= w0) & (act < w1) & ~am).sum())
        cw = (cstart >= w0) & (cstart < w1)
        wins.append({"t0": w0, "precision": mw / (mw + up) if mw + up else float("nan"),
                     "recall": mw / (mw + ua) if mw + ua else float("nan"),
                     "f": 2 * mw / (2 * mw + up + ua) if mw + up + ua else float("nan"),
                     "per_cycle": float(counts[cw].mean()) if cw.any() else float("nan")})
    n_all = len(pred) + len(act)
    return {"precision": m / len(pred) if len(pred) else float("nan"),
            "recall": m / len(act) if len(act) else float("nan"),
            "f": 2 * m / n_all if n_all else float("nan"),
            "per_cycle": {"mean": float(counts.mean()),
                          "share": [float((counts == k).mean()) for k in range(4)] + [float((counts >= 4).mean())]},
            "position": {"predicted": np.bincount(pb, minlength=POS_BINS).tolist(),
                         "matched": np.bincount(pb[pm], minlength=POS_BINS).tolist()},
            "windows": wins}


def mean_pattern(cycles: list[C.TrackerCycle]) -> dict:
    """The mean accent-aligned pattern over the cycles of the commonest length (the pattern each held at its start),
    and that length and share."""
    lens = np.array([len(c.pattern) for c in cycles])
    if not len(lens):
        return {"len": 0, "share": 0.0, "mean": []}
    n = int(np.bincount(lens).argmax())
    sel = [c.pattern for c in cycles if len(c.pattern) == n]
    return {"len": n, "share": round(len(sel) / len(cycles), 3), "mean": np.round(np.mean(sel, axis=0), 3).tolist()}


def mode_fold(stem, exe, fps, ffmpeg, tmpd) -> dict:
    """Plan 4g's L7: the accent and pattern folded at the fractional period (now) vs the integer period
    (--plp-fold-integer=1), on one track: T1-T3, the D3 residual, and drum F of the picked onsets."""
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    labels = labels_for(stem)
    out = {"track": stem}
    for name, extra in (("fractional", []), ("integer", ["--plp-fold-integer=1"])):
        rows, cycles, frames = load(stem, exe, fps, ffmpeg, tmpd, extra, name)
        end, det, lag, kicks, snares, chk = aligned(rows, labels, f"{stem} onsets ({name})")
        g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
        wins, t3chk, _ = C.score_windows(rows, cycles, kicks, snares, det, lag, g["beat_s"], end, f"{stem} T3 ({name})")
        off = search_offset(t3chk)   # D3's offset: the search's, a cross-check of T3 (scored at the known lag)
        delay = bassflux_delay(frames, kicks)
        hits, _ = drum_hits(kicks, snares)
        if not len(det) or not len(hits):
            raise SystemExit(f"{stem} ({name}): {len(det)} detections, {len(hits)} hits: a broken run, not drum F 0")
        hm, dm = match(hits, det, DRUM_TOL_SEC)
        p, r = float(dm.mean()), float(hm.mean())
        # Which kicks each fold predicts (plan §9, 4g follow-up): T3's matching taken apart, per window and per
        # cycle position, and the multiple of the human beat the tracker held in each window.
        t = rows["t_ms"] / 1000.0
        starts = C.window_starts(t - lag, end - lag)
        cyc = cycle_predictions(cycles)
        det_ = prediction_detail(cyc, kicks, lag, C.T3_OFFSET_S, starts)   # T3's own matching, at T3's offset
        beat_f = g["beat_s"] * C.FPS_SPECTRAL
        for w, wt in zip(det_["windows"], wins):
            rm = (t - lag >= w["t0"]) & (t - lag < w["t0"] + C.WIN_S)
            w["multiple"] = round(float(np.median(rows["period_f"][rm])) / beat_f, 3) if rm.any() else float("nan")
            w["T3"], w["T2"] = wt["T3"], wt["T2"]
        out[name] = {**summary(wins),
                     "residual_ms": round((off - (delay - lag)) * 1000, 1),
                     "drum_f": round(2 * p * r / (p + r), 3) if p + r else 0.0,
                     "T3_offset_search_ms": round(off * 1000, 1), "T3_precision": round(det_["precision"], 3),
                     "T3_recall": round(det_["recall"], 3), "T3_pooled_f": round(det_["f"], 3),
                     "pred_per_cycle": round(det_["per_cycle"]["mean"], 3),
                     "pred_per_cycle_share": [round(x, 3) for x in det_["per_cycle"]["share"]],
                     "position": det_["position"], "windows": det_["windows"], "mean_pattern": mean_pattern(cycles),
                     "cycles": [(round(c[0], 3), round(c[1] * C.FPS_SPECTRAL, 2), c[3], c[2].tolist()) for c in cyc],
                     **chk.as_dict()}
    return out


def f(v):
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def report(mode: str, rows: list[dict]) -> str:
    if mode == "offset":
        lines = ["## D3: where the T3 offset comes from", "",
                 "| track | detection lag ms (known) | the search's lag ms | kick -> bass-flux peak ms | expected ms | "
                 "T3 offset search (cross-check) | residual ms | phase 0 after the kick ms |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            amb = " (ambiguous)" if r["lag_search_ambiguous"] else ""
            lines.append(f"| {r['track']} | {r['lag_ms']} | {r['lag_search_ms']}{amb} | {r['bassflux_delay_ms']} | {r['expected_ms']} | "
                         f"{r['offset_ms']} | {r['residual_ms']} | {r['phase_after_kick_ms']} |")
        res = [r["residual_ms"] for r in rows]
        lines += ["", f"Median residual (offset - (bass-flux delay - detection lag)): {np.median(res):.1f} ms."]
    elif mode == "oracle":
        lines = ["## D1: the tracker on the human kicks (input or decisions?)", "",
                 "| track | real T1 / T2 / T3 | O1 (src 0) | O2 (all sources) | O3 (kicks + snares) |", "|---|---|---|---|---|"]
        for r in rows:
            cell = lambda s: f"{f(s['T1'])} / {f(s['T2'])} / {f(s['T3'])}"  # noqa: E731
            lines.append(f"| {r['track']} | {cell(r['real'])} | {cell(r['O1'])} | {cell(r['O2'])} | {cell(r['O3'])} |")
        for v in ("real", "O1", "O2", "O3"):
            m = {k: np.nanmean([np.nan if r[v][k] is None else r[v][k] for r in rows]) for k in ("T1", "T2", "T3")}
            lines.append(f"| **mean {v}** | {m['T1']:.3f} / {m['T2']:.3f} / {m['T3']:.3f} | | | |")
    elif mode == "fold":
        lines = ["## 4g: accent and pattern folded at the fractional period vs the integer period", "",
                 "| track | T1 int / frac | T2 int / frac | T3 int / frac | "
                 "D3 residual ms int / frac | drum F int / frac |", "|---|---|---|---|---|---|"]
        for r in rows:
            i, fr = r["integer"], r["fractional"]
            pair = lambda k: f"{f(i[k])} / {f(fr[k])}"  # noqa: E731
            lines.append(f"| {r['track']} | {pair('T1')} | {pair('T2')} | {pair('T3')} | "
                         f"{pair('residual_ms')} | {pair('drum_f')} |")
        for k in ("T1", "T2", "T3", "drum_f"):
            a_, b_ = (np.nanmean([np.nan if r[v][k] is None else r[v][k] for r in rows]) for v in ("integer", "fractional"))
            lines.append(f"| **mean {k}** | {a_:.3f} / {b_:.3f} | | | | |")
        res = [(abs(r["integer"]["residual_ms"]), abs(r["fractional"]["residual_ms"])) for r in rows]
        lines += ["", f"Median |D3 residual|: integer {np.median([x for x, _ in res]):.1f} ms, fractional "
                  f"{np.median([y for _, y in res]):.1f} ms."]
        lines += ["", "### Which kicks each fold predicts (T3's matching taken apart)", "",
                  "| track | T3 precision int / frac | T3 recall int / frac | predicted per cycle int / frac | "
                  "cycles with 0/1/2/3/4+ int | frac | offset search ms int / frac |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            i, fr = r["integer"], r["fractional"]
            pair = lambda k: f"{f(i[k])} / {f(fr[k])}"  # noqa: E731
            lines.append(f"| {r['track']} | {pair('T3_precision')} | {pair('T3_recall')} | {pair('pred_per_cycle')} | "
                         f"{i['pred_per_cycle_share']} | {fr['pred_per_cycle_share']} | {pair('T3_offset_search_ms')} |")
        lines += ["", f"Predicted kicks by cycle position ({POS_BINS} bins, accent at 0): predicted / matched", ""]
        for r in rows:
            for v in ("integer", "fractional"):
                pz = r[v]["position"]
                lines.append(f"{r['track']} {v}: " + " ".join(f"{a}/{b}" for a, b in zip(pz["predicted"], pz["matched"])))
    else:
        lines = ["## D2: the pattern bias on vs off", "",
                 "| track | T3-good share | drum F on / off | precision on / off | kick R on / off | snare R on / off | "
                 "drum F on / off (T3 good) | drum F on / off (T3 bad) |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            a, b = r["on"]["all"], r["off"]["all"]
            g1, g2 = r["on"]["T3_good"], r["off"]["T3_good"]
            b1, b2 = r["on"]["T3_bad"], r["off"]["T3_bad"]
            pair = lambda x, y, k: f"{f(x[k])} / {f(y[k])}"  # noqa: E731
            lines.append(f"| {r['track']} | {r['good_window_share']} | {pair(a, b, 'drum_f')} | {pair(a, b, 'precision')} | "
                         f"{pair(a, b, 'kick_r')} | {pair(a, b, 'snare_r')} | {pair(g1, g2, 'drum_f')} | {pair(b1, b2, 'drum_f')} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["offset", "oracle", "bias", "fractional", "fold"])
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    if a.mode == "fractional":
        with tempfile.TemporaryDirectory() as tmp:
            rows = mode_fractional(a.harness, a.fps, Path(tmp))
            old_fold = mode_fractional(a.harness, a.fps, Path(tmp), ("--plp-fold-integer=1",))
        for r, o in zip(rows, old_fold):
            r["residual_integer_fold_ms"] = o["residual_ms"]
        lines = ["## D3 follow-up: does the residual follow the integer-period fold?", "",
                 "| BPM | period (frames) | period - integer | predicted shift ms | residual ms, integer fold | "
                 "residual ms, fractional fold (4g) |", "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['bpm']} | {r['period_f']} | {r['delta_frames']} | {r['predicted_shift_ms']} | "
                         f"{r['residual_integer_fold_ms']} | {r['residual_ms']} |")
        pr = np.array([r["predicted_shift_ms"] for r in rows], float)
        rs = np.array([r["residual_integer_fold_ms"] for r in rows], float)
        ok = np.isfinite(pr) & np.isfinite(rs)
        if ok.sum() >= 3:
            lines += ["", f"Correlation predicted vs residual: {np.corrcoef(pr[ok], rs[ok])[0, 1]:.2f}."]
        text = "\n".join(lines)
        print(text)
        if a.json:
            a.json.write_text(json.dumps({"mode": a.mode, "rows": rows}, indent=1, default=float))
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
                fh.write(text + "\n")
        return 0
    fn = {"offset": mode_offset, "oracle": mode_oracle, "bias": mode_bias, "fold": mode_fold}[a.mode]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in reviewed():
            rows.append(fn(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            print(json.dumps(rows[-1])[:300], flush=True)
    checks = ([HL.LagCheck.from_dict(r[v], f"{r['track']} ({v})") for r in rows for v in ("fractional", "integer")]
              if a.mode == "fold" else [HL.LagCheck.from_dict(r, r["track"]) for r in rows])
    text = "\n".join([report(a.mode, rows), ""] + HL.summary(checks))
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"mode": a.mode, "tracks": rows}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
