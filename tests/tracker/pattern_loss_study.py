#!/usr/bin/env python3
"""Coupled-rhythm plan D4: where is pattern prediction lost? (docs/COUPLED_RHYTHM_PLAN_2026_12.md, section 7
"Next, pattern first", item 2)

Oracle substitution, in the style of D1. Each prediction is two things: TIMING (the cycles: where each one starts
and how long it is) and PATTERN (where in the cycle the kicks are expected). Each is taken from the tracker or from
the owner's review, and T3 (next-cycle kick prediction F, +-50 ms, the validated scorer confidence_study.t3_windows)
is scored for every combination on the same windows:

  today      the tracker's cycles (its own reports, confidence_study.tracker_cycles) and the peaks of the pattern
             it held at each start (T3)
  O-timing   the human grid's cycles (track_grid on the human hits: beat and origin) at the tracker's multiple of
             the beat (its period snapped to x1/2, 1, 2, 4), with today's pattern evidence: the bass-flux PLP fold,
             emulated (fold_pattern) from the frame dump on those cycles. The pattern-content ceiling with today's
             evidence.
  O-pattern  the tracker's cycles, with the pattern from the human kicks: S3's repetition model (section memory,
             no forgetting, phase 0's best) over the previous cycles' human kicks, at the tracker's cycles. The
             timing loss.
  both       the human pattern at the human grid (the ceiling with this pattern model).

Also:
  refold     the emulated fold at the tracker's own cycles. It must come out near `today`, or O-timing's fold
             isn't the tracker's evidence (the emulation's own check on real tracks).
  *_bar      O-timing and both on cycles of 4 human beats, whatever the tracker's multiple (does the tracker's
             choice of multiple cost anything?).
  snares     T3s for O-pattern and both with the human snares. Today's tracker predicts no snares, so there is no
             today or O-timing for them.

Every prediction for a cycle uses only what came before the cycle starts (the fold's epochs end at the start; the
repetition counts are those before the cycle's update).

    python tests/tracker/pattern_loss_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import phase2_study as P2  # noqa: E402
import repetition as REP  # noqa: E402

# The firmware's fold (AudioTracker::updatePlpAnalysis), emulated
FOLD_MAX_EPOCHS = 12        # MAX_EPOCHS
OSS_BUFFER_FRAMES = 792     # OSS_BUFFER_SIZE: epochs must fit in the buffer
FOLD_DECAY = 0.2            # plpDecayRate (recency weight exp(-0.2 k))
ODF_CONTRAST = 1.25         # odfContrast: the fold reads clamp(bassflux ^ 1.25, 0, 1)
FPS = C.FPS_SPECTRAL
MULTIPLES = (0.5, 1.0, 2.0, 4.0)
POOL_MIN_FIT = 0.95         # plan section 6: tracks whose human grid fits poorly stay out of pooled numbers. The fit is
                            # track_grid's share of hits within 12 ms of its 16th grid; below 0.95 the grid that
                            # O-timing and both stand on misplaces 1 hit in 20 or more.
DOMINANT_MARGIN = 0.05      # a loss "dominates" when its oracle recovers this much more T3 than the other

KICK_VARIANTS = ["today", "refold", "o_timing", "o_pattern", "both", "o_timing_bar", "both_bar"]
SNARE_VARIANTS = ["s_o_pattern", "s_both", "s_both_bar"]


# --- timing: cycles -----------------------------------------------------------------------------------------


def snap_multiple(period_s: float, beat_s: float) -> float:
    """The multiple of the beat (x1/2, 1, 2, 4) nearest the period, in log ratio."""
    r = math.log(max(period_s, 1e-6) / beat_s)
    return min(MULTIPLES, key=lambda m: abs(r - math.log(m)))


def label_cycles(cycles: list[C.TrackerCycle], lag: float) -> list[tuple[float, float, np.ndarray]]:
    """(start s on the label clock, period s, the tracker's pattern at the start) per tracker cycle (harness = label +
    lag). cycles: confidence_study.tracker_cycles (until 2026-12-06 the pattern dump's wraps: plan 10 item 7)."""
    return [(s - lag, p, pat) for s, p, _, pat, _ in P2.cycles_of(cycles)]


def grid_cycles(origin: float, beat_s: float, span: tuple[float, float], mult_of) -> list[tuple[float, float]]:
    """Cycles on the human grid over `span`: each starts on a grid position and lasts mult_of(start) beats. Starts
    stay on the grid (a half-beat cycle moves the next start by half a beat)."""
    t = origin + math.ceil((span[0] - origin) / beat_s - 1e-9) * beat_s
    out = []
    while t < span[1]:
        m = mult_of(t)
        out.append((t, m * beat_s))
        t += m * beat_s
    return out


def multiple_at(cyc: list[tuple[float, float, np.ndarray]], beat_s: float):
    """t -> the tracker's period at t (its latest cycle started by then), snapped to a multiple of the beat."""
    starts = np.array([c[0] for c in cyc])
    mults = [snap_multiple(c[1], beat_s) for c in cyc]

    def f(t: float) -> float:
        i = int(np.searchsorted(starts, t, side="right")) - 1
        return mults[max(i, 0)]
    return f


# --- pattern: predictions per cycle --------------------------------------------------------------------------


peaks = C.peaks   # circular local maxima >= min_peak (one implementation: T3's)


def peak_times(start: float, period_s: float, pattern: np.ndarray, min_peak: float = C.PEAK_MIN) -> np.ndarray:
    """The pattern's peaks (local maxima >= min_peak; the tracker's rule, 0.5, by default) as times in the cycle."""
    pk = peaks(pattern, min_peak)
    return start + pk / max(1, len(pattern)) * period_s


def fold_pattern(ft: np.ndarray, oss: np.ndarray, start: float, period_s: float) -> np.ndarray | None:
    """The firmware's PLP fold of the bass-flux OSS over the epochs that END at `start` (epoch k covers
    [start - k P, start - (k-1) P)), one bin per frame of the period, bin 0 = the cycle start. As
    updatePlpAnalysis: up to 12 epochs that fit in the 792-frame buffer, recency weights exp(-0.2 k), the most
    extreme epoch per bin dropped both ways (Winsorized) from 4 epochs, each bin blended toward the fold mean by
    its coefficient of variation, min-max normalized. None with fewer than 2 epochs (the firmware waits too).
    ft: frame times (label clock); oss: the OSS at those times."""
    P = period_s * FPS
    nb = max(2, int(round(P)))
    n_ep = min(FOLD_MAX_EPOCHS, int(OSS_BUFFER_FRAMES // P))
    n_ep = min(n_ep, int((start - ft[0]) // period_s))  # only epochs the buffer has seen
    if n_ep < 2:
        return None
    pos = np.arange(nb) * (period_s / nb)
    vals = np.array([np.interp(start - k * period_s + pos, ft, oss) for k in range(1, n_ep + 1)])  # (E, nb)
    w = np.exp(-FOLD_DECAY * np.arange(n_ep))[:, None] * np.ones((1, nb))
    if n_ep >= 4:
        keep = np.ones_like(vals, bool)
        cols = np.arange(nb)
        keep[np.argmin(vals, axis=0), cols] = False
        keep[np.argmax(vals, axis=0), cols] = False   # all equal: argmin == argmax, one dropped (as the firmware)
        w = w * keep
    wt = w.sum(axis=0)
    mean = (w * vals).sum(axis=0) / np.maximum(wt, 1e-12)
    var = np.maximum((w * vals * vals).sum(axis=0) / np.maximum(wt, 1e-12) - mean * mean, 0.0)
    fold_mean = mean.mean()
    cv = np.where(mean > 0.01, np.sqrt(var) / np.maximum(mean, 1e-12), 1.0)
    rel = 1.0 / (1.0 + cv * cv)
    raw = mean * rel + fold_mean * (1.0 - rel)
    rng = raw.max() - raw.min()
    return (raw - raw.min()) / rng if rng > 1e-10 else np.zeros(nb)


def fold_predictions(ft: np.ndarray, oss: np.ndarray, cycles) -> list[np.ndarray]:
    out = []
    for c in cycles:
        pat = fold_pattern(ft, oss, c[0], c[1])
        out.append(np.zeros(0) if pat is None else peak_times(c[0], c[1], pat))
    return out


def normalized(p: np.ndarray) -> np.ndarray:
    """Min-max to [0, 1], zeros when flat: the tracker's normalization of its fold (updatePlpAnalysis)."""
    p = np.asarray(p, float)
    rng = p.max() - p.min() if len(p) else 0.0
    return (p - p.min()) / rng if rng > 1e-10 else np.zeros(len(p))


def repetition_predictions(times: np.ndarray, cycles) -> list[np.ndarray]:
    """S3's section memory (phase2_study.section_memory, no forgetting) over the human hits at these cycles. Each
    cycle is predicted from the counts before it: the hit probabilities p, min-max normalized and read as the tracker
    reads its fold (peaks >= 0.5). The same reading on both patterns, so the oracle swaps only the content.

    (An absolute reading, p >= some threshold, abstains where the human pattern doesn't fit the cycle, e.g. a
    syncopated kick in beat-long cycles, while the tracker's relative reading always predicts its strongest bins: the
    comparison would then be between readings, not contents. A threshold near 0.5 also predicts a bin hit every other
    cycle either in every hit cycle or in none, by which came first, as p oscillates around 0.5.)"""
    return [peak_times(c[0], c[1], normalized(p)) for c, p in zip(cycles, section_memory_causal(times, cycles))]


def section_memory_causal(times: np.ndarray, cycles) -> list[np.ndarray]:
    """phase2_study.section_memory without a lock (create, remap on a period change, p before each cycle's update),
    made causal for overlapping cycles: a cycle whose collection window (repetition.cycle_hits: to half a bin before
    its end) runs past the next cycle's start isn't learned. The tracker's cycles overlap after a backward phase
    correction, and learning such a cycle would put hits after the next cycle's start into the next cycle's
    prediction. Cycles that tile (the human grid's) end half a bin before the next start and are always learned."""
    times = np.asarray(times, float)
    rep, out = None, []
    for i, c in enumerate(cycles):
        start, period_s = c[0], c[1]
        if rep is None:
            rep = REP.Repetition(REP.n_bins(period_s), period_s, P2.S3_T_HALF)
        elif abs(period_s / rep.cycle_s - 1.0) > 1e-3:
            rep.remap(period_s)
        out.append(rep.p().copy())
        half = period_s / rep.nb / 2
        if i + 1 < len(cycles) and start + period_s - half > cycles[i + 1][0] + 1e-9:
            continue   # its window runs past the next cycle's start: not learned
        rep.step(REP.cycle_hits(times, start, period_s, rep.nb))
    return out


def tracker_predictions(cycles) -> list[np.ndarray]:
    return [peak_times(c[0], c[1], c[2]) for c in cycles]


def concat(preds: list[np.ndarray]) -> np.ndarray:
    return np.sort(np.concatenate(preds)) if preds else np.zeros(0)


# --- the study, per track ------------------------------------------------------------------------------------


def variants(cyc, ft, oss, kicks, snares, origin, beat_s, starts, train_kicks=None, train_snares=None) -> dict:
    """T3 per window for every variant, on the same windows and the tracker's span (the stretch its cycles cover).
    cyc: tracker cycles (label clock); ft, oss: frame times (label clock) and the OSS. kicks, snares: the hits scored
    (after warm-up); train_kicks, train_snares: the hits the human-pattern oracles learn from (the whole history, as
    the tracker's fold reads the whole buffer; default: the scored hits). Returns {variant: [T3 per window]} plus
    "offset_ms" per variant: the offset search's answer, a cross-check only (confidence_study.offset_check). Every
    variant's T3 is at T3's offset (confidence_study.T3_OFFSET_S, the known lag; the offset was searched per variant
    until 2026-12-05)."""
    tk = kicks if train_kicks is None else np.asarray(train_kicks, float)
    ts = snares if train_snares is None else np.asarray(train_snares, float)
    span = (cyc[0][0], cyc[-1][0] + cyc[-1][1])
    gc = grid_cycles(origin, beat_s, span, multiple_at(cyc, beat_s))
    gc_bar = grid_cycles(origin, beat_s, span, lambda t: 4.0)
    preds = {
        "today": (tracker_predictions(cyc), kicks),
        "refold": (fold_predictions(ft, oss, cyc), kicks),
        "o_timing": (fold_predictions(ft, oss, gc), kicks),
        "o_pattern": (repetition_predictions(tk, cyc), kicks),
        "both": (repetition_predictions(tk, gc), kicks),
        "o_timing_bar": (fold_predictions(ft, oss, gc_bar), kicks),
        "both_bar": (repetition_predictions(tk, gc_bar), kicks),
    }
    if len(snares) >= 8:
        preds["s_o_pattern"] = (repetition_predictions(ts, cyc), snares)
        preds["s_both"] = (repetition_predictions(ts, gc), snares)
        preds["s_both_bar"] = (repetition_predictions(ts, gc_bar), snares)
    out, offs = {}, {}
    for k, (p, hits) in preds.items():
        out[k], _ = C.t3_windows(concat(p), span, hits, starts)
        chk = C.offset_check(concat(p), span, hits, k)   # the search: a cross-check only
        offs[k] = None if chk.search_s is None else round(chk.search_s * 1000, 1)
    out["offset_ms"] = offs
    # The windows every variant is averaged over: inside the span and holding at least one human hit of the class.
    # A window without kicks only counts false predictions, and which variants predict in a breakdown differs
    # (the fold keeps folding the bass; the section memory resets after 30 s quiet): a set that depended on the
    # variants would compare them on different music.
    w = np.asarray(starts, float)
    inside = (w >= span[0]) & (w + C.WIN_S <= span[1])

    def holding(hits):
        h = np.sort(np.asarray(hits, float))
        return inside & (np.searchsorted(h, w + C.WIN_S) > np.searchsorted(h, w))
    out["kick_windows"] = holding(kicks).tolist()
    out["snare_windows"] = holding(snares).tolist()
    return out


def detection_lag(rows: np.ndarray, labels, end: float, known_s: float, what: str) -> tuple[HL.LagCheck, np.ndarray]:
    """The run's detection lag (harness clock = label clock + lag; the known one, harness_lag, with the search as a
    cross-check: confidence_study.detection_lag) and the picked onsets on the label clock. labels: DrumLabels."""
    det, _ = C.edges(rows)
    chk = C.detection_lag(det, labels, end, known_s, what)
    return chk, det - chk.lag_s


def analyze(rows, cycles, frames, kicks_all, snares_all, origin, beat_s, end, lag, det) -> dict:
    """D4 on one run: the harness's rows, the tracker's cycles (confidence_study.tracker_cycles) and frame dump, the
    human hits, the human grid (origin, beat_s), the run's lag and picked onsets (label clock). Shared by the study and
    its L2 tests."""
    kicks = np.asarray([k for k in kicks_all if C.WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in snares_all if C.WARMUP_S <= s <= end], float)
    wins, _, _ = C.score_windows(rows, cycles, kicks, snares, det, lag, beat_s, end)
    cyc = label_cycles(cycles, lag)
    ft = frames["t"].astype(float)   # the frame dump's audio clock is the label clock
    oss = np.clip(frames["bassflux"].astype(float) ** ODF_CONTRAST, 0.0, 1.0)
    t3 = variants(cyc, ft, oss, kicks, snares, origin, beat_s, [w["t0"] for w in wins], train_kicks=np.asarray(kicks_all, float), train_snares=np.asarray(snares_all, float))
    # today's T3 must equal the confidence study's (same scorer, predictions and windows): checks this file's
    # cycles and clocks against the validated path on every run
    if not np.allclose(np.array(t3["today"], float), np.array([w["T3"] for w in wins], float), equal_nan=True):
        raise AssertionError("D4's today differs from confidence_study's T3")
    mults = [snap_multiple(c[1], beat_s) for c in cyc]
    return {"T1": round(float(np.nanmean([w["T1"] for w in wins])), 3),
            "multiple_share": {f"{m:g}": round(mults.count(m) / max(1, len(mults)), 3) for m in MULTIPLES},
            "offset_ms": t3["offset_ms"], **summarize(t3),
            "windows_t3": {k: v for k, v in t3.items() if k != "offset_ms"}, "window_t0": [w["t0"] for w in wins],
            "cycles": cyc}


def summarize(t3: dict) -> dict:
    """Per-variant means over the windows holding a human kick (snare variants: a human snare; variants()), the two
    gains from today, the two losses from the ceiling, and which loss dominates."""
    kw = np.asarray(t3["kick_windows"], bool)
    k = np.array([t3[v] for v in KICK_VARIANTS], float)
    if kw.any() and not np.all(np.isfinite(k[:, kw])):
        raise AssertionError("a kick variant has no T3 in a window holding kicks")
    out = {v: (round(float(k[i][kw].mean()), 3) if kw.any() else None) for i, v in enumerate(KICK_VARIANTS)}
    out["windows"] = int(kw.sum())
    sv = [v for v in SNARE_VARIANTS if v in t3]
    if sv:
        sw = np.asarray(t3["snare_windows"], bool)
        s = np.array([t3[v] for v in sv], float)
        out.update({v: (round(float(s[i][sw].mean()), 3) if sw.any() else None) for i, v in enumerate(sv)})
        out["snare_windows"] = int(sw.sum())
    if out["today"] is not None:
        out["gain_timing"] = round(out["o_timing"] - out["today"], 3)     # fix timing, keep today's evidence
        out["gain_pattern"] = round(out["o_pattern"] - out["today"], 3)   # fix the pattern, keep today's timing
        out["loss_timing"] = round(out["both"] - out["o_pattern"], 3)     # from the ceiling: what timing costs
        out["loss_pattern"] = round(out["both"] - out["o_timing"], 3)     # ... and what the evidence costs
        out["dominant"] = dominant(out["gain_timing"], out["gain_pattern"])
    return out


def dominant(gain_timing: float, gain_pattern: float, margin: float = DOMINANT_MARGIN) -> str:
    """Which oracle recovers more T3 from today. Neither, unless the better one recovers more than `margin` (an
    oracle that does worse than today doesn't make the other dominate); mixed when they are within `margin`."""
    if max(gain_timing, gain_pattern) <= margin:
        return "neither"
    if gain_timing > gain_pattern + margin:
        return "timing"
    if gain_pattern > gain_timing + margin:
        return "pattern"
    return "mixed"


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    from blinky_scoring.drum_scoring import load_drum_labels
    labels = load_drum_labels(C.CORPUS / "drums_human" / f"{stem}.drums.json",
                              C.CORPUS / f"{stem}.onsets_consensus.json")
    pcm = tmpd / f"{stem}.pcm"
    P2.decode(ffmpeg, C.CORPUS / f"{stem}.mp3", pcm, P2.DEVICE_LEVEL_DB)
    rows, cycles, frames, _, _ = P2.harness_run(exe, pcm, tmpd, stem, fps)
    end = float(rows["t_ms"][-1] / 1000.0)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    chk, det = detection_lag(rows, labels, end, HL.ONSET_S, f"{stem} onsets")
    lag = chk.lag_s
    r = analyze(rows, cycles, frames, labels.kicks, labels.snares, g["origin_s"], g["beat_s"], end, lag, det)
    r.pop("cycles")
    return {"track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], **chk.as_dict(),
            **r}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def pooled(rows: list[dict], key: str, min_fit: float = POOL_MIN_FIT) -> float | None:
    """The mean of a per-track number over the tracks whose human grid fits (plan section 6)."""
    v = [r[key] for r in rows if r.get(key) is not None and r["grid_fit_12ms"] >= min_fit]
    return float(np.mean(v)) if v else None


def report(rows: list[dict]) -> str:
    mean = lambda k: pooled(rows, k)   # noqa: E731
    mean_all = lambda k: pooled(rows, k, min_fit=-1.0)   # noqa: E731
    out_of_pool = [r["track"] for r in rows if r["grid_fit_12ms"] < POOL_MIN_FIT]

    L = ["## D4: where pattern prediction is lost", "",
         f"{len(rows)} complete reviews. T3 per track, mean over the windows (4 s) that hold a human kick (snares: a "
         "human snare), the same windows for every variant. "
         "Timing = the cycles (period and phase); pattern = where in the cycle kicks are expected.", "",
         "| track | grid fit | T1 | today | refold | O-timing | O-pattern | both | O-timing bar | both bar | "
         "gain timing | gain pattern | dominant |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | {r['grid_fit_12ms']:.2f} | {f3(r['T1'])} | {f3(r['today'])} | {f3(r['refold'])} | "
                 f"{f3(r['o_timing'])} | {f3(r['o_pattern'])} | {f3(r['both'])} | {f3(r['o_timing_bar'])} | "
                 f"{f3(r['both_bar'])} | {f3(r.get('gain_timing'))} | {f3(r.get('gain_pattern'))} | "
                 f"{r.get('dominant', '-')} |")
    L.append("| **mean** | | " + " | ".join(f3(mean(k)) for k in ["T1"] + KICK_VARIANTS + ["gain_timing", "gain_pattern"])
             + " | |")
    L.append("| mean, all tracks | | " + " | ".join(f3(mean_all(k)) for k in ["T1"] + KICK_VARIANTS
                                                   + ["gain_timing", "gain_pattern"]) + " | |")
    L += ["", f"Pooled means and counts leave out tracks whose human grid fits below {POOL_MIN_FIT} (plan section 6): "
          + (", ".join(out_of_pool) if out_of_pool else "none") + "."]
    L += ["", "### Snares (T3s): the human snare pattern at the tracker's cycles and at the human grid", "",
          "Today's tracker predicts no snares: there is no today or O-timing column.", "",
          "| track | O-pattern | both | both bar |", "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | {f3(r.get('s_o_pattern'))} | {f3(r.get('s_both'))} | {f3(r.get('s_both_bar'))} |")
    L.append("| **mean** | " + " | ".join(f3(mean(k)) for k in SNARE_VARIANTS) + " |")
    L += ["", "### The tracker's multiple of the human beat (share of cycles) and the offset search (ms)", "",
          "Every T3 is scored at the known lag; the offset search's answer is a cross-check only "
          f"(more than {HL.DISAGREE_S * 1000:.0f} ms from 0 is flagged in the log).", "",
          "| track | x1/2 | x1 | x2 | x4 | offset search today | refold | O-timing | O-pattern | both |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ms, o = r["multiple_share"], r["offset_ms"]
        L.append(f"| {r['track']} | " + " | ".join(f3(ms[f'{m:g}']) for m in MULTIPLES) + " | "
                 + " | ".join(str(o.get(k, '-')) for k in ("today", "refold", "o_timing", "o_pattern", "both")) + " |")
    counts = {d: sum(r.get("dominant") == d for r in rows if r["grid_fit_12ms"] >= POOL_MIN_FIT)
              for d in ("timing", "pattern", "mixed", "neither")}
    L += ["", "Dominant loss (the oracle that recovers more T3 from today, by more than "
          f"{DOMINANT_MARGIN}): " + ", ".join(f"{k} {v}" for k, v in counts.items()) + "."]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ffmpeg = P2.find_ffmpeg(a.ffmpeg)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in P2.reviewed():
            r = study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp))
            rows.append(r)
            print(f"{stem:28s} today {f3(r['today'])}  refold {f3(r['refold'])}  O-timing {f3(r['o_timing'])}  "
                  f"O-pattern {f3(r['o_pattern'])}  both {f3(r['both'])}  {r.get('dominant')}", flush=True)
    text = "\n".join([report(rows), ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
