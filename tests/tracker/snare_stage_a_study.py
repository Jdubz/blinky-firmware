#!/usr/bin/env python3
"""Snare stage A: can un-biased onset candidates plus cheap timbre features find the snares?
(docs/SNARE_DETECTION_RESEARCH_2026_12.md section 5, stage A; reported only, nothing on the chip changes)

Truth is ONLY the owner's complete reviews (blinky-corpus edm/drums_human/, "complete": true), scored after
warm-up inside their reviewed_ranges. A clap layered on a snare is one snare (the owner's labels already are).

Candidates (R3): each reviewed track runs once through the host harness with the rhythm-pattern bias OFF
(--onset-pattern-bias=0, harness_extra()); the candidates are the picker's onsets in its frame dump (pulse > 0).
Nothing the pattern shapes reaches the candidates, the features or the score.

Per candidate, about 40 features from the frame dump (features()): attack (1 and 1-2 frames, broadband, per
band, noise band 1.25-5 kHz, body band 187-437 Hz), body x noise co-occurrence, band shares, 25/50% spectral
percentiles from the 11 bands, centroid, rolloff, HFC, flatness, crest, the 2-frame decay of the noise and body
bands, the onset strength and the dump's fluxes. Each is also made track-relative (normalise(): the onset
verifier's causal anchored normalisation, ONSET_VERIFIER_DESIGN_2026_12.md section 3).

Reports, per track and as a mean over tracks:
  coverage     share of human snares with a candidate within +-50 ms (the ceiling for any classifier)
  features     within-track AUROC of each feature, real snares against every other candidate, against kick-only
               candidates and against non-drum candidates; raw and normalised; the sign per track
  score        logistic regression on every normalised feature, leave one track out; the L2 weight and the
               threshold are chosen inside each fold by an inner leave-one-track-out. Snare P/R/F at +-50 ms,
               one-to-one, beside the un-biased high-band events (the chip's RhythmSignals baseline) and
               "every candidate is a snare" (the precision floor); ADTOF's stock snare F for context
  pattern      16th-slot occupancy of the score's events against the human snares' on the human grid: top slot
               (within one 16th) and L1
  repetition   snare repPred: the S3 reference (one bar, 32 ms bins) against a 32-slot 16th table (two bars),
               on the human snares and on the score's events

    python tests/tracker/snare_stage_a_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_study as P2  # noqa: E402
import repetition as REP  # noqa: E402
import rhythm_ref as RR  # noqa: E402
from confidence_study import auroc  # noqa: E402
from drum_errors_study import match, reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels, match_count, score_drums  # noqa: E402

TOL = DRUM_TOL_SEC  # +-50 ms

# The frame dump's 11 bands (tracker_harness.cpp FrameDump::EDGES, FFT bins of 62.5 Hz).
EDGES = np.array([1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128])
WIDTHS = np.diff(EDGES).astype(float)
BIN_HZ = 62.5
NB = len(WIDTHS)
NOISE_BANDS = [6, 7, 8, 9]   # 1250-5000 Hz: the snare wires' noise ("crack"), research doc section 2
BODY_BANDS = [1, 2]          # 187.5-437.5 Hz: the shell's (0,1) modes near 180 and 330 Hz
LOW_BANDS = [0]              # 62.5-187.5 Hz: kick fundamentals
EPS = 1e-5                   # the dump's resolution (%.5f): an energy below it reads as 0

# Track-relative normalisation (ONSET_VERIFIER_DESIGN_2026_12.md section 3).
ALPHA = 1.0 / 32
ANCHOR_Q = 0.75              # anchors: candidates at or above the running 75th percentile of onset strength
Q_STEP = 0.25                # the quantile's step, in units of the strength's running absolute deviation
MAD_SCALE = 1.25             # z = (x - anchor mean) / (1.25 x mean abs deviation)
Z_CLIP = 6.0
MIN_SEEN = 8                 # candidates before a z is given (all fall in the 10 s warm-up)

# The score (chosen inside each fold).
LAMBDAS = (0.01, 0.1, 1.0, 10.0)
TAUS = tuple(np.round(np.arange(0.05, 0.96, 0.05), 2))

# The chip's un-biased high-band events as stage A measured them (RhythmSignals.h before 2026-12-03: delta 0.02 on
# getHighFlux, gated on presence; 0 events). The chip's delta is now fitted (rhythm_signals_ref.HIGH_DELTA).
HIGH_DELTA = P2.PREPORT_DELTA_H

# Repetition forms (research doc section 4, cost table; owner's answer 3).
S3_WARMUP_S_BARS = 4         # bars of activity before cycles are scored (repetition_labels_study.WARMUP_BARS)
TABLE_SLOTS = 32             # 32 16th slots = a two-bar cycle
TABLE_BARS = 2
SLOTS = 16

# ADTOF stock snare F on the 11 complete reviews, for context only (blinky-corpus docs/DRUM_LABEL_FINDINGS.md,
# "snare F (held out)" table, V0 stock column).
ADTOF_STOCK_F = {"amapiano-vibez": 0.972, "dnb-energetic-breakbeat": 0.785, "dnb-liquid-jungle": 0.794,
                 "dubstep-edm-halftime": 0.504, "edm-trap-electro": 0.848, "reggaeton-fuego-lento": 0.872,
                 "techno-deep-ambience": 0.658, "techno-dub-groove": 0.537, "techno-machine-drum": 0.536,
                 "trance-goa-mantra": 0.894, "trance-party": 0.477}


# --- candidates (R3) -------------------------------------------------------------------------------------


def harness_extra(frame_dump: Path, exact: bool = False) -> list[str]:
    """The harness options of every stage-A run: the frame dump, and the pattern bias OFF (R3: candidates must
    not depend on the pattern). test_snare_stage_a.py holds every run to this. exact: the dump at float32 precision
    (snare stage D, SNARE_DETECTION_RESEARCH_2026_12.md 9 D.3); stages A and B read the rounded dump."""
    return [f"--frame-features={frame_dump}", "--onset-pattern-bias=0"] + (["--frame-features-exact=1"] if exact else [])


def candidate_frames(pulse: np.ndarray) -> np.ndarray:
    """Frames where the picker fired (pulse > 0), one per onset (the first frame of a run)."""
    on = np.asarray(pulse, float) > 0
    return np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))


# --- features ----------------------------------------------------------------------------------------------


def db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.asarray(x, float) + EPS)


def spectral_percentile(totals: np.ndarray, q: float) -> np.ndarray:
    """Frequency (Hz) below which a share q of each row's energy lies, from the 11 band totals, linear within a
    band (an 11-band approximation of Stowell's 25/50% percentiles; the dump has no per-bin spectrum). Rows with
    no energy give the lowest edge."""
    t = np.atleast_2d(np.asarray(totals, float))
    cum = np.cumsum(t, axis=1)
    tot = cum[:, -1:]
    target = q * tot
    k = np.argmax(cum >= target, axis=1)                         # first band reaching the target
    below = np.where(k > 0, cum[np.arange(len(t)), np.maximum(k - 1, 0)], 0.0)
    inband = t[np.arange(len(t)), k]
    frac = np.divide(target[:, 0] - below, inband, out=np.zeros(len(t)), where=inband > 0)
    lo, hi = EDGES[k] * BIN_HZ, EDGES[k + 1] * BIN_HZ
    return lo + np.clip(frac, 0.0, 1.0) * (hi - lo)


def features(fr: np.ndarray, n: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Feature matrix (len(n) x F) at candidate frames n (each needs 2 frames before and 2 after) of a frame dump
    (a structured array with the harness's --frame-features columns)."""
    n = np.asarray(n, int)
    if len(n) and (n.min() < 2 or n.max() > len(fr) - 3):
        raise ValueError("candidate frames need 2 frames of context on each side")
    E = np.stack([fr[f"e{b}"].astype(float) for b in range(NB)], axis=1)       # per-bin mean energy
    T = E * WIDTHS                                                               # band totals
    F = np.stack([fr[f"f{b}"].astype(float) for b in range(NB)], axis=1)
    allT, noise, body, low = T.sum(1), T[:, NOISE_BANDS].sum(1), T[:, BODY_BANDS].sum(1), T[:, LOW_BANDS].sum(1)
    cols: dict[str, np.ndarray] = {}
    for c in ("pulse", "act", "superflux", "flux", "bassflux", "highflux", "hfc", "flat", "crest", "cent", "roll"):
        cols["strength" if c == "pulse" else c] = fr[c].astype(float)[n]

    def rise1(x):   # the rise into the candidate frame
        return db(x[n]) - db(x[n - 1])

    def rise2(x):   # the rise to the peak within the next frame (a 1-2 frame attack)
        return np.maximum(db(x[n]), db(x[n + 1])) - db(x[n - 1])

    def decay2(x):  # level 2 frames after against the candidate frame (negative = decaying)
        return db(x[n + 2]) - db(x[n])

    cols["attack1"], cols["attack2"] = rise1(allT), rise2(allT)
    for b in range(NB):
        cols[f"attack1_b{b}"] = rise1(T[:, b])
    cols["noise_attack1"], cols["noise_attack2"] = rise1(noise), rise2(noise)
    cols["body_rise1"], cols["body_rise2"] = rise1(body), rise2(body)
    cols["body_x_noise"] = np.minimum(cols["body_rise1"], cols["noise_attack1"])   # both rise together
    cols["noise_share"] = noise[n] / (allT[n] + EPS)
    cols["body_share"] = body[n] / (allT[n] + EPS)
    cols["low_share"] = low[n] / (allT[n] + EPS)
    # A share of band MEANS: the f columns are per-bin means and are summed unweighted (unlike T above), so a narrow
    # band counts as much as a wide one; not the share of total positive flux the name suggests. The chip computes the
    # same quantity (SharedSpectralAnalysis::computeSnareBandFlux) and the weights were fitted on it, so weighting by
    # WIDTHS would need both sides changed and a refit.
    fsum = F.sum(1)
    cols["noise_flux_share"] = F[:, NOISE_BANDS].sum(1)[n] / (fsum[n] + EPS)
    cols["p25_hz"] = spectral_percentile(T[n], 0.25)
    cols["p50_hz"] = spectral_percentile(T[n], 0.50)
    cols["decay2_noise"], cols["decay2_body"] = decay2(noise), decay2(body)
    cols["noise_outlasts_body"] = cols["decay2_noise"] - cols["decay2_body"]
    names = list(cols)
    return names, np.stack([cols[k] for k in names], axis=1) if len(n) else np.zeros((0, len(names)))


# --- track-relative normalisation ----------------------------------------------------------------------------


class RunningQuantile:
    """A running quantile by stochastic approximation (one float plus a scale): each sample moves q by
    step x (the running mean |s - q|) x (level - [s < q]), so q settles where a share `level` of samples lie
    below it, at any scale. The scale is an exponential average (alpha), bias-corrected."""

    def __init__(self, level: float = ANCHOR_Q, step: float = Q_STEP, alpha: float = ALPHA):
        self.level, self.step, self.alpha = level, step, alpha
        self.q: float | None = None
        self._dev = self._w = 0.0

    def update(self, s: float) -> float:
        """Take sample s; returns q as it was before s (the threshold s is judged against)."""
        if self.q is None:
            self.q = float(s)
        q = self.q
        self._dev = (1 - self.alpha) * self._dev + self.alpha * abs(s - q)
        self._w = (1 - self.alpha) * self._w + self.alpha
        self.q = q + self.step * (self._dev / self._w) * (self.level - (1.0 if s < q else 0.0))
        return q


def normalise(X: np.ndarray, strength: np.ndarray, alpha: float = ALPHA,
              min_seen: int = MIN_SEEN) -> tuple[np.ndarray, np.ndarray]:
    """Causal, anchored, track-relative z of each row (candidates in time order), from state before the row:

      q       RunningQuantile of onset strength (the 75th percentile)
      anchor  an exponential average (alpha) of each feature over the candidates with strength >= q (the anchors)
      mad     an exponential average (alpha) of |x - anchor| over every candidate

    z = (x - anchor) / (MAD_SCALE x mad), clipped to +-Z_CLIP. The averages are bias-corrected (divided by the
    weight they have accumulated), so the first anchor is its own mean. Rows before min_seen are NaN. Returns
    (Z, degenerate): degenerate counts, per feature, the rows where mad was 0 (a constant feature: z = 0 there)."""
    X = np.asarray(X, float)
    s_all = np.asarray(strength, float)
    n, d = X.shape
    Z = np.full((n, d), np.nan)
    degenerate = np.zeros(d, int)
    acc, accw = np.zeros(d), 0.0          # anchor mean = acc / accw
    mad, madw = np.zeros(d), 0.0          # mad = mad / madw
    rq = RunningQuantile(alpha=alpha)
    for i in range(n):
        x, s = X[i], s_all[i]
        if i >= min_seen:
            mean, m = acc / accw, mad / madw * MAD_SCALE
            z = np.divide(x - mean, m, out=np.zeros(d), where=m > 0)
            degenerate += m <= 0
            Z[i] = np.clip(z, -Z_CLIP, Z_CLIP)
        if accw > 0:
            mad = (1 - alpha) * mad + alpha * np.abs(x - acc / accw)
            madw = (1 - alpha) * madw + alpha
        if s >= rq.update(s):
            acc = (1 - alpha) * acc + alpha * x
            accw = (1 - alpha) * accw + alpha
    return Z, degenerate


# --- metrics -------------------------------------------------------------------------------------------------


def prf(ref: np.ndarray, est: np.ndarray, tol: float = TOL) -> dict:
    """One-to-one P/R/F of est against ref within +-tol (blinky_scoring's maximum matching). P is NaN with no
    events, R with no reference; F = 2 tp / (n_ref + n_est) is 0 when either is empty but not both."""
    ref, est = np.sort(np.asarray(ref, float)), np.sort(np.asarray(est, float))
    tp = match_count(list(est), list(ref), tol)
    p = tp / len(est) if len(est) else float("nan")
    r = tp / len(ref) if len(ref) else float("nan")
    f = 2 * tp / (len(ref) + len(est)) if len(ref) + len(est) else float("nan")
    return {"p": p, "r": r, "f": f, "tp": tp, "n_ref": int(len(ref)), "n_est": int(len(est))}


def near(t: np.ndarray, ref: np.ndarray, tol: float = TOL) -> np.ndarray:
    """For each t: is any ref within +-tol?"""
    t, ref = np.asarray(t, float), np.sort(np.asarray(ref, float))
    if not len(ref):
        return np.zeros(len(t), bool)
    i = np.searchsorted(ref, t)
    d = np.full(len(t), np.inf)
    for j in (i - 1, i):
        ok = (j >= 0) & (j < len(ref))
        d[ok] = np.minimum(d[ok], np.abs(ref[j[ok]] - t[ok]))
    return d <= tol


def nearest_offset(t: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Signed offset of each t from its nearest ref (t - ref)."""
    t, ref = np.asarray(t, float), np.sort(np.asarray(ref, float))
    if not len(ref):
        raise ValueError("no reference times")
    i = np.clip(np.searchsorted(ref, t), 1, len(ref) - 1) if len(ref) > 1 else np.zeros(len(t), int)
    lo, hi = ref[np.maximum(i - 1, 0)], ref[i]
    return np.where(np.abs(t - lo) <= np.abs(t - hi), t - lo, t - hi)


def refine_lag(t: np.ndarray, ref: np.ndarray, lag0: float, tol: float = TOL, iters: int = 4) -> float:
    """From a starting lag, re-centre: the median signed offset of the candidates within +-tol of a reference hit
    is added to the lag, a few times. blinky_scoring's lag search maximises the match count on a 10 ms grid; on a
    track with dense candidates it can settle where every match sits off-centre (trance-goa-mantra: -20 ms, with the
    matches' median offset +34 ms, the first CI run of this study)."""
    lag = lag0
    for _ in range(iters):
        o = nearest_offset(np.asarray(t, float) - lag, ref)
        o = o[np.abs(o) <= tol]
        if not len(o):
            raise ValueError("no candidate within tol of a reference hit")
        lag += float(np.median(o))
    return lag


def coverage(ref: np.ndarray, cand: np.ndarray, tol: float = TOL) -> float:
    """Share of ref with any candidate within +-tol (not one-to-one: the ceiling for a classifier)."""
    return float(near(ref, cand, tol).mean()) if len(ref) else float("nan")


# --- logistic regression (numpy) -----------------------------------------------------------------------------


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, float)))


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 100) -> np.ndarray:
    """L2-regularised logistic regression by Newton's method; returns [bias, weights...]. The bias is not
    penalised. lam must be > 0 (separable data has no finite unpenalised fit)."""
    if lam <= 0:
        raise ValueError("lam must be > 0")
    X, y = np.asarray(X, float), np.asarray(y, float)
    A = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(A.shape[1])
    R = lam * np.eye(A.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = sigmoid(A @ w)
        g = A.T @ (p - y) + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A + R + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return sigmoid(np.asarray(X, float) @ w[1:] + w[0])


def fit_standardised(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """fit_logistic on X standardised with X's own pooled mean and spread (a constant feature: spread 1, weight 0
    either way), the weights mapped back onto X's raw scale: predict(w, X_raw) is the standardised model's."""
    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    w = fit_logistic((X - mu) / sd, y, lam)
    v = w.copy()
    v[1:] = w[1:] / sd
    v[0] = w[0] - float((w[1:] * mu / sd).sum())
    return v


# --- leave one track out -------------------------------------------------------------------------------------
# A model track: {"name", "Z" (candidates x features, normalised), "y" (snare-matched), "t" (label clock),
# "snares" (human snares in the window)}.


def mean_f(tracks: list[dict], probs: list[np.ndarray], tau: float) -> float:
    return float(np.mean([prf(tr["snares"], tr["t"][p >= tau])["f"] for tr, p in zip(tracks, probs)]))


def choose(train: list[dict], lambdas=LAMBDAS, taus=TAUS, fit: Callable | None = None) -> dict:
    """Pick the L2 weight and the threshold by an inner leave-one-track-out over the training tracks only (best mean
    snare F), then fit on all of them. fit: fit_logistic (None), or fit_standardised (choose_raw). Returns {"w",
    "lam", "tau", "inner_f"}."""
    fit = fit or fit_logistic
    best = None
    for lam in lambdas:
        oof = []
        for j in range(len(train)):
            rest = [t for k, t in enumerate(train) if k != j]
            w = fit(np.vstack([t["Z"] for t in rest]), np.concatenate([t["y"] for t in rest]), lam)
            oof.append(predict(w, train[j]["Z"]))
        for tau in taus:
            f = mean_f(train, oof, tau)
            if best is None or f > best[0]:
                best = (f, lam, tau)
    f, lam, tau = best
    w = fit(np.vstack([t["Z"] for t in train]), np.concatenate([t["y"] for t in train]), lam)
    return {"w": w, "lam": lam, "tau": float(tau), "inner_f": f}


def choose_raw(train: list[dict], **kw) -> dict:
    """choose() on raw features, every fit standardised with its own training tracks' pooled mean and spread (each
    inner split's with the rest's, the final fit's with all of train: no validation track reaches the scaler that
    scores it), the weights on the raw scale: the same score without the track-relative normalisation. (Until
    2026-12-08 one scaler was fitted on all of train before the inner splits, so each inner validation track's
    statistics shaped the lambda and threshold chosen on it.)"""
    return choose(train, fit=fit_standardised, **kw)


def loto(tracks: list[dict], chooser: Callable[[list[dict]], dict] = choose) -> list[dict]:
    """Outer leave-one-track-out: for each track, the chooser sees only the other tracks; the held-out track gets
    its probabilities and the fold's threshold. Returns one {"name", "p", "tau", "lam", "w"} per track."""
    out = []
    for k, held in enumerate(tracks):
        m = chooser([t for j, t in enumerate(tracks) if j != k])
        out.append({"name": held["name"], "p": predict(m["w"], held["Z"]), "tau": m["tau"], "lam": m["lam"],
                    "w": m["w"]})
    return out


# --- the pattern ---------------------------------------------------------------------------------------------


def slot_bar(t: np.ndarray, origin: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """16th slot and bar of each time (adtof_refine.slot_of)."""
    k = np.round((np.asarray(t, float) - origin) / step).astype(int)
    return k % SLOTS, k // SLOTS


def occupancy(t: np.ndarray, origin: float, step: float, bars: list[int]) -> np.ndarray:
    """Each 16th slot's share of `bars` that hold an event there. Events in other bars are ignored."""
    if not bars:
        raise ValueError("no bars")
    sl, br = slot_bar(t, origin, step)
    want = set(bars)
    hit = {(int(b), int(s)) for s, b in zip(sl, br) if int(b) in want}
    return np.array([sum((b, s) in hit for b in bars) for s in range(SLOTS)]) / len(bars)


def top_slot_match(a: np.ndarray, b: np.ndarray) -> bool:
    """Do the two maps' top slots agree within one 16th (circularly)?"""
    d = abs(int(np.argmax(a)) - int(np.argmax(b))) % SLOTS
    return min(d, SLOTS - d) <= 1


def l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.asarray(a) - np.asarray(b)).sum())


# --- repetition ----------------------------------------------------------------------------------------------


def rep_pred(times: np.ndarray, origin: float, cycle_s: float, nb: int, start: float, end: float,
             t_half: float | None, tol: int, warmup_cycles: int) -> dict:
    """Mean repPred of `times` over the cycles of `cycle_s` from `start` to `end` (repetition.Repetition with nb
    bins and score tolerance tol), scoring only after warmup_cycles cycles with a hit."""
    rep = REP.Repetition(nb, cycle_s, t_half, tol=tol)
    reps, active = [], 0
    for k in range(int(math.floor((start - origin) / cycle_s)), int(math.floor((end - origin) / cycle_s)) + 1):
        hits = REP.cycle_hits(times, origin + k * cycle_s, cycle_s, nb)
        o = rep.step(hits)
        active += int(hits.any())
        if o["scored"] and active > warmup_cycles:
            reps.append(o["rep"])
    return {"mean": float(np.mean(reps)) if reps else float("nan"), "cycles": len(reps)}


def rep_forms(times: np.ndarray, origin: float, beat_s: float, start: float, end: float) -> dict:
    """repPred of `times` under both forms (S3: one bar, ~32 ms bins, +-1 bin; the table: two bars, 32 16th slots,
    no tolerance), with no forgetting and with T_half = 8 s."""
    bar = 4 * beat_s
    out = {}
    for th, tag in ((None, "inf"), (8.0, "8")):
        out[f"s3_{tag}"] = rep_pred(times, origin, bar, REP.n_bins(bar), start, end, th, 1, S3_WARMUP_S_BARS)
        out[f"table_{tag}"] = rep_pred(times, origin, TABLE_BARS * bar, TABLE_SLOTS, start, end, th, 0,
                                       S3_WARMUP_S_BARS // TABLE_BARS)
    return out


# --- the high-band baseline ----------------------------------------------------------------------------------


def high_events(fr: np.ndarray) -> np.ndarray:
    """The chip's un-biased high-band events (RhythmSignals: the Böck picker on getHighFlux, delta HIGH_DELTA,
    within 2 s of an un-biased SuperFlux onset), audio clock."""
    t = fr["t"].astype(float)
    return P2.gated(t[RR.pick_events(fr["highflux"].astype(float), HIGH_DELTA)], P2.presence_times(fr))


# --- one track -----------------------------------------------------------------------------------------------


def harness_frames(exe: str, pcm: Path, tmpd: Path, tag: str, fps: float, exact: bool = False) -> np.ndarray:
    """One harness run with the stage-A options (harness_extra: the pattern bias off); its frame dump."""
    ff = tmpd / f"{tag}_frames.csv"
    run_harness(exe, pcm, tmpd / f"{tag}.csv", fps, 0.25, 1, harness_extra(ff, exact))
    return np.genfromtxt(ff, delimiter=",", names=True)


def track_candidates(fr: np.ndarray, feature_fn: Callable = features
                     ) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """A frame dump's candidates (frames with 2 frames of context each side), their features (feature_fn, default
    features()), normalised features and the normaliser's degenerate counts."""
    n = candidate_frames(fr["pulse"])
    n = n[(n >= 2) & (n <= len(fr) - 3)]
    names, X = feature_fn(fr, n)
    Z, degenerate = normalise(X, fr["pulse"].astype(float)[n])
    return n, names, X, Z, degenerate


def window_mask(t: np.ndarray, ranges: list, start: float, end: float) -> np.ndarray:
    """t in [start, end) and inside a reviewed range."""
    t = np.asarray(t, float)
    inr = np.zeros(len(t), bool)
    for a, b in ranges:
        inr |= (t >= a) & (t <= b)
    return inr & (t >= start) & (t < end)


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path, level_db: float = DEVICE_LEVEL_DB,
                feature_fn: Callable = features, exact: bool = False, known_lag_s: float | None = None) -> dict:
    """One reviewed track at playback level level_db (dB re the mastered file; the device's is the default), its
    candidates' features from feature_fn (snare stage B adds to features()); exact: the float32 frame dump (stage D).
    known_lag_s: the candidates' lag onto the label clock is this known value (harness_lag.CANDIDATE_S, snare stage D
    since 2026-12-07), with blinky_scoring's search as a cross-check only (harness_lag.known); None: stages A and B's
    per-track search re-centred by refine_lag, as their results were measured."""
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the study needs it
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, level_db)
    hpath = CORPUS / "drums_human" / f"{stem}.drums.json"
    labels = load_drum_labels(hpath, CORPUS / f"{stem}.onsets_consensus.json")
    ranges = json.loads(hpath.read_text())["reviewed_ranges"]
    fr = harness_frames(exe, pcm, tmpd, stem, fps, exact)
    t_audio = fr["t"].astype(float)
    end = float(t_audio[-1])
    n, names, X, Z, degenerate = track_candidates(fr, feature_fn)

    # The candidates' lag onto the label clock: known (stage D), or blinky_scoring's lag search against kicks + snares
    # re-centred (stages A and B).
    lab_w = labels.window(WARMUP_S, end)
    lag_check = None
    if known_lag_s is not None:
        import harness_lag as HL
        cand = t_audio[n][t_audio[n] >= WARMUP_S]
        lag_check = HL.known(cand, sorted(lab_w.kicks + lab_w.snares), end - WARMUP_S, known_lag_s,
                             f"{stem} candidates")
        lag = lag_check.lag_s
        sc = None
    else:
        sc = score_drums([(float(x), 1.0) for x in t_audio[n] if x >= WARMUP_S], lab_w, end - WARMUP_S)
        if sc.lag_ms is None or not sc.lag_estimated:
            raise SystemExit(f"{stem}: no lag measured for the candidates ({sc.lag})")
        lag = refine_lag(t_audio[n][t_audio[n] >= WARMUP_S], sorted(lab_w.kicks + lab_w.snares), sc.lag_ms / 1000.0)
    ct = t_audio[n] - lag
    w = window_mask(ct, ranges, WARMUP_S, end - lag)
    kicks_all, snares_all = np.asarray(labels.kicks, float), np.asarray(labels.snares, float)
    snares = snares_all[window_mask(snares_all, ranges, WARMUP_S, end - lag)]
    kicks = kicks_all[window_mask(kicks_all, ranges, WARMUP_S, end - lag)]
    Zw, Xw, tw = Z[w], X[w], ct[w]
    bad = [f for j, f in enumerate(names) if np.isnan(X[:, j]).any()]
    if bad:
        raise SystemExit(f"{stem}: NaN in features {bad} (the frame dump has NaN at a candidate)")
    # The normaliser's own warm-up (its first MIN_SEEN candidates) can fall after WARMUP_S on a track with a quiet
    # intro: those candidates have no z, so the score can't pick them (they still count for coverage and the floor).
    zs = ~np.isnan(Zw).any(axis=1)
    zf = ~np.isnan(Z).any(axis=1)                  # the same over every candidate (Zw[zs] is Z[zf & w], in order)

    _, em = match(snares, tw, TOL)                 # one-to-one, closest first
    y = em
    ns, nk = near(tw, snares), near(tw, kicks)
    cls = np.where(y, "snare", np.where(ns, "dup", np.where(nk, "kick", "other")))

    # An independent check of the lag: matched candidates' signed offsets should centre on 0.
    _, em_k = match(kicks, tw, TOL)

    def offsets(ref, mask):
        return round(float(np.median(nearest_offset(tw[mask], ref))) * 1000, 1) if mask.any() else None

    feats = {}
    for j, f in enumerate(names):
        feats[f] = {}
        for tag, M in (("raw", Xw), ("norm", Zw)):
            x, yy, cc = M[zs, j], y[zs], cls[zs]   # the same candidates for raw and normalised
            feats[f][tag] = {"all": auroc(x, yy),
                             "vs_kick": auroc(x[yy | (cc == "kick")], yy[yy | (cc == "kick")]),
                             "vs_other": auroc(x[yy | (cc == "other")], yy[yy | (cc == "other")])}

    hb = high_events(fr) - lag
    hb = hb[window_mask(hb, ranges, WARMUP_S, end - lag)]
    # Phase 2's high-band events (the 1.25-8 kHz dump bands' flux summed), beside the chip's getHighFlux ones.
    hb2 = P2.high_events_preport(fr, P2.PREPORT_DELTA_H) - lag
    hb2 = hb2[window_mask(hb2, ranges, WARMUP_S, end - lag)]
    hf = fr["highflux"].astype(float)
    pres = P2.presence_times(fr) - lag
    g = R.track_grid(kicks_all, snares_all, end)
    step, origin = g["beat_s"] / 4, g["origin_s"]
    _, bk = slot_bar(kicks, origin, step)
    _, bs = slot_bar(snares, origin, step)
    bars = sorted(set(bk.tolist()) | set(bs.tolist()))
    occ_h = occupancy(snares, origin, step, bars)
    occ_hb = occupancy(hb2, origin, step, bars)
    start_s = max(WARMUP_S, float(ranges[0][0]))
    return {
        "track": stem, "lag_ms": round(lag * 1000, 1),
        "lag_search_ms": round(sc.lag_ms, 1) if sc is not None else lag_check.as_dict()["lag_search_ms"],
        "lag_source": (sc.lag.as_dict() if sc.lag else None) if sc is not None else None,
        "lag_check": lag_check.as_dict() if lag_check is not None else None,
        "offset_ms_snare": offsets(snares, y), "offset_ms_kick": offsets(kicks, em_k),
        "duration_s": round(end - lag - WARMUP_S, 1), "snares": int(len(snares)), "kicks": int(len(kicks)),
        "candidates": int(len(tw)), "unscored_warmup": int((~zs).sum()), "cand_per_s": round(len(tw) / max(1e-9, end - lag - WARMUP_S), 2),
        "class_counts": {c: int((cls == c).sum()) for c in ("snare", "dup", "kick", "other")},
        "coverage": coverage(snares, tw), "coverage_presence": coverage(snares, pres),
        "coverage_kick": coverage(kicks, tw),
        "chance_coverage": round(1 - math.exp(-len(tw) / max(1e-9, end - lag - WARMUP_S) * 2 * TOL), 3),
        "all_candidates": prf(snares, tw), "high_band": prf(snares, hb), "high_band_p2": prf(snares, hb2),
        "highflux_q": [round(float(np.percentile(hf, q)), 6) for q in (50, 90, 99, 99.9)],
        "highflux_max": round(float(hf.max()), 6),
        "presence_per_s": round(len(pres) / max(1e-9, end), 2),
        "features": feats, "degenerate": {f: int(c) for f, c in zip(names, degenerate) if c},
        "grid": g, "bars": len(bars), "occ_human": occ_h.round(3).tolist(), "occ_high": occ_hb.round(3).tolist(),
        "high_top_match": top_slot_match(occ_hb, occ_h), "high_l1": round(l1(occ_hb, occ_h), 3),
        "rep_human": rep_forms(snares, origin, g["beat_s"], start_s, end - lag),
        "rep_high": rep_forms(hb2, origin, g["beat_s"], start_s, end - lag),   # the band events (the chip's are empty)
        "band_median_e": [round(float(np.median(fr[f"e{b}"])), 6) for b in range(NB)],
        # For later stages (refits without the harness): every scored candidate.
        "feature_names": names,
        "cand": {"t": tw.round(4).tolist(), "cls": cls.tolist(), "X": Xw.round(4).tolist(), "Z": Zw.round(3).tolist()},
        # The scored rows (inside the reviewed window after warm-up, with z values), and the whole stream of candidates
        # with z values beside them (*_full; in_w marks the scored rows in it, in order): an adaptive decision rule
        # (stage B) runs over the whole stream, as on a chip, and is scored on the window only.
        "_model": {"name": stem, "Z": Zw[zs], "y": y[zs], "t": tw[zs], "snares": snares,
                   "Z_full": Z[zf], "t_full": ct[zf], "in_w": w[zf]},
        "_model_raw": {"name": stem, "Z": Xw[zs], "y": y[zs], "t": tw[zs], "snares": snares,
                       "Z_full": X[zf], "t_full": ct[zf], "in_w": w[zf]},
        "_zs": zs,
        "_ctx": {"origin": origin, "step": step, "bars": bars, "start": start_s, "end": end - lag},
        "_fr": fr, "_ranges": ranges, "_lag": lag,   # for later stages' baselines (not written to the JSON)
        "_n": n, "_w": w,                            # the candidate frames and the window mask (stage D's refits)
    }


# --- report --------------------------------------------------------------------------------------------------


def nanmean(v) -> float:
    a = np.asarray([x for x in v if x is not None], float)
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else float("nan")


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def evaluate_score(rows: list[dict]) -> None:
    """LOTO the score and attach its per-track results to rows (in place)."""
    folds = loto([r["_model"] for r in rows])
    folds_raw = loto([r["_model_raw"] for r in rows], choose_raw)
    for r, fo, fr_ in zip(rows, folds, folds_raw):
        mr = r["_model_raw"]
        r["score_raw"] = prf(mr["snares"], mr["t"][fr_["p"] >= fr_["tau"]])
        r["score_raw"]["auroc"] = auroc(fr_["p"], mr["y"])
        m, c = r["_model"], r["_ctx"]
        ev = m["t"][fo["p"] >= fo["tau"]]
        occ = occupancy(ev, c["origin"], c["step"], c["bars"])
        occ_h = np.asarray(r["occ_human"])
        r["score"] = prf(m["snares"], ev)
        r["score"].update({"tau": fo["tau"], "lam": fo["lam"], "auroc": auroc(fo["p"], m["y"])})
        # Upper bound, uses the held-out labels: the best threshold for this track alone.
        r["score"]["oracle_tau_f"] = max(prf(m["snares"], m["t"][fo["p"] >= tau])["f"] for tau in TAUS)
        r["weights"] = dict(zip(["bias"] + r["feature_names"], np.round(fo["w"], 4).tolist()))
        r["occ_score"] = occ.round(3).tolist()
        r["score_top_match"] = top_slot_match(occ, occ_h)
        r["score_l1"] = round(l1(occ, occ_h), 3)
        r["score_at_human_top"] = round(float(occ[int(np.argmax(occ_h))]), 3)
        r["rep_score"] = rep_forms(ev, c["origin"], r["grid"]["beat_s"], c["start"], c["end"])
        p = np.full(len(r["cand"]["t"]), np.nan)
        p[r["_zs"]] = fo["p"]
        r["cand"]["p"] = [None if np.isnan(x) else round(float(x), 4) for x in p]


def report(rows: list[dict], fps: float) -> str:
    names = rows[0]["feature_names"]
    N = len(rows)
    L = ["## Snare stage A on the reviewed tracks", "",
         f"{N} complete reviews, {sum(r['snares'] for r in rows)} human snares, "
         f"{sum(r['candidates'] for r in rows)} un-biased candidates (pattern bias 0) at {fps:.0f} fps, device level.",
         "", "### Coverage ceiling (human snares with a candidate within +-50 ms)", "",
         "Lag: blinky_scoring's lag search, then re-centred on the matched offsets (refine_lag); the offsets below are "
         "after it and should sit near 0.", "",
         "| track | snares | cand/s | lag ms | snare offset ms | kick offset ms | coverage | chance | presence picker | kick coverage |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | {r['snares']} | {r['cand_per_s']} | {r['lag_ms']} | {r['offset_ms_snare']} | "
                 f"{r['offset_ms_kick']} | {f3(r['coverage'])} | {f3(r['chance_coverage'])} | "
                 f"{f3(r['coverage_presence'])} | {f3(r['coverage_kick'])} |")
    L.append(f"| **mean** | | | | | | **{f3(nanmean(r['coverage'] for r in rows))}** | "
             f"{f3(nanmean(r['chance_coverage'] for r in rows))} | {f3(nanmean(r['coverage_presence'] for r in rows))} | "
             f"{f3(nanmean(r['coverage_kick'] for r in rows))} |")
    L += ["", "### Single features: within-track AUROC, real snares against the other candidates", "",
          "Sign = tracks with AUROC > 0.5 (normalised, vs all). Sorted by distance of the normalised mean from 0.5.", "",
          "| feature | norm: all | sign | vs kick | vs other | raw: all | sign |", "|---|---|---|---|---|---|---|"]
    stats = []
    for f in names:
        a_n = [r["features"][f]["norm"]["all"] for r in rows]
        a_r = [r["features"][f]["raw"]["all"] for r in rows]
        stats.append((abs(nanmean(a_n) - 0.5), f, nanmean(a_n), sum(x > 0.5 for x in a_n if not math.isnan(x)),
                      nanmean(r["features"][f]["norm"]["vs_kick"] for r in rows),
                      nanmean(r["features"][f]["norm"]["vs_other"] for r in rows),
                      nanmean(a_r), sum(x > 0.5 for x in a_r if not math.isnan(x))))
    for _, f, an, sn, vk, vo, ar, sr in sorted(stats, reverse=True):
        L.append(f"| {f} | {f3(an)} | {sn}/{N} | {f3(vk)} | {f3(vo)} | {f3(ar)} | {sr}/{N} |")
    L += ["", "### The score: logistic, leave one track out (lambda and tau chosen inside each fold)", "",
          "High-band: the chip's RhythmSignals events (getHighFlux, delta 0.02); bands: phase 2's (1.25-8 kHz dump band "
          "flux, delta 0.02). Events per track in brackets.", "",
          "Oracle tau F: the best threshold for the track alone (uses its labels: an upper bound, not a result).", "",
          "| track | score P | R | F | oracle tau F | AUROC | tau | raw-feature score F | chip high-band F | bands P | R | F | every candidate P | F | ADTOF stock F |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s, h, b, a = r["score"], r["high_band"], r["high_band_p2"], r["all_candidates"]
        L.append(f"| {r['track']} | {f3(s['p'])} | {f3(s['r'])} | {f3(s['f'])} | {f3(s['oracle_tau_f'])} | "
                 f"{f3(s['auroc'])} | {s['tau']} | {f3(r['score_raw']['f'])} | {f3(h['f'])} ({h['n_est']}) | {f3(b['p'])} | {f3(b['r'])} | "
                 f"{f3(b['f'])} ({b['n_est']}) | {f3(a['p'])} | {f3(a['f'])} | "
                 f"{f3(ADTOF_STOCK_F.get(r['track']))} |")
    mean = lambda k, q: nanmean(r[k][q] for r in rows)  # noqa: E731
    L.append(f"| **mean** | {f3(mean('score', 'p'))} | {f3(mean('score', 'r'))} | **{f3(mean('score', 'f'))}** | "
             f"{f3(mean('score', 'oracle_tau_f'))} | {f3(mean('score', 'auroc'))} | | {f3(mean('score_raw', 'f'))} | "
             f"{f3(mean('high_band', 'f'))} | "
             f"{f3(mean('high_band_p2', 'p'))} | {f3(mean('high_band_p2', 'r'))} | **{f3(mean('high_band_p2', 'f'))}** | "
             f"{f3(mean('all_candidates', 'p'))} | **{f3(mean('all_candidates', 'f'))}** | "
             f"{f3(nanmean(ADTOF_STOCK_F.get(r['track']) for r in rows))} |")
    wmean = {k: nanmean(r["weights"][k] for r in rows) for k in ["bias"] + names}
    top = sorted(names, key=lambda k: -abs(wmean[k]))[:12]
    L += ["", "Largest mean fold weights: " + ", ".join(f"{k} {wmean[k]:+.2f}" for k in top)]
    beats = lambda k: sum(r["score"]["f"] > r[k]["f"] for r in rows)  # noqa: E731
    L += ["", f"Score F above the band events on {beats('high_band_p2')}/{N} tracks, above every candidate on "
          f"{beats('all_candidates')}/{N}."]
    L += ["", "### The pattern: 16th-slot occupancy on the human grid", "",
          "Top match: the two maps' top slots within one 16th. At human top: the share of bars in which the score puts a "
          "snare in the human top slot (a backbeat's slots 4 and 12 are near-ties, so the strict top match can miss).", "",
          "| track | human top slot (share) | score top slot (share) | top match | score at human top | L1 | "
          "bands top match | L1 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        h, s = np.asarray(r["occ_human"]), np.asarray(r["occ_score"])
        L.append(f"| {r['track']} | {int(np.argmax(h))} ({h.max():.2f}) | {int(np.argmax(s))} ({s.max():.2f}) | "
                 f"{'yes' if r['score_top_match'] else 'no'} | {r['score_at_human_top']:.2f} | {r['score_l1']:.2f} | "
                 f"{'yes' if r['high_top_match'] else 'no'} | {r['high_l1']:.2f} |")
    L.append(f"| **total / mean** | | | {sum(r['score_top_match'] for r in rows)}/{N} | "
             f"{nanmean(r['score_at_human_top'] for r in rows):.2f} | {nanmean(r['score_l1'] for r in rows):.2f} | {sum(r['high_top_match'] for r in rows)}/{N} | "
             f"{nanmean(r['high_l1'] for r in rows):.2f} |")
    L += ["", "### Snare repetition (repPred): S3 reference vs the 32-slot 16th table", "",
          "| track | human S3 inf | human table inf | human S3 8 s | human table 8 s | score S3 inf | score table inf | "
          "bands S3 inf | bands table inf |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        h, s, b = r["rep_human"], r["rep_score"], r["rep_high"]
        L.append(f"| {r['track']} | {f3(h['s3_inf']['mean'])} | {f3(h['table_inf']['mean'])} | {f3(h['s3_8']['mean'])} | "
                 f"{f3(h['table_8']['mean'])} | {f3(s['s3_inf']['mean'])} | {f3(s['table_inf']['mean'])} | "
                 f"{f3(b['s3_inf']['mean'])} | {f3(b['table_inf']['mean'])} |")
    m = lambda k, q: f3(nanmean(r[k][q]["mean"] for r in rows))  # noqa: E731
    L.append(f"| **mean** | {m('rep_human', 's3_inf')} | {m('rep_human', 'table_inf')} | {m('rep_human', 's3_8')} | "
             f"{m('rep_human', 'table_8')} | {m('rep_score', 's3_inf')} | {m('rep_score', 'table_inf')} | "
             f"{m('rep_high', 's3_inf')} | {m('rep_high', 'table_inf')} |")
    deg = {r["track"]: r["degenerate"] for r in rows if r["degenerate"]}
    if deg:
        L += ["", f"WARNING: constant features (z set to 0 where their deviation was 0): {deg}"]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in reviewed():
            r = study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp))
            rows.append(r)
            print(f"{stem:28s} snares {r['snares']:4d}  cand {r['candidates']:5d}  lag {r['lag_ms']} ms  "
                  f"coverage {r['coverage']:.3f}  high-band F {r['high_band']['f']:.3f} ({r['high_band']['n_est']} ev; "
                  f"bands {r['high_band_p2']['f']:.3f}, {r['high_band_p2']['n_est']} ev)  highflux q50/90/99/99.9 "
                  f"{r['highflux_q']}  presence/s {r['presence_per_s']}  unscored warm-up {r['unscored_warmup']}", flush=True)
    evaluate_score(rows)
    text = report(rows, a.fps)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]}))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
