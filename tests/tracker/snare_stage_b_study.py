#!/usr/bin/env python3
"""Snare stage B: a per-track decision rule, raw vs track-normalised features across playback levels, the feature
set, and the pattern from the improved events (docs/SNARE_DETECTION_RESEARCH_2026_12.md section 5, stage B and
section 7.3; reported only, nothing on the chip changes).

Built on stage A (snare_stage_a_study.py, imported, not copied): the same truth (the owner's complete reviews only,
after warm-up inside their reviewed ranges), the same un-biased candidates (every harness run goes through
S.harness_frames, i.e. --onset-pattern-bias=0), the same lag handling, the same logistic score fitted leave one
track out. What stage B adds:

  rules       per-track, causal, label-free decision rules on the held-out track's own score sequence, in place of
              the one global threshold (section 3's anchoring rules: the weights are the anchor, nothing is seeded
              from slots, no pattern or position input; R3):
                global      the fold's threshold (stage A)
                quantile    a running quantile of the track's scores (stage A's RunningQuantile)
                median_mad  running median + k x running mean absolute deviation (the adaptive-threshold form of onset
                            detection, Bello et al. 2005)
                otsu        Otsu (1979) on an exponentially forgotten histogram of the score's logit: the online
                            two-cluster split, plus a bias in logit units
                ki          Kittler & Illingworth (1986) minimum-error threshold on the same histogram
                prior_em    Saerens, Latinne & Decaestecker (2002): the track's snare prior re-estimated by EM from the
                            score distribution (online, Cappe & Moulines 2009) and the posteriors re-weighted
              Every rule's hyper-parameters are chosen inside each fold (an inner leave-one-track-out on the training
              tracks' out-of-fold scores); the held-out track's first WARM candidates use the global threshold.
  variants    the score on track-normalised features (stage A's), on raw features standardised inside the fold, on
              both together, on the level-invariant raw features (LEVEL_DEPENDENT left out), and on those plus every
              normalised feature
  levels      every reviewed track at -60, -50 (the device level) and -40 dB re the mastered file. "matched": the
              model is fitted and tested at that level; "from -50": the fold's -50 dB model and rule applied to the
              held-out track at the other level (what a venue level change does to fixed weights)
  features    stage A's plus cheap ones it missed (features_b); single-feature AUROC and sign per track; fold
              weights and their sign consistency; drop-one leave-one-track-out
  synthetic   the snare-role kit (synth.kit_track) through the harness at the three levels, scored by the final
              model (fitted on every review at -50 dB)
  pattern     16th-slot occupancy and S3 / 32-slot repPred from the chosen rule's events (stage A's functions)

    python tests/tracker/snare_stage_b_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
        [--weights-out snare_stage_b_weights.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_study as P2  # noqa: E402
import snare_stage_a_study as S  # noqa: E402
import synth  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from parallel import map_tracks  # noqa: E402
from run_tracker_eval import DEVICE_LEVEL_DB, WARMUP_S, find_ffmpeg  # noqa: E402

LEVELS = (-60.0, -50.0, -40.0)
BASE = DEVICE_LEVEL_DB
VARIANTS = ("norm", "raw", "both", "inv", "inv_both")
WARM = 16                     # held-out candidates judged by the global threshold while a rule's state fills
LOGIT_CLIP = 8.0              # scores are handled as logits in [-8, 8]
HIST_BINS = 32                # the running histogram (otsu, ki): 32 bins over the clipped logit
KIT_TOL = 0.040               # synthetic: a candidate is a class's hit within +-40 ms of it
WEIGHTS_FILE = Path(__file__).resolve().parent / "snare_stage_b_weights.json"

# --- R3: the score path sees timbre only --------------------------------------------------------------------------

# Feature names that would mean the score reads the rhythm (position in the bar or beat, the pattern, occupancy, the
# picker's bias): refused by assert_timbre_only. test_snare_stage_b.py also checks the source of the score path.
FORBIDDEN = ("slot", "phase", "bar", "beat", "grid", "occ", "pattern", "bias", "plp", "tempo", "period", "rep")
RULE_CTX_KEYS = frozenset({"tau", "pi"})   # all a rule may know besides the track's own scores


def assert_timbre_only(names: list[str]) -> None:
    bad = [n for n in names if any(f in n.lower() for f in FORBIDDEN)]
    if bad:
        raise ValueError(f"the snare score is timbre-only (R3); refused features: {bad}")


# --- features ------------------------------------------------------------------------------------------------------

BAND_HZ = (S.EDGES[:-1] + S.EDGES[1:]) / 2 * S.BIN_HZ    # band centres
TOP_BAND = 10                                            # 5-8 kHz: hats
PROM_FRAMES = 62                                         # ~1 s of frames before the candidate


def _flatness(E: np.ndarray, bands: list[int]) -> np.ndarray:
    """Geometric over arithmetic mean of the per-bin energies of `bands` (weighted by their bin counts): 1 for a flat
    spectrum, toward 0 for a peaked one."""
    w = S.WIDTHS[bands]
    e = E[:, bands] + S.EPS
    return np.exp((np.log(e) * w).sum(1) / w.sum()) / ((e * w).sum(1) / w.sum())


def _prior_mean(x: np.ndarray, n: np.ndarray, k: int = PROM_FRAMES) -> np.ndarray:
    """Mean of x over the k frames before each n (fewer at the start of the track): causal."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.maximum(0, n - k)
    return (cs[n] - cs[lo]) / np.maximum(1, n - lo)


NEW_FEATURES = ("rawflux", "top_share", "noise_vs_top_db", "band_flatness", "noise_flatness", "spread_hz", "p75_hz",
                "decay1_noise", "decay2_top", "noise_flux", "prominence_db", "noise_prominence_db")


def features_b(fr: np.ndarray, n: np.ndarray, prom_frames: int = PROM_FRAMES) -> tuple[list[str], np.ndarray]:
    """Stage A's features plus cheap ones it missed, all from the frame dump at and around the candidate frame:

      rawflux             the dump's raw flux column (stage A didn't use it)
      top_share           5-8 kHz share of the frame (hats live there)
      noise_vs_top_db     1.25-5 kHz against 5-8 kHz, dB (snare noise sits below a hat's)
      band_flatness       flatness of the 11-band envelope (noise-like vs tonal)
      noise_flatness      flatness within 1.25-5 kHz (the band-limited flatness of section 2)
      spread_hz           spectral spread around the 11-band centroid
      p75_hz              75% spectral percentile
      decay1_noise        noise band, 1 frame after against the candidate frame (dB)
      decay2_top          5-8 kHz band, 2 frames after (hats die fast)
      noise_flux          the 1.25-5 kHz band fluxes summed
      prominence_db       frame energy against the mean of the second before (dB; causal)
      noise_prominence_db the same for the noise band

    prom_frames: the frames the prominences average (PROM_FRAMES, about a second; snare stage D measures shorter
    windows for the nRF52840, SNARE_DETECTION_RESEARCH_2026_12.md 9 D.6).
    """
    names, X = S.features(fr, n)
    n = np.asarray(n, int)
    E = np.stack([fr[f"e{b}"].astype(float) for b in range(S.NB)], axis=1)
    T = E * S.WIDTHS
    F = np.stack([fr[f"f{b}"].astype(float) for b in range(S.NB)], axis=1)
    allT, noise, top = T.sum(1), T[:, S.NOISE_BANDS].sum(1), T[:, TOP_BAND]
    Tn = T[n]
    cen = (Tn * BAND_HZ).sum(1) / (Tn.sum(1) + S.EPS)
    cols = {
        "rawflux": fr["rawflux"].astype(float)[n],
        "top_share": top[n] / (allT[n] + S.EPS),
        "noise_vs_top_db": S.db(noise[n]) - S.db(top[n]),
        "band_flatness": _flatness(E[n], list(range(S.NB))),
        "noise_flatness": _flatness(E[n], S.NOISE_BANDS),
        "spread_hz": np.sqrt((Tn * (BAND_HZ[None, :] - cen[:, None]) ** 2).sum(1) / (Tn.sum(1) + S.EPS)),
        "p75_hz": S.spectral_percentile(Tn, 0.75),
        "decay1_noise": S.db(noise[n + 1]) - S.db(noise[n]),
        "decay2_top": S.db(top[n + 2]) - S.db(top[n]),
        "noise_flux": F[n][:, S.NOISE_BANDS].sum(1),
        "prominence_db": S.db(allT[n]) - S.db(_prior_mean(allT, n, prom_frames)),
        "noise_prominence_db": S.db(noise[n]) - S.db(_prior_mean(noise, n, prom_frames)),
    }
    if tuple(cols) != NEW_FEATURES:
        raise AssertionError("NEW_FEATURES must list features_b's additions in order")
    names = names + list(cols)
    assert_timbre_only(names)
    extra = np.stack([cols[k] for k in cols], axis=1) if len(n) else np.zeros((0, len(cols)))
    return names, np.hstack([X, extra])


# Features that move with the playback level, by measurement (level_shift(), CI run 47219712362: a 20 dB change moves
# each of these by 1.0-11.6 of its within-track spread, every other feature by 0.04-0.30). They are the absolute
# flux and HFC magnitudes; the onset strength, the detector activation and SuperFlux (0.08-0.16) are not among them,
# nor any dB difference, share, ratio or frequency. The report re-measures the split on every run.
LEVEL_DEPENDENT = ("flux", "bassflux", "rawflux", "highflux", "hfc", "noise_flux")


def _inv(names: list[str]) -> list[int]:
    return [j for j, n in enumerate(names) if n not in LEVEL_DEPENDENT]


def variant_matrix(X: np.ndarray, Z: np.ndarray, variant: str, names: list[str]) -> np.ndarray:
    """The score's input for a variant: norm (track-normalised), raw, both, inv (raw, level-invariant features only),
    inv_both (inv plus every normalised feature)."""
    if X.shape[1] != len(names):
        raise ValueError("names do not match the feature columns")
    inv = _inv(names)
    return {"norm": lambda: Z, "raw": lambda: X, "both": lambda: np.hstack([X, Z]), "inv": lambda: X[:, inv],
            "inv_both": lambda: np.hstack([X[:, inv], Z])}[variant]()


def variant_names(names: list[str], variant: str) -> list[str]:
    inv = [names[j] for j in _inv(names)]
    z = [f"z_{n}" for n in names]
    return {"norm": names, "raw": names, "both": names + z, "inv": inv, "inv_both": inv + z}[variant]


# --- decision rules (causal, label-free, on the track's own score sequence) ----------------------------------------


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.clip(np.log(p / (1 - p)), -LOGIT_CLIP, LOGIT_CLIP)


def _check_ctx(ctx: dict) -> None:
    extra = set(ctx) - RULE_CTX_KEYS
    if extra:
        raise ValueError(f"a decision rule sees only its scores and {sorted(RULE_CTX_KEYS)}; refused: {sorted(extra)}")


def running_quantile_thr(s: np.ndarray, level: float) -> np.ndarray:
    """thr[i]: stage A's RunningQuantile at `level` over s[:i] (the value before s[i] is taken)."""
    rq = S.RunningQuantile(level=level)
    return np.array([rq.update(float(x)) for x in s])


def median_mad_thr(s: np.ndarray, alpha: float = S.ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """(running median, running mean |s - median|) before each s[i]; the threshold is median + k x mad."""
    rq = S.RunningQuantile(level=0.5, alpha=alpha)
    med, dev = np.empty(len(s)), np.empty(len(s))
    d = w = 0.0
    for i, x in enumerate(s):
        q = rq.update(float(x))
        med[i], dev[i] = q, (d / w if w else 0.0)
        d = (1 - alpha) * d + alpha * abs(float(x) - q)
        w = (1 - alpha) * w + alpha
    return med, dev


def _otsu(h: np.ndarray, cen: np.ndarray) -> int | None:
    """Otsu: the split (after bin k) maximising the between-class variance w0 w1 (m0 - m1)^2. None if undefined."""
    w0 = np.cumsum(h)[:-1]
    tot = h.sum()
    w1 = tot - w0
    m0 = np.cumsum(h * cen)[:-1]
    m1 = (h * cen).sum() - m0
    ok = (w0 > 0) & (w1 > 0)
    if not ok.any():
        return None
    crit = np.where(ok, w0 * w1 * (np.divide(m0, w0, out=np.zeros_like(m0), where=ok)
                                   - np.divide(m1, w1, out=np.zeros_like(m1), where=ok)) ** 2, -1.0)
    return int(np.argmax(crit))


def _kittler(h: np.ndarray, cen: np.ndarray, width: float) -> int | None:
    """Kittler & Illingworth's minimum-error split: two Gaussians, J = P0 log s0 + P1 log s1 - P0 log P0 - P1 log P1
    (up to constants), minimised. Variances are floored at one bin's (width^2 / 12). None if undefined."""
    tot = h.sum()
    w0 = np.cumsum(h)[:-1]
    w1 = tot - w0
    ok = (w0 > 0) & (w1 > 0)
    if not ok.any():
        return None
    m0 = np.cumsum(h * cen)[:-1]
    m1 = (h * cen).sum() - m0
    q0 = np.cumsum(h * cen ** 2)[:-1]
    q1 = (h * cen ** 2).sum() - q0
    floor = width ** 2 / 12
    with np.errstate(divide="ignore", invalid="ignore"):
        v0 = np.maximum(q0 / w0 - (m0 / w0) ** 2, floor)
        v1 = np.maximum(q1 / w1 - (m1 / w1) ** 2, floor)
        P0, P1 = w0 / tot, w1 / tot
        J = P0 * np.log(np.sqrt(v0)) + P1 * np.log(np.sqrt(v1)) - P0 * np.log(P0) - P1 * np.log(P1)
    J = np.where(ok & np.isfinite(J), J, np.inf)
    return int(np.argmin(J))


def histogram_thr(s: np.ndarray, alpha: float, method: str = "otsu", bins: int = HIST_BINS) -> np.ndarray:
    """thr[i]: the Otsu or Kittler-Illingworth split of an exponentially forgotten histogram (each sample weight 1,
    every bin decayed by 1 - alpha per sample) of the logits s[:i] over [-LOGIT_CLIP, LOGIT_CLIP]. NaN while the
    split is undefined (fewer than two occupied bins)."""
    edges = np.linspace(-LOGIT_CLIP, LOGIT_CLIP, bins + 1)
    cen, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    h = np.zeros(bins)
    out = np.full(len(s), np.nan)
    for i, x in enumerate(s):
        k = _otsu(h, cen) if method == "otsu" else _kittler(h, cen, width)
        if k is not None:
            out[i] = edges[k + 1]
        h *= 1 - alpha
        h[int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1))] += 1
    return out


def prior_shift(s: np.ndarray, pi_train: float, alpha: float) -> np.ndarray:
    """Saerens et al. 2002, online: the track's prior pi' starts at the training prior and moves by alpha toward
    each posterior re-weighted with the current pi' (one EM step per candidate). Returns, before each s[i],
    logit(pi') - logit(pi_train): the shift that re-weighted posteriors add to the score's logit."""
    lt = math.log(pi_train / (1 - pi_train))
    pi = pi_train
    out = np.empty(len(s))
    for i, x in enumerate(s):
        shift = math.log(pi / (1 - pi)) - lt
        out[i] = shift
        padj = 1.0 / (1.0 + math.exp(-(float(x) + shift)))
        pi = min(1 - 1e-4, max(1e-4, (1 - alpha) * pi + alpha * padj))
    return out


Q_LEVELS = (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
MAD_KS = (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
H_ALPHAS = (1 / 32, 1 / 64, 1 / 128, 1 / 256)
H_BIASES = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
EM_ALPHAS = (1 / 32, 1 / 128)
EM_TAUS = tuple(np.round(np.arange(0.2, 0.81, 0.1), 2))


def _rule_global(s, ctx):
    return {(): np.full(len(s), float(logit(ctx["tau"])))}


def _rule_quantile(s, ctx):
    return {(lv,): running_quantile_thr(s, lv) for lv in Q_LEVELS}


def _rule_median_mad(s, ctx):
    med, dev = median_mad_thr(s)
    return {(k,): med + k * dev for k in MAD_KS}


def _rule_hist(method):
    def rule(s, ctx):
        out = {}
        for a in H_ALPHAS:
            base = histogram_thr(s, a, method)
            out.update({(a, b): base + b for b in H_BIASES})
        return out
    return rule


def _rule_prior_em(s, ctx):
    out = {}
    for a in EM_ALPHAS:
        sh = prior_shift(s, ctx["pi"], a)
        out.update({(a, tau): float(logit(tau)) - sh for tau in EM_TAUS})
    return out


RULES: dict[str, Callable[[np.ndarray, dict], dict]] = {
    "global": _rule_global, "quantile": _rule_quantile, "median_mad": _rule_median_mad,
    "otsu": _rule_hist("otsu"), "ki": _rule_hist("ki"), "prior_em": _rule_prior_em}


def trajectories(rule: str, p: np.ndarray, ctx: dict) -> dict[tuple, np.ndarray]:
    """Every hyper-parameter's causal threshold sequence (logit units) for the score sequence p, with the warm-up:
    the first WARM candidates, and any undefined threshold, use the global threshold ctx["tau"]."""
    _check_ctx(ctx)
    s = logit(p)
    g = float(logit(ctx["tau"]))
    out = {}
    for h, thr in RULES[rule](s, ctx).items():
        thr = np.where(np.isnan(thr), g, thr)
        thr[:WARM] = g
        out[h] = thr
    return out


def decide(p: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return logit(p) >= thr


def fast_f(dec: np.ndarray, y: np.ndarray, n_ref: int) -> float:
    """Snare F of the decisions against the one-to-one matched labels y: 2 tp / (n_ref + events), tp = decided and
    matched. A lower bound on the re-matched F (S.prf), used only to choose hyper-parameters on training tracks."""
    n = int(dec.sum())
    return 2 * int((dec & y).sum()) / (n_ref + n) if n_ref + n else float("nan")


def pick_hyper(rule: str, train: list[dict], probs: list[np.ndarray], ctx: dict) -> tuple:
    """The hyper-parameter with the best mean fast_f over the training tracks' out-of-fold scores (first on ties). A
    track with its whole candidate stream (Z_full) gets that stream's scores: the rule runs over all of it and is
    scored on its window rows (in_w) only."""
    acc: dict[tuple, list[float]] = {}
    for tr, p in zip(train, probs):
        for h, thr in trajectories(rule, p, ctx).items():
            dec = decide(p, thr)
            acc.setdefault(h, []).append(fast_f(dec[tr["in_w"]] if "Z_full" in tr else dec, tr["y"], len(tr["snares"])))
    return max(acc, key=lambda h: (np.mean(acc[h]), -list(acc).index(h)))


# --- the score: fit inside each fold ---------------------------------------------------------------------------------


def standardise(train: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.vstack([t["Z"] for t in train])
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def to_raw_scale(w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    v = w.copy()
    v[1:] = w[1:] / sd
    v[0] = w[0] - float((w[1:] * mu / sd).sum())
    return v


def choose_b(train: list[dict], std: bool, rules=tuple(RULES), lambdas=S.LAMBDAS, taus=S.TAUS) -> dict:
    """Stage A's choice (S.choose / S.choose_raw: the L2 weight and the global threshold by an inner leave-one-
    track-out, best mean snare F; std standardises each fit with its own training tracks' pooled mean and spread,
    S.fit_standardised, so no inner validation track reaches its scaler), plus each rule's hyper-parameters chosen on
    the same inner out-of-fold scores at the chosen L2 weight. Returns {"w" (raw scale), "w_std" (the final fit, on
    train standardised with all of train), "lam", "tau", "pi", "hyper": {rule: h}, "inner_f"}."""
    fit = S.fit_standardised if std else S.fit_logistic
    best, oofs = None, {}
    for lam in lambdas:
        oof, oof_rule = [], []
        for j in range(len(train)):
            rest = [t for k, t in enumerate(train) if k != j]
            w = fit(np.vstack([t["Z"] for t in rest]), np.concatenate([t["y"] for t in rest]), lam)
            oof.append(S.predict(w, train[j]["Z"]))
            # the rules' input: the whole candidate stream where the track has it (pick_hyper)
            oof_rule.append(S.predict(w, train[j]["Z_full"]) if "Z_full" in train[j] else oof[-1])
        oofs[lam] = oof_rule
        for tau in taus:
            f = S.mean_f(train, oof, tau)
            if best is None or f > best[0]:
                best = (f, lam, tau)
    f, lam, tau = best
    mu, sd = standardise(train) if std else (np.zeros(train[0]["Z"].shape[1]), np.ones(train[0]["Z"].shape[1]))
    tr = [{**t, "Z": (t["Z"] - mu) / sd} for t in train]
    w_std = S.fit_logistic(np.vstack([t["Z"] for t in tr]), np.concatenate([t["y"] for t in tr]), lam)
    pi = float(np.mean(np.concatenate([t["y"] for t in tr])))
    ctx = {"tau": float(tau), "pi": pi}
    hyper = {r: pick_hyper(r, tr, oofs[lam], ctx) for r in rules}
    return {"w": to_raw_scale(w_std, mu, sd), "w_std": w_std, "lam": lam, "tau": float(tau), "pi": pi,
            "hyper": hyper, "inner_f": f}


def loto_b(tracks: list[dict], std: bool, chooser: Callable = choose_b) -> list[dict]:
    """Outer leave-one-track-out: the held-out track never reaches the chooser."""
    return [chooser([t for j, t in enumerate(tracks) if j != k], std) for k in range(len(tracks))]


def apply_rules(model: dict, track: dict, rules=tuple(RULES)) -> dict:
    """The fold's model and rules on one held-out track: {"p", "auroc", "oracle_f", rule: prf + "events"}."""
    p = S.predict(model["w"], track["Z"])
    ctx = {"tau": model["tau"], "pi": model["pi"]}
    out = {"p": p, "auroc": S.auroc(p, track["y"]),
           "oracle_f": max(S.prf(track["snares"], track["t"][p >= tau])["f"] for tau in S.TAUS)}
    # The rules run over the whole candidate stream where the track has it (an adaptive rule's state is a running
    # detector's, warm-up and unreviewed stretches included); only the window's decisions are scored.
    full = "Z_full" in track
    pr, tr_, sel = (S.predict(model["w"], track["Z_full"]), track["t_full"], track["in_w"]) if full else (p, track["t"], None)
    for r in rules:
        thr = trajectories(r, pr, ctx)[model["hyper"][r]]
        dec = decide(pr, thr)
        ev = tr_[dec & sel] if full else tr_[dec]
        out[r] = {**S.prf(track["snares"], ev), "events": ev}
    return out


# --- one track at one level ------------------------------------------------------------------------------------------


def band_events_preport(fr: np.ndarray) -> np.ndarray:
    """Phase 2's pre-port high-band events (the picker on the 1.25-8 kHz dump band fluxes summed, delta 0.02), stage
    A's "bands" baseline, by name: phase2_study.high_events_preport once the high-band picker fix lands, the same
    computation through high_events(fr, 0.02) before it."""
    f = getattr(P2, "high_events_preport", None)
    return f(fr) if f is not None else P2.high_events(fr, 0.02)


def chip_events(fr: np.ndarray) -> tuple[np.ndarray, str]:
    """The chip's own high-band events (getHighFlux): at phase 2's fitted delta once the fix lands, else stage A's
    pre-fix delta 0.02 (no events on the reviews, section 7.2)."""
    if hasattr(P2, "high_events_preport"):
        return P2.high_events(fr, P2.DEFAULT_DELTA_H), f"chip getHighFlux, fitted delta {P2.DEFAULT_DELTA_H:g}"
    return S.high_events(fr), "chip getHighFlux, delta 0.02 (before the picker fix)"


def _windowed(ev: np.ndarray, row: dict) -> np.ndarray:
    ev = ev - row["_lag"]
    return ev[S.window_mask(ev, row["_ranges"], WARMUP_S, row["_ctx"]["end"])]


def one_track(job: tuple) -> dict:
    """Stage A's study_track at one level with features_b, plus the baselines; the frame dump is dropped."""
    stem, level, exe, fps, ffmpeg, tmp = job
    d = Path(tmp) / f"L{int(-level)}"
    d.mkdir(parents=True, exist_ok=True)
    r = S.study_track(stem, exe, fps, ffmpeg, d, level, features_b)
    fr = r.pop("_fr")
    snares = r["_model"]["snares"]
    hb = _windowed(band_events_preport(fr), r)
    ch, ch_label = chip_events(fr)
    r["base_bands"] = S.prf(snares, hb)
    r["base_chip"] = {**S.prf(snares, _windowed(ch, r)), "label": ch_label}
    r["level"] = level
    return r


# --- the synthetic kit ------------------------------------------------------------------------------------------------


def kit_candidates(exe: str, level: float, tmp: Path, fps: float = 60.0, seed: int = 0, exact: bool = False,
                   prom_frames: int = PROM_FRAMES) -> dict:
    """The snare-role kit through the harness (bias off) at `level`: candidates' features and their class (the truth
    event within KIT_TOL after removing the median latency; "none" when no truth event is that close). exact and
    prom_frames: the float32 dump and the prominence window (snare stage D)."""
    tr = synth.kit_track(seed=seed)
    pcm = tmp / f"kit{int(-level)}.pcm"
    tr.render(level).tofile(pcm)
    fr = S.harness_frames(exe, pcm, tmp, f"kit{int(-level)}", fps, exact)
    n, names, X, Z, _ = S.track_candidates(fr, lambda f, c: features_b(f, c, prom_frames))
    t = fr["t"].astype(float)[n]
    truth = [("kick", x) for x in tr.truth.kicks] + [("hat", x) for x in tr.truth.hats] + \
        [(synth.KIT_CLASSES[k], x) for k, v in tr.truth.others.items() for x in v]
    tt = np.array([x for _, x in truth])
    order = np.argsort(tt)
    tt, lab = tt[order], [truth[i][0] for i in order]
    off = S.nearest_offset(t, tt)
    lag = float(np.median(off[np.abs(off) < 0.1])) if (np.abs(off) < 0.1).any() else 0.0
    off = S.nearest_offset(t - lag, tt)
    j = np.searchsorted(tt, t - lag - off - 1e-9)
    cls = np.array([lab[min(k, len(lab) - 1)] if abs(o) <= KIT_TOL else "none" for k, o in zip(j, off)])
    ok = ~np.isnan(Z).any(axis=1) & (t - lag >= 2.0)
    return {"names": names, "X": X[ok], "Z": Z[ok], "cls": cls[ok], "t": t[ok] - lag, "lag": lag,
            "truth_counts": dict(Counter(lab))}


SNARE_LIKE = ("snare", "clap+snare")
NOT_SNARE = ("hat", "tom", "bass")


def kit_ranking(p: np.ndarray, cls: np.ndarray) -> dict:
    """Per class: count and median score; whether every snare-like class's median is above every not-snare class's;
    AUROC of snare-like against not-snare candidates."""
    med = {c: float(np.median(p[cls == c])) if (cls == c).any() else float("nan") for c in set(cls)}
    cnt = {c: int((cls == c).sum()) for c in set(cls)}
    pos = np.isin(cls, SNARE_LIKE)
    neg = np.isin(cls, NOT_SNARE)
    have = all(cnt.get(c, 0) for c in SNARE_LIKE + NOT_SNARE)
    ranked = have and min(med[c] for c in SNARE_LIKE) > max(med[c] for c in NOT_SNARE)
    return {"median": med, "count": cnt, "ranked": bool(ranked),
            "auroc": S.auroc(p[pos | neg], pos[pos | neg]) if pos.any() and neg.any() else float("nan")}


def load_weights(path: Path = WEIGHTS_FILE) -> dict:
    return json.loads(Path(path).read_text())


def score_with(weights: dict, X: np.ndarray, Z: np.ndarray, names: list[str]) -> np.ndarray:
    """The committed final model on candidates' raw (X) and normalised (Z) features."""
    if names != weights["base_feature_names"]:
        raise ValueError("feature names differ from the weights file's")
    return S.predict(np.asarray(weights["w"], float), variant_matrix(X, Z, weights["variant"], names))


# --- the study -------------------------------------------------------------------------------------------------------


def model_tracks(rows: list[dict], variant: str, drop: list[int] | None = None) -> list[dict]:
    out = []
    for r in rows:
        X, Z, names = r["_model_raw"]["Z"], r["_model"]["Z"], r["feature_names"]
        full = "Z_full" in r["_model"]
        Xf, Zf = (r["_model_raw"]["Z_full"], r["_model"]["Z_full"]) if full else (None, None)
        if drop:
            keep = [j for j in range(X.shape[1]) if j not in set(drop)]
            X, Z, names = X[:, keep], Z[:, keep], [names[j] for j in keep]
            if full:
                Xf, Zf = Xf[:, keep], Zf[:, keep]
        t = {**r["_model"], "Z": variant_matrix(X, Z, variant, names)}
        if full:
            t["Z_full"] = variant_matrix(Xf, Zf, variant, names)
        out.append(t)
    return out


def evaluate(rows_by_level: dict[float, list[dict]]) -> dict:
    """Every variant: matched at every level (fit and test at that level) and from -50 (the -50 fold models and rules
    on the held-out track at each level). Returns {variant: {"folds": [...], level: {"matched": [...], "from50":
    [...]}}} with one apply_rules result per track."""
    keys = [(v, L) for v in VARIANTS for L in rows_by_level]
    sys.stdout.flush()
    done = list(map_tracks(_matched_job, [(model_tracks(rows_by_level[L], v), v != "norm") for v, L in keys]))
    res: dict = {v: {} for v in VARIANTS}
    for (v, L), (folds, applied) in zip(keys, done):
        res[v][L] = {"matched": applied, "folds": folds}
    for v in VARIANTS:
        base = res[v][BASE]["folds"]
        for L, rows in rows_by_level.items():
            tracks = model_tracks(rows, v)
            res[v][L]["from50"] = [apply_rules(m, t) for m, t in zip(base, tracks)]
    return res


def _matched_job(job: tuple) -> tuple[list[dict], list[dict]]:
    """One variant at one level: the outer folds and their held-out results (a process-pool job)."""
    tracks, std = job
    folds = loto_b(tracks, std)
    return folds, [apply_rules(m, t) for m, t in zip(folds, tracks)]


def mean_of(xs) -> float:
    return S.nanmean(list(xs))


def summarise(res: dict) -> dict:
    """Mean F per variant, level, mode and rule; the chosen (variant, rule): best mean over the three levels of the
    from-50 held-out F (a fixed model meeting a changed level is the chip's case), oracle excluded. Picked on the
    outer held-out scores themselves, so the chosen pair's scores are optimistic; the report says so."""
    summ = {}
    for v in VARIANTS:
        for L in LEVELS:
            for mode in ("matched", "from50"):
                a = res[v][L][mode]
                summ[(v, L, mode)] = {r: mean_of(x[r]["f"] for x in a) for r in RULES} | {
                    "oracle": mean_of(x["oracle_f"] for x in a), "auroc": mean_of(x["auroc"] for x in a)}
    choice = max(((v, r) for v in VARIANTS for r in RULES),
                 key=lambda vr: np.mean([summ[(vr[0], L, "from50")][vr[1]] for L in LEVELS]))
    return {"table": summ, "variant": choice[0], "rule": choice[1]}


def fixed_chooser(lam: float, tau: float, rule: str, hyper: tuple) -> Callable[[list[dict], bool], dict]:
    """A chooser with every choice fixed (the L2 weight, the global threshold, the rule's hyper-parameters): only the
    weights are fitted, on the training tracks. For the drop-one ablation, where 50 full nested choices are too slow."""
    def chooser(train, std):
        d = train[0]["Z"].shape[1]
        mu, sd = standardise(train) if std else (np.zeros(d), np.ones(d))
        tr = [{**t, "Z": (t["Z"] - mu) / sd} for t in train]
        y = np.concatenate([t["y"] for t in tr])
        w = S.fit_logistic(np.vstack([t["Z"] for t in tr]), y, lam)
        return {"w": to_raw_scale(w, mu, sd), "tau": tau, "pi": float(np.mean(y)), "hyper": {rule: hyper}}
    return chooser


def ablation(rows: list[dict], variant: str, lam: float, tau: float, rule: str, hyper: tuple,
             names: list[str]) -> dict:
    """Drop-one leave-one-track-out at a fixed L2 weight, threshold and rule (fixed_chooser): the change in mean
    held-out within-track AUROC and rule F when each feature (both its raw and normalised column in "both") is left
    out."""
    slim = [{"_model": r["_model"], "_model_raw": r["_model_raw"], "feature_names": r["feature_names"]} for r in rows]
    sys.stdout.flush()
    got = list(map_tracks(_drop_job, [(slim, variant, drop, lam, tau, rule, hyper)
                                      for drop in [None] + [[j] for j in range(len(names))]]))
    full = got[0]
    out = {"full": {"auroc": full[0], "f": full[1]}, "drop": {}}
    for nm, (a, f) in zip(names, got[1:]):
        out["drop"][nm] = {"d_auroc": a - full[0], "d_f": f - full[1]}
    return out


def _drop_job(job: tuple) -> tuple[float, float]:
    """Mean held-out AUROC and rule F with the features `drop` left out (a process-pool job)."""
    rows, variant, drop, lam, tau, rule, hyper = job
    tracks = model_tracks(rows, variant, drop)
    folds = loto_b(tracks, variant != "norm", fixed_chooser(lam, tau, rule, hyper))
    a = [apply_rules(m, t, (rule,)) for m, t in zip(folds, tracks)]
    return mean_of(x["auroc"] for x in a), mean_of(x[rule]["f"] for x in a)


def pattern(rows: list[dict], events: list[np.ndarray]) -> list[dict]:
    """Stage A's pattern and repetition measures for one event list per track."""
    out = []
    for r, ev in zip(rows, events):
        c = r["_ctx"]
        occ = S.occupancy(ev, c["origin"], c["step"], c["bars"])
        occ_h = np.asarray(r["occ_human"])
        out.append({"top": S.top_slot_match(occ, occ_h), "l1": S.l1(occ, occ_h),
                    "at_top": float(occ[int(np.argmax(occ_h))]), "top_slot": int(np.argmax(occ)),
                    "rep": S.rep_forms(ev, c["origin"], r["grid"]["beat_s"], c["start"], c["end"])})
    return out


def level_shift(rows_by_level: dict, names: list[str]) -> dict[str, float]:
    """Per feature: mean over tracks of |median(-40 dB) - median(-60 dB)| / std(-50 dB), on every scored candidate's
    raw value (how far a 20 dB level change moves the feature, in units of its within-track spread)."""
    lo, mid, hi = (rows_by_level[L] for L in LEVELS)
    out = {}
    for j, nm in enumerate(names):
        v = []
        for a, b, c in zip(lo, mid, hi):
            xa, xb, xc = (np.asarray(r["cand"]["X"], float)[:, j] for r in (a, b, c))
            sd = xb.std()
            if sd > 0:
                v.append(abs(np.median(xc) - np.median(xa)) / sd)
        out[nm] = mean_of(v)
    return out


def f3(v) -> str:
    return S.f3(v)


def json_clean(x):
    """study.json's values: private keys ("_...") and probability vectors ("p" as an array) dropped, numpy to Python.
    S.prf's scalar precision, also "p", is kept (until 2026-12-08 every "p" was dropped, precision with it)."""
    if isinstance(x, dict):
        return {str(k): json_clean(v_) for k, v_ in x.items() if not str(k).startswith("_")
                and not (k == "p" and isinstance(v_, (list, tuple, np.ndarray)))}
    if isinstance(x, (list, tuple)):
        return [json_clean(v_) for v_ in x]
    if isinstance(x, np.ndarray):
        return x.round(4).tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def report(rows_by_level, res, summ, abl, kit, pat, final, names, fps) -> str:
    rows = rows_by_level[BASE]
    N = len(rows)
    v, rule = summ["variant"], summ["rule"]
    T = summ["table"]
    L = ["## Snare stage B on the reviewed tracks", "",
         f"{N} complete reviews, {sum(r['snares'] for r in rows)} human snares at -50 dB; un-biased candidates (pattern "
         f"bias 0) at {fps:.0f} fps; {len(names)} features. Levels -60/-50/-40 dB re the mastered file "
         f"(candidates per level: " + ", ".join(f"{L_:.0f} dB {sum(r['candidates'] for r in rows_by_level[L_])}"
                                                for L_ in LEVELS) + ").", "",
         f"Chosen by the mean over levels of the from-50 held-out F: **variant {v}, rule {rule}**. The variant and "
         "rule are picked on the same held-out scores reported for them below, so the chosen pair's numbers are "
         "optimistic (selection on the test folds); every other choice is made inside the fold.", "",
         "### Decision rules, mean held-out snare F (every hyper-parameter chosen inside the fold)", "",
         "| variant | level | mode | " + " | ".join(RULES) + " | oracle tau | AUROC |",
         "|---|---|---|" + "---|" * (len(RULES) + 2)]
    for vv in VARIANTS:
        for L_ in LEVELS:
            for mode in ("matched", "from50"):
                if L_ == BASE and mode == "from50":
                    continue
                t = T[(vv, L_, mode)]
                L.append(f"| {vv} | {L_:.0f} | {mode} | " + " | ".join(f3(t[r]) for r in RULES) +
                         f" | {f3(t['oracle'])} | {f3(t['auroc'])} |")
    L += ["", "### Fixed weights meeting a level change (from -50: mean over -60/-50/-40 dB, and the worst level)", "",
          "| variant | " + " | ".join(f"{r} mean / worst" for r in RULES) + " |", "|---|" + "---|" * len(RULES)]
    for vv in VARIANTS:
        L.append(f"| {vv} | " + " | ".join(
            f"{f3(np.mean([T[(vv, L_, 'from50')][r] for L_ in LEVELS]))} / "
            f"{f3(min(T[(vv, L_, 'from50')][r] for L_ in LEVELS))}" for r in RULES) + " |")
    a = res[v][BASE]["matched"]
    L += ["", f"### Per track at -50 dB, variant {v} (held out)", "",
          "| track | snare share | AUROC | " + " | ".join(RULES) + " | oracle tau | bands (pre-port) | chip |",
          "|---|---|---|" + "---|" * (len(RULES) + 3)]
    for r, x in zip(rows, a):
        share = float(np.mean(r["_model"]["y"]))
        L.append(f"| {r['track']} | {share:.2f} | {f3(x['auroc'])} | " + " | ".join(f3(x[q]['f']) for q in RULES) +
                 f" | {f3(x['oracle_f'])} | {f3(r['base_bands']['f'])} | {f3(r['base_chip']['f'])} ({r['base_chip']['n_est']}) |")
    L.append("| **mean** | | " + f3(mean_of(x['auroc'] for x in a)) + " | " +
             " | ".join(f"**{f3(mean_of(x[q]['f'] for x in a))}**" for q in RULES) +
             f" | {f3(mean_of(x['oracle_f'] for x in a))} | {f3(mean_of(r['base_bands']['f'] for r in rows))} | "
             f"{f3(mean_of(r['base_chip']['f'] for r in rows))} |")
    L += ["", f"Chip baseline: {rows[0]['base_chip']['label']}."]
    hy = Counter(str(m["hyper"][rule]) for m in res[v][BASE]["folds"])
    L += ["", f"Fold hyper-parameters of {rule} at -50 ({v}): {dict(hy)}; fold global tau: "
          f"{dict(Counter(m['tau'] for m in res[v][BASE]['folds']))}; lambda: "
          f"{dict(Counter(m['lam'] for m in res[v][BASE]['folds']))}"]
    a2 = res[v][BASE]["matched"]
    L += ["", f"{rule} vs global per track at -50 ({v}): better on "
          f"{sum(x[rule]['f'] > x['global']['f'] + 1e-9 for x in a2)}, worse on "
          f"{sum(x[rule]['f'] < x['global']['f'] - 1e-9 for x in a2)} of {N}; P/R mean {rule} "
          f"{f3(mean_of(x[rule]['p'] for x in a2))}/{f3(mean_of(x[rule]['r'] for x in a2))}, global "
          f"{f3(mean_of(x['global']['p'] for x in a2))}/{f3(mean_of(x['global']['r'] for x in a2))}"]
    # levels per track for the chosen rule
    L += ["", f"### Levels: {rule} F per track, every variant (matched / from -50)", "",
          "| track | " + " | ".join(f"{vv} {L_:.0f}" for vv in VARIANTS for L_ in LEVELS) + " |",
          "|---|" + "---|" * (len(VARIANTS) * len(LEVELS))]
    for i, r in enumerate(rows):
        cells = []
        for vv in VARIANTS:
            for L_ in LEVELS:
                m = res[vv][L_]["matched"][i][rule]["f"]
                f50 = res[vv][L_]["from50"][i][rule]["f"]
                cells.append(f3(m) if L_ == BASE else f"{f3(m)} / {f3(f50)}")
        L.append(f"| {r['track']} | " + " | ".join(cells) + " |")
    L += ["", "Baselines per level (mean F): " + "; ".join(
        f"{L_:.0f} dB bands {f3(mean_of(r['base_bands']['f'] for r in rows_by_level[L_]))}, chip "
        f"{f3(mean_of(r['base_chip']['f'] for r in rows_by_level[L_]))}, coverage "
        f"{f3(mean_of(r['coverage'] for r in rows_by_level[L_]))}" for L_ in LEVELS)]
    # features
    L += ["", "### Features at -50 dB", "",
          "Single-feature within-track AUROC (raw), real snares against every other candidate; sign = tracks above 0.5. "
          "Fold weights: mean standardised weight over the folds of the chosen variant (raw/normalised column) and the "
          "folds with its sign. "
          "Drop-one: change in mean held-out AUROC and rule F when the feature is left out (fixed lambda and rule "
          "hyper-parameters; negative = the feature helps). Level shift: mean over tracks of |median at -40 dB - "
          "median at -60 dB| over the track's spread at -50 dB (raw values; * = in LEVEL_DEPENDENT).", "",
          "| feature | AUROC | sign | fold weight | same sign | drop-one dAUROC | dF | level shift |",
          "|---|---|---|---|---|---|---|---|"]
    shift = level_shift(rows_by_level, names)
    folds = res[v][BASE]["folds"]
    vn = variant_names(names, v)
    W = np.array([m["w_std"][1:] for m in folds])
    for j, nm in enumerate(names):
        au = [r["features"][nm]["raw"]["all"] for r in rows]
        cols = [k for k, x in enumerate(vn) if x in (nm, f"z_{nm}")]
        wm = [W[:, k].mean() for k in cols]
        ss = [int((np.sign(W[:, k]) == np.sign(W[:, k].mean())).sum()) for k in cols]
        d = abl["drop"][nm]
        L.append(f"| {nm} | {f3(mean_of(au))} | {sum(x > 0.5 for x in au if not math.isnan(x))}/{N} | "
                 + "/".join(f"{x:+.2f}" for x in wm) + " | " + "/".join(f"{x}" for x in ss) +
                 f" | {d['d_auroc']:+.4f} | {d['d_f']:+.4f} | {shift[nm]:.2f}{'*' if nm in LEVEL_DEPENDENT else ''} |")
    helps = [nm for nm in names if abl["drop"][nm]["d_auroc"] < 0 or abl["drop"][nm]["d_f"] < 0]
    L += ["", f"Drop-one base: AUROC {f3(abl['full']['auroc'])}, F {f3(abl['full']['f'])}. Features whose removal "
          f"lowers held-out AUROC or F ({len(helps)}/{len(names)}): {', '.join(helps)}"]
    if "kept" in abl:
        L += [f"Kept set ({len(helps)} features), full leave-one-track-out with the rule: mean F "
              f"{f3(abl['kept']['f'])} (all features {f3(abl['kept']['f_all'])}); AUROC {f3(abl['kept']['auroc'])}. "
              "The set was chosen on the same held-out tracks, so this is optimistic."]
    if "stage_a_check" in abl:
        c = abl["stage_a_check"]
        L += [f"Check: stage A's features only, global threshold: normalised {f3(c['norm'])}, raw {f3(c['raw'])} (stage A's "
              "run 47205365857: 0.479 and 0.552)."]
    # pattern
    g = pattern(rows, [x["global"]["events"] for x in res[v][BASE]["matched"]])
    L += ["", f"### Pattern and repetition at -50 dB ({v})", "",
          "| track | human top (share) | events | top match global / " + rule + " | at human top | L1 | S3 repPred inf | "
          "table inf |", "|---|---|---|---|---|---|---|---|"]
    for r, x, pg, pr in zip(rows, res[v][BASE]["matched"], g, pat):
        h = np.asarray(r["occ_human"])
        L.append(f"| {r['track']} | {int(np.argmax(h))} ({h.max():.2f}) | {x[rule]['n_est']} | "
                 f"{'yes' if pg['top'] else 'no'} / {'yes' if pr['top'] else 'no'} | {pg['at_top']:.2f} / {pr['at_top']:.2f} | "
                 f"{pg['l1']:.2f} / {pr['l1']:.2f} | {f3(pg['rep']['s3_inf']['mean'])} / {f3(pr['rep']['s3_inf']['mean'])} | "
                 f"{f3(pg['rep']['table_inf']['mean'])} / {f3(pr['rep']['table_inf']['mean'])} |")
    m = lambda P, k: mean_of(x[k] for x in P)  # noqa: E731
    mr = lambda P, k: mean_of(x["rep"][k]["mean"] for x in P)  # noqa: E731
    L.append(f"| **total / mean** | | | {sum(x['top'] for x in g)} / {sum(x['top'] for x in pat)} of {N} | "
             f"{m(g, 'at_top'):.2f} / {m(pat, 'at_top'):.2f} | {m(g, 'l1'):.2f} / {m(pat, 'l1'):.2f} | "
             f"{f3(mr(g, 's3_inf'))} / {f3(mr(pat, 's3_inf'))} | {f3(mr(g, 'table_inf'))} / {f3(mr(pat, 'table_inf'))} |")
    L.append(f"Human snares: S3 inf {f3(mean_of(r['rep_human']['s3_inf']['mean'] for r in rows))}, table inf "
             f"{f3(mean_of(r['rep_human']['table_inf']['mean'] for r in rows))}.")
    # synthetic
    L += ["", "### Synthetic snare-role kit (final model, -50 dB fit on every review)", "",
          f"Final model: variant {final['variant']}, lambda {final['lam']}, tau {final['tau']}, rule {final['rule']} "
          f"{final['hyper']}.", "",
          "| level | " + " | ".join(f"{c} n / median p" for c in SNARE_LIKE + ("clap",) + NOT_SNARE + ("kick",)) +
          " | AUROC snare-like vs hat/tom/bass | ranked | events by class (rule) |",
          "|---|" + "---|" * (len(SNARE_LIKE) + len(NOT_SNARE) + 2) + "---|---|---|"]
    for L_, k in kit.items():
        rk = k["ranking"]
        L.append(f"| {L_:.0f} | " + " | ".join(f"{rk['count'].get(c, 0)} / {f3(rk['median'].get(c))}"
                                                 for c in SNARE_LIKE + ("clap",) + NOT_SNARE + ("kick",)) +
                 f" | {f3(rk['auroc'])} | {'yes' if rk['ranked'] else 'NO'} | {k['events_by_class']} |")
    return "\n".join(L)


def final_model(rows: list[dict], variant: str, rule: str, names: list[str]) -> dict:
    """The model a chip would carry: chosen on every review at -50 dB (the same inner choice as each fold)."""
    m = choose_b(model_tracks(rows, variant), variant != "norm")
    return {"variant": variant, "rule": rule, "hyper": list(m["hyper"][rule]), "lam": m["lam"], "tau": m["tau"],
            "pi": m["pi"], "w": [round(float(x), 8) for x in m["w"]], "base_feature_names": names,
            "feature_names": variant_names(names, variant), "level_db": BASE,
            "normalise": {"alpha": S.ALPHA, "anchor_q": S.ANCHOR_Q, "q_step": S.Q_STEP, "mad_scale": S.MAD_SCALE,
                          "z_clip": S.Z_CLIP, "min_seen": S.MIN_SEEN}, "warm": WARM, "hist_bins": HIST_BINS,
            "logit_clip": LOGIT_CLIP}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--weights-out", type=Path)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = reviewed()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(s, L, a.harness, a.fps, ffmpeg, tmp) for L in LEVELS for s in stems]
        sys.stdout.flush()
        out = list(map_tracks(one_track, jobs))
        rows_by_level = {L: [r for r in out if r["level"] == L] for L in LEVELS}
        for r in out:
            print(f"{r['level']:.0f} dB {r['track']:28s} snares {r['snares']:4d} cand {r['candidates']:5d} lag "
                  f"{r['lag_ms']} ms coverage {r['coverage']:.3f} bands F {r['base_bands']['f']:.3f} chip F "
                  f"{r['base_chip']['f']:.3f} ({r['base_chip']['n_est']})", flush=True)
        names = rows_by_level[BASE][0]["feature_names"]
        res = evaluate(rows_by_level)
        summ = summarise(res)
        v, rule = summ["variant"], summ["rule"]
        folds = res[v][BASE]["folds"]
        lam = Counter(m["lam"] for m in folds).most_common(1)[0][0]
        tau = Counter(m["tau"] for m in folds).most_common(1)[0][0]
        hyper = Counter(m["hyper"][rule] for m in folds).most_common(1)[0][0]
        rows = rows_by_level[BASE]
        abl = ablation(rows, v, lam, tau, rule, hyper, names)
        helps = [j for j, nm in enumerate(names) if abl["drop"][nm]["d_auroc"] < 0 or abl["drop"][nm]["d_f"] < 0]
        if 0 < len(helps) < len(names):
            drop = [j for j in range(len(names)) if j not in helps]
            tracks = model_tracks(rows, v, drop)
            ap_ = [apply_rules(m, t) for m, t in zip(loto_b(tracks, v != "norm"), tracks)]
            abl["kept"] = {"f": mean_of(x[rule]["f"] for x in ap_), "auroc": mean_of(x["auroc"] for x in ap_),
                           "f_all": mean_of(x[rule]["f"] for x in res[v][BASE]["matched"])}
        # Independent check of the pipeline: stage A's 38 features only, global threshold, should reproduce stage A's
        # run (47205365857: normalised 0.479, raw 0.552) on the same candidates.
        new = [j for j, nm in enumerate(names) if nm in NEW_FEATURES]
        abl["stage_a_check"] = {}
        for vv in ("norm", "raw"):
            tracks = model_tracks(rows, vv, new)
            ap_ = [apply_rules(m, t, ("global",)) for m, t in
                   zip(loto_b(tracks, vv != "norm", lambda tr, std: choose_b(tr, std, ("global",))), tracks)]
            abl["stage_a_check"][vv] = mean_of(x["global"]["f"] for x in ap_)
        print("ablation: done", flush=True)
        pat = pattern(rows, [x[rule]["events"] for x in res[v][BASE]["matched"]])
        final = final_model(rows, v, rule, names)
        kit = {}
        for L in LEVELS:
            k = kit_candidates(a.harness, L, Path(tmp), a.fps)
            p = S.predict(np.asarray(final["w"]), variant_matrix(k["X"], k["Z"], v, k["names"]))
            thr = trajectories(rule, p, {"tau": final["tau"], "pi": final["pi"]})[tuple(final["hyper"])]
            dec = decide(p, thr)
            kit[L] = {"ranking": kit_ranking(p, k["cls"]), "lag": k["lag"], "truth": k["truth_counts"],
                      "events_by_class": dict(Counter(k["cls"][dec].tolist())),
                      "global_by_class": dict(Counter(k["cls"][p >= final["tau"]].tolist()))}
    text = report(rows_by_level, res, summ, abl, kit, pat, final, names, a.fps)
    print("\n" + text)
    if a.weights_out:
        a.weights_out.write_text(json.dumps(final, indent=1) + "\n")
    if a.json:
        tab = {f"{k[0]}|{k[1]:.0f}|{k[2]}": val for k, val in summ["table"].items()}
        per = {vv: {f"{L_:.0f}": {mode: [{q: (x[q] if not isinstance(x[q], dict) else
                                               {kk: vv_ for kk, vv_ in x[q].items() if kk != "events"})
                                           for q in x if q != "p"} for x in res[vv][L_][mode]]
                                    for mode in ("matched", "from50")} for L_ in LEVELS} for vv in VARIANTS}
        a.json.write_text(json.dumps(json_clean({
            "choice": {"variant": v, "rule": rule}, "summary": tab, "per_track": per, "ablation": abl,
            "pattern": pat, "kit": {f"{L_:.0f}": k for L_, k in kit.items()}, "final": final,
            "tracks": [{k: r[k] for k in ("track", "level", "snares", "candidates", "coverage", "lag_ms",
                                          "base_bands", "base_chip", "class_counts")} for r in out]})))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
