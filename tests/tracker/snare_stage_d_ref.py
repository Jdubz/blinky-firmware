"""Snare stage D reference: the chip's snare score, frame by frame (SNARE_DETECTION_RESEARCH_2026_12.md section 9).

Written from the design (D.2-D.6), in float64, in the chip's order. It is the second implementation of the score
beside the vectorised study code (snare_stage_a_study.features / normalise, snare_stage_b_study.features_b /
variant_matrix): the two must agree on any frame dump (test_snare_stage_d.py), and the C++ must agree with this one
(L3, the firmware PR). It imports nothing from the studies, so a fault in one isn't copied into the other.

What it models (the chip's way of computing the stage B score):
  candidates   the first frame of each run of pulses (D.2; the chip's un-biased shadow picker), frames >= 2
  timing       decided 2 frames late (D.3): at the candidate frame n the 42 features that need only frames n-1 and n
               (and the prominence windows before n) are computed, their z values taken from the normaliser's state
               before the candidate, their part of the logit summed and their normaliser entries updated; at n+1 the
               attack maxima and the noise level; at n+2 the 8 delayed features, their z values, the rest of the
               logit, the normaliser's shared weights, the decision. One pending slot: a candidate at n+2 starts after
               the old one is finished
  normaliser   stage A's anchored normalisation (running 75th-percentile of strength, anchored mean, MAD), split per
               feature as above; it runs from the first frame on
  prominence   the mean of allT and of the noise band over the k frames before n (fewer at the start), from rings
  decision     p = sigmoid(logit); event iff p >= tau (the committed global rule)
  new track    restarts (the chip's new-track signals, frames on RhythmSignals' clock, the harness's --snare-restarts):
               the normaliser starts afresh, warm-up included, at the first candidate whose frame (the dump's sframe)
               is after a signal; a candidate pending at the signal finishes on the old state (2026-12-07)
  variants     the nRF52840's trims (D.6): which features are normalised, which prominence rings, their length

Inputs: one frame-dump row per spectral frame (structured array: e0-e10, f0-f10, the globals, a pulse column).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --- constants (the design's; test_snare_stage_d.py checks them against the studies') -------------------------------

EDGES = (1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128)     # the frame dump's 11 bands, FFT bins of 62.5 Hz
NB = 11
WIDTHS = tuple(float(EDGES[b + 1] - EDGES[b]) for b in range(NB))
BIN_HZ = 62.5
BAND_HZ = tuple((EDGES[b] + EDGES[b + 1]) / 2 * BIN_HZ for b in range(NB))
NOISE = (6, 7, 8, 9)       # 1.25-5 kHz
BODY = (1, 2)              # 187.5-437.5 Hz
LOW = (0,)
TOP = 10                   # 5-8 kHz
EPS = 1e-5
PROM_FRAMES = 62
GLOBALS = ("act", "superflux", "flux", "bassflux", "highflux", "hfc", "flat", "crest", "cent", "roll")

# The 50 base features in stage B's order (snare_stage_b_weights.json "base_feature_names").
BASE_FEATURES = (
    ("strength",) + GLOBALS + ("attack1", "attack2") + tuple(f"attack1_b{b}" for b in range(NB)) +
    ("noise_attack1", "noise_attack2", "body_rise1", "body_rise2", "body_x_noise", "noise_share", "body_share",
     "low_share", "noise_flux_share", "p25_hz", "p50_hz", "decay2_noise", "decay2_body", "noise_outlasts_body",
     "rawflux", "top_share", "noise_vs_top_db", "band_flatness", "noise_flatness", "spread_hz", "p75_hz",
     "decay1_noise", "decay2_top", "noise_flux", "prominence_db", "noise_prominence_db"))
# Known only at n+1 or n+2 (D.3).
DELAYED = ("attack2", "noise_attack2", "body_rise2", "decay2_noise", "decay2_body", "noise_outlasts_body",
           "decay1_noise", "decay2_top")
# Absolute magnitudes: left out of the raw half, kept normalised (stage B's LEVEL_DEPENDENT, section 8.2).
LEVEL_DEPENDENT = ("flux", "bassflux", "rawflux", "highflux", "hfc", "noise_flux")
PROMINENCES = ("prominence_db", "noise_prominence_db")

# --- RAM model (D.5): sizeof(SnareScoreT<config>) as SnareScore.h lays it out (no pointers, so the host's layout is the
# nRF52840's). tests/unit/test_snare_score.cpp holds sizeof to this formula for several configurations, and
# test_snare_stage_d.py holds these constants to the C++ test's. An empty array still takes one element. -------------
BYTES_FIXED = 172          # the previous frame's bands, the ring indices, the normaliser's shared state, the pending
#                            candidate, outputs and counters
BYTES_PER_RING_FRAME = 4   # one float per frame per ring
BYTES_PER_Z = 8            # anchor mean and MAD per normalised feature


@dataclass(frozen=True)
class Variant:
    """A score configuration (D.6). z: which features are normalised ("all", "level6", "none"); ring: which
    prominence rings ("both", "noise", "none"); k: their length in frames."""
    z: str = "all"
    ring: str = "both"
    k: int = PROM_FRAMES

    def __post_init__(self):
        if self.z not in ("all", "level6", "none") or self.ring not in ("both", "noise", "none"):
            raise ValueError(f"unknown variant {self}")
        if (self.ring == "none") != (self.k == 0):
            raise ValueError("k is 0 exactly when there are no rings")

    @property
    def name(self) -> str:
        return f"z-{self.z}_ring-{self.ring}{self.k if self.k else ''}"

    def dropped(self) -> tuple[str, ...]:
        """Base features this variant doesn't compute (their prominence ring isn't kept)."""
        return {"both": (), "noise": ("prominence_db",), "none": PROMINENCES}[self.ring]

    def raw_names(self) -> list[str]:
        return [f for f in BASE_FEATURES if f not in LEVEL_DEPENDENT and f not in self.dropped()]

    def z_names(self) -> list[str]:
        keep = {"all": BASE_FEATURES, "level6": LEVEL_DEPENDENT, "none": ()}[self.z]
        return [f for f in BASE_FEATURES if f in keep and f not in self.dropped()]

    def columns(self) -> list[str]:
        """The score's input columns, in the weights' order: the raw half, then z_ of the normalised features."""
        return self.raw_names() + [f"z_{f}" for f in self.z_names()]

    def ram(self) -> int:
        k_all = self.k if self.ring == "both" else 0
        k_noise = self.k if self.ring != "none" else 0
        return (BYTES_FIXED + BYTES_PER_RING_FRAME * (max(k_all, 1) + max(k_noise, 1)) +
                BYTES_PER_Z * max(len(self.z_names()), 1))


FULL = Variant()
# D.6's 15 combinations.
TRIMS = tuple(Variant(z, ring, k) for z in ("all", "level6", "none")
              for ring, k in (("both", 62), ("both", 31), ("both", 16), ("noise", 62), ("none", 0)))


# --- small helpers (scalar, the chip's arithmetic in float64) ----------------------------------------------------------


def db(x: float) -> float:
    return 20.0 * math.log10(x + EPS)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def percentile_hz(T: list[float], q: float) -> float:
    """The frequency below which a share q of the band totals lies, linear within a band; the lowest edge when the
    frame is empty."""
    total = sum(T)
    target = q * total
    cum = 0.0
    for b in range(NB):
        below = cum
        cum += T[b]
        if cum >= target:
            frac = (target - below) / T[b] if T[b] > 0 else 0.0
            frac = min(1.0, max(0.0, frac))
            return EDGES[b] * BIN_HZ + frac * (EDGES[b + 1] - EDGES[b]) * BIN_HZ
    return EDGES[NB - 1] * BIN_HZ + (EDGES[NB] - EDGES[NB - 1]) * BIN_HZ   # unreachable for finite inputs


def flatness(E: list[float], bands) -> float:
    """Geometric over arithmetic mean of the per-bin energies of `bands`, weighted by their bin counts."""
    w = [WIDTHS[b] for b in bands]
    sw = sum(w)
    lg = sum(math.log(E[b] + EPS) * wb for b, wb in zip(bands, w)) / sw
    ar = sum((E[b] + EPS) * wb for b, wb in zip(bands, w)) / sw
    return math.exp(lg) / ar


# --- the normaliser (stage A's normalise, split per feature as the chip runs it) --------------------------------------


class Normaliser:
    """Per feature: anchor mean (acc / accw) and MAD (mad / madw); shared: accw, madw, the strength quantile and the
    candidate count. begin() takes a candidate's strength (the quantile, the anchor flag); z() and learn() handle one
    feature with the state before the candidate; end() updates the shared weights."""

    def __init__(self, names, alpha: float, anchor_q: float, q_step: float, mad_scale: float, z_clip: float,
                 min_seen: int):
        self.alpha, self.level, self.step, self.scale, self.clip, self.min_seen = \
            alpha, anchor_q, q_step, mad_scale, z_clip, min_seen
        self.acc = {f: 0.0 for f in names}
        self.mad = {f: 0.0 for f in names}
        self.accw = self.madw = 0.0
        self.q: float | None = None
        self.qdev = self.qw = 0.0
        self.seen = 0
        self._anchor = False

    def begin(self, s: float) -> bool:
        """A candidate of strength s: updates the quantile (stage A's RunningQuantile), fixes its anchor flag. Returns
        whether it gets z values (min_seen candidates seen before it)."""
        if self.q is None:
            self.q = s
        q = self.q
        self.qdev = (1 - self.alpha) * self.qdev + self.alpha * abs(s - q)
        self.qw = (1 - self.alpha) * self.qw + self.alpha
        self.q = q + self.step * (self.qdev / self.qw) * (self.level - (1.0 if s < q else 0.0))
        self._anchor = s >= q
        return self.seen >= self.min_seen

    def scale_of(self, f: str) -> float:
        """The z denominator for f before the candidate (0: z is 0). The L3 comparison uses it to recognise a constant
        feature, whose rounding-sized MAD makes z depend on float precision."""
        return self.mad[f] / self.madw * self.scale if self.madw > 0 else 0.0

    def z(self, f: str, x: float) -> float:
        mean = self.acc[f] / self.accw if self.accw > 0 else 0.0
        m = self.scale_of(f)
        z = (x - mean) / m if m > 0 else 0.0
        return min(self.clip, max(-self.clip, z))

    def learn(self, f: str, x: float) -> None:
        if self.accw > 0:
            self.mad[f] = (1 - self.alpha) * self.mad[f] + self.alpha * abs(x - self.acc[f] / self.accw)
        if self._anchor:
            self.acc[f] = (1 - self.alpha) * self.acc[f] + self.alpha * x

    def end(self) -> None:
        if self.accw > 0:
            self.madw = (1 - self.alpha) * self.madw + self.alpha
        if self._anchor:
            self.accw = (1 - self.alpha) * self.accw + self.alpha
        self.seen += 1


# --- the score ------------------------------------------------------------------------------------------------------


class SnareRef:
    """The chip's snare score on a stream of frame-dump rows. weights: a weights file's dict (stage B's format; its
    "feature_names" must equal variant.columns()). pulse: the column the candidates come from ("pulse" in a run with
    the bias off, "upulse" for the chip's shadow picker at any bias)."""

    def __init__(self, weights: dict, variant: Variant = FULL, pulse: str = "pulse", restarts=()):
        if list(weights["feature_names"]) != variant.columns():
            raise ValueError("the weights' feature names are not this variant's columns")
        w = [float(x) for x in weights["w"]]
        self.bias, self.w = w[0], dict(zip(variant.columns(), w[1:]))
        self.tau = float(weights["tau"])
        nz = weights["normalise"]
        self._norm_args = (variant.z_names(), nz["alpha"], nz["anchor_q"], nz["q_step"], nz["mad_scale"],
                           nz["z_clip"], nz["min_seen"])
        self.norm = Normaliser(*self._norm_args)
        self.restarts = sorted(int(f) for f in restarts)   # new-track signals not yet taken
        self.restarted = 0
        self.v, self.pulse = variant, pulse
        self.raw = set(variant.raw_names())
        self.zset = set(variant.z_names())
        self.frame = -1
        self.prev_T: list[float] | None = None
        self.prev_pulse = 0.0
        self.ring_all: list[float] = []       # the newest k frames' allT and noise, oldest first
        self.ring_noise: list[float] = []
        self.pending: dict | None = None
        self.out: list[dict] = []
        self.candidates = 0

    # one frame
    def step(self, row) -> dict | None:
        """Take one frame-dump row; returns the candidate decided at this frame, if any. The old candidate is advanced
        (or finished) before a new one can start, and the rings take this frame after the new one's features."""
        self.frame += 1
        n = self.frame
        E = [float(row[f"e{b}"]) for b in range(NB)]
        T = [E[b] * WIDTHS[b] for b in range(NB)]
        frame = {"row": row, "n": n, "E": E, "T": T, "allT": sum(T), "noise": sum(T[b] for b in NOISE),
                 "body": sum(T[b] for b in BODY), "top": T[TOP], "pulse": float(row[self.pulse])}
        decided = self._advance(frame)
        self._maybe_start(frame)
        self.prev_pulse = frame["pulse"]
        self.prev_T = T
        self._push(frame["allT"], frame["noise"])
        if decided is not None:
            self.out.append(decided)
        return decided

    def _advance(self, fr: dict) -> dict | None:
        p = self.pending
        if p is None:
            return None
        if p["stage"] == 1:                            # n = candidate + 1
            p["max_all"], p["max_noise"], p["max_body"] = (max(p["d_all"], db(fr["allT"])),
                                                           max(p["d_noise"], db(fr["noise"])),
                                                           max(p["d_body"], db(fr["body"])))
            p["d_noise1"] = db(fr["noise"])
            p["stage"] = 2
            return None
        self.pending = None                            # n = candidate + 2: finish
        return self._finish(p, db(fr["noise"]), db(fr["body"]), db(fr["top"]))

    def _is_candidate(self, pulse: float, n: int) -> bool:
        """The first frame of a run of pulses, with a frame before it (the chip's frames >= 2)."""
        return pulse > 0 and not self.prev_pulse > 0 and n >= 2 and self.prev_T is not None

    def _maybe_start(self, fr: dict) -> None:
        if not self._is_candidate(fr["pulse"], fr["n"]):
            return
        if self.pending is not None:
            raise AssertionError("a candidate arrived while one was pending (candidates are >= 2 frames apart)")
        self._start(fr["row"], fr["n"], fr["pulse"], fr["E"], fr["T"], fr["allT"], fr["noise"], fr["body"], fr["top"])

    def _push(self, allT: float, noise: float) -> None:
        k = self.v.k
        if k:
            self.ring_all.append(allT)
            self.ring_noise.append(noise)
            if len(self.ring_all) > k:
                self.ring_all.pop(0)
                self.ring_noise.pop(0)

    def _prom_means(self) -> tuple[float, float]:
        """The means of allT and of the noise band over the ring: the k frames before the candidate (fewer at the
        start; 0 with none, as the study's prior mean)."""
        m = len(self.ring_all)
        return sum(self.ring_all) / max(1, m), sum(self.ring_noise) / max(1, m)

    def run(self, fr) -> list[dict]:
        for row in fr:
            self.step(row)
        return self.out

    # candidate frame n
    def _start(self, row, n, s, E, T, allT, noise, body, top):
        if self.restarts and int(row["sframe"]) > self.restarts[0]:   # a new track before this candidate
            while self.restarts and int(row["sframe"]) > self.restarts[0]:
                self.restarts.pop(0)
            self.norm = Normaliser(*self._norm_args)
            self.restarted += 1
        P = self.prev_T
        pall, pnoise, pbody = sum(P), sum(P[b] for b in NOISE), sum(P[b] for b in BODY)
        low = sum(T[b] for b in LOW)
        x: dict[str, float] = {"strength": s}
        for g in GLOBALS:
            x[g] = float(row[g])
        x["rawflux"] = float(row["rawflux"])
        x["attack1"] = db(allT) - db(pall)
        for b in range(NB):
            x[f"attack1_b{b}"] = db(T[b]) - db(P[b])
        x["noise_attack1"] = db(noise) - db(pnoise)
        x["body_rise1"] = db(body) - db(pbody)
        x["body_x_noise"] = min(x["body_rise1"], x["noise_attack1"])
        x["noise_share"] = noise / (allT + EPS)
        x["body_share"] = body / (allT + EPS)
        x["low_share"] = low / (allT + EPS)
        F = [float(row[f"f{b}"]) for b in range(NB)]
        fn = sum(F[b] for b in NOISE)
        x["noise_flux_share"] = fn / (sum(F) + EPS)
        x["noise_flux"] = fn
        x["p25_hz"], x["p50_hz"], x["p75_hz"] = (percentile_hz(T, q) for q in (0.25, 0.5, 0.75))
        x["top_share"] = top / (allT + EPS)
        x["noise_vs_top_db"] = db(noise) - db(top)
        x["band_flatness"] = flatness(E, range(NB))
        x["noise_flatness"] = flatness(E, NOISE)
        tot = allT
        cen = sum(T[b] * BAND_HZ[b] for b in range(NB)) / (tot + EPS)
        x["spread_hz"] = math.sqrt(sum(T[b] * (BAND_HZ[b] - cen) ** 2 for b in range(NB)) / (tot + EPS))
        if self.v.k:
            mean_all, mean_noise = self._prom_means()
            x["noise_prominence_db"] = db(noise) - db(mean_noise)
            if self.v.ring == "both":
                x["prominence_db"] = db(allT) - db(mean_all)
        self.candidates += 1
        scored = self.norm.begin(s)
        logit, z, zscale = self.bias, {}, {}
        for f, val in x.items():
            if f in self.raw:
                logit += self.w[f] * val
            if f in self.zset:
                zscale[f] = self.norm.scale_of(f)
                z[f] = self.norm.z(f, val)
                logit += self.w[f"z_{f}"] * z[f]
                self.norm.learn(f, val)
        self.pending = {"n": n, "stage": 1, "x": x, "z": z, "zscale": zscale, "logit": logit, "scored": scored,
                        "d_all": db(allT), "d_noise": db(noise), "d_body": db(body), "d_top": db(top),
                        "d_pall": db(pall), "d_pnoise": db(pnoise), "d_pbody": db(pbody)}

    # candidate frame n + 2
    def _finish(self, p, d_noise2, d_body2, d_top2) -> dict:
        x = p["x"]
        late = {"attack2": p["max_all"] - p["d_pall"], "noise_attack2": p["max_noise"] - p["d_pnoise"],
                "body_rise2": p["max_body"] - p["d_pbody"], "decay2_noise": d_noise2 - p["d_noise"],
                "decay2_body": d_body2 - p["d_body"], "decay1_noise": p["d_noise1"] - p["d_noise"],
                "decay2_top": d_top2 - p["d_top"]}
        late["noise_outlasts_body"] = late["decay2_noise"] - late["decay2_body"]
        logit, z = p["logit"], p["z"]
        for f in DELAYED:
            val = late[f]
            x[f] = val
            if f in self.raw:
                logit += self.w[f] * val
            if f in self.zset:
                p["zscale"][f] = self.norm.scale_of(f)
                z[f] = self.norm.z(f, val)
                logit += self.w[f"z_{f}"] * z[f]
                self.norm.learn(f, val)
        self.norm.end()
        prob = sigmoid(logit) if p["scored"] else float("nan")
        return {"n": p["n"], "decided": p["n"] + 2, "x": dict(x), "z": dict(z), "zscale": dict(p["zscale"]),
                "logit": logit,
                "p": prob, "scored": p["scored"], "event": bool(p["scored"] and prob >= self.tau)}


def run(fr, weights: dict, variant: Variant = FULL, pulse: str = "pulse", restarts=()) -> list[dict]:
    """Every decided candidate of a frame dump, in order. restarts: the new-track signals' frames (see SnareRef)."""
    return SnareRef(weights, variant, pulse, restarts).run(fr)
