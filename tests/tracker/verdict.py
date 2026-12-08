"""How a feature's verdict is read (coupled-rhythm plan section 6, owner 2026-12-07): the mean gain across the complete
reviews, with its uncertainty. One shared helper for every study's bar, so every comparison reports the same numbers.

With 15 reviews the noise on a mean T3 delta is about +-0.02 to 0.05 (the review of 2026-12-07), and decisions had
rested on deltas inside it. Beside every mean `summarize` reports:
  - a paired bootstrap 95% interval over tracks (the per-track deltas resampled with replacement);
  - an exact paired sign-flip p, one-sided (the share of the 2^n sign assignments of the per-track deltas whose mean is
    at least the observed mean: the randomisation test of "no effect on any track"), and its two-sided form
    (`p_two_sided`, plan 4.26: |mean| at least the observed |mean|);
  - the leave-one-track-out minimum: the mean without the track that gained most (does the gain survive without it?);
  - the median and the counts of tracks up and down;
  - the tracks down beyond their own measured noise: each track's sub-frame spread (the T3 range over #347's 21
    sub-frame shifts of the cycle starts, `subframe_noise.json`, never under the old 0.02);
  - the old fixed reading (no track down by more than 0.02), printed as history.

A verdict is read from the mean, its interval and the leave-one-out minimum (`reading`). Nothing here decides: the
owner judges features mainly by the mean gain; one losing track is a loose end, not a veto.

Plan 4.26's multiple comparisons: `holm` over a family of primary rows (one per candidate), `bh` (Benjamini-Hochberg's
q) over the pre-specified secondary rows, and `primary_reading`, which reads "gain" or "loss" only when both of the
pattern lock's readings (PL_f, PL_u) decide it within their own Holm families.

`shared` puts every compared T3 table on the windows all of them cover (plan section 6: a pair is scored on the windows
both cover, or a stream's coverage moves its mean by up to 0.036).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OLD_DROP = 0.02            # the fixed per-track flag until 2026-12-07, kept as history
N_BOOT = 10000
SEED = 0
EXACT_MAX_N = 22           # 2^22 sign assignments enumerated exactly; beyond, a seeded Monte Carlo
NOISE_PATH = Path(__file__).resolve().parent / "subframe_noise.json"
EPS = 1e-9                 # deltas are rounded to 3 decimals: exactly 0.02 is not "more than 0.02"


def _vals(diffs: dict) -> tuple[list[str], np.ndarray]:
    items = [(t, float(v)) for t, v in diffs.items() if v is not None and math.isfinite(float(v))]
    return [t for t, _ in items], np.array([v for _, v in items], float)


def bootstrap_ci(d: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, level: float = 0.95) -> tuple[float, float]:
    """The paired bootstrap interval of the mean over tracks (percentile method, seeded: reproducible)."""
    d = np.asarray(d, float)
    if len(d) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return (float(np.quantile(m, a)), float(np.quantile(m, 1 - a)))


def sign_flip_p(d: np.ndarray, seed: int = SEED, draws: int = 200000) -> float:
    """One-sided exact paired sign-flip (randomisation) p: P(mean of the deltas with random signs >= the observed
    mean). Exact up to EXACT_MAX_N tracks; a zero delta counts under both signs, as it should."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return math.nan
    obs = d.mean()
    if n <= EXACT_MAX_N:
        cnt, tot, chunk = 0, 0, 1 << min(n, 16)
        for lo in range(0, 1 << n, chunk):
            idx = np.arange(lo, min(lo + chunk, 1 << n), dtype=np.int64)
            signs = 1 - 2 * ((idx[:, None] >> np.arange(n)) & 1)
            cnt += int(((signs * d).mean(axis=1) >= obs - EPS).sum())
            tot += len(idx)
        return cnt / tot
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), (draws, n))
    return float(((signs * d).mean(axis=1) >= obs - EPS).mean())


def sign_flip_p2(d: np.ndarray, seed: int = SEED, draws: int = 200000) -> float:
    """Two-sided exact paired sign-flip p (plan 4.26: every row gets one; the one-sided p reads only gains): P(|mean of
    the deltas with random signs| >= |the observed mean|). Exact up to EXACT_MAX_N tracks, as sign_flip_p."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return math.nan
    obs = abs(d.mean())
    if n <= EXACT_MAX_N:
        cnt, tot, chunk = 0, 0, 1 << min(n, 16)
        for lo in range(0, 1 << n, chunk):
            idx = np.arange(lo, min(lo + chunk, 1 << n), dtype=np.int64)
            signs = 1 - 2 * ((idx[:, None] >> np.arange(n)) & 1)
            cnt += int((np.abs((signs * d).mean(axis=1)) >= obs - EPS).sum())
            tot += len(idx)
        return cnt / tot
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), (draws, n))
    return float((np.abs((signs * d).mean(axis=1)) >= obs - EPS).mean())


def leave_one_out(tracks: list[str], d: np.ndarray) -> tuple[float | None, str | None]:
    """The mean without the track that gained most (the leave-one-track-out minimum), and that track."""
    if len(d) < 2:
        return None, None
    i = int(np.argmax(d))
    return float(np.delete(d, i).mean()), tracks[i]


def load_noise(stream: str = "chip_kick", form: str = "1x", path: Path = NOISE_PATH) -> dict[str, float]:
    """Each track's sub-frame spread for one stream and form (subframe_study's --noise-out table)."""
    if not path.exists():
        return {}
    tab = json.loads(path.read_text())["spread"]
    return {t: v[stream][form] for t, v in tab.items() if v.get(stream, {}).get(form) is not None}


def summarize(diffs: dict, noise: dict | None = None, old_drop: float = OLD_DROP) -> dict:
    """The verdict numbers for per-track deltas {track: B - A} (None or nan: not measured, left out)."""
    tracks, d = _vals(diffs)
    n = len(d)
    noise = noise or {}
    out = {"n": n, "per_track": {t: round(float(v), 4) for t, v in zip(tracks, d)}}
    if n == 0:
        return {**out, "mean": None, "ci95": [None, None], "p_sign_flip": None, "p_two_sided": None, "loo_min": None,
                "loo_top": None,
                "median": None, "up": 0, "down": 0, "noise": {}, "down_beyond_noise": {}, "down_more_than_0_02": {},
                "old_met": False, "reading": "not measured"}
    lo, hi = bootstrap_ci(d)
    loo, top = leave_one_out(tracks, d)
    thr = {t: max(old_drop, float(noise.get(t, old_drop))) for t in tracks}
    mean = float(d.mean())
    out.update(mean=round(mean, 4), ci95=[round(lo, 4), round(hi, 4)], p_sign_flip=round(sign_flip_p(d), 4),
               loo_min=None if loo is None else round(loo, 4), loo_top=top, median=round(float(np.median(d)), 4),
               up=int((d > EPS).sum()), down=int((d < -EPS).sum()),
               noise={t: round(v, 3) for t, v in thr.items()},
               down_beyond_noise={t: round(float(v), 3) for t, v in zip(tracks, d) if v < -thr[t] - EPS},
               down_more_than_0_02={t: round(float(v), 3) for t, v in zip(tracks, d) if v < -old_drop - EPS})
    out["p_two_sided"] = round(sign_flip_p2(d), 6)
    out["old_met"] = bool(mean > 0 and not out["down_more_than_0_02"])
    out["reading"] = reading(mean, lo, hi, loo)
    return out


def reading(mean: float, lo: float, hi: float, loo: float | None) -> str:
    """Plan section 6's reading of a mean gain: resolved when its interval excludes 0 and (for a gain) it survives
    without its top track; otherwise inside the noise. Never a gate."""
    if mean > 0:
        if lo > 0 and loo is not None and loo > 0:
            return "gain"
        return "up, within noise" if lo <= 0 else "up, rests on its top track"
    if mean < 0:
        return "loss" if hi < 0 else "down, within noise"
    return "flat"


# --- multiple comparisons (plan 4.26, owner 2026-12-08) ---------------------------------------------------------------
#
# One primary row per candidate (ICH E9 2.2.2): a Holm family over the primary rows only (Holm 1979, step-down,
# family-wise error). The pre-specified secondary rows get Benjamini & Hochberg's q (1995, step-up, false discovery
# rate; valid under positive dependence, Benjamini & Yekutieli 2001) and never read "gain" or "loss".

ALPHA = 0.05


def _family(p: dict) -> list[tuple[float, str]]:
    """The finite p values of a family, ascending (ties in key order); None and nan rows are left out."""
    return sorted((float(v), k) for k, v in p.items() if v is not None and math.isfinite(float(v)))


def holm(p: dict) -> dict:
    """Holm's step-down adjusted p per row: the i-th smallest (from 0) times (m - i), capped at 1, made monotone by a
    running maximum. A family of one returns its raw p; a row with no p gets None."""
    items = _family(p)
    m = len(items)
    out: dict = {k: None for k in p}
    run = 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def bh(p: dict) -> dict:
    """Benjamini-Hochberg's q per row (step-up): the i-th smallest (from 1) times m / i, capped at 1, made monotone by
    a running minimum from the largest down. A family of one returns its raw p; a row with no p gets None."""
    items = _family(p)
    m = len(items)
    out: dict = {k: None for k in p}
    run = 1.0
    for i in range(m - 1, -1, -1):
        v, k = items[i]
        run = min(run, min(1.0, m * v / (i + 1)))
        out[k] = run
    return out


def decided(s: dict, adj: float | None, alpha: float = ALPHA) -> str | None:
    """A primary reading's verdict: "gain" or "loss" when `reading` says so and its Holm-adjusted p is at most alpha;
    None otherwise."""
    if adj is None or s.get("reading") not in ("gain", "loss"):
        return None
    return s["reading"] if adj <= alpha + EPS else None


def direction(s: dict) -> str:
    m = s.get("mean")
    return "not measured" if m is None else "up" if m > EPS else "down" if m < -EPS else "flat"


def primary_reading(s_f: dict, s_u: dict, adj_f: float | None, adj_u: float | None) -> str:
    """A primary row (plan 4.26): "gain" or "loss" only when both readings, PL_f (drumless predictions false) and PL_u
    (unscored), decide it, each by its own Holm family; requiring both needs no further adjustment (ICH E9 2.2.5). When
    they disagree, "decided by drumless stretches"; otherwise "within noise" with each reading's direction."""
    a, b = decided(s_f, adj_f), decided(s_u, adj_u)
    if a is not None and a == b:
        return a
    if a != b:
        return "decided by drumless stretches"
    return f"within noise (PL_f {direction(s_f)}, PL_u {direction(s_u)})"


def secondary_reading(s: dict, q: float | None) -> str:
    """A pre-specified secondary row: its direction and BH's q, never "gain" or "loss"."""
    return f"{direction(s)}, BH q {'-' if q is None else f'{q:.3f}'}"


def f(v, nd: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.{nd}f}"


def line(s: dict) -> str:
    """The one-line report every study prints beside its bar."""
    if not s["n"]:
        return "not measured"
    return (f"mean {f(s['mean'])} [95% {f(s['ci95'][0])}, {f(s['ci95'][1])}], sign-flip p {s['p_sign_flip']:.3f}, "
            f"without top ({s['loo_top']}) {f(s['loo_min'])}, median {f(s['median'])}, up/down {s['up']}/{s['down']} "
            f"of {s['n']}; down beyond own noise: {s['down_beyond_noise'] or 'none'}; reading: {s['reading']} "
            f"(old: down > 0.02 {s['down_more_than_0_02'] or 'none'}, met {s['old_met']})")


# --- shared windows ---------------------------------------------------------------------------------------------------


def shared(tables: dict) -> dict:
    """Every per-window T3 list in `tables` (any nesting of dicts down to lists, all on one window grid from the
    warm-up: confidence_study.span_window_starts) masked to the windows all of them cover. Lists of different lengths (a later known lag
    ends the grid a window earlier) are cut to the shortest. A list with no scored window at all (a stream that never
    predicts on a track) is compared on nothing and constrains nothing; it stays all nan."""
    flat = [v for v in _leaves(tables) if np.isfinite(np.asarray(v, float)).any()]
    if not flat:
        return tables
    n = min(len(v) for v in flat)
    common = np.all([np.isfinite(np.asarray(v[:n], float)) for v in flat], axis=0) if n else np.zeros(0, bool)
    return _mask(tables, common, n)


def _leaves(t):
    if isinstance(t, dict):
        for v in t.values():
            yield from _leaves(v)
    elif t is not None:
        yield t


def _mask(t, common, n):
    if isinstance(t, dict):
        return {k: _mask(v, common, n) for k, v in t.items()}
    if t is None:
        return None
    return [float(x) if c else float("nan") for x, c in zip(list(t)[:n], common)]


def window_mean(v) -> float | None:
    a = np.asarray(v, float)
    return round(float(np.nanmean(a)), 3) if a.size and np.isfinite(a).any() else None


def form_of(predictor: str) -> str:
    """The sub-frame table's form for a study's predictor name: S3's 1x, the one memory form since 2026-12-08, for any
    predictor (the fold's included). Until then table_chosen read the table's spread, bar and chosen their own, and
    anything else the cycle choice's pick, the headline form then."""
    return "1x"


def kick_noise(predictor: str = "1x") -> dict[str, float]:
    """Per-track noise for a kick T3 delta: the chip's gated kick memory's sub-frame spread on that form."""
    return load_noise("chip_kick", form_of(predictor))


def snare_noise(predictor: str = "1x", ev: str = "nrf") -> dict[str, float]:
    """Per-track noise for a T3s delta: the nRF52840's snare events (or the human snares) on that form."""
    return load_noise("human_snare" if ev == "human" else "nrf_snare", form_of(predictor))


def shared_records(wins: dict[str, list[dict]], keys) -> dict[str, dict]:
    """Variants scored window by window as records (confidence_study.score_track's windows, keyed by their start
    "t0"): per key, every variant's mean over the windows all variants score (finite in each). {variant: {key: mean}}."""
    out: dict = {n: {} for n in wins}
    for k in keys:
        by = {n: {round(float(w["t0"]), 6): w.get(k, math.nan) for w in ws} for n, ws in wins.items()}
        common = set.intersection(*[{t for t, v in d.items() if v is not None and math.isfinite(v)}
                                    for d in by.values()]) if by else set()
        for n, d in by.items():
            out[n][k] = round(float(np.mean([d[t] for t in common])), 3) if common else None
    return out
