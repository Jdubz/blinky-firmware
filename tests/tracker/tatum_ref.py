"""The hi-hat grid (tatum) as period evidence: the reference (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.16).

Reported only (R1): nothing here feeds the chip. Hats are never a target (R2): the evidence is the chip's high band,
getHighFlux() (2-8 kHz half-wave flux per bin, bins 33-127, the high-band picker's signal), not any hat label, and
nothing is scored against hats.

  quantize       the high flux as the tempo ACF's samples: Q24 (SlidingAcf::quantize), x in [0, 1]
  acf_series     every frame's exact mean-subtracted lag sums over the last WINDOW frames, as SlidingAcf holds them
  normalized     r(L) = (C[L] / (n - L)) / (C[0] / n), the unbiased estimator the tempo refinement uses, in float32
  tatum_series   tau per frame: the shortest lag in TAU_MIN..TAU_MAX where r has a local maximum at or above R_FLOOR
                 and r holds H_FLOOR at 2 tau and 4 tau (harmonic support: the fastest pulse whose multiples are
                 regular too), refined by a parabola through its neighbours; nan where absent
  reduce_period  a period halved until it is at most ACF_MAX_LAG (80): the beat-lag range, so a held 2-beat cycle or
                 bar counts as its beat's family (R5)
  tatum_ok       is the reduced period k * tau, k in RATIOS, within FAMILY_TOL (cross-multiplied)
  tatum_vote     tau doubled until it is at least ACF_MIN_LAG (20): in its beat's family by construction
  in_vote_family is the reduced period in the vote's x1/x2/x4 family (rhythm_ref.same_family, R5)
  keep           the what-if's filters (H1 tatum_ok, H2 the vote's family) on one decision's candidates; abstains
                 (keeps all) when tau is absent or no candidate passes

Published basis (plan 4.16): Seppaenen, Eronen & Hiipakka 2006 (a 4.1 s causal ACF of band accents, beat/tatum
ratios 2, 4, 6, 8); Klapuri, Eronen & Astola 2006 (tatum, tactus and measure related by small integer ratios); Dittmar
et al. 2015 (grid timing from an autocorrelation of the hat signal, not from picked onsets).

Frames are spectral frames (62.5 a second) on RhythmSignals' clock (the frame dump's sframe).
"""

from __future__ import annotations

import math

import numpy as np

import rhythm_ref as RR

FPS = 62.5
WINDOW = 256            # frames: 4.096 s, Seppaenen 2006's 512 samples at 125 Hz
TAU_MIN, TAU_MAX = 4, 20  # a 16th at 187 BPM to an 8th at 94 BPM (plan 4.16)
HARMONICS = (2, 4)      # the multiples tau must be supported at (Klapuri 2006: the tatum is the pulse whose multiples
                        # explain the others; 2 and 4 are the beat/tatum ratios every method above favours)
LAG_MAX = HARMONICS[-1] * TAU_MAX + 1   # 4 tau at TAU_MAX, and one lag past it
Q_SCALE = np.float32(16777216.0)   # 2^24, SlidingAcf::Q_SCALE
INV_Q2F = np.float32(1.0 / 281474976710656.0)  # 2^-48
ZERO_LAG_MIN = 1e-10    # C[0] below this (source units^2): silent or constant, no tatum (as the tempo ACF)
# The evidence floor: set on synthetic room noise (A9, seeds 0-4, device level), whose largest peak in TAU_MIN..TAU_MAX
# over every full window reached 0.35 (seed 1; 0.26-0.35 over the five seeds); the next multiple of 0.05 above it.
# Never set on the reviews.
R_FLOOR = 0.40
# Harmonic support (review 2026-12-07: the shortest peak alone isn't the published method): at 2 tau and 4 tau r must
# reach H_FLOOR within one lag of the multiple. Set as R_FLOOR was, on synthetic room noise (A9, seeds 0-4, device
# level): its largest r over lags 8-81 in every full window reached 0.35 (seed 0; 0.30-0.35 over the five seeds); the
# next multiple of 0.05 above it. Never set on the reviews. The synthetic tatums hold 0.44 or more there (16ths with 20%
# dropped, at the 8th).
H_FLOOR = 0.40
RATIOS = (2, 3, 4, 6, 8)  # beat / tatum ratios allowed (Seppaenen 2006's 2, 4, 6, 8, plus 3: triplet tatums)
FAMILY_TOL = RR.FAMILY_TOL  # 4%, T1's tolerance
ACF_MIN_LAG, ACF_MAX_LAG = RR.ACF_MIN_LAG, RR.ACF_MAX_LAG

H1, H2 = 1, 2           # the what-if's filter bits (--tatum-filter)


def quantize(x) -> np.ndarray:
    """SlidingAcf::quantize: int32(x * 2^24 + 0.5) in float32 arithmetic (x >= 0). The high flux is a mean of positive
    differences of compressed magnitudes, in [0, 1]; a value outside it is a bug, not a clamp."""
    x = np.asarray(x, np.float32)
    if len(x) and (not np.all(np.isfinite(x)) or x.min() < 0 or x.max() > 1):
        raise ValueError(f"high flux outside [0, 1]: {x.min()} .. {x.max()}")
    return (x * Q_SCALE + np.float32(0.5)).astype(np.int64)


def acf_series(q: np.ndarray, window: int = WINDOW, lag_max: int | None = None):
    """For every frame f: the window's exact integer sums as SlidingAcf holds them after frame f's sample is applied
    (the last min(f + 1, window) samples): n, S, P[0..lag_max], head[0..lag_max], tail[0..lag_max]. Integer, so equal
    to SlidingAcf's int64 table bit for bit (products are < 2^48 and a window sums fewer than 2^15 of them)."""
    lag_max = LAG_MAX if lag_max is None else lag_max
    q = np.asarray(q, np.int64)
    N = len(q)
    f = np.arange(N)
    n = np.minimum(f + 1, window)
    c = np.concatenate([[0], np.cumsum(q)])
    S = c[f + 1] - c[f + 1 - n]
    P = np.zeros((N, lag_max + 1), np.int64)
    head = np.zeros((N, lag_max + 1), np.int64)
    tail = np.zeros((N, lag_max + 1), np.int64)
    for L in range(lag_max + 1):
        prod = np.zeros(N, np.int64)
        prod[L:] = q[L:] * q[: N - L]          # pair (i - L, i) ending at sample i
        cp = np.concatenate([[0], np.cumsum(prod)])
        # pairs with both samples in the window [f - n + 1, f]: ending at i in [f - n + 1 + L, f]
        lo = np.minimum(f + 1, f - n + 1 + L)
        P[:, L] = cp[f + 1] - cp[lo]
        if L:
            hl = np.minimum(L, n)
            head[:, L] = c[f - n + 1 + hl] - c[f - n + 1]
            tail[:, L] = c[f + 1] - c[f + 1 - hl]
    return n, S, P, head, tail


def centered(n, S, P, head, tail, L: int) -> np.ndarray:
    """SlidingAcf::centered at lag L for every frame, in source units^2 (float32), the same operations in the same
    precision: D = n (2S - head - tail) - (n - L) S exact in int64, C = P - (S / n^2) D in double, then float32 and the
    exact 2^-48 scale. Valid where L < n."""
    n = np.asarray(n, np.int64)
    ab = 2 * S - head[:, L] - tail[:, L]
    d = n * ab - (n - L) * S
    nn = n.astype(np.float64)
    s_over_n2 = S.astype(np.float64) / (nn * nn)
    c = P[:, L].astype(np.float64) - s_over_n2 * d.astype(np.float64)
    return c.astype(np.float32) * INV_Q2F


def normalized(highflux, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """r(L) per frame for L = 0..LAG_MAX (float32; nan where the window isn't full or C[0] < ZERO_LAG_MIN), and the
    window's sample count. r(L) = (C[L] / (n - L)) / (C[0] / n), float32 operations in this order."""
    n, S, P, head, tail = acf_series(quantize(highflux), window)
    c0 = centered(n, S, P, head, tail, 0)
    nf = n.astype(np.float32)
    ok = (n >= window) & (c0 >= np.float32(ZERO_LAG_MIN))
    r = np.full((len(n), LAG_MAX + 1), np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        base = c0 / nf
        for L in range(LAG_MAX + 1):
            cl = centered(n, S, P, head, tail, L)
            r[:, L] = np.where(ok, (cl / (nf - np.float32(L))) / base, np.nan)
    return r, n


def supported(r: np.ndarray, tau0: float, floor: float | None = None) -> bool:
    """Harmonic support: at each multiple m of tau0 in HARMONICS, r reaches `floor` (H_FLOOR) at a lag within one of
    m tau0 (rounded). A pulse that repeats at tau repeats at 2 tau and 4 tau; a spurious short peak (a flam's two hits,
    a roll, the texture of one hit) doesn't."""
    fl = np.float32(H_FLOOR if floor is None else floor)
    for m in HARMONICS:
        c = int(np.floor(np.float32(m) * np.float32(tau0) + np.float32(0.5)))
        lags = [L for L in (c - 1, c, c + 1) if 0 < L <= LAG_MAX]
        if not lags or max(r[L] for L in lags) < fl:
            return False
    return True


def tatum_from_r(r: np.ndarray, floor: float = R_FLOOR) -> float:
    """tau from one frame's r(0..LAG_MAX): the shortest lag in TAU_MIN..TAU_MAX that is a local maximum (r(L) > r(L - 1)
    and r(L) >= r(L + 1)) at or above `floor`, with harmonic support at 2 and 4 times its parabola's lag (supported: the
    fastest regular pulse whose multiples are regular too, the tatum's definition); refined by the parabola through
    r(L - 1), r(L), r(L + 1) (offset clamped to +-0.5, as the tempo ACF's), in float32. nan: absent."""
    if not np.isfinite(r[0]):
        return float("nan")
    lag = 0
    for L in range(TAU_MIN, TAU_MAX + 1):
        if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] >= np.float32(floor) and supported(r, _parabola(r, L)):
            lag = L
            break
    if not lag:
        return float("nan")
    tau0 = _parabola(r, lag)
    # Refine at the largest multiple m of tau0 that still has its peak in the table (m * tau0 <= TAU_MAX): integer lags
    # sample a fractional period's peak coarsely, and the parabola's error divides by m there (5.39 frames: -1.9% at
    # m = 1, as the 16ths at 174 BPM read without this).
    m = int(np.float32(TAU_MAX) / tau0)
    while m >= 2:
        c = int(np.floor(np.float32(m) * tau0 + np.float32(0.5)))
        for L in (c, c - 1, c + 1):
            if TAU_MIN <= L <= TAU_MAX and r[L] > r[L - 1] and r[L] >= r[L + 1]:
                return float(_parabola(r, L) / np.float32(m))
        m -= 1
    return float(tau0)


def _parabola(r: np.ndarray, lag: int) -> np.float32:
    """The peak lag of the parabola through r(lag - 1), r(lag), r(lag + 1), its offset clamped to +-0.5 (float32)."""
    a, b, c = np.float32(r[lag - 1]), np.float32(r[lag]), np.float32(r[lag + 1])
    den = a - np.float32(2.0) * b + c
    delta = np.float32(0.0)
    if abs(den) > np.float32(1e-6):
        delta = np.float32(0.5) * (a - c) / den
        delta = min(max(delta, np.float32(-0.5)), np.float32(0.5))
    return np.float32(lag) + np.float32(delta)


def tatum_series(highflux, window: int = WINDOW, floor: float = R_FLOOR) -> np.ndarray:
    """tau (frames, float32 values) for every frame, from that frame and the window before it only; nan: absent."""
    r, _ = normalized(highflux, window)
    return np.array([tatum_from_r(r[i], floor) for i in range(len(r))], float)


def reduce_period(P: float) -> float:
    """P halved until it is at most ACF_MAX_LAG (exact: halving a float is exact)."""
    if not P > 0:
        raise ValueError(f"period must be positive, not {P}")
    while P > ACF_MAX_LAG:
        P = P / 2.0
    return P


def tatum_ok(P: float, tau: float) -> bool | None:
    """Is the period, reduced into the beat-lag range, k * tau for some k in RATIOS within FAMILY_TOL? None when tau
    is absent."""
    if not tau > 0:
        return None
    p = reduce_period(P)
    return any(RR.within(p, k * tau, FAMILY_TOL) for k in RATIOS)


def tatum_vote(tau: float) -> float | None:
    """tau doubled until it is at least ACF_MIN_LAG: the tatum's beat-family vote (None when absent)."""
    if not tau > 0:
        return None
    v = tau
    while v < ACF_MIN_LAG:
        v = v * 2.0
    return v


def in_vote_family(P: float, tau: float) -> bool | None:
    """Is the reduced period in the tatum vote's x1/x2/x4 family (R5)? None when tau is absent."""
    v = tatum_vote(tau)
    if v is None:
        return None
    return RR.same_family(reduce_period(P), v, FAMILY_TOL)


def passes(P: float, tau: float, mode: int) -> bool:
    """One candidate under the active filters (mode: H1 | H2 bits); tau present."""
    ok = True
    if mode & H1:
        ok = ok and bool(tatum_ok(P, tau))
    if mode & H2:
        ok = ok and bool(in_vote_family(P, tau))
    return ok


def keep(periods: list[float], tau: float, mode: int) -> tuple[list[bool], str]:
    """The what-if's filter on one decision's candidate periods: (kept per candidate, action). action: 'off' (no
    filter), 'absent' (no tau: all kept), 'abstain' (no candidate passes: all kept, a decision the tatum can't make is
    not forced), or 'filter'."""
    if not mode:
        return [True] * len(periods), "off"
    if not tau > 0:
        return [True] * len(periods), "absent"
    k = [passes(p, tau, mode) for p in periods]
    if not any(k):
        return [True] * len(periods), "abstain"
    return k, "filter"


def agreement_t(g: float | None, votes: list[float | None], tau: float) -> float:
    """agree_t: S2's agreement against today's decision g with the tatum vote added to the chip's votes (absent: the
    votes unchanged, so agree_t = agree)."""
    return RR.agreement(g, list(votes) + [tatum_vote(tau)])


def write_tatum_file(path, sframes, taus) -> None:
    """The harness's --tatum input: 'sframe,tau' per frame (tau 0 = absent), tau at %.9g (float32 round trip)."""
    with open(path, "w") as fh:
        for s, t in zip(sframes, taus):
            fh.write(f"{int(s)},{float(np.float32(t)) if math.isfinite(t) else 0.0:.9g}\n")
