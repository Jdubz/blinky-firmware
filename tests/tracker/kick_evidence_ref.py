"""Reference for the kick evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25): a percussive confirmation of each
un-biased kick event, written from the plan's section, independently of the C++ (blinky-things/audio/KickEvidence.h).

Median-filter harmonic/percussive separation (FitzGerald, DAFx 2010) applied to one event, over the frame dump's
bands above the kick band:

  per frame     the 11 bands' mean pre-compressor magnitude (band_means); for bands 3..10 (437 Hz-8 kHz) and for the
                loudest of all 11, the level in Q8 dB: round(256 * 6.0206 * log2(max(m, 1e-12))), clamped to +-127 dB
                (every step in float32, rounded half away from zero as lroundf)
  per event t   decided on the call K = 4 frames later, from the ring of the last 2K + 1 = 9 frames:
                  F    = max(loudest level over t-1..t+1) - 60 dB              (one floor per event)
                  u_b  = max(L_b, F)
                  m_b  = max(u_b over t-1..t+1) - median(u_b over t-4..t+4)    (peak over the harmonic estimate)
                  P    = the lower median of the 8 m_b (the 5th largest)        (a majority of the upper bands)
                  n    = how many m_b >= BETA
                  kick = P >= BETA, BETA = 2 (6.02 dB: Driedger, Mueller & Disch 2014's separation factor, the FMP
                         reference default), 1541 in Q8
                an event with fewer than 9 frames in the ring is abstained (not scored)

Every value after the levels is an integer, so the chip and this reference agree exactly once the levels do. Frames
here are calls (one per spectral frame); the event's frame number is carried for reporting only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

F = np.float32
EDGES = (1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128)   # FFT bins (62.5 Hz each): tracker_harness FrameDump::EDGES
NB = 11
UPPER = tuple(range(3, 11))       # bands above the kick band: 437 Hz-8 kHz
K = 4                             # half the time median (frames)
RING = 2 * K + 1
DELAY = K                         # the decision is made on the call DELAY frames after the event
PEAK = 1                          # the attack: the peak over t-1..t+1
FLOOR_Q8 = 60 * 256               # the floor: 60 dB below the event's loudest band
BETA_Q8 = 1541                    # 20 log10(2) = 6.0206 dB in Q8, truncated: P >= 1541 <=> P >= 6.0195 dB
DB_PER_LOG2 = F(6.0206)
MIN_MAG = F(1e-12)
CLAMP_DB = F(127.0)
CONF_TAU = F(8.0 * 62.5)          # kcf: exponential average of the flag over decided events, 8 s (frames)


def band_means(mags) -> np.ndarray:
    """The 11 bands' mean magnitude, float32, summed bin by bin in order then divided by the bin count (the chip's
    order)."""
    m = np.asarray(mags, dtype=F)
    out = np.zeros(NB, F)
    for b in range(NB):
        s = F(0.0)
        for i in range(EDGES[b], EDGES[b + 1]):
            s = F(s + m[i])
        out[b] = F(s / F(EDGES[b + 1] - EDGES[b]))
    return out


def lroundf(x) -> int:
    """C's lroundf on a float32 value: half away from zero."""
    v = float(F(x))
    return int(math.floor(abs(v) + 0.5)) * (1 if v >= 0 else -1)


def q8_db(m) -> int:
    """A magnitude's level in Q8 dB, every step in float32."""
    m = F(m)
    y = F(np.log2(m if m > MIN_MAG else MIN_MAG))
    db = F(y * DB_PER_LOG2)
    if db > CLAMP_DB:
        db = CLAMP_DB
    if db < -CLAMP_DB:
        db = -CLAMP_DB
    return lroundf(F(db * F(256.0)))


def frame_levels(bands) -> tuple[list[int], int]:
    """(Q8 levels of bands 3..10, Q8 level of the loudest band) for one frame's 11 band means."""
    b = np.asarray(bands, dtype=F)
    return [q8_db(b[i]) for i in UPPER], q8_db(max(b))


# --- the decision, in parts the mutants replace --------------------------------------------------------------------


def floor_of(loud: list[int]) -> int:
    """One floor per event: the loudest band over the attack frames (t-1..t+1), less 60 dB. loud: the ring's
    loudest levels, oldest first (t-K..t+K)."""
    return max(loud[K - PEAK:K + PEAK + 1]) - FLOOR_Q8


def floored(levels: list[list[int]], loud: list[int]) -> list[list[int]]:
    fl = floor_of(loud)
    return [[max(v, fl) for v in row] for row in levels]


def harmonic(col: list[int]) -> int:
    """The time median over t-K..t+K (9 values): the 5th smallest."""
    return sorted(col)[K]


def peak(col: list[int]) -> int:
    return max(col[K - PEAK:K + PEAK + 1])


def combine(margins: list[int]) -> int:
    """The lower median of the 8 margins: the 5th largest."""
    return sorted(margins)[(len(margins) - 1) // 2]


def decide(levels: list[list[int]], loud: list[int]) -> tuple[int, int, bool]:
    """(P, n, kick) for the event at the ring's middle frame. levels: RING rows (oldest first) of the 8 upper bands'
    Q8 levels; loud: RING loudest levels."""
    u = floored(levels, loud)
    margins = []
    for j in range(len(UPPER)):
        col = [row[j] for row in u]
        margins.append(peak(col) - harmonic(col))
    p = combine(margins)
    n = sum(m >= BETA_Q8 for m in margins)
    return p, n, p >= BETA_Q8


# --- the online state ------------------------------------------------------------------------------------------------


@dataclass
class Decision:
    frame: int
    p: int                    # Q8 dB
    n: int
    kick: bool


@dataclass
class KickEvidence:
    """Fed once per spectral frame (push) with the frame's 11 band means and whether a kick event fired on it. The
    event is decided on the call K frames later; at most RING frames are held."""

    levels: list = field(default_factory=list)    # rows of 8 Q8 levels, oldest first, at most RING
    loud: list = field(default_factory=list)
    pending: list = field(default_factory=list)   # [frame, calls left]
    decided: int = 0
    confirmed: int = 0
    abstained: int = 0
    last: Decision | None = None
    conf: float = 0.0                             # kcf
    have_conf: bool = False
    last_frame: int = 0
    held: int = 0                                 # frames pushed since reset, saturating at RING

    def reset(self) -> None:
        self.__init__()

    def push(self, frame: int, bands, event: bool) -> list[Decision]:
        lv, ld = frame_levels(bands)
        self.levels.append(lv)
        self.loud.append(ld)
        if len(self.levels) > RING:
            self.levels.pop(0)
            self.loud.pop(0)
        if self.held < RING:
            self.held += 1
        for p in self.pending:
            p[1] -= 1
        if event:
            self.pending.append([frame, DELAY])
        out = []
        while self.pending and self.pending[0][1] == 0:
            fr, _ = self.pending.pop(0)
            if self.held < RING:
                self.abstained += 1
                continue
            p, n, kick = decide(self.levels, self.loud)
            d = Decision(fr, p, n, kick)
            self.decided += 1
            self.confirmed += kick
            self._conf(frame, kick)
            self.last = d
            out.append(d)
        return out

    def _conf(self, frame: int, kick: bool) -> None:
        x = F(1.0) if kick else F(0.0)
        if not self.have_conf:
            self.conf = x
        else:
            dt = F(frame - self.last_frame)
            a = F(F(1.0) - F(np.exp(F(-dt / CONF_TAU))))
            self.conf = F(self.conf + F(a * F(x - self.conf)))
        self.have_conf = True
        self.last_frame = frame
