#!/usr/bin/env python3
"""The pattern lock signal as the box's real chips ran it (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27). Owner,
2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that." The host
harness's numbers (pattern_signal_study) are screening; these are the deciding ones.

The captures come from the test box (blinky_time's blinky-server testing/pattern_lock.py, POST /api/test/pattern-lock):
every complete review, each variant (`set plvariant N`: 0 K, 1 K_freeze, 2 K_hold, 3 K_snare, 4 K_soft, 5 K_gate), each run its own
playback from the manifest seek offset to the end of the track (at least 90 s), both chips at once. Each run is one
gzipped JSON on blinky_time's prerelease chip-pl-<job>, with every chip's raw capture: its music-stream "m" objects in
columns (`plk`, `plc`, `pln`, `plm`, `ph`, `per`, the firmware's `ts`, ...) on the host clock, seconds from the
player's start, and the run's measured audio lag.

**Predicted hits from the stream (h = 1).** Each line's `pln` is the frames from the end of the chip's current frame to
the next predicted hit (PatternLockSignal::nextHit: the cycle in force's bins, then the same pattern a period later).
On the track clock a line points at t + pln * FRAME_S - lag + seek. Consecutive lines point at one hit while each
estimate is within GROUP_S of the previous one and pln doesn't rise (by more than RISE_FRAMES: it only falls while one
hit is ahead); its time is the earliest of their estimates (each line is printed some time after its frame ended, up
to a frame plus the loop's and the link's delay, so every estimate is late by that much and the earliest is the
closest). Predicted hits closer than about 2 frames can merge; the chip's peaks are local maxima of a pattern whose
bins are about a frame wide, and kicks and snares sit a 16th (7 frames at 128 bpm) or more apart. A hit is kept when the stream reached
it while still pointing at it (a line within REACHED_FRAMES of it): those are the hits the chip predicted and stood
by, the flashes an LED reading pln would show. A hit the chip withdrew first (a new cycle's report moved its
predictions) is counted (`withdrawn`) and left out.

**The cycle record (firmware with blinky-firmware#454: the stream's `sf` and `plr`), the primary rows.** Each cycle
report's record carries the cycle's start and period on the chip's frame clock and both whole masks, the signal's and
the chip's fold's (the peak rule on the pattern the tracker held at the report: the reference every pre-registered
row pairs against), and both locks after the report's check. `sf` on every line is the frame `pln` counts from, so
each line gives the chip's frame clock against the track clock, late by its print delay: the clock is the lower
envelope of (line time - sf x FRAME_S), its minimum over CLOCK_CHUNK_S chunks fitted by a line (the chip's crystal
against the host's), the same earliest-estimate reading `pln`'s hits use. A run whose envelope strays from its line
by more than CLOCK_TOL_S fails loudly. Each predictor's cycle is then (start, period, its bins at j P / n of the
period, n), exactly as the host's pattern_signal_study places them, and both are scored by the same rule at h = 1, 2
and 4 on the same cycles, against the exact rot-16ths chance level (confidence_study.expected_lock_windows). Both predictors are at the run's measured lag (the host
puts the fold at the onset lag, 2 ms after the kick events': far inside the 50 ms tolerance).

Rows from the record (plan 4.27's, the phase 4 proposal's):
- **The fold row (primary):** each variant's PL at h = 1 minus the fold's on the same runs, paired by track (each
  track the mean of its runs), on both readings, Holm over the variants per reading; "gain" or "loss" only when both
  readings decide it (verdict.primary_reading).
- Secondary (BH q over the chip's secondary rows, never gain or loss): PL at h = 2 and 4 minus the fold's.
- Each predictor's own PL above chance at each horizon.
- `spread` (|run 1 - run 2| of own PL_f at h = 1, the mean over tracks) and `flips` (lock changes per minute after
  warm-up, from the records' lock bits: the lock changes only at a report) for the variant and for the fold on the
  same runs.
- The phase 4 proposal's conditions 1-3 per variant: 1 the fold row reads gain; 2 spread within the fold's + 0.01;
  3 flips within the fold's + 1 per minute. Condition 4 (frames_late, the stage's time) is the hardware test's.
- Checks: the records' cycle numbers consecutive (lost records counted; a run losing more than RECORD_LOSS_MAX fails,
  the box's hardware check's limit; below it the lost cycles' span is skipped: from the end of the cycle before the
  gap to the start of the one after it, the anchors there are neither hits nor misses, for every predictor alike),
  every record after the first REC_SWITCH on the unit's variant (a chip back on the default fails the run), and the
  record's h = 1 hits against `pln`'s (agreement within 25 ms, a diagnostic: they differ only where a report moved a
  cycle's later bins).

**Where a predictor wins or loses (diagnostics from the record, never deciding; plan 4.27 §7 Next item 7: "find
where the signal loses to the fold, track by track").** Per run and predictor at h = 1, from its own match:
- `P` (matched over its predictions) and `R` (matched over the anchors), so a loss reads as false predictions or
  missed anchors;
- `bins_per_cycle` (its predictions per cycle) beside `anchors_per_cycle`;
- `near_dup`: the share of its cycles with two predictions within the match tolerance on the cycle's circle (two peaks
  in one match window: at most one can be a hit);
- `fp_16ths`: where its false predictions sit on the music's beat, the share at each 16th (the review's grid);
- `lock` and plan 4.27's pre-registered `validity` (R7): the mean window F with its own lock on for at least half the
  window, minus with it less (VALIDITY_MIN_WINDOWS on each side, else not measured). By the plan's rule validity
  decides only whether a phase 4 proposal may gate on the lock (positive on most tracks, sign-flip p <= 0.05).
Per variant these are summarized over tracks (each track the mean of its runs) with the signal minus the fold for P, R
and bins per cycle, and per chip `input`: transients per second and the box scorer's kick and snare recall per track
(what the chip heard), side by side for the chips.

What the pln rebuild below gives and what it doesn't (the rows of every run, with or without records):
- Each cycle's bins from its report on, exactly (pln at ~60-100 lines/s sees every bin at least 2 frames apart).
- Not a bin that lies before its report: a cycle starts `back` (< 1 frame) before its report frame, so its bin 0 is
  already past when the report comes. The stream shows instead the previous cycle's bin 0 extrapolated a period
  (nextHit's second repetition), which is where the chip itself would flash. Where the pattern is unchanged they are
  the same hit; where it changed at the report, this is the old pattern's choice for that one bin.
- Not h = 2 or 4: those need each cycle's whole mask (`plm` is its count only). The cycle record carries it.
- Not the chip's fold: its predicted bins come only in the cycle record (`pp` is its pattern value at the phase,
  scaled by the rhythm presence). Without records (firmware before blinky-firmware#454) the primary row here is PL
  above chance (rot-16ths), not PL minus the fold's; with them these rows are diagnostics beside the record's.

**Cycles for the chance level.** rot-16ths rotates each cycle's predictions within the cycle (pattern_lock_study.phases,
confidence_study.rotate_cycles): the cycles are the stream's phase wraps (`ph` falls by more than 0.5; the phase is held
below an accent the tracker hasn't counted, so a wrap is the cycle report), each from its wrap to the next.

**The score** is pattern_lock_study's, as is: confidence_study.pattern_lock at h = 1 on the anchors (the human kicks and
snares, deduplicated), the boundaries (label breaks and the owner's markers), the minor hits as don't-care, rot-16ths
on the music's 16ths (track_grid), the windows (C.span_window_starts) from WARMUP_S after the run's start to the
end of what the chip heard. Both readings, micro over the track's windows. The warm-up also covers the variant
switch: `set plvariant` takes effect at the chip's next cycle report (a beat), with the full history (the event rings
don't depend on the variant), so everything before the first report after the switch is inside it.

**Rows**, per chip (the nRF52840 and the ESP32-S3 run different code paths; never pooled) and per variant:
- PL_f and PL_u at h = 1 above chance: the mean over tracks (each track the mean of its runs), the bootstrap interval,
  the two-sided sign-flip p, Holm over the variants per reading. "above chance" when both readings decide it.
- Each variant minus K, paired by track, Holm over the 3: diagnostic (the plan's selection rule needs the fold row).
- `lock`: the share of time the chip's plk is 1 after warm-up; `flips`: plk changes per minute after warm-up.
- `relock`: per boundary inside the run (after warm-up), the time from its entry (the first anchor at or after it)
  until plk is 1 (0 if it stayed on), capped as confidence_study.relock caps tau; and the score's own tau (PL's lock:
  3 matched anchors in a row) beside it.
- Repeatability, over the runs of one track, variant and chip: `spread` (max - min of PL_f), `agree` (the predicted
  hits of each later run against the first's, one-to-one F within AGREE_TOL on the span both cover) and
  `lock_agree` (the share of a LOCK_GRID_S grid where plk equals the first run's).
- The lag: every row is at the run's measured lag (the DAC start plus the rig's calibrated path for the chip's
  platform). Beside it, the offset in LAG_SEARCH_S that maximises the run's real F_f (diagnostic, never used).
- The picker's margin at the kicks (plan §7 item 7a, fixed before any data; diagnostic only), on firmware that streams
  `pkf` [odf, mean]: per human kick the largest odf in PKF_WIN and r = (odf - mean) / PKF_DELTA, whether a transient
  is within PKF_DETECT_S, and the odf between the hits; per chip and track the medians and the shares that clear the
  delta or nearly do; then the plan's fixed test (`margin_verdict`) on whether the absolute delta reads each front
  end's scale.
- With --baseline: plan 7a's picker comparison, this job's runs minus the baseline job's on the same tracks, and the
  rule fixed before its data (`picker_verdict`).

    python tests/tracker/chip_pattern_lock.py --captures DIR [--baseline DIR] [--json out.json] [--md summary.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import pattern_lock_study as PS  # noqa: E402
import verdict as V  # noqa: E402

SCHEMA = "chip-pattern-lock/1"
FRAME_S = 0.016                 # a spectral frame: 256 samples at 16 kHz (pln's unit)
GROUP_S = 0.030                 # a line whose estimate is within this of the previous line's points at the same hit
RISE_FRAMES = 0.3               # pln only falls while it points at one hit: a rise past rounding is the next hit
REACHED_FRAMES = 2.5            # a hit the stream reached: some line pointing at it from no further than this
WARMUP_S = 10.0                 # run_tracker_eval.WARMUP_S, from the run's own start
LOCK_GRID_S = 0.1               # plk sampled on this grid (lock_agree), as pattern_signal_study
AGREE_TOL = 0.025               # s: half the pattern lock's +-50 ms (plan 4.27's `agree`)
LAG_SEARCH_S = C.OFFSET_SEARCH_S  # +-100 ms in 4 ms steps (diagnostic)
VARIANTS = {0: "K", 1: "K_freeze", 2: "K_hold", 3: "K_snare", 4: "K_soft", 5: "K_gate"}
READINGS = ("f", "u")
HORIZONS = (1, 2, 4)
PREDICTORS = ("sig", "fold")    # the record's two: the variant's signal and the chip's fold (the reference)
Q16 = 65536
CLOCK_CHUNK_S = 5.0             # the frame clock's envelope: the earliest line in each chunk
CLOCK_MIN_LINES = 20            # a chunk counts with at least this many lines
CLOCK_TOL_S = 0.008             # half a frame: an envelope chunk further than this from the fitted line fails the run
RECORD_LOSS_MAX = 0.05          # a run may lose at most this share of its cycle records (lines the chip dropped):
#                                 blinky_time's hardware check (PLR_LOST_MAX); the lost cycles' span is skipped
REC_SWITCH = 2                  # records before the variant switch takes effect (the cycle in force, then the next)
SPREAD_GUARD = 0.01             # the phase 4 proposal's condition 2: spread within the fold's + this
FLIPS_GUARD = 1.0               # condition 3: flips within the fold's + this per minute
VALIDITY_MIN_WINDOWS = 3        # plan 4.27's validity: at least this many windows on each side of the lock split
# The picker's margin at the human kicks (plan §7 item 7a, fixed before any pkf data; diagnostic only)
PKF_DELTA = 8.0                 # the fixed delta until OnsetPeakLevel.h: the margin's unit, kept so rows stay comparable
PKF_WIN = (-0.020, 0.080)       # s around a kick: its largest pkf odf, and the mean at that line
PKF_DETECT_S = 0.050            # kickR50's rule: the kick detected when a transient is within this
PKF_BETWEEN_S = 0.100           # a line at least this far from every labelled kick and snare is between the hits
PKF_NEAR = (0.5, 1.0)           # a near miss: 0.5 <= r < 1; r >= 1 clears the delta
# Plan 7a's hypothesis test: the tracks where the chips' kickR50 differed by more than 0.15 (run 48826524811)
PKF_SPLIT_TRACKS = ("dnb-energetic-breakbeat", "dubstep-edm-halftime", "edm-trap-electro", "techno-dub-groove",
                    "techno-machine-drum", "techno-minimal-01", "techno-minimal-emotion")
PKF_SPLIT_MIN = 5               # (i): the lower-recall chip has the larger near-miss share on at least this many
# Plan 7a's picker comparison (two jobs on the same tracks, new picker minus old; fixed before its data)
PICKER_ALPHA = 0.05             # the primary: the nRF52840's kickR50 up, paired two-sided sign-flip p at most this
PICKER_GUARDS = {"drum_f": -0.02, "pl_fold": -0.02, "pl_sig": -0.02, "kick_r50": -0.05, "snare_r50": -0.05}
#                                 every guard, on both chips: the mean change over the tracks is at least this
PICKER_TRACKS_MIN = 18          # every complete review, on both chips, in both jobs
PKF_LOWER_MIN = 14              # (ii): the nRF52840's median odf at the kicks is below the S3's on at least this many


# --- the captures --------------------------------------------------------------------------------------------------


def load_captures(d: Path) -> list[dict]:
    """Every run record (*.json.gz, or *.json) under d, in name order. Records of another schema are refused."""
    out = []
    for p in sorted(list(d.glob("*.json.gz")) + list(d.glob("*.json"))):
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        rec = json.loads(raw)
        if rec.get("schema") != SCHEMA:
            raise ValueError(f"{p.name}: schema {rec.get('schema')!r}, not {SCHEMA}")
        rec["_file"] = p.name
        out.append(rec)
    return out


def column(cap: dict, key: str) -> list:
    m = cap.get("music") or {}
    t = m.get("t") or []
    col = (m.get("fields") or {}).get(key)
    return list(col) if col is not None else [None] * len(t)


def run_lag_s(cap: dict, score: dict | None) -> tuple[float | None, str]:
    """The run's lag (s) and where it came from: the measured audio start for the chip's platform, else the scorer's
    searched lag (said so), else None."""
    a = cap.get("audio_start") or {}
    if a.get("lag_ms") is not None:
        return float(a["lag_ms"]) / 1000.0, "measured"
    lag = ((score or {}).get("drums") or {}).get("lagMs")
    if lag is not None:
        return float(lag) / 1000.0, "searched (no measured audio start)"
    return None, "none"


def track_clock(cap: dict, seek: float, lag: float, duration_s: float) -> np.ndarray:
    """Each line's time on the track clock: t - lag + seek, with the firmware clock's drift across the run (the syncs
    before and after it) spread linearly over the run."""
    return to_track(cap, (cap.get("music") or {}).get("t") or [], seek, lag, duration_s)


def to_track(cap: dict, t, seek: float, lag: float, duration_s: float) -> np.ndarray:
    """Times in s from the audio start (the capture's music lines and transients alike) on the track clock."""
    t = np.asarray(t, float)
    drift = float(((cap.get("clock") or {}).get("drift_ms") or 0.0)) / 1000.0
    if duration_s > 0 and drift:
        t = t + drift * np.clip(t / duration_s, 0.0, 1.0)
    return t - lag + seek


def picker_margin(tau: np.ndarray, pkf: list, kicks: np.ndarray, snares: np.ndarray, trans: np.ndarray,
                  t_from: float, end: float) -> dict | None:
    """Plan 7a's reading on one run (diagnostic only): at each human kick in [t_from, end), the largest pkf odf in
    PKF_WIN and the mean on that line, its margin r = (odf - mean) / PKF_DELTA, and whether a transient is within
    PKF_DETECT_S (kickR50's rule); and the odf on the lines between the hits. None without pkf lines."""
    ok = np.array([isinstance(v, (list, tuple)) and len(v) == 2 and None not in v for v in pkf], bool)
    if not ok.any():
        return None
    t = np.asarray(tau, float)[ok]
    odf = np.array([float(v[0]) for v, o in zip(pkf, ok) if o])
    mean = np.array([float(v[1]) for v, o in zip(pkf, ok) if o])
    kk = np.sort(np.asarray(kicks, float))
    kk = kk[(kk >= t_from) & (kk < end)]
    tr = np.sort(np.asarray(trans, float))
    at, mk, r, det = [], [], [], []
    for k in kk:
        w = np.flatnonzero((t >= k + PKF_WIN[0]) & (t <= k + PKF_WIN[1]))
        if not len(w):
            continue
        i = w[int(np.argmax(odf[w]))]
        at.append(odf[i])
        mk.append(mean[i])
        r.append((odf[i] - mean[i]) / PKF_DELTA)
        j = int(np.searchsorted(tr, k))
        det.append(any(abs(tr[x] - k) <= PKF_DETECT_S for x in (j - 1, j) if 0 <= x < len(tr)))
    hits = np.sort(np.concatenate([np.asarray(kicks, float), np.asarray(snares, float)]))
    span = (t >= t_from) & (t < end)
    if len(hits):
        j = np.searchsorted(hits, t)
        after = np.abs(hits[np.minimum(j, len(hits) - 1)] - t)
        before = np.abs(t - hits[np.maximum(j - 1, 0)])
        span &= np.minimum(after, before) >= PKF_BETWEEN_S
    if not at:
        return {"kicks": 0, "odf_between": PS.num(np.median(odf[span])) if span.any() else None}
    r = np.asarray(r)
    return {"kicks": len(at), "odf_kick": PS.num(np.median(at)), "mean_kick": PS.num(np.median(mk)),
            "odf_between": PS.num(np.median(odf[span])) if span.any() else None,
            "clear": PS.num(np.mean(r >= PKF_NEAR[1])), "near": PS.num(np.mean((r >= PKF_NEAR[0]) & (r < PKF_NEAR[1]))),
            "detected": PS.num(np.mean(det)), "r_median": PS.num(np.median(r))}


# --- predicted hits from pln -----------------------------------------------------------------------------------------


def predicted_hits(tau: np.ndarray, pln: list) -> tuple[np.ndarray, int]:
    """The hits the stream pointed at and reached (see the module's text), sorted, and how many it withdrew first. A
    line starts a new hit when its estimate is more than GROUP_S from the previous line's, or its pln rose by more
    than RISE_FRAMES (the hit it pointed at has passed, or moved later)."""
    hits: list[float] = []
    withdrawn = 0
    cur: list[float] | None = None          # [earliest estimate, smallest pln seen]
    prev_n: float | None = None
    prev_est = 0.0

    def close() -> None:
        nonlocal withdrawn
        if cur is None:
            return
        if cur[1] <= REACHED_FRAMES:
            hits.append(cur[0])
        else:
            withdrawn += 1

    for x, n in zip(tau, pln):
        if n is None:
            close()
            cur, prev_n = None, None
            continue
        est = float(x) + float(n) * FRAME_S
        same = (cur is not None and abs(est - prev_est) <= GROUP_S
                and not (prev_n is not None and n > prev_n + RISE_FRAMES))
        if same:
            cur[0] = min(cur[0], est)
            cur[1] = min(cur[1], float(n))
        else:
            close()
            cur = [est, float(n)]
        prev_n, prev_est = float(n), est
    close()
    return np.sort(np.asarray(hits, float)), int(withdrawn)


def phase_cycles(tau: np.ndarray, ph: list, per: list, hits: np.ndarray) -> list[tuple[float, float, np.ndarray, int]]:
    """The cycles rot-16ths rotates within (see the module's text): (start, period s, the hits inside, bins), one per
    phase wrap, each to the next wrap (the last one at its predecessor's length)."""
    ph_a = np.asarray([np.nan if p is None else float(p) for p in ph], float)
    ok = np.isfinite(ph_a)
    idx = np.flatnonzero(ok)
    wraps = [int(idx[k]) for k in range(1, len(idx)) if ph_a[idx[k]] < ph_a[idx[k - 1]] - 0.5]
    if len(wraps) < 2:
        return []
    starts = [float(tau[i]) for i in wraps]
    out = []
    for k, s in enumerate(starts):
        p = starts[k + 1] - s if k + 1 < len(starts) else starts[-1] - starts[-2]
        if p <= 0:
            continue
        inside = hits[(hits >= s) & (hits < s + p)]
        pf = per[wraps[k]]
        nb = int(pf) if pf is not None and float(pf) >= 2 else max(2, int(round(p / FRAME_S)))
        out.append((s, p, inside, nb))
    return out


# --- the cycle record (sf, plr) ----------------------------------------------------------------------------------------


class Record:
    """One cycle record (PatternLockSignal::writeRecord): [cycle, variant, frame, backQ, pQ, lock, len, "mask",
    foldLen, "fold", foldLock], with the line it came on."""

    __slots__ = ("cycle", "variant", "frame", "back", "period", "lock", "n", "bins", "fn", "fbins", "flock", "line")

    def __init__(self, v: list, line: int):
        if not isinstance(v, list) or len(v) != 11:
            raise ValueError(f"line {line}: a cycle record of {len(v) if isinstance(v, list) else type(v)} fields")
        cyc, var, frame, bq, pq, lock, n, mask, fn, fold, flock = v
        if pq <= 0 or n < 1 or not 0 <= fn <= 264 or lock not in (0, 1) or flock not in (0, 1):
            raise ValueError(f"line {line}: a malformed cycle record {v}")
        self.cycle, self.variant, self.frame = int(cyc), int(var), int(frame)
        self.back, self.period = bq / Q16, pq / Q16
        self.lock, self.flock, self.n, self.fn, self.line = int(lock), int(flock), int(n), int(fn), line
        self.bins, self.fbins = mask_bins(mask, n), mask_bins(fold, fn)

    @property
    def start(self) -> float:
        """The cycle's start, frames on the chip's frame clock (frame f ends at f)."""
        return self.frame - self.back


def mask_bins(h: str, n: int) -> list[int]:
    """A record's mask: ceil(n / 8) bytes of hex, byte i's bit k bin 8 i + k. Malformed masks are refused."""
    raw = bytes.fromhex(h)
    if len(raw) != (n + 7) // 8:
        raise ValueError(f"a mask of {len(raw)} bytes for {n} bins")
    bins = [j for j in range(8 * len(raw)) if (raw[j >> 3] >> (j & 7)) & 1]
    if bins and bins[-1] >= n:
        raise ValueError(f"bin {bins[-1]} in a mask of {n} bins")
    return bins


def records(cap: dict) -> list[Record]:
    """The capture's cycle records in line order, a record sent again (the stream re-armed on the same cycle) once."""
    out: list[Record] = []
    for i, v in enumerate(column(cap, "plr")):
        if v is None:
            continue
        r = Record(v, i)
        if out and r.cycle == out[-1].cycle and r.frame == out[-1].frame:
            continue
        out.append(r)
    return out


def frame_clock(tau: np.ndarray, sf: list) -> tuple[float, float, float]:
    """The chip's frame clock on the track clock: T(f) = c0 + (1 + c1) f FRAME_S, the lower envelope of the lines'
    tau - sf FRAME_S (each line late by its print delay), its minimum per CLOCK_CHUNK_S chunk fitted by least squares.
    Returns (c0, c1, the largest chunk's distance from the line). Fails when the lines can't fix it."""
    ok = np.asarray([x is not None for x in sf], bool)
    if ok.sum() < 2 * CLOCK_MIN_LINES:
        raise ValueError(f"{int(ok.sum())} lines with sf: too few for the frame clock")
    t = np.asarray(tau, float)[ok]
    x = np.asarray([float(v) for v in sf if v is not None]) * FRAME_S
    d = t - x
    k = np.floor((t - t[0]) / CLOCK_CHUNK_S).astype(int)
    xs, ds = [], []
    for c in np.unique(k):
        sel = k == c
        if sel.sum() < CLOCK_MIN_LINES:
            continue
        i = int(np.argmin(d[sel]))
        xs.append(float(x[sel][i]))
        ds.append(float(d[sel][i]))
    if len(xs) < 2:
        raise ValueError(f"{len(xs)} frame-clock chunks of {CLOCK_MIN_LINES}+ lines: too few")
    c1, c0 = np.polyfit(np.asarray(xs), np.asarray(ds), 1)
    res = float(np.max(np.abs(np.asarray(ds) - (c0 + c1 * np.asarray(xs)))))
    if res > CLOCK_TOL_S:
        raise ValueError(f"the frame clock's envelope strays {1000 * res:.1f} ms from its line (limit "
                         f"{1000 * CLOCK_TOL_S:.0f} ms): the chip's frames and the host's lines disagree")
    return float(c0), float(c1), res


def record_cycles(recs: list[Record], clock: tuple[float, float, float]) -> dict[str, list]:
    """Per predictor, one cycle per record on the track clock: (start, period s, predicted times, bins), each bin j of
    n at j / n of the period from the start (C.place: the host's placement); a fold with no pattern abstains."""
    c0, c1, _ = clock
    scale = (1.0 + c1) * FRAME_S
    out: dict[str, list] = {p: [] for p in PREDICTORS}
    for r in recs:
        s = c0 + r.start * scale
        p = r.period * scale
        out["sig"].append((s, p, C.place(s, p, r.bins, r.n), r.n))
        out["fold"].append((s, p, C.place(s, p, r.fbins, r.fn) if r.fn else np.zeros(0), r.fn))
    return out


def record_flips(recs: list[Record], clock: tuple[float, float, float], key: str, t_from: float,
                 t_end: float) -> dict:
    """A predictor's lock from the records (it changes only at a report): its share of the time and its changes per
    minute over [t_from, t_end). key: "lock" (the signal's) or "flock" (the fold's)."""
    if t_end <= t_from or not recs:
        return {"lock": None, "flips": None}
    c0, c1, _ = clock
    at = np.asarray([c0 + r.frame * (1.0 + c1) * FRAME_S for r in recs])
    k = np.asarray([getattr(r, key) for r in recs], int)
    grid = np.arange(t_from, t_end, LOCK_GRID_S)
    on = step_at(at, k, grid)
    ch = np.flatnonzero(k[1:] != k[:-1]) + 1
    n = int(((at[ch] >= t_from) & (at[ch] < t_end)).sum())
    return {"lock": float(on.mean()), "flips": n / ((t_end - t_from) / 60.0)}


def lost_spans(recs: list[Record], clock: tuple[float, float, float]) -> list[tuple[float, float]]:
    """Where cycle records were lost, on the track clock: from the end of the cycle before each gap in the cycle
    numbers (its start plus its period, where its predictions end) to the start of the cycle after it."""
    c0, c1, _ = clock
    scale = (1.0 + c1) * FRAME_S
    return [(c0 + (a.start + a.period) * scale, c0 + b.start * scale)
            for a, b in zip(recs, recs[1:]) if b.cycle - a.cycle > 1 and b.start > a.start + a.period]


def in_spans(t: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """Which of the times fall in any of the [lo, hi) spans."""
    t = np.asarray(t, float)
    out = np.zeros(len(t), bool)
    for lo, hi in spans:
        out |= (t >= lo) & (t < hi)
    return out


def record_rows(rec: dict, cap: dict, tau: np.ndarray, truth: "Truth", t_from: float, end: float, starts: list,
                bt: list, dc, pln_hits: np.ndarray) -> dict:
    """The record's rows for one run on one chip (the module's text), or {"error": ...}."""
    recs = records(cap)
    if len(recs) < 2:
        return {"error": f"{len(recs)} cycle records"}
    lost = sum(max(0, b.cycle - a.cycle - 1) for a, b in zip(recs, recs[1:]))
    if any(b.cycle <= a.cycle or b.frame <= a.frame for a, b in zip(recs, recs[1:])):
        return {"error": "cycle records out of order"}
    if lost > RECORD_LOSS_MAX * (recs[-1].cycle - recs[0].cycle + 1):
        return {"error": f"{lost} of {recs[-1].cycle - recs[0].cycle + 1} cycle records lost"}
    want = int(rec["unit"]["variant"])
    wrong = [r.cycle for r in recs[REC_SWITCH:] if r.variant != want]
    if wrong:
        return {"error": f"{len(wrong)} cycle records on another variant than {want} (first cycle {wrong[0]})"}
    try:
        clock = frame_clock(tau, column(cap, "sf"))
    except ValueError as e:
        return {"error": str(e)}
    cyc = record_cycles(recs, clock)
    gaps = lost_spans(recs, clock)          # the lost cycles: their anchors neither hits nor misses
    skip = in_spans(truth.anchors.t, gaps)
    anchors_t = truth.anchors.t[~skip]
    if skip.any():
        dc = np.sort(np.concatenate([np.zeros(0) if dc is None else np.asarray(dc, float), truth.anchors.t[skip]]))
    out: dict = {"records": len(recs), "records_lost": lost, "lost_s": round(sum(hi - lo for lo, hi in gaps), 3),
                 "anchors_skipped": int(skip.sum()), "clock_ms": round(1000 * clock[2], 2),
                 "clock_ppm": round(1e6 * clock[1], 1), "PL": {}, "F": {}}
    h1: dict = {}
    for p in PREDICTORS:
        for h in HORIZONS:
            res = C.pattern_lock(cyc[p], anchors_t, bt, starts, end, h, [], dontcare=dc, exact_q=truth.q)   # exact chance
            sampled(out, f"{p}_h{h}", res)
            mic = C.lock_micro(res)
            out["PL"][f"{p}_h{h}"] = {r: PS.num(mic[r]["PL"]) for r in READINGS}
            out["F"][f"{p}_h{h}"] = {r: PS.num(mic[r]["F"]) for r in READINGS}
            if h == 1:
                out[f"pred_{p}"] = np.asarray(res["pred"], float)
                h1[p] = res
                # The bar null (2026-12-21, confidence_study.bar_cycles): the same predictions against a chance level
                # rotated within the music's bars, one for every predictor and cycle length. Read beside rot-16ths.
                bars = C.bar_cycles(cyc[p], 1, truth.grid["origin_s"], truth.grid["beat_s"])
                rb = C.pattern_lock(cyc[p], anchors_t, bt, starts, end, 1, [], dontcare=dc, null_cycles=bars,
                                    exact_q=truth.q)
                sampled(out, f"{p}_h1_bar", rb)
                out["PL"][f"{p}_h1_bar"] = {r: PS.num(C.lock_micro(rb)[r]["PL"]) for r in READINGS}
    out["flips"] = {p: record_flips(recs, clock, k, t_from, end) for p, k in (("sig", "lock"), ("fold", "flock"))}
    out["diag"] = {p: record_diag(recs, clock, cyc[p], h1[p], truth, t_from, starts, key, anchors_t)
                   for p, key in (("sig", "lock"), ("fold", "flock"))}
    span = (t_from, end)
    out["rec_vs_pln_agree"] = agreement(out["pred_sig"], pln_hits, span)
    return out


def sampled(out: dict, name: str, res: dict) -> None:
    """Note a chance level that expected_lock_windows estimated from draws (its sweep passed EXACT_MAX_STATES): the
    record's "null_sampled" maps the row to the state count that stopped the sweep. Absent where every row is exact."""
    d = res["draws"][0] if res["draws"] else {}
    if str(d.get("null", "exact")).startswith("sampled"):
        out.setdefault("null_sampled", {})[name] = d["states"]


# --- where a predictor wins or loses: per-run diagnostics from the record (never deciding) --------------------------


def near_duplicate_share(cycles: list, t_from: float, tol: float = C.PL_TOL) -> float | None:
    """The share of a predictor's cycles (start, period, predicted times, n; starting at or after t_from, with at least
    one prediction) holding two predictions closer than tol on the circle of the cycle (the last against the first a
    period on): two peaks inside one match window, of which at most one can be a hit."""
    n = k = 0
    for c in cycles:
        s0, p, t = c[0], c[1], np.sort(np.asarray(c[2], float))
        if s0 < t_from or not len(t):
            continue
        n += 1
        if len(t) > 1:
            gaps = np.diff(np.append(t, t[0] + p))
            k += bool(gaps.min() < tol)
    return k / n if n else None


def grid_16ths(times: np.ndarray, grid: dict) -> list[float] | None:
    """Where events sit on the music's beat, as the share at each 16th of it (0 the beat, 2 the 8th off-beat), from
    the review's grid (track_grid's origin and beat). None for no events."""
    t = np.asarray(times, float)
    if not len(t):
        return None
    k = np.round((t - grid["origin_s"]) / grid["beat_s"] * 4).astype(int) % 4
    return [round(float(x), 4) for x in np.bincount(k, minlength=4) / len(t)]


def lock_validity(at: np.ndarray, lock: np.ndarray, starts: list, f_win, min_windows: int = VALIDITY_MIN_WINDOWS
                  ) -> float | None:
    """Plan 4.27's `validity` (R7: a confidence is judged by whether it predicts correctness): the mean window F where
    the lock is on for at least half the window, minus where it is less. at, lock: the lock's steps (it changes only
    at a report); f_win: the predictor's own window F (PL_f's, h = 1) per window start. None with fewer than
    min_windows scored windows on either side."""
    on, off = [], []
    for w0, f in zip(starts, f_win):
        if f is None or not np.isfinite(f):
            continue
        grid = np.arange(w0, w0 + C.WIN_S, LOCK_GRID_S)
        (on if step_at(at, lock, grid).mean() >= 0.5 else off).append(float(f))
    if len(on) < min_windows or len(off) < min_windows:
        return None
    return float(np.mean(on) - np.mean(off))


def record_diag(recs: list[Record], clock: tuple[float, float, float], cycles: list, res: dict, truth: "Truth",
                t_from: float, starts: list, key: str, anchors_t: np.ndarray | None = None) -> dict:
    """One predictor's diagnostics on one run (h = 1, from its pattern_lock result): precision and recall against the
    anchors, predicted bins per cycle, the near-duplicate share, where its false predictions sit on the beat, its
    lock's share and validity, and the anchors per cycle. anchors_t: the anchors scored (lost records' left out);
    default the review's."""
    real = res["real"]
    m = int(real["n_matches"])
    fp = np.asarray(real["unmatched"], float)
    inside = int(np.asarray(real["inside"]).sum())
    c0, c1, _ = clock
    at = np.asarray([c0 + r.frame * (1.0 + c1) * FRAME_S for r in recs])
    lk = np.asarray([getattr(r, key) for r in recs], int)
    live = [c for c in cycles if c[0] >= t_from]
    ends = [c[0] + c[1] for c in live]
    a = truth.anchors.t if anchors_t is None else anchors_t
    n_anch = int(((a >= live[0][0]) & (a < ends[-1])).sum()) if live else 0
    return {
        "P": None if m + len(fp) == 0 else m / (m + len(fp)),
        "R": None if inside == 0 else m / inside,
        "bins_per_cycle": mean_of([len(c[2]) for c in live]),
        "anchors_per_cycle": None if not live else n_anch / len(live),
        "near_dup": near_duplicate_share(cycles, t_from),
        "fp_16ths": grid_16ths(fp[fp >= t_from], truth.grid),
        "lock": None if not len(at) else float(step_at(at, lk, np.arange(t_from, starts[-1] + C.WIN_S,
                                                                          LOCK_GRID_S)).mean()) if starts else None,
        "validity": lock_validity(at, lk, starts, list(real["F_f"])),
    }


# --- the lock state --------------------------------------------------------------------------------------------------


def step_at(times: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """A step function sampled on a grid (0 before the first sample)."""
    i = np.searchsorted(times, grid, side="right") - 1
    return np.where(i >= 0, vals[np.maximum(i, 0)], 0)


def lock_rows(tau: np.ndarray, plk: list, t_from: float, t_end: float) -> dict:
    """plk's share of time on and its changes per minute, over [t_from, t_end)."""
    k = np.asarray([0 if v is None else int(v) for v in plk], int)
    if t_end <= t_from or not len(k):
        return {"lock": None, "flips": None}
    grid = np.arange(t_from, t_end, LOCK_GRID_S)
    on = step_at(tau, k, grid)
    sel = (tau >= t_from) & (tau < t_end)
    ch = np.flatnonzero(k[1:] != k[:-1]) + 1
    flips = int(sel[ch].sum())
    return {"lock": float(on.mean()), "flips": flips / ((t_end - t_from) / 60.0)}


def plk_relock(tau: np.ndarray, plk: list, anchors_t: np.ndarray, boundaries: list[float], t_end: float) -> list[dict]:
    """Per boundary: the time from its entry (the first anchor at or after it) until plk is on, 0 if on at the entry,
    capped (not locked) at the next boundary, t_end or the entry + TAU_CAP_S."""
    k = np.asarray([0 if v is None else int(v) for v in plk], int)
    out = []
    bt = sorted(boundaries)
    for b in bt:
        i0 = int(np.searchsorted(anchors_t, b, side="left"))
        if i0 >= len(anchors_t):
            continue
        a0 = float(anchors_t[i0])
        if a0 >= t_end:
            continue
        nxt = next((x for x in bt if x > a0), np.inf)
        cap = min(nxt, t_end, a0 + C.TAU_CAP_S)
        sel = (tau >= a0) & (tau < cap)
        on_at = step_at(tau, k, np.asarray([a0]))[0]
        if on_at:
            out.append({"t": b, "entry": a0, "tau": 0.0, "locked": True})
            continue
        j = np.flatnonzero(sel & (k == 1))
        if len(j):
            out.append({"t": b, "entry": a0, "tau": float(tau[j[0]] - a0), "locked": True})
        else:
            out.append({"t": b, "entry": a0, "tau": float(cap - a0), "locked": False})
    return out


def agreement(a: np.ndarray, b: np.ndarray, span: tuple[float, float], tol: float = AGREE_TOL) -> float | None:
    a = np.sort(a[(a >= span[0]) & (a < span[1])])
    b = np.sort(b[(b >= span[0]) & (b < span[1])])
    if not len(a) and not len(b):
        return None
    return 2 * len(C.pair_index(a, b, tol)) / (len(a) + len(b))


# --- one track's truth -------------------------------------------------------------------------------------------------


class Truth:
    """A review's anchors, boundaries, 16th and minor hits (pattern_lock_study.study_track's)."""

    def __init__(self, stem: str, corpus: Path, track_s: float):
        from blinky_scoring import adtof_refine as AR
        from blinky_scoring.drum_scoring import load_drum_labels
        labels = load_drum_labels(corpus / "drums_human" / f"{stem}.drums.json",
                                  corpus / f"{stem}.onsets_consensus.json")
        self.stem = stem
        self.kicks = np.sort(np.asarray(labels.kicks, float))
        self.snares = np.sort(np.asarray(labels.snares, float))
        self.anchors = C.pattern_anchors(labels.kicks, labels.snares)
        self.bnd = C.lock_boundaries(C.label_breaks(labels.kicks), C.owner_markers(corpus, stem) or [])
        self.grid = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), float(track_s))
        self.q = self.grid["beat_s"] / 4
        self.minor, self.minor_src = C.dontcare_events(labels, corpus / f"{stem}.onsets_consensus.json",
                                                       self.grid["beat_s"])


# --- one run on one chip -----------------------------------------------------------------------------------------------


def score_run(rec: dict, chip: str, truth: Truth, offset: float = 0.0, null: bool = True) -> dict:
    """One run's rows on one chip at its measured lag (+ offset s, the lag search's)."""
    entry = rec["chips"][chip]
    cap, score = entry["capture"], entry.get("score")
    lag, lag_src = run_lag_s(cap, score)
    if lag is None:
        return {"error": "no lag: neither a measured audio start nor a searched lag"}
    seek, dur = float(rec["seek_s"]), float(rec["duration_ms"]) / 1000.0
    tau = track_clock(cap, seek, lag + offset, dur)
    pln, plk = column(cap, "pln"), column(cap, "plk")
    hits, withdrawn = predicted_hits(tau, pln)
    cyc = phase_cycles(tau, column(cap, "ph"), column(cap, "per"), hits)
    t_from, end = seek + WARMUP_S, seek + dur - lag
    starts = [w for w in C.span_window_starts(end) if w >= t_from]
    bt = [b.t for b in truth.bnd if b.t >= t_from]
    dc = None if len(truth.minor) == 0 else np.asarray(truth.minor, float)
    out: dict = {"lag_s": lag + offset, "lag_source": lag_src, "hits": int(len(hits)), "withdrawn": withdrawn,
                 "cycles": len(cyc), "windows": len(starts), "lines": len(tau)}
    drums = (score or {}).get("drums") or {}
    out["input"] = {"transients_per_s": len(cap.get("transients") or []) / dur, "kick_r50": drums.get("kickR50"),
                    "snare_r50": drums.get("snareR50"), "drum_f": drums.get("drumF")}
    trans = to_track(cap, [x["t"] for x in cap.get("transients") or []], seek, lag + offset, dur)
    margin = picker_margin(tau, column(cap, "pkf"), truth.kicks, truth.snares, trans, t_from, end)
    if margin is not None:
        out["input"]["margin"] = margin
    if not cyc or not starts:
        return {**out, "error": "no cycles or no windows"}
    res = C.pattern_lock(cyc, truth.anchors.t, bt, starts, end, 1, [], dontcare=dc, exact_q=truth.q if null else None)
    mic = C.lock_micro(res) if null else None
    if null and any(v is not None for v in column(cap, "plr")):
        rr = record_rows(rec, cap, tau, truth, t_from, end, starts, bt, dc, hits)
        if "error" in rr:
            return {**out, "error": f"cycle record: {rr['error']}"}
        out["record"] = {k: v for k, v in rr.items() if not k.startswith("pred_")}
        out["pred_rec"] = rr["pred_sig"].tolist()
    out.update({
        "F": {r: PS.num(C.micro_f(res["real"], None, r)) for r in READINGS},
        "PL": {r: PS.num(mic[r]["PL"]) for r in READINGS} if mic else None,
        "F0": {r: PS.num(mic[r]["F0"]) for r in READINGS} if mic else None,
        "lock_share_PL": list(res["lock_share"]),
        "relock_PL": [None if x is None else {"t": b, "tau": x["tau"], "locked": x["locked"]}
                      for b, x in zip(sorted(bt), res["relock"])],
        "relock_plk": plk_relock(tau, plk, truth.anchors.t, bt, end),
        **lock_rows(tau, plk, t_from, end),
        "span": [t_from, end],
        "pred": hits.tolist(),
        "plk_t": tau.tolist(), "plk": [0 if v is None else int(v) for v in plk],
    })
    return out


def lag_search(rec: dict, chip: str, truth: Truth) -> dict:
    """The offset (ms, added to the measured lag) that maximises the run's real micro F_f (the middle of the plateau
    of offsets that tie), and that F beside the F at offset 0. Diagnostic only."""
    fs = []
    for off in LAG_SEARCH_S:
        r = score_run(rec, chip, truth, float(off), null=False)
        fs.append(r["F"]["f"] if "F" in r and r["F"]["f"] is not None else -1.0)
    best = max(fs)
    tied = [float(o) for o, f in zip(LAG_SEARCH_S, fs) if f >= best - 1e-9]  # the +-50 ms match makes plateaus
    i0 = int(np.argmin(np.abs(LAG_SEARCH_S)))
    return {"best_offset_ms": round(1000 * float(np.median(tied)), 1), "F_best": round(best, 4),
            "F_at_0": round(fs[i0], 4)}


# --- the report ----------------------------------------------------------------------------------------------------


def mean_of(v: list) -> float | None:
    a = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    return round(float(np.mean(a)), 4) if a else None


def repeatability(runs: list[dict]) -> dict:
    """spread, agree, lock_agree over one (track, variant, chip)'s runs (the first is the reference)."""
    ok = [r for r in runs if "PL" in r and r["PL"]]
    if len(ok) < 2:
        return {"spread": None, "agree": None, "lock_agree": None, "agree_record": None}
    pls = [r["PL"]["f"] for r in ok]
    spread = float(max(pls) - min(pls)) if all(p is not None for p in pls) else None
    base = ok[0]
    agree, lagree = [], []
    for r in ok[1:]:
        span = (max(base["span"][0], r["span"][0]), min(base["span"][1], r["span"][1]))
        agree.append(agreement(np.asarray(r["pred"]), np.asarray(base["pred"]), span))
        grid = np.arange(span[0], span[1], LOCK_GRID_S)
        a = step_at(np.asarray(base["plk_t"]), np.asarray(base["plk"]), grid)
        b = step_at(np.asarray(r["plk_t"]), np.asarray(r["plk"]), grid)
        lagree.append(float((a == b).mean()) if len(grid) else None)
    rec_agree = []
    if all("pred_rec" in r for r in ok):
        for r in ok[1:]:
            span = (max(base["span"][0], r["span"][0]), min(base["span"][1], r["span"][1]))
            rec_agree.append(agreement(np.asarray(r["pred_rec"]), np.asarray(base["pred_rec"]), span))
    return {"spread": spread, "agree": mean_of(agree), "lock_agree": mean_of(lagree),
            "agree_record": mean_of(rec_agree) if rec_agree else None}


def evaluate(recs: list[dict], corpus: Path, search: bool = True) -> dict:
    """Every run scored, then the rows per chip and variant (the module's text)."""
    truths: dict[str, Truth] = {}
    runs: dict = {}            # chip -> variant -> track -> [run rows]
    meta = {"jobs": sorted({r.get("job") for r in recs}), "versions": sorted({str(r.get("version")) for r in recs}),
            "shas": sorted({str(r.get("sha")) for r in recs}), "runs": len(recs), "failed": []}
    for rec in recs:
        if rec.get("failed"):
            meta["failed"].append(rec["_file"])
            continue
        u = rec["unit"]
        if u["track"] not in truths:
            truths[u["track"]] = Truth(u["track"], corpus, float(rec["track_s"]))
        t = truths[u["track"]]
        for chip in rec["chips"]:
            row = score_run(rec, chip, t)
            row.update(file=rec["_file"], run=u["run"])
            if search and "error" not in row:
                row["lag_search"] = lag_search(rec, chip, t)
            runs.setdefault(chip, {}).setdefault(u["variant"], {}).setdefault(u["track"], []).append(row)
    chips = {}
    for chip, by_v in sorted(runs.items()):
        chips[chip] = chip_rows(by_v)
        rec_rows = record_chip_rows(by_v)
        for n, r in rec_rows.items():
            chips[chip][n]["record"] = r
    inp = input_rows(runs)
    return {"meta": meta, "chips": chips, "input": inp,
            "margin_verdict": margin_verdict(inp) if any(c.get("margin") for c in inp.values()) else None,
            "minor": {t: truths[t].minor_src for t in sorted(truths)},
            "runs": {c: {VARIANTS[v]: {t: [{k: x for k, x in r.items() if k not in ("pred", "plk_t", "plk", "pred_rec")}
                                            for r in rs] for t, rs in sorted(bt.items())}
                         for v, bt in sorted(by_v.items())} for c, by_v in sorted(runs.items())}}


def chip_rows(by_v: dict) -> dict:
    pl = {r: {} for r in READINGS}      # reading -> variant -> {track: mean PL over runs}
    out: dict = {}
    for v, by_t in sorted(by_v.items()):
        name = VARIANTS[v]
        for r in READINGS:
            pl[r][name] = {t: mean_of([x["PL"][r] for x in rs if x.get("PL")]) for t, rs in by_t.items()}
        all_runs = [x for rs in by_t.values() for x in rs if "error" not in x]
        rep = [repeatability(rs) for rs in by_t.values()]
        rel = [x for r_ in all_runs for x in r_["relock_plk"]]
        rel_pl = [x for r_ in all_runs for x in r_["relock_PL"] if x is not None]
        ls = [r_["lock_share_PL"] for r_ in all_runs]
        lag = [r_["lag_search"] for r_ in all_runs if "lag_search" in r_]
        out[name] = {
            "tracks": len(by_t), "runs": len(all_runs), "errors": sum("error" in x for rs in by_t.values() for x in rs),
            "lock": mean_of([x["lock"] for x in all_runs]), "flips_per_min": mean_of([x["flips"] for x in all_runs]),
            "relock_plk": {"n": len(rel), "locked": mean_of([float(x["locked"]) for x in rel]),
                           "tau_mean": mean_of([x["tau"] for x in rel]),
                           "tau_median": None if not rel else round(float(np.median([x["tau"] for x in rel])), 3)},
            "relock_PL": {"n": len(rel_pl), "locked": mean_of([float(x["locked"]) for x in rel_pl]),
                          "tau_mean": mean_of([x["tau"] for x in rel_pl])},
            "lock_share_PL": round(sum(a for a, _ in ls) / sum(b for _, b in ls), 4) if ls and sum(b for _, b in ls) else None,
            "spread": mean_of([x["spread"] for x in rep]), "agree": mean_of([x["agree"] for x in rep]),
            "lock_agree": mean_of([x["lock_agree"] for x in rep]),
            "agree_record": mean_of([x["agree_record"] for x in rep]),
            "lag_ms": mean_of([1000 * x["lag_s"] for x in all_runs]),
            "lag_search_best_ms_median": None if not lag else float(np.median([x["best_offset_ms"] for x in lag])),
            "F_at_best_minus_at_0": mean_of([x["F_best"] - x["F_at_0"] for x in lag]),
            "withdrawn_per_run": mean_of([x["withdrawn"] for x in all_runs]),
            "hits_per_run": mean_of([x["hits"] for x in all_runs]),
        }
    names = list(out)
    s = {r: {n: V.summarize(pl[r][n]) for n in names} for r in READINGS}
    adj = {r: V.holm({n: s[r][n]["p_two_sided"] for n in names}) for r in READINGS}
    for n in names:
        out[n]["PL_f"], out[n]["PL_u"] = s["f"][n], s["u"][n]
        out[n]["holm_f"], out[n]["holm_u"] = adj["f"][n], adj["u"][n]
        out[n]["reading"] = V.primary_reading(s["f"][n], s["u"][n], adj["f"][n], adj["u"][n])
    if "K" in names:
        others = [n for n in names if n != "K"]
        for r in READINGS:
            d = {n: V.summarize({t: (None if pl[r][n].get(t) is None or pl[r]["K"].get(t) is None
                                     else pl[r][n][t] - pl[r]["K"][t]) for t in pl[r][n]}) for n in others}
            a = V.holm({n: d[n]["p_two_sided"] for n in others})
            for n in others:
                out[n][f"minus_K_{r}"] = {**d[n], "holm": a[n]}
    return out


DIAG_SCALARS = ("P", "R", "bins_per_cycle", "anchors_per_cycle", "near_dup", "lock", "validity")


def diag_rows(runs: dict) -> dict:
    """The record diagnostics of one variant (track -> its runs' record rows): per predictor each scalar's per-track
    mean over runs, summarized over tracks (verdict.summarize: the mean, its interval, the sign-flip p, the per-track
    values; never a reading), the false predictions' place on the beat per track, and the signal minus the fold for
    P, R and bins per cycle. Diagnostics: they decide nothing (plan 4.27's validity decides only whether a phase 4
    proposal may gate on the lock)."""
    out: dict = {}
    per: dict = {}
    for p in PREDICTORS:
        out[p] = {}
        for k in DIAG_SCALARS:
            per[(p, k)] = {t: mean_of([x["diag"][p][k] for x in rs if "diag" in x]) for t, rs in runs.items()}
            out[p][k] = V.summarize(per[(p, k)])
        fp = {}
        for t, rs in runs.items():
            v = [x["diag"][p]["fp_16ths"] for x in rs if "diag" in x and x["diag"][p]["fp_16ths"] is not None]
            fp[t] = None if not v else [round(float(x), 4) for x in np.mean(np.asarray(v), axis=0)]
        out[p]["fp_16ths"] = fp
    out["sig_minus_fold"] = {k: V.summarize({t: (None if per[("sig", k)][t] is None or per[("fold", k)][t] is None
                                                 else per[("sig", k)][t] - per[("fold", k)][t]) for t in runs})
                             for k in ("P", "R", "bins_per_cycle")}
    return out


def input_rows(runs: dict) -> dict:
    """What each chip heard, per track over every run of every variant (the input is the variant's only through its
    timing): transients per second and the drum recall the box's scorer reports (kickR50, snareR50)."""
    out: dict = {}
    for chip, by_v in sorted(runs.items()):
        by_t: dict = {}
        for by_track in by_v.values():
            for t, rs in by_track.items():
                by_t.setdefault(t, []).extend(x["input"] for x in rs if "input" in x)
        out[chip] = {k: {t: mean_of([x[k] for x in xs]) for t, xs in sorted(by_t.items())}
                     for k in ("transients_per_s", "kick_r50", "snare_r50", "drum_f")}
        mg = {t: [x["margin"] for x in xs if x.get("margin") and x["margin"].get("kicks")] for t, xs in by_t.items()}
        out[chip]["margin"] = {t: {k: mean_of([m.get(k) for m in ms]) for k in MARGIN_KEYS}
                               for t, ms in sorted(mg.items()) if ms}
    return out


MARGIN_KEYS = ("odf_kick", "mean_kick", "odf_between", "clear", "near", "detected", "r_median")


def margin_verdict(inp: dict, a: str = "nrf52840", b: str = "esp32s3") -> dict:
    """Plan 7a's test, fixed before the data: the absolute delta reads each front end's scale when (i) on at least
    PKF_SPLIT_MIN of PKF_SPLIT_TRACKS the chip with the lower kickR50 has the larger near-miss share, and (ii) the
    nRF52840's median odf at the kicks is below the S3's on at least PKF_LOWER_MIN tracks. Diagnostic only."""
    if a not in inp or b not in inp:
        return {"error": f"needs both chips ({a}, {b})"}
    ma, mb = inp[a]["margin"], inp[b]["margin"]
    split = []
    for t in PKF_SPLIT_TRACKS:
        ka, kb = inp[a]["kick_r50"].get(t), inp[b]["kick_r50"].get(t)
        na, nb = (ma.get(t) or {}).get("near"), (mb.get(t) or {}).get("near")
        if None in (ka, kb, na, nb) or ka == kb:
            continue
        lo_near, hi_near = (na, nb) if ka < kb else (nb, na)
        split.append({"track": t, "lower": a if ka < kb else b, "lower_near": lo_near, "higher_near": hi_near,
                      "yes": lo_near > hi_near})
    both = [t for t in sorted(set(ma) & set(mb)) if ma[t].get("odf_kick") is not None
            and mb[t].get("odf_kick") is not None]
    lower = [t for t in both if ma[t]["odf_kick"] < mb[t]["odf_kick"]]
    i_yes, ii_yes = sum(x["yes"] for x in split), len(lower)
    holds = i_yes >= PKF_SPLIT_MIN and ii_yes >= PKF_LOWER_MIN
    return {"i": {"yes": i_yes, "of": len(split), "need": PKF_SPLIT_MIN, "tracks": split},
            "ii": {"yes": ii_yes, "of": len(both), "need": PKF_LOWER_MIN},
            "holds": holds,
            "reading": "the delta reads each front end's scale" if holds
            else "not the scale: read the ODF's shape next (the max rule and the gap at the kicks)"}


def picker_tables(rep: dict) -> dict:
    """Per chip, per metric, per track: the mean over the report's runs (evaluate()'s report) of what the picker
    comparison reads. pl_*: the pattern lock at h = 1 from the cycle records, the mean of its two readings."""
    out: dict = {}
    for chip, by_v in rep["runs"].items():
        by_t: dict = {}
        for by_track in by_v.values():
            for t, rs in by_track.items():
                by_t.setdefault(t, []).extend(rs)
        tab: dict = {k: {t: mean_of([(x.get("input") or {}).get(k) for x in rs]) for t, rs in by_t.items()}
                     for k in ("kick_r50", "snare_r50", "drum_f", "transients_per_s")}
        for p in PREDICTORS:
            tab[f"pl_{p}"] = {}
            for t, rs in by_t.items():
                vals = [[((x.get("record") or {}).get("PL") or {}).get(f"{p}_h1", {}).get(r) for r in READINGS]
                        for x in rs]
                tab[f"pl_{p}"][t] = mean_of([None if None in v else sum(v) / len(v) for v in vals])
        out[chip] = tab
    return out


def picker_verdict(new: dict, old: dict, a: str = "nrf52840", b: str = "esp32s3") -> dict:
    """Plan 7a's rule for the new picker, fixed before its data: adopt when the nRF52840's kickR50 rises (paired over the
    tracks, sign-flip p <= PICKER_ALPHA) and every guard holds on both chips. A chip or a track missing from either job
    is an error, never a smaller comparison."""
    tn, to = picker_tables(new), picker_tables(old)
    rows: dict = {}
    for c in (a, b):
        if c not in tn or c not in to:
            return {"error": f"{c} is missing from a job"}
        rows[c] = {}
        for k in (*PICKER_GUARDS, "transients_per_s"):
            x, y = tn[c][k], to[c][k]
            d = {t: x[t] - y[t] for t in sorted(set(x) & set(y)) if x[t] is not None and y[t] is not None}
            if len(d) < PICKER_TRACKS_MIN or set(x) != set(y):
                return {"error": f"{c} {k}: {len(d)} tracks in both jobs, not {PICKER_TRACKS_MIN}"}
            rows[c][k] = {**V.summarize(d), "old": mean_of([y[t] for t in d]), "new": mean_of([x[t] for t in d]),
                          "per_track": {t: round(v, 4) for t, v in d.items()}}
    p = rows[a]["kick_r50"]
    primary = bool(p["mean"] > 0 and p["p_two_sided"] <= PICKER_ALPHA)
    broken = [f"{c} {k}: {rows[c][k]['mean']:+.3f} (at least {g:+.2f})" for c in (a, b)
              for k, g in PICKER_GUARDS.items() if rows[c][k]["mean"] < g]
    return {"rows": rows, "primary": primary, "guards_broken": broken, "adopt": primary and not broken}


def picker_markdown(v: dict, new: dict, old: dict) -> str:
    out = ["", "## The picker, new minus old (plan 7a; the rule fixed before the data)", "",
           f"New: {', '.join(new['meta']['versions'])} (job {', '.join(map(str, new['meta']['jobs']))}); "
           f"old: {', '.join(old['meta']['versions'])} (job {', '.join(map(str, old['meta']['jobs']))})", ""]
    if "error" in v:
        return "\n".join([*out, f"**No verdict:** {v['error']}", ""])
    out += ["| chip | metric | old | new | change | guard |", "|---|---|---|---|---|---|"]
    for c, ks in v["rows"].items():
        for k, s in ks.items():
            g = PICKER_GUARDS.get(k)
            out.append(f"| {c} | {k} | {V.f(s['old'])} | {V.f(s['new'])} | {V.line(s)} | "
                       f"{'' if g is None else f'{g:+.2f}'} |")
    out += ["", f"**Primary** (nrf52840 kick_r50 up, p <= {PICKER_ALPHA}): {'yes' if v['primary'] else 'no'}",
            f"**Guards broken:** {'; '.join(v['guards_broken']) or 'none'}",
            f"**Adopt:** {'yes' if v['adopt'] else 'no'}", ""]
    return "\n".join(out)


def record_chip_rows(by_v: dict) -> dict:
    """The record's rows per variant on one chip (the module's text): the fold row (primary), h = 2 and 4 against the
    fold (secondary), each predictor's own PL, spread, flips and lock, and the phase 4 proposal's conditions 1-3.
    Variants without records are left out (firmware before the record)."""
    out: dict = {}
    diffs: dict = {}     # (variant, h, reading) -> {track: sig - fold}
    for v, by_t in sorted(by_v.items()):
        name = VARIANTS[v]
        runs = {t: [x["record"] for x in rs if "record" in x] for t, rs in by_t.items()}
        runs = {t: rs for t, rs in runs.items() if rs}
        if not runs:
            continue
        row: dict = {"tracks": len(runs), "runs": sum(len(rs) for rs in runs.values()),
                     "records_lost": sum(x["records_lost"] for rs in runs.values() for x in rs),
                     "null_sampled": sum(len(x.get("null_sampled", {})) for rs in runs.values() for x in rs),
                     "clock_ms_max": max(x["clock_ms"] for rs in runs.values() for x in rs),
                     "rec_vs_pln_agree": mean_of([x["rec_vs_pln_agree"] for rs in runs.values() for x in rs]),
                     "own": {}, "spread": {}, "flips_per_min": {}, "lock": {}}
        per: dict = {}
        for p in PREDICTORS:
            for h in HORIZONS:
                for r in READINGS:
                    per[(p, h, r)] = {t: mean_of([x["PL"][f"{p}_h{h}"][r] for x in rs]) for t, rs in runs.items()}
                    row["own"][f"{p}_h{h}_{r}"] = V.summarize(per[(p, h, r)])
            sp = []
            for rs in runs.values():
                vals = [x["PL"][f"{p}_h1"]["f"] for x in rs]
                if len(vals) >= 2 and all(x is not None for x in vals):
                    sp.append(max(vals) - min(vals))
            row["spread"][p] = mean_of(sp)
            row["flips_per_min"][p] = mean_of([x["flips"][p]["flips"] for rs in runs.values() for x in rs])
            row["lock"][p] = mean_of([x["flips"][p]["lock"] for rs in runs.values() for x in rs])
        row["diag"] = diag_rows(runs)
        bar = {p: {t: mean_of([x["PL"][f"{p}_h1_bar"]["f"] for x in rs if f"{p}_h1_bar" in x["PL"]])
                   for t, rs in runs.items()} for p in PREDICTORS}
        for p in PREDICTORS:
            row["own"][f"{p}_h1_bar_f"] = V.summarize(bar[p])
        row["minus_fold_h1_bar_f"] = V.summarize(
            {t: (None if bar["sig"].get(t) is None or bar["fold"].get(t) is None else bar["sig"][t] - bar["fold"][t])
             for t in runs})
        for h in HORIZONS:
            for r in READINGS:
                d = {t: (None if per[("sig", h, r)].get(t) is None or per[("fold", h, r)].get(t) is None
                         else per[("sig", h, r)][t] - per[("fold", h, r)][t]) for t in runs}
                diffs[(name, h, r)] = d
                row[f"minus_fold_h{h}_{r}"] = V.summarize(d)
        out[name] = row
    names = list(out)
    if not names:
        return out
    adj = {r: V.holm({n: out[n][f"minus_fold_h1_{r}"]["p_two_sided"] for n in names}) for r in READINGS}
    sec = V.bh({f"{n}|{h}|{r}": out[n][f"minus_fold_h{h}_{r}"]["p_two_sided"]
                for n in names for h in HORIZONS if h > 1 for r in READINGS})
    for n in names:
        row = out[n]
        row["holm_f"], row["holm_u"] = adj["f"][n], adj["u"][n]
        row["reading"] = V.primary_reading(row["minus_fold_h1_f"], row["minus_fold_h1_u"], adj["f"][n], adj["u"][n])
        for h in HORIZONS:
            if h == 1:
                continue
            for r in READINGS:
                q = sec[f"{n}|{h}|{r}"]
                row[f"minus_fold_h{h}_{r}"]["bh_q"] = q
                row[f"minus_fold_h{h}_{r}"]["secondary"] = V.secondary_reading(row[f"minus_fold_h{h}_{r}"], q)
        sp, fl = row["spread"], row["flips_per_min"]
        row["phase4"] = {
            "1_gain_over_fold": row["reading"] == "gain",
            "2_spread_within_fold": (None if sp["sig"] is None or sp["fold"] is None
                                     else bool(sp["sig"] <= sp["fold"] + SPREAD_GUARD + 1e-12)),
            "3_flips_within_fold": (None if fl["sig"] is None or fl["fold"] is None
                                    else bool(fl["sig"] <= fl["fold"] + FLIPS_GUARD + 1e-12)),
        }
    return out


def markdown(rep: dict) -> str:
    m = rep["meta"]
    L = ["## Pattern lock on the box's chips (plan 4.27)", "",
         f"Jobs {', '.join(map(str, m['jobs']))}; firmware {', '.join(m['versions'])}; {m['runs']} runs"
         f"{'; failed playbacks: ' + ', '.join(m['failed']) if m['failed'] else ''}.", "",
         "PL at h = 1 above chance (rot-16ths), mean over tracks [95% bootstrap], Holm over the variants per reading. "
         "lock: plk on, share of time after warm-up; flips: plk changes per minute; re-lock: time from a boundary's "
         "entry to plk on (locked share within the cap); spread: max - min PL_f over runs; agree: predicted hits "
         "between runs, F within 25 ms; lock agree: plk equal between runs; lag: measured, and the +-100 ms search's "
         "best offset (median; diagnostic).", ""]
    for chip, rows in rep["chips"].items():
        L += [f"### {chip}", "",
              "| variant | tracks | PL_f [CI] | Holm f | PL_u [CI] | Holm u | reading | lock | flips/min | re-lock "
              "median s (locked) | spread | agree | lock agree | lag ms | search best ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, r in rows.items():
            def ci(s: dict) -> str:
                return f"{V.f(s['mean'])} [{V.f(s['ci95'][0])}, {V.f(s['ci95'][1])}]"
            rl = r["relock_plk"]
            L.append(f"| {n} | {r['tracks']} | {ci(r['PL_f'])} | {V.f(r['holm_f'])} | {ci(r['PL_u'])} | "
                     f"{V.f(r['holm_u'])} | {r['reading']} | {V.f(r['lock'])} | {V.f(r['flips_per_min'], 2)} | "
                     f"{V.f(rl['tau_median'], 2)} ({V.f(rl['locked'], 2)}, n {rl['n']}) | {V.f(r['spread'])} | "
                     f"{V.f(r['agree'])} | {V.f(r['lock_agree'])} | {V.f(r['lag_ms'], 0)} | "
                     f"{V.f(r['lag_search_best_ms_median'], 0)} |")
        recd = [(n, r["record"]) for n, r in rows.items() if "record" in r]
        if recd:
            def ci2(s: dict) -> str:
                return f"{V.f(s['mean'])} [{V.f(s['ci95'][0])}, {V.f(s['ci95'][1])}]"
            L += ["", "**Against the chip's fold, from the cycle records** (primary: PL at h = 1, each variant minus the "
                  "fold on the same runs, paired by track; Holm over the variants per reading):", "",
                  "| variant | tracks | PL_f - fold [CI] | Holm f | PL_u - fold [CI] | Holm u | up/down (f) | reading |",
                  "|---|---|---|---|---|---|---|---|"]
            for n, r in recd:
                a, b = r["minus_fold_h1_f"], r["minus_fold_h1_u"]
                L.append(f"| {n} | {r['tracks']} | {ci2(a)} | {V.f(r['holm_f'])} | {ci2(b)} | {V.f(r['holm_u'])} | "
                         f"{a['up']}/{a['down']} | {r['reading']} |")
            L += ["", "The bar null beside it (2026-12-21: the chance level rotated within the music's bars, the same "
                  "for every predictor and cycle length; reported, not yet deciding):", "",
                  "| variant | PL_f bar null | fold PL_f bar null | PL_f - fold, bar null [CI] | up/down |",
                  "|---|---|---|---|---|"]
            for n, r in recd:
                a = r["minus_fold_h1_bar_f"]
                L.append(f"| {n} | {V.f(r['own']['sig_h1_bar_f']['mean'])} | {V.f(r['own']['fold_h1_bar_f']['mean'])} "
                         f"| {ci2(a)} | {a['up']}/{a['down']} |")
            L += ["", "Secondary (BH q over the chip's h = 2 and 4 rows; never gain or loss):", "",
                  "| variant | h = 2, PL_f - fold | q | h = 4, PL_f - fold | q | h = 2, PL_u - fold | q | "
                  "h = 4, PL_u - fold | q |", "|---|---|---|---|---|---|---|---|---|"]
            for n, r in recd:
                cells = []
                for r_ in READINGS:
                    for h in (2, 4):
                        x = r[f"minus_fold_h{h}_{r_}"]
                        cells.append(f"{ci2(x)} | {x['bh_q']:.3f}" if x.get("bh_q") is not None else f"{ci2(x)} | -")
                L.append(f"| {n} | " + " | ".join(cells) + " |")
            L += ["", "Own PL above chance (PL_f; h = 1 / 2 / 4), spread, flips and lock, the variant beside the fold "
                  "on the same runs, and the phase 4 proposal's conditions 1-3:", "",
                  "| variant | PL_f h1/2/4 | fold PL_f h1/2/4 | spread | fold spread | flips/min | fold flips/min | "
                  "lock | fold lock | 1 gain | 2 spread | 3 flips | records lost | clock ms | rec vs pln |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for n, r in recd:
                o = r["own"]
                own = " / ".join(V.f(o[f"sig_h{h}_f"]["mean"]) for h in HORIZONS)
                fo = " / ".join(V.f(o[f"fold_h{h}_f"]["mean"]) for h in HORIZONS)
                c = r["phase4"]
                yn = {True: "yes", False: "no", None: "-"}
                L.append(f"| {n} | {own} | {fo} | {V.f(r['spread']['sig'])} | {V.f(r['spread']['fold'])} | "
                         f"{V.f(r['flips_per_min']['sig'], 2)} | {V.f(r['flips_per_min']['fold'], 2)} | "
                         f"{V.f(r['lock']['sig'])} | {V.f(r['lock']['fold'])} | {yn[c['1_gain_over_fold']]} | "
                         f"{yn[c['2_spread_within_fold']]} | {yn[c['3_flips_within_fold']]} | {r['records_lost']} | "
                         f"{V.f(r['clock_ms_max'], 1)} | {V.f(r['rec_vs_pln_agree'])} |")
        smp = [(n, r["null_sampled"]) for n, r in recd if r.get("null_sampled")]
        if smp:
            L += ["", "Chance levels estimated from draws, not swept exactly (expected_lock_windows passed "
                  f"EXACT_MAX_STATES; per run and row, in the JSON's null_sampled): "
                  + ", ".join(f"{n} {k}" for n, k in smp) + "."]
        if recd:
            L += diag_markdown(recd)
        diffs = [(n, r) for n, r in rows.items() if "minus_K_f" in r]
        if diffs:
            L += ["", "Each variant minus K (paired by track; diagnostic):", "",
                  "| variant | PL_f - K [CI] | Holm | PL_u - K [CI] | Holm |", "|---|---|---|---|---|"]
            for n, r in diffs:
                a, b = r["minus_K_f"], r["minus_K_u"]
                L.append(f"| {n} | {V.f(a['mean'])} [{V.f(a['ci95'][0])}, {V.f(a['ci95'][1])}] | {V.f(a['holm'])} | "
                         f"{V.f(b['mean'])} [{V.f(b['ci95'][0])}, {V.f(b['ci95'][1])}] | {V.f(b['holm'])} |")
        L.append("")
    L += input_markdown(rep.get("input") or {}, rep.get("margin_verdict"))
    return "\n".join(L) + "\n"


def diag_markdown(recd: list) -> list[str]:
    """Where each variant wins or loses against the fold, per track (diagnostics; never deciding)."""
    L = ["", "**Where the signal wins or loses against the fold** (diagnostics, h = 1, from the records; never "
         "deciding). P, R: matched over predictions, matched over anchors; bins: predictions per cycle; near-dup: "
         "share of cycles with two predictions within 50 ms; validity (plan 4.27, R7): window F with the lock on for "
         "at least half the window minus with it less, mean over tracks [95% bootstrap], sign-flip p, up/down:", "",
         "| variant | validity sig | p | up/down | validity fold | p | up/down | P sig - fold | R sig - fold | "
         "bins sig - fold |", "|---|---|---|---|---|---|---|---|---|---|"]

    def ci(x: dict) -> str:
        return f"{V.f(x['mean'])} [{V.f(x['ci95'][0])}, {V.f(x['ci95'][1])}]"
    for n, r in recd:
        d = r["diag"]
        vs, vf, sm = d["sig"]["validity"], d["fold"]["validity"], d["sig_minus_fold"]
        L.append(f"| {n} | {ci(vs)} | {V.f(vs['p_two_sided'])} | {vs['up']}/{vs['down']} | {ci(vf)} | "
                 f"{V.f(vf['p_two_sided'])} | {vf['up']}/{vf['down']} | {ci(sm['P'])} | {ci(sm['R'])} | "
                 f"{ci(sm['bins_per_cycle'])} |")
    for n, r in recd:
        d = r["diag"]
        pt = r["minus_fold_h1_f"]["per_track"]
        L += ["", f"<details><summary>{n}: per track</summary>", "",
              "| track | PL_f - fold | P sig / fold | R sig / fold | bins sig / fold | anchors / cycle | near-dup sig / "
              "fold | lock sig / fold | validity sig / fold | sig false on 16ths 0-3 | fold false on 16ths 0-3 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]

        def two(k: str, t: str, nd: int = 2) -> str:
            return f"{V.f(d['sig'][k]['per_track'].get(t), nd)} / {V.f(d['fold'][k]['per_track'].get(t), nd)}"

        def q(v) -> str:
            return "-" if v is None else " ".join(f"{x:.2f}" for x in v)
        for t in sorted(pt):
            L.append(f"| {t} | {V.f(pt[t])} | {two('P', t)} | {two('R', t)} | {two('bins_per_cycle', t)} | "
                     f"{V.f(d['sig']['anchors_per_cycle']['per_track'].get(t), 2)} | {two('near_dup', t)} | "
                     f"{two('lock', t)} | {two('validity', t)} | {q(d['sig']['fp_16ths'].get(t))} | "
                     f"{q(d['fold']['fp_16ths'].get(t))} |")
        L += ["", "</details>"]
    return L


def input_markdown(inp: dict, verdict: dict | None = None) -> list[str]:
    """What each chip heard, per track, side by side (diagnostic)."""
    chips = sorted(inp)
    if not chips:
        return []
    tracks = sorted({t for c in chips for t in inp[c]["transients_per_s"]})
    L = ["### What each chip heard", "",
         "Per track over every run: transients per second and the box scorer's kick and snare recall (50 ms).", "",
         "| track | " + " | ".join(f"{c} transients/s" for c in chips) + " | "
         + " | ".join(f"{c} kickR50" for c in chips) + " | " + " | ".join(f"{c} snareR50" for c in chips) + " |",
         "|---|" + "---|" * (3 * len(chips))]
    for t in tracks:
        cells = [V.f(inp[c]["transients_per_s"].get(t), 1) for c in chips]
        cells += [V.f(inp[c]["kick_r50"].get(t), 2) for c in chips]
        cells += [V.f(inp[c]["snare_r50"].get(t), 2) for c in chips]
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    if len(chips) == 2:
        a, b = chips
        r = [inp[a]["transients_per_s"][t] / inp[b]["transients_per_s"][t] for t in tracks
             if inp[a]["transients_per_s"].get(t) and inp[b]["transients_per_s"].get(t)]
        if r:
            L += ["", f"{a} / {b} transients per second: median {np.median(r):.2f}, lower on "
                  f"{sum(x < 1 for x in r)} of {len(r)} tracks."]
    return L + margin_markdown(inp, chips, verdict) + [""]


def margin_markdown(inp: dict, chips: list[str], v: dict | None) -> list[str]:
    """Plan 7a's rows: the picker's margin at the human kicks per chip and track, then the fixed test's reading."""
    if not any(inp[c].get("margin") for c in chips):
        return []
    tracks = sorted({t for c in chips for t in inp[c].get("margin", {})})
    L = ["", "#### The picker's margin at the kicks (plan §7 item 7a; diagnostic only)", "",
         f"Per kick, the largest pkf odf from {PKF_WIN[0] * 1000:+.0f} to {PKF_WIN[1] * 1000:+.0f} ms and r = (odf - "
         f"mean) / {PKF_DELTA:g}; between: the median odf on lines at least {PKF_BETWEEN_S * 1000:.0f} ms from every "
         f"labelled kick and snare; clear: r >= {PKF_NEAR[1]:g}; near: {PKF_NEAR[0]:g} <= r < {PKF_NEAR[1]:g}.", "",
         "| track | " + " | ".join(f"{c} {k}" for c in chips for k in ("odf kick", "between", "clear", "near",
                                                                          "detected")) + " |",
         "|---|" + "---|" * (5 * len(chips))]
    for t in tracks:
        cells = []
        for c in chips:
            m = inp[c].get("margin", {}).get(t) or {}
            cells += [V.f(m.get("odf_kick"), 1), V.f(m.get("odf_between"), 1), V.f(m.get("clear"), 2),
                      V.f(m.get("near"), 2), V.f(m.get("detected"), 2)]
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    if v and "error" not in v:
        L += ["", f"(i) the lower-recall chip has more near misses on {v['i']['yes']} of {v['i']['of']} split tracks "
              f"(needs {v['i']['need']}); (ii) the nRF52840's odf at the kicks is lower on {v['ii']['yes']} of "
              f"{v['ii']['of']} tracks (needs {v['ii']['need']}). **{v['reading']}.**"]
    elif v:
        L += ["", f"The fixed test: {v['error']}."]
    return L


def main(argv: list[str] | None = None) -> int:
    from run_tracker_eval import CORPUS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", required=True, type=Path, help="a directory of the box's run records")
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--no-lag-search", action="store_true")
    ap.add_argument("--baseline", type=Path, help="the old picker's run records: adds plan 7a's picker comparison")
    a = ap.parse_args(argv)
    recs = load_captures(a.captures)
    if not recs:
        print(f"no run records under {a.captures}", file=sys.stderr)
        return 1
    rep = evaluate(recs, a.corpus, search=not a.no_lag_search)
    md = markdown(rep)
    if a.baseline:
        base = load_captures(a.baseline)
        if not base:
            print(f"no run records under {a.baseline}", file=sys.stderr)
            return 1
        old = evaluate(base, a.corpus, search=False)
        rep["picker"] = picker_verdict(rep, old)
        rep["picker"]["baseline"] = old["meta"]
        md += picker_markdown(rep["picker"], rep, old)
    print(md)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    if a.md:
        a.md.write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
