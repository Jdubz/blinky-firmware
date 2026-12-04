#!/usr/bin/env python3
"""Coupled-rhythm plan M3: ducking after kicks against bass notes (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.15).

In much EDM the bass and pads duck under each kick (sidechain compression), and a bass note does not duck itself. Does
the level dip after an event tell human kicks from bass-only events? No detector is published (Broevig-Hanssen 2020
describes kick-keyed pumping qualitatively; research 2.4), so this measures it on the owner's reviews, offline, from
the harness's frame dump. No firmware change.

Events: the un-biased kick-band events (plan 4.4; phase2_study.kick_events at the chip's delta). Their lag against
the human kicks is found by blinky_scoring's lag search (lag.estimate_lag, the one score_drums runs for plan 4.0's
alignment), and each event, moved onto the label clock, is
  K  within +-50 ms of a human kick, or
  B  matching no human kick (bass-only, plentiful where kick-event precision is 0.31-0.49).

Per event and band, the dip (dB), from the band's level L (the frame dump's mean raw magnitude over the band's bins,
before the compressor; 20 log10):
  pre     the median of L over the frames that end at or before the event's onset, within 100 ms of it
          (the baseline ends at the event)
  window  the frames from 30 ms after the onset to the next event or 300 ms, whichever comes first
  S       L over the window through a 3-frame running median (the sustained level: a single frame's kick transient,
          hat or analysis null doesn't count)
  trough  the minimum of S before the window's last LATE_S (96 ms)
  late    the median of S over the window's last LATE_S
  dip     max(0, min(pre, late) - trough): the level falls below both where it was before the event and where it comes
          back to. A decay that began before the event and continues has no return (late <= trough): no dip. A level
          rising through the window (a swell, or the release of an earlier kick's duck) starts above pre: no dip.

Why not the plan's first wording (pre less the minimum 30-300 ms after, through a minimum filter): on the synthetic
A12, with no sidechain, it separated kicks from bass notes at AUROC 0.7-0.8 (emulated): it read the bass line's own
decay after a kick, the next kick's duck inside a bass note's 300 ms, and the frame analysis's beating (a 55 Hz note
in 62.5 Hz bins of 16 ms frames swings its band level 20 dB at 7.5 Hz) as dips. The return condition, the window
ending at the next event and the median filter remove those. The constants (SUSTAIN_FRAMES 3, LATE_S 96 ms) were set
on the synthetic A12p and A12 (A12 0.55-0.57, A12p 1.0, emulated over sub-frame anchor offsets; plan: never on the
reviews). An event whose next event follows within about 130 ms has no room for a trough and a return: not scored,
and the counts say how many were.

Bands (named before the run):
  low  FFT bins 1-4 (about 60-280 Hz: the frame dump's bands 0-1), where the kick itself sits
  pad  FFT bins 7-19 (about 410-1220 Hz: bands 3-5), above the kick's energy; expected the cleaner cue

Score: within-track AUROC of the dip, K against B, per band (confidence_study.auroc); per-track signs; pooled.

    python tests/tracker/ducking_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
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
import phase2_study as P2  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels  # noqa: E402
from blinky_scoring.lag import SIMULATED, estimate_lag  # noqa: E402

FRAME_S = 1.0 / C.FPS_SPECTRAL          # a frame dump row: the frame ending at its t
BAND_EDGES = [1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128]   # tracker_harness.cpp FrameDump::EDGES (FFT bins)
BANDS = {"low": (0, 2), "pad": (3, 6)}  # frame dump band indices [lo, hi): low = bins 1-4, pad = bins 7-19
PRE_S = 0.100
AFTER_S = (0.030, 0.300)
LATE_S = 0.096                          # 6 frames: the return level
SUSTAIN_FRAMES = 3
LEVEL_FLOOR = 1e-12                     # true digital silence: log of 0; any real level is far above it
MIN_EVENTS = 10                         # a track counts for the decision with at least this many K and B events
DECIDE_BAND = "pad"


def band_level_db(frames: np.ndarray, band: str) -> np.ndarray:
    """20 log10 of the band's mean raw magnitude per frame: the dump's per-band means (r0..r10) weighted by their bin
    counts."""
    lo, hi = BANDS[band]
    w = np.diff(BAND_EDGES)[lo:hi].astype(float)
    m = sum(frames[f"r{b}"].astype(float) * w[i] for i, b in enumerate(range(lo, hi))) / w.sum()
    return 20.0 * np.log10(np.maximum(m, LEVEL_FLOOR))


def running_median(x: np.ndarray, w: int = SUSTAIN_FRAMES) -> np.ndarray:
    """Centred running median of w frames, the window cut at the ends (it never reaches outside x)."""
    h = w // 2
    return np.array([np.median(x[max(0, i - h): i + h + 1]) for i in range(len(x))])


def pre_frames(ft: np.ndarray, onset: float) -> np.ndarray:
    """The baseline's frames: those that end at or before the onset, within PRE_S of it (the baseline ends at the
    event)."""
    return (ft <= onset) & (ft > onset - PRE_S)


def dip(ft: np.ndarray, level: np.ndarray, onset: float, next_onset: float = math.inf) -> float:
    """The dip (dB) after an event at `onset` (s), the next event at `next_onset`. ft: each frame's end time. nan when
    the window is too short to hold a trough and a return (the next event within about 130 ms)."""
    pre = level[pre_frames(ft, onset)]
    centre = ft - FRAME_S / 2
    end = min(onset + AFTER_S[1], next_onset)
    w = (centre >= onset + AFTER_S[0]) & (centre < end)
    if not len(pre) or not w.any():
        return float("nan")
    s = running_median(level[w])
    c = centre[w]
    early, late = s[c < end - LATE_S], s[c >= end - LATE_S]
    if not len(early) or not len(late):
        return float("nan")
    return max(0.0, min(float(np.median(pre)), float(np.median(late))) - float(early.min()))


def dips(ft: np.ndarray, level: np.ndarray, onsets: np.ndarray) -> np.ndarray:
    """dip() for each onset (sorted), each window ending at the next onset."""
    on = np.sort(np.asarray(onsets, float))
    nxt = np.append(on[1:], math.inf)
    return np.array([dip(ft, level, o, n) for o, n in zip(on, nxt)])


def event_lag(events_h: np.ndarray, kicks: np.ndarray, duration: float) -> float:
    """The events' lag behind the human kicks (s; harness clock = label clock + lag): blinky_scoring's lag search, as
    score_drums runs it for plan 4.0's alignment, against the kicks (K is about kicks)."""
    est = estimate_lag([(float(t), 1.0) for t in events_h], [float(k) for k in kicks], duration,
                       search=SIMULATED, tol_s=DRUM_TOL_SEC)
    return est.lag_ms / 1000.0


def classes(events_label: np.ndarray, kicks: np.ndarray, tol: float = DRUM_TOL_SEC) -> np.ndarray:
    """True (K) where a human kick is within +-tol of the event (label clock), False (B) where none is."""
    k = np.sort(np.asarray(kicks, float))
    e = np.asarray(events_label, float)
    if not len(k):
        return np.zeros(len(e), bool)
    i = np.searchsorted(k, e)
    left = np.abs(e - k[np.clip(i - 1, 0, len(k) - 1)])
    right = np.abs(k[np.clip(i, 0, len(k) - 1)] - e)
    return np.minimum(left, right) <= tol


def b_mask(is_k: np.ndarray) -> np.ndarray:
    """The B class: the events that match no human kick."""
    return ~np.asarray(is_k, bool)


def two_sample_auroc(dk: np.ndarray, db: np.ndarray) -> float:
    """P(a K dip > a B dip), ties half (confidence_study.auroc on the two samples)."""
    if not len(dk) or not len(db):
        return float("nan")
    return C.auroc(np.concatenate([dk, db]), np.concatenate([np.ones(len(dk), bool), np.zeros(len(db), bool)]))


def auroc_spread(n_k: int, n_b: int) -> float:
    """The AUROC's standard deviation under no separation (Mann-Whitney, no ties): sqrt((n1 + n2 + 1) / (12 n1 n2))."""
    return math.sqrt((n_k + n_b + 1) / (12.0 * n_k * n_b)) if n_k and n_b else float("nan")


def analyze(frames: np.ndarray, events_h: np.ndarray, kicks: np.ndarray, end: float, lag: float | None = None,
            t_min: float = WARMUP_S) -> dict:
    """M3 on one track. frames: the harness frame dump (with r0..r10); events_h: the kick events (harness clock);
    kicks: the human kicks (label clock). lag: None searches it (event_lag). Events from t_min on (label clock)."""
    ev = np.sort(np.asarray(events_h, float))
    lag = event_lag(ev, kicks, end) if lag is None else lag
    # Each event's onset on the label clock. The harness reads the decoded audio from its first sample, so the frame
    # dump's clock is the label clock (up to the decoder's offset of a few ms): the windows are anchored there too.
    onsets = ev - lag
    keep = onsets >= t_min
    is_k = classes(onsets, kicks)
    ft = frames["t"].astype(float)
    out = {"lag_ms": round(lag * 1000, 1), "events": int(keep.sum()), "K": int((is_k & keep).sum()),
           "B": int((~is_k & keep).sum())}
    for band in BANDS:
        d = dips(ft, band_level_db(frames, band), onsets)
        ok = keep & np.isfinite(d)
        dk, db = d[ok & is_k], d[ok & b_mask(is_k)]
        out[band] = {"auroc": two_sample_auroc(dk, db),
                     "k_median_db": float(np.median(dk)) if len(dk) else None,
                     "b_median_db": float(np.median(db)) if len(db) else None,
                     "k_share_dipping": float(np.mean(dk > 1.0)) if len(dk) else None,
                     "b_share_dipping": float(np.mean(db > 1.0)) if len(db) else None,
                     "scored_k": int(len(dk)), "scored_b": int(len(db)),
                     "spread": auroc_spread(len(dk), len(db)), "k_dips": dk.tolist(), "b_dips": db.tolist()}
    return out


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    rows, _, frames, _ = P2.harness_outputs(exe, pcm, tmpd, stem, fps)
    end = float(rows["t_ms"][-1] / 1000.0)
    ek = P2.kick_events(frames, P2.DEFAULT_DELTA_K)
    return {"track": stem, **analyze(frames, ek, np.asarray(labels.kicks, float), end)}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def f1(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1f}"


def decide(rows: list[dict], band: str = DECIDE_BAND) -> dict:
    """The proposed rule (plan 4.15): K dips more than B (AUROC > 0.5) on at least two-thirds of the tracks that have
    both classes (MIN_EVENTS of each, scored)."""
    have = [r for r in rows if r[band]["scored_k"] >= MIN_EVENTS and r[band]["scored_b"] >= MIN_EVENTS]
    up = [r["track"] for r in have if r[band]["auroc"] > 0.5]
    return {"tracks": len(have), "up": len(up), "up_tracks": up,
            "met": bool(have) and len(up) >= math.ceil(2 * len(have) / 3)}


def pooled_auroc(rows: list[dict], band: str) -> float:
    """All tracks' dips together (it mostly measures differences between tracks; reported, not a vote)."""
    if not rows:
        return float("nan")
    return two_sample_auroc(np.concatenate([np.asarray(r[band]["k_dips"], float) for r in rows]),
                            np.concatenate([np.asarray(r[band]["b_dips"], float) for r in rows]))


def report(rows: list[dict]) -> str:
    L = ["## M3: ducking after kicks against bass notes", "",
         f"{len(rows)} complete reviews. Events: the un-biased kick-band events after {WARMUP_S:g} s; K within +-50 ms of a "
         "human kick after the lag search, B none. Dip: the level falls below both its level before the event and the "
         "level it returns to before the next event (dB, 0 when it doesn't). AUROC > 0.5: K dips more.", "",
         "K and B: events scored / all (an event with the next one within about 130 ms isn't scored).", "",
         "| track | lag (ms) | K | B | pad AUROC | (spread) | K median dip | B median dip | K / B dipping > 1 dB | "
         "low AUROC | K median | B median |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        p, lo = r["pad"], r["low"]
        L.append(f"| {r['track']} | {r['lag_ms']} | {p['scored_k']} / {r['K']} | {p['scored_b']} / {r['B']} | {f3(p['auroc'])} | "
                 f"{f3(p['spread'])} | {f1(p['k_median_db'])} | {f1(p['b_median_db'])} | "
                 f"{f3(p['k_share_dipping'])} / {f3(p['b_share_dipping'])} | {f3(lo['auroc'])} | "
                 f"{f1(lo['k_median_db'])} | {f1(lo['b_median_db'])} |")
    for band in BANDS:
        d = decide(rows, band)
        L += ["", f"{band} band: K dips more than B on {d['up']} of {d['tracks']} tracks with at least {MIN_EVENTS} of "
              f"each (rule: two-thirds, {'met' if d['met'] else 'not met'}); pooled AUROC {f3(pooled_auroc(rows, band))}."]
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
        for stem in P2.reviewed():
            r = study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp))
            rows.append(r)
            print(f"{stem:28s} K {r['K']:4d} B {r['B']:4d}  pad AUROC {f3(r['pad']['auroc'])}  "
                  f"low AUROC {f3(r['low']['auroc'])}", flush=True)
    text = report(rows)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
