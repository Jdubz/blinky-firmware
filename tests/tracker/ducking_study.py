#!/usr/bin/env python3
"""Coupled-rhythm plan M3: ducking after kicks against bass notes (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.15).

In much EDM the bass and pads duck under each kick (sidechain compression), and a bass note does not duck itself. Does
the level dip after an event tell human kicks from bass-only events? No detector is published (Broevig-Hanssen 2020
describes kick-keyed pumping qualitatively; research 2.4), so this measures it on the owner's reviews, offline, from
the harness's frame dump. No firmware change.

Events: the un-biased kick-band events (plan 4.4; the chip's RhythmSignals kick events). Their lag behind
the human kicks is the known one (harness_lag.KICK_EVENT_S; blinky_scoring's lag search is the cross-check only), and
each event, moved onto the label clock, is
  K  within +-50 ms of a human kick, or
  B  matching no human kick (bass-only, plentiful where kick-event precision is 0.31-0.49).

Per event and band, the dip (dB), from the band's level L (the mean raw magnitude over the band's bins, before the
compressor; 20 log10). The chip computes it (blinky-things/audio/Pumping.h, read through the harness's --pumping-dump;
--pump-band=low for the low band); until 2026-12-25 it was Python here, and the C++ matched it before it was retired:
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
import harness_lag as HL  # noqa: E402
import phase2_study as P2  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels  # noqa: E402

FPS = C.FPS_SPECTRAL
BANDS = {"low": "low", "pad": "pad"}    # the harness's --pump-band: low = FFT bins 1-4, pad = bins 7-19
MIN_EVENTS = 10                         # a track counts for the decision with at least this many K and B events
DECIDE_BAND = "pad"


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


def analyze(dumps: dict, kicks: np.ndarray, lag: float, t_min: float = WARMUP_S) -> dict:
    """M3 on one track. dumps: the chip's --pumping-dump per band (the same events in each); kicks: the human kicks
    (label clock); lag: the events' lag (s; harness clock = label clock + lag). Events from t_min on (label clock)."""
    ev = dumps[DECIDE_BAND]["frame"].astype(float) / FPS
    # Each event's onset on the label clock. The harness reads the decoded audio from its first sample, so its frame
    # clock is the label clock (up to the decoder's offset of a few ms): the chip anchors the windows there too.
    onsets = ev - lag
    keep = onsets >= t_min
    is_k = classes(onsets, kicks)
    out = {"lag_ms": round(lag * 1000, 1), "events": int(keep.sum()), "K": int((is_k & keep).sum()),
           "B": int((~is_k & keep).sum())}
    for band in BANDS:
        dump = dumps[band]
        if not np.array_equal(dump["frame"], dumps[DECIDE_BAND]["frame"]):
            raise ValueError(f"the {band} band's dump has other events")
        d = np.where(dump["scored"] > 0, dump["duck"], np.nan)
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


def chip_dumps(exe: str, pcm: Path, tmpd: Path, tag: str, fps: float = 60.0) -> tuple[np.ndarray, dict]:
    """One harness run per band: (the rows, {band: the chip's --pumping-dump})."""
    import pumping_study as PU   # here: pumping_study imports this module
    dumps, rows = {}, None
    for band in BANDS:
        dp = tmpd / f"{tag}_pump_{band}.csv"
        r, _, _ = P2.harness_outputs(exe, pcm, tmpd, f"{tag}_{band}", fps,
                                     extra=[f"--pumping-dump={dp}", f"--pump-band={band}"])
        rows = r if rows is None else rows
        dumps[band] = PU.read_dump(dp)
    return rows, dumps


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    rows, dumps = chip_dumps(exe, pcm, tmpd, stem, fps)
    end = float(rows["t_ms"][-1] / 1000.0)
    ek = dumps[DECIDE_BAND]["frame"].astype(float) / FPS
    kicks = np.asarray(labels.kicks, float)
    kw = kicks[(kicks >= WARMUP_S) & (kicks <= end)]
    chk = HL.known(ek[ek >= WARMUP_S], kw, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    return {"track": stem, **analyze(dumps, kicks, chk.lag_s), **chk.as_dict()}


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
         "human kick after the known lag, B none. Dip: the level falls below both its level before the event and the "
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
