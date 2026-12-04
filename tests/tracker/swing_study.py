#!/usr/bin/env python3
"""Coupled-rhythm plan M2: swing offsets per track, labels only (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.14).

Do the human off-16th hits sit late enough off the straight grid to put hits in the wrong slot? Measured swing in
groove music is about 9-40 ms (Senn 2016, Danielsen 2023; research 2.3).

The 16th grid comes from blinky_scoring.adtof_refine.track_grid (beat and origin) on each complete review's kicks and
snares. Each hit (kicks and snares together) goes to its nearest 16th position. Per track: the median offset of the
hits on off-16ths (odd positions) and, as the control, on on-16ths (even positions), their difference, the counts and
the IQRs. Every track is reported, whatever its straight-grid fit (a swung track fits a straight grid poorly by
construction). A track whose on-16th median is more than one frame (16 ms) off zero is flagged: its grid origin is
suspect. Beside the plan's numbers: the median at each of the four 16ths of the beat (positions 0-3), so 8th-note
swing (the "and" late: position 2, which the even-position control includes) shows too.

The grid's tempo is checked against swing first (swing_grid). track_grid fits a straight 16th grid, and swung
off-16ths sit near a 16th-triplet grid: on a synthetic groove with two off-16ths in seven hits 30 ms late, track_grid
before blinky-corpus#57 chose 3/2 the tempo (192 for 128 BPM) with a perfect fit, and the swing vanished from the
offsets. Since #57 track_grid checks a 3/2 lock at the bar itself (the pattern repeats every 4 true beats, 6 at 3/2
the tempo), which also settles every beat's last 16th swung to the triplet, where the beats tie. swing_grid stays as a
second check: swing never moves the beats, where EDM's kicks and snares sit, so the tempo is kept from track_grid
unless 2/3 or 3/2 of it puts clearly more hits (BEAT_MARGIN) within 12 ms of its beat grid, each tempo at the origin
beat_origin finds for it (the straight hits' 16th phase, then the 16th of the beat holding the most onsets, a kick
and a snare together being one); the winner's origin is used. The table gives how many 16ths that origin sits from
track_grid's: an odd shift would mean track_grid's off-16ths were the on-16ths (none since #57 on the reviews).

    python tests/tracker/swing_study.py [--json out.json]

--harness and --fps are accepted and ignored (tracker-study.yml passes them to every study).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drum_errors_study import reviewed  # noqa: E402
from run_tracker_eval import CORPUS  # noqa: E402
from blinky_scoring.drum_scoring import load_drum_labels  # noqa: E402

FRAME_S = 0.016             # one spectral frame: an on-16th median further off flags the grid origin
SWING_BAR_MS = 25.0         # research 4.1, candidate 9: swing-aware slots only above about this
MIN_OFF_HITS = 20           # ... with at least this many off-16th hits (proposed)
POOL_MIN_FIT = 0.95


BEAT_TOL_S = 0.012         # track_grid's fit tolerance, on the beat grid
BEAT_MARGIN = 0.05         # an alternative tempo must fit this much larger a share of the hits


def grid_fit(t: np.ndarray, period_s: float, origin: float) -> float:
    """The share of hits within BEAT_TOL_S of the grid of period_s from origin."""
    r = (np.asarray(t, float) - origin) / period_s
    return float(np.mean(np.abs(r - np.floor(r + 0.5)) * period_s <= BEAT_TOL_S)) if len(t) else 0.0


def beat_fit(t: np.ndarray, beat_s: float, origin: float) -> float:
    """The share of hits within BEAT_TOL_S of the beat grid (beat_s from origin)."""
    return grid_fit(t, beat_s, origin)


def onsets(t: np.ndarray) -> np.ndarray:
    """The hits as onsets: a hit within BEAT_TOL_S of the one before (a kick and a snare together) is the same onset."""
    ts = np.sort(np.asarray(t, float))
    return ts[np.concatenate([[True], np.diff(ts) > BEAT_TOL_S])] if len(ts) else ts


def beat_origin(t: np.ndarray, beat_s: float) -> float:
    """The grid's origin at a tempo: the 16th-grid phase (1 ms steps over one 16th) that puts the most
    hits within BEAT_TOL_S, moved by their median residual (swung off-16ths, off that grid, don't pull it), then the one
    of its four 16ths that puts the most onsets on the beat (a kick and a snare within BEAT_TOL_S are one onset, as in
    track_grid: counting both put the beat on edm-trap-electro's kick-and-clap unison; ties to the first)."""
    step = beat_s / 4
    cands = np.arange(0.0, step, 0.001)
    o = float(cands[int(np.argmax([grid_fit(t, step, c) for c in cands]))])
    r = (np.asarray(t, float) - o) / step
    res = (r - np.floor(r + 0.5)) * step
    near = np.abs(res) <= BEAT_TOL_S
    o += float(np.median(res[near])) if near.any() else 0.0
    on = onsets(t)
    fits = [beat_fit(on, beat_s, o + k * step) for k in range(4)]
    return o + int(np.argmax(fits)) * step


def swing_grid(t: np.ndarray, beat_s: float, origin: float) -> tuple[float, float, str]:
    """(beat_s, origin, which): track_grid's tempo, or 2/3 or 3/2 of it when that fits clearly more hits to a beat grid
    (see the module docstring). Every candidate, track_grid's own included, is scored at the origin beat_origin finds
    for it: track_grid's origin is on its 16th grid but not always on the beat phase holding the most hits (on
    reviewed tracks it held a quarter of the hits where the best phase held 0.56-0.79), and scoring the incumbent at
    it while the alternatives get the search swapped correct tempos for wrong ones (review of #279). `origin` is
    unused for the choice; the shift from it is reported (study_track)."""
    o0 = beat_origin(t, beat_s)
    best = (beat_fit(t, beat_s, o0), beat_s, o0, "track_grid")
    for f, name in ((1.5, "x2/3 tempo"), (2 / 3, "x3/2 tempo")):
        b = beat_s * f
        o = beat_origin(t, b)
        share = beat_fit(t, b, o)
        if share > best[0] + BEAT_MARGIN:
            best = (share, b, o, name)
    return best[1], best[2], best[3]


def shift_16ths(origin: float, ref: float, beat_s: float) -> int:
    """How many 16ths (0-3) the origin sits after ref's beat phase: odd means the two grids disagree on which 16ths
    are off-16ths."""
    return int(np.floor((origin - ref) / (beat_s / 4) + 0.5)) % 4


def assign(t: np.ndarray, origin: float, step: float) -> np.ndarray:
    """Each time's nearest 16th position (index from the origin). floor(x + 1/2), so a hit at 0.49 of a 16th past a
    position goes to that position and exact halves go up, the same on every platform (np.round rounds halves to
    even)."""
    return np.floor((np.asarray(t, float) - origin) / step + 0.5).astype(np.int64)


def center(x: np.ndarray) -> float:
    """The median: one hit in ten played late doesn't move it (the mean would)."""
    return float(np.median(x))


def swing_diff(off_med: float, on_med: float) -> float:
    """The off-16ths' offset less the on-16ths': a grid origin a little off moves both and cancels."""
    return off_med - on_med


def iqr(x: np.ndarray) -> float:
    return float(np.percentile(x, 75) - np.percentile(x, 25))


def swing(hits, beat_s: float, origin: float) -> dict:
    """M2 on one track's hits (s) against the 16th grid (beat_s / 4 from origin). Offsets in ms."""
    t = np.sort(np.asarray(hits, float))
    step = beat_s / 4
    pos = assign(t, origin, step)
    off_ms = (t - (origin + pos * step)) * 1000.0
    odd = (pos % 2) != 0
    out = {"hits": int(len(t)), "off_hits": int(odd.sum()), "on_hits": int((~odd).sum())}
    out["off_median_ms"] = center(off_ms[odd]) if odd.any() else None
    out["on_median_ms"] = center(off_ms[~odd]) if (~odd).any() else None
    out["off_iqr_ms"] = iqr(off_ms[odd]) if odd.any() else None
    out["on_iqr_ms"] = iqr(off_ms[~odd]) if (~odd).any() else None
    out["diff_ms"] = (swing_diff(out["off_median_ms"], out["on_median_ms"])
                      if out["off_median_ms"] is not None and out["on_median_ms"] is not None else None)
    out["origin_flag"] = bool(out["on_median_ms"] is not None and abs(out["on_median_ms"]) > FRAME_S * 1000.0)
    beat_pos = pos % 4
    out["per_position_ms"] = [center(off_ms[beat_pos == k]) if (beat_pos == k).any() else None for k in range(4)]
    out["per_position_hits"] = [int((beat_pos == k).sum()) for k in range(4)]
    out["swing_bar_met"] = bool(out["diff_ms"] is not None and out["diff_ms"] > SWING_BAR_MS
                                and out["off_hits"] >= MIN_OFF_HITS)
    return out


def study_track(stem: str) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    kicks, snares = np.asarray(labels.kicks, float), np.asarray(labels.snares, float)
    end = float(max(kicks.max() if len(kicks) else 0, snares.max() if len(snares) else 0)) + 1.0
    g = R.track_grid(kicks, snares, end)
    hits = np.concatenate([kicks, snares])
    beat_s, origin, which = swing_grid(hits, g["beat_s"], g["origin_s"])
    manifest = json.loads((CORPUS / "track_manifest.json").read_text()).get(stem, {})
    shift = shift_16ths(origin, g["origin_s"], beat_s) if which == "track_grid" else None
    return {"track": stem, "bpm": round(60.0 / beat_s, 2), "track_grid_bpm": g["bpm"], "grid": which,
            "origin_shift_16ths": shift,
            "manifest_bpm": manifest.get("groundTruthBpm"),
            "grid_fit_12ms": g["fit_within_12ms"], "sixteenth_ms": round(beat_s / 4 * 1000, 1),
            **swing(hits, beat_s, origin)}


def f1(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1f}"


def report(rows: list[dict]) -> str:
    L = ["## M2: swing offsets per track (labels only)", "",
         f"{len(rows)} complete reviews, kicks and snares together, each at its nearest 16th of the human grid. "
         "Offsets in ms (+ late). Every track is reported, whatever its grid fit.", "",
         "The manifest's tempo (groundTruthBpm, from the consensus onsets) is printed beside the grid's: a ratio of "
         "3/2 or 2/3 would be a triplet lock (track_grid checks it at the bar, swing_grid at the beat).", "",
         "| track | BPM (grid) | manifest BPM | origin shift (16ths) | 16th (ms) | grid fit | off-16th hits | off median | off IQR | "
         "on-16th hits | on median | "
         "on IQR | off - on | origin flagged | median at 16th 0 / 1 / 2 / 3 of the beat |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        grid = ("" if r.get("grid", "track_grid") == "track_grid"
                else f" ({r['grid']}; track_grid {r['track_grid_bpm']:.1f})")
        sh = r.get("origin_shift_16ths")
        L.append(f"| {r['track']} | {r['bpm']:.1f}{grid} | {f1(r.get('manifest_bpm'))} | {'-' if sh is None else sh} | "
                 f"{r['sixteenth_ms']} | "
                 f"{r['grid_fit_12ms']:.2f} | {r['off_hits']} | "
                 f"{f1(r['off_median_ms'])} | {f1(r['off_iqr_ms'])} | {r['on_hits']} | {f1(r['on_median_ms'])} | "
                 f"{f1(r['on_iqr_ms'])} | {f1(r['diff_ms'])} | {'yes' if r['origin_flag'] else 'no'} | "
                 + " / ".join(f1(v) for v in r["per_position_ms"]) + " |")
    met = [r["track"] for r in rows if r["swing_bar_met"]]
    L += ["", f"Tracks above the bar (off - on > {SWING_BAR_MS:g} ms with at least {MIN_OFF_HITS} off-16th hits): "
          + (", ".join(met) if met else "none") + "."]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness")
    ap.add_argument("--fps")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = [study_track(s) for s in reviewed()]
    text = report(rows)
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
