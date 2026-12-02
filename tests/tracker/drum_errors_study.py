#!/usr/bin/env python3
"""Where does the detector lose drum F on the owner's reviewed tracks? (blinky-firmware#8)

Ground truth is ONLY the complete human reviews (blinky-corpus edm/drums_human/, "complete": true;
owner, 2026-12-02: an unreviewed track's labels aren't accurate in any way). Every other track is
skipped, and hats (never reviewed) are not used.

Each reviewed track runs once through the harness at device level (the corpus gate's settings).
Detections (onset edges after warm-up) are matched one-to-one to the human kicks and snares within
+-50 ms, after removing the run's lag (blinky_scoring.drum_scoring's lag search). Then:

  misses       per class (kick / snare), and for each: whether another human hit lies within 100 ms
               (a dense pair the picker merges), and its 16th slot's share of bars in the human pattern
               (a common slot vs a fill)
  false hits   by distance to the nearest human hit: 50-100 ms (a timing near-miss), else on a 16th
               slot the human pattern uses in >= 25% of bars (the pattern's place, nothing there this
               bar), else off the grid
  summary      kick R, snare R, precision, drum F per track and over all reviewed tracks

The grid is fitted to the human kicks and snares (blinky_scoring.adtof_refine.track_grid). Needs the
corpus at a commit with the reviews (the study step checks out blinky-corpus main).

    python tests/tracker/drum_errors_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402
from blinky_scoring import adtof_refine as R  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels, score_drums  # noqa: E402

NEAR_MISS_S = 0.100
DENSE_S = 0.100
PATTERN_SLOT = 0.25


def reviewed() -> list[str]:
    out = []
    for f in sorted((CORPUS / "drums_human").glob("*.drums.json")):
        if json.loads(f.read_text()).get("complete") is True:
            out.append(f.name[: -len(".drums.json")])
    if not out:
        raise SystemExit(f"no complete human reviews under {CORPUS / 'drums_human'}: check out blinky-corpus main")
    return out


def edges(rows: np.ndarray) -> np.ndarray:
    t = rows["t_ms"] / 1000.0
    on = rows["onset"] > 0
    return t[on & ~np.concatenate([[False], on[:-1]]) & (t >= WARMUP_S)]


def match(ref: np.ndarray, est: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one, closest first: (ref matched mask, est matched mask)."""
    cand = sorted((abs(r - e), i, j) for i, r in enumerate(ref) for j in
                  range(np.searchsorted(est, r - tol), np.searchsorted(est, r + tol, side="right"))
                  for e in [est[j]])
    rm, em = np.zeros(len(ref), bool), np.zeros(len(est), bool)
    for _, i, j in cand:
        if not rm[i] and not em[j]:
            rm[i] = em[j] = True
    return rm, em


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    rows = run_harness(exe, pcm, tmpd / f"{stem}.csv", fps, 0.25, 1)
    det = edges(rows)
    end = float(rows["t_ms"][-1] / 1000.0)
    sc = score_drums(list(zip(det, np.ones(len(det)), strict=True)), labels.window(WARMUP_S, end), end - WARMUP_S)
    lag = (sc.lag_ms or 0.0) / 1000.0
    det = det - lag  # onto the label clock
    kicks = np.array([k for k in labels.kicks if WARMUP_S <= k <= end])
    snares = np.array([s for s in labels.snares if WARMUP_S <= s <= end])
    hits = np.sort(np.concatenate([kicks, snares]))
    cls = {float(k): "kick" for k in kicks} | {float(s): "snare" for s in snares}
    hm, dm = match(hits, det, DRUM_TOL_SEC)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    step, origin = g["beat_s"] / 4, g["origin_s"]
    share_all, _, _, _ = R.slot_shares(hits, np.asarray(labels.kicks), origin, step)
    misses, fps_ = Counter(), Counter()
    miss_rows = []
    for h, ok in zip(hits, hm):
        if ok:
            continue
        c = cls[float(h)]
        others = hits[(hits != h) & (abs(hits - h) <= DENSE_S)]
        sl = int(R.slot_of(h, origin, step)[0])
        kind = "dense" if len(others) else ("common slot" if share_all[sl] >= 0.5 else "rare slot")
        misses[(c, kind)] += 1
        miss_rows.append({"t": round(float(h), 3), "class": c, "kind": kind, "slot_share": round(float(share_all[sl]), 2)})
    for d, ok in zip(det, dm):
        if ok:
            continue
        dist = float(np.min(abs(hits - d))) if len(hits) else 1e9
        sl = int(R.slot_of(d, origin, step)[0])
        if dist <= NEAR_MISS_S:
            fps_["near miss (50-100 ms)"] += 1
        elif share_all[sl] >= PATTERN_SLOT:
            fps_["pattern slot, nothing there"] += 1
        else:
            fps_["off pattern"] += 1
    nk, ns = len(kicks), len(snares)
    rk = float(hm[np.isin(hits, kicks)].sum()) / max(1, nk)
    rs = float(hm[np.isin(hits, snares)].sum()) / max(1, ns)
    prec = float(dm.sum()) / max(1, len(det))
    rec = float(hm.sum()) / max(1, len(hits))
    return {"track": stem, "lag_ms": sc.lag_ms, "bpm": g["bpm"], "kicks": nk, "snares": ns, "detections": int(len(det)),
            "kick_r": round(rk, 3), "snare_r": round(rs, 3), "precision": round(prec, 3),
            "drum_f": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
            "misses": {f"{c} / {k}": n for (c, k), n in sorted(misses.items())},
            "false": dict(fps_), "miss_rows": miss_rows,
            "matched": int(hm.sum()), "unmatched_det": int((~dm).sum())}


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
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            r = rows[-1]
            print(f"{stem:28s} drumF {r['drum_f']:.3f}  kickR {r['kick_r']:.3f}  snareR {r['snare_r']:.3f}  "
                  f"prec {r['precision']:.3f}  det {r['detections']}  lag {r['lag_ms']}", flush=True)
    tot_m, tot_f = Counter(), Counter()
    for r in rows:
        tot_m.update(r["misses"])
        tot_f.update(r["false"])
    hits = sum(r["kicks"] + r["snares"] for r in rows)
    det = sum(r["detections"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    p, rc = matched / max(1, det), matched / max(1, hits)
    lines = ["## Drum errors on the reviewed tracks", "",
             f"{len(rows)} complete reviews, {hits} human kicks + snares, {det} detections at {a.fps:.0f} fps (device level).",
             f"Pooled: precision {p:.3f}, recall {rc:.3f}, drum F {2 * p * rc / (p + rc):.3f}.", "",
             "| track | drum F | kick R | snare R | precision | missed | false |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['track']} | {r['drum_f']:.3f} | {r['kick_r']:.3f} | {r['snare_r']:.3f} | {r['precision']:.3f} | "
                     f"{r['kicks'] + r['snares'] - r['matched']} | {r['unmatched_det']} |")
    lines += ["", "**Misses** (class / kind): " + ", ".join(f"{k} {v}" for k, v in tot_m.most_common()),
              "", "**False detections:** " + ", ".join(f"{k} {v}" for k, v in tot_f.most_common())]
    text = "\n".join(lines)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows, "misses": dict(tot_m), "false": dict(tot_f)}, indent=1))
    import os
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
