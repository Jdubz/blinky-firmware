#!/usr/bin/env python3
"""Where does the detector lose drum F on the owner's reviewed tracks? (blinky-firmware#8)

Ground truth is ONLY the complete human reviews (blinky-corpus edm/drums_human/, "complete": true;
owner, 2026-12-02: an unreviewed track's labels aren't accurate in any way). Every other track is
skipped, and hats (never reviewed) are not used.

Each reviewed track runs once through the harness at device level (the corpus gate's settings).
Detections (onset edges after warm-up) are matched one-to-one to the human kicks and snares within
+-50 ms, after removing the harness's known onset lag (harness_lag.ONSET_S; the lag search is a cross-check). Then:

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
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels  # noqa: E402
import harness_lag as HL  # noqa: E402

NEAR_MISS_S = 0.100
SAME_HIT_S = 0.030  # a kick and a snare this close are one drum hit to a detector (one onset)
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


def edges(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Onset edges after warm-up: their times and the onset strength the harness reports."""
    t = rows["t_ms"] / 1000.0
    on = rows["onset"] > 0
    e = on & ~np.concatenate([[False], on[:-1]]) & (t >= WARMUP_S)
    return t[e], rows["onset"][e]


def drum_hits(kicks: np.ndarray, snares: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Kicks and snares as drum hits: a kick and a snare within SAME_HIT_S are one hit ("kick+snare")."""
    ev = sorted([(float(k), "kick") for k in kicks] + [(float(x), "snare") for x in snares])
    times: list[float] = []
    cls: list[str] = []
    for t, c in ev:
        if times and t - times[-1] <= SAME_HIT_S and c not in cls[-1].split("+"):
            cls[-1] = "kick+snare"
            continue
        times.append(t)
        cls.append(c)
    return np.array(times), cls


def match(ref: np.ndarray, est: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one maximum matching within tol (confidence_study.pair_index: closest pairs first, then augmenting
    paths): (ref matched mask, est matched mask). `est` must be sorted. Until 2026-12-08 this was closest-first alone,
    which can take a pair that leaves two others unmatched (hits 10.000/10.060, detections 9.960/10.015: one match,
    not two) and so under-counted matches in dense passages."""
    from confidence_study import pair_index   # confidence_study imports this module: resolved at call time
    rm, em = np.zeros(len(ref), bool), np.zeros(len(est), bool)
    for i, j in pair_index(np.asarray(ref, float), np.asarray(est, float), tol):
        rm[i] = em[j] = True
    return rm, em


def firing_frames(frames: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Per onset edge (edges(rows), in its order), the frame dump's row of the frame that fired it: the frame dump has
    one row per spectral frame, and the harness's `frames` column counts the frames each loop processed, so the edge's
    loop processed dump rows [cum - n, cum); of those, the one whose pulse (the picker's output) is largest. Joined by
    the frame's identity, not by time: the loop's time is after its frames' (the first frame at or after it, the join
    until 2026-12-08, was always a later frame, one the loop hadn't processed)."""
    n = rows["frames"].astype(int)
    if n.sum() != len(frames):
        raise ValueError(f"the frame dump has {len(frames)} rows, the harness rows count {n.sum()} frames")
    cum = np.cumsum(n)
    t = rows["t_ms"] / 1000.0
    on = rows["onset"] > 0
    e = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]) & (t >= WARMUP_S))
    out = []
    for r in e:
        lo, hi = cum[r] - n[r], cum[r]
        if hi <= lo:
            raise ValueError(f"the onset at {t[r]:.3f} s came from a loop that processed no frame")
        out.append(lo + int(np.argmax(frames["pulse"][lo:hi])))
    return np.array(out, int)


def det_features(frames: np.ndarray, rows: np.ndarray) -> list[list[float]]:
    """Per detection (edges(rows), in its order), the frame dump's row of the frame that fired it (firing_frames),
    FEATURE_COLS only."""
    cols = [c for c in frames.dtype.names if c not in ("t",)]
    global FEATURE_COLS
    FEATURE_COLS = cols
    return [[round(float(frames[c][i]), 5) for c in cols] for i in firing_frames(frames, rows)]


FEATURE_COLS: list[str] = []


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    ff = tmpd / f"{stem}_frames.csv"
    rows = run_harness(exe, pcm, tmpd / f"{stem}.csv", fps, 0.25, 1, [f"--frame-features={ff}"])
    frames = np.genfromtxt(ff, delimiter=",", names=True)
    det, strength = edges(rows)
    end = float(rows["t_ms"][-1] / 1000.0)
    lab = labels.window(WARMUP_S, end)
    chk = HL.known(det, sorted(lab.kicks + lab.snares), end - WARMUP_S, HL.ONSET_S, f"{stem} onsets")
    lag = chk.lag_s
    det = det - lag  # onto the label clock: the known lag (the search is the cross-check only)
    kicks = np.array([k for k in labels.kicks if WARMUP_S <= k <= end])
    snares = np.array([s for s in labels.snares if WARMUP_S <= s <= end])
    hits, hcls = drum_hits(kicks, snares)
    hm, dm = match(hits, det, DRUM_TOL_SEC)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    step, origin = g["beat_s"] / 4, g["origin_s"]
    share_all, _, _, _ = R.slot_shares(hits, np.asarray(labels.kicks), origin, step)
    misses, fps_ = Counter(), Counter()
    miss_rows = []
    for h, ok, c in zip(hits, hm, hcls):
        if ok:
            continue
        others = hits[(hits != h) & (abs(hits - h) <= DENSE_S)]
        sl = int(R.slot_of(h, origin, step)[0])
        kind = "dense" if len(others) else ("common slot" if share_all[sl] >= 0.5 else "rare slot")
        misses[(c, kind)] += 1
        miss_rows.append({"t": round(float(h), 3), "class": c, "kind": kind, "slot_share": round(float(share_all[sl]), 2)})
    grid_pos = Counter()  # where the off-pattern false hits fall in the beat: on it, the 8th, a 16th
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
            ph = (d - origin) / step
            off_grid = abs(ph - round(ph)) * step > 0.030
            grid_pos["off the 16th grid" if off_grid else ("beat" if round(ph) % 4 == 0 else "8th" if round(ph) % 2 == 0 else "16th")] += 1
    # Onset strength (the harness's onset column) of true vs false detections: a threshold can only
    # separate them if the false ones are weaker.
    st_true, st_false = strength[dm], strength[~dm]
    q = lambda a: [round(float(np.percentile(a, p)), 3) for p in (25, 50, 75)] if len(a) else []  # noqa: E731
    is_k = np.array(["kick" in c for c in hcls])
    is_s = np.array(["snare" in c for c in hcls])
    nk, ns = int(is_k.sum()), int(is_s.sum())
    rk = float(hm[is_k].sum()) / max(1, nk)
    rs = float(hm[is_s].sum()) / max(1, ns)
    prec = float(dm.sum()) / max(1, len(det))
    rec = float(hm.sum()) / max(1, len(hits))
    return {"track": stem, **chk.as_dict(), "bpm": g["bpm"], "kicks": nk, "snares": ns, "detections": int(len(det)),
            "kick_r": round(rk, 3), "snare_r": round(rs, 3), "precision": round(prec, 3),
            "drum_f": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
            "misses": {f"{c} / {k}": n for (c, k), n in sorted(misses.items())},
            "false": dict(fps_), "off_pattern_position": dict(grid_pos), "miss_rows": miss_rows,
            "strength_true_q": q(st_true), "strength_false_q": q(st_false),
            "matched": int(hm.sum()), "unmatched_det": int((~dm).sum()), "hits": int(len(hits)),
            # Every detection (label clock), its onset strength and whether it matched a drum hit, and
            # every hit: enough to score any re-decision of these detections offline.
            "det": [[round(float(t), 4), round(float(v), 4), bool(m)] for t, v, m in zip(det, strength, dm)],
            # The detector's own features at each detection's frame (the harness's --frame-features dump):
            # what a firmware verifier could use. Columns: FEATURE_COLS.
            "det_features": det_features(frames, rows),
            "hit_times": [round(float(t), 4) for t in hits]}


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
    tot_m, tot_f, tot_p = Counter(), Counter(), Counter()
    for r in rows:
        tot_m.update(r["misses"])
        tot_f.update(r["false"])
        tot_p.update(r["off_pattern_position"])
    hits = sum(r["hits"] for r in rows)
    det = sum(r["detections"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    p, rc = matched / max(1, det), matched / max(1, hits)
    lines = ["## Drum errors on the reviewed tracks", "",
             f"{len(rows)} complete reviews, {hits} human kicks + snares, {det} detections at {a.fps:.0f} fps (device level).",
             f"Pooled: precision {p:.3f}, recall {rc:.3f}, drum F {2 * p * rc / (p + rc):.3f}.", "",
             "| track | drum F | kick R | snare R | precision | missed | false | strength, true (q25/50/75) | strength, false |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['track']} | {r['drum_f']:.3f} | {r['kick_r']:.3f} | {r['snare_r']:.3f} | {r['precision']:.3f} | "
                     f"{r['hits'] - r['matched']} | {r['unmatched_det']} | {r['strength_true_q']} | {r['strength_false_q']} |")
    lines += ["", "**Misses** (class / kind): " + ", ".join(f"{k} {v}" for k, v in tot_m.most_common()),
              "", "**False detections:** " + ", ".join(f"{k} {v}" for k, v in tot_f.most_common()),
              "", "**Off-pattern false detections, where in the beat:** " + ", ".join(f"{k} {v}" for k, v in tot_p.most_common())]
    text = "\n".join(lines)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows, "misses": dict(tot_m), "false": dict(tot_f),
                                      "feature_cols": FEATURE_COLS}, indent=1))
    import os
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
