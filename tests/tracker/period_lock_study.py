#!/usr/bin/env python3
"""Item 8, the period judged by the pattern lock (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.5, "The period by PL", and 7
item 8): the tracker re-run with its period candidates kept in the family of S1's lock, at S1's own multiple, or in the
family of S2's kick+snare vote (period_whatif), so its fold and its cycles follow that period; each run's fold scored by
the pattern lock (4.26) at its own cycles, paired against today's fold at today's cycles. Harness only: nothing on the
chip changes.

Pre-registered (4.5, never changed after seeing results): one primary row per variant, PL at h = 1 minus today's fold's,
both readings, Holm over the 3 variants per reading, gain or loss only when both readings decide. Secondary (BH q, never
deciding): PL at h = 2 and 4, the entry-weighted rows, T3, T3s, the lock share, tau and H_E (pattern_lock_study's
secondary rows). Stability (reported per track and per group): family flips and period jumps per minute, the share of
decisions in the beat's family, re-lock tau. Groups, fixed in advance: the stably wrong tracks (dubstep, dnb-energetic:
phase 1), the flipping tracks (today's family flips at least 20 a minute, the rest), and the steady ones.

Before scoring, every track's variant outputs go through the independent reference (pattern_lock_ref) as
pattern_lock_study's parity does.

    python tests/tracker/period_lock_study.py --harness build/tracker_harness [--json out.json] [--tracks a,b]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_lock_study as PLS  # noqa: E402
import period_whatif as W  # noqa: E402
import verdict as V  # noqa: E402

FOLD = PLS.FOLD
VARIANTS = tuple(W.VARIANTS)                     # S1, S1_exact, vote: the primary family (3 rows per reading)
READINGS = PLS.READINGS
STABLY_WRONG = ("dubstep-edm-halftime", "dnb-energetic-breakbeat")   # phase 1's two (plan 4.5 L5)
FLIP_MIN = 20.0                                  # flipping: today's family flips per minute at least this


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    r = W.whatif(exe, pcm, tmpd / stem, fps=fps)
    names = ("off",) + VARIANTS
    end_a = min(float(len(r[n].run.f_rows)) / W.FPS for n in names)
    lag = HL.ONSET_S
    masks = {n: W.variant_masks(r[n].run) for n in names}
    for n in names:   # every variant predicts at its own run's cycle reports (T3's cycles: report_start), none rebuilt
        if [m[0] for m in masks[n]] != [C.report_start(c.frame, c.back) for c in r[n].run.cycles]:
            raise ValueError(f"{stem} {n}: the fold's cycles aren't the run's cycle reports")
    cycles = {(FOLD if n == "off" else n): PLS.lock_cycles(masks[n], lag) for n in names}
    end = end_a - lag
    starts = C.span_window_starts(end)
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end_a], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end_a], float)
    anchors = C.pattern_anchors(labels.kicks, labels.snares)
    breaks = C.label_breaks(labels.kicks)
    owner = C.owner_markers(CORPUS, stem)
    bnd = C.lock_boundaries(breaks, owner or [])
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end_a)
    q = g["beat_s"] / 4
    minor, minor_src = C.dontcare_events(labels, CORPUS / f"{stem}.onsets_consensus.json", g["beat_s"])
    n_par = PLS.parity(cycles, anchors, labels.kicks, labels.snares, breaks, owner or [], starts, end, q, minor)
    sc = PLS.score_track(cycles, anchors, bnd, kicks, snares, starts, end, g, minor, predictors=(FOLD,) + VARIANTS)
    beat_f = g["beat_s"] * W.FPS
    fotf = C.four_on_the_floor(labels.kicks, g["beat_s"], g["origin_s"])
    out = {"track": stem, "parity": n_par, "bpm": g["bpm"], "end": round(end, 3),
           "grid": {"fit_within_12ms": g["fit_within_12ms"], "poor_fit": bool(g["fit_within_12ms"] < C.GRID_FIT_FLAG)},
           "four_on_the_floor": {"share": round(fotf[0], 3), "flag": fotf[1]},
           "boundaries": [{"t": b.t, "sources": list(b.sources), "type": b.type} for b in bnd],
           "minor": {"source": minor_src, "n": int(len(minor))},
           "rows": sc["rows"],
           "boundary_rows": {p: PLS.boundary_rows(sc["per"], p) for p in VARIANTS},
           "own": {p: sc["per"][p]["own"] for p in cycles},
           "stability": {(FOLD if n == "off" else n): W.stability(r[n].run) for n in names},
           "beat_share": {(FOLD if n == "off" else n): W.beat_share(r[n].run, beat_f) for n in names},
           "actions": {n: W.actions(r[n].filt) for n in VARIANTS},
           "series_present": {k: round(float(np.mean(v > 0)), 4) for k, v in r["series"].items()}}
    shutil.rmtree(tmpd / stem, ignore_errors=True)
    pcm.unlink(missing_ok=True)
    return out


def group_of(t: dict) -> str:
    if t["track"] in STABLY_WRONG:
        return "stably wrong"
    f = t["stability"][FOLD]["family_flips_per_min"]
    return "flipping" if f is not None and f >= FLIP_MIN else "steady"


def f3(v) -> str:
    return PLS.f3(v)


def report(rows: list[dict]) -> str:
    L: list[str] = []
    L.append(f"PERIOD BY PL (plan 4.5, item 8): {len(rows)} complete reviews; each variant's fold at its own cycles, "
             "PL = F - F0 (rot-16ths, micro), minus today's fold at today's cycles on the windows both score")
    L.append(f"PARITY: the mirror equals the reference on {len(rows)} tracks ({sum(t['parity'] for t in rows)} "
             "comparisons)")
    L.append("")
    L.append("PER TRACK: PL_f h1 / PL_u h1 minus today's fold's; today's fold's own PL_f; group; 4/4")
    L.append(f"{'track':28s} " + " ".join(f"{v:>17s}" for v in VARIANTS) + "    fold  group         4otf")
    for t in rows:
        cells = [f"{f3(t['rows'][v]['PL_f_h1'][0] - t['rows'][v]['PL_f_h1'][1] if None not in t['rows'][v]['PL_f_h1'] else None):>8s}/"
                 f"{f3(t['rows'][v]['PL_u_h1'][0] - t['rows'][v]['PL_u_h1'][1] if None not in t['rows'][v]['PL_u_h1'] else None):>8s}"
                 for v in VARIANTS]
        L.append(f"{t['track']:28s} " + " ".join(cells) + f" {f3(t['own'][FOLD]['rot16']['f']):>7s}  "
                 f"{group_of(t):13s} {'Y' if t['four_on_the_floor']['flag'] else '-'}")
    L.append("")
    pr = PLS.primary(rows, VARIANTS)
    L.append("PRIMARY (pre-registered): PL at h = 1 minus today's fold's, per variant; Holm over the 3 per reading")
    for c, v in pr.items():
        L.append(f"  {c:9s} -> {v['reading']}")
        for r in READINGS:
            L.append(f"    PL_{r}: {V.line(v[r])}; two-sided p {v[r]['p_two_sided']}, Holm {f3(v['holm_' + r])}")
        for grp in ("stably wrong", "flipping", "steady"):
            d = [x for t in rows if group_of(t) == grp for x in [PLS.deltas([t], c, "PL_f_h1")[t["track"]]]
                 if x is not None]
            L.append(f"    PL_f mean over the {grp} tracks: {f3(float(np.mean(d))) if d else '-'} (n {len(d)})")
        nf = [t for t in rows if not t["four_on_the_floor"]["flag"]]
        d = [x for x in PLS.deltas(nf, c, "PL_f_h1").values() if x is not None]
        L.append(f"    PL_f mean over the {len(nf)} non-four-on-the-floor reviews: {f3(float(np.mean(d))) if d else '-'}")
        up = [k for k, x in PLS.deltas(rows, c, "PL_f_h1").items() if x is not None and x > 0.005]
        dn = [k for k, x in PLS.deltas(rows, c, "PL_f_h1").items() if x is not None and x < -0.005]
        L.append(f"    helps on: {', '.join(up) or 'none'}")
        L.append(f"    hurts on: {', '.join(dn) or 'none'}")
    L.append("")
    L.append("SECONDARY (BH q over all rows; never gain or loss)")
    for k, v in PLS.secondary(rows, VARIANTS, None).items():
        L.append(f"  {k:30s} mean {f3(v['s']['mean'])} n {v['s']['n']:3d}  {v['reading']}")
    L.append("")
    L.append("STABILITY per track: family flips / period jumps per minute (today, then each variant); share of decisions "
             "in the beat's family; the filter's actions")
    for t in rows:
        st = t["stability"]
        cells = "  ".join(f"{p} {f3(st[p]['family_flips_per_min'])}/{f3(st[p]['jumps_per_min'])}"
                          for p in (FOLD,) + VARIANTS)
        bs = "  ".join(f"{p} {f3(t['beat_share'][p])}" for p in (FOLD,) + VARIANTS)
        L.append(f"  {t['track']:28s} {cells}")
        L.append(f"  {'':28s} beat share: {bs}; actions: {json.dumps(t['actions'])}")
    for grp in ("stably wrong", "flipping", "steady", "all"):
        sel = [t for t in rows if grp == "all" or group_of(t) == grp]
        if not sel:
            continue
        cells = []
        for p in (FOLD,) + VARIANTS:
            ff = [t["stability"][p]["family_flips_per_min"] for t in sel if t["stability"][p]["family_flips_per_min"] is not None]
            jj = [t["stability"][p]["jumps_per_min"] for t in sel if t["stability"][p]["jumps_per_min"] is not None]
            bb = [t["beat_share"][p] for t in sel if t["beat_share"][p] is not None]
            cells.append(f"{p} flips {np.mean(ff):.1f} jumps {np.mean(jj):.1f} beat {np.mean(bb):.3f}")
        L.append(f"  mean, {grp} ({len(sel)}): " + "; ".join(cells))
    L.append("")
    L.append("RE-LOCK at the label breaks (mean tau s, locked share, H_E; today's fold's beside)")
    for p in VARIANTS:
        bs = [b for t in rows for b in t["boundary_rows"][p]]
        if bs:
            L.append(f"  {p:9s} n {len(bs)}  tau {np.mean([b['tau'] for b in bs]):6.2f} (fold "
                     f"{np.mean([b['tau_fold'] for b in bs]):6.2f})  locked {np.mean([b['locked'] for b in bs]):.2f}  "
                     f"H_E {np.mean([b['hit'] for b in bs]):.2f} (fold {np.mean([b['hit_fold'] for b in bs]):.2f})")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tracks", default="", help="comma-separated stems (default: every complete review)")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = [s for s in a.tracks.split(",") if s] or list(reviewed())
    print(f"tracks: {len(stems)} ({', '.join(stems)})", flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in stems:
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            print(json.dumps({k: rows[-1][k] for k in ("track", "parity", "stability", "actions")}, default=str),
                  flush=True)
    text = report(rows)
    print()
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
