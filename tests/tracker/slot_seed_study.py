#!/usr/bin/env python3
"""4b's offline what-if on the complete reviews (docs/COUPLED_RHYTHM_PLAN_2026_12.md, phase 4 step 4b, "Slot-cache
seeding, the offline what-if"; pre-registered there before any number): the chip's signals trace replayed through
the mirror with 4b's slot cache (slot_seed_whatif), the seeded S3's 1x against today's 1x (the same replay, the cache
off, equal to the chip's --s3-dump: checked per track, a mismatch stops the study).

Primary rows (per variant: 1x_seed "replace", 1x_seed_add "add"), against today's 1x:
  PL15_f, PL15_u   the pattern lock (plan 4.26, h = 1, rot-16ths, micro) over the windows that lie in the 15 s after
                   each label break (gap >= 6 s between human kicks; the returning kick), pooled per break; the unit is
                   the break; Holm over the 2 variants per reading; gain or loss only when both readings decide
  tau              the re-lock time at each label break (K = 3, capped), seeded minus today's; Holm over the 2
Secondary (BH q, never deciding): the same per track (the mean of its breaks), the whole-track PL at h = 1, 2, 4, the
entry hit, the lock share, and the PL in the 15 s after each seed (where 4b acts, at any time). Reported: every track's
breaks, seeds, the cache's actions.

    python tests/tracker/slot_seed_study.py --harness build/tracker_harness [--json out.json] [--tracks a,b]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_lock_study as PLS  # noqa: E402
import rhythm_xref as X  # noqa: E402
import s3_xref as SX  # noqa: E402
import slot_seed_whatif as W  # noqa: E402
import verdict as V  # noqa: E402

BASE = "1x"
VARIANTS = tuple(W.VARIANTS)
READINGS = ("f", "u")
AFTER_S = 15.0
FPS = 62.5


def after_mask(starts: list[float], times: list[float], span: float = AFTER_S) -> np.ndarray:
    """Windows [s, s + WIN_S] inside [t, t + span] for any t."""
    s = np.asarray(starts, float)
    m = np.zeros(len(s), bool)
    for t in times:
        m |= (s >= t - 1e-9) & (s + C.WIN_S <= t + span + 1e-9)
    return m


def num(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def score(cycles: dict, anchors, breaks, starts, end, q, dc, seeds_t: dict) -> dict:
    res = {p: {h: C.pattern_lock(cyc, anchors.t, breaks, starts, end, h, PLS.phases(cyc, q), dontcare=dc)
               for h in C.HORIZONS} for p, cyc in cycles.items()}
    out: dict = {"breaks": [], "whole": {}, "after_seed": {}}
    for k, b in enumerate(breaks):
        m = after_mask(starts, [b])
        row = {"t": round(b, 3), "windows": int(m.sum())}
        for p in VARIANTS:
            pm = C.pair_micro(res[p][1], res[BASE][1], m)
            x, y = res[p][1]["relock"][k], res[BASE][1]["relock"][k]
            row[p] = {f"PL15_{r}": (num(pm[r][0]), num(pm[r][1])) for r in READINGS}
            row[p]["tau"] = (None if x is None else x["tau"], None if y is None else y["tau"])
            row[p]["hit"] = (None if x is None else x["entry_hit"], None if y is None else y["entry_hit"])
            row[p]["seeds_in"] = int(sum(b <= t < b + AFTER_S for t in seeds_t[p]))
        out["breaks"].append(row)
    for p in VARIANTS:
        tr = {}
        for h in C.HORIZONS:
            pm = C.pair_micro(res[p][h], res[BASE][h])
            for r in READINGS:
                tr[f"PL_{r}_h{h}"] = (num(pm[r][0]), num(pm[r][1]))
        m = after_mask(starts, list(breaks))
        pm = C.pair_micro(res[p][1], res[BASE][1], m)
        for r in READINGS:
            tr[f"PL15_{r}"] = (num(pm[r][0]), num(pm[r][1]))
        ls, lb = res[p][1]["lock_share"], res[BASE][1]["lock_share"]
        tr["lock_share"] = (ls[0] / ls[1] if ls[1] else None, lb[0] / lb[1] if lb[1] else None)
        out["whole"][p] = tr
        ms = after_mask(starts, seeds_t[p])
        pm = C.pair_micro(res[p][1], res[BASE][1], ms)
        out["after_seed"][p] = {"windows": int(ms.sum()), **{f"PL_{r}": (num(pm[r][0]), num(pm[r][1]))
                                                              for r in READINGS}}
    return out


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    s3d = d / "s3dump.csv"
    files = X.harness(exe, pcm, d, [f"--s3-dump={s3d}"], fps=fps)
    run = X.load(files)
    chip = SX.read_dump(s3d)
    end_a = float(len(run.f_rows)) / FPS
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)]
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end_a], float)
    kchk = HL.known(kick_ev[kick_ev / FPS >= WARMUP_S] / FPS, kicks, end_a - WARMUP_S, HL.KICK_EVENT_S,
                    f"{stem} kick events")
    klag = kchk.lag_s
    off, _ = W.replay(run.trace, run.decisions)
    bad = W.dump_mismatches(off, chip)
    if bad:
        raise ValueError(f"{stem}: the replay's S3 isn't the chip's at {len(bad)} cycle calls (first {bad[0]})")
    masks = {BASE: W.masks(run.trace, off)}
    acts, seeds_t, seeds = {}, {}, {}
    for p, mode in W.VARIANTS.items():
        dumps, rs = W.replay(run.trace, run.decisions, mode)
        masks[p] = W.masks(run.trace, dumps)
        acts[p] = W.actions(rs)
        seeds[p] = W.seeds(rs)
        seeds_t[p] = [s["t"] - klag for s in seeds[p]]            # label clock
    cycles = {p: PLS.lock_cycles(m, klag) for p, m in masks.items()}
    end = end_a - klag
    starts = C.span_window_starts(end)
    anchors = C.pattern_anchors(labels.kicks, labels.snares)
    breaks = [b for b in C.label_breaks(labels.kicks) if b < end]
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end_a)
    minor, minor_src = C.minor_hits(labels)
    dc = None if len(minor) == 0 else np.asarray(minor, float)
    sc = score(cycles, anchors, breaks, starts, end, g["beat_s"] / 4, dc, seeds_t)
    for p in list(files.values()) + [s3d, pcm]:
        Path(p).unlink(missing_ok=True)
    return {"track": stem, "lag_kick_events": kchk.as_dict(), "end": round(end, 3), "cycle_calls": len(chip),
            "parity_mismatches": 0, "minor": {"source": minor_src, "n": int(len(minor))},
            "actions": acts, "seeds": {p: [{**s, "t": round(s["t"], 3)} for s in v] for p, v in seeds.items()},
            **sc}


def break_deltas(rows, p, key):
    out = []
    for t in rows:
        for b in t["breaks"]:
            a, c = b[p][key]
            if a is not None and c is not None:
                out.append((f"{t['track']}@{b['t']:.0f}", a - c))
    return out


def track_deltas(rows, p, key, part="whole"):
    out = {}
    for t in rows:
        v = t[part][p].get(key, (None, None))
        out[t["track"]] = None if v[0] is None or v[1] is None else v[0] - v[1]
    return out


def primary(rows) -> dict:
    s = {(p, k): V.summarize({n: v for n, v in break_deltas(rows, p, k)}) for p in VARIANTS
         for k in ("PL15_f", "PL15_u", "tau")}
    adj = {k: V.holm({p: s[(p, k)]["p_two_sided"] for p in VARIANTS}) for k in ("PL15_f", "PL15_u", "tau")}
    out = {}
    for p in VARIANTS:
        out[p] = {k: {**s[(p, k)], "holm": adj[k][p]} for k in ("PL15_f", "PL15_u", "tau")}
        out[p]["reading"] = V.primary_reading(s[(p, "PL15_f")], s[(p, "PL15_u")], adj["PL15_f"][p],
                                              adj["PL15_u"][p])
        tau = s[(p, "tau")]
        out[p]["tau_reading"] = ("not decided" if not (adj["tau"][p] is not None and adj["tau"][p] <= 0.05)
                                 else ("faster" if tau["mean"] < 0 else "slower"))
    return out


def secondary(rows) -> dict:
    rs = {}
    for p in VARIANTS:
        for k in ("PL15_f", "PL15_u"):
            rs[f"{p} {k} per track"] = V.summarize(track_deltas(rows, p, k))
        for h in C.HORIZONS:
            for r in READINGS:
                rs[f"{p} PL_{r} h{h} whole track"] = V.summarize(track_deltas(rows, p, f"PL_{r}_h{h}"))
        rs[f"{p} lock share"] = V.summarize(track_deltas(rows, p, "lock_share"))
        for r in READINGS:
            rs[f"{p} PL_{r} 15 s after each seed"] = V.summarize(track_deltas(rows, p, f"PL_{r}", "after_seed"))
        hits = [(f"{t['track']}@{b['t']:.0f}", float(b[p]["hit"][0]) - float(b[p]["hit"][1])) for t in rows
                for b in t["breaks"] if None not in b[p]["hit"]]
        rs[f"{p} entry hit"] = V.summarize(dict(hits))
    q = V.bh({k: v["p_two_sided"] for k, v in rs.items()})
    return {k: {"s": v, "q": q[k], "reading": V.secondary_reading(v, q[k])} for k, v in rs.items()}


def f3(v):
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.3f}"


def report(rows) -> str:
    L = [f"4b SLOT-CACHE SEEDING, the offline what-if: {len(rows)} complete reviews; the seeded 1x against today's 1x "
         "(the replay with the cache off equals the chip's S3 on every track: "
         f"{sum(t['cycle_calls'] for t in rows)} cycle calls)", ""]
    L.append("PER BREAK: PL15_f / PL15_u / tau (seeded - today), seeds in the 15 s, per variant")
    for t in rows:
        for b in t["breaks"]:
            cells = []
            for p in VARIANTS:
                d = {k: (None if None in b[p][k] else b[p][k][0] - b[p][k][1]) for k in ("PL15_f", "PL15_u", "tau")}
                cells.append(f"{p}: {f3(d['PL15_f'])}/{f3(d['PL15_u'])}/{f3(d['tau'])} s{b[p]['seeds_in']}")
            L.append(f"  {t['track']:28s} {b['t']:7.1f}s ({b['windows']:2d} w)  " + "  ".join(cells))
    n_b = sum(len(t["breaks"]) for t in rows)
    L.append(f"  {n_b} breaks on {sum(bool(t['breaks']) for t in rows)} tracks")
    L.append("")
    L.append("PRIMARY (pre-registered; unit: the break; Holm over the 2 variants per row)")
    for p, v in primary(rows).items():
        L.append(f"  {p:12s} -> PL15: {v['reading']}; tau: {v['tau_reading']}")
        for k in ("PL15_f", "PL15_u", "tau"):
            L.append(f"    {k:7s}: {V.line(v[k])}; two-sided p {v[k]['p_two_sided']}, Holm {f3(v[k]['holm'])}")
    L.append("")
    L.append("SECONDARY (BH q; never gain or loss)")
    for k, v in secondary(rows).items():
        L.append(f"  {k:40s} mean {f3(v['s']['mean'])} n {v['s']['n']:3d}  {v['reading']}")
    L.append("")
    L.append("PER TRACK: the cache's actions and seeds; PL_f h1 whole track and in the 15 s after seeds (seeded - today)")
    for t in rows:
        for p in VARIANTS:
            a = t["whole"][p]["PL_f_h1"]
            s = t["after_seed"][p]["PL_f"]
            L.append(f"  {t['track']:28s} {p:12s} {json.dumps(t['actions'][p])}; whole "
                     f"{f3(None if None in a else a[0] - a[1])}; after seeds ({t['after_seed'][p]['windows']} w) "
                     f"{f3(None if None in s else s[0] - s[1])}")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tracks", default="")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = [s for s in a.tracks.split(",") if s] or list(reviewed())
    print(f"tracks: {len(stems)} ({', '.join(stems)})", flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in stems:
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            print(json.dumps({k: rows[-1][k] for k in ("track", "cycle_calls", "actions")}), flush=True)
    text = report(rows)
    print()
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows, "primary": primary(rows)}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
