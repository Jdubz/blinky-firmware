#!/usr/bin/env python3
"""Coupled-rhythm plan phase 0: how repetitive is the music itself? (docs/COUPLED_RHYTHM_PLAN_2026_12.md)

Labels only, no harness. On each of the owner's complete reviews (blinky-corpus edm/drums_human/,
"complete": true), the human kicks and snares are run separately through the repetition tracker
(tests/tracker/repetition.py) on the human grid's bar (4 beats of blinky_scoring.adtof_refine.track_grid).
Hats are never used.

Answers, per class:
  repPred      how well the last few seconds predict each bar (1 = every hit and gap, 0 = no better
               than the hit rate), for half-lives of 1-32 s and no forgetting
  best T_half  the memory that predicts best: sets the tracker's T_half from the music, not a detector
  changes      novelty events per minute and their times (the truth S4 is later judged against)

    python tests/tracker/repetition_labels_study.py [--json out.json]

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
import repetition as REP  # noqa: E402
from run_tracker_eval import CORPUS  # noqa: E402
from blinky_scoring import adtof_refine as R  # noqa: E402
from blinky_scoring.drum_scoring import load_drum_labels  # noqa: E402

T_HALVES: list[float | None] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, None]
REPORT_T_HALF = 8.0   # the plan's starting value
WARMUP_BARS = 4       # bars of a class's own activity before its cycles are scored


def reviewed() -> list[str]:
    out = []
    for f in sorted((CORPUS / "drums_human").glob("*.drums.json")):
        if json.loads(f.read_text()).get("complete") is True:
            out.append(f.name[: -len(".drums.json")])
    if not out:
        raise SystemExit(f"no complete human reviews under {CORPUS / 'drums_human'}: check out blinky-corpus main")
    return out


def run_class(times: np.ndarray, origin: float, bar_s: float, end: float, t_half: float | None) -> dict:
    nb = REP.n_bins(bar_s)
    rep = REP.Repetition(nb, bar_s, t_half)
    first = int(math.floor((min(times) - origin) / bar_s)) if len(times) else 0
    last = int(math.floor((end - origin) / bar_s))
    reps, novelty, frozen, active = [], [], 0, 0
    for k in range(first, last + 1):
        start = origin + k * bar_s
        hits = REP.cycle_hits(times, start, bar_s, nb)
        o = rep.step(hits)
        active += int(hits.any())
        frozen += int(o["frozen"])
        if o["novelty"]:
            novelty.append(round(start, 2))
        if o["scored"] and active > WARMUP_BARS:
            reps.append(o["rep"])
    a = np.array(reps)
    return {"rep_mean": round(float(a.mean()), 3) if len(a) else None,
            "rep_median": round(float(np.median(a)), 3) if len(a) else None,
            "rep_q25": round(float(np.percentile(a, 25)), 3) if len(a) else None,
            "share_above_0_5": round(float((a > 0.5).mean()), 3) if len(a) else None,
            "share_below_0": round(float((a < 0).mean()), 3) if len(a) else None,
            "bars_scored": int(len(a)), "bars_frozen": frozen, "novelty_s": novelty,
            "hits_per_active_bar": round(len(times) / max(1, active), 2)}


def study_track(stem: str) -> dict:
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    kicks, snares = np.asarray(labels.kicks, float), np.asarray(labels.snares, float)
    end = float(max(kicks.max() if len(kicks) else 0, snares.max() if len(snares) else 0)) + 1.0
    g = R.track_grid(kicks, snares, end)
    bar_s, origin = 4 * g["beat_s"], g["origin_s"]
    minutes = max(1e-9, (end - min(kicks.min() if len(kicks) else end, snares.min() if len(snares) else end)) / 60)
    out = {"track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], "bar_s": round(bar_s, 4),
           "bins": REP.n_bins(bar_s), "kicks": int(len(kicks)), "snares": int(len(snares))}
    for cls, times in (("kick", kicks), ("snare", snares)):
        if len(times) < 8:
            out[cls] = None
            continue
        sweep = {("inf" if th is None else f"{th:g}"): run_class(times, origin, bar_s, end, th) for th in T_HALVES}
        best = max(sweep, key=lambda k: -9 if sweep[k]["rep_mean"] is None else sweep[k]["rep_mean"])
        rep8 = sweep[f"{REPORT_T_HALF:g}"]
        out[cls] = {"sweep": sweep, "best_t_half": best, "at_8s": rep8,
                    "novelty_per_min": round(len(rep8["novelty_s"]) / minutes, 2)}
    return out


def fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness")
    ap.add_argument("--fps")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = [study_track(s) for s in reviewed()]
    keys = ["inf" if th is None else f"{th:g}" for th in T_HALVES]
    lines = ["## Phase 0: repetition of the owner's labelled kicks and snares", "",
             f"{len(rows)} complete reviews. Bar = 4 beats of the human grid; bins of {REP.BIN_S * 1000:.0f} ms; "
             f"repPred per bar after {WARMUP_BARS} active bars. Hats not used.", "",
             f"### At T_half = {REPORT_T_HALF:g} s", "",
             "| track | BPM | grid fit | kick repPred (mean / q25) | kick bars > 0.5 | kick changes/min | "
             "snare repPred (mean / q25) | snare bars > 0.5 | snare changes/min | kick, snare best T_half |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        k, s = r["kick"], r["snare"]
        kc = f"{fmt(k['at_8s']['rep_mean'])} / {fmt(k['at_8s']['rep_q25'])}" if k else "-"
        sc = f"{fmt(s['at_8s']['rep_mean'])} / {fmt(s['at_8s']['rep_q25'])}" if s else "-"
        lines.append(f"| {r['track']} | {r['bpm']:.1f} | {r['grid_fit_12ms']:.2f} | {kc} | "
                     f"{fmt(k['at_8s']['share_above_0_5']) if k else '-'} | {k['novelty_per_min'] if k else '-'} | {sc} | "
                     f"{fmt(s['at_8s']['share_above_0_5']) if s else '-'} | {s['novelty_per_min'] if s else '-'} | "
                     f"{k['best_t_half'] if k else '-'}, {s['best_t_half'] if s else '-'} |")
    lines += ["", "### Mean repPred over tracks, by half-life (s)", "",
              "| class | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for cls in ("kick", "snare"):
        means = []
        for key in keys:
            v = [r[cls]["sweep"][key]["rep_mean"] for r in rows if r[cls] and r[cls]["sweep"][key]["rep_mean"] is not None]
            means.append(f"{np.mean(v):.3f}" if v else "-")
        lines.append(f"| {cls} | " + " | ".join(means) + " |")
    both = [r for r in rows if r["kick"] and r["snare"] and r["kick"]["at_8s"]["rep_mean"] is not None
            and r["snare"]["at_8s"]["rep_mean"] is not None]
    pk = [r["kick"]["at_8s"]["rep_mean"] for r in both]
    ps = [r["snare"]["at_8s"]["rep_mean"] for r in both]
    wins = sum(k > s for k, s in zip(pk, ps))
    lines += ["", f"Kicks more predictable than snares on {wins} of {len(pk)} tracks with both "
              f"(mean {np.mean(pk):.3f} vs {np.mean(ps):.3f} at {REPORT_T_HALF:g} s)."]
    text = "\n".join(lines)
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
