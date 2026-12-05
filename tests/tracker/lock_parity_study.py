#!/usr/bin/env python3
"""The phase 2 study's S1 against the chip's, on the owner's complete reviews (docs/COUPLED_RHYTHM_PLAN_2026_12.md
§9 phase 2: on reggaeton the study's S1 scored T1 = 0 from 86 s where the chip's lock scored 1).

One harness run per reviewed track with every dump. phase2_study.run_signals runs on it as the phase 2 study runs it
(its own kick events, the pattern-dump wraps, its own S3 for the re-open, the acf trace's decisions), and
rhythm_xref.study_vs_chip compares its decisions with the chip's traced ones: g, evidence, re-open, boundaries, lock.
Per track: the counts of each difference, the first lock difference and the input differences before it, the share of
decisions with each side's lock in the human beat's family (x1/2, x1, x2, x4 within 4%), and the decisions and S3
cycles around the first family difference.

    python tests/tracker/lock_parity_study.py --harness build/tracker_harness [--json out.json]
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
import phase2_study as P  # noqa: E402
import rhythm_xref as X  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode, find_ffmpeg  # noqa: E402

CONTEXT_S = 6.0


def beat_family_ok(L: float | None, beat_frames: float) -> bool | None:
    """The lock within 4% of the beat x {1/2, 1, 2, 4} (confidence_study's T1 rule); None for no lock."""
    if L is None:
        return None
    return any(abs(L / (beat_frames * m) - 1.0) <= C.TOL for m in (0.5, 1.0, 2.0, 4.0))


def t1_share(decs: list[dict], beat_frames: float, after_frame: int = 0) -> dict:
    """Share of decisions (from after_frame on) whose lock is in the beat's family, and how many had no lock."""
    v = [beat_family_ok(d["L"], beat_frames) for d in decs if d["frame"] >= after_frame]
    locked = [x for x in v if x is not None]
    return {"right": round(sum(locked) / len(locked), 3) if locked else None, "none": len(v) - len(locked), "n": len(v)}


def run_track(stem: str, exe: str, ffmpeg: str, tmpd: Path, fps: float) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    from blinky_scoring.drum_scoring import load_drum_labels
    d = tmpd / stem
    d.mkdir(parents=True, exist_ok=True)
    pcm = d / "in.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    files = X.harness(exe, pcm, d / "run", fps=fps)
    run = X.load(files)
    rows = np.genfromtxt(run.rows_path, delimiter=",", names=True)
    sig = P.run_signals(rows, run.pats, run.frames, run.acf)
    chip, study = X.chip_decisions(run), X.study_decisions(sig)
    cmp = X.compare_decisions(chip, study)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    end = float(rows["t_ms"][-1]) / 1000.0
    beat_f = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)["beat_s"] * X.FPS
    first_lock = next((c["frame"] for c in chip if c["locked"]), 0)
    out = {"track": stem, "beat_frames": round(beat_f, 3), "compare": cmp,
           "t1_chip": t1_share(chip, beat_f, first_lock), "t1_study": t1_share(study, beat_f, first_lock)}
    fd = cmp["first_family_diff"]
    if fd is not None:
        f0 = fd[1]
        lo, hi = f0 - CONTEXT_S * X.FPS, f0 + CONTEXT_S * X.FPS
        out["around"] = [(c["frame"], c["g"], c["evidence"], c["reopen"], c["bounds"], c["L"], s["g"], s["evidence"],
                          s["reopen"], s["bounds"], s["L"]) for c, s in zip(chip, study) if lo <= c["frame"] <= hi]
        s3_chip = X.replay_section_memory(run)["series"]          # (start s, repPred, repN) per chip cycle
        out["s3_chip"] = [(round(t, 3), r, n) for t, r, n in s3_chip if lo / X.FPS <= t <= hi / X.FPS]
        out["s3_study"] = [(round(x["t"], 3), round(x["period_f"], 2), x["rep"], x["remap"]) for x in sig["s3"]
                           if lo / X.FPS <= x["t"] <= hi / X.FPS]
        ek = sig["ek"]
        out["kicks_study"] = [round(float(e), 3) for e in ek if lo / X.FPS <= e <= hi / X.FPS]
        fw_k = [int(run.f_rows[n][1][0]) for n in X.fw_event_rows(run)]
        out["kicks_chip"] = [round(k / X.FPS, 3) for k in fw_k if lo <= k <= hi]
        out["patterns"] = [(round(tw, 3), pf, len(p)) for tw, pf, p in run.pats if lo / X.FPS <= tw <= hi / X.FPS]
    # The whole run, compactly: per decision (frame, chip g, chip lock, chip locked, chip re-open, study lock, study
    # re-open), and per chip cycle (C call frame, back, period, the lock after the call, locked) beside the study's
    # cycles (start s, period, repPred, how) and the lock its S3 used (the study's lock at the cycle start).
    out["series"] = [(c["frame"], c["g"], c["L"], c["locked"], c["reopen"], s["L"], s["reopen"]) for c, s in zip(chip, study)]
    out["chip_cycles"] = [(int(ins[0]), round(ins[1], 3), round(ins[2], 3), o[X.O_L], o[X.O_LOCKED], o[X.O_REP])
                          for k, ins, o in run.trace if k == "C"]
    dt = [x["t"] for x in sig["dec"]]
    lock_at = lambda t0: (sig["dec"][int(np.searchsorted(dt, t0, side="right")) - 1]["L"]  # noqa: E731
                          if np.searchsorted(dt, t0, side="right") > 0 else None)
    out["study_cycles"] = [(round(x["t"], 4), round(x["period_f"], 3), x["rep"], x["remap"], lock_at(x["t"]))
                           for x in sig["s3"]]
    for p in d.rglob("*"):   # the dumps are tens of MB per track
        if p.is_file():
            p.unlink()
    return out


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.2f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tracks", nargs="*")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in a.tracks or reviewed():
            r = run_track(stem, a.harness, ffmpeg, Path(tmp), a.fps)
            out.append(r)
            c = r["compare"]
            print(f"{stem:28s} decisions {c['decisions']} g {c['g']} evidence {c['evidence']} reopen {c['reopen']} "
                  f"bounds {c['bounds']} lock {c['lock']} family {c['lock_family']} first {c['first_family_diff']} "
                  f"T1 chip {r['t1_chip']} study {r['t1_study']}", flush=True)
    lines = ["## S1: the phase 2 study's lock against the chip's (decision by decision)", "",
             "| track | decisions | g | evidence | re-open | boundaries | lock | lock family | first family diff (s) | "
             "T1 chip | T1 study |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        c = r["compare"]
        fd = c["first_family_diff"]
        lines.append(f"| {r['track']} | {c['decisions']} | {c['g']} | {c['evidence']} | {c['reopen']} | {c['bounds']} | "
                     f"{c['lock']} | {c['lock_family']} | {fmt(fd[1] / X.FPS) if fd else '-'} | "
                     f"{fmt(r['t1_chip']['right'])} | {fmt(r['t1_study']['right'])} |")
    for r in out:
        if r.get("around"):
            lines += ["", f"### {r['track']}: around the first family difference",
                      f"input differences before the first lock difference: {r['compare']['inputs_before_first_lock_diff'][-12:]}",
                      "frame | chip g ev ro b L | study g ev ro b L"]
            for x in r["around"]:
                lines.append(" | ".join([str(x[0]), " ".join(fmt(v) for v in x[1:6]), " ".join(fmt(v) for v in x[6:])]))
            lines.append(f"S3 chip (start, repPred, repN): {r['s3_chip']}")
            lines.append(f"S3 study (start, period, repPred, remap): {r['s3_study']}")
    text = "\n".join(lines)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": out}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
