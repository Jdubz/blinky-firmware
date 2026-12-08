#!/usr/bin/env python3
"""Before/after of a tracker behaviour fix (coupled-rhythm plan 11): the same audio through two harness builds, the
fix's (--harness) and its base's (--base-harness, e.g. staging's), scored the same way.

On each complete review (R2: blinky-corpus edm/drums_human/, "complete": true), at device level, per build:
  drumF       the picked onsets against the human kicks + snares, +-50 ms one-to-one (blinky_scoring's match_count, as
              score_drums scores), at the known onset lag (harness_lag.ONSET_S), after warm-up
  T3          confidence_study's next-cycle kick F: at each of the tracker's own cycles, the fold pattern it held at the
              cycle's start against the human kicks (plan section 6, the headline), on the windows both builds score
              (verdict.shared_records: paired)
  T3_all      the same T3 on all of each build's own windows (unpaired: a build that scores more cycles counts them)
  T1          the share of rows whose period is on the human beat's family (x 1/2, 1, 2, 4, +-4%), same windows
  tempo_err   the median over the rows after warm-up of the period's distance from the nearest of those multiples, %
Each per-track delta (fix - base) goes through verdict.summarize: the mean, its paired bootstrap 95% interval, the
sign-flip p, the mean without the top track, the median and the counts up and down. tempo_err is better when lower.

On the synthetic scenarios (synth.py, known truth; --synthetic, default A1,A2,A2d,A3), per build: T3 and T1 on the
truth (T1 against each section's own tempo), the slot cache's resets (the harness's slot_resets column, where the
build writes it) and, for A3, the breakdown and the recall: the slot held before the breakdown and after the drums
return, T3, T1 and plp_conf over the 15 s after they return.

    python tests/tracker/before_after_study.py --harness build/tracker_harness \\
        --base-harness build/tracker_harness_base [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import synth as S  # noqa: E402
import verdict as V  # noqa: E402
from drum_errors_study import edges, reviewed  # noqa: E402
from parallel import DEFAULT_JOBS, map_tracks  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402
from blinky_scoring.drum_scoring import DRUM_TOL_SEC, load_drum_labels, match_count  # noqa: E402

SIDES = ("base", "fix")
MULTS = (0.5, 1.0, 2.0, 4.0)
RECALL_S = 15.0            # A3: the span after the drums return that recall is judged on
# Each scenario's tempo by section: (start s, BPM). T1 reads the tempo of the section a row is in.
TEMPI = {"A1": [(0.0, 128.0)], "A2": [(0.0, 128.0), (30.0, 132.0)], "A2d": [(0.0, 128.0), (30.0, 60.0)],
         "A3": [(0.0, 128.0)], "A6": [(0.0, 140.0)]}


def beat_frames_at(t: np.ndarray, tempi: list[tuple[float, float]]) -> np.ndarray:
    """The beat in frames at each time t (s), from the section it falls in."""
    out = np.full(len(t), C.FPS_SPECTRAL * 60.0 / tempi[0][1])
    for t0, bpm in tempi[1:]:
        out[t >= t0] = C.FPS_SPECTRAL * 60.0 / bpm
    return out


def tempo_err(period_f: np.ndarray, beat_f: np.ndarray) -> np.ndarray:
    """Per row: the period's relative distance from the nearest of MULTS x the beat, in %."""
    return 100.0 * np.min([np.abs(period_f / (beat_f * m) - 1.0) for m in MULTS], axis=0)


def run_side(exe: str, pcm: Path, tmpd: Path, tag: str, fps: float) -> tuple[np.ndarray, list]:
    st = tmpd / f"{tag}_sig.csv"
    rows = run_harness(exe, pcm, tmpd / f"{tag}.csv", fps, 0.25, 1, [f"--signals-trace={st}"])
    cycles = C.tracker_cycles(st)
    st.unlink()
    return rows, cycles


def slot_resets(rows: np.ndarray, t0: float = 0.0, t1: float = float("inf")) -> int | None:
    """Slot-cache resets in [t0, t1) s from the harness's cumulative slot_resets column (None: the build has none)."""
    if "slot_resets" not in (rows.dtype.names or ()):
        return None
    t = rows["t_ms"] / 1000.0
    c = rows["slot_resets"]
    before = c[t < t0]
    inside = c[(t >= t0) & (t < t1)]
    if not len(inside):
        return 0
    return int(inside[-1] - (before[-1] if len(before) else 0))


def drum_f(det_h: np.ndarray, labels, lag: float) -> tuple[float, float]:
    """(drum F, kick recall) at +-50 ms of the detections (harness clock) against windowed labels, at the known lag:
    score_drums' arithmetic without its lag search."""
    est = sorted(float(t) - lag for t in det_h)
    drums = sorted(labels.kicks + labels.snares)
    tp = match_count(est, drums, DRUM_TOL_SEC)
    p = tp / len(est) if est else 0.0
    r = tp / len(drums) if drums else float("nan")
    kr = match_count(est, sorted(labels.kicks), DRUM_TOL_SEC) / len(labels.kicks) if labels.kicks else float("nan")
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0, kr


def review_side(stem: str, exe: str, fps: float, pcm: Path, labels, tmpd: Path, tag: str) -> dict:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    rows, cycles = run_side(exe, pcm, tmpd, tag, fps)
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    det, _ = edges(rows)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    lag = HL.ONSET_S
    wins, _, ncycles = C.score_track(rows, cycles, det, labels, g["beat_s"], end, lag, f"{stem} {tag} T3")
    df, kr = drum_f(det, labels.window(WARMUP_S, end), lag)
    keep = t >= WARMUP_S
    beat_f = np.full(int(keep.sum()), g["beat_s"] * C.FPS_SPECTRAL)
    return {"windows": wins, "cycles": ncycles, "drumF": round(float(df), 4), "kick_r50": round(float(kr), 4),
            "tempo_err": round(float(np.median(tempo_err(rows["period_f"][keep], beat_f))), 3),
            "slot_resets": slot_resets(rows), "bpm_grid": g["bpm"]}


def study_review(stem: str, exes: dict, fps: float, ffmpeg: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        pcm = tmpd / f"{stem}.pcm"
        decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
        labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json",
                                  CORPUS / f"{stem}.onsets_consensus.json")
        sides = {s: review_side(stem, exes[s], fps, pcm, labels, tmpd, s) for s in SIDES}
    shared = V.shared_records({s: sides[s]["windows"] for s in SIDES}, ("T3", "T1"))
    out = {"track": stem}
    for s in SIDES:
        r = sides[s]
        out[s] = {"drumF": r["drumF"], "kick_r50": r["kick_r50"], "T3": shared[s]["T3"], "T1": shared[s]["T1"],
                  "T3_all": V.window_mean([w["T3"] for w in r["windows"]]), "tempo_err": r["tempo_err"], "cycles": r["cycles"], "slot_resets": r["slot_resets"]}
    return out


def mode(v: np.ndarray) -> int | None:
    v = np.asarray(v, int)
    if not len(v):
        return None
    vals, n = np.unique(v, return_counts=True)
    return int(vals[np.argmax(n)])


def synthetic_side(name: str, exe: str, fps: float, pcm: Path, truth: S.Truth, tmpd: Path, tag: str) -> dict:
    rows, cycles = run_side(exe, pcm, tmpd, tag, fps)
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    lag = HL.ONSET_S
    det, _ = edges(rows)
    kicks = np.asarray([k for k in truth.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in truth.snares if WARMUP_S <= s <= end], float)
    wins, _, _ = C.score_windows(rows, cycles, kicks, snares, det - lag, lag, truth.beat_s, end, f"{name} {tag} T3")
    tempi = TEMPI.get(name, [(0.0, 60.0 / truth.beat_s)])
    keep = t >= WARMUP_S
    err = tempo_err(rows["period_f"][keep], beat_frames_at(t[keep] - lag, tempi))
    out = {"T3": V.window_mean([w["T3"] for w in wins]), "T1": round(float(np.mean(err <= 100.0 * C.TOL)), 3),
           "tempo_err": round(float(np.median(err)), 3), "slot_resets": slot_resets(rows),
           "slot_resets_after_30s": slot_resets(rows, 30.0)}
    if name == "A3" and len(truth.sections) >= 2:
        brk, back = truth.sections[0], truth.sections[1]
        tl = t - lag
        before = (tl >= brk - 10.0) & (tl < brk)
        after = (tl >= back) & (tl < back + RECALL_S)
        settled = (tl >= back + 5.0) & (tl < back + RECALL_S)
        wa = [w["T3"] for w in wins if back <= w["t0"] <= back + RECALL_S - C.WIN_S]
        out["A3"] = {"slot_before": mode(rows["slot"][before]), "slot_after": mode(rows["slot"][settled]),
                     "T3_after": V.window_mean(wa),
                     "T1_after": round(float(np.mean(tempo_err(rows["period_f"][after], beat_frames_at(
                         tl[after], tempi)) <= 100.0 * C.TOL)), 3),
                     "plp_conf_after": round(float(np.mean(rows["plp_conf"][after])), 3),
                     "bpm_min_in_breakdown": round(float(np.min(rows["bpm"][(tl >= brk) & (tl < back)])), 2),
                     "slot_resets_in_breakdown": slot_resets(rows, brk + lag, back + lag)}
        out["A3"]["recalled"] = (out["A3"]["slot_before"] is not None and out["A3"]["slot_before"] >= 0
                                 and out["A3"]["slot_after"] == out["A3"]["slot_before"])
    return out


def study_synthetic(name: str, exes: dict, fps: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        pcm_arr, truth = S.scenario(name)
        pcm = tmpd / "in.pcm"
        pcm_arr.tofile(pcm)
        return {"scenario": name, **{s: synthetic_side(name, exes[s], fps, pcm, truth, tmpd, s) for s in SIDES}}


METRICS = (("drumF", +1), ("T3", +1), ("T1", +1), ("tempo_err", -1), ("T3_all", +1))


def verdicts(tracks: list[dict]) -> dict:
    """verdict.summarize of each metric's per-track delta, signed so that up is better (tempo_err: base - fix)."""
    out = {}
    for k, sign in METRICS:
        diffs = {}
        for r in tracks:
            a, b = r["base"][k], r["fix"][k]
            diffs[r["track"]] = None if a is None or b is None else sign * (b - a)
        out[k] = V.summarize(diffs)
    return out


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
        f"{v:.3f}" if isinstance(v, float) else str(v))


def report(tracks: list[dict], synth: list[dict], ver: dict, fps: float) -> str:
    lines = [f"## BEFORE/AFTER: {len(tracks)} complete reviews, device level, {fps:g} fps (base -> fix)", "",
             "| track | drumF | T3 | T1 | tempo err % | T3 all | slot resets |", "|---|---|---|---|---|---|---|"]
    for r in tracks:
        b, x = r["base"], r["fix"]
        lines.append(f"| {r['track']} | {f3(b['drumF'])} -> {f3(x['drumF'])} | {f3(b['T3'])} -> {f3(x['T3'])} | "
                     f"{f3(b['T1'])} -> {f3(x['T1'])} | {f3(b['tempo_err'])} -> {f3(x['tempo_err'])} | "
                     f"{f3(b['T3_all'])} -> {f3(x['T3_all'])} | {f3(b['slot_resets'])} -> {f3(x['slot_resets'])} |")
    lines += ["", "| mean | " + " | ".join(
        f"{np.nanmean([np.nan if r['base'][k] is None else r['base'][k] for r in tracks]):.3f} -> "
        f"{np.nanmean([np.nan if r['fix'][k] is None else r['fix'][k] for r in tracks]):.3f}"
        for k, _ in METRICS) + " | |", ""]
    lines += ["### Verdict rows (verdict.summarize; delta signed so up is better; tempo err: base - fix)", ""]
    for k, _ in METRICS:
        lines.append(f"- {k}: {V.line(ver[k])}")
    lines += ["", "### Synthetic scenarios (base -> fix)", "",
              "| scenario | T3 | T1 | tempo err % | slot resets | resets after 30 s |", "|---|---|---|---|---|---|"]
    for r in synth:
        b, x = r["base"], r["fix"]
        lines.append(f"| {r['scenario']} | {f3(b['T3'])} -> {f3(x['T3'])} | {f3(b['T1'])} -> {f3(x['T1'])} | "
                     f"{f3(b['tempo_err'])} -> {f3(x['tempo_err'])} | {f3(b['slot_resets'])} -> "
                     f"{f3(x['slot_resets'])} | {f3(b['slot_resets_after_30s'])} -> {f3(x['slot_resets_after_30s'])} |")
    for r in synth:
        if "A3" in r["base"]:
            lines += ["", "A3, the breakdown (30-45 s) and the recall (the 15 s after the drums return):", ""]
            for s in SIDES:
                a = r[s]["A3"]
                lines.append(f"- {s}: slot {a['slot_before']} before, {a['slot_after']} after (recalled "
                             f"{a['recalled']}); T3 after {f3(a['T3_after'])}, T1 after {f3(a['T1_after'])}, "
                             f"plp_conf after {f3(a['plp_conf_after'])}; lowest BPM in the breakdown "
                             f"{f3(a['bpm_min_in_breakdown'])}; slot resets in it {f3(a['slot_resets_in_breakdown'])}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True, help="the fix's harness")
    ap.add_argument("--base-harness", required=True, help="the base's harness (e.g. staging's)")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", default="A1,A2,A2d,A3")
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    exes = {"base": a.base_harness, "fix": a.harness}
    sys.stdout.flush()
    tracks = list(map_tracks(functools.partial(study_review, exes=exes, fps=a.fps, ffmpeg=ffmpeg), reviewed(),
                             a.jobs))
    names = [n for n in a.synthetic.split(",") if n]
    synth = list(map_tracks(functools.partial(study_synthetic, exes=exes, fps=a.fps), names, a.jobs))
    ver = verdicts(tracks)
    text = report(tracks, synth, ver, a.fps)
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"fps": a.fps, "tracks": tracks, "synthetic": synth, "verdicts": ver},
                                     indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
