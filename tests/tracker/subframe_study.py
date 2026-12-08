#!/usr/bin/env python3
"""The section memories' sensitivity to sub-frame cycle starts (coupled-rhythm plan section 10 item 7, found by the
phase filter's L5, #346): every one of the chip's own cycle starts moved by the same fraction of a frame, and the
memories' T3 / T3s on the owner's complete reviews at each shift. A shift that moves nothing audible should move
nothing measured; this measures how far it does.

Per review, one harness run at the device level (pattern bias 0.3) with the signals trace and the snare dumps, as
snare_memory_study. The memories are that study's (S3's 1x, the pattern-sequence table, the cycle choice's pick and the
bar oracle), driven over the chip's cycles and lock by its loops (snare_memory_study.table_wraps / choice_wraps), with
every cycle call's start (report frame - back) moved by `delta` frames (shift_run: back - delta, the report frame and
every trace index kept, so the causal providers and the kick gate's decisions are unchanged). Four evidence streams:

  human_snare  the human snares at the kick events' known lag, as whole frames (the snare memory's ceiling)
  nrf_snare    the nRF52840's snare events (causal), at the frame clock's known lag (harness_lag.CANDIDATE_S, as
               snare_memory_study; ONSET_S, the rows' clock about 7 ms later, until 2026-12-08)
  human_kick   the human kicks at the kick events' known lag, as whole frames (the kick memory's ceiling)
  chip_kick    the chip's kick events as its RhythmSignals saw them, through the kick gate (the chip's kick memory)
  chip_kick_ungated  the same without the gate: the kick gate's gain (plan 4.25) at every shift

T3 at h = 1 against the human snares (T3s) or kicks (T3), at the known lag, through snare_memory_study.t3s (the
studies' own placement, windows and known lag). Reported: per stream and form, the mean over the reviews at each shift, and per review the
spread (max - min) over the shifts.

    python tests/tracker/subframe_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_lag as HL  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import rhythm_xref as X  # noqa: E402
import snare_memory_study as M  # noqa: E402
import snare_xref as SX  # noqa: E402
import verdict as V  # noqa: E402

FPS = 62.5
SHIFTS = tuple(round(x, 2) + 0.0 for x in np.arange(-1.0, 1.0001, 0.1))   # + 0.0: no -0.0
STREAMS = ("human_snare", "nrf_snare", "human_kick", "chip_kick", "chip_kick_ungated")
FORMS = ("1x", "table", "chosen", "bar")


def shift_run(run: X.Run, delta: float) -> X.Run:
    """The run with every cycle call's start moved by `delta` frames (later for delta > 0): back - delta. The report
    frame, the trace's order and indices (the kick gate's decisions) and every other call are kept."""
    if delta == 0:
        return run
    tr = [(k, [ins[0], ins[1] - delta, *ins[2:]] if k == "C" else ins, o) for k, ins, o in run.trace]
    return replace(run, trace=tr)


def t3_forms(run: X.Run, events: M.Provider, truth: np.ndarray, starts: list[float], lag: float, beat_f: float,
             gate: bool = False) -> dict:
    """T3 at h = 1 of the four forms over `run`'s cycles, per window: snare_memory_study.t3s_windows (the studies' own
    t3_table: T3's placement, windows and known lag)."""
    t = M.t3s_windows(run, events, truth, starts, lag, beat_f, gate=gate)
    return {f: t[f"{f}_h1"] for f in FORMS}


FAMILIES = (("human_snare", "nrf_snare"), ("human_kick", "chip_kick", "chip_kick_ungated"))


def sweep(run: X.Run, streams: dict, beat_f: float, shifts=SHIFTS) -> dict:
    """{stream: {shift: {form: T3}}}. streams: name -> (provider, truth (label clock), lag s, window starts, gate).
    At each shift the streams scored against the same truth (FAMILIES: the snares; the kicks) are on the windows all
    of them cover (verdict.shared), so the gate's gain is a paired difference (plan section 6, 2026-12-07)."""
    out: dict = {name: {} for name in streams}
    for d in shifts:
        r = shift_run(run, d)
        w = {name: t3_forms(r, prov, truth, starts, lag, beat_f, gate)
             for name, (prov, truth, lag, starts, gate) in streams.items()}
        fams = list(FAMILIES) + [(n,) for n in w if not any(n in f for f in FAMILIES)]
        for fam in fams:
            sh = V.shared({n: w[n] for n in fam if n in w})
            for n, t in sh.items():
                out[n][d] = M.window_means(t)
    return out


def spread(curve: dict, form: str) -> float | None:
    v = [c[form] for c in curve.values() if c.get(form) is not None]
    return round(max(v) - min(v), 3) if v else None


def noise_table(rows: list[dict], source: str = "") -> dict:
    """Each review's own measured noise (verdict.py, plan section 6): the spread of T3 over the shifts, per stream and
    form. The per-track flag of every study's bar reads it (verdict.load_noise; subframe_noise.json, --noise-out)."""
    return {"source": source, "what": "T3 (h = 1) max - min over the sub-frame shifts of the cycle starts, per review",
            "spread": {r["track"]: {s: {f: spread(c, f) for f in FORMS} for s, c in r["sweep"].items()}
                       for r in rows}}


def gate_gain(rows: list[dict], form: str) -> dict:
    """The kick gate's gain per review averaged over the shifts (chip_kick - chip_kick_ungated): the alignment-free
    reading, with verdict.summarize's uncertainty."""
    diffs = {}
    for r in rows:
        g, u = r["sweep"].get("chip_kick"), r["sweep"].get("chip_kick_ungated")
        if not g or not u:
            continue
        v = [g[d][form] - u[d][form] for d in g if g[d][form] is not None and u[d].get(form) is not None]
        if v:
            diffs[r["track"]] = round(float(np.mean(v)), 4)
    return V.summarize(diffs, V.load_noise("chip_kick", form))


# --- one review -------------------------------------------------------------------------------------------------------


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    hpath = CORPUS / "drums_human" / f"{stem}.drums.json"
    labels = load_drum_labels(hpath, CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    sn = d / "snare.csv"
    files = X.harness(exe, pcm, d, ["--onset-pattern-bias=0.3", f"--snare-dump={sn}"], fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    end = float(len(run.f_rows)) / FPS
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    klag = HL.known(kick_ev[kick_ev >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events").lag_s
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    beat_f = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)["beat_s"] * FPS
    nrf = M.chip_events(SX.read_dump(sn))
    nrf_t = np.asarray([n / FPS for n, _ in nrf], float)
    slag = HL.known(nrf_t[nrf_t >= WARMUP_S], snares, end - WARMUP_S, HL.CANDIDATE_S,
                    f"{stem} nrf snare events").lag_s
    frames = lambda ts: [int(round((t + klag) * FPS)) for t in ts]  # noqa: E731
    streams = {}
    if len(snares) >= 8:
        streams["human_snare"] = (M.constant(frames(labels.snares)), snares, klag, PS.window_starts(end - klag), False)
        streams["nrf_snare"] = (M.provider_of(nrf), snares, slag, PS.window_starts(end - slag), False)
    streams["human_kick"] = (M.constant(frames(labels.kicks)), kicks, klag, PS.window_starts(end - klag), False)
    streams["chip_kick"] = (M.kick_provider(run), kicks, klag, PS.window_starts(end - klag), True)
    streams["chip_kick_ungated"] = (M.kick_provider(run), kicks, klag, PS.window_starts(end - klag), False)
    out = {"track": stem, "sweep": sweep(run, streams, beat_f)}
    for p in list(files.values()) + [sn, pcm]:
        Path(p).unlink(missing_ok=True)
    return out


# --- report -------------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def report(rows: list[dict]) -> str:
    L = ["## SUBFRAME: the memories' T3 against a sub-frame shift of every cycle start (h = 1)", "",
         f"{len(rows)} complete reviews; shifts {SHIFTS[0]:+.1f} .. {SHIFTS[-1]:+.1f} frames by 0.1.", ""]
    for s in STREAMS:
        have = [r for r in rows if s in r["sweep"]]
        if not have:
            continue
        L += [f"### {s}", "", "| shift | " + " | ".join(FORMS) + " |", "|---|" + "---|" * len(FORMS)]
        for d in SHIFTS:
            cells = []
            for f in FORMS:
                v = [r["sweep"][s][d][f] for r in have if r["sweep"][s][d][f] is not None]
                cells.append(f3(round(float(np.mean(v)), 3)) if v else "-")
            L.append(f"| {d:+.1f} | " + " | ".join(cells) + " |")
        L += ["", "Per review, T3 at shift 0 and its spread (max - min) over the shifts:", "",
              "| track | " + " | ".join(f"{f} @0 / spread" for f in FORMS) + " |", "|---|" + "---|" * len(FORMS)]
        sp = {f: [] for f in FORMS}
        for r in have:
            cur = r["sweep"][s]
            cells = []
            for f in FORMS:
                x = spread(cur, f)
                if x is not None:
                    sp[f].append(x)
                cells.append(f"{f3(cur[0.0][f])} / {f3(x)}")
            L.append(f"| {r['track']} | " + " | ".join(cells) + " |")
        L.append("| **mean spread / max** | " + " | ".join(
            f"{np.mean(v):.3f} / {np.max(v):.3f}" if v else "-" for v in sp.values()) + " |")
        L.append("")
    gate = [r for r in rows if "chip_kick" in r["sweep"] and "chip_kick_ungated" in r["sweep"]]
    if gate:
        L += ["### The kick gate's gain (chip_kick - chip_kick_ungated, mean over the reviews) at each shift", "",
              "| shift | 1x | chosen |", "|---|---|---|"]
        for d in SHIFTS:
            cells = []
            for f in ("1x", "chosen"):
                v = [r["sweep"]["chip_kick"][d][f] - r["sweep"]["chip_kick_ungated"][d][f] for r in gate
                     if r["sweep"]["chip_kick"][d][f] is not None and r["sweep"]["chip_kick_ungated"][d][f] is not None]
                cells.append(f"{np.mean(v):+.3f}" if v else "-")
            L.append(f"| {d:+.1f} | " + " | ".join(cells) + " |")
        L.append("")
        for f in ("1x", "chosen"):
            L.append(f"GATE GAIN ({f}, averaged over the shifts per review): {V.line(gate_gain(gate, f))}")
        L.append("")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from parallel import map_tracks
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--noise-out", type=Path, help="write each review's sub-frame spread (subframe_noise.json)")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    with tempfile.TemporaryDirectory() as tmp:
        sys.stdout.flush()
        job = functools.partial(study_track, exe=a.harness, fps=a.fps, ffmpeg=ffmpeg, tmpd=Path(tmp))
        rows = list(map_tracks(job, reviewed()))
    text = report(rows)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": [{**r, "sweep": {s: {str(d): v for d, v in c.items()}
                                                                for s, c in r["sweep"].items()}} for r in rows]}))
    if a.noise_out:
        src = f"tracker-study run {os.environ['GITHUB_RUN_ID']} (subframe)" if os.environ.get("GITHUB_RUN_ID") \
            else "local run (subframe)"
        a.noise_out.write_text(json.dumps(noise_table(rows, src), indent=1) + "\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
