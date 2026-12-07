#!/usr/bin/env python3
"""L5 for the two-cycle memory's form (b), the pattern-sequence table (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.18):
how the chip's predictions score on the owner's complete reviews. Reported only (R1): nothing here changes the chip.

Per review, one harness run at the device level with --signals-trace and --ps-dump. After every cycle call the chip
holds three predictions of the coming cycle, read from the dump:

  1x      S3's own counts (the section memory, one cycle long)
  table   the pattern-sequence table's mixture, h cycles ahead (1x where the table has no prediction: no chain)
  chosen  the table where the chip's choice (plan 4.18: repPred summed over the section, ties to 1x) is the table,
          else 1x

each read as predicted kicks at M1's rule (circular local maxima of p at or above 0.4, ceiling_study.PEAK_MIN), placed
over the coming cycle (its start and period as the chip has them; a cycle whose period is more than 4% off S3's is not
predicted by either). Scored as the plan's T3 (section 6): F at +-50 ms against the human kicks per 4 s window, one to
one over the track, at the known lag with no offset search (since 2026-12-05; the search is a cross-check only,
confidence_study.offset_check), the horizons on the windows all of them cover (confidence_study.t3_windows).

  T3 at horizons 1, 2 and 4 per predictor; the bar (plan 4.18 L5): chosen T3 up on M1's tracks (dnb-energetic-
  breakbeat, dubstep-edm-halftime), no track down by more than 0.02 against 1x
  T3s    the chip's memory holds kicks only, so it predicts no snares. T3s here is the same reference model (S3's
         counts and the table, pattern_sequence_ref; L3 shows it equals the chip) driven by the human snares at the
         chip's own cycles and lock: what the memory would predict with perfect snare evidence
  M1     M1's P1, P2 and PS kick F on the labels at the human bar (ceiling_study, same corpus run), beside the chip's
         T3: how close the chip gets to the music's ceiling. test_pattern_sequence_parity shows the chip's table code
         gives M1's PS exactly on the labels
  held   the share of the chip's S3 cycles nearest x1/2, 1, 2 and 4 of the human beat (track_grid), by log ratio

    python tests/tracker/pattern_sequence_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import rhythm_xref as X  # noqa: E402
import verdict as V  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from pattern_loss_study import peaks  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg  # noqa: E402
from blinky_scoring.drum_scoring import load_drum_labels  # noqa: E402

FPS = 62.5
PREDICTORS = ("1x", "table", "chosen")
HORIZONS = C.HORIZONS
PEAK_MIN = 0.4                 # ceiling_study.PEAK_MIN (M1's reading of a probability pattern)
PERIOD_TOL = 0.04              # a coming cycle more than this off S3's cycle length isn't predicted
M1_TRACKS = ("dnb-energetic-breakbeat", "dubstep-edm-halftime")
BAR_DROP = 0.02                # plan 4.18 L5: no track down by more than this
MULTIPLES = (0.5, 1.0, 2.0, 4.0)


@dataclass
class Wrap:
    """One cycle call's predictions of the coming cycle (audio clock, s)."""
    start: float
    period: float
    nb: int
    choice: int
    p1: np.ndarray
    ph: dict                   # h -> the table's p (absent: no prediction)


def wraps_from_dump(dumps: list[PX.Dump]) -> list[Wrap]:
    out = []
    for d in dumps:
        if not d.active or len(d.p1) == 0 or abs(d.period / d.cycle - 1.0) > PERIOD_TOL:
            continue
        out.append(Wrap(start=C.report_start(d.frame, d.back), period=d.period / FPS, nb=d.nb, choice=d.choice, p1=d.p1,
                        ph=dict(d.ph)))
    return out


def pattern_for(w: Wrap, predictor: str, h: int) -> np.ndarray:
    """The probability pattern a predictor uses for the cycle h ahead of this wrap."""
    table = w.ph.get(h)
    if predictor == "1x" or table is None:
        return w.p1
    if predictor == "table":
        return table
    return table if w.choice == 2 else w.p1


def predicted_times(wraps: list[Wrap], predictor: str, h: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Every wrap's predicted kicks for the cycle h ahead, extrapolated from the wrap by its own period (no later
    wrap is read), and the span they cover: T3's own placement and horizons (confidence_study.place and
    horizon_predictions) at the tracker's cycles (each wrap is a cycle call: its start is report_start's)."""
    cyc = []
    for w in wraps:
        p = pattern_for(w, predictor, h)
        cyc.append((w.start, w.period, C.place(w.start, w.period, peaks(p, PEAK_MIN), len(p))))
    return C.horizon_predictions(cyc, h)


def t3_table(wraps: list[Wrap], hits: np.ndarray, starts: list[float], lag: float) -> dict:
    """T3 per window per predictor and horizon, on the windows every predictor and horizon covers. wraps on the audio
    clock, hits and starts on the label clock (audio = label + lag). Every predictor and horizon at T3's offset
    (confidence_study.T3_OFFSET_S, the known lag); the offset search at h = 1 is a cross-check only (offset_check)."""
    per: dict = {}
    for pr in PREDICTORS:
        p1, s1 = predicted_times(wraps, pr, 1)
        C.offset_check(p1 - lag, (s1[0] - lag, s1[1] - lag), hits, f"{pr} h=1")   # the search: a cross-check only
        for h in HORIZONS:
            ph, sp = predicted_times(wraps, pr, h)
            per[(pr, h)], _ = C.t3_windows(ph - lag, (sp[0] - lag, sp[1] - lag), hits, starts)
    if not per:
        return {}
    common = np.all([np.isfinite(np.asarray(v, float)) for v in per.values()], axis=0)
    return {k: [float(x) if c else float("nan") for x, c in zip(v, common)] for k, v in per.items()}


def mean(v) -> float | None:
    a = np.asarray(v, float)
    return round(float(np.nanmean(a)), 3) if np.isfinite(a).any() else None


def held_shares(dumps: list[PX.Dump], beat_frames: float) -> dict:
    ms = np.array(MULTIPLES)
    cyc = [d.cycle for d in dumps if d.active]
    if not cyc:
        return {}
    near = [float(ms[np.argmin(np.abs(np.log(c / (beat_frames * ms))))]) for c in cyc]
    return {f"x{m:g}": round(near.count(m) / len(near), 2) for m in MULTIPLES}


def snare_wraps(run: X.Run, snare_frames: list[int]) -> list[Wrap]:
    """The reference (S3's counts and the table) on the human snares at the chip's own cycles and lock: after every
    cycle call, what it would predict for the coming cycle."""
    rp = PX.Replay()
    prev = None
    out = []
    for kind, ins, o in run.trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], snare_frames)
        prev = (frame, back, period, o[X.O_L])
        if rp.rep is None or abs(period / (rp.rep.cycle_s * FPS) - 1.0) > PERIOD_TOL:
            continue
        ph = {}
        for h in HORIZONS:
            p = rp.table.predict(h) if rp.table is not None else None
            if p is not None:
                ph[h] = p
        out.append(Wrap(start=C.report_start(frame, back), period=period / FPS, nb=rp.rep.nb,
                        choice=rp.table.choice if rp.table is not None else 1, p1=rp.rep.p(), ph=ph))
    return out


def window_starts(end_label: float) -> list[float]:
    out, w0 = [], WARMUP_S
    while w0 + C.WIN_S <= end_label:
        out.append(w0)
        w0 += C.HOP_S
    return out


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    C.TRACK.set(stem)   # offset_check names the track in its messages
    from blinky_scoring import adtof_refine as AR
    import ceiling_study as CS
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    dump = d / "psdump.csv"
    files = X.harness(exe, pcm, d, [f"--ps-dump={dump}"], fps=fps)
    run = X.load(files)
    dumps = PX.read_dump(dump)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    end = float(len(run.f_rows)) / FPS
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    # The kick events' known lag behind the human kicks (harness_lag; the search is the cross-check only: against
    # kicks + snares it gave -57.7 and -20.0 ms on the two techno-minimal tracks)
    chk = HL.known(kick_ev[kick_ev >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    lag = chk.lag_s
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    starts = window_starts(end - lag)
    wraps = wraps_from_dump(dumps)
    import cycle_choice_study as CC   # here: cycle_choice_study imports this module
    t3, base = CC.with_baseline(t3_table(wraps, kicks, starts, lag), run, kicks, starts, lag, g, end - lag)
    snare_frames = [int(round((s + lag) * FPS)) for s in labels.snares]
    t3s = t3_table(snare_wraps(run, snare_frames), snares, starts, lag) if len(snares) >= 8 else {}
    m1 = CS.study_track(stem)
    m1k = m1.get("kick") or {}
    for p in files.values():
        Path(p).unlink(missing_ok=True)
    pcm.unlink(missing_ok=True)
    dump.unlink(missing_ok=True)
    return {
        "track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], **chk.as_dict(),
        "held": held_shares(dumps, g["beat_s"] * FPS), "wraps": len(wraps),
        "table_chosen_share": round(float(np.mean([w.choice == 2 for w in wraps])), 3) if wraps else None,
        "table_predicts_share": round(float(np.mean([1 in w.ph for w in wraps])), 3) if wraps else None,
        "max_stored": max((dd.stored for dd in dumps), default=0),
        "T3": {f"{p}_h{h}": mean(t3.get((p, h), [])) for p in PREDICTORS for h in HORIZONS},
        "T3_baseline": base,
        "T3s": {f"{p}_h{h}": mean(t3s.get((p, h), [])) for p in PREDICTORS for h in HORIZONS},
        "windows": int(np.isfinite(np.asarray(t3.get(("1x", 1), []), float)).sum()),
        "M1_kick_F": {k: (m1k.get(k) or {}).get("f") for k in ("P1", "P2", "PS")},
    }


def synthetic_row(name: str, exe: str, fps: float, tmpd: Path) -> dict:
    """A synthetic scenario (synth.py) scored the same way against its truth: which cycle the tracker holds there,
    and each predictor's T3 (A11: the two-bar pattern the table is for)."""
    C.TRACK.set(f"synthetic {name}")   # offset_check names the track in its messages
    import synth as S
    pcm, truth = S.scenario(name)
    d = tmpd / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "in.pcm"
    pcm.tofile(p)
    dump = d / "psdump.csv"
    files = X.harness(exe, p, d, [f"--ps-dump={dump}"], fps=fps)
    run = X.load(files)
    dumps = PX.read_dump(dump)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    kicks = np.asarray(truth.kicks, float)
    # the chip's event lag against the truth: the median distance to the nearest event
    lag = float(np.median([kick_ev[np.argmin(np.abs(kick_ev - k))] - k for k in kicks])) if len(kick_ev) else 0.0
    end = float(len(run.f_rows)) / FPS
    wraps = wraps_from_dump(dumps)
    t3 = t3_table(wraps, kicks[kicks >= WARMUP_S], window_starts(end - lag), lag)
    return {"track": f"synthetic {name}", "held": held_shares(dumps, truth.beat_s * FPS), "wraps": len(wraps),
            "table_chosen_share": round(float(np.mean([w.choice == 2 for w in wraps])), 3) if wraps else None,
            "max_stored": max((dd.stored for dd in dumps), default=0), "lag_ms": round(lag * 1000, 1),
            "T3": {f"{p}_h{h}": mean(t3.get((p, h), [])) for p in PREDICTORS for h in HORIZONS}}


def bar_check(rows: list[dict], predictor: str = "chosen", h: int = 1) -> dict:
    """Plan 4.18's L5 bar for a predictor against 1x: T3 up on M1's tracks, no track down by more than 0.02."""
    diffs = {}
    for r in rows:
        a, b = r["T3"].get(f"{predictor}_h{h}"), r["T3"].get(f"1x_h{h}")
        if a is not None and b is not None:
            diffs[r["track"]] = round(a - b, 3)
    up = {t: diffs.get(t) for t in M1_TRACKS}
    down = {t: v for t, v in diffs.items() if v < -BAR_DROP}
    return {"diffs": diffs, "m1_tracks": up, "down_more_than_bar": down,
            "met": all(v is not None and v > 0 for v in up.values()) and not down,
            "verdict": V.summarize(diffs, V.kick_noise(predictor))}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def report(rows: list[dict]) -> str:
    L = ["PATTERN-SEQUENCE TABLE (plan 4.18 form (b)) on the complete reviews: T3 per predictor and horizon", "",
         "| track | held x1/2 / x1 / x2 / x4 | windows | 1x h1 / h2 / h4 | table h1 / h2 / h4 | chosen h1 / h2 / h4 "
         "| chosen share | stored max |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hd = r["held"]
        L.append(f"| {r['track']} | {' / '.join(f3(hd.get(k)) for k in ('x0.5', 'x1', 'x2', 'x4'))} | {r['windows']} | "
                 + " | ".join(" / ".join(f3(r["T3"][f"{p}_h{h}"]) for h in HORIZONS) for p in PREDICTORS)
                 + f" | {f3(r['table_chosen_share'])} | {r['max_stored']} |")
    L += ["", "T3s (snares; the reference memory on the human snares at the chip's cycles, h = 1): 1x / table / chosen",
          ""]
    for r in rows:
        L.append(f"- {r['track']}: " + " / ".join(f3(r["T3s"][f"{p}_h1"]) for p in PREDICTORS))
    L += ["", "M1 on the labels (kick F at the human bar) beside the chip's T3 (h = 1):", "",
          "| track | M1 P1 | M1 P2 | M1 PS | chip 1x | chip table | chip chosen |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["M1_kick_F"]
        L.append(f"| {r['track']} | {f3(m['P1'])} | {f3(m['P2'])} | {f3(m['PS'])} | "
                 + " | ".join(f3(r["T3"][f"{p}_h1"]) for p in PREDICTORS) + " |")
    for pr in ("chosen", "table"):
        for h in HORIZONS:
            b = bar_check(rows, pr, h)
            L.append("")
            L.append(f"BAR ({pr} vs 1x, h = {h}): M1's tracks {b['m1_tracks']}; old rule met: {b['met']}; "
                     f"{V.line(b['verdict'])}")
    import cycle_choice_study as CC
    L += CC.baseline_lines(rows, ("chosen", "table", "1x"))
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", default="A11,A1,A4,A5", help="synthetic scenarios to report beside the reviews")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    rows, synth_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in [n for n in a.synthetic.split(",") if n]:
            synth_rows.append(synthetic_row(name, a.harness, a.fps, Path(tmp)))
            print(f"{synth_rows[-1]}", flush=True)
        for stem in reviewed():
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            r = rows[-1]
            print(f"{stem}: held {r['held']} T3 {r['T3']} chosen share {r['table_chosen_share']}", flush=True)
    text = "\n".join([report(rows), ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print()
    print(text)
    print()
    print("SYNTHETIC: which cycle the tracker holds and T3 (1x / table / chosen at h = 1, 2, 4)")
    for r in synth_rows:
        print(f"- {r['track']}: held {r['held']}, " + ", ".join(
            f"{p} " + " / ".join(f3(r["T3"][f"{p}_h{h}"]) for h in HORIZONS) for p in PREDICTORS)
            + f", table chosen on {f3(r['table_chosen_share'])} of the cycles, stored max {r['max_stored']}")
    if a.json:
        a.json.write_text(json.dumps({"synthetic": synth_rows, "tracks": rows, "bars": {f"{p}_h{h}": bar_check(rows, p, h)
                                                               for p in ("chosen", "table") for h in HORIZONS}},
                                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
