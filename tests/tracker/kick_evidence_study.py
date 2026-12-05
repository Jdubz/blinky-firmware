#!/usr/bin/env python3
"""L5 for the kick evidence (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25): does the chip's percussive confirmation of each
kick event separate the human kicks from bass notes, and does memory fed only the confirmed events predict the next
cycle's kicks better? Reported only (R1): nothing here changes the chip.

Per review, one harness run at the device level with --signals-trace, --cc-dump and --ps-dump.

Events (the kick events' known lag, harness_lag.KICK_EVENT_S, places them on the label clock):
  K / B         an event with a human kick within +-50 ms / with none (ducking_study.classes, M3's classes)
  AUROC         P (the decided events' percussiveness), K against B, within track (ducking_study.two_sample_auroc)
  precision     the share of events that are K; recall: the share of human kicks with an event within +-50 ms;
                all of the chip's kick events against the confirmed ones

The what-if: S3's reference and the cycle choice's (cycle_choice_xref.Replay), and the pattern-sequence table's
(pattern_sequence_xref.Replay), driven at the chip's own cycles and lock (rhythm_xref.cycle_lock) by three streams:
  all           every kick event of the chip: today's evidence; it must reproduce the chip's own predictions (the
                dumps), or the what-if isn't measuring the chip (reported as `reproduces_chip`)
  confirmed     the events the chip didn't reject: decided with the kick flag, or not decided (abstained, or still
                pending at the end); only the trace's fields decide it, never a label
  human         the human kicks, placed at the known lag: perfect evidence, the ceiling
T3 (confidence_study's, at the known lag) at h = 1, 2 and 4 for the 1x (S3's counts), the cycle choice's chosen cycle,
the fixed-bar oracle, and the table's choice. T3s: the same reference on the human snares (unchanged by construction:
kick evidence never sees snares).

Proposed bar (plan 4.25; the owner may change it): confirmed against all, chosen at h = 1: mean T3 up and no track
down by more than 0.02; the 1x and the table on the same rule, reported. The AUROC above 0.5 on most tracks with at
least 10 events of each class.

    python tests/tracker/kick_evidence_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import cycle_choice_study as CS  # noqa: E402
import cycle_choice_xref as CX  # noqa: E402
import ducking_study as D  # noqa: E402
import harness_lag as HL  # noqa: E402
import kick_evidence_xref as KX  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import rhythm_xref as X  # noqa: E402

FPS = 62.5
HORIZONS = C.HORIZONS
STREAMS = ("all", "confirmed", "human")
CC_PREDICTORS = ("1x", "bar", "chosen")
PS_PREDICTORS = PS.PREDICTORS          # ("1x", "table", "chosen")
BAR_DROP = 0.02
MIN_CLASS = 10


# --- events ----------------------------------------------------------------------------------------------------------


def kick_event_frames(run: X.Run) -> list[int]:
    """The chip's kick events: the frames where its traced kick-event count steps."""
    out, prev = [], 0
    for _, ins, o in run.f_rows:
        if o[X.O_KICKS] > prev:
            out.append(int(ins[0]))
        prev = o[X.O_KICKS]
    return out


def decisions(sig) -> dict[int, tuple[int, bool]]:
    """event frame -> (P in Q8 dB, kick), from the trace's kick-evidence fields alone (the decided total steps)."""
    out, prev = {}, 0
    for f in KX.ke_fields(sig):
        if f[0] > prev:
            out[f[3]] = (f[4], bool(f[6]))
        prev = f[0]
    return out


def confirmed_frames(events: list[int], dec: dict[int, tuple[int, bool]]) -> list[int]:
    """The events the chip didn't reject: kick flag set, or never decided."""
    return [e for e in events if e not in dec or dec[e][1]]


def streams_for(events: list[int], dec: dict, kicks_label, lag: float) -> dict[str, list[int]]:
    """The three event streams: the chip's events, the confirmed ones (the trace's fields alone), and the human kicks
    on the harness clock (label + lag)."""
    return {"all": list(events), "confirmed": confirmed_frames(events, dec),
            "human": [int(round((k + lag) * FPS)) for k in kicks_label]}


def recall(events_label: np.ndarray, kicks: np.ndarray, tol: float = D.DRUM_TOL_SEC) -> float:
    """The share of human kicks with an event within +-tol."""
    if not len(kicks):
        return float("nan")
    return float(np.mean(D.classes(np.asarray(kicks, float), np.asarray(events_label, float), tol)))


def event_table(events: list[int], dec: dict, kicks: np.ndarray, lag: float, t_min: float, t_max: float) -> dict:
    """K/B classes, the AUROC of P, precision and recall, all events and confirmed ones, over [t_min, t_max] on the
    label clock."""
    ev = np.asarray(events, float) / FPS - lag
    keep = (ev >= t_min) & (ev <= t_max)
    evk = [e for e, k in zip(events, keep) if k]
    lab = ev[keep]
    kk = np.asarray([k for k in kicks if t_min <= k <= t_max], float)
    is_k = D.classes(lab, kk)
    conf = np.array([e not in dec or dec[e][1] for e in evk], bool)
    decided = np.array([e in dec for e in evk], bool)
    p = np.array([dec[e][0] / 256.0 if e in dec else np.nan for e in evk])
    pk, pb = p[decided & is_k], p[decided & ~is_k]
    return {
        "events": int(len(evk)), "K": int(is_k.sum()), "B": int((~is_k).sum()), "decided": int(decided.sum()),
        "confirmed_share": round(float(conf[decided].mean()), 3) if decided.any() else None,
        "K_confirmed": round(float(conf[decided & is_k].mean()), 3) if (decided & is_k).any() else None,
        "B_rejected": round(float(1 - conf[decided & ~is_k].mean()), 3) if (decided & ~is_k).any() else None,
        "auroc": round(D.two_sample_auroc(pk, pb), 3) if len(pk) and len(pb) else None,
        "auroc_spread": round(D.auroc_spread(len(pk), len(pb)), 3) if len(pk) and len(pb) else None,
        "precision_all": round(float(is_k.mean()), 3) if len(is_k) else None,
        "precision_confirmed": round(float(is_k[conf].mean()), 3) if conf.any() else None,
        "recall_all": round(recall(lab, kk), 3),
        "recall_confirmed": round(recall(lab[conf], kk), 3),
        "P_median_K_dB": round(float(np.median(pk)), 2) if len(pk) else None,
        "P_median_B_dB": round(float(np.median(pb)), 2) if len(pb) else None,
    }


# --- the what-if -----------------------------------------------------------------------------------------------------


def table_wraps(run: X.Run, frames: list[int]) -> list[PS.Wrap]:
    """The pattern-sequence table's reference (with S3's) driven by `frames` at the chip's own cycles and lock
    (rhythm_xref.cycle_lock, the lock S3 follows); after every cycle call, what it would predict for the coming
    cycle."""
    rp = PX.Replay()
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for kind, ins, o in run.trace:
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], frames)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None or abs(period / (rp.rep.cycle_s * FPS) - 1.0) > PS.PERIOD_TOL:
            continue
        ph = {h: p for h in HORIZONS if rp.table is not None and (p := rp.table.predict(h)) is not None}
        out.append(PS.Wrap(start=C.report_start(frame, back), period=period / FPS, nb=rp.rep.nb,
                           choice=rp.table.choice if rp.table is not None else 1, p1=rp.rep.p(), ph=ph))
    return out


def stream_t3(run: X.Run, frames: list[int], beat_f: float, kicks: np.ndarray, starts: list[float],
              lag: float) -> dict:
    """T3 (per window) for every predictor and horizon, driven by one event stream."""
    cc = CS.snare_wraps(run, frames, beat_f)      # the reference at the chip's cycles and lock, any event stream
    tb = table_wraps(run, frames)
    out = {}
    t = CS.t3_table(cc, kicks, starts, lag, CC_PREDICTORS) if cc else {}
    out.update({(p, h): v for (p, h), v in t.items()})
    t = PS.t3_table(tb, kicks, starts, lag) if tb else {}
    out.update({(f"table_{p}", h): v for (p, h), v in t.items() if p != "1x"})
    return out


def chip_t3(run: X.Run, ccd: Path, psd: Path, beat_f: float, kicks: np.ndarray, starts: list[float],
            lag: float) -> dict:
    """The chip's own predictions (the dumps), scored the same way: what stream "all" must reproduce."""
    wraps, _ = CS.chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    out = {}
    t = CS.t3_table(wraps, kicks, starts, lag, ("1x", "chosen")) if wraps else {}
    out.update(t)
    tw = PS.wraps_from_dump(PX.read_dump(psd))
    t = PS.t3_table(tw, kicks, starts, lag) if tw else {}
    out.update({(f"table_{p}", h): v for (p, h), v in t.items() if p != "1x"})
    return out


def mean(v) -> float | None:
    a = np.asarray(v, float)
    return round(float(np.nanmean(a)), 3) if np.isfinite(a).any() else None


def reproduces(chip: dict, stream_all: dict) -> bool:
    """Stream "all" gives the chip's own 1x T3 (S3's counts, whose reference L3 holds exact), window by window (nan
    where nan)."""
    keys = [k for k in chip if k in stream_all and k[0] == "1x"]
    return bool(keys) and all(np.allclose(np.asarray(chip[k], float), np.asarray(stream_all[k], float),
                                          rtol=0, atol=1e-9, equal_nan=True) for k in keys)


def gap(chip: dict, stream_all: dict, prefix: str) -> float | None:
    """The largest per-window T3 difference between the chip's predictor and stream "all"'s: reported, not
    required. The cycle choice's chip and reference may take a decision differently within float precision
    (cycle_choice_xref's adopted decisions), and the table's reference is exact only while its Q8 counts are
    (pattern_sequence_xref's inexact cycles)."""
    keys = [k for k in chip if k in stream_all and k[0].startswith(prefix)]
    d = [np.nanmax(np.abs(np.asarray(chip[k], float) - np.asarray(stream_all[k], float)))
         for k in keys if np.isfinite(np.asarray(chip[k], float)).any()]
    return round(float(max(d)), 4) if d else None


# --- one track -------------------------------------------------------------------------------------------------------


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, pcm, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    end = float(len(run.f_rows)) / FPS
    events = kick_event_frames(run)
    dec = decisions(files["sig"])
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    ev_s = np.asarray(events, float) / FPS
    chk = HL.known(ev_s[ev_s >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    lag = chk.lag_s
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = PS.window_starts(end - lag)
    streams = streams_for(events, dec, labels.kicks, lag)
    t3 = {s: stream_t3(run, fr, beat_f, kicks, starts, lag) for s, fr in streams.items()}
    chip = chip_t3(run, ccd, psd, beat_f, kicks, starts, lag)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    snare_frames = [int(round((s + lag) * FPS)) for s in labels.snares]
    t3s = {}
    if len(snares) >= 8:
        sw = CS.snare_wraps(run, snare_frames, beat_f)
        t3s = CS.t3_table(sw, snares, starts, lag, ("1x", "chosen")) if sw else {}
    for p in list(files.values()) + [ccd, psd, pcm]:
        Path(p).unlink(missing_ok=True)
    return {
        "track": stem, **chk.as_dict(),
        "events": event_table(events, dec, labels.kicks, lag, WARMUP_S, end - lag),
        "streams": {s: len(fr) for s, fr in streams.items()},
        "T3": {s: {f"{p}_h{h}": mean(v) for (p, h), v in t.items()} for s, t in t3.items()},
        "T3_chip": {f"{p}_h{h}": mean(v) for (p, h), v in chip.items()},
        "reproduces_chip": reproduces(chip, t3["all"]), "chosen_gap": gap(chip, t3["all"], "chosen"),
        "table_gap": gap(chip, t3["all"], "table"),
        "T3s": {f"{p}_h{h}": mean(v) for (p, h), v in t3s.items()},
    }


def synthetic_row(name: str, exe: str, fps: float, tmpd: Path) -> dict:
    """A synthetic scenario scored the same way against its truth."""
    import synth as S
    from run_tracker_eval import WARMUP_S
    pcm, truth = S.scenario(name)
    d = tmpd / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "in.pcm"
    pcm.tofile(p)
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, p, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    events = kick_event_frames(run)
    dec = decisions(files["sig"])
    kicks = np.asarray(truth.kicks, float)
    ev_s = np.asarray(events, float) / FPS
    lag = float(np.median([ev_s[np.argmin(np.abs(ev_s - k))] - k for k in kicks])) if len(ev_s) else 0.0
    end = float(len(run.f_rows)) / FPS
    starts = PS.window_starts(end - lag)
    k = kicks[kicks >= WARMUP_S]
    streams = streams_for(events, dec, truth.kicks, lag)
    t3 = {s: stream_t3(run, fr, truth.beat_s * FPS, k, starts, lag) for s, fr in streams.items()}
    chip = chip_t3(run, ccd, psd, truth.beat_s * FPS, k, starts, lag)
    return {"track": f"synthetic {name}", "events": event_table(events, dec, truth.kicks, lag, WARMUP_S, end - lag),
            "T3": {s: {f"{p}_h{h}": mean(v) for (p, h), v in t.items()} for s, t in t3.items()},
            "reproduces_chip": reproduces(chip, t3["all"]), "chosen_gap": gap(chip, t3["all"], "chosen"),
            "table_gap": gap(chip, t3["all"], "table")}


# --- the report ------------------------------------------------------------------------------------------------------


def bar_check(rows: list[dict], predictor: str = "chosen", h: int = 1) -> dict:
    """Confirmed against all for one predictor: the mean up, no track down by more than BAR_DROP."""
    diffs = {}
    for r in rows:
        a, b = r["T3"]["confirmed"].get(f"{predictor}_h{h}"), r["T3"]["all"].get(f"{predictor}_h{h}")
        if a is not None and b is not None:
            diffs[r["track"]] = round(a - b, 3)
    down = {k: v for k, v in diffs.items() if v < -BAR_DROP}
    m = round(float(np.mean(list(diffs.values()))), 3) if diffs else None
    return {"mean_diff": m, "per_track": diffs, "down_more_than_bar": down,
            "met": bool(diffs) and m is not None and m > 0 and not down}


def auroc_check(rows: list[dict]) -> dict:
    judged = [r for r in rows if r["events"]["auroc"] is not None and min(r["events"]["K"], r["events"]["B"]) >= MIN_CLASS]
    above = [r["track"] for r in judged if r["events"]["auroc"] > 0.5]
    return {"judged": len(judged), "above": len(above), "met": len(above) * 2 > len(judged), "tracks_above": above}


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def report(rows: list[dict]) -> str:
    L = ["EVENTS (K: a human kick within +-50 ms at the known lag; B: none)",
         "| track | K | B | AUROC (spread) | K conf | B rej | P med K / B dB | prec all -> conf | rec all -> conf |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {e['K']} | {e['B']} | {f3(e['auroc'])} ({f3(e['auroc_spread'])}) | "
                 f"{f3(e['K_confirmed'])} | {f3(e['B_rejected'])} | {e['P_median_K_dB']} / {e['P_median_B_dB']} | "
                 f"{f3(e['precision_all'])} -> {f3(e['precision_confirmed'])} | "
                 f"{f3(e['recall_all'])} -> {f3(e['recall_confirmed'])} |")
    L += ["", "T3 (h = 1): all / confirmed / human, per predictor; reproduces the chip",
          "| track | 1x | chosen | bar | table | reproduces |", "|---|---|---|---|---|---|"]
    for r in rows:
        cell = lambda p: " / ".join(f3(r["T3"][s].get(f"{p}_h1")) for s in STREAMS)  # noqa: E731
        L.append(f"| {r['track']} | {cell('1x')} | {cell('chosen')} | {cell('bar')} | {cell('table_chosen')} | "
                 f"{r['reproduces_chip']} |")
    means = {(s, p): mean([r["T3"][s].get(f"{p}_h1") for r in rows if r["T3"][s].get(f"{p}_h1") is not None])
             for s in STREAMS for p in ("1x", "chosen", "bar", "table_chosen")}
    L.append("| **mean** | " + " | ".join(" / ".join(f3(means[(s, p)]) for s in STREAMS)
                                        for p in ("1x", "chosen", "bar", "table_chosen")) + " | |")
    L += ["", "T3s (h = 1, the human snares at the chip's cycles; unchanged by kick evidence): 1x / chosen"]
    L += [f"- {r['track']}: {f3(r['T3s'].get('1x_h1'))} / {f3(r['T3s'].get('chosen_h1'))}" for r in rows]
    a = auroc_check(rows)
    L += ["", f"AUROC: above 0.5 on {a['above']} of {a['judged']} tracks with at least {MIN_CLASS} of each class; "
          f"met: {a['met']}"]
    for p in ("chosen", "1x", "table_chosen"):
        for h in HORIZONS:
            b = bar_check(rows, p, h)
            L.append(f"BAR ({p}, h = {h}): confirmed - all mean {b['mean_diff']}; down by more than {BAR_DROP}: "
                     f"{b['down_more_than_bar'] or 'none'}; met: {b['met']}")
    L.append(f"reproduces the chip's 1x on {sum(r['reproduces_chip'] for r in rows)} of {len(rows)} tracks; largest "
             f"window gap, chosen {max((r['chosen_gap'] or 0) for r in rows) if rows else None}, "
             f"table {max((r['table_gap'] or 0) for r in rows) if rows else None}")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", default="A1,A12h,A12p")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    rows, synth_rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in [n for n in a.synthetic.split(",") if n]:
            synth_rows.append(synthetic_row(name, a.harness, a.fps, Path(tmp)))
            print(json.dumps(synth_rows[-1]), flush=True)
        for stem in reviewed():
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp)))
            r = rows[-1]
            print(f"{stem}: events {r['events']} T3 {r['T3']} reproduces {r['reproduces_chip']}", flush=True)
    text = "\n".join([report(rows), ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print()
    print(text)
    print()
    print("SYNTHETIC (events; T3 at h = 1 per stream)")
    for r in synth_rows:
        print(f"- {r['track']}: {r['events']}; " + ", ".join(
            f"{s} " + " / ".join(f3(r["T3"][s].get(f"{p}_h1")) for p in ("1x", "chosen")) for s in STREAMS)
              + f"; reproduces {r['reproduces_chip']}")
    if a.json:
        a.json.write_text(json.dumps({"synthetic": synth_rows, "tracks": rows, "auroc": auroc_check(rows),
                                      "bars": {f"{p}_h{h}": bar_check(rows, p, h)
                                               for p in ("chosen", "1x", "table_chosen") for h in HORIZONS}},
                                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
