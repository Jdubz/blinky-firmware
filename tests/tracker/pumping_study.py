#!/usr/bin/env python3
"""The pumping score's deciding measurement, offline (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.19, L5). Reported only:
nothing here changes the chip.

M3 (plan 4.15) met its rule on the pad band (K events dip more than B on 11 of 14 tracks), so 4.19 would be built. Its
own deciding measurement comes first: does ranking the chip's kick events by the pad band's dip after them (`duck`,
M3's reference function ducking_study.dip, frozen) lift kick-event precision on reggaeton, dnb-liquid and amapiano
(the moving-bass tracks it is for) and across the reviews; and what does using it as evidence do to T3?

Per review, one harness run at the device level (pattern bias 0.3, the default) with the signals trace and the frame
dump (pre-compressor band levels r0..r10).

Events: the chip's kick events (its RhythmSignals' kick-event count steps), placed on the label clock at the kick
events' known lag (harness_lag.KICK_EVENT_S; the search is the cross-check). K: a human kick within +-50 ms; B: none
(ducking_study.classes). duck: ducking_study.dip in the pad band, anchored on the label clock as M3 anchored it; nan
(unscored) when the next event follows within about 130 ms.

The ranking (the first question): within-track AUROC of duck, K against B; precision of the events dipping more than 0,
1 and 3 dB against all events; the share kept.

Using it as evidence (the second): a label-free, causal rule, set before any review was measured, on the synthetic
A12p (a kick-keyed duck) and A12 and A1 (none):
  decided   an event's duck is known once its window has ended (the next event or 300 ms after its onset) and the
            frame holding the window's last centre has ended (decision_frame)
  in force  pumping is in force while at least SHARE (half) of the last WINDOW (32) decided, scored events dipped
            more than THETA_DB (1 dB: M3's "dipping" criterion); fewer than 32 decided: not in force. Set on the
            synthetic scenarios only: on A12 (no sidechain) a third of the events dip more than 1 dB from the bass
            line's own dynamics and the frame analysis's beating, on A12p (a 6 dB kick-keyed duck) half; a third over
            16 events (the first choice) dropped 38% of A12's events, half over 32 drops 14% and keeps A12p's
            separation (L2). The gate separates the two only partly; that is a limit of the rule, reported
  rejected  an event decided not to dip (duck <= 1 dB) while pumping is in force (from the events decided before it);
            an unscored event is never rejected
  stream    at each cycle call, the chip's events except those already rejected: an event not yet decided counts
            (causal_stream; S3 learns at cycle ends and can't wait for a dip that comes later)
Streams through the memories (snare_memory_study's loops: S3's 1x, the pattern-sequence table, the cycle choice and the
bar oracle at the chip's cycles and lock):
  all              every kick event (kick_provider: today's evidence, the chip's own predictions)
  ducked           the causal stream
  ducked_decided   the rejections applied with every event's final decision, as if S3 waited 300 ms for each dip: not
                   causal at h = 1 (a cycle would be learned 300 ms late); its honest comparison is at h = 2
  human            the human kicks: the ceiling
T3 at h = 1, 2, 4; the fold's own T3 (the tracker's pattern at its cycles) beside S3's 1x, as 4.19's L5 asks.

The rule (plan 4.19 L5, as written; proposed): the AUROC's sign right (above 0.5) on most tracks that pump (a track
pumps when its K events' median duck is at least 1 dB, with at least 10 scored events of each class), and T3 from S3's
bins up on the moving-bass tracks (1x, h = 1, ducked against all, on each of the three). Both: build on the chip
(reported only). Beside it, the plan's usual evidence bar (chosen, h = 1: mean up and no track down by more than 0.02).

    python tests/tracker/pumping_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import ducking_study as D  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import rhythm_xref as X  # noqa: E402
import snare_memory_study as M  # noqa: E402
import verdict as V  # noqa: E402

FPS = 62.5
BAND = "pad"
THETA_DB = 1.0
WINDOW = 32
SHARE = (1, 2)
UNSCORED_KEPT = True
PUMP_DB = 1.0
MIN_CLASS = 10
BAR_DROP = 0.02
MOVING_BASS = ("reggaeton-fuego-lento", "dnb-liquid-jungle", "amapiano-vibez")
STREAMS = ("all", "ducked", "ducked_decided", "human")
FORMS = M.FORMS
HORIZONS = C.HORIZONS


# --- the measure -------------------------------------------------------------------------------------------------------


def precision_above(ducks, is_k, thr: float) -> tuple[float | None, int]:
    """Precision (share K) of the scored events whose duck exceeds thr, and how many there are."""
    d = np.asarray(ducks, float)
    k = np.asarray(is_k, bool)
    m = np.isfinite(d) & (d > thr)
    return (float(k[m].mean()) if m.any() else None), int(m.sum())


def decision_frame(onset: float, next_onset: float, lag: float) -> int:
    """The frame by which an event's duck is known (harness clock): its window ends at the next event or 300 ms after
    the onset (label clock), and the frame holding the window's last centre ends half a frame later."""
    end = min(onset + D.AFTER_S[1], next_onset)
    return int(math.ceil((end + lag + D.FRAME_S / 2) * FPS - 1e-9))


def in_force(ducks_decided) -> bool:
    """Pumping in force: at least SHARE of the last WINDOW decided, scored events dipped more than THETA_DB."""
    d = [x for x in ducks_decided if np.isfinite(x)]
    if len(d) < WINDOW:
        return False
    n = sum(x > THETA_DB for x in d[-WINDOW:])
    return n * SHARE[1] >= WINDOW * SHARE[0]


def rejections(ducks, dec) -> list[bool]:
    """Per event (in event order): rejected or not, each from the events decided before it (decision order)."""
    order = sorted(range(len(ducks)), key=lambda i: (dec[i], i))
    out = [False] * len(ducks)
    history: list[float] = []
    for i in order:
        d = ducks[i]
        if not np.isfinite(d):
            out[i] = not UNSCORED_KEPT
        elif d > THETA_DB:
            out[i] = False
        else:
            out[i] = in_force(history)
        history.append(d)
    return out


def causal_stream(events: list[int], dec: list[int], reject: list[bool]):
    """At each frame, the events so far except those already decided and rejected."""
    def provider(frame: int) -> list[int]:
        return [e for e, d, r in zip(events, dec, reject) if e <= frame and (d > frame or not r)]
    return provider


def kick_event_frames(run: X.Run) -> list[int]:
    """The chip's kick events: the frames where its traced kick-event count steps."""
    out, prev = [], 0
    for _, ins, o in run.f_rows:
        if o[X.O_KICKS] > prev:
            out.append(int(ins[0]))
        prev = o[X.O_KICKS]
    return out


def ducks_of(frames: np.ndarray, ev_frames: list[int], lag: float) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(onsets on the label clock, duck per event, decision frame per event); events in time order."""
    on = np.asarray(ev_frames, float) / FPS - lag
    if np.any(np.diff(on) < 0):
        raise ValueError("events must be in time order")
    d = D.dips(frames["t"].astype(float), D.band_level_db(frames, BAND), on)
    nxt = np.append(on[1:], math.inf)
    return on, d, [decision_frame(o, n, lag) for o, n in zip(on, nxt)]


def recall(events_label: np.ndarray, kicks: np.ndarray) -> float | None:
    if not len(kicks):
        return None
    return float(np.mean(D.classes(np.asarray(kicks, float), np.asarray(events_label, float))))


def event_table(frames: np.ndarray, ev_frames: list[int], kicks_label, lag: float, t_min: float, t_max: float) -> dict:
    """The ranking and the rule's effect on the events in [t_min, t_max] (label clock)."""
    on, d, dec = ducks_of(frames, ev_frames, lag)
    rej = np.asarray(rejections(list(d), dec), bool)
    kicks = np.asarray(kicks_label, float)
    w = (on >= t_min) & (on <= t_max)
    kw = kicks[(kicks >= t_min) & (kicks <= t_max)]
    is_k = D.classes(on, kicks)
    sc = w & np.isfinite(d)
    dk, db = d[sc & is_k], d[sc & ~is_k]
    kept = w & ~rej
    out = {"events": int(w.sum()), "K": int((w & is_k).sum()), "B": int((w & ~is_k).sum()),
           "K_scored": int(len(dk)), "B_scored": int(len(db)),
           "auroc": round(D.two_sample_auroc(dk, db), 3) if len(dk) and len(db) else None,
           "spread": round(D.auroc_spread(len(dk), len(db)), 3) if len(dk) and len(db) else None,
           "K_median_dB": round(float(np.median(dk)), 2) if len(dk) else None,
           "B_median_dB": round(float(np.median(db)), 2) if len(db) else None,
           "pumps": bool(len(dk) and float(np.median(dk)) >= PUMP_DB),
           "precision_all": round(float(is_k[w].mean()), 3) if w.any() else None,
           "precision_kept": round(float(is_k[kept].mean()), 3) if kept.any() else None,
           "recall_all": recall(on[w], kw), "recall_kept": recall(on[kept], kw),
           "kept_share": round(float(kept.sum() / w.sum()), 3) if w.any() else None,
           "K_kept": int((kept & is_k).sum()), "B_kept": int((kept & ~is_k).sum())}
    for thr in (0.0, 1.0, 3.0):
        p, n = precision_above(d[w], is_k[w], thr)
        out[f"precision_above_{thr:g}dB"] = round(p, 3) if p is not None else None
        out[f"share_above_{thr:g}dB"] = round(n / max(1, int(w.sum())), 3)
    for k in ("recall_all", "recall_kept"):
        out[k] = round(out[k], 3) if out[k] is not None else None
    return out


# --- one review -----------------------------------------------------------------------------------------------------------


def fold_t3(run: X.Run, kicks: np.ndarray, starts: list[float], lag: float) -> float | None:
    """The tracker's own pattern (the fold) at its cycles, T3 at h = 1, as every study scores it."""
    pred, span = C.horizon_predictions(C.cycle_predictions(C.tracker_cycles(run.files["sig"])), 1)
    t, _ = C.t3_windows(pred - lag, (span[0] - lag, span[1] - lag), kicks, starts)
    return PS.mean(t)


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    C.TRACK.set(stem)   # offset_check names the track in its messages
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    files = X.harness(exe, pcm, tmpd / stem, ["--onset-pattern-bias=0.3"], fps=fps)
    run = X.load(files)
    end = float(len(run.f_rows)) / FPS
    ev = kick_event_frames(run)
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    ev_s = np.asarray(ev, float) / FPS
    chk = HL.known(ev_s[ev_s >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    lag = chk.lag_s
    table = event_table(run.frames, ev, labels.kicks, lag, WARMUP_S, end - lag)
    _, d, dec = ducks_of(run.frames, ev, lag)
    rej = rejections(list(d), dec)
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = PS.window_starts(end - lag)
    provs = {"all": M.kick_provider(run), "ducked": causal_stream(ev, dec, rej),
             "ducked_decided": M.constant([e for e, r in zip(ev, rej) if not r]),
             "human": M.constant([int(round((k + lag) * FPS)) for k in labels.kicks])}
    t3 = M.shared_means({**{s: M.t3s_windows(run, p, kicks, starts, lag, beat_f) for s, p in provs.items()},
                         "baseline": C.baseline_t3(C.trace_cycles(run.trace), kicks, starts, lag, g, end - lag)})
    out = {"track": stem, **chk.as_dict(), "events": table, "T3": t3, "fold_T3_h1": fold_t3(run, kicks, starts, lag),
           "in_force_share": round(float(np.mean([in_force([x for x, dd in zip(d, dec) if dd <= f])
                                                   for f in dec[::8]])), 3) if dec else None}
    for p in list(files.values()) + [pcm]:
        Path(p).unlink(missing_ok=True)
    return out


# --- the decision and the report ------------------------------------------------------------------------------------------


def decide(rows: list[dict]) -> dict:
    """Plan 4.19's L5 rule (proposed): the AUROC's sign right on most pumping tracks, and S3's 1x T3 (h = 1) up with
    the ducked stream on each moving-bass track."""
    judged = [r for r in rows if r["events"]["pumps"] and r["events"]["K_scored"] >= MIN_CLASS
              and r["events"]["B_scored"] >= MIN_CLASS and r["events"]["auroc"] is not None]
    right = [r["track"] for r in judged if r["events"]["auroc"] > 0.5]
    mb = {r["track"]: (r["T3"]["all"].get("1x_h1"), r["T3"]["ducked"].get("1x_h1")) for r in rows
          if r["track"] in MOVING_BASS}
    up = [t for t, (a, b) in mb.items() if a is not None and b is not None and b > a]
    auroc_met = bool(judged) and 2 * len(right) > len(judged)
    t3_met = len(up) == len(MOVING_BASS) and len(mb) == len(MOVING_BASS)
    return {"pumping_judged": len(judged), "sign_right": len(right), "sign_right_tracks": right, "auroc_met": auroc_met,
            "moving_bass": mb, "moving_bass_up": len(up), "t3_met": t3_met, "build": auroc_met and t3_met}


def bar_check(rows: list[dict], stream: str, form: str = "chosen", h: int = 1) -> dict:
    """The plan's usual evidence bar: `stream` against all, mean up and no track down by more than BAR_DROP."""
    diffs = {}
    for r in rows:
        a, b = r["T3"]["all"].get(f"{form}_h{h}"), r["T3"][stream].get(f"{form}_h{h}")
        if a is not None and b is not None:
            diffs[r["track"]] = round(b - a, 3)
    down = {t: v for t, v in diffs.items() if v < -BAR_DROP}
    m = round(float(np.mean(list(diffs.values()))), 3) if diffs else None
    return {"mean_diff": m, "down": down, "met": m is not None and m > 0 and not down,
            "verdict": V.summarize(diffs, V.kick_noise(form))}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def report(rows: list[dict]) -> str:
    L = ["## The pumping score's deciding measurement (plan 4.19 L5), offline", "",
         f"{len(rows)} complete reviews. The chip's kick events; duck = M3's pad-band dip; K: a human kick within +-50 ms.",
         "", "### Ranking by duck: AUROC and precision", "",
         "| track | K / B scored | AUROC (spread) | K / B median dB | pumps | precision all | > 0 dB | > 1 dB | > 3 dB "
         "| kept share | precision kept | recall all -> kept |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {e['K_scored']} / {e['B_scored']} | {f3(e['auroc'])} ({f3(e['spread'])}) | "
                 f"{e['K_median_dB']} / {e['B_median_dB']} | {'yes' if e['pumps'] else 'no'} | {f3(e['precision_all'])} | "
                 f"{f3(e['precision_above_0dB'])} ({f3(e['share_above_0dB'])}) | {f3(e['precision_above_1dB'])} "
                 f"({f3(e['share_above_1dB'])}) | {f3(e['precision_above_3dB'])} ({f3(e['share_above_3dB'])}) | "
                 f"{f3(e['kept_share'])} | {f3(e['precision_kept'])} | {f3(e['recall_all'])} -> {f3(e['recall_kept'])} |")
    for h in HORIZONS:
        L += ["", f"### T3 at h = {h}: {' / '.join(STREAMS)}", "", "| track | " + " | ".join(FORMS) + " | fold (h = 1) |",
              "|---|" + "---|" * (len(FORMS) + 1)]
        for r in rows:
            L.append(f"| {r['track']} | " + " | ".join(" / ".join(f3(r["T3"][s].get(f"{f}_h{h}")) for s in STREAMS)
                                                     for f in FORMS) + f" | {f3(r['fold_T3_h1'])} |")
        L.append("| **mean** | " + " | ".join(" / ".join(f3(M.mean_of(rows, lambda r: r["T3"][s].get(f"{f}_h{h}")))
                                                         for s in STREAMS) for f in FORMS)
                 + f" | {f3(M.mean_of(rows, lambda r: r['fold_T3_h1']))} |")
    d = decide(rows)
    L += ["", "### The rule (plan 4.19 L5)", "",
          f"- AUROC above 0.5 on {d['sign_right']} of {d['pumping_judged']} pumping tracks ({', '.join(d['sign_right_tracks'])}): "
          f"{'met' if d['auroc_met'] else 'missed'}",
          "- S3's 1x T3 (h = 1), all -> ducked, on the moving-bass tracks: " + "; ".join(
              f"{t} {f3(a)} -> {f3(b)}" for t, (a, b) in d["moving_bass"].items())
          + f": up on {d['moving_bass_up']} of {len(MOVING_BASS)}, {'met' if d['t3_met'] else 'missed'}",
          f"- **build on the chip: {'yes' if d['build'] else 'no'}**", ""]
    for s, h in (("ducked", 1), ("ducked", 2), ("ducked_decided", 2)):
        for form in ("chosen", "1x"):
            b = bar_check(rows, s, form, h)
            L.append(f"- {s} against all, {form}, h = {h}: {V.line(b['verdict'])}")
    bm = lambda k: [r["T3"]["baseline"].get(k) for r in rows if (r["T3"].get("baseline") or {}).get(k) is not None]  # noqa: E731
    L.append(f"- BASELINE (h = 1): an accent on every beat of the chip's cycles (label-free) "
             f"{f3(float(np.mean(bm('beat_h1'))) if bm('beat_h1') else None)}; every human-grid beat (context) "
             f"{f3(float(np.mean(bm('grid_h1'))) if bm('grid_h1') else None)}")
    for s in ("all", "ducked"):
        d = {r["track"]: round(r["T3"][s]["chosen_h1"] - r["T3"]["baseline"]["beat_h1"], 3) for r in rows
             if r["T3"][s].get("chosen_h1") is not None and (r["T3"].get("baseline") or {}).get("beat_h1") is not None}
        L.append(f"- {s} chosen - beat baseline: {V.line(V.summarize(d, V.kick_noise('chosen')))}")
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
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    with tempfile.TemporaryDirectory() as tmp:
        job = functools.partial(study_track, exe=a.harness, fps=a.fps, ffmpeg=ffmpeg, tmpd=Path(tmp))
        rows = list(map_tracks(job, reviewed()))
    text = "\n".join([report(rows), ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows, "decision": decide(rows)},
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
