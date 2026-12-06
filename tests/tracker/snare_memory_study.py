#!/usr/bin/env python3
"""Snares in the pattern (coupled-rhythm plan section 7 item 6; SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.7 and
D.8's L5): the chip's snare score as snare evidence for the section memories, scored by T3s on the owner's complete
reviews. Reported only: nothing here changes the chip.

Per review, one harness run at the device level (pattern bias 0.3, the default) with the signals trace and both snare
dumps. The evidence streams:

  human   the human snares at the chip's own cycles and lock: the perfect-evidence ceiling, exactly as the plan's
          section 9 measured it (pattern_sequence_study / cycle_choice_study's snare_wraps)
  s3      the chip's snare events (p >= tau) from the ESP32-S3's configuration (--snare-full-dump, standalone)
  nrf     the same from the nRF52840's configuration (--snare-dump, RhythmSignals' instance on the host)
  high    the snare evidence the chip had before stage D: RhythmSignals' high-band events (getHighFlux, the fitted
          delta; plan 9 "The high band"), from the signals trace, decided at their own frame, placed at the kick events'
          known lag (the same picker on another flux)

The chip's events are causal: an event counts for a cycle only if it was decided (2 frames after its candidate) by the
frame the cycle is scored at (causal_events). The memories are the references L3 shows equal the chip's code, run
over the chip's own cycles and lock:

  1x       S3's counts (pattern_sequence_xref.Replay)
  table    the pattern-sequence table over S3's cycles (plan 4.18 (b))
  chosen   the cycle choice's pick (cycle_choice_xref.Replay, plan 4.24: realised F, hysteresis)
  bar      the predictor nearest 4 human beats (an oracle, the cycle choice study's)

T3s: the plan's T3 against the human snares (section 6), at horizons 1, 2 and 4, through the studies' own t3_table.
The human evidence is placed at the kick events' known lag (as the plan's numbers were), the chip's events at the
onsets' known lag (harness_lag.ONSET_S: they are picker onsets).

Also per review: the chip's snare events against the human snares (F at +-50 ms, the reviewed window after warm-up:
D.8's L5 first part), and the role verdict (D.1): the share of the chip's events that fall where the chosen memory
predicted a snare for that cycle (+-50 ms), and the precision against the human snares of the events in and out of
pattern. Every number is reported per track, misses included; none is a pass mark (owner, 2026-12-03).

    python tests/tracker/snare_memory_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import cycle_choice_study as CS  # noqa: E402
import cycle_choice_xref as CX  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import rhythm_xref as X  # noqa: E402
import snare_xref as SX  # noqa: E402

FPS = 62.5
DECISION_FRAMES = 2       # the snare score decides 2 frames after the candidate (D.3)
TOL = 0.05
HORIZONS = C.HORIZONS
FORMS = ("1x", "table", "chosen", "bar")
EVIDENCE = ("human", "high", "s3", "nrf")
# The bar (proposed, as the plan's 4.24: the owner may change it): the chip's snare events against the evidence the chip
# had before (high), on the form carried (chosen): the mean T3s up, and no track down by more than BAR_DROP.
BAR_FORM = "chosen"
BAR_DROP = 0.02

Provider = Callable[[int], list]


# --- evidence ------------------------------------------------------------------------------------------------------


def chip_events(dump: np.ndarray) -> list[tuple[int, int]]:
    """(candidate frame, decision frame) of every event in a snare dump."""
    if not len(dump):
        return []
    ev = dump[dump["event"] > 0]
    return [(int(n), int(n) + DECISION_FRAMES) for n in ev["frame"]]


def causal_events(events: list[tuple[int, int]], frame: int) -> list[int]:
    """The events the chip knows at `frame`: decided by then (their candidate frames)."""
    return [n for n, dec in events if dec <= frame]


def provider_of(events: list[tuple[int, int]]) -> Provider:
    return lambda frame: causal_events(events, frame)


def constant(frames: list[int]) -> Provider:
    return lambda frame: frames


# --- the memories over the chip's cycles (the studies' loops with an evidence provider) -----------------------------


def table_wraps(run: X.Run, events: Provider) -> list[PS.Wrap]:
    """pattern_sequence_study.snare_wraps, the evidence at each cycle call from `events` (its loop, its lock)."""
    rp = PX.Replay()
    prev, out = None, []
    for kind, ins, o in run.trace:
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame))
        prev = (frame, back, period, o[X.O_L])
        if rp.rep is None or abs(period / (rp.rep.cycle_s * FPS) - 1.0) > PS.PERIOD_TOL:
            continue
        ph = {}
        for h in HORIZONS:
            p = rp.table.predict(h) if rp.table is not None else None
            if p is not None:
                ph[h] = p
        out.append(PS.Wrap(start=C.report_start(frame, back), period=period / FPS, nb=rp.rep.nb,
                           choice=rp.table.choice if rp.table is not None else 1, p1=rp.rep.p(), ph=ph))
    return out


def choice_wraps(run: X.Run, events: Provider, beat_f: float) -> list[CS.Wrap]:
    """cycle_choice_study.snare_wraps, the evidence at each cycle call from `events` (its loop, its lock rule)."""
    rp = CX.Replay()
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for kind, ins, o in run.trace:
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), (prev[0], prev[1]), (frame, back))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None:
            continue
        cands = [(c.n, c.ptr, c.a, c.b) if c is not None else None for c in rp.cc.cands]
        w = CS.make_wrap(frame, period, rp.rep.nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), cands,
                         rp.cc.chosen, beat_f, back=back)
        if w is not None:
            out.append(w)
    return out


def t3s(run: X.Run, events: Provider, snares: np.ndarray, starts: list[float], lag: float, beat_f: float) -> dict:
    """T3s per form and horizon (window means), through the studies' own t3_table."""
    tw = PS.t3_table(table_wraps(run, events), snares, starts, lag)
    cw = CS.t3_table(choice_wraps(run, events, beat_f), snares, starts, lag, ("1x", "bar", "chosen"))
    src = {"1x": (tw, "1x"), "table": (tw, "table"), "chosen": (cw, "chosen"), "bar": (cw, "bar")}
    return {f"{f}_h{h}": PS.mean(t.get((k, h), [])) if t else None for f, (t, k) in src.items() for h in HORIZONS}


# --- the role verdict (D.1) -------------------------------------------------------------------------------------------


def in_pattern(event_t: np.ndarray, predicted_t: np.ndarray, tol: float = TOL) -> np.ndarray:
    """For each event: is a predicted snare within +-tol (the memory's prediction made before the event's cycle)?"""
    p = np.sort(np.asarray(predicted_t, float))
    e = np.asarray(event_t, float)
    if not len(p):
        return np.zeros(len(e), bool)
    i = np.searchsorted(p, e)
    d = np.full(len(e), np.inf)
    for j in (i - 1, i):
        ok = (j >= 0) & (j < len(p))
        d[ok] = np.minimum(d[ok], np.abs(p[j[ok]] - e[ok]))
    return d <= tol


def role(events_t: np.ndarray, wraps: list[CS.Wrap], snares: np.ndarray, lag: float) -> dict:
    """The chosen memory's h = 1 predictions against the chip's events (audio clock): the share in pattern, and each
    group's precision against the human snares (label clock = audio - lag)."""
    if not len(events_t) or not wraps:
        return {"events": int(len(events_t)), "in_share": None, "prec_in": None, "prec_out": None}
    pred, _ = CS.predicted_times(wraps, "chosen", 1)
    inp = in_pattern(events_t, pred)
    hit = in_pattern(events_t - lag, snares)
    pr = lambda m: round(float(hit[m].mean()), 3) if m.any() else None  # noqa: E731
    return {"events": int(len(events_t)), "in_share": round(float(inp.mean()), 3), "prec_in": pr(inp),
            "prec_out": pr(~inp)}


# --- one review -------------------------------------------------------------------------------------------------------


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    import snare_stage_a_study as SA
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    hpath = CORPUS / "drums_human" / f"{stem}.drums.json"
    labels = load_drum_labels(hpath, CORPUS / f"{stem}.onsets_consensus.json")
    ranges = json.loads(hpath.read_text())["reviewed_ranges"]
    d = tmpd / stem
    sn, snf = d / "snare.csv", d / "snare_full.csv"
    files = X.harness(exe, pcm, d, ["--onset-pattern-bias=0.3", f"--snare-dump={sn}", f"--snare-full-dump={snf}"],
                      fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    end = float(len(run.f_rows)) / FPS
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    kchk = HL.known(kick_ev[kick_ev >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = PS.window_starts(end - kchk.lag_s)
    out = {"track": stem, "snares": int(len(snares)), "kick_lag": kchk.as_dict(), "T3s": {}, "events": {},
           "role": {}}
    human = [int(round((s + kchk.lag_s) * FPS)) for s in labels.snares]
    if len(snares) >= 8:
        out["T3s"]["human"] = t3s(run, constant(human), snares, starts, kchk.lag_s, beat_f)
    win = SA.window_mask(snares, ranges, WARMUP_S, end)
    high = [int(f) for f in X.frame_numbers(run)[X.fw_event_rows(run, X.O_HIGHS)]]
    if len(snares) >= 8:
        out["T3s"]["high"] = t3s(run, provider_of([(f, f) for f in high]), snares, starts, kchk.lag_s, beat_f)
    out["events"]["high"] = SA.prf(snares[win], np.asarray([f / FPS for f in high], float)[
        SA.window_mask(np.asarray([f / FPS for f in high], float) - kchk.lag_s, ranges, WARMUP_S, end)] - kchk.lag_s)
    for tag, path in (("s3", snf), ("nrf", sn)):
        ev = chip_events(SX.read_dump(path))
        ev_t = np.asarray([n / FPS for n, _ in ev], float)
        chk = HL.known(ev_t[ev_t >= WARMUP_S], snares, end - WARMUP_S, HL.ONSET_S, f"{stem} {tag} snare events")
        lab = ev_t - chk.lag_s
        e_win = lab[SA.window_mask(lab, ranges, WARMUP_S, end)]
        out["events"][tag] = {**SA.prf(snares[win], e_win), "lag": chk.as_dict()}
        if len(snares) >= 8:
            prov = provider_of(ev)
            out["T3s"][tag] = t3s(run, prov, snares, PS.window_starts(end - chk.lag_s), chk.lag_s, beat_f)
            out["role"][tag] = role(ev_t[ev_t >= WARMUP_S], choice_wraps(run, prov, beat_f), snares, chk.lag_s)
    for p in list(files.values()) + [sn, snf, pcm]:
        Path(p).unlink(missing_ok=True)
    return out


# --- report -------------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def mean_of(rows, get) -> float | None:
    v = [get(r) for r in rows]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.mean(v)), 3) if v else None


def bar_check(rows: list[dict], h: int = 1, form: str = BAR_FORM, ev: str = "nrf") -> dict:
    """The proposed bar per horizon: T3s of the chip's snare events (ev) against the high-band events on `form`, per
    track (tracks where both are measured) and on the mean."""
    pairs = []
    for r in rows:
        a, b = (r["T3s"].get("high") or {}).get(f"{form}_h{h}"), (r["T3s"].get(ev) or {}).get(f"{form}_h{h}")
        if a is not None and b is not None:
            pairs.append((r["track"], a, b))
    if not pairs:
        return {"n": 0, "met": False, "mean_high": None, "mean_snare": None, "mean_delta": 0.0, "up": 0, "down": 0,
                "down_tracks": []}
    mh, ms = float(np.mean([a for _, a, _ in pairs])), float(np.mean([b for _, _, b in pairs]))
    down = [t for t, a, b in pairs if b < a - BAR_DROP]
    return {"n": len(pairs), "mean_high": round(mh, 3), "mean_snare": round(ms, 3), "mean_delta": ms - mh,
            "up": sum(b > a for _, a, b in pairs), "down": len(down), "down_tracks": down,
            "met": ms > mh and not down}


def report(rows: list[dict]) -> str:
    L = ["## Snares in the pattern: the chip's snare events as memory evidence (T3s, reported only)", "",
         f"{len(rows)} complete reviews. Evidence: human snares (the ceiling), the ESP32-S3's configuration (s3), the "
         "nRF52840's (nrf); events causal (decided by the cycle's scoring frame).", "",
         "### Snare events against the human snares (F at +-50 ms, reviewed window)", "",
         "| track | snares | high-band events P / R / F | s3 P / R / F | nrf P / R / F |", "|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {r['snares']} | " + " | ".join(
            f"{f3(e[t]['p'])} / {f3(e[t]['r'])} / {f3(e[t]['f'])}" for t in ("high", "s3", "nrf")) + " |")
    L.append("| **mean** | | " + " | ".join(
        f"{f3(mean_of(rows, lambda r: r['events'][t]['p']))} / {f3(mean_of(rows, lambda r: r['events'][t]['r']))} / "
        f"**{f3(mean_of(rows, lambda r: r['events'][t]['f']))}**" for t in ("high", "s3", "nrf")) + " |")
    for h in HORIZONS:
        L += ["", f"### T3s at h = {h}: 1x / table / chosen / bar (oracle)", "",
              "| track | " + " | ".join(EVIDENCE) + " |", "|---|" + "---|" * len(EVIDENCE)]
        for r in rows:
            cells = []
            for ev in EVIDENCE:
                t = r["T3s"].get(ev) or {}
                cells.append(" / ".join(f3(t.get(f"{f}_h{h}")) for f in FORMS))
            L.append(f"| {r['track']} | " + " | ".join(cells) + " |")
        L.append("| **mean** | " + " | ".join(
            " / ".join(f"**{f3(mean_of(rows, lambda r: (r['T3s'].get(ev) or {}).get(f'{f}_h{h}')))}**" for f in FORMS)
            for ev in EVIDENCE) + " |")
    L += ["", f"### The bar (proposed): the chip's snare events against the high-band events, {BAR_FORM}, mean up and no "
          f"track down by more than {BAR_DROP}", ""]
    for h in HORIZONS:
        bc = bar_check(rows, h)
        L.append(f"- h = {h}: mean {f3(bc['mean_high'])} -> {f3(bc['mean_snare'])} ({bc['mean_delta']:+.3f}); up on "
                 f"{bc['up']} of {bc['n']}, down by more than {BAR_DROP} on {bc['down']} ({', '.join(bc['down_tracks']) or 'none'}): "
                 f"**{'met' if bc['met'] else 'missed'}**")
    L += ["", "### Role verdict (D.1): events where the chosen memory predicted a snare (+-50 ms), reported only", "",
          "| track | s3 events / in share / precision in / out | nrf events / in share / precision in / out |",
          "|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | " + " | ".join(
            f"{(r['role'].get(t) or {}).get('events', '-')} / {f3((r['role'].get(t) or {}).get('in_share'))} / "
            f"{f3((r['role'].get(t) or {}).get('prec_in'))} / {f3((r['role'].get(t) or {}).get('prec_out'))}"
            for t in ("s3", "nrf")) + " |")
    return "\n".join(L)


def diagnose(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path, bucket_s: float = 5.0) -> str:
    """One review, per bucket of bucket_s: the chip's snare events and the human snares in it; the cycle choice
    replay's cycles there (on the lock, frozen, re-formed) and its chosen and 1x predictions (bins predicted at h = 1),
    for each evidence. To find why a track's memory never predicts (snare doc 9 D.11)."""
    from blinky_scoring.drum_scoring import load_drum_labels
    from blinky_scoring import adtof_refine as AR
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    sn = d / "snare.csv"
    run = X.load(X.harness(exe, pcm, d, ["--onset-pattern-bias=0.3", f"--snare-dump={sn}"], fps=fps))
    end = float(len(run.f_rows)) / FPS
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    ev = chip_events(SX.read_dump(sn))
    human = [int(round((s + HL.KICK_EVENT_S) * FPS)) for s in labels.snares]
    high = [int(f) for f in X.frame_numbers(run)[X.fw_event_rows(run, X.O_HIGHS)]]
    streams = {"human": constant(human), "high": provider_of([(f, f) for f in high]), "snare": provider_of(ev)}
    L = [f"## Diagnosis: {stem} (beat {g['beat_s']:.3f} s, {len(labels.snares)} human snares, {len(ev)} snare events, "
         f"{len(high)} high-band events, {end:.0f} s)"]
    per = {}
    for tag, prov in streams.items():
        rp = CX.Replay()
        prev, rows = None, []
        first_lock = X.first_lock_tracker()
        for kind, ins, o in run.trace:
            fl = first_lock(kind, ins, o)
            if kind != "C":
                continue
            frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
            if prev is not None:
                rp.cycle(prev[0] - prev[1], prev[2], prev[3], prov(frame), (prev[0], prev[1]), (frame, back))
                e = rp.log[-1]
                rows.append({"t": e["start"] / FPS, "on_lock": e["on_lock"], "frozen": bool(e["frozen"]),
                             "formed": bool(e["formed"]), "hits": int(np.sum(e["hits"])) if e["hits"] is not None else 0,
                             "active": rp.rep is not None, "period_beats": period / beat_f,
                             "p_max": float(rp.rep.p().max()) if rp.rep is not None else float("nan")})
            prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
            if rp.rep is None:
                continue
            cands = [(c.n, c.ptr, c.a, c.b) if c is not None else None for c in rp.cc.cands]
            w = CS.make_wrap(frame, period, rp.rep.nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), cands,
                             rp.cc.chosen, beat_f, back=back)
            if rows:
                rows[-1]["pred_chosen"] = int(w.preds["chosen"][1].sum()) if w is not None else -1
                rows[-1]["pred_1x"] = int(w.preds["1x"][1].sum()) if w is not None else -1
        per[tag] = rows
    ev_t = np.array([n / FPS for n, _ in ev])
    hs = np.asarray(labels.snares, float)
    L.append("")
    L.append("| t (s) | human snares | snare events | " + " | ".join(
        f"{tag}: cycles on / frozen / formed / hits / pmax / pred chosen / pred 1x / beats" for tag in streams) + " |")
    L.append("|---|---|---|" + "---|" * len(streams))
    t0 = 0.0
    while t0 < end:
        cells = []
        for tag in streams:
            r = [x for x in per[tag] if t0 <= x["t"] < t0 + bucket_s]
            if not r:
                cells.append("-")
                continue
            pm = [x["p_max"] for x in r if np.isfinite(x["p_max"])]
            cells.append(f"{sum(x['on_lock'] for x in r)}/{len(r)} / {sum(x['frozen'] for x in r)} / "
                         f"{sum(x['formed'] for x in r)} / {sum(x['hits'] for x in r)} / "
                         f"{(max(pm) if pm else float('nan')):.2f} / {sum(max(0, x.get('pred_chosen', 0)) for x in r)} / "
                         f"{sum(max(0, x.get('pred_1x', 0)) for x in r)} / "
                         f"{np.median([x['period_beats'] for x in r]):.2f}")
        L.append(f"| {t0:.0f} | {int(((hs >= t0) & (hs < t0 + bucket_s)).sum())} | "
                 f"{int(((ev_t >= t0) & (ev_t < t0 + bucket_s)).sum())} | " + " | ".join(cells) + " |")
        t0 += bucket_s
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
    ap.add_argument("--diagnose", help="one review's per-bucket replay state (instead of the study)")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    if a.diagnose:
        with tempfile.TemporaryDirectory() as tmp:
            text = diagnose(a.diagnose, a.harness, a.fps, ffmpeg, Path(tmp))
        print(text)
        if a.json:
            a.json.write_text(json.dumps({"diagnosis": text}))
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(text + "\n")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        sys.stdout.flush()
        job = functools.partial(study_track, exe=a.harness, fps=a.fps, ffmpeg=ffmpeg, tmpd=Path(tmp))
        rows = list(map_tracks(job, reviewed()))
    text = report(rows)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
