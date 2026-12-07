#!/usr/bin/env python3
"""The phase filter's deciding measurement (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.17, L5), on the owner's complete
reviews. A harness-only what-if: the tracker runs once per review with --phase-trace, and the shadow phase
(phase_filter_ref) runs on that trace beside today's. Nothing here changes the chip.

Per review, today and the shadow, on the same run:

  T3     phase 1's T3 (confidence_study.score_track: the pattern the tracker holds at each cycle's start, its peaks
         placed over the cycle, at the onsets' known lag), at h = 1, 2, 4. Today's cycles are the tracker's reports
         (tracker_cycles); the shadow's are its own reports (phase_filter_whatif.shadow_cycles), each with the tracker's
         pattern then. So the two differ by the phase alone.
  T3s    the chip's nRF52840 snare events (--snare-dump) as the snare memory's evidence on the cycle choice's chosen form,
         and the human snares (perfect evidence, at the kick events' known lag as snare_memory_study), each at the run's
         cycles: today's, or the shadow's in their place
         (phase_filter_whatif.shadow_run), at h = 1, 2, 4
  T2     on the frame clock for both phases (phase_filter_whatif.t2_frames), beside phase 1's T2 for today (the rows')
  T1     the diagnostic (the period is the tracker's either way)
  also   pfDiffMs (median and 95th percentile of |.|), the share of frames with V at its bound, restarts per minute,
         and pfSd (-sqrt(V) ms, higher means surer) through the plan's vote bar against the shadow's T1 and T3

The bar (plan 4.17, fixed before any number), at h = 1:
  1. mean T3 up over the reviews;  2. T3 up on more than half of them;  3. no track's T3 down by more than 0.02;
  4. mean T3s (nRF events) not down, and no track's down by more than 0.02.
h = 2 and 4 get the same verdicts, reported. D4's timing tracks (afrobeat, dubstep, techno-dub, techno-machine;
reggaeton beside them) are called out.

The study refuses to report a track whose phase trace doesn't hold the tracker's pattern at each of its cycle calls
(phase_filter_whatif.pattern_check).

    python tests/tracker/phase_filter_study.py --harness build/tracker_harness [--json out.json]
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
import harness_lag as HL  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import phase_filter_ref as R  # noqa: E402
import phase_filter_whatif as W  # noqa: E402
import snare_memory_study as SM  # noqa: E402
import snare_xref as SX  # noqa: E402
import verdict as V  # noqa: E402

FPS = 62.5
VARIANTS = ("today", "shadow")
HORIZONS = C.HORIZONS
BAR_DROP = 0.02
D4_TIMING = ("afrobeat-feelgood-groove", "dubstep-edm-halftime", "techno-dub-groove", "techno-machine-drum")
D4_BESIDE = ("reggaeton-fuego-lento",)      # timing-dominant, outside D4's pool (its grid fits at 0.90)
FLAG_SIGNALS = ["pf_sd"]


def mean_of(wins: list[dict], k: str) -> float | None:
    v = np.array([w.get(k, math.nan) for w in wins], float)
    return round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None


def snare_t3s(run, sn_events, labels, snares: np.ndarray, beat_f: float, end: float, kick_lag: float) -> dict:
    """T3s per horizon on the chosen form at the given run's cycles, per window: the chip's nRF52840 snare events (at
    the onsets' known lag) and the human snares (placed and scored at the kick events' known lag, kick_lag), as
    snare_memory_study does, so today's columns equal its (the control). The variants' means come from
    snare_memory_study.shared_snare_means, on the windows every variant scores."""
    if len(snares) < 8:
        return {}
    ev_t = np.asarray([n / FPS for n, _ in sn_events], float)
    chk = HL.known(ev_t[ev_t >= C.WARMUP_S], snares, end - C.WARMUP_S, HL.ONSET_S, "nrf snare events")
    t = SM.t3s_windows(run, SM.provider_of(sn_events), snares, PS.window_starts(end - chk.lag_s), chk.lag_s, beat_f)
    out = {"nrf": {h: t.get(f"chosen_h{h}") for h in HORIZONS}}
    human = [int(round((s + kick_lag) * FPS)) for s in labels.snares]
    t = SM.t3s_windows(run, SM.constant(human), snares, PS.window_starts(end - kick_lag), kick_lag, beat_f)
    out["human"] = {h: t.get(f"chosen_h{h}") for h in HORIZONS}
    return out


def add_shadow_signals(wins: list[dict], res: R.Result, lag: float) -> None:
    """pf_sd (-sqrt(V) in ms: higher means surer) as each window's mean over its frames (label clock = harness - lag)."""
    t = res.frames / FPS - lag
    sd = -np.sqrt(res.var) / FPS * 1000.0
    for w in wins:
        m = (t >= w["t0"]) & (t < w["t0"] + C.WIN_S) & np.isfinite(sd)
        w["pf_sd"] = float(sd[m].mean()) if m.any() else math.nan


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    C.TRACK.set(stem)   # offset_check names the track in its messages
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from drum_errors_study import edges
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode
    d = tmpd / stem
    d.mkdir(parents=True, exist_ok=True)
    pcm = d / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    tk = W.run_track(exe, pcm, d / "run", fps=fps, snare=True)
    chk = W.pattern_check(tk.run, tk.phase)
    if chk["mismatches"]:
        raise RuntimeError(f"{stem}: the phase trace's pattern differs from the P call at {chk['mismatches']} of "
                           f"{chk['cycles']} cycle calls (first at frame {chk['first']}): not the tracker's trace")
    rows = np.genfromtxt(tk.run.rows_path, delimiter=",", names=True)
    end = float(rows["t_ms"][-1]) / 1000.0
    det, _ = edges(rows)
    lag = C.detection_lag(det, labels, end, HL.ONSET_S, f"{stem} onsets")
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    kicks = np.asarray([k for k in labels.kicks if C.WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if C.WARMUP_S <= s <= end], float)
    sn_events = SM.chip_events(SX.read_dump(d / "run" / "snare.csv"))
    kick_ev = np.asarray(sorted(tk.shadow.events), float) / FPS
    kchk = HL.known(kick_ev[kick_ev >= C.WARMUP_S], kicks, end - C.WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    res = tk.shadow
    cycles = {"today": C.tracker_cycles(tk.run.files["sig"]), "shadow": W.shadow_cycles(res)}
    runs = {"today": tk.run, "shadow": W.shadow_run(tk.run, res.reports)}
    phases = {"today": res.today, "shadow": res.phi}
    sn_end = float(len(tk.run.f_rows)) / FPS
    out = {"track": stem, "bpm": g["bpm"], "onset_lag": lag.as_dict(), "pattern_check": chk, "variants": {}}
    all_wins, sn_w = {}, {}
    for name in VARIANTS:
        wins, t3chk, ncyc = C.score_track(rows, cycles[name], det, labels, g["beat_s"], end, lag.lag_s,
                                          f"{stem} {name} T3", g["origin_s"])
        t2f = W.t2_frames(res.frames, phases[name], kicks, [w["t0"] for w in wins], lag.lag_s)
        for w, v in zip(wins, t2f):
            w["T2_frames"] = v
        all_wins[name] = wins
        sn_w[name] = snare_t3s(runs[name], sn_events, labels, snares, beat_f, sn_end, kchk.lag_s)
        rec = {"cycles": ncyc, "T1": mean_of(wins, "T1"), "T2_rows": mean_of(wins, "T2"),
               "T2_frames": mean_of(wins, "T2_frames"), "t3_offset": C.t3_offset_dict(t3chk)}
        if name == "shadow":
            add_shadow_signals(wins, res, lag.lag_s)
            out["windows"] = wins
        out["variants"][name] = rec
    # T3 and T3s of today and the shadow on the windows both score (plan section 6, 2026-12-07)
    t3m = V.shared_records(all_wins, ["T3", "T3_beat", "T3_grid"] + [f"T3_h{h}" for h in HORIZONS])
    snm = SM.shared_snare_means(sn_w)
    for name in VARIANTS:
        out["variants"][name].update(t3m[name], T3s=snm[name])
    m = res.frames / FPS > C.WARMUP_S
    dms = np.abs(R.phase_diff_ms(res)[m])
    dms = dms[np.isfinite(dms)]
    bound = res.var[m] >= res.period[m] ** 2 / 12.0 - 1e-9
    jumps = sum(1 for r in tk.phase if r[0] == "D" and r[4])
    out["shadow"] = {"pf_diff_ms_median": round(float(np.median(dms)), 1) if len(dms) else None,
                     "pf_diff_ms_p95": round(float(np.percentile(dms, 95)), 1) if len(dms) else None,
                     "at_bound": round(float(np.mean(bound)), 4), "restarts_per_min": round(60.0 * jumps / end, 1),
                     "pf_sd_ms_median": round(float(np.nanmedian(np.sqrt(res.var[m]))) / FPS * 1000.0, 2),
                     "kick_events": int(len(res.events))}
    for p in list(tk.run.files.values()) + [d / "run" / "snare.csv"]:
        Path(p).unlink(missing_ok=True)
    pcm.unlink(missing_ok=True)
    return out


# --- the bar ------------------------------------------------------------------------------------------------------------


def t3s_of(rec: dict, h: int, ev: str = "nrf") -> float | None:
    return (rec["T3s"].get(ev) or {}).get(h)


def bar(tracks: list[dict], h: int = 1) -> dict:
    """The plan's bar at horizon h (4.17): mean T3 up; T3 up on more than half of the reviews; no track's T3 down by
    more than BAR_DROP; mean T3s (nRF events) not down and no track's down by more than BAR_DROP. T3 at h = 1 is phase
    1's T3 (all windows); h = 2, 4 are T3_h2, T3_h4."""
    key = "T3" if h == 1 else f"T3_h{h}"
    rows = [(t["track"], t["variants"]["today"], t["variants"]["shadow"]) for t in tracks]
    d3 = [(n, b[key] - a[key]) for n, a, b in rows if a[key] is not None and b[key] is not None]
    ds = [(n, t3s_of(b, h) - t3s_of(a, h)) for n, a, b in rows if t3s_of(a, h) is not None and t3s_of(b, h) is not None]
    m = lambda xs: round(float(np.mean([x for _, x in xs])), 4) if xs else None  # noqa: E731
    eps = 1e-9   # the track means are rounded to 3 decimals: a drop of exactly 0.02 is not "more than 0.02"
    up = [n for n, x in d3 if x > eps]
    down3 = [n for n, x in d3 if x < -BAR_DROP - eps]
    downs = [n for n, x in ds if x < -BAR_DROP - eps]
    timing = [(n, x) for n, x in d3 if n in D4_TIMING]
    c1 = m(d3) is not None and m(d3) > 0
    c2 = len(up) > len(d3) / 2
    c3 = not down3
    c4 = m(ds) is not None and m(ds) >= 0 and not downs
    # T3 here is the tracker's own pattern at its cycles: its per-track noise is the 1x memory's sub-frame spread (a
    # one-cycle pattern at the same cycles; the closest the sub-frame table measures)
    return {"h": h, "T3_delta": m(d3), "up": up, "n": len(d3), "T3_down": down3, "T3s_delta": m(ds), "T3s_down": downs,
            "T3_delta_d4_timing": m(timing), "checks": [c1, c2, c3, c4], "met": bool(c1 and c2 and c3 and c4),
            "verdict_T3": V.summarize({n: round(x, 3) for n, x in d3}, V.kick_noise("1x")),
            "verdict_T3s": V.summarize({n: round(x, 3) for n, x in ds}, V.snare_noise("chosen"))}


# --- report -------------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.3f}"


def mean_col(tracks, get) -> float | None:
    v = [get(t) for t in tracks]
    v = [x for x in v if x is not None and math.isfinite(x)]
    return round(float(np.mean(v)), 3) if v else None


def tag(name: str) -> str:
    return f"{name} (D4 timing)" if name in D4_TIMING else f"{name} (timing, outside the pool)" \
        if name in D4_BESIDE else name



def baseline_lines(tracks: list[dict]) -> list[str]:
    """The trivial baselines (plan section 6, 2026-12-07), h = 1, per variant on the windows every variant scores: an
    accent on every beat of the variant's own cycles (label-free) and a kick on every human-grid beat (context), and
    each variant's T3 against its beat baseline."""
    L = ["", "### The trivial baselines (h = 1)", ""]
    for n in VARIANTS:
        L.append(f"- {n}: T3 {f3(mean_col(tracks, lambda t: t['variants'][n].get('T3')))}, beat baseline "
                 f"{f3(mean_col(tracks, lambda t: t['variants'][n].get('T3_beat')))}, human grid "
                 f"{f3(mean_col(tracks, lambda t: t['variants'][n].get('T3_grid')))}")
        d = {t["track"]: round(t["variants"][n]["T3"] - t["variants"][n]["T3_beat"], 3) for t in tracks
             if t["variants"][n].get("T3") is not None and t["variants"][n].get("T3_beat") is not None}
        L.append(f"  - {n} T3 - its beat baseline: {V.line(V.summarize(d, V.kick_noise('1x')))}")
    return L

def report(tracks: list[dict], flags: list[dict]) -> str:
    L = ["## The phase filter's what-if (plan 4.17 L5): the shadow phase beside today's (harness only)", "",
         f"{len(tracks)} complete reviews, device level. Today = the tracker's own cycles; shadow = the PIPPET filter's "
         "cycles on the same run, each with the tracker's pattern then. T3 at the onsets' known lag; T3s = the chip's "
         "nRF52840 snare events on the chosen form (human snares in brackets).", ""]
    for h in HORIZONS:
        key = "T3" if h == 1 else f"T3_h{h}"
        L += [f"### h = {h} (today / shadow)", "", "| track | T1 | T3 | T3s nrf | T3s human |", "|---|---|---|---|---|"]
        for t in tracks:
            vs = t["variants"]
            L.append(f"| {tag(t['track'])} | {f3(vs['today']['T1'])} | "
                     + " / ".join(f3(vs[n][key]) for n in VARIANTS) + " | "
                     + " / ".join(f3(t3s_of(vs[n], h)) for n in VARIANTS) + " | "
                     + " / ".join(f3(t3s_of(vs[n], h, "human")) for n in VARIANTS) + " |")
        L.append("| **mean** | " + f3(mean_col(tracks, lambda t: t["variants"]["today"]["T1"])) + " | "
                 + " / ".join(f"**{f3(mean_col(tracks, lambda t, n=n: t['variants'][n][key]))}**" for n in VARIANTS)
                 + " | " + " / ".join(f"**{f3(mean_col(tracks, lambda t, n=n: t3s_of(t['variants'][n], h)))}**"
                                      for n in VARIANTS)
                 + " | " + " / ".join(f3(mean_col(tracks, lambda t, n=n: t3s_of(t["variants"][n], h, "human")))
                                      for n in VARIANTS) + " |")
        d4 = [t for t in tracks if t["track"] in D4_TIMING]
        L.append("| D4 timing tracks (mean) | | " + " / ".join(
            f3(mean_col(d4, lambda t, n=n: t["variants"][n][key])) for n in VARIANTS) + " | | |")
        L.append("")
    L += ["### T2 (the diagnostic) and the shadow", "",
          "| track | T2 rows today | T2 frames today / shadow | cycles today / shadow | pfDiffMs median / p95 | "
          "V at bound | restarts/min | pfSd median ms |", "|---|---|---|---|---|---|---|---|"]
    for t in tracks:
        vs, s = t["variants"], t["shadow"]
        L.append(f"| {tag(t['track'])} | {f3(vs['today']['T2_rows'])} | {f3(vs['today']['T2_frames'])} / "
                 f"{f3(vs['shadow']['T2_frames'])} | {vs['today']['cycles']} / {vs['shadow']['cycles']} | "
                 f"{s['pf_diff_ms_median']} / {s['pf_diff_ms_p95']} | {s['at_bound']} | {s['restarts_per_min']} | "
                 f"{s['pf_sd_ms_median']} |")
    L.append("| **mean** | " + f3(mean_col(tracks, lambda t: t["variants"]["today"]["T2_rows"])) + " | "
             + " / ".join(f3(mean_col(tracks, lambda t, n=n: t["variants"][n]["T2_frames"])) for n in VARIANTS)
             + " | | | | | |")
    L += ["", "### The bar (plan 4.17, fixed before the measurement) at h = 1; h = 2, 4 reported", ""]
    for h in HORIZONS:
        b = bar(tracks, h)
        L.append(f"- h = {h}: T3 {b['T3_delta']:+.4f} (D4 timing tracks {b['T3_delta_d4_timing']:+.4f}); up on "
                 f"{len(b['up'])} of {b['n']}; T3 down > {BAR_DROP}: {', '.join(b['T3_down']) or 'none'}; T3s "
                 f"{b['T3s_delta']:+.4f}, down > {BAR_DROP}: {', '.join(b['T3s_down']) or 'none'} -> "
                 f"**{'met' if b['met'] else 'missed'}** {b['checks']} (the old rule)")
        L.append(f"  - T3: {V.line(b['verdict_T3'])}")
        L.append(f"  - T3s: {V.line(b['verdict_T3s'])}")
    L += baseline_lines(tracks)
    L += ["", "### pfSd as a flag (the shadow's windows): AUROC, tracks +/-, low-quartile failure ratio, vote", "",
          "| signal | T1 AUROC | T1 +/- | T1 low-q | T3 AUROC | T3 +/- | T3 low-q | votes T1 | votes T3 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in flags:
        L.append(f"| {s['signal']} | {f3(s['T1_auroc'])} | {s['T1_tracks_pos_neg'][0]}/{s['T1_tracks_pos_neg'][1]} | "
                 f"{f3(s['T1_lowq_fail_ratio'])} | {f3(s['T3_auroc'])} | {s['T3_tracks_pos_neg'][0]}/"
                 f"{s['T3_tracks_pos_neg'][1]} | {f3(s['T3_lowq_fail_ratio'])} | {s['votes_T1']} | {s['votes_T3']} |")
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
        sys.stdout.flush()
        job = functools.partial(study_track, exe=a.harness, fps=a.fps, ffmpeg=ffmpeg, tmpd=Path(tmp))
        tracks = list(map_tracks(job, reviewed()))
    flags = C.evaluate(tracks, FLAG_SIGNALS)
    text = report(tracks, flags)
    print("\n" + text)
    if a.json:
        bars = {f"h{h}": bar(tracks, h) for h in HORIZONS}
        slim = [{k: v for k, v in t.items() if k != "windows"} for t in tracks]
        a.json.write_text(json.dumps({"tracks": slim, "bars": bars, "flags": flags},
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
