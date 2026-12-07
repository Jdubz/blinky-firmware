#!/usr/bin/env python3
"""The hi-hat grid's deciding measurement (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.16, L5), on the owner's complete
reviews. A harness-only what-if: nothing here changes the chip, and hats are never scored (the evidence is the chip's
high flux; tatum_ref).

Per review: the tracker with the hook off, then with its period candidates filtered by the tatum (tatum_whatif): H1
(tatumOk), H2 (the vote's family) and both. For each run:

  T3        phase 1's T3 (confidence_study.score_track: the fold's prediction at the tracker's own cycles, at the onsets'
            known lag, the hook-off run's detections), and T3_h1/h2/h4 on the windows every horizon covers
  T3s       the chip's snare events (the nRF52840 configuration's, --snare-dump) as the snare memory's evidence on the
            cycle choice's chosen form, at h = 1, 2, 4 (snare_memory_study.t3s, plan 9's snare L5); beside it the human
            snares at the run's own cycles (perfect evidence)
  T1        the diagnostic
  tau       the share of decisions with tau present; with each filter, the share it filtered, abstained on, and the
            share of decisions whose period changed against the hook off

The bar (plan 4.16, fixed before any number), each filter on its own, at h = 1:
  1. mean T3 up over the reviews;  2. mean T3 up over the period-loss tracks (T1 < 0.9 with the hook off);
  3. no track's T3 down by more than 0.02;  4. mean T3s not down and no track's T3s down by more than 0.02.
h = 2 and 4 get the same verdicts, reported.

The flags (hook off): tatumOk (the share of the window's decisions with tatumOk true, where tau is present) and
agree_t (S2's agreement with the tatum vote added) through the plan's vote bar (confidence_study.evaluate), beside the
reference's agree on the chip's votes.

    python tests/tracker/tatum_study.py --harness build/tracker_harness [--json out.json]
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
import rhythm_ref as RR  # noqa: E402
import rhythm_xref as X  # noqa: E402
import snare_memory_study as SM  # noqa: E402
import snare_xref as SX  # noqa: E402
import verdict as V  # noqa: E402
import tatum_ref as T  # noqa: E402
import tatum_whatif as W  # noqa: E402

FPS = 62.5
FILTERS = ("H1", "H2", "both")
VARIANTS = ("off",) + FILTERS
HORIZONS = C.HORIZONS
BAR_DROP = 0.02
T1_LOSS = 0.9
FLAG_SIGNALS = ["tatum_ok", "agree_t", "agree_ref"]


# --- per review ---------------------------------------------------------------------------------------------------------


def mean_of(wins: list[dict], k: str) -> float | None:
    v = np.array([w[k] for w in wins], float)
    return round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None


def decision_flags(run: X.Run, tau_by: dict) -> list[tuple[float, float, float, float]]:
    """Per tempo decision (the signals trace's D calls): (time s on the harness clock, tatumOk as 1/0 or nan, agree_t,
    the reference's agree). The votes are rhythm_xref.replay_agreement's (the chip's source votes, the kick and merged
    event votes over the newest EVENT_RING, the music gate), and agree_t adds the tatum vote at the decision's frame."""
    kicks, highs, out = [], [], []
    pk = ph = 0
    for kind, ins, o in run.trace:
        if kind == "F":
            fr = int(ins[0])
            if o[X.O_KICKS] > pk:
                kicks.append(fr)
            if o[X.O_HIGHS] > ph:
                highs.append(fr)
            pk, ph = o[X.O_KICKS], o[X.O_HIGHS]
        elif kind == "D":
            frame, g = int(ins[0]), float(ins[1])
            tau = tau_by.get(frame, float("nan"))
            src = [float(ins[2 + s]) if (ins[5 + s] > 0.05 and ins[2 + s] > 0) else None for s in range(3)]
            votes = src + [RR.ioi_period_frames(kicks, frame, RR.EVENT_RING),
                           RR.ioi_period_frames(RR.merged_ring(kicks, highs, frame, RR.EVENT_RING), frame, None)]
            music = bool(kicks) and frame - kicks[-1] <= X.EVIDENCE_FRAMES
            P_g = g if g > 0 else None
            ok = T.tatum_ok(g, tau) if g > 0 else None
            a_t = T.agreement_t(P_g, votes, tau) if music else math.nan
            a = RR.agreement(P_g, votes) if music else math.nan
            out.append((frame / FPS, math.nan if ok is None else float(ok), a_t, a))
    return out


def add_flags(wins: list[dict], flags: list[tuple], lag: float) -> None:
    """Each window's flag means: the decisions whose time (label clock: harness - lag) falls in it."""
    t = np.array([f[0] for f in flags], float) - lag
    vals = {k: np.array([f[i + 1] for f in flags], float) for i, k in enumerate(FLAG_SIGNALS)}
    for w in wins:
        m = (t >= w["t0"]) & (t < w["t0"] + C.WIN_S)
        for k, v in vals.items():
            vv = v[m]
            w[k] = float(np.nanmean(vv)) if np.isfinite(vv).any() else float("nan")


def decision_shares(v: W.Variant, off: W.Variant) -> dict:
    """Tau present / filtered / abstained, as shares of the decisions; and the share whose period changed."""
    a = W.actions(v)
    n = sum(a.values()) if a else 0
    d_on, d_off = W.decisions(v.run), W.decisions(off.run)
    changed = None
    if len(d_on) == len(d_off) and np.array_equal(d_on[:, 0], d_off[:, 0]):
        changed = round(float(np.mean(d_on[:, 1] != d_off[:, 1])), 3) if len(d_on) else None
    out = {"decisions": n, "changed": changed}
    if n:
        f = v.filt
        first = f[f["i"] == 0]
        dropped = {int(s) for s in f["sframe"][f["keep"] == 0]}
        out.update(present=round(1 - a["absent"] / n, 3), abstain=round(a["abstain"] / n, 3),
                   filtered=round(sum(int(s) in dropped for s in first["sframe"]) / n, 3))
    return out


def snare_t3s(v: W.Variant, labels, kicks: np.ndarray, snares: np.ndarray, beat_f: float, end: float) -> dict:
    """T3s per horizon on the chosen form: the chip's nRF52840 snare events, and the human snares (perfect evidence),
    each at the run's own cycles and lock (snare_memory_study's references, causal events), per window: the variants'
    means come from snare_memory_study.shared_snare_means, on the windows every variant scores."""
    run = v.run
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    kchk = HL.known(kick_ev[kick_ev >= C.WARMUP_S], kicks, end - C.WARMUP_S, HL.KICK_EVENT_S, "kick events")
    out = {}
    if len(snares) < 8:
        return out
    human = [int(round((s + kchk.lag_s) * FPS)) for s in labels.snares]
    t = SM.t3s_windows(run, SM.constant(human), snares, PS.window_starts(end - kchk.lag_s), kchk.lag_s, beat_f)
    out["human"] = {h: t.get(f"chosen_h{h}") for h in HORIZONS}
    ev = SM.chip_events(SX.read_dump(Path(run.files["rows"]).parent / "snare.csv"))
    ev_t = np.asarray([n / FPS for n, _ in ev], float)
    chk = HL.known(ev_t[ev_t >= C.WARMUP_S], snares, end - C.WARMUP_S, HL.ONSET_S, "nrf snare events")
    t = SM.t3s_windows(run, SM.provider_of(ev), snares, PS.window_starts(end - chk.lag_s), chk.lag_s, beat_f)
    out["nrf"] = {h: t.get(f"chosen_h{h}") for h in HORIZONS}
    return out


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
    r = W.whatif(exe, pcm, d, FILTERS, fps=fps, snare=True)
    off_rows = np.genfromtxt(r["off"].run.rows_path, delimiter=",", names=True)
    end = float(off_rows["t_ms"][-1]) / 1000.0
    det, _ = edges(off_rows)
    chk = C.detection_lag(det, labels, end, HL.ONSET_S, f"{stem} onsets")
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    kicks = np.asarray([k for k in labels.kicks if C.WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if C.WARMUP_S <= s <= end], float)
    tau_by = dict(zip(r["sframe"].tolist(), r["tau"].tolist()))
    out = {"track": stem, "bpm": g["bpm"], "onset_lag": chk.as_dict(), "variants": {}}
    all_wins, sn_w = {}, {}
    for name in VARIANTS:
        v = r[name]
        rows = off_rows if name == "off" else np.genfromtxt(v.run.rows_path, delimiter=",", names=True)
        cycles = C.tracker_cycles(v.run.files["sig"])
        e = float(rows["t_ms"][-1]) / 1000.0
        wins, _, ncyc = C.score_track(rows, cycles, det, labels, g["beat_s"], e, chk.lag_s, f"{stem} {name} T3",
                                      g["origin_s"])
        all_wins[name] = wins
        sn_w[name] = snare_t3s(v, labels, kicks, snares, beat_f, float(len(v.run.f_rows)) / FPS)
        rec = {"cycles": ncyc, "T1": mean_of(wins, "T1")}
        if name != "off":
            rec["decisions"] = decision_shares(v, r["off"])
        else:
            add_flags(wins, decision_flags(v.run, tau_by), chk.lag_s)
            out["windows"] = wins
            pres = np.isfinite(r["tau"][T.WINDOW:])
            rec["tau_present_frames"] = round(float(pres.mean()), 3) if len(pres) else None
            rec["tau_median"] = round(float(np.nanmedian(r["tau"])), 3) if np.isfinite(r["tau"]).any() else None
        out["variants"][name] = rec
    # every filter and the hook off on the windows all of them score (plan section 6, 2026-12-07)
    t3m = V.shared_records(all_wins, ["T3", "T3_beat", "T3_grid"] + [f"T3_h{h}" for h in HORIZONS])
    snm = SM.shared_snare_means(sn_w)
    for name in VARIANTS:
        out["variants"][name].update(t3m[name], T3s=snm[name])
    for v in r.values():
        if isinstance(v, W.Variant):
            for p in v.run.files.values():
                Path(p).unlink(missing_ok=True)
    pcm.unlink(missing_ok=True)
    return out


# --- the bar ------------------------------------------------------------------------------------------------------------


def t3s_of(rec: dict, h: int, ev: str = "nrf") -> float | None:
    return (rec["T3s"].get(ev) or {}).get(h)


def bar(tracks: list[dict], filt: str, h: int = 1) -> dict:
    """The plan's bar for one filter at horizon h (4.16): T3 mean up over the reviews and over the period-loss tracks
    (T1 < T1_LOSS with the hook off), no track's T3 down by more than BAR_DROP; T3s mean not down and no track's T3s
    down by more than BAR_DROP. T3 at h = 1 is phase 1's T3 (all windows); h = 2, 4 are T3_h2, T3_h4."""
    key = "T3" if h == 1 else f"T3_h{h}"
    rows = [(t["track"], t["variants"]["off"], t["variants"][filt]) for t in tracks]
    d3 = [(n, b[key] - a[key]) for n, a, b in rows if a[key] is not None and b[key] is not None]
    loss = [(n, b[key] - a[key]) for n, a, b in rows
            if a[key] is not None and b[key] is not None and a["T1"] is not None and a["T1"] < T1_LOSS]
    ds = [(n, t3s_of(b, h) - t3s_of(a, h)) for n, a, b in rows if t3s_of(a, h) is not None and t3s_of(b, h) is not None]
    m = lambda xs: round(float(np.mean([x for _, x in xs])), 4) if xs else None  # noqa: E731
    eps = 1e-9   # the track means are rounded to 3 decimals: a drop of exactly 0.02 is not "more than 0.02"
    down3 = [n for n, x in d3 if x < -BAR_DROP - eps]
    downs = [n for n, x in ds if x < -BAR_DROP - eps]
    c1 = m(d3) is not None and m(d3) > 0
    c2 = m(loss) is not None and m(loss) > 0
    c3 = not down3
    c4 = m(ds) is not None and m(ds) >= 0 and not downs
    return {"filter": filt, "h": h, "T3_delta": m(d3), "T3_delta_loss": m(loss), "loss_tracks": [n for n, _ in loss],
            "T3_down": down3, "T3s_delta": m(ds), "T3s_down": downs, "checks": [c1, c2, c3, c4],
            "met": bool(c1 and c2 and c3 and c4),
            # T3: the tracker's own pattern at its cycles; its noise is the 1x memory's sub-frame spread (the closest)
            "verdict_T3": V.summarize({n: round(x, 3) for n, x in d3}, V.kick_noise("1x")),
            "verdict_T3s": V.summarize({n: round(x, 3) for n, x in ds}, V.snare_noise("chosen"))}


# --- report -------------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.3f}"


def mean_col(tracks, get) -> float | None:
    v = [get(t) for t in tracks]
    v = [x for x in v if x is not None and math.isfinite(x)]
    return round(float(np.mean(v)), 3) if v else None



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
    L = ["## The hi-hat grid's what-if (plan 4.16 L5): period candidates filtered by the tatum (harness only)", "",
         f"{len(tracks)} complete reviews, device level. Off = the tracker as on the chip; H1 = tatumOk; H2 = the "
         "tatum vote's x2/x4 family; both. T3 at the onsets' known lag on the tracker's own cycles; T3s = the chip's "
         "nRF52840 snare events on the chosen form.", ""]
    for h in HORIZONS:
        key = "T3" if h == 1 else f"T3_h{h}"
        L += [f"### T3 at h = {h} (off / H1 / H2 / both) and T3s (nrf, chosen; human in brackets)", "",
              "| track | T1 off | T3 | T3s nrf | T3s human |", "|---|---|---|---|---|"]
        for t in tracks:
            vs = t["variants"]
            L.append(f"| {t['track']} | {f3(vs['off']['T1'])} | " + " / ".join(f3(vs[n][key]) for n in VARIANTS)
                     + " | " + " / ".join(f3(t3s_of(vs[n], h)) for n in VARIANTS)
                     + " | " + " / ".join(f3(t3s_of(vs[n], h, "human")) for n in VARIANTS) + " |")
        L.append("| **mean** | " + f3(mean_col(tracks, lambda t: t["variants"]["off"]["T1"])) + " | "
                 + " / ".join(f"**{f3(mean_col(tracks, lambda t, n=n: t['variants'][n][key]))}**" for n in VARIANTS)
                 + " | " + " / ".join(f"**{f3(mean_col(tracks, lambda t, n=n: t3s_of(t['variants'][n], h)))}**"
                                      for n in VARIANTS)
                 + " | " + " / ".join(f3(mean_col(tracks, lambda t, n=n: t3s_of(t["variants"][n], h, "human")))
                                      for n in VARIANTS) + " |")
        L.append("")
    L += ["### T1 (the diagnostic) and the decisions", "",
          "| track | tau present (frames) | tau median | T1 off / H1 / H2 / both | H1 filtered / abstain / changed | "
          "H2 filtered / abstain / changed | both filtered / abstain / changed |", "|---|---|---|---|---|---|---|"]
    for t in tracks:
        vs = t["variants"]
        cell = lambda n: " / ".join(f3(vs[n]["decisions"].get(k)) for k in ("filtered", "abstain", "changed"))  # noqa: E731
        L.append(f"| {t['track']} | {f3(vs['off'].get('tau_present_frames'))} | {f3(vs['off'].get('tau_median'))} | "
                 + " / ".join(f3(vs[n]["T1"]) for n in VARIANTS) + " | " + " | ".join(cell(n) for n in FILTERS) + " |")
    L += ["", "### The bar (plan 4.16, fixed before the measurement), each filter at h = 1; h = 2, 4 reported", ""]
    for filt in FILTERS:
        for h in HORIZONS:
            b = bar(tracks, filt, h)
            L.append(f"- {filt}, h = {h}: T3 {b['T3_delta']:+.4f} (period-loss tracks {b['T3_delta_loss']:+.4f}); "
                     f"T3 down > {BAR_DROP}: {', '.join(b['T3_down']) or 'none'}; T3s {b['T3s_delta']:+.4f}, down > "
                     f"{BAR_DROP}: {', '.join(b['T3s_down']) or 'none'} -> **{'met' if b['met'] else 'missed'}** "
                     f"{b['checks']} (the old rule)")
            L.append(f"  - T3: {V.line(b['verdict_T3'])}")
            L.append(f"  - T3s: {V.line(b['verdict_T3s'])}")
    L += baseline_lines(tracks)
    L += ["", f"Period-loss tracks (T1 < {T1_LOSS} with the hook off): "
          + ", ".join(bar(tracks, 'H1')['loss_tracks']), "",
          "### The flags (hook off): AUROC, tracks +/-, low-quartile failure ratio, vote", "",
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
        bars = {f: {f"h{h}": bar(tracks, f, h) for h in HORIZONS} for f in FILTERS}
        slim = [{k: v for k, v in t.items() if k != "windows"} for t in tracks]
        a.json.write_text(json.dumps({"tracks": slim, "bars": bars, "flags": flags},
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
