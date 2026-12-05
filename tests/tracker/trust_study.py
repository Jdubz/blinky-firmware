#!/usr/bin/env python3
"""Plan phase 4a, offline: trust Q for the LED beat-effect gate, on the owner's complete reviews
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.11).

Per reviewed track: the harness at device level (the tracker's cycle reports and RhythmSignals columns), the phase 1
windows (confidence_study.score_windows). Then, leaving one track out at a time, monotone maps (trust.pav_fit) from
each voting signal to P(T3 >= 0.5), fitted on the other tracks' windows, applied to the held-out track:

  peak_wrap  fold peakiness of the pattern at each cycle start (the tracker's reports; the dump's wraps before 12-06)
  peak_fw    the firmware's fold peakiness (RhythmSignals, at each PLP analysis)
  rep        the firmware's S3 repPred
  Q_min, Q_prod, Q_min_fw  their combinations (min: a failure flag pulls Q down; product)

Each variant is scored like phase 1 (AUROC within tracks first, the bottom-quartile failure ratio), and the plan's
bar for combining: Q must beat its best component within tracks.

The gate (L7 offline): today the generators fire beat-synced effects when rhythmStrength exceeds a threshold
(PlasmaGlobe 0.2, Water 0.3, Fire 0.5). At the same share of windows open, how often is each gate open while the
next cycle's kicks are NOT predicted (T3 < 0.5)? Per generator threshold, pooled and per track.

    python tests/tracker/trust_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import trust as T  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402

GATES = {"PlasmaGlobe": 0.2, "Water": 0.3, "Fire": 0.5}
COMPONENTS = {"peak_wrap": "peakiness", "peak_fw": "fw_peakiness", "rep": "rep_pred"}
VARIANTS = ["peak_wrap", "peak_fw", "rep", "Q_min", "Q_prod", "Q_min_fw"]


LAG_CHECKS: list[HL.LagCheck] = []  # each track's lag check, for the report


def track_windows(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> list[dict]:
    from blinky_scoring import adtof_refine as R  # newer than the corpus pin: only the studies need it
    from blinky_scoring.drum_scoring import load_drum_labels
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    st = tmpd / f"{stem}_sig.csv"
    rows = run_harness(exe, pcm, tmpd / f"{stem}.csv", fps, 0.25, 1, [f"--signals-trace={st}"])
    cycles = C.tracker_cycles(st)
    st.unlink()
    t = rows["t_ms"] / 1000.0
    end = float(t[-1])
    det, _ = C.edges(rows)
    chk = C.detection_lag(det, labels, end, HL.ONSET_S, f"{stem} onsets")
    lag = chk.lag_s
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    g = R.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    wins, _, _ = C.score_windows(rows, cycles, kicks, snares, det - lag, lag, g["beat_s"], end)
    for w in wins:
        w["track"] = stem
    LAG_CHECKS.append(chk)
    return wins


def add_q(train: list[dict], test: list[dict]) -> None:
    """Fit each component's map on `train` windows (T3 >= 0.5 as the label), write the variants into `test`."""
    y = np.array([w["T3"] >= 0.5 if np.isfinite(w["T3"]) else np.nan for w in train], float)
    maps = {}
    for name, col in COMPONENTS.items():
        x = np.array([w.get(col, np.nan) for w in train], float)
        maps[name] = T.pav_fit(x, y)
    parts = {name: T.pav_predict(maps[name], np.array([w.get(col, np.nan) for w in test], float))
             for name, col in COMPONENTS.items()}
    q_min = T.combine([parts["peak_wrap"], parts["rep"]], "min")
    q_prod = T.combine([parts["peak_wrap"], parts["rep"]], "prod")
    q_min_fw = T.combine([parts["peak_fw"], parts["rep"]], "min")
    for i, w in enumerate(test):
        for name in COMPONENTS:
            w[name] = float(parts[name][i])
        w["Q_min"], w["Q_prod"], w["Q_min_fw"] = float(q_min[i]), float(q_prod[i]), float(q_min_fw[i])


def loto_q(tracks: dict[str, list[dict]]) -> None:
    """Leave one track out: each track's Q variants come from maps fitted on the other tracks' windows only."""
    for stem in tracks:
        train = [w for s, ws in tracks.items() if s != stem for w in ws]
        add_q(train, tracks[stem])


def gate_table(tracks: dict[str, list[dict]], signal: str) -> list[dict]:
    """At each generator threshold: rhythmStrength's open share, and the signal's threshold giving the same pooled
    share; for both, the share of open windows whose T3 fails (wrong-open) and the share of all windows."""
    allw = [w for ws in tracks.values() for w in ws if np.isfinite(w["T3"]) and np.isfinite(w.get(signal, np.nan))]
    rs = np.array([w["rhythm"] for w in allw])
    q = np.array([w[signal] for w in allw])
    ok = np.array([w["T3"] >= 0.5 for w in allw])
    out = []
    for gen, thr in GATES.items():
        open_rs = rs >= thr
        share = float(open_rs.mean())
        qt = float(np.quantile(q, 1 - share)) if 0 < share < 1 else (np.inf if share == 0 else -np.inf)
        open_q = q >= qt
        def stats(open_):  # noqa: E306
            n = int(open_.sum())
            return {"open_share": round(float(open_.mean()), 3),
                    "wrong_when_open": round(float((~ok[open_]).mean()), 3) if n else None,
                    "right_missed": round(float((ok & ~open_).sum() / max(1, ok.sum())), 3)}
        out.append({"generator": gen, "rhythm_thr": thr, "q_thr": round(qt, 3), "rhythm": stats(open_rs),
                    signal: stats(open_q)})
    return out


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    tracks: dict[str, list[dict]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for stem in reviewed():
            tracks[stem] = track_windows(stem, a.harness, a.fps, ffmpeg, Path(tmp))
            print(f"{stem:28s} windows {len(tracks[stem])}", flush=True)
    loto_q(tracks)
    trk = [{"track": s, "windows": ws} for s, ws in tracks.items()]
    ev = C.evaluate(trk, VARIANTS + ["rhythm", "plp_conf"])
    best = max((r for r in ev if r["signal"] in ("peak_wrap", "peak_fw", "rep")), key=lambda r: r["T3_auroc"])
    lines = ["## 4a offline: trust Q for the beat-effect gate (leave one track out)", "",
             "| signal | T3 AUROC | T3 tracks +/- | T3 low-q ratio | T1 AUROC | T1 tracks +/- | vote |",
             "|---|---|---|---|---|---|---|"]
    for r in ev:
        vote = ", ".join(k[-2:] for k in ("votes_T1", "votes_T3") if r[k]) or "no"
        lines.append(f"| {r['signal']} | {f3(r['T3_auroc'])} | {r['T3_tracks_pos_neg'][0]}/{r['T3_tracks_pos_neg'][1]} | "
                     f"{f3(r['T3_lowq_fail_ratio'])} | {f3(r['T1_auroc'])} | {r['T1_tracks_pos_neg'][0]}/{r['T1_tracks_pos_neg'][1]} | {vote} |")
    lines += ["", f"Best single component on T3: {best['signal']} (AUROC {best['T3_auroc']:.3f}). The plan's bar for a "
              "combined Q: beat it within tracks."]
    choice = max((r for r in ev if r["signal"] in VARIANTS), key=lambda r: (r["T3_tracks_pos_neg"][0], r["T3_auroc"]))
    gates = gate_table(tracks, choice["signal"])
    # The firmware's own Q (RhythmSignals trust x presence, the harness's beat_trust column): the same comparison
    # (L7 offline, on the chip's implementation with the maps fitted on all tracks: in-sample).
    fw_gates = gate_table(tracks, "beat_trust") if any("beat_trust" in w for ws in tracks.values() for w in ws) else []
    lines += ["", f"### The gate: rhythmStrength vs {choice['signal']} at the same open share", "",
              f"| generator | rhythm thr | open share | wrong when open: rhythm | wrong when open: {choice['signal']} | "
              f"right windows missed: rhythm | right windows missed: {choice['signal']} |", "|---|---|---|---|---|---|---|"]
    for g in gates:
        lines.append(f"| {g['generator']} | {g['rhythm_thr']} | {g['rhythm']['open_share']} | {g['rhythm']['wrong_when_open']} | "
                     f"{g[choice['signal']]['wrong_when_open']} | {g['rhythm']['right_missed']} | {g[choice['signal']]['right_missed']} |")
    if fw_gates:
        lines += ["", "### The gate on the firmware's Q (beat_trust; maps fitted on all tracks, so in-sample)", "",
                  "| generator | open share | wrong when open: rhythm | wrong when open: firmware Q | right missed: rhythm | "
                  "right missed: firmware Q |", "|---|---|---|---|---|---|"]
        for g in fw_gates:
            lines.append(f"| {g['generator']} | {g['rhythm']['open_share']} | {g['rhythm']['wrong_when_open']} | "
                         f"{g['beat_trust']['wrong_when_open']} | {g['rhythm']['right_missed']} | {g['beat_trust']['right_missed']} |")
    # The firmware's maps: each component fitted on all reviewed tracks, compressed to 16 knots.
    allw = [w for ws in tracks.values() for w in ws]
    y = np.array([w["T3"] >= 0.5 if np.isfinite(w["T3"]) else np.nan for w in allw], float)
    final = {}
    for name in ("peak_wrap", "rep"):
        x = np.array([w.get(COMPONENTS[name], np.nan) for w in allw], float)
        final[name] = T.compress(T.pav_fit(x, y), x)
    lines += ["", "### Firmware maps (all reviewed tracks, 16 knots: x, P(T3 ok))", ""]
    for name, (xs, ys) in final.items():
        lines.append(f"- {name}: x = {xs}")
        lines.append(f"  y = {ys}")
    lines.append(f"- matched Q thresholds (equal open share): " +
                 ", ".join(f"{g['generator']} {g['rhythm_thr']} -> {g['q_thr']}" for g in gates))
    lines += [""] + HL.summary(LAG_CHECKS)
    text = "\n".join(lines)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"lag": {c.what: c.as_dict() for c in LAG_CHECKS}, "signals": ev, "gates": gates,
                                      "firmware_maps": final,
                                      "windows": {s: ws for s, ws in tracks.items()}}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
