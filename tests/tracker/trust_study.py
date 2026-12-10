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

The refit judged by the pattern lock (plan 4.11, "The refit on the 18 reviews, judged by PL", pre-registered
2026-12-09): per window, the fold's lock above chance (plan 4.26: PL_w = F_w - F0_w, rot-16ths, at the tracker's cycles,
the human kicks and snares as anchors; PL_f and PL_u); the lock is lost in a window where PL_w <= 0. The compiled Q (the
maps in RhythmSignals.h, read from the header, through the firmware lookup) against the refit: the same method (leave
one track out, PAV, Q = min) with the label T3 >= 0.5 (refit_T3) and with the label PL_f,w > 0 (refit_PL). Primary rows:
per track, the refit's within-track AUROC for the lock kept minus the compiled Q's, Holm over the 2 refits per reading,
gain or loss only when PL_f and PL_u both decide (verdict.primary_reading). Nothing on the chip changes.

    python tests/tracker/trust_study.py --harness build/tracker_harness [--fps 60] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import trust as T  # noqa: E402
import verdict as V  # noqa: E402
from drum_errors_study import reviewed  # noqa: E402
from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode, find_ffmpeg, run_harness  # noqa: E402

GATES = {"PlasmaGlobe": 0.2, "Water": 0.3, "Fire": 0.5}
COMPONENTS = {"peak_wrap": "peakiness", "peak_fw": "fw_peakiness", "rep": "rep_pred"}
VARIANTS = ["peak_wrap", "peak_fw", "rep", "Q_min", "Q_prod", "Q_min_fw"]
# The refit judged by the pattern lock (plan 4.11): the compiled maps and the two refits, each Q = min of its two maps
COMPILED = "Q_compiled"
REFITS = {"refit_T3": "Q_min", "refit_PL": "Q_min_pl"}      # primary row -> the window key holding its LOTO Q
PL_SIGNALS = [COMPILED, "Q_min", "Q_min_pl", "peak_wrap", "rep", "peak_wrap_pl", "rep_pl", "rhythm"]
READINGS = ("f", "u")
HEADER = Path(__file__).resolve().parents[2] / "blinky-things" / "audio" / "RhythmSignals.h"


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
    starts = C.window_starts(t - lag, end - lag)
    wins, _, _ = C.score_windows(rows, cycles, kicks, snares, det - lag, lag, g["beat_s"], end)
    if len(wins) != len(starts):
        raise ValueError(f"{stem}: {len(wins)} windows, {len(starts)} starts")
    anchors = C.pattern_anchors(labels.kicks, labels.snares)
    owner = C.owner_markers(CORPUS, stem)
    bt = [b.t for b in C.lock_boundaries(C.label_breaks(labels.kicks), owner or [])]
    pl = fold_lock(cycles, lag, anchors.t, bt, starts, end - lag, g["beat_s"] / 4)
    for i, w in enumerate(wins):
        w["track"] = stem
        for r in READINGS:
            w[f"PL_{r}"] = float(pl[r][i])
    LAG_CHECKS.append(chk)
    return wins


def fold_cycles(cycles: list[C.TrackerCycle], lag: float) -> list:
    """The fold's cycles on the label clock as the pattern lock reads them (pattern_lock_study's fold: the peaks of
    the pattern the tracker held at each report, placed over its own bins): (start, period s, times, bins)."""
    out = []
    for c in cycles:
        nb = max(1, len(c.pattern))
        s0 = c.start - lag
        out.append((s0, c.period_s, C.place(s0, c.period_s, C.peaks(c.pattern) if len(c.pattern) else [], nb), nb))
    return out


def fold_lock(cycles: list[C.TrackerCycle], lag: float, anchors_t, boundaries_t, starts: list[float], end: float,
              q: float) -> dict:
    """The fold's per-window lock above chance at h = 1 (plan 4.26: PL_w = F_w - F0_w, F0 the mean of NULL_DRAWS
    rot-16ths draws on the music's 16th q, SEED), per reading: {"f": array, "u": array} over `starts` (nan unscored)."""
    cyc = fold_cycles(cycles, lag)
    rng = np.random.default_rng(C.SEED)
    ph = [C.deciding_phases(cyc, rng, q) for _ in range(C.NULL_DRAWS)]
    res = C.pattern_lock(cyc, anchors_t, boundaries_t, starts, end, 1, ph)
    return {r: np.asarray(res[f"PL_{r}"], float) for r in READINGS}


def lock_ok(w: dict, reading: str = "f") -> float:
    """1 where the fold kept its lock in the window (PL_w > 0), 0 where it lost it (PL_w <= 0), nan unscored."""
    v = w.get(f"PL_{reading}", math.nan)
    return float(v > 0) if math.isfinite(v) else math.nan


def compiled_maps(path: Path = HEADER) -> dict[str, tuple[list[float], list[float]]]:
    """The maps the chip runs (RhythmSignals::updateTrustTarget's PEAK_X/Y, REP_X/Y), read from the header so the
    comparison is always against what is compiled: {"peak_wrap": (xs, ys), "rep": (xs, ys)}."""
    src = path.read_text()
    arr = {}
    for name in ("PEAK_X", "PEAK_Y", "REP_X", "REP_Y"):
        m = re.search(rf"{name}\[TRUST_KNOTS\]\s*=\s*\{{([^}}]*)\}}", src)
        if m is None:
            raise ValueError(f"{name} not found in {path}")
        arr[name] = [float(v.strip().rstrip("f")) for v in m.group(1).split(",") if v.strip()]
        if len(arr[name]) != 16:
            raise ValueError(f"{name}: {len(arr[name])} knots, not 16")
    return {"peak_wrap": (arr["PEAK_X"], arr["PEAK_Y"]), "rep": (arr["REP_X"], arr["REP_Y"])}


def add_compiled(tracks: dict[str, list[dict]], maps: dict | None = None) -> None:
    """Each window's Q under the compiled maps: the firmware lookup (trust.lut) on the window's inputs, the min of the
    available maps (RhythmSignals' rule)."""
    maps = maps or compiled_maps()
    for ws in tracks.values():
        for w in ws:
            parts = [np.array([T.lut(*maps[name], w.get(COMPONENTS[name], math.nan))]) for name in ("peak_wrap", "rep")]
            w[COMPILED] = float(T.combine(parts, "min")[0])


def labels_of(ws: list[dict], target: str) -> np.ndarray:
    """The map's label per window: "T3" (T3 >= 0.5, the 12-03 method) or "PL" (the fold's lock kept, PL_f,w > 0)."""
    if target == "T3":
        return np.array([w["T3"] >= 0.5 if np.isfinite(w["T3"]) else np.nan for w in ws], float)
    if target == "PL":
        return np.array([lock_ok(w, "f") for w in ws], float)
    raise ValueError(f"target must be T3 or PL, not {target!r}")


def add_q(train: list[dict], test: list[dict], target: str = "T3") -> None:
    """Fit each component's map on `train` windows (the label: labels_of(target)), write the variants into `test`.
    target "T3" writes the 12-03 variants (VARIANTS); "PL" writes peak_wrap_pl, rep_pl and Q_min_pl."""
    y = labels_of(train, target)
    if target == "PL":
        maps = {name: T.pav_fit(np.array([w.get(COMPONENTS[name], np.nan) for w in train], float), y)
                for name in ("peak_wrap", "rep")}
        parts = {name: T.pav_predict(maps[name], np.array([w.get(COMPONENTS[name], np.nan) for w in test], float))
                 for name in maps}
        q = T.combine([parts["peak_wrap"], parts["rep"]], "min")
        for i, w in enumerate(test):
            w["peak_wrap_pl"], w["rep_pl"], w["Q_min_pl"] = (float(parts["peak_wrap"][i]), float(parts["rep"][i]),
                                                             float(q[i]))
        return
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


def loto_q(tracks: dict[str, list[dict]], target: str = "T3") -> None:
    """Leave one track out: each track's Q variants come from maps fitted on the other tracks' windows only."""
    for stem in tracks:
        train = [w for s, ws in tracks.items() if s != stem for w in ws]
        add_q(train, tracks[stem], target)


# --- the refit judged by the pattern lock (plan 4.11) ---------------------------------------------------------------


def track_auroc(ws: list[dict], signal: str, reading: str) -> float:
    """A signal's within-track AUROC for the fold's lock kept (PL_w > 0) against lost, on the windows where both are
    defined (nan when one class is absent)."""
    x = np.array([w.get(signal, math.nan) for w in ws], float)
    y = np.array([lock_ok(w, reading) for w in ws], float)
    k = np.isfinite(x) & np.isfinite(y)
    return C.auroc(x[k], y[k] > 0.5)


def pl_eval(tracks: dict[str, list[dict]], signals: list[str], reading: str = "f") -> list[dict]:
    """Each signal against the lock (plan 4.11's secondary rows): pooled AUROC, the low-quartile failure ratio, the
    within-track AUROC per track and its signs (+/-, judgeable)."""
    out = []
    allw = [w for ws in tracks.values() for w in ws]
    for s_ in signals:
        x = np.array([w.get(s_, math.nan) for w in allw], float)
        y = np.array([lock_ok(w, reading) for w in allw], float)
        k = np.isfinite(x) & np.isfinite(y)
        per = {t: track_auroc(ws, s_, reading) for t, ws in tracks.items()}
        fin = [a for a in per.values() if math.isfinite(a)]
        out.append({"signal": s_, "reading": reading, "auroc": C.auroc(x[k], y[k] > 0.5),
                    "lowq_fail_ratio": C.low_quartile_ratio(x[k], y[k] > 0.5),
                    "lost_share": float(1 - y[k].mean()) if k.any() else math.nan,
                    "tracks_pos_neg": [sum(a > 0.5 for a in fin), sum(a < 0.5 for a in fin)],
                    "judgeable": len(fin), "per_track": {t: (round(a, 4) if math.isfinite(a) else None)
                                                         for t, a in per.items()}})
    return out


def refit_rows(tracks: dict[str, list[dict]]) -> dict:
    """The pre-registered primary rows: per refit and reading, the per-track within-track AUROC (lock kept) of the
    refit's LOTO Q minus the compiled Q's; verdict.summarize; Holm over the refits per reading; read by
    verdict.primary_reading (gain or loss only when PL_f and PL_u both decide it)."""
    s = {r: {name: V.summarize({t: track_auroc(ws, key, r) - track_auroc(ws, COMPILED, r) for t, ws in tracks.items()})
             for name, key in REFITS.items()} for r in READINGS}
    adj = {r: V.holm({name: s[r][name]["p_two_sided"] for name in REFITS}) for r in READINGS}
    return {name: {"f": s["f"][name], "u": s["u"][name], "holm_f": adj["f"][name], "holm_u": adj["u"][name],
                   "reading": V.primary_reading(s["f"][name], s["u"][name], adj["f"][name], adj["u"][name])}
            for name in REFITS}


def gate_table(tracks: dict[str, list[dict]], signal: str, target: str = "T3") -> list[dict]:
    """At each generator threshold: rhythmStrength's open share, and the signal's threshold giving the same pooled
    share; for both, the share of open windows whose T3 fails (wrong-open; target "PL": whose fold lost its lock,
    PL_f,w <= 0) and the share of all windows."""
    lab = (lambda w: w["T3"] >= 0.5 if np.isfinite(w["T3"]) else math.nan) if target == "T3" else \
        (lambda w: lock_ok(w, "f"))
    allw = [w for ws in tracks.values() for w in ws if np.isfinite(lab(w)) and np.isfinite(w.get(signal, np.nan))]
    rs = np.array([w["rhythm"] for w in allw])
    q = np.array([w[signal] for w in allw])
    ok = np.array([bool(lab(w)) for w in allw])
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


def pl_report(tracks: dict[str, list[dict]], allw: list[dict]) -> tuple[list[str], dict]:
    """Plan 4.11's refit judged by the pattern lock: the primary rows, the per-track AUROCs, the secondary rows (each
    signal against the lock, and against T3), the gates against the lock, and the refit maps (in-sample, all tracks)."""
    rows = refit_rows(tracks)
    L = ["## The trust maps refitted, judged by the pattern lock (plan 4.11; pre-registered 2026-12-09)", "",
         f"Windows: {len(allw)} on {len(tracks)} reviews; the fold's lock lost (PL_w <= 0) in "
         f"{np.nanmean([1 - lock_ok(w, 'f') for w in allw]):.3f} of the scored windows (f), "
         f"{np.nanmean([1 - lock_ok(w, 'u') for w in allw]):.3f} (u).", "",
         "PRIMARY (pre-registered): per track, the refit's within-track AUROC for the lock kept minus the compiled Q's; "
         "Holm over the 2 refits per reading"]
    for name, v in rows.items():
        L.append(f"  {name:9s} -> {v['reading']}")
        for r in READINGS:
            L.append(f"    PL_{r}: {V.line(v[r])}; two-sided p {v[r]['p_two_sided']}, Holm {f3(v['holm_' + r])}")
    ev = {r: pl_eval(tracks, PL_SIGNALS, r) for r in READINGS}
    L += ["", "PER TRACK: within-track AUROC for the lock kept (PL_f / PL_u)",
          f"{'track':28s} " + " ".join(f"{x:>15s}" for x in (COMPILED, "Q_min", "Q_min_pl")) + "  lost f"]
    for t, ws in tracks.items():
        cells = []
        for sig in (COMPILED, "Q_min", "Q_min_pl"):
            a, b = track_auroc(ws, sig, "f"), track_auroc(ws, sig, "u")
            cells.append(f"{f3(a):>7s}/{f3(b):>7s}")
        lost = np.nanmean([1 - lock_ok(w, "f") for w in ws])
        L.append(f"{t:28s} " + " ".join(cells) + f"  {lost:.3f}")
    L += ["", "SECONDARY: each signal against the lock (pooled AUROC, low-quartile failure ratio, tracks +/-)"]
    for r in READINGS:
        for e in ev[r]:
            L.append(f"  PL_{r} {e['signal']:13s} AUROC {f3(e['auroc'])}  low-q {f3(e['lowq_fail_ratio'])}  "
                     f"tracks {e['tracks_pos_neg'][0]}/{e['tracks_pos_neg'][1]} of {e['judgeable']}")
    t3 = C.evaluate([{"track": t, "windows": ws} for t, ws in tracks.items()], [COMPILED, "Q_min", "Q_min_pl"])
    L += ["", "SECONDARY: the same Q against T3 (the 12-03 label)"]
    for e in t3:
        L.append(f"  {e['signal']:13s} T3 AUROC {f3(e['T3_auroc'])}  tracks {e['T3_tracks_pos_neg'][0]}/"
                 f"{e['T3_tracks_pos_neg'][1]}  low-q {f3(e['T3_lowq_fail_ratio'])}")
    gates = {sig: gate_table(tracks, sig, "PL") for sig in (COMPILED, "Q_min", "Q_min_pl")}
    L += ["", "SECONDARY: what the trust feeds, the beat gate (4a, parked; beatgatetrust off): at rhythmStrength's open "
          "share, the share of open windows whose fold lost its lock"]
    for sig, gt in gates.items():
        for g in gt:
            L.append(f"  {sig:13s} {g['generator']:11s} open {g['rhythm']['open_share']}  lost when open: rhythm "
                     f"{g['rhythm']['wrong_when_open']}, {sig} {g[sig]['wrong_when_open']} (Q threshold {g['q_thr']})")
    maps = {}
    for target in ("T3", "PL"):
        y = labels_of(allw, target)
        for name in ("peak_wrap", "rep"):
            x = np.array([w.get(COMPONENTS[name], np.nan) for w in allw], float)
            maps[f"{name}_{target}"] = T.compress(T.pav_fit(x, y), x)
    L += ["", "The refit maps (all reviewed tracks, in-sample, 16 knots: x, y), a candidate only (nothing compiled "
          "changes):"]
    for name, (xs, ys) in maps.items():
        L.append(f"- {name}: x = {xs}")
        L.append(f"  y = {ys}")
    L.append("- the compiled maps (RhythmSignals.h): " + json.dumps(compiled_maps()))
    return L, {"primary": rows, "eval": ev, "eval_T3": t3, "gates": gates, "maps": maps}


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
    loto_q(tracks, "PL")
    add_compiled(tracks)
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
    pl_text, pl_json = pl_report(tracks, allw)
    lines += [""] + pl_text
    lines += [""] + HL.summary(LAG_CHECKS)
    text = "\n".join(lines)
    print("\n" + text)
    if a.json:
        a.json.write_text(json.dumps({"lag": {c.what: c.as_dict() for c in LAG_CHECKS}, "signals": ev, "gates": gates,
                                      "firmware_maps": final, "pattern_lock": pl_json,
                                      "windows": {s: ws for s, ws in tracks.items()}}, indent=1, default=float))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
