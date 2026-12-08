#!/usr/bin/env python3
"""The pattern lock study (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.26, "First use"): how well each predictor locks in
with the music's repetition, on every complete review at the time of the run (the corpus's `complete` flag:
drum_errors_study.reviewed), at the chip's own cycles, paired against the chip's fold. Reported only: nothing here
changes the chip.

Predictors, one per cycle call of the chip (rhythm_xref's trace), each placed as T3 places them (confidence_study.place
at report_start) and moved to the label clock by its known lag (harness_lag):

  fold          the chip's bass-flux fold (the pattern the tracker held at the cycle report), ONSET_S
  1x            S3's 1x memory from the chip's dump; empty where S3 is inactive or its cycle is more than 4% off the
                period (memory_fold_study.make_wrap), KICK_EVENT_S
  sfold_kicks   the fold's rules (memory_loss_study.fold_pattern) on the chip's kick events, gated as the chip: an event
                the kick evidence has rejected by the cycle call is left out (rhythm_xref.Rejections), KICK_EVENT_S
  sfold_onsets  the same on every un-biased candidate of the picker (upulse: the pattern bias shapes the picked onsets,
                R3), CANDIDATE_S
  sfold_snareD  the same on snare stage D's events, each known from its decision frame (snare_memory_study), CANDIDATE_S
  oracle        the same on the human anchors (the input ceiling, as memory_loss reads it for kicks), KICK_EVENT_S

The truth is the anchors (the human kicks and snares, deduplicated: confidence_study.pattern_anchors), the boundaries
the label breaks and the owner's reviewed section markers merged (lock_boundaries), every number the pattern lock
score's (confidence_study.pattern_lock), with NULL_DRAWS continuous rotations (SEED) as the chance level and rot-bins
beside it.

Pre-registered (4.26, never changed after seeing results): one primary row per candidate, PL at h = 1 against the fold,
on both readings (PL_f, PL_u); Holm over the 4 candidates per reading; a row reads gain or loss only if both readings
decide it. Everything else is a secondary row (BH q, never gain or loss) or a diagnostic.

Before anything is scored, every track's real predictor outputs go through the independent reference
(pattern_lock_ref.py) and must equal the mirror exactly (integers) or within 1e-12 (floats); --parity-only stops there.

    python tests/tracker/pattern_lock_study.py --harness build/tracker_harness [--json out.json] [--tracks a,b]
        [--parity-only]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import harness_lag as HL  # noqa: E402
import memory_fold_study as CC  # noqa: E402
import memory_loss_study as M  # noqa: E402
import pattern_lock_ref as R  # noqa: E402
import rhythm_xref as X  # noqa: E402
import s3_xref as SX  # noqa: E402
import snare_memory_study as SM  # noqa: E402
import snare_stage_a_study as SA  # noqa: E402
import snare_xref as SNX  # noqa: E402
import verdict as V  # noqa: E402

FPS = CC.FPS
FOLD = "fold"
CANDIDATES = ("1x", "sfold_kicks", "sfold_onsets", "sfold_snareD")   # the primary family (4 rows per reading)
ORACLE = "oracle"
PREDICTORS = (FOLD,) + CANDIDATES + (ORACLE,)
READINGS = ("f", "u")
PARITY_DRAWS = 2            # the null draws the parity check runs through the reference (it is slow, and exact)


# --- the predictions at the chip's cycles --------------------------------------------------------------------------


def local_fold(events_f: np.ndarray, start_f: float, period_f: float) -> np.ndarray:
    """The fold's rules (memory_loss_study.fold_pattern, fold_mask) at one cycle on the events known then (frames,
    audio clock): the train is built over the frames the fold can read (FOLD_BUFFER before the start), which gives the
    whole track's train's pattern (test_pattern_lock_study checks it) without rebuilding a track-long train per cycle."""
    off = max(0, int(math.floor(start_f)) - M.FOLD_BUFFER - 8)
    ev = np.asarray(events_f, float)
    ev = ev[(ev >= off - 1) & (ev <= start_f + 2)]
    x = M.impulse_train(ev - off, int(math.floor(start_f)) - off + 4)
    return M.fold_mask(M.fold_pattern(x, start_f - off, period_f))


def chip_masks(run: X.Run, s3: list[SX.Dump], streams: dict) -> dict[str, list[tuple[float, float, np.ndarray]]]:
    """Per predictor, one (start s, period s, bin mask) per cycle call (audio clock). streams: "kicks" (the chip's kick
    event frames), "onsets" (candidate frames), "snareD" ((frame, decision frame) pairs), "oracle" (anchor frames)."""
    rej = X.Rejections(run.decisions)
    kicks = np.asarray(streams["kicks"], float)
    out: dict = {p: [] for p in PREDICTORS}
    ci = 0
    for i, (kind, ins, _o) in enumerate(run.trace):
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        s = C.report_start(frame, back)
        start_f, p = s * FPS, period / FPS
        fold = CC.fold_at(run, ci, frame)
        fm = np.zeros(max(1, len(fold)), bool)
        fm[C.peaks(np.asarray(fold, float))] = True
        out[FOLD].append((s, p, fm))
        d = s3[ci]
        if d.frame != frame:
            raise ValueError(f"S3 dump {ci} at frame {d.frame}, the cycle call at {frame}")
        w = CC.make_wrap(frame, period, d.nb, d.cycle, (d.s3a, d.s3b), back=back) if d.active else None
        out["1x"].append((s, p, w.preds["1x"][1] if w is not None else np.zeros(max(1, d.nb), bool)))
        gone = rej.upto(i)
        kk = kicks[~np.isin(kicks, np.asarray(sorted(gone), float))] if gone else kicks
        out["sfold_kicks"].append((s, p, local_fold(kk, start_f, period)))
        out["sfold_onsets"].append((s, p, local_fold(streams["onsets"], start_f, period)))
        out["sfold_snareD"].append((s, p, local_fold(np.asarray(SM.causal_events(streams["snareD"], frame), float),
                                                      start_f, period)))
        out[ORACLE].append((s, p, local_fold(streams["oracle"], start_f, period)))
        ci += 1
    if ci != len(s3):
        raise ValueError(f"{ci} cycle calls, {len(s3)} S3 dump lines")
    return out


def lock_cycles(masks: list[tuple[float, float, np.ndarray]], lag: float) -> list:
    """A predictor's cycles on the label clock: (start, period s, predicted times, bins)."""
    out = []
    for s, p, m in masks:
        s0 = s - lag
        out.append((s0, p, C.place(s0, p, np.flatnonzero(m), len(m)), len(m)))
    return out


def phases(cyc: list, fn=None, draws: int = C.NULL_DRAWS) -> list:
    rng = np.random.default_rng(C.SEED)
    return [(fn or C.null_phases)(cyc, rng) for _ in range(draws)]


# --- parity on the real outputs ------------------------------------------------------------------------------------


def parity(cycles: dict, anchors: C.Anchors, kicks, snares, breaks, owner, starts, end) -> int:
    """The mirror against the reference on one track's real outputs: the anchors, the boundaries, and every
    predictor's pattern lock at h = 1 and 2 with PARITY_DRAWS draws. Raises AssertionError on the first difference;
    returns the comparisons made."""
    from test_pattern_lock_parity import ref_cycles, same
    ra = R.anchors(list(kicks), list(snares))
    same([(t, k, s) for t, k, s in zip(anchors.t, anchors.kick, anchors.snare)], ra, "anchors")
    same([tuple(b) for b in C.lock_boundaries(breaks, owner)], R.boundaries(breaks, owner), "boundaries")
    bt = [b.t for b in C.lock_boundaries(breaks, owner)]
    at = [x[0] for x in ra]
    n = 2
    for name, cyc in cycles.items():
        ph = phases(cyc, draws=PARITY_DRAWS)
        for h in (1, 2):
            same(C.pattern_lock(cyc, at, bt, starts, end, h, ph),
                 R.pattern_lock(ref_cycles(cyc), at, bt, starts, end, h, ph), f"{name} h{h}")
            n += 1
    return n


# --- one track's scores --------------------------------------------------------------------------------------------


def mmean(v, m: np.ndarray | None = None) -> float | None:
    a = np.asarray(v, float)
    if m is not None:
        a = a[m[: len(a)]]
    a = a[np.isfinite(a)]
    return round(float(a.mean()), 4) if len(a) else None


def steady_mask(starts: list[float], anchors_t: np.ndarray, boundaries_t: list[float], end: float) -> np.ndarray:
    """The windows away from every boundary: none overlapping [the last anchor before the entry, the entry + its cap]
    (relock's cap: the next boundary, the end or TAU_CAP_S)."""
    at = np.asarray(anchors_t, float)
    m = np.ones(len(starts), bool)
    bt = sorted(boundaries_t)
    for b in bt:
        i0 = int(np.searchsorted(at, b, side="left"))
        if i0 >= len(at):
            continue
        a0 = float(at[i0])
        g0 = float(at[i0 - 1]) if i0 > 0 else 0.0
        nxt = next((x for x in bt if x > a0), np.inf)
        g1 = min(nxt, end, a0 + C.TAU_CAP_S)
        for k, w0 in enumerate(starts):
            if w0 < g1 and w0 + C.WIN_S > g0:
                m[k] = False
    return m


def class_hits(anchors: C.Anchors, real: dict) -> dict:
    """The matched share of the in-span anchors by class: kick only, snare only, both."""
    ins, mat = np.asarray(real["inside"], bool), np.asarray(real["matched"], bool)
    out = {}
    for name, sel in (("kick", anchors.kick & ~anchors.snare), ("snare", anchors.snare & ~anchors.kick),
                      ("both", anchors.kick & anchors.snare)):
        n = int((sel & ins).sum())
        out[name] = round(float((sel & ins & mat).sum()) / n, 4) if n else None
    return out


def score_track(cycles: dict, anchors: C.Anchors, bnd: list, kicks: np.ndarray, snares: np.ndarray, starts: list,
                end: float, beat_s: float, origin_s: float) -> dict:
    """Every predictor's numbers on one track. cycles: predictor -> lock_cycles (label clock). kicks, snares: the
    human hits after warm-up (T3, T3s)."""
    bt = [b.t for b in bnd]
    w_e = C.anchors_per_bar(anchors.t, beat_s, origin_s)
    entries = [r["entry"] for r in C.relock(anchors.t, np.ones(len(anchors.t), bool), np.ones(len(anchors.t), bool),
                                            [], bt, end) if r is not None]
    weights = {"wE": C.entry_weights(anchors.t, entries, w_e) if math.isfinite(w_e) else None,
               "w8": C.entry_weights(anchors.t, entries, C.W_E_FIXED)}
    steady = steady_mask(starts, anchors.t, bt, end)
    per: dict = {}
    for p, cyc in cycles.items():
        ph = phases(cyc)
        res = {h: C.pattern_lock(cyc, anchors.t, bt, starts, end, h, ph) for h in C.HORIZONS}
        rb = C.pattern_lock(cyc, anchors.t, bt, starts, end, 1, phases(cyc, C.bin_phases))
        r1 = res[1]
        pred, span = r1["pred"], r1["span"]
        t3 = C.t3_windows(pred, span, kicks, starts)[0]
        t3s = C.t3_windows(pred, span, snares, starts)[0]
        wrows = {}
        for wn, w in weights.items():
            if w is not None:
                rw = C.pattern_lock(cyc, anchors.t, bt, starts, end, 1, ph, weights=w)
                wrows[wn] = {r: list(rw[f"PL_{r}"]) for r in READINGS}
        real = r1["real"]
        nulls = r1["relock_null"]
        per[p] = {
            "PL": {r: {h: list(res[h][f"PL_{r}"]) for h in C.HORIZONS} for r in READINGS},
            "F": {r: list(r1["real"][f"F_{r}"]) for r in READINGS},
            "rotbins": {r: list(np.asarray(r1["real"][f"F_{r}"], float) - np.asarray(rb[f"F0_{r}"], float))
                        for r in READINGS},
            "weighted": wrows,
            "T3": list(t3), "T3s": list(t3s),
            "relock": [None if x is None else
                       {**x, "t": b.t, "sources": list(b.sources), "type": b.type,
                        "null_tau": mmean([n[k]["tau"] for n in nulls if n[k] is not None])}
                       for k, (x, b) in enumerate(zip(r1["relock"], bnd))],
            "tau_k": {k: [None if x is None else x["tau"]
                          for x in C.relock(anchors.t, real["inside"], real["matched"], real["unmatched"], bt, end, k)]
                      for k in C.LOCK_KS},
            "lock_share": r1["lock_share"],
            "break": r1["break"],
            "classes": class_hits(anchors, real),
            "empty_cycles": round(float(np.mean([len(c[2]) == 0 for c in cyc])), 4) if cyc else None,
        }
    return {"per": per, "steady": steady.tolist(), "w_E": w_e, "n_anchors": int(len(anchors.t))}


def track_rows(sc: dict) -> dict:
    """One track's per-predictor means on the windows each predictor shares with the fold (common to every horizon
    and reading's own set: verdict.shared), with the fold's on the same windows."""
    per, steady = sc["per"], np.asarray(sc["steady"], bool)
    out: dict = {}
    for p in PREDICTORS:
        if p == FOLD:
            continue
        row: dict = {}
        for r in READINGS:
            sh = V.shared({"p": per[p]["PL"][r], "fold": per[FOLD]["PL"][r]})
            for h in C.HORIZONS:
                row[f"PL_{r}_h{h}"] = (mmean(sh["p"][h]), mmean(sh["fold"][h]))
            row[f"steady_{r}"] = (mmean(sh["p"][1], steady), mmean(sh["fold"][1], steady))
            rb = V.shared({"p": per[p]["rotbins"][r], "fold": per[FOLD]["rotbins"][r]})
            row[f"rotbins_{r}"] = (mmean(rb["p"]), mmean(rb["fold"]))
            for wn in ("wE", "w8"):
                if wn in per[p]["weighted"] and wn in per[FOLD]["weighted"]:
                    ws = V.shared({"p": per[p]["weighted"][wn][r], "fold": per[FOLD]["weighted"][wn][r]})
                    row[f"{wn}_{r}"] = (mmean(ws["p"]), mmean(ws["fold"]))
        for key in ("T3", "T3s"):
            sh = V.shared({"p": per[p][key], "fold": per[FOLD][key]})
            row[key] = (mmean(sh["p"]), mmean(sh["fold"]))
        ls_p, ls_f = per[p]["lock_share"], per[FOLD]["lock_share"]
        row["lock_share"] = (ls_p[0] / ls_p[1] if ls_p[1] else None, ls_f[0] / ls_f[1] if ls_f[1] else None)
        bp, bf = per[p]["break"], per[FOLD]["break"]
        row["break_rate"] = (bp[0] / bp[1] if bp[1] else None, bf[0] / bf[1] if bf[1] else None)
        out[p] = row
    return out


def boundary_rows(per: dict, p: str) -> list[dict]:
    """Per boundary with an entry: the predictor's and the fold's tau, lock and entry hit."""
    out = []
    for x, f in zip(per[p]["relock"], per[FOLD]["relock"]):
        if x is None or f is None:
            continue
        out.append({"t": x["t"], "sources": x["sources"], "type": x["type"], "tau": x["tau"], "tau_fold": f["tau"],
                    "locked": x["locked"], "hit": x["entry_hit"], "hit_fold": f["entry_hit"]})
    return out


# --- one review ----------------------------------------------------------------------------------------------------


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path, parity_only: bool = False) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    s3d, sn = d / "s3dump.csv", d / "snare.csv"
    files = X.harness(exe, pcm, d, [f"--s3-dump={s3d}", f"--snare-dump={sn}"], fps=fps)
    run = X.load(files)
    end_a = float(len(run.f_rows)) / FPS
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)]
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end_a], float)
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end_a], float)
    kchk = HL.known(kick_ev[kick_ev / FPS >= WARMUP_S] / FPS, kicks, end_a - WARMUP_S, HL.KICK_EVENT_S,
                    f"{stem} kick events")
    klag = kchk.lag_s
    lags = {FOLD: HL.ONSET_S, "1x": klag, "sfold_kicks": klag, "sfold_onsets": HL.CANDIDATE_S,
            "sfold_snareD": HL.CANDIDATE_S, ORACLE: klag}
    anchors = C.pattern_anchors(labels.kicks, labels.snares)
    fr = run.frames
    streams = {"kicks": np.asarray(kick_ev, float),
               "onsets": np.asarray(fr["sframe"], float)[SA.candidate_frames(fr["upulse"])],
               "snareD": SM.chip_events(SNX.read_dump(sn)),
               "oracle": (anchors.t + klag) * FPS}
    masks = chip_masks(run, SX.read_dump(s3d), streams)
    end = end_a - max(lags.values())
    starts = C.span_window_starts(end)
    cycles = {p: lock_cycles(masks[p], lags[p]) for p in PREDICTORS}
    breaks = C.label_breaks(labels.kicks)
    owner = C.owner_markers(CORPUS, stem)
    bnd = C.lock_boundaries(breaks, owner or [])
    n_par = parity(cycles, anchors, labels.kicks, labels.snares, breaks, owner or [], starts, end)
    for p in list(files.values()) + [s3d, sn, pcm]:
        Path(p).unlink(missing_ok=True)
    head = {"track": stem, "parity": n_par, "lag_kick_events": kchk.as_dict(), "end": round(end, 3),
            "boundaries": [{"t": b.t, "sources": list(b.sources), "type": b.type} for b in bnd],
            "sections_reviewed": owner is not None}
    if parity_only:
        return head
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end_a)
    sc = score_track(cycles, anchors, bnd, kicks, snares, starts, end, g["beat_s"], g["origin_s"])
    fotf = C.four_on_the_floor(labels.kicks, g["beat_s"], g["origin_s"])
    return {**head, "bpm": g["bpm"], "four_on_the_floor": {"share": round(fotf[0], 3), "flag": fotf[1]},
            "w_E": sc["w_E"], "n_anchors": sc["n_anchors"], "rows": track_rows(sc),
            "boundary_rows": {p: boundary_rows(sc["per"], p) for p in PREDICTORS if p != FOLD},
            "tau_k": {p: {k: sc["per"][p]["tau_k"][k] for k in C.LOCK_KS} for p in PREDICTORS},
            "classes": {p: sc["per"][p]["classes"] for p in PREDICTORS},
            "empty_cycles": {p: sc["per"][p]["empty_cycles"] for p in PREDICTORS},
            "F": {p: {r: mmean(sc["per"][p]["F"][r]) for r in READINGS} for p in PREDICTORS}}


# --- the report ----------------------------------------------------------------------------------------------------


def deltas(rows: list[dict], p: str, key: str) -> dict:
    """{track: predictor - fold} of one row key (None where either is missing)."""
    out = {}
    for t in rows:
        a, b = t["rows"][p].get(key, (None, None))
        out[t["track"]] = None if a is None or b is None else a - b
    return out


def boundary_deltas(rows: list[dict], p: str, key: str) -> dict:
    """{track@t: predictor - fold} per boundary: tau, or the entry hit (1/0)."""
    out = {}
    for t in rows:
        for b in t["boundary_rows"][p]:
            if key == "tau":
                out[f"{t['track']}@{b['t']:.2f}"] = b["tau"] - b["tau_fold"]
            else:
                out[f"{t['track']}@{b['t']:.2f}"] = float(b["hit"]) - float(b["hit_fold"])
    return out


SECONDARY_KEYS = ["PL_{r}_h2", "PL_{r}_h4", "steady_{r}", "rotbins_{r}", "wE_{r}", "w8_{r}"]
SECONDARY_PLAIN = ["T3", "T3s", "lock_share", "break_rate"]


def primary(rows: list[dict]) -> dict:
    """The pre-registered rows: per candidate, PL at h = 1 against the fold on both readings, Holm per reading."""
    s = {r: {c: V.summarize(deltas(rows, c, f"PL_{r}_h1")) for c in CANDIDATES} for r in READINGS}
    adj = {r: V.holm({c: s[r][c]["p_two_sided"] for c in CANDIDATES}) for r in READINGS}
    return {c: {"f": s["f"][c], "u": s["u"][c], "holm_f": adj["f"][c], "holm_u": adj["u"][c],
                "reading": V.primary_reading(s["f"][c], s["u"][c], adj["f"][c], adj["u"][c])} for c in CANDIDATES}


def secondary(rows: list[dict]) -> dict:
    """Every pre-specified secondary row, BH q over all of them; the oracle's h = 1 rows are secondary too."""
    rs: dict = {}
    for p in CANDIDATES + (ORACLE,):
        keys = [k.format(r=r) for k in SECONDARY_KEYS for r in READINGS] + SECONDARY_PLAIN
        if p == ORACLE:
            keys = [f"PL_{r}_h1" for r in READINGS] + keys
        for k in keys:
            rs[f"{p} {k}"] = V.summarize(deltas(rows, p, k))
        rs[f"{p} tau"] = V.summarize(boundary_deltas(rows, p, "tau"))
        rs[f"{p} H_E"] = V.summarize(boundary_deltas(rows, p, "hit"))
    q = V.bh({k: s["p_two_sided"] for k, s in rs.items()})
    return {k: {"s": s, "q": q[k], "reading": V.secondary_reading(s, q[k])} for k, s in rs.items()}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.3f}"


def report(rows: list[dict]) -> str:
    L: list[str] = []
    L.append(f"PATTERN LOCK (plan 4.26): {len(rows)} complete reviews, PL = F - F0 at the chip's cycles, paired "
             "against the chip's fold on shared windows")
    L.append("")
    L.append("PER TRACK: PL_f h1 / PL_u h1 (each predictor's on its windows shared with the fold; the fold's beside)")
    L.append(f"{'track':28s} " + " ".join(f"{p:>17s}" for p in PREDICTORS if p != FOLD) + "   fold   4otf  bnd")
    for t in rows:
        cells = []
        for p in PREDICTORS:
            if p == FOLD:
                continue
            a = t["rows"][p]["PL_f_h1"][0]
            b = t["rows"][p]["PL_u_h1"][0]
            cells.append(f"{f3(a):>8s}/{f3(b):>8s}")
        fold = t["rows"]["1x"]["PL_f_h1"][1]
        L.append(f"{t['track']:28s} " + " ".join(cells) + f" {f3(fold):>7s} {'Y' if t['four_on_the_floor']['flag'] else '-':>5s}"
                 f" {len(t['boundaries']):>4d}")
    L.append("")
    pr = primary(rows)
    L.append("PRIMARY (pre-registered): PL at h = 1 minus the fold's, per candidate; Holm over the 4 per reading")
    for c, v in pr.items():
        L.append(f"  {c:14s} -> {v['reading']}")
        L.append(f"    PL_f: {V.line(v['f'])}; two-sided p {v['f']['p_two_sided']}, Holm {f3(v['holm_f'])}")
        L.append(f"    PL_u: {V.line(v['u'])}; two-sided p {v['u']['p_two_sided']}, Holm {f3(v['holm_u'])}")
        agree = sum(1 for t in rows if None not in (deltas([t], c, "PL_f_h1")[t["track"]],
                                                     deltas([t], c, "PL_u_h1")[t["track"]])
                    and np.sign(deltas([t], c, "PL_f_h1")[t["track"]]) == np.sign(deltas([t], c, "PL_u_h1")[t["track"]]))
        L.append(f"    PL_f and PL_u agree in sign on {agree} of {len(rows)} tracks")
    L.append("")
    L.append("SECONDARY (BH q over all rows; never gain or loss)")
    for k, v in secondary(rows).items():
        L.append(f"  {k:32s} mean {f3(v['s']['mean'])} n {v['s']['n']:3d}  {v['reading']}")
    L.append("")
    L.append("DIAGNOSTICS")
    L.append("  re-lock per boundary source (mean tau s, locked share, entry hit share; the fold's tau beside):")
    for p in PREDICTORS:
        if p == FOLD:
            continue
        for src in ("label", "owner"):
            bs = [b for t in rows for b in t["boundary_rows"][p] if src in b["sources"]]
            if not bs:
                L.append(f"    {p:14s} {src:6s} no boundaries")
                continue
            L.append(f"    {p:14s} {src:6s} n {len(bs):3d}  tau {np.mean([b['tau'] for b in bs]):6.2f} "
                     f"(fold {np.mean([b['tau_fold'] for b in bs]):6.2f})  locked {np.mean([b['locked'] for b in bs]):.2f}"
                     f"  H_E {np.mean([b['hit'] for b in bs]):.2f} (fold {np.mean([b['hit_fold'] for b in bs]):.2f})")
        drops = [b for t in rows for b in t["boundary_rows"][p] if b["type"] == "drop"]
        L.append(f"    {p:14s} drops: {len(drops)}" + (f", entry hit {np.mean([b['hit'] for b in drops]):.2f}"
                                                         if drops else ""))
    L.append("  re-lock tau by K (mean over boundaries with an entry):")
    for p in PREDICTORS:
        ks = []
        for k in C.LOCK_KS:
            v = [x for t in rows for x in t["tau_k"][p][k] if x is not None]
            ks.append(f"K={k} {np.mean(v):.2f}" if v else f"K={k} -")
        L.append(f"    {p:14s} " + "  ".join(ks))
    L.append("  matched share of the anchors by class (kick only / snare only / both), mean over tracks:")
    for p in PREDICTORS:
        cl = []
        for name in ("kick", "snare", "both"):
            v = [t["classes"][p][name] for t in rows if t["classes"][p][name] is not None]
            cl.append(f"{name} {np.mean(v):.3f}" if v else f"{name} -")
        L.append(f"    {p:14s} " + "  ".join(cl))
    L.append("  where the lock is lost (steady-state PL_f h1, the oracle beside; tau and H_E above):")
    for t in rows:
        o = t["rows"][ORACLE]["steady_f"]
        L.append(f"    {t['track']:28s} oracle {f3(o[0])} fold {f3(o[1])}  " + "  ".join(
            f"{c} {f3(t['rows'][c]['steady_f'][0])}" for c in CANDIDATES))
    L.append("  PL high and T3 low (PL_f h1 above the fold's, T3 below it):")
    for c in CANDIDATES:
        hit = [t["track"] for t in rows if None not in (*t["rows"][c]["PL_f_h1"], *t["rows"][c]["T3"])
               and t["rows"][c]["PL_f_h1"][0] > t["rows"][c]["PL_f_h1"][1] and t["rows"][c]["T3"][0] < t["rows"][c]["T3"][1]]
        L.append(f"    {c:14s} {', '.join(hit) if hit else 'none'}")
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tracks", default="", help="comma-separated stems (default: every complete review)")
    ap.add_argument("--parity-only", action="store_true",
                    help="run the mirror against the reference on every track's real outputs, and score nothing")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = [s for s in a.tracks.split(",") if s] or list(reviewed())
    print(f"tracks: {len(stems)} ({', '.join(stems)})", flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for stem in stems:
            rows.append(study_track(stem, a.harness, a.fps, ffmpeg, Path(tmp), a.parity_only))
            print(json.dumps({k: v for k, v in rows[-1].items() if k in ("track", "parity", "boundaries")},
                             default=str), flush=True)
    if a.parity_only:
        text = f"PARITY: the mirror equals the reference on {len(rows)} tracks ({sum(r['parity'] for r in rows)} " \
               "comparisons); nothing scored"
    else:
        text = report(rows)
    print()
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
