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
score's (confidence_study.pattern_lock): F summed over a track's windows (micro), NULL_DRAWS rot-16ths draws (SEED) on
the music's 16ths (track_grid on the human labels) as the chance level, rot-bins and the continuous phase beside it as
diagnostics, the owner's minor hits as don't-care (confidence_study.minor_hits; empty, and said so, until the corpus
has them).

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


def one_x(d: SX.Dump, frame: int, back: float, period: float) -> np.ndarray:
    """The 1x's bins for the coming cycle from S3's counts after the cycle call (the chip's --s3-dump, or the mirror's
    in 4b's what-if, slot_seed_whatif): none while S3 is off or its cycle isn't this one."""
    w = CC.make_wrap(frame, period, d.nb, d.cycle, (d.s3a, d.s3b), back=back) if d.active else None
    return w.preds["1x"][1] if w is not None else np.zeros(max(1, d.nb), bool)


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
        out["1x"].append((s, p, one_x(d, frame, back, period)))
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


SAME_ACCENT_S = 0.050      # AudioTracker counts an accent once: no report within this of the last one (PhaseClock)


def cycle_order(starts: list[float]) -> dict:
    """The chip's cycle reports (starts s, in report order) that start before their predecessor, or within
    SAME_ACCENT_S after it: the accent counted again, as a snap to another period did until 2026-12-09 (#431). They are
    scored as reported, as T3 reads the tracker's cycles (plan 4.26, "Cycles in report order"); counted here so a
    regression shows."""
    where = []
    for i in range(1, len(starts)):
        d = starts[i] - starts[i - 1]
        if d <= SAME_ACCENT_S:
            where.append({"cycle": i, "t": round(starts[i], 4), "dt_ms": round(1000 * d, 2)})
    return {"before": sum(w["dt_ms"] < 0 for w in where), "within_50ms": sum(w["dt_ms"] >= 0 for w in where),
            "where": where}


def lock_cycles(masks: list[tuple[float, float, np.ndarray]], lag: float) -> list:
    """A predictor's cycles on the label clock: (start, period s, predicted times, bins)."""
    out = []
    for s, p, m in masks:
        s0 = s - lag
        out.append((s0, p, C.place(s0, p, np.flatnonzero(m), len(m)), len(m)))
    return out


NULLS = ("rot16", "rotbins", "continuous")     # the deciding null first; the others are diagnostics


def phases(cyc: list, q: float, null: str = "rot16", draws: int = C.NULL_DRAWS) -> list:
    """The chance level's draws (SEED) for one predictor: rot-16ths on the music's 16ths q (C.deciding_phases, every
    row), or a diagnostic null: the predictor's own bins (rot-bins) or the continuous phase."""
    rng = np.random.default_rng(C.SEED)
    if null == "rot16":
        return [C.deciding_phases(cyc, rng, q) for _ in range(draws)]
    fn = {"rotbins": C.bin_phases, "continuous": C.null_phases}[null]
    return [fn(cyc, rng) for _ in range(draws)]


# --- parity on the real outputs ------------------------------------------------------------------------------------


def parity(cycles: dict, anchors: C.Anchors, kicks, snares, breaks, owner, starts, end, q: float,
           minor=None) -> int:
    """The mirror against the reference on one track's real outputs: the anchors, the boundaries, and every
    predictor's pattern lock (its micro F included) at h = 1 and 2 with PARITY_DRAWS rot-16ths draws and the minor
    hits as don't-care. Raises AssertionError on the first difference; returns the comparisons made."""
    from test_pattern_lock_parity import ref_cycles, same
    ra = R.anchors(list(kicks), list(snares))
    same([(t, k, s) for t, k, s in zip(anchors.t, anchors.kick, anchors.snare)], ra, "anchors")
    same([tuple(b) for b in C.lock_boundaries(breaks, owner)], R.boundaries(breaks, owner), "boundaries")
    bt = [b.t for b in C.lock_boundaries(breaks, owner)]
    at = [x[0] for x in ra]
    n = 2
    for name, cyc in cycles.items():
        ph = phases(cyc, q, draws=PARITY_DRAWS)
        dc = None if minor is None or len(minor) == 0 else [float(x) for x in minor]
        for h in (1, 2):
            same(C.pattern_lock(cyc, at, bt, starts, end, h, ph, dontcare=dc),
                 R.pattern_lock(ref_cycles(cyc), at, bt, starts, end, h, ph, dontcare=dc), f"{name} h{h}")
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


def num(x) -> float | None:
    return round(float(x), 4) if x is not None and math.isfinite(x) else None


def minor_rate(res: dict) -> float | None:
    """The share of a predictor's in-span predictions that land on a minor hit (matched to the don't-care set, not to
    an anchor): a diagnostic, lower is better (owner, 2026-12-08)."""
    pred, (s0, s1) = np.asarray(res["pred"], float), res["span"]
    n = int(((pred >= s0) & (pred <= s1)).sum())
    return round(len(res["real"]["ignored"]) / n, 4) if n else None


def score_track(cycles: dict, anchors: C.Anchors, bnd: list, kicks: np.ndarray, snares: np.ndarray, starts: list,
                end: float, grid: dict, minor=None, predictors: tuple | None = None) -> dict:
    """Every predictor's numbers on one track, its rows against the fold included (track_rows). cycles: predictor ->
    lock_cycles (label clock). kicks, snares: the human hits after warm-up (T3, T3s). grid: track_grid (beat_s:
    rot-16ths' 16th is beat_s / 4). minor: the minor hits (don't-care), or None."""
    bt = [b.t for b in bnd]
    q = grid["beat_s"] / 4
    dc = None if minor is None or len(minor) == 0 else np.asarray(minor, float)
    w_e = C.anchors_per_bar(anchors.t, grid["beat_s"], grid["origin_s"])
    entries = [r["entry"] for r in C.relock(anchors.t, np.ones(len(anchors.t), bool), np.ones(len(anchors.t), bool),
                                            [], bt, end) if r is not None]
    weights = {"wE": C.entry_weights(anchors.t, entries, w_e) if math.isfinite(w_e) else None,
               "w8": C.entry_weights(anchors.t, entries, C.W_E_FIXED)}
    steady = steady_mask(starts, anchors.t, bt, end)
    per: dict = {}
    full: dict = {}
    for p, cyc in cycles.items():
        ph = phases(cyc, q)
        res = {h: C.pattern_lock(cyc, anchors.t, bt, starts, end, h, ph, dontcare=dc) for h in C.HORIZONS}
        diag = {n: C.pattern_lock(cyc, anchors.t, bt, starts, end, 1, phases(cyc, q, n), dontcare=dc)
                for n in NULLS[1:]}
        wres = {wn: C.pattern_lock(cyc, anchors.t, bt, starts, end, 1, ph, weights=w, dontcare=dc)
                for wn, w in weights.items() if w is not None}
        full[p] = {"res": res, "diag": diag, "weighted": wres}
        r1 = res[1]
        pred, span = r1["pred"], r1["span"]
        real = r1["real"]
        nulls = r1["relock_null"]
        per[p] = {
            "T3": list(C.t3_windows(pred, span, kicks, starts)[0]),
            "T3s": list(C.t3_windows(pred, span, snares, starts)[0]),
            "own": {n: {r: num((r1 if n == "rot16" else diag[n])["micro"][r]["PL"]) for r in READINGS} for n in NULLS},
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
            "minor": minor_rate(r1) if dc is not None else None,
            "F": {r: num(r1["micro"][r]["F"]) for r in READINGS},
            "empty_cycles": round(float(np.mean([len(c[2]) == 0 for c in cyc])), 4) if cyc else None,
        }
    return {"per": per, "rows": track_rows(full, per, steady, predictors), "steady": steady.tolist(), "w_E": w_e,
            "n_anchors": int(len(anchors.t)),
            "win_F": {p: [float(x) for x in full[p]["res"][1]["real"]["F_f"]] for p in full}}


def track_rows(full: dict, per: dict, steady: np.ndarray, predictors: tuple | None = None) -> dict:
    """Per predictor against the fold: (predictor, fold) per row, each the micro PL over the windows both score
    (C.pair_micro: every prediction in them counts, wherever the other predicts), under rot-16ths; the steady windows
    alone; the diagnostic nulls; the entry-weighted rows. T3 and T3s (unchanged: per-window means on the windows both
    score finitely, verdict.shared)."""
    out: dict = {}
    fold = full[FOLD]
    for p in (PREDICTORS if predictors is None else predictors):
        if p == FOLD:
            continue
        mine = full[p]
        row: dict = {}
        for h in C.HORIZONS:
            pm = C.pair_micro(mine["res"][h], fold["res"][h])
            for r in READINGS:
                row[f"PL_{r}_h{h}"] = tuple(num(x) for x in pm[r])
        pm = C.pair_micro(mine["res"][1], fold["res"][1], steady)
        for r in READINGS:
            row[f"steady_{r}"] = tuple(num(x) for x in pm[r])
        for n in NULLS[1:]:
            pm = C.pair_micro(mine["diag"][n], fold["diag"][n])
            for r in READINGS:
                row[f"{n}_{r}"] = tuple(num(x) for x in pm[r])
        for wn in ("wE", "w8"):
            if wn in mine["weighted"] and wn in fold["weighted"]:
                pm = C.pair_micro(mine["weighted"][wn], fold["weighted"][wn])
                for r in READINGS:
                    row[f"{wn}_{r}"] = tuple(num(x) for x in pm[r])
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
    # the music's grid from the human kicks and snares: rot-16ths rotates by its 16th (beat_s / 4)
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end_a)
    q = g["beat_s"] / 4
    minor, minor_src = C.minor_hits(labels)
    n_par = parity(cycles, anchors, labels.kicks, labels.snares, breaks, owner or [], starts, end, q, minor)
    for p in list(files.values()) + [s3d, sn, pcm]:
        Path(p).unlink(missing_ok=True)
    wraps = [C.wrap_remainder(c[1], q) * 1000 for c in cycles[FOLD]]
    head = {"track": stem, "parity": n_par, "cycle_order": cycle_order([c[0] for c in masks[FOLD]]),
            "lag_kick_events": kchk.as_dict(), "end": round(end, 3),
            "boundaries": [{"t": b.t, "sources": list(b.sources), "type": b.type} for b in bnd],
            "sections_reviewed": owner is not None,
            "grid": {"source": "human labels (blinky_scoring.adtof_refine.track_grid)", "bpm": g["bpm"],
                     "fit_within_12ms": g["fit_within_12ms"],
                     "residual_ms_median": g.get("fit_residual_ms_median"),
                     "poor_fit": bool(g["fit_within_12ms"] < C.GRID_FIT_FLAG)},
            "wrap_remainder_ms": {"median": round(float(np.median(wraps)), 1) if wraps else None,
                                  "max": round(float(np.max(wraps)), 1) if wraps else None},
            "minor": {"source": minor_src, "n": int(len(minor))}}
    if parity_only:
        return head
    sc = score_track(cycles, anchors, bnd, kicks, snares, starts, end, g, minor)
    fotf = C.four_on_the_floor(labels.kicks, g["beat_s"], g["origin_s"])
    return {**head, "bpm": g["bpm"], "four_on_the_floor": {"share": round(fotf[0], 3), "flag": fotf[1]},
            "w_E": sc["w_E"], "n_anchors": sc["n_anchors"], "rows": sc["rows"],
            "boundary_rows": {p: boundary_rows(sc["per"], p) for p in PREDICTORS if p != FOLD},
            "tau_k": {p: {k: sc["per"][p]["tau_k"][k] for k in C.LOCK_KS} for p in PREDICTORS},
            "classes": {p: sc["per"][p]["classes"] for p in PREDICTORS},
            "empty_cycles": {p: sc["per"][p]["empty_cycles"] for p in PREDICTORS},
            "own": {p: sc["per"][p]["own"] for p in PREDICTORS},
            "minor_rate": {p: sc["per"][p]["minor"] for p in PREDICTORS},
            "F": {p: sc["per"][p]["F"] for p in PREDICTORS}}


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


# the plan's pre-specified secondary rows (4.26, "Multiple comparisons"): PL at h = 2 and 4, the entry-weighted
# rows, T3, T3s, the lock share, tau and H_E. The steady windows, the diagnostic nulls (rot-bins, continuous) and the
# break predictions are diagnostics, outside the BH family.
SECONDARY_KEYS = ["PL_{r}_h2", "PL_{r}_h4", "wE_{r}", "w8_{r}"]
SECONDARY_PLAIN = ["T3", "T3s", "lock_share"]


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


def order_line(rows: list[dict]) -> str:
    """The cycle reports out of order (cycle_order), over the tracks."""
    b = sum(t["cycle_order"]["before"] for t in rows)
    n = sum(t["cycle_order"]["within_50ms"] for t in rows)
    on = [f"{t['track']} {t['cycle_order']['before']}/{t['cycle_order']['within_50ms']}" for t in rows
          if t["cycle_order"]["where"]]
    return (f"CYCLE ORDER: {b} of the chip's cycle reports start before their predecessor and {n} within 50 ms after "
            f"it, on {len(on)} of {len(rows)} tracks" + (f" (before/within: {', '.join(on)})" if on else "") +
            "; scored as reported (plan 4.26, \"Cycles in report order\")")


def report(rows: list[dict]) -> str:
    L: list[str] = []
    L.append(f"PATTERN LOCK (plan 4.26): {len(rows)} complete reviews, PL = F - F0 at the chip's cycles (F summed "
             "over a track's windows; F0 under rot-16ths), paired against the chip's fold on the windows both score")
    L.append("")
    L.append("PER TRACK: the grid rot-16ths rotates by (track_grid on the human labels: share of the kicks and snares "
             f"within 12 ms of its 16ths, POOR below {C.GRID_FIT_FLAG}), |P - n q| of the chip's cycles (ms, median / "
             "max) and the minor hits (the don't-care set)")
    for t in rows:
        g, w, mn = t["grid"], t["wrap_remainder_ms"], t["minor"]
        L.append(f"  {t['track']:28s} {g['bpm']:7.2f} BPM  fit {g['fit_within_12ms']:.3f}"
                 f"{'  POOR' if g['poor_fit'] else '      '}  wrap {w['median']} / {w['max']} ms  "
                 f"minor {mn['n']} ({mn['source']})")
    L.append(order_line(rows))
    L.append("")
    L.append("PER TRACK: PL_f h1 / PL_u h1 (each predictor's on its windows shared with the fold; beside, the fold's "
             "own PL_f h1 on all its windows)")
    L.append(f"{'track':28s} " + " ".join(f"{p:>17s}" for p in PREDICTORS if p != FOLD) + "   fold   4otf  bnd")
    for t in rows:
        cells = []
        for p in PREDICTORS:
            if p == FOLD:
                continue
            a = t["rows"][p]["PL_f_h1"][0]
            b = t["rows"][p]["PL_u_h1"][0]
            cells.append(f"{f3(a):>8s}/{f3(b):>8s}")
        fold = t["own"][FOLD]["rot16"]["f"]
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
        nf = [t for t in rows if not t["four_on_the_floor"]["flag"]]
        for r in READINGS:
            d = [x for x in deltas(nf, c, f"PL_{r}_h1").values() if x is not None]
            L.append(f"    PL_{r} mean over the {len(nf)} non-four-on-the-floor reviews: "
                     f"{f3(float(np.mean(d))) if d else '-'} (n {len(d)})")
        poor = [t for t in rows if t["grid"]["poor_fit"]]
        if poor:
            d = deltas(poor, c, "PL_f_h1")
            L.append("    on the POOR-fit grids: " + ", ".join(f"{k} {f3(v)}" for k, v in d.items()))
        if v["reading"] == "decided by drumless stretches":
            br = deltas(rows, c, "break_rate")
            L.append("    break predictions per second, minus the fold's: " + ", ".join(
                f"{k} {f3(x)}" for k, x in br.items() if x is not None))
    L.append("")
    L.append("SECONDARY (BH q over all rows; never gain or loss)")
    for k, v in secondary(rows).items():
        L.append(f"  {k:32s} mean {f3(v['s']['mean'])} n {v['s']['n']:3d}  {v['reading']}")
    L.append("")
    L.append("DIAGNOSTICS")
    L.append("  each predictor's own micro PL_f / PL_u under each null, mean over tracks (rot-16ths decides; rot-bins: "
             "its own bins; continuous: any phase; margin = continuous - rot-16ths, the grid and timing alignment "
             "credit):")
    for p in PREDICTORS:
        cells = []
        for n in NULLS:
            for r in READINGS:
                v = [t["own"][p][n][r] for t in rows if t["own"][p][n][r] is not None]
                cells.append(f"{n} {r} {f3(float(np.mean(v))) if v else '-'}")
        m = [t["own"][p]["continuous"]["f"] - t["own"][p]["rot16"]["f"] for t in rows
             if None not in (t["own"][p]["continuous"]["f"], t["own"][p]["rot16"]["f"])]
        L.append(f"    {p:14s} " + "  ".join(cells) + f"  margin f {f3(float(np.mean(m))) if m else '-'}")
    L.append("  paired against the fold under the diagnostic nulls and on the steady windows (mean delta over tracks, "
             "never deciding):")
    for c in CANDIDATES + (ORACLE,):
        cells = []
        for k in ("rotbins_f", "rotbins_u", "continuous_f", "continuous_u", "steady_f", "steady_u", "break_rate"):
            d = [x for x in deltas(rows, c, k).values() if x is not None]
            cells.append(f"{k} {f3(float(np.mean(d))) if d else '-'}")
        L.append(f"    {c:14s} " + "  ".join(cells))
    L.append("  predictions on minor hits (share of the in-span predictions; lower is better):")
    for p in PREDICTORS:
        v = [t["minor_rate"][p] for t in rows if t["minor_rate"][p] is not None]
        L.append(f"    {p:14s} " + (f"{np.mean(v):.4f} over {len(v)} tracks" if v else "no minor hits on any track"))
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
            print(json.dumps({k: v for k, v in rows[-1].items() if k in ("track", "parity", "cycle_order", "boundaries")},
                             default=str), flush=True)
    if a.parity_only:
        text = f"PARITY: the mirror equals the reference on {len(rows)} tracks ({sum(r['parity'] for r in rows)} " \
               "comparisons); nothing scored\n" + order_line(rows)
    else:
        text = report(rows)
    print()
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
