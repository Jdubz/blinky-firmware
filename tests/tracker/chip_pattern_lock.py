#!/usr/bin/env python3
"""The pattern lock signal as the box's real chips ran it (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27). Owner,
2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that." The host
harness's numbers (pattern_signal_study) are screening; these are the deciding ones.

The captures come from the test box (blinky_time's blinky-server testing/pattern_lock.py, POST /api/test/pattern-lock):
every complete review, each variant (`set plvariant N`: 0 K, 1 K_freeze, 2 K_hold, 3 K_snare), each run its own
playback from the manifest seek offset to the end of the track (at least 90 s), both chips at once. Each run is one
gzipped JSON on blinky_time's prerelease chip-pl-<job>, with every chip's raw capture: its music-stream "m" objects in
columns (`plk`, `plc`, `pln`, `plm`, `ph`, `per`, the firmware's `ts`, ...) on the host clock, seconds from the
player's start, and the run's measured audio lag.

**Predicted hits from the stream (h = 1).** Each line's `pln` is the frames from the end of the chip's current frame to
the next predicted hit (PatternLockSignal::nextHit: the cycle in force's bins, then the same pattern a period later).
On the track clock a line points at t + pln * FRAME_S - lag + seek. Consecutive lines point at one hit while each
estimate is within GROUP_S of the previous one and pln doesn't rise (by more than RISE_FRAMES: it only falls while one
hit is ahead); its time is the earliest of their estimates (each line is printed some time after its frame ended, up
to a frame plus the loop's and the link's delay, so every estimate is late by that much and the earliest is the
closest). Predicted hits closer than about 2 frames can merge; the chip's peaks are local maxima of a pattern whose
bins are about a frame wide, and kicks and snares sit a 16th (7 frames at 128 bpm) or more apart. A hit is kept when the stream reached
it while still pointing at it (a line within REACHED_FRAMES of it): those are the hits the chip predicted and stood
by, the flashes an LED reading pln would show. A hit the chip withdrew first (a new cycle's report moved its
predictions) is counted (`withdrawn`) and left out.

What this rebuilds and what it doesn't:
- Each cycle's bins from its report on, exactly (pln at ~60-100 lines/s sees every bin at least 2 frames apart).
- Not a bin that lies before its report: a cycle starts `back` (< 1 frame) before its report frame, so its bin 0 is
  already past when the report comes. The stream shows instead the previous cycle's bin 0 extrapolated a period
  (nextHit's second repetition), which is where the chip itself would flash. Where the pattern is unchanged they are
  the same hit; where it changed at the report, this is the old pattern's choice for that one bin.
- Not h = 2 or 4: those need each cycle's whole mask, which the stream doesn't carry (`plm` is its count only).
  Streaming the mask (a cycle record on change) would make every horizon exact.
- Not the chip's fold: its predicted bins aren't streamed either (`pp` is its pattern value at the phase, scaled by
  the rhythm presence). So the primary row here is PL above chance (rot-16ths), not PL minus the fold's.

**Cycles for the chance level.** rot-16ths rotates each cycle's predictions within the cycle (pattern_lock_study.phases,
confidence_study.rotate_cycles): the cycles are the stream's phase wraps (`ph` falls by more than 0.5; the phase is held
below an accent the tracker hasn't counted, so a wrap is the cycle report), each from its wrap to the next.

**The score** is pattern_lock_study's, as is: confidence_study.pattern_lock at h = 1 on the anchors (the human kicks and
snares, deduplicated), the boundaries (label breaks and the owner's markers), the minor hits as don't-care, rot-16ths
on the music's 16ths (track_grid), the windows (C.span_window_starts) from WARMUP_S after the run's start to the
end of what the chip heard. Both readings, micro over the track's windows. The warm-up also covers the variant
switch: `set plvariant` takes effect at the chip's next cycle report (a beat), with the full history (the event rings
don't depend on the variant), so everything before the first report after the switch is inside it.

**Rows**, per chip (the nRF52840 and the ESP32-S3 run different code paths; never pooled) and per variant:
- PL_f and PL_u at h = 1 above chance: the mean over tracks (each track the mean of its runs), the bootstrap interval,
  the two-sided sign-flip p, Holm over the variants per reading. "above chance" when both readings decide it.
- Each variant minus K, paired by track, Holm over the 3: diagnostic (the plan's selection rule needs the fold row).
- `lock`: the share of time the chip's plk is 1 after warm-up; `flips`: plk changes per minute after warm-up.
- `relock`: per boundary inside the run (after warm-up), the time from its entry (the first anchor at or after it)
  until plk is 1 (0 if it stayed on), capped as confidence_study.relock caps tau; and the score's own tau (PL's lock:
  3 matched anchors in a row) beside it.
- Repeatability, over the runs of one track, variant and chip: `spread` (max - min of PL_f), `agree` (the predicted
  hits of each later run against the first's, one-to-one F within AGREE_TOL on the span both cover) and
  `lock_agree` (the share of a LOCK_GRID_S grid where plk equals the first run's).
- The lag: every row is at the run's measured lag (the DAC start plus the rig's calibrated path for the chip's
  platform). Beside it, the offset in LAG_SEARCH_S that maximises the run's real F_f (diagnostic, never used).

    python tests/tracker/chip_pattern_lock.py --captures DIR [--json out.json] [--md summary.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import pattern_lock_study as PS  # noqa: E402
import verdict as V  # noqa: E402

SCHEMA = "chip-pattern-lock/1"
FRAME_S = 0.016                 # a spectral frame: 256 samples at 16 kHz (pln's unit)
GROUP_S = 0.030                 # a line whose estimate is within this of the previous line's points at the same hit
RISE_FRAMES = 0.3               # pln only falls while it points at one hit: a rise past rounding is the next hit
REACHED_FRAMES = 2.5            # a hit the stream reached: some line pointing at it from no further than this
WARMUP_S = 10.0                 # run_tracker_eval.WARMUP_S, from the run's own start
LOCK_GRID_S = 0.1               # plk sampled on this grid (lock_agree), as pattern_signal_study
AGREE_TOL = 0.025               # s: half the pattern lock's +-50 ms (plan 4.27's `agree`)
LAG_SEARCH_S = C.OFFSET_SEARCH_S  # +-100 ms in 4 ms steps (diagnostic)
VARIANTS = {0: "K", 1: "K_freeze", 2: "K_hold", 3: "K_snare"}
READINGS = ("f", "u")


# --- the captures --------------------------------------------------------------------------------------------------


def load_captures(d: Path) -> list[dict]:
    """Every run record (*.json.gz, or *.json) under d, in name order. Records of another schema are refused."""
    out = []
    for p in sorted(list(d.glob("*.json.gz")) + list(d.glob("*.json"))):
        raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
        rec = json.loads(raw)
        if rec.get("schema") != SCHEMA:
            raise ValueError(f"{p.name}: schema {rec.get('schema')!r}, not {SCHEMA}")
        rec["_file"] = p.name
        out.append(rec)
    return out


def column(cap: dict, key: str) -> list:
    m = cap.get("music") or {}
    t = m.get("t") or []
    col = (m.get("fields") or {}).get(key)
    return list(col) if col is not None else [None] * len(t)


def run_lag_s(cap: dict, score: dict | None) -> tuple[float | None, str]:
    """The run's lag (s) and where it came from: the measured audio start for the chip's platform, else the scorer's
    searched lag (said so), else None."""
    a = cap.get("audio_start") or {}
    if a.get("lag_ms") is not None:
        return float(a["lag_ms"]) / 1000.0, "measured"
    lag = ((score or {}).get("drums") or {}).get("lagMs")
    if lag is not None:
        return float(lag) / 1000.0, "searched (no measured audio start)"
    return None, "none"


def track_clock(cap: dict, seek: float, lag: float, duration_s: float) -> np.ndarray:
    """Each line's time on the track clock: t - lag + seek, with the firmware clock's drift across the run (the syncs
    before and after it) spread linearly over the run."""
    t = np.asarray((cap.get("music") or {}).get("t") or [], float)
    drift = float(((cap.get("clock") or {}).get("drift_ms") or 0.0)) / 1000.0
    if duration_s > 0 and drift:
        t = t + drift * np.clip(t / duration_s, 0.0, 1.0)
    return t - lag + seek


# --- predicted hits from pln -----------------------------------------------------------------------------------------


def predicted_hits(tau: np.ndarray, pln: list) -> tuple[np.ndarray, int]:
    """The hits the stream pointed at and reached (see the module's text), sorted, and how many it withdrew first. A
    line starts a new hit when its estimate is more than GROUP_S from the previous line's, or its pln rose by more
    than RISE_FRAMES (the hit it pointed at has passed, or moved later)."""
    hits: list[float] = []
    withdrawn = 0
    cur: list[float] | None = None          # [earliest estimate, smallest pln seen]
    prev_n: float | None = None
    prev_est = 0.0

    def close() -> None:
        nonlocal withdrawn
        if cur is None:
            return
        if cur[1] <= REACHED_FRAMES:
            hits.append(cur[0])
        else:
            withdrawn += 1

    for x, n in zip(tau, pln):
        if n is None:
            close()
            cur, prev_n = None, None
            continue
        est = float(x) + float(n) * FRAME_S
        same = (cur is not None and abs(est - prev_est) <= GROUP_S
                and not (prev_n is not None and n > prev_n + RISE_FRAMES))
        if same:
            cur[0] = min(cur[0], est)
            cur[1] = min(cur[1], float(n))
        else:
            close()
            cur = [est, float(n)]
        prev_n, prev_est = float(n), est
    close()
    return np.sort(np.asarray(hits, float)), int(withdrawn)


def phase_cycles(tau: np.ndarray, ph: list, per: list, hits: np.ndarray) -> list[tuple[float, float, np.ndarray, int]]:
    """The cycles rot-16ths rotates within (see the module's text): (start, period s, the hits inside, bins), one per
    phase wrap, each to the next wrap (the last one at its predecessor's length)."""
    ph_a = np.asarray([np.nan if p is None else float(p) for p in ph], float)
    ok = np.isfinite(ph_a)
    idx = np.flatnonzero(ok)
    wraps = [int(idx[k]) for k in range(1, len(idx)) if ph_a[idx[k]] < ph_a[idx[k - 1]] - 0.5]
    if len(wraps) < 2:
        return []
    starts = [float(tau[i]) for i in wraps]
    out = []
    for k, s in enumerate(starts):
        p = starts[k + 1] - s if k + 1 < len(starts) else starts[-1] - starts[-2]
        if p <= 0:
            continue
        inside = hits[(hits >= s) & (hits < s + p)]
        pf = per[wraps[k]]
        nb = int(pf) if pf is not None and float(pf) >= 2 else max(2, int(round(p / FRAME_S)))
        out.append((s, p, inside, nb))
    return out


# --- the lock state --------------------------------------------------------------------------------------------------


def step_at(times: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """A step function sampled on a grid (0 before the first sample)."""
    i = np.searchsorted(times, grid, side="right") - 1
    return np.where(i >= 0, vals[np.maximum(i, 0)], 0)


def lock_rows(tau: np.ndarray, plk: list, t_from: float, t_end: float) -> dict:
    """plk's share of time on and its changes per minute, over [t_from, t_end)."""
    k = np.asarray([0 if v is None else int(v) for v in plk], int)
    if t_end <= t_from or not len(k):
        return {"lock": None, "flips": None}
    grid = np.arange(t_from, t_end, LOCK_GRID_S)
    on = step_at(tau, k, grid)
    sel = (tau >= t_from) & (tau < t_end)
    ch = np.flatnonzero(k[1:] != k[:-1]) + 1
    flips = int(sel[ch].sum())
    return {"lock": float(on.mean()), "flips": flips / ((t_end - t_from) / 60.0)}


def plk_relock(tau: np.ndarray, plk: list, anchors_t: np.ndarray, boundaries: list[float], t_end: float) -> list[dict]:
    """Per boundary: the time from its entry (the first anchor at or after it) until plk is on, 0 if on at the entry,
    capped (not locked) at the next boundary, t_end or the entry + TAU_CAP_S."""
    k = np.asarray([0 if v is None else int(v) for v in plk], int)
    out = []
    bt = sorted(boundaries)
    for b in bt:
        i0 = int(np.searchsorted(anchors_t, b, side="left"))
        if i0 >= len(anchors_t):
            continue
        a0 = float(anchors_t[i0])
        if a0 >= t_end:
            continue
        nxt = next((x for x in bt if x > a0), np.inf)
        cap = min(nxt, t_end, a0 + C.TAU_CAP_S)
        sel = (tau >= a0) & (tau < cap)
        on_at = step_at(tau, k, np.asarray([a0]))[0]
        if on_at:
            out.append({"t": b, "entry": a0, "tau": 0.0, "locked": True})
            continue
        j = np.flatnonzero(sel & (k == 1))
        if len(j):
            out.append({"t": b, "entry": a0, "tau": float(tau[j[0]] - a0), "locked": True})
        else:
            out.append({"t": b, "entry": a0, "tau": float(cap - a0), "locked": False})
    return out


def agreement(a: np.ndarray, b: np.ndarray, span: tuple[float, float], tol: float = AGREE_TOL) -> float | None:
    a = np.sort(a[(a >= span[0]) & (a < span[1])])
    b = np.sort(b[(b >= span[0]) & (b < span[1])])
    if not len(a) and not len(b):
        return None
    return 2 * len(C.pair_index(a, b, tol)) / (len(a) + len(b))


# --- one track's truth -------------------------------------------------------------------------------------------------


class Truth:
    """A review's anchors, boundaries, 16th and minor hits (pattern_lock_study.study_track's)."""

    def __init__(self, stem: str, corpus: Path, track_s: float):
        from blinky_scoring import adtof_refine as AR
        from blinky_scoring.drum_scoring import load_drum_labels
        labels = load_drum_labels(corpus / "drums_human" / f"{stem}.drums.json",
                                  corpus / f"{stem}.onsets_consensus.json")
        self.stem = stem
        self.anchors = C.pattern_anchors(labels.kicks, labels.snares)
        self.bnd = C.lock_boundaries(C.label_breaks(labels.kicks), C.owner_markers(corpus, stem) or [])
        self.grid = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), float(track_s))
        self.q = self.grid["beat_s"] / 4
        self.minor, self.minor_src = C.minor_hits(labels)


# --- one run on one chip -----------------------------------------------------------------------------------------------


def score_run(rec: dict, chip: str, truth: Truth, offset: float = 0.0, null: bool = True) -> dict:
    """One run's rows on one chip at its measured lag (+ offset s, the lag search's)."""
    entry = rec["chips"][chip]
    cap, score = entry["capture"], entry.get("score")
    lag, lag_src = run_lag_s(cap, score)
    if lag is None:
        return {"error": "no lag: neither a measured audio start nor a searched lag"}
    seek, dur = float(rec["seek_s"]), float(rec["duration_ms"]) / 1000.0
    tau = track_clock(cap, seek, lag + offset, dur)
    pln, plk = column(cap, "pln"), column(cap, "plk")
    hits, withdrawn = predicted_hits(tau, pln)
    cyc = phase_cycles(tau, column(cap, "ph"), column(cap, "per"), hits)
    t_from, end = seek + WARMUP_S, seek + dur - lag
    starts = [w for w in C.span_window_starts(end) if w >= t_from]
    bt = [b.t for b in truth.bnd if b.t >= t_from]
    dc = None if len(truth.minor) == 0 else np.asarray(truth.minor, float)
    out: dict = {"lag_s": lag + offset, "lag_source": lag_src, "hits": int(len(hits)), "withdrawn": withdrawn,
                 "cycles": len(cyc), "windows": len(starts), "lines": len(tau)}
    if not cyc or not starts:
        return {**out, "error": "no cycles or no windows"}
    ph = PS.phases(cyc, truth.q) if null else []
    res = C.pattern_lock(cyc, truth.anchors.t, bt, starts, end, 1, ph, dontcare=dc)
    mic = C.lock_micro(res) if null else None
    out.update({
        "F": {r: PS.num(C.micro_f(res["real"], None, r)) for r in READINGS},
        "PL": {r: PS.num(mic[r]["PL"]) for r in READINGS} if mic else None,
        "F0": {r: PS.num(mic[r]["F0"]) for r in READINGS} if mic else None,
        "lock_share_PL": list(res["lock_share"]),
        "relock_PL": [None if x is None else {"t": b, "tau": x["tau"], "locked": x["locked"]}
                      for b, x in zip(sorted(bt), res["relock"])],
        "relock_plk": plk_relock(tau, plk, truth.anchors.t, bt, end),
        **lock_rows(tau, plk, t_from, end),
        "span": [t_from, end],
        "pred": hits.tolist(),
        "plk_t": tau.tolist(), "plk": [0 if v is None else int(v) for v in plk],
    })
    return out


def lag_search(rec: dict, chip: str, truth: Truth) -> dict:
    """The offset (ms, added to the measured lag) that maximises the run's real micro F_f (the middle of the plateau
    of offsets that tie), and that F beside the F at offset 0. Diagnostic only."""
    fs = []
    for off in LAG_SEARCH_S:
        r = score_run(rec, chip, truth, float(off), null=False)
        fs.append(r["F"]["f"] if "F" in r and r["F"]["f"] is not None else -1.0)
    best = max(fs)
    tied = [float(o) for o, f in zip(LAG_SEARCH_S, fs) if f >= best - 1e-9]  # the +-50 ms match makes plateaus
    i0 = int(np.argmin(np.abs(LAG_SEARCH_S)))
    return {"best_offset_ms": round(1000 * float(np.median(tied)), 1), "F_best": round(best, 4),
            "F_at_0": round(fs[i0], 4)}


# --- the report ----------------------------------------------------------------------------------------------------


def mean_of(v: list) -> float | None:
    a = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    return round(float(np.mean(a)), 4) if a else None


def repeatability(runs: list[dict]) -> dict:
    """spread, agree, lock_agree over one (track, variant, chip)'s runs (the first is the reference)."""
    ok = [r for r in runs if "PL" in r and r["PL"]]
    if len(ok) < 2:
        return {"spread": None, "agree": None, "lock_agree": None}
    pls = [r["PL"]["f"] for r in ok]
    spread = float(max(pls) - min(pls)) if all(p is not None for p in pls) else None
    base = ok[0]
    agree, lagree = [], []
    for r in ok[1:]:
        span = (max(base["span"][0], r["span"][0]), min(base["span"][1], r["span"][1]))
        agree.append(agreement(np.asarray(r["pred"]), np.asarray(base["pred"]), span))
        grid = np.arange(span[0], span[1], LOCK_GRID_S)
        a = step_at(np.asarray(base["plk_t"]), np.asarray(base["plk"]), grid)
        b = step_at(np.asarray(r["plk_t"]), np.asarray(r["plk"]), grid)
        lagree.append(float((a == b).mean()) if len(grid) else None)
    return {"spread": spread, "agree": mean_of(agree), "lock_agree": mean_of(lagree)}


def evaluate(recs: list[dict], corpus: Path, search: bool = True) -> dict:
    """Every run scored, then the rows per chip and variant (the module's text)."""
    truths: dict[str, Truth] = {}
    runs: dict = {}            # chip -> variant -> track -> [run rows]
    meta = {"jobs": sorted({r.get("job") for r in recs}), "versions": sorted({str(r.get("version")) for r in recs}),
            "shas": sorted({str(r.get("sha")) for r in recs}), "runs": len(recs), "failed": []}
    for rec in recs:
        if rec.get("failed"):
            meta["failed"].append(rec["_file"])
            continue
        u = rec["unit"]
        if u["track"] not in truths:
            truths[u["track"]] = Truth(u["track"], corpus, float(rec["track_s"]))
        t = truths[u["track"]]
        for chip in rec["chips"]:
            row = score_run(rec, chip, t)
            row.update(file=rec["_file"], run=u["run"])
            if search and "error" not in row:
                row["lag_search"] = lag_search(rec, chip, t)
            runs.setdefault(chip, {}).setdefault(u["variant"], {}).setdefault(u["track"], []).append(row)
    chips = {}
    for chip, by_v in sorted(runs.items()):
        chips[chip] = chip_rows(by_v)
    return {"meta": meta, "chips": chips,
            "minor": {t: truths[t].minor_src for t in sorted(truths)},
            "runs": {c: {VARIANTS[v]: {t: [{k: x for k, x in r.items() if k not in ("pred", "plk_t", "plk")}
                                            for r in rs] for t, rs in sorted(bt.items())}
                         for v, bt in sorted(by_v.items())} for c, by_v in sorted(runs.items())}}


def chip_rows(by_v: dict) -> dict:
    pl = {r: {} for r in READINGS}      # reading -> variant -> {track: mean PL over runs}
    out: dict = {}
    for v, by_t in sorted(by_v.items()):
        name = VARIANTS[v]
        for r in READINGS:
            pl[r][name] = {t: mean_of([x["PL"][r] for x in rs if x.get("PL")]) for t, rs in by_t.items()}
        all_runs = [x for rs in by_t.values() for x in rs if "error" not in x]
        rep = [repeatability(rs) for rs in by_t.values()]
        rel = [x for r_ in all_runs for x in r_["relock_plk"]]
        rel_pl = [x for r_ in all_runs for x in r_["relock_PL"] if x is not None]
        ls = [r_["lock_share_PL"] for r_ in all_runs]
        lag = [r_["lag_search"] for r_ in all_runs if "lag_search" in r_]
        out[name] = {
            "tracks": len(by_t), "runs": len(all_runs), "errors": sum("error" in x for rs in by_t.values() for x in rs),
            "lock": mean_of([x["lock"] for x in all_runs]), "flips_per_min": mean_of([x["flips"] for x in all_runs]),
            "relock_plk": {"n": len(rel), "locked": mean_of([float(x["locked"]) for x in rel]),
                           "tau_mean": mean_of([x["tau"] for x in rel]),
                           "tau_median": None if not rel else round(float(np.median([x["tau"] for x in rel])), 3)},
            "relock_PL": {"n": len(rel_pl), "locked": mean_of([float(x["locked"]) for x in rel_pl]),
                          "tau_mean": mean_of([x["tau"] for x in rel_pl])},
            "lock_share_PL": round(sum(a for a, _ in ls) / sum(b for _, b in ls), 4) if ls and sum(b for _, b in ls) else None,
            "spread": mean_of([x["spread"] for x in rep]), "agree": mean_of([x["agree"] for x in rep]),
            "lock_agree": mean_of([x["lock_agree"] for x in rep]),
            "lag_ms": mean_of([1000 * x["lag_s"] for x in all_runs]),
            "lag_search_best_ms_median": None if not lag else float(np.median([x["best_offset_ms"] for x in lag])),
            "F_at_best_minus_at_0": mean_of([x["F_best"] - x["F_at_0"] for x in lag]),
            "withdrawn_per_run": mean_of([x["withdrawn"] for x in all_runs]),
            "hits_per_run": mean_of([x["hits"] for x in all_runs]),
        }
    names = list(out)
    s = {r: {n: V.summarize(pl[r][n]) for n in names} for r in READINGS}
    adj = {r: V.holm({n: s[r][n]["p_two_sided"] for n in names}) for r in READINGS}
    for n in names:
        out[n]["PL_f"], out[n]["PL_u"] = s["f"][n], s["u"][n]
        out[n]["holm_f"], out[n]["holm_u"] = adj["f"][n], adj["u"][n]
        out[n]["reading"] = V.primary_reading(s["f"][n], s["u"][n], adj["f"][n], adj["u"][n])
    if "K" in names:
        others = [n for n in names if n != "K"]
        for r in READINGS:
            d = {n: V.summarize({t: (None if pl[r][n].get(t) is None or pl[r]["K"].get(t) is None
                                     else pl[r][n][t] - pl[r]["K"][t]) for t in pl[r][n]}) for n in others}
            a = V.holm({n: d[n]["p_two_sided"] for n in others})
            for n in others:
                out[n][f"minus_K_{r}"] = {**d[n], "holm": a[n]}
    return out


def markdown(rep: dict) -> str:
    m = rep["meta"]
    L = ["## Pattern lock on the box's chips (plan 4.27)", "",
         f"Jobs {', '.join(map(str, m['jobs']))}; firmware {', '.join(m['versions'])}; {m['runs']} runs"
         f"{'; failed playbacks: ' + ', '.join(m['failed']) if m['failed'] else ''}.", "",
         "PL at h = 1 above chance (rot-16ths), mean over tracks [95% bootstrap], Holm over the variants per reading. "
         "lock: plk on, share of time after warm-up; flips: plk changes per minute; re-lock: time from a boundary's "
         "entry to plk on (locked share within the cap); spread: max - min PL_f over runs; agree: predicted hits "
         "between runs, F within 25 ms; lock agree: plk equal between runs; lag: measured, and the +-100 ms search's "
         "best offset (median; diagnostic).", ""]
    for chip, rows in rep["chips"].items():
        L += [f"### {chip}", "",
              "| variant | tracks | PL_f [CI] | Holm f | PL_u [CI] | Holm u | reading | lock | flips/min | re-lock "
              "median s (locked) | spread | agree | lock agree | lag ms | search best ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for n, r in rows.items():
            def ci(s: dict) -> str:
                return f"{V.f(s['mean'])} [{V.f(s['ci95'][0])}, {V.f(s['ci95'][1])}]"
            rl = r["relock_plk"]
            L.append(f"| {n} | {r['tracks']} | {ci(r['PL_f'])} | {V.f(r['holm_f'])} | {ci(r['PL_u'])} | "
                     f"{V.f(r['holm_u'])} | {r['reading']} | {V.f(r['lock'])} | {V.f(r['flips_per_min'], 2)} | "
                     f"{V.f(rl['tau_median'], 2)} ({V.f(rl['locked'], 2)}, n {rl['n']}) | {V.f(r['spread'])} | "
                     f"{V.f(r['agree'])} | {V.f(r['lock_agree'])} | {V.f(r['lag_ms'], 0)} | "
                     f"{V.f(r['lag_search_best_ms_median'], 0)} |")
        diffs = [(n, r) for n, r in rows.items() if "minus_K_f" in r]
        if diffs:
            L += ["", "Each variant minus K (paired by track; diagnostic):", "",
                  "| variant | PL_f - K [CI] | Holm | PL_u - K [CI] | Holm |", "|---|---|---|---|---|"]
            for n, r in diffs:
                a, b = r["minus_K_f"], r["minus_K_u"]
                L.append(f"| {n} | {V.f(a['mean'])} [{V.f(a['ci95'][0])}, {V.f(a['ci95'][1])}] | {V.f(a['holm'])} | "
                         f"{V.f(b['mean'])} [{V.f(b['ci95'][0])}, {V.f(b['ci95'][1])}] | {V.f(b['holm'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    from run_tracker_eval import CORPUS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", required=True, type=Path, help="a directory of the box's run records")
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--no-lag-search", action="store_true")
    a = ap.parse_args(argv)
    recs = load_captures(a.captures)
    if not recs:
        print(f"no run records under {a.captures}", file=sys.stderr)
        return 1
    rep = evaluate(recs, a.corpus, search=not a.no_lag_search)
    md = markdown(rep)
    print(md)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    if a.md:
        a.md.write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
