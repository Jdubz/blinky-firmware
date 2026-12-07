#!/usr/bin/env python3
"""L5 for the cycle choice (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.24, §7 item 9): how the chip's choice of cycle
predicts the kicks on the owner's complete reviews. Reported only (R1): nothing here changes the chip.

Per review, one harness run at the device level with --signals-trace, --cc-dump and --ps-dump. After every cycle
call the chip holds, for the coming cycle (its start and S3's bins; a cycle more than 4% off S3's length isn't
predicted), these predictions, each h cycles ahead:

  1x            S3's own counts (today's multiple: the cycle the tracker holds), the same at every horizon
  bar           the predictor (1x or an awake candidate) whose cycle is nearest 4 human beats (track_grid), within
                4%; 1x where none is (the share is reported): the fixed bar, an oracle choice
  chosen        the chip's choice (plan 4.24: realised F, 0.05 for 4.5 s)
  table_chosen  what-if, offline: the pattern-sequence table (pattern_sequence_ref.TableRef, which L3 shows equals the
                chip's) over the chosen candidate's bars, from the chip's kick events; where the choice is 1x, the
                chip's own table on S3's cycle (--ps-dump). Its own counts where the table has no prediction

each read as predicted kicks (cycle_choice_ref.read: learned circular local maxima with p >= 0.4; the tables'
mixtures with the same peak rule) and placed over the coming cycle extrapolated from this wrap (no later wrap read).
Scored as the plan's T3 (section 6): F at +-50 ms against the human kicks per 4 s window, one to one over the track,
at the known lag with no offset search (since 2026-12-05; the search is a cross-check only,
confidence_study.offset_check), on the windows every predictor and horizon covers (confidence_study.t3_windows).

  T3     at horizons 1, 2 and 4 per predictor
  T3s    the chip's memory learns kicks only; T3s is the same reference (cycle_choice_xref.Replay: S3's reference and
         CycleChoiceRef) driven by the human snares at the chip's own cycles and lock (it chooses by its own F there)
  shares the cycles each predictor is chosen, by its length in human beats; the bar's availability
  M1     M1's P1, P2 and PS kick F at the human bar (ceiling_study), beside the chip's T3 on dnb-energetic-breakbeat
         and dubstep-edm-halftime (where M1's two-bar gain is)
  bar    (proposed): chosen T3 against 1x: the mean up, no track down by more than 0.02

    python tests/tracker/cycle_choice_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import cycle_choice_ref as R  # noqa: E402
import verdict as V  # noqa: E402
import cycle_choice_xref as CX  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_sequence_ref as PR  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import rhythm_xref as X  # noqa: E402
from pattern_loss_study import peaks  # noqa: E402

FPS = 62.5
PREDICTORS = ("1x", "bar", "chosen", "table_chosen")
HORIZONS = C.HORIZONS
PERIOD_TOL = 0.04
BAR_BEATS = 4.0
BAR_TOL = 0.04
BAR_DROP = 0.02
M1_TRACKS = ("dnb-energetic-breakbeat", "dubstep-edm-halftime")


@dataclass
class Wrap:
    """One cycle call's predictions of the coming cycle (audio clock, s): predictor -> h -> bool mask over nb bins."""
    start: float
    period: float
    nb: int
    preds: dict = field(default_factory=dict)
    chosen_beats: float = 1.0
    bar_available: bool = False


def mask_from_p(p: np.ndarray) -> np.ndarray:
    m = np.zeros(len(p), bool)
    m[peaks(np.asarray(p, float), R.PEAK_MIN)] = True
    return m


def segment(bar_mask: np.ndarray, ptr: int, nb: int, h: int) -> np.ndarray:
    """The nb bins of a bar-long reading the cycle h ahead covers (from pointer + (h - 1) nb, circularly)."""
    return bar_mask[(ptr + (h - 1) * nb + np.arange(nb)) % len(bar_mask)]


def make_wrap(frame: float, period_f: float, nb: int, cycle_f: float, s3: tuple, cands: list, chosen: int,
              beat_f: float, tables: dict | None = None, back: float = 0.0) -> Wrap | None:
    """The predictions after one cycle call. s3: (alpha, beta) of S3's counts; cands: per candidate slot None or
    (bins, pointer, alpha, beta); chosen: the chip's predictor (0 = 1x, k = slot + 1); tables: predictor ->
    h -> bool mask (the what-if tables, already placed), optional. frame, back: the cycle call's; its start is
    confidence_study.report_start(frame, back), T3's one definition."""
    if nb <= 0 or abs(period_f / cycle_f - 1.0) > PERIOD_TOL:
        return None
    one = R.read(*s3)
    preds = {0: {h: one for h in HORIZONS}}
    beats = {0: cycle_f / beat_f}
    for k, c in enumerate(cands, start=1):
        if c is None or c[0] <= nb:
            continue
        n, ptr, a, b = c
        bar = R.read(a, b)
        preds[k] = {h: segment(bar, ptr, nb, h) for h in HORIZONS}
        beats[k] = n / nb * cycle_f / beat_f
    near = [k for k in beats if abs(beats[k] / BAR_BEATS - 1.0) <= BAR_TOL]
    bar_k = min(near, key=lambda k: abs(math.log(beats[k] / BAR_BEATS))) if near else None
    ch = chosen if chosen in preds else 0
    w = Wrap(start=C.report_start(frame, back), period=period_f / FPS, nb=nb, chosen_beats=beats[ch], bar_available=bar_k is not None)
    w.preds = {"1x": preds[0], "bar": preds[bar_k if bar_k is not None else 0], "chosen": preds[ch]}
    t = (tables or {}).get(ch)
    w.preds["table_chosen"] = {h: (t[h] if t is not None and t.get(h) is not None else preds[ch][h]) for h in HORIZONS}
    return w


def predicted_times(wraps: list[Wrap], predictor: str, h: int) -> tuple[np.ndarray, tuple[float, float]]:
    """Every wrap's predicted kicks for the cycle h ahead, extrapolated from the wrap by its own period (no later wrap
    is read), and the span they cover."""
    cyc = [(w.start, w.period, C.place(w.start, w.period, np.flatnonzero(w.preds[predictor][h]), w.nb)) for w in wraps]
    return C.horizon_predictions(cyc, h)   # T3's own placement and horizons


def t3_table(wraps: list[Wrap], hits: np.ndarray, starts: list[float], lag: float,
             predictors=PREDICTORS) -> dict:
    """T3 per window per predictor and horizon, on the windows every one covers. wraps on the audio clock, hits and
    starts on the label clock (audio = label + lag). Every predictor and horizon at T3's offset
    (confidence_study.T3_OFFSET_S, the known lag); the offset search at h = 1 is a cross-check only (offset_check)."""
    per: dict = {}
    for pr in predictors:
        p1, s1 = predicted_times(wraps, pr, 1)
        C.offset_check(p1 - lag, (s1[0] - lag, s1[1] - lag), hits, f"{pr} h=1")   # the search: a cross-check only
        for h in HORIZONS:
            ph, sp = predicted_times(wraps, pr, h)
            per[(pr, h)], _ = C.t3_windows(ph - lag, (sp[0] - lag, sp[1] - lag), hits, starts)
    if not per:
        return {}
    common = np.all([np.isfinite(np.asarray(v, float)) for v in per.values()], axis=0)
    return {k: [float(x) if c else float("nan") for x, c in zip(v, common)] for k, v in per.items()}


def with_baseline(t3: dict, run: X.Run, hits: np.ndarray, starts: list[float], lag: float, grid: dict,
                  end: float) -> tuple[dict, dict]:
    """The T3 table and the trivial baselines (confidence_study.baseline_t3: every beat of the chip's own cycles,
    label-free; every human-grid beat, context) on the windows both cover (verdict.shared). Returns (table, the
    baselines' means)."""
    sh = V.shared({"t": t3, "b": C.baseline_t3(C.trace_cycles(run.trace), hits, starts, lag, grid, end)})
    return sh["t"], {k: mean(v) for k, v in sh["b"].items()}


def baseline_lines(rows: list[dict], predictors=("chosen", "1x")) -> list[str]:
    """The baselines' means and each predictor against the beat baseline (h = 1), with verdict.summarize."""
    def m(k):
        v = [r["T3_baseline"][k] for r in rows if r.get("T3_baseline", {}).get(k) is not None]
        return f3(round(float(np.mean(v)), 3)) if v else "-"
    L = ["", f"BASELINE (h = 1): an accent on every beat of the chip's cycles (label-free) {m('beat_h1')}; every "
         f"human-grid beat (context) {m('grid_h1')}"]
    for p in predictors:
        d = {r["track"]: round(r["T3"][f"{p}_h1"] - r["T3_baseline"]["beat_h1"], 3) for r in rows
             if r["T3"].get(f"{p}_h1") is not None and r.get("T3_baseline", {}).get("beat_h1") is not None}
        L.append(f"BASELINE ({p} - beat): {V.line(V.summarize(d, V.kick_noise(p)))}")
    return L


# --- the what-if: the pattern-sequence table over a candidate's bars ------------------------------------------------


class BarTable:
    """The table's reference over one candidate's bars. A bar is the candidate's n bins from its bin 0; the cycles
    written into it at the candidate's pointer fill it; it is learned when the pointer crosses its end. A bar with a
    frozen cycle in it is not learned (the chain kept, the table's freeze rule); one with an off-lock advance breaks
    the chain (S3's off-lock rule); a dormant candidate's bars are frozen."""

    def __init__(self, n: int):
        self.n = n
        self.table = PR.TableRef(n, 1.0)
        self.bar = np.zeros(n, bool)
        self.gap = self.broken = False

    def write(self, ptr: int, nb: int, hits: np.ndarray | None, broken: bool = False) -> None:
        """nb bins from ptr: hits (None: not learned, frozen or dormant; broken: off the lock)."""
        for i in range(nb):
            j = (ptr + i) % self.n
            if j == 0 and i > 0:
                self._close()
            if hits is None:
                self.gap = True
                self.broken = self.broken or broken
            elif hits[i]:
                self.bar[j] = True
        if (ptr + nb) % self.n == 0:
            self._close()

    def _close(self) -> None:
        if self.broken:
            self.table.break_chain()
        elif not self.gap:
            self.table.learn(self.bar.copy())
        self.bar[:] = False
        self.gap = self.broken = False

    def placed(self, ptr: int, nb: int) -> dict:
        """h -> the predicted bins of the cycle h ahead (nb bins from pointer + (h - 1) nb): each bin from the table's
        prediction of the bar it falls in (the bar being filled is predicted 1 bar ahead of the last learned)."""
        out = {}
        for h in HORIZONS:
            pos = ptr + (h - 1) * nb + np.arange(nb)
            ahead = pos // self.n + 1
            m = np.zeros(nb, bool)
            ok = True
            for a in np.unique(ahead):
                p = self.table.predict(int(a))
                if p is None:
                    ok = False
                    break
                m[ahead == a] = mask_from_p(p)[pos[ahead == a] % self.n]
            out[h] = m if ok else None
        return out


class WhatIf:
    """BarTables for every candidate, fed by the reference replay (cycle_choice_xref.Replay, which L3 shows equals the
    chip) of the chip's kick events."""

    def __init__(self):
        self.tables: dict[int, BarTable] = {}

    def after_cycle(self, rp: CX.Replay, ptr_before: dict) -> None:
        ev = rp.log[-1] if rp.log else None
        if ev is None:
            return
        if ev["formed"] or rp.rep is None:
            self.tables = {k: BarTable(c.n) for k, c in enumerate(rp.cc.cands, start=1) if c is not None} \
                if rp.rep is not None else {}
            for k, t in self.tables.items():
                c = rp.cc.cands[k - 1]
                if ev.get("scored") is not None and c.awake(len(ev["hits"])):
                    t.write(0, len(ev["hits"]), ev["hits"])
                elif c.ptr:
                    t.write(0, c.ptr, None, broken=not ev["on_lock"])
            return
        for k, t in self.tables.items():
            c = rp.cc.cands[k - 1]
            p0 = ptr_before.get(k)
            if p0 is None:
                continue
            step = (c.ptr - p0) % c.n
            if not ev["on_lock"]:
                t.write(p0, step, None, broken=True)
            elif ev["frozen"] or ev.get("scored") is None:
                t.write(p0, step, None)
            elif c.awake(len(ev["hits"])):
                # the pointer steps by the time to the next cycle's start: an overlap (a backward phase correction)
                # keeps the first bins, a gap is written as bins without kicks
                nb = len(ev["hits"])
                t.write(p0, min(nb, step), ev["hits"][:min(nb, step)])
                if step > nb:
                    t.write((p0 + nb) % c.n, step - nb, np.zeros(step - nb, bool))
            else:
                t.write(p0, step, None)

    def placed(self, rp: CX.Replay, nb: int) -> dict:
        out = {}
        for k, t in self.tables.items():
            c = rp.cc.cands[k - 1]
            if c is not None and c.awake(nb):
                out[k] = t.placed(c.ptr, nb)
        return out


# --- one track ------------------------------------------------------------------------------------------------------


def chip_wraps(run: X.Run, cc_dumps: list, ps_dumps: list, beat_f: float,
               gate: bool = True) -> tuple[list[Wrap], dict]:
    """The chip's predictions after every cycle call (from its dumps), with the what-if tables from the reference
    replay of its kick events. gate: the run had the kick gate on (the default; False for a --no-kick-gate=1 run,
    whose replay must not gate either)."""
    rp, wi = CX.Replay(decisions=run.decisions if gate else None), WhatIf()   # the chip's S3 gate (plan 4.25)
    kicks: list[int] = []
    pk, prev, ci, out = 0, None, 0, []
    stats = {"replay_mismatch": 0}
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind == "F":
            if o[X.O_KICKS] > pk:
                kicks.append(int(ins[0]))
            pk = o[X.O_KICKS]
            continue
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            before = {k: c.ptr for k, c in enumerate(rp.cc.cands, start=1) if c is not None}
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], kicks, (prev[0], prev[1]), (frame, back), at=i)
            wi.after_cycle(rp, before)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        d, ps = cc_dumps[ci], ps_dumps[ci]
        ci += 1
        if not d.active:
            continue
        cands = [(c.n, c.ptr, c.a, c.b) if c.on else None for c in d.cands]
        rc = [(c.n, c.ptr) if c is not None else None for c in rp.cc.cands]
        if rp.rep is None or [x[:2] if x else None for x in cands] != rc:
            stats["replay_mismatch"] += 1
        tables = wi.placed(rp, d.nb) if rp.rep is not None else {}
        if 1 in ps.ph:
            tables[0] = {h: (mask_from_p(ps.ph[h]) if h in ps.ph else None) for h in HORIZONS}
        w = make_wrap(frame, period, d.nb, d.cycle, (d.s3a, d.s3b), cands, d.chosen, beat_f, tables, back=back)
        if w is not None:
            out.append(w)
    return out, stats


def snare_wraps(run: X.Run, snare_frames: list[int], beat_f: float, gate: bool = False) -> list[Wrap]:
    """The reference on the human snares at the chip's own cycles and lock: after every cycle call, what it would
    predict for the coming cycle (with its own choice, by its own F on the snares). Any event stream works; gate: S3
    learns through the kick gate on the chip's kick-evidence decisions (plan 4.25: the chip's kick memory)."""
    rp = CX.Replay(decisions=run.decisions if gate else None)
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], snare_frames, (prev[0], prev[1]), (frame, back), at=i)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None:
            continue
        cands = [(c.n, c.ptr, c.a, c.b) if c is not None else None for c in rp.cc.cands]
        w = make_wrap(frame, period, rp.rep.nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), cands,
                      rp.cc.chosen, beat_f, back=back)
        if w is not None:
            out.append(w)
    return out


def shares(wraps: list[Wrap]) -> dict:
    if not wraps:
        return {}
    b = np.array([w.chosen_beats for w in wraps])
    out = {}
    for name, lo, hi in (("<2", 0, 1.9), ("2", 1.9, 2.1), ("3", 2.9, 3.1), ("4", 3.85, 4.15), ("8", 7.7, 8.3)):
        out[name] = round(float(np.mean((b > lo) & (b < hi))), 3)
    out["other"] = round(1.0 - sum(out.values()), 3)
    out["chosen_not_1x"] = round(float(np.mean([w.preds["chosen"] is not w.preds["1x"] for w in wraps])), 3)
    out["bar_available"] = round(float(np.mean([w.bar_available for w in wraps])), 3)
    return out


def mean(v) -> float | None:
    a = np.asarray(v, float)
    return round(float(np.nanmean(a)), 3) if np.isfinite(a).any() else None


def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    C.TRACK.set(stem)   # offset_check names the track in its messages
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    import ceiling_study as CS
    from pattern_sequence_study import window_starts
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    d = tmpd / stem
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, pcm, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    end = float(len(run.f_rows)) / FPS
    kicks = np.asarray([k for k in labels.kicks if WARMUP_S <= k <= end], float)
    # the kick events' known lag behind the human kicks (harness_lag; the search is the cross-check only)
    chk = HL.known(kick_ev[kick_ev >= WARMUP_S], kicks, end - WARMUP_S, HL.KICK_EVENT_S, f"{stem} kick events")
    lag = chk.lag_s
    snares = np.asarray([s for s in labels.snares if WARMUP_S <= s <= end], float)
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), end)
    beat_f = g["beat_s"] * FPS
    starts = window_starts(end - lag)
    wraps, st = chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), beat_f)
    t3, base = with_baseline(t3_table(wraps, kicks, starts, lag), run, kicks, starts, lag, g, end - lag)
    snare_frames = [int(round((s + lag) * FPS)) for s in labels.snares]
    sw = snare_wraps(run, snare_frames, beat_f) if len(snares) >= 8 else []
    t3s = t3_table(sw, snares, starts, lag, ("1x", "bar", "chosen")) if sw else {}
    m1 = (CS.study_track(stem).get("kick") or {})
    for p in list(files.values()) + [ccd, psd, pcm]:
        Path(p).unlink(missing_ok=True)
    return {
        "track": stem, "bpm": g["bpm"], "grid_fit_12ms": g["fit_within_12ms"], **chk.as_dict(),
        "wraps": len(wraps), "shares": shares(wraps), "replay_mismatch": st["replay_mismatch"],
        "T3": {f"{p}_h{h}": mean(t3.get((p, h), [])) for p in PREDICTORS for h in HORIZONS},
        "T3_baseline": base,
        "T3s": {f"{p}_h{h}": mean(t3s.get((p, h), [])) for p in ("1x", "bar", "chosen") for h in HORIZONS},
        "T3s_shares": shares(sw),
        "windows": int(np.isfinite(np.asarray(t3.get(("1x", 1), []), float)).sum()),
        "M1_kick_F": {k: (m1.get(k) or {}).get("f") for k in ("P1", "P2", "PS")},
    }


def synthetic_row(name: str, exe: str, fps: float, tmpd: Path) -> dict:
    """A synthetic scenario scored the same way against its truth (which cycle S3 holds, what is chosen)."""
    C.TRACK.set(f"synthetic {name}")   # offset_check names the track in its messages
    import synth as S
    from pattern_sequence_study import window_starts
    from run_tracker_eval import WARMUP_S
    pcm, truth = S.scenario(name)
    d = tmpd / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "in.pcm"
    pcm.tofile(p)
    ccd, psd = d / "ccdump.csv", d / "psdump.csv"
    files = X.harness(exe, p, d, [f"--cc-dump={ccd}", f"--ps-dump={psd}"], fps=fps)
    run = X.load(files)
    kick_ev = X.frame_numbers(run)[X.fw_event_rows(run, X.O_KICKS)] / FPS
    kicks = np.asarray(truth.kicks, float)
    lag = float(np.median([kick_ev[np.argmin(np.abs(kick_ev - k))] - k for k in kicks])) if len(kick_ev) else 0.0
    end = float(len(run.f_rows)) / FPS
    wraps, _ = chip_wraps(run, CX.read_dump(ccd), PX.read_dump(psd), truth.beat_s * FPS)
    t3 = t3_table(wraps, kicks[kicks >= WARMUP_S], window_starts(end - lag), lag)
    return {"track": f"synthetic {name}", "wraps": len(wraps), "shares": shares(wraps),
            "T3": {f"{p}_h{h}": mean(t3.get((p, h), [])) for p in PREDICTORS for h in HORIZONS}}


def bar_check(rows: list[dict], predictor: str = "chosen", h: int = 1) -> dict:
    """The proposed bar for a predictor against 1x: mean T3 up, no track down by more than 0.02."""
    diffs = {}
    for r in rows:
        a, b = r["T3"].get(f"{predictor}_h{h}"), r["T3"].get(f"1x_h{h}")
        if a is not None and b is not None:
            diffs[r["track"]] = round(a - b, 3)
    down = {t: v for t, v in diffs.items() if v < -BAR_DROP}
    m = round(float(np.mean(list(diffs.values()))), 4) if diffs else None
    return {"diffs": diffs, "mean_diff": m, "down_more_than_bar": down, "met": m is not None and m > 0 and not down,
            "verdict": V.summarize(diffs, V.kick_noise(predictor))}


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}" if isinstance(v, float) else str(v)


def report(rows: list[dict]) -> str:
    L = ["CYCLE CHOICE (plan 4.24) on the complete reviews: T3 per predictor at h = 1 / 2 / 4", "",
         "| track | 1x | bar | chosen | table on chosen | chosen beats <2/2/3/4/8 | bar avail |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["shares"]
        L.append(f"| {r['track']} | " + " | ".join(" / ".join(f3(r["T3"][f"{p}_h{h}"]) for h in HORIZONS)
                                              for p in PREDICTORS)
                 + f" | {' / '.join(f3(s.get(k)) for k in ('<2', '2', '3', '4', '8'))} | {f3(s.get('bar_available'))} |")
    means = {f"{p}_h{h}": mean([r["T3"][f"{p}_h{h}"] for r in rows if r["T3"][f"{p}_h{h}"] is not None])
             for p in PREDICTORS for h in HORIZONS}
    L.append("| **mean** | " + " | ".join(" / ".join(f3(means[f"{p}_h{h}"]) for h in HORIZONS) for p in PREDICTORS)
             + " | | |")
    L += ["", "T3s (the reference on the human snares at the chip's cycles), h = 1: 1x / bar / chosen", ""]
    for r in rows:
        L.append(f"- {r['track']}: " + " / ".join(f3(r["T3s"][f"{p}_h1"]) for p in ("1x", "bar", "chosen")))
    L += ["", "M1 at the human bar beside the chip (h = 1) on M1's two-bar tracks:", "",
          "| track | M1 P1 | M1 P2 | M1 PS | chip 1x | chip chosen | table on chosen |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["track"] in M1_TRACKS:
            m = r["M1_kick_F"]
            L.append(f"| {r['track']} | {f3(m['P1'])} | {f3(m['P2'])} | {f3(m['PS'])} | "
                     + " | ".join(f3(r["T3"][f"{p}_h1"]) for p in ("1x", "chosen", "table_chosen")) + " |")
    for pr in ("chosen", "bar", "table_chosen"):
        for h in HORIZONS:
            b = bar_check(rows, pr, h)
            L.append("")
            L.append(f"BAR ({pr} vs 1x, h = {h}): {V.line(b['verdict'])}")
    L += baseline_lines(rows)
    return "\n".join(L)


def main() -> int:
    from drum_errors_study import reviewed
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--synthetic", default="A1,A11,A4,A5")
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
            print(f"{stem}: shares {r['shares']} T3 {r['T3']} replay mismatches {r['replay_mismatch']}", flush=True)
    text = "\n".join([report(rows), ""] + HL.summary([HL.LagCheck.from_dict(r, r["track"]) for r in rows]))
    print()
    print(text)
    print()
    print("SYNTHETIC (T3 at h = 1, 2, 4 per predictor; chosen cycle shares in beats)")
    for r in synth_rows:
        print(f"- {r['track']}: shares {r['shares']}, " + ", ".join(
            f"{p} " + " / ".join(f3(r["T3"][f"{p}_h{h}"]) for h in HORIZONS) for p in PREDICTORS))
    if a.json:
        a.json.write_text(json.dumps({"synthetic": synth_rows, "tracks": rows,
                                      "bars": {f"{p}_h{h}": bar_check(rows, p, h)
                                               for p in ("chosen", "bar", "table_chosen") for h in HORIZONS}},
                                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
