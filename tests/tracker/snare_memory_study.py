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

The chip's events are causal: an event counts for a cycle only if it was decided (2 frames after its candidate, or
more after an overrun: the dump's own decision frame, dframe) by the frame the cycle is scored at (causal_events). A memory of such events scores a cycle once every event in its window is
decided, the events' decision latency after the cycle's report (provider_of; plan section 10 item 7). The memories are the references L3 shows equal the chip's code, run
over the chip's own cycles and lock:

  1x       S3's counts (pattern_sequence_xref.Replay)
  table    the pattern-sequence table over S3's cycles (plan 4.18 (b))
  chosen   the cycle choice's pick (cycle_choice_xref.Replay, plan 4.24: realised F, hysteresis)
  bar      the predictor nearest 4 human beats (an oracle, the cycle choice study's)

T3s: the plan's T3 against the human snares (section 6), at horizons 1, 2 and 4, through the studies' own t3_table.
The human evidence is placed at the kick events' known lag (as the plan's numbers were), the chip's events at the
known lag of picker onsets on the frame clock (harness_lag.CANDIDATE_S; until 2026-12-07 ONSET_S, the rows' clock, about
7 ms later).

The verdict's stream (2026-12-07, the review's item 1): the chip's snare score held out (each track's leave-one-track-out
weights, nrf_heldout) with its threshold chosen by held-out snare prediction instead of hit F (nrf_tau). False positives
are what break a pattern, so precision limits T3s more than F weighs it; the stream reports p for every candidate (D.1),
so any rule on p is offline. Each track's tau maximises the mean chosen T3s at h = 1 over the other tracks (tau_sweep,
loto_tau), never its own.

The section reset's threshold h (2026-12-07, item 3) is sized by the CUSUM's average run lengths (cusum_arl.py) at the
slot-hit rates the memory's tested slots show on nrf_tau (slot_trials, today's memory): the smallest h at or above the
fill bound whose mean per-review family-wise false-alarm probability is at most cusum_arl.FWER_TARGET. The reset runs at
that h.

Also per review: the chip's snare events against the human snares (F at +-50 ms, the reviewed window after warm-up:
D.8's L5 first part), and the role verdict (D.1): the share of the chip's events that fall where the chosen memory
predicted a snare for that cycle (+-50 ms), and the precision against the human snares of the events in and out of
pattern. Every number is reported per track, misses included; none is a pass mark (owner, 2026-12-03).

    python tests/tracker/snare_memory_study.py --harness build/tracker_harness [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confidence_study as C  # noqa: E402
import cusum_arl as ARL  # noqa: E402
import cycle_choice_study as CS  # noqa: E402
import cycle_choice_xref as CX  # noqa: E402
import harness_lag as HL  # noqa: E402
import pattern_sequence_study as PS  # noqa: E402
import pattern_sequence_xref as PX  # noqa: E402
import repetition as REP  # noqa: E402
import rhythm_xref as X  # noqa: E402
import snare_xref as SX  # noqa: E402
import verdict as V  # noqa: E402

FPS = 62.5
DECISION_FRAMES = 2       # the snare score's nominal decision latency (D.3); the chip's events carry their own (dframe)
TOL = 0.05
HORIZONS = C.HORIZONS
FORMS = ("1x", "table", "chosen", "bar")
EVIDENCE = ("human", "high", "s3", "nrf", "nrf_heldout", "nrf_tau")   # nrf: SnareWeights.h, in-sample; nrf_heldout:
#   each track's leave-one-track-out fold at the fold's tau (chosen by hit F); nrf_tau: the same p at the tau chosen
#   by the other tracks' T3s (loto_tau): the verdict's stream since 2026-12-07
VERDICT_EV = "nrf_tau"
TAUS = tuple(round(0.05 * k, 2) for k in range(1, 20))   # the tau grid (stage A's TAUS)
TAU_FORM, TAU_H = "chosen", 1                            # what tau is chosen by: the verdict's form and horizon
# The bar (proposed, as the plan's 4.24: the owner may change it): the chip's snare events against the evidence the chip
# had before (high), on the form carried (chosen): the mean T3s up, and no track down by more than BAR_DROP.
BAR_FORM = "chosen"
BAR_DROP = 0.02

Provider = Callable[[int], list]


# --- evidence ------------------------------------------------------------------------------------------------------


def chip_events(dump: np.ndarray) -> list[tuple[int, int]]:
    """(candidate frame, decision frame) of every event in a snare dump: the decision's own frame (dframe), which an
    overrun can put more than DECISION_FRAMES after the candidate (the clock jumps by the frames lost)."""
    if not len(dump):
        return []
    if "dframe" not in dump.dtype.names:
        raise ValueError("snare dump without the decision frame (dframe): a harness older than 2026-12-07")
    ev = dump[dump["event"] > 0]
    return [(int(n), int(d)) for n, d in zip(ev["frame"], ev["dframe"])]


def causal_events(events: list[tuple[int, int]], frame: int) -> list[int]:
    """The events the chip knows at `frame`: decided by then (their candidate frames)."""
    return [n for n, dec in events if dec <= frame]


def latency(events: list[tuple[int, int]]) -> int:
    """The events' decision latency (frames from candidate to decision; 0 for events decided at their own frame)."""
    return max((dec - n for n, dec in events), default=0)


def provider_of(events: list[tuple[int, int]]) -> Provider:
    """The events a memory has when it scores the cycle a report at `frame` ends: those decided by `frame` + their
    decision latency. The cycle's window ends half a bin before the next start, less than a frame before its report, so
    an event in its last `latency` frames is decided only after the report. Scored at the report it was lost: too late
    for its own cycle, and before the next cycle's window (plan 10 item 7: the snare score decides 2 frames late and
    on-beat snares sit at a beat cycle's end, so moving every start 0.1-0.2 frame later lost nearly all of them on
    techno-deep-ambience and trance-infected-vibes). Waiting the latency adds no later event to the window (it ends
    before the report); the memory's next prediction is made that much later."""
    lat = latency(events)
    return lambda frame: causal_events(events, frame + lat)


def constant(frames: list[int]) -> Provider:
    return lambda frame: frames


# --- the memories over the chip's cycles (the studies' loops with an evidence provider) -----------------------------


def kick_provider(run: X.Run) -> Provider:
    """The chip's kick events as its RhythmSignals saw them at each cycle call: the onFrame calls before that call in
    the trace (the order cycle_choice_xref.replay reads them in), so today's memory driven by it is the chip's own."""
    seen, at, pk = [], {}, 0
    for kind, ins, o in run.trace:
        if kind == "F":
            if o[X.O_KICKS] > pk:
                seen.append(int(ins[0]))
            pk = o[X.O_KICKS]
        elif kind == "C":
            at.setdefault(int(ins[0]), len(seen))
    return lambda frame: seen[:at[frame]]


def table_wraps(run: X.Run, events: Provider, new_slot: bool = False, gate: bool = False) -> list[PS.Wrap]:
    """pattern_sequence_study.snare_wraps, the evidence at each cycle call from `events` (its loop, its lock).
    new_slot: S3 with the section reset on a new slot (plan 4.7, 2026-12-06). gate: S3 learns through the kick gate on
    the chip's kick-evidence decisions (plan 4.25; the chip's own kick memory since 2026-12-06)."""
    rp = PX.Replay(new_slot=new_slot, decisions=run.decisions if gate else None)
    prev, out = None, []
    for i, (kind, ins, o) in enumerate(run.trace):
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), at=i, cyc=(prev[0], prev[1]),
                     nxt=(frame, back))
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


def choice_wraps(run: X.Run, events: Provider, beat_f: float, new_slot: bool = False,
                 gate: bool = False) -> list[CS.Wrap]:
    """cycle_choice_study.snare_wraps, the evidence at each cycle call from `events` (its loop, its lock rule). gate: as
    table_wraps."""
    rp = CX.Replay(new_slot=new_slot, decisions=run.decisions if gate else None)
    prev, out = None, []
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), (prev[0], prev[1]), (frame, back), at=i)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
        if rp.rep is None:
            continue
        cands = [(c.n, c.ptr, c.a, c.b) if c is not None else None for c in rp.cc.cands]
        w = CS.make_wrap(frame, period, rp.rep.nb, rp.rep.cycle_s * FPS, (rp.rep.alpha, rp.rep.beta), cands,
                         rp.cc.chosen, beat_f, back=back)
        if w is not None:
            out.append(w)
    return out


def t3s_windows(run: X.Run, events: Provider, snares: np.ndarray, starts: list[float], lag: float, beat_f: float,
                new_slot: bool = False, gate: bool = False) -> dict:
    """T3s per form and horizon, per window, through the studies' own t3_table. `snares`: the truth scored against
    (the human snares; the human kicks for the kick memory). gate: the kick gate (the kick memory). Every form on the
    windows all the forms cover (verdict.shared)."""
    tw = PS.t3_table(table_wraps(run, events, new_slot, gate), snares, starts, lag)
    cw = CS.t3_table(choice_wraps(run, events, beat_f, new_slot, gate), snares, starts, lag, ("1x", "bar", "chosen"))
    src = {"1x": (tw, "1x"), "table": (tw, "table"), "chosen": (cw, "chosen"), "bar": (cw, "bar")}
    return V.shared({f"{f}_h{h}": list(t.get((k, h), [])) if t else None for f, (t, k) in src.items()
                     for h in HORIZONS})


def window_means(w: dict | None) -> dict | None:
    """{key: per-window T3} -> {key: mean} (None where nothing is scored)."""
    return None if w is None else {k: (PS.mean(v) if v else None) for k, v in w.items()}


def shared_means(tables: dict) -> dict:
    """{name: {key: per-window T3}} -> {name: {key: mean}}, every name on the windows all of them cover
    (verdict.shared): what any two of them are compared on (plan section 6, 2026-12-07)."""
    return {n: window_means(w) for n, w in V.shared(tables).items()}


def shared_snare_means(per_variant: dict[str, dict]) -> dict[str, dict]:
    """{variant: {ev: {h: windows}}} -> {variant: {ev: {h: mean}}}: per evidence and horizon, every variant on the
    windows all of them score (verdict.shared; plan section 6, 2026-12-07). The phase filter's and the hi-hat grid's
    variants (each a run of its own)."""
    out = {n: {} for n in per_variant}
    evs = {e for v in per_variant.values() for e in v}
    for ev in evs:
        for h in HORIZONS:
            sh = V.shared({n: (v.get(ev) or {}).get(h) for n, v in per_variant.items()})
            for n, w in sh.items():
                out[n].setdefault(ev, {})[h] = V.window_mean(w) if w is not None else None
    return out


def t3s(run: X.Run, events: Provider, snares: np.ndarray, starts: list[float], lag: float, beat_f: float,
        new_slot: bool = False, gate: bool = False) -> dict:
    """T3s per form and horizon (window means) of one stream on its own windows. A study that compares streams
    uses t3s_windows and shared_means instead."""
    return window_means(t3s_windows(run, events, snares, starts, lag, beat_f, new_slot, gate))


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


# --- the held-out snare evidence --------------------------------------------------------------------------------------


def heldout_scores(frames: np.ndarray, fold: tuple[dict, object], restarts=()) -> list[tuple[int, int, float]]:
    """(candidate frame, decision frame, p) of every scored candidate the chip's snare score gives with one fold's
    weights: the reference (snare_stage_d_ref.SnareRef) on the run's exact frame dump, candidates from upulse (the chip's
    shadow picker at any bias). The decision frame is the clock at the decision row (an overrun moves it by more than
    DECISION_FRAMES). fold: (weights fitted without this track, the nRF52840's variant). restarts: the chip's new-track
    signals (the harness's --snare-restarts): the normaliser restarts after each, as on the chip."""
    import snare_stage_d_ref as DR
    weights, variant = fold
    sframe = frames["sframe"].astype(np.int64)
    out = DR.run(frames, weights, variant, pulse="upulse", restarts=restarts)
    return [(int(sframe[o["n"]]), int(sframe[o["decided"]]), float(o["p"])) for o in out if o["scored"]]


def events_at(scores: list[tuple[int, int, float]], tau: float) -> list[tuple[int, int]]:
    """The events of a rule on the reported p: p >= tau (the chip's global rule at another tau; D.1)."""
    return [(n, d) for n, d, p in scores if p >= tau]


def heldout_events(frames: np.ndarray, fold: tuple[dict, object], restarts=()) -> list[tuple[int, int]]:
    """(candidate frame, decision frame) of the events the chip's snare score gives with one fold's weights, at the
    fold's own tau (chosen by hit F inside the fold)."""
    return events_at(heldout_scores(frames, fold, restarts), float(fold[0]["tau"]))


def heldout_folds(rows_d: list[dict], variant) -> dict[str, dict]:
    """Each review's leave-one-track-out weights for the chip's nRF52840 variant: snare_stage_d_study.final_weights
    (the chip's own fit: the global rule, chosen inside the fold) on every other review's stage D rows (-50 dB,
    exact dump). The held-out track never reaches its fold."""
    import snare_stage_d_study as SD
    return {r["track"]: SD.final_weights([x for x in rows_d if x["track"] != r["track"]], variant) for r in rows_d}


# --- tau by held-out snare prediction (2026-12-07) -----------------------------------------------------------------


def tau_sweep(run: X.Run, scores: list[tuple[int, int, float]], snares: np.ndarray, end: float, beat_f: float,
              taus=TAUS) -> dict[float, float | None]:
    """The memory's T3s (TAU_FORM, TAU_H) on the events of each tau, held-out p, each on the windows all the taus
    cover: {tau: mean}."""
    lag = HL.CANDIDATE_S
    st = PS.window_starts(end - lag)
    win = {}
    for tau in taus:
        cw = CS.t3_table(choice_wraps(run, provider_of(events_at(scores, tau)), beat_f), snares, st, lag,
                         (TAU_FORM,))
        win[tau] = list(cw.get((TAU_FORM, TAU_H), [])) if cw else None
    return {tau: (V.window_mean(w) if w is not None else None) for tau, w in V.shared(win).items()}


def loto_tau(sweeps: dict[str, dict[float, float | None]]) -> dict[str, float]:
    """Each track's tau: the best mean T3s over the other tracks (ties to the lower tau); its own never counts."""
    out = {}
    for k in sweeps:
        best = None
        for tau in sorted({t for s in sweeps.values() for t in s}):
            v = [s[tau] for j, s in sweeps.items() if j != k and s.get(tau) is not None]
            if not v:
                continue
            m = float(np.mean(v))
            if best is None or m > best[0] + 1e-12:
                best = (m, tau)
        if best is None:
            raise ValueError(f"no tau scored on the tracks other than {k}")
        out[k] = best[1]
    return out


# --- the section reset's slot-hit rates (2026-12-07) ----------------------------------------------------------------


def slot_trials(run: X.Run, events: Provider) -> list[dict]:
    """Today's memory (S3's counts as the cycle choice replay learns them, no reset) over the chip's cycles: on every
    learned cycle, the slots the section reset would test (repetition.quiet_slots on the counts before learning, after
    a novelty event's quarter) and whether each was hit (a snapped hit within +-1 bin: repetition.dilate). Per run of
    unchanged bins (a remap, reset or re-formation starts a new group): {"nb", "tested", "hits"} per bin."""
    rp = CX.Replay()
    first_lock = X.first_lock_tracker()
    prev, groups, cur = None, [], None
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rep0 = rp.rep
            a = rep0.alpha.copy() if rep0 is not None else None
            b = rep0.beta.copy() if rep0 is not None else None
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), (prev[0], prev[1]), (frame, back), at=i)
            e = rp.log[-1]
            learned = (rep0 is not None and rp.rep is rep0 and e["on_lock"] and not e["frozen"] and not e["formed"]
                       and e.get("remap") in (None, "same") and e["hits"] is not None and len(a) == rp.rep.nb)
            if learned:
                if e["novelty"]:
                    a, b = a * REP.NOVELTY_KEEP, b * REP.NOVELTY_KEEP
                quiet = REP.quiet_slots(a, b)
                hit = REP.dilate(REP.snap(np.asarray(e["hits"], bool), (a + REP.PRIOR) / (a + b + 2 * REP.PRIOR)))
                if cur is None:
                    cur = {"nb": len(a), "tested": np.zeros(len(a), int), "hits": np.zeros(len(a), int)}
                    groups.append(cur)
                cur["tested"] += quiet
                cur["hits"] += quiet & hit
            else:
                cur = None
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
    return [{"nb": g["nb"], "tested": g["tested"].tolist(), "hits": g["hits"].tolist()} for g in groups]


# --- one review ---------------------------------------------------------------------------------------------------


def run_review(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    """One review's harness run at the device level (pattern bias 0.3, the default) with every dump the study reads,
    kept on disk for the study's passes (each pass reloads it): its paths."""
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, decode
    d = tmpd / stem
    d.mkdir(parents=True, exist_ok=True)
    pcm = d / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    sn, snf, rs = d / "snare.csv", d / "snare_full.csv", d / "restarts.csv"
    # the frame dump X.harness always writes, printed exactly (%.9g): the held-out snare score reads it
    files = X.harness(exe, pcm, d, ["--onset-pattern-bias=0.3", f"--snare-dump={sn}", f"--snare-full-dump={snf}",
                                    "--frame-features-exact=1", f"--snare-restarts={rs}"], fps=fps)
    pcm.unlink(missing_ok=True)
    return {"stem": stem, "dir": str(d), "files": {k: str(v) for k, v in files.items()}, "sn": str(sn),
            "snf": str(snf), "restarts": str(rs)}


class Review:
    """A kept run loaded with its truth: the run, the labels, the windows and the lags every stream is placed at."""

    def __init__(self, rv: dict):
        from blinky_scoring import adtof_refine as AR
        from blinky_scoring.drum_scoring import load_drum_labels
        from run_tracker_eval import CORPUS, WARMUP_S
        self.rv, self.stem = rv, rv["stem"]
        hpath = CORPUS / "drums_human" / f"{self.stem}.drums.json"
        self.labels = load_drum_labels(hpath, CORPUS / f"{self.stem}.onsets_consensus.json")
        self.ranges = json.loads(hpath.read_text())["reviewed_ranges"]
        self.run = X.load({k: Path(v) for k, v in rv["files"].items()})
        self.end = float(len(self.run.f_rows)) / FPS
        self.warmup = WARMUP_S
        kick_ev = X.frame_numbers(self.run)[X.fw_event_rows(self.run, X.O_KICKS)] / FPS
        self.kicks = np.asarray([k for k in self.labels.kicks if WARMUP_S <= k <= self.end], float)
        self.kchk = HL.known(kick_ev[kick_ev >= WARMUP_S], self.kicks, self.end - WARMUP_S, HL.KICK_EVENT_S,
                             f"{self.stem} kick events")
        self.snares = np.asarray([s for s in self.labels.snares if WARMUP_S <= s <= self.end], float)
        g = AR.track_grid(np.asarray(self.labels.kicks), np.asarray(self.labels.snares), self.end)
        self.beat_f = g["beat_s"] * FPS
        self.starts = PS.window_starts(self.end - self.kchk.lag_s)
        self.human = [int(round((s + self.kchk.lag_s) * FPS)) for s in self.labels.snares]
        self.high = [int(f) for f in X.frame_numbers(self.run)[X.fw_event_rows(self.run, X.O_HIGHS)]]
        self.frames = self.run.frames      # the exact frame dump (the held-out score reads it)
        self.restarts = SX.read_restarts(rv.get("restarts"))   # the chip's new-track signals

    def __str__(self) -> str:   # confidence_study.names_track names the track by it
        return self.stem

    def scores(self, fold: tuple[dict, object]) -> list[tuple[int, int, float]]:
        return heldout_scores(self.frames, fold, self.restarts)

    def chip(self, which: str) -> list[tuple[int, int]]:
        return chip_events(SX.read_dump(Path(self.rv["sn" if which == "nrf" else "snf"])))

    def lag_check(self, ev: list[tuple[int, int]], tag: str) -> HL.LagCheck:
        """The chip's snare events at the frame clock's known lag, the search a cross-check."""
        t = np.asarray([n / FPS for n, _ in ev], float)
        return HL.known(t[t >= self.warmup], self.snares, self.end - self.warmup, HL.CANDIDATE_S,
                        f"{self.stem} {tag} snare events")


def snare_streams(rv: Review, chip_ev: dict[str, list[tuple[int, int]]]) -> dict[str, tuple[Provider, float]]:
    """Every snare stream's provider and lag: the human snares (constant, at the kick events' lag), the high-band
    events (decided at their own frame) and each chip stream (causal: decided by the scored frame plus the stream's
    decision latency, provider_of) at the frame clock's known lag."""
    out = {"human": (constant(rv.human), rv.kchk.lag_s), "high": (provider_of([(f, f) for f in rv.high]),
                                                                   rv.kchk.lag_s)}
    for tag, ev in chip_ev.items():
        out[tag] = (provider_of(ev), HL.CANDIDATE_S)
    return out


@C.names_track()
def study_track(rv: Review, fold: tuple[dict, object] | None = None, tau: float | None = None) -> dict:
    """One review, today's memories. fold: this track's held-out snare weights and the nRF52840 variant (heldout_folds):
    stream "nrf_heldout" at the fold's tau and, given tau (loto_tau), "nrf_tau" at it. The committed SnareWeights.h was
    fitted on all 15 reviews, so stream "nrf" is in-sample. Keeps every stream's T3s windows ("_win") for the reset's
    pass, which compares on the windows all of them cover; and the section reset's slot trials on the verdict's
    stream."""
    import snare_stage_a_study as SA
    snares, end = rv.snares, rv.end
    out = {"track": rv.stem, "snares": int(len(snares)), "kick_lag": rv.kchk.as_dict(), "events": {}, "role": {}}
    win = SA.window_mask(snares, rv.ranges, rv.warmup, end)
    hi_t = np.asarray([f / FPS for f in rv.high], float)
    out["events"]["high"] = SA.prf(snares[win], hi_t[SA.window_mask(hi_t - rv.kchk.lag_s, rv.ranges, rv.warmup, end)]
                                   - rv.kchk.lag_s)
    chip_ev = {"s3": rv.chip("s3"), "nrf": rv.chip("nrf")}
    if fold is not None:
        sc = rv.scores(fold)
        chip_ev["nrf_heldout"] = events_at(sc, float(fold[0]["tau"]))
        if tau is not None:
            chip_ev["nrf_tau"] = events_at(sc, tau)
            out["tau"] = {"t3s": tau, "fold_f": float(fold[0]["tau"])}
        # the same reference with the committed weights must give the chip's own events (the dump is the chip's)
        chip_ref = heldout_events(rv.frames, SX.weights_and_variant(SX.header_sources()["nrf"]), rv.restarts)
        out["snare_restarts"] = len(rv.restarts)   # new-track signals in the run (S3 30 s silence resets)
        out["heldout_check"] = {"reference_events": len(chip_ref), "chip_events": len(chip_ev["nrf"]),
                                "differ": len(set(chip_ref) ^ set(chip_ev["nrf"]))}
    for tag, ev in chip_ev.items():
        chk = rv.lag_check(ev, tag)
        lab = np.asarray([n / FPS for n, _ in ev], float) - chk.lag_s
        out["events"][tag] = {**SA.prf(snares[win], lab[SA.window_mask(lab, rv.ranges, rv.warmup, end)]),
                              "lag": chk.as_dict()}
    streams = snare_streams(rv, chip_ev)
    sw: dict = {}
    if len(snares) >= 8:
        for tag, (prov, lag) in streams.items():
            sw[tag] = t3s_windows(rv.run, prov, snares, PS.window_starts(end - lag), lag, rv.beat_f)
            if tag in chip_ev:
                ev_t = np.asarray([n / FPS for n, _ in chip_ev[tag]], float)
                out["role"][tag] = role(ev_t[ev_t >= rv.warmup], choice_wraps(rv.run, prov, rv.beat_f), snares, lag)
    out["_win"] = sw
    out["_kick_today"] = t3s_windows(rv.run, kick_provider(rv.run), rv.kicks, rv.starts, rv.kchk.lag_s, rv.beat_f,
                                     gate=True)
    ev_v = VERDICT_EV if VERDICT_EV in chip_ev else "nrf"
    out["slots"] = {"stream": ev_v, "groups": slot_trials(rv.run, streams[ev_v][0])}
    return out


RESET_EVIDENCE = ("human", "high", "nrf", "nrf_heldout", "nrf_tau")


def reset_part(rv: Review, h: int, fold: tuple[dict, object] | None = None, tau: float | None = None) -> dict:
    """One review's memories with the section reset at threshold h: the reset streams' and the kick memory's T3 windows
    and the reset times."""
    chip_ev = {"nrf": rv.chip("nrf")}
    if fold is not None:
        sc = rv.scores(fold)
        chip_ev["nrf_heldout"] = events_at(sc, float(fold[0]["tau"]))
        if tau is not None:
            chip_ev["nrf_tau"] = events_at(sc, tau)
    streams = {k: v for k, v in snare_streams(rv, chip_ev).items() if k in RESET_EVIDENCE}
    out = {"_win": {}, "resets": {}}
    if len(rv.snares) >= 8:
        for tag, (prov, lag) in streams.items():
            out["_win"][tag] = t3s_windows(rv.run, prov, rv.snares, PS.window_starts(rv.end - lag), lag, rv.beat_f,
                                           new_slot=h)
            out["resets"][tag] = new_slot_resets(rv.run, prov, h=h)
    kp = kick_provider(rv.run)
    out["_kick_reset"] = t3s_windows(rv.run, kp, rv.kicks, rv.starts, rv.kchk.lag_s, rv.beat_f, new_slot=h, gate=True)
    out["resets"]["kick"] = new_slot_resets(rv.run, kp, gate=True, h=h)
    return out


def finish_row(row: dict, reset: dict | None) -> dict:
    """The review's means: the snare streams today and with the reset on the windows all of them cover, the kick memory's
    two on theirs (plan section 6, 2026-12-07)."""
    row = dict(row)
    sw = {"T3s": row.pop("_win"), "T3s_reset": (reset or {}).get("_win", {})}
    ssh = V.shared(sw)
    row["T3s"] = {k: window_means(v) for k, v in ssh["T3s"].items()}
    row["T3s_reset"] = {k: window_means(v) for k, v in ssh["T3s_reset"].items()}
    today = row.pop("_kick_today")
    row["T3_kick"] = shared_means({"today": today, "reset": reset["_kick_reset"]} if reset else {"today": today})
    row["T3_kick"].setdefault("reset", {})
    row["resets"] = (reset or {}).get("resets", {})
    return row


def new_slot_resets(run: X.Run, events: Provider, gate: bool = False, h: bool | int = True) -> list[float]:
    """The times (s) S3 reset on a new slot, driven by `events` over the chip's cycles (cycle_choice_xref.Replay), at
    threshold h (True: repetition.SLOT_H). gate: the kick gate (the kick memory)."""
    rp = CX.Replay(new_slot=h, decisions=run.decisions if gate else None)
    prev = None
    first_lock = X.first_lock_tracker()
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), (prev[0], prev[1]), (frame, back), at=i)
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
    return [round(e["start"] / FPS, 2) for e in rp.log if e.get("new_slot")]


# --- report -------------------------------------------------------------------------------------------------------------


def f3(v) -> str:
    return "-" if v is None else f"{v:.3f}"


def events_check(rows: list[dict], ev: str = "nrf_tau", base: str = "high") -> dict:
    """The snare events' F against the human snares, one stream against another per review (paired), with
    verdict.summarize's numbers: e.g. the held-out snare score's events against the high-band events the chip had."""
    diffs = {}
    for r in rows:
        a, b = (r["events"].get(ev) or {}).get("f"), (r["events"].get(base) or {}).get("f")
        if a is not None and b is not None:
            diffs[r["track"]] = round(a - b, 3)
    return V.summarize(diffs)


def mean_of(rows, get) -> float | None:
    v = [get(r) for r in rows]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.mean(v)), 3) if v else None


def bar_check(rows: list[dict], h: int = 1, form: str = BAR_FORM, ev: str = VERDICT_EV) -> dict:
    """The proposed bar per horizon: T3s of the chip's snare events (ev) against the high-band events on `form`, per
    track (tracks where both are measured) and on the mean."""
    pairs = []
    for r in rows:
        a, b = (r["T3s"].get("high") or {}).get(f"{form}_h{h}"), (r["T3s"].get(ev) or {}).get(f"{form}_h{h}")
        if a is not None and b is not None:
            pairs.append((r["track"], a, b))
    if not pairs:
        return {"n": 0, "met": False, "mean_high": None, "mean_snare": None, "mean_delta": 0.0, "up": 0, "down": 0,
                "down_tracks": [], "verdict": V.summarize({})}
    mh, ms = float(np.mean([a for _, a, _ in pairs])), float(np.mean([b for _, _, b in pairs]))
    down = [t for t, a, b in pairs if b < a - BAR_DROP]
    return {"n": len(pairs), "mean_high": round(mh, 3), "mean_snare": round(ms, 3), "mean_delta": ms - mh,
            "up": sum(b > a for _, a, b in pairs), "down": len(down), "down_tracks": down,
            "met": ms > mh and not down,
            "verdict": V.summarize({t: round(b - a, 3) for t, a, b in pairs}, V.snare_noise(form, ev))}


def tau_report(sweeps: dict, taus: dict, rows: list[dict]) -> list[str]:
    """The tau sweep (held-out p): each tau's mean T3s over the tracks, each track's leave-one-track-out tau beside its
    fold's F-chosen tau, and the events' precision at both."""
    grid = sorted({t for s in sweeps.values() for t in s})
    L = ["", f"### The snare score's threshold by held-out snare prediction ({TAU_FORM}, h = {TAU_H}; review item 1)", "",
         "Mean T3s over the reviews per tau (each review's held-out weights; on the windows every tau covers):", "",
         "| tau | " + " | ".join(f"{t:.2f}" for t in grid) + " |", "|---|" + "---|" * len(grid),
         "| mean T3s | " + " | ".join(f3(mean_of(list(sweeps.values()), lambda s, t=t: s.get(t))) for t in grid) + " |",
         "", "| track | tau by T3s (the other tracks) | tau by F (the fold) | T3s at its tau | T3s at the fold's tau | "
         "P / R / F at its tau | P / R / F at the fold's |", "|---|---|---|---|---|---|---|"]
    by = {r["track"]: r for r in rows}
    for t, tau in taus.items():
        r = by.get(t, {})
        e = r.get("events", {})
        ft = (r.get("tau") or {}).get("fold_f")
        sw = sweeps.get(t, {})
        prf = lambda d: f"{f3(d.get('p'))} / {f3(d.get('r'))} / {f3(d.get('f'))}"  # noqa: E731
        L.append(f"| {t} | {tau:.2f} | {'-' if ft is None else f'{ft:.2f}'} | {f3(sw.get(tau))} | "
                 f"{f3(sw.get(round(ft, 2)) if ft is not None else None)} | {prf(e.get('nrf_tau') or {})} | "
                 f"{prf(e.get('nrf_heldout') or {})} |")
    return L


def h_report(h_info: dict) -> list[str]:
    """The section reset's threshold by average run lengths (review item 3)."""
    if not h_info:
        return []
    h = h_info["h"]
    L = ["", "### The section reset's threshold by average run lengths (cusum_arl.py; review item 3)", "",
         f"Slot trials on {h_info['stream']} (today's memory): per review the tested slots below the gate's 1/4 (the "
         f"null) and those at or above it while tested (rises). Target: mean per-review family-wise false-alarm "
         f"probability <= {ARL.FWER_TARGET}.", "",
         "| track | null slots | median rate | 90th pct rate | rises | FWER at h = 29 | FWER at the chosen h |",
         "|---|---|---|---|---|---|---|"]
    for t, d in h_info["tracks"].items():
        rates = [r for r, _ in d["null"]]
        L.append(f"| {t} | {len(rates)} | {f3(float(np.median(rates)) if rates else None)} | "
                 f"{f3(float(np.percentile(rates, 90)) if rates else None)} | {d['rises']} | {f3(d['fwer_29'])} | "
                 f"{f3(d['fwer_h'])} |")
    L += ["", f"CHOSEN H: {h} (mean FWER {f3(h_info['tried'].get(h)) if h else '-'}; at 29: "
          f"{f3(h_info['tried'].get(ARL.H_FILL))}). ARL0 at 1/4: 29 -> {ARL.arl(ARL.H_FILL, 0.25):.0f}"
          + (f", {h} -> {ARL.arl(h, 0.25):.0f}" if h else "") + " cycles; ARL1 at p 0.46 (techno-dub's backbeat): 29 -> "
          f"{ARL.arl(ARL.H_FILL, 0.46):.1f}" + (f", {h} -> {ARL.arl(h, 0.46):.1f}" if h else "") + "; at p 0.5: 29 -> "
          f"{ARL.arl(ARL.H_FILL, 0.5):.1f}" + (f", {h} -> {ARL.arl(h, 0.5):.1f}" if h else "") + " cycles."]
    return L


def report(rows: list[dict], extra: dict | None = None) -> str:
    extra = extra or {}
    L = ["## Snares in the pattern: the chip's snare events as memory evidence (T3s, reported only)", "",
         f"{len(rows)} complete reviews. Evidence: human snares (the ceiling), the ESP32-S3's configuration (s3), the "
         "nRF52840's (nrf); events causal (decided by the cycle's scoring frame).", "",
         "### Snare events against the human snares (F at +-50 ms, reviewed window)", "",
         "| track | snares | high-band events P / R / F | s3 P / R / F | nrf P / R / F | nrf held out P / R / F | "
         "nrf held out, tau by T3s P / R / F |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {r['snares']} | " + " | ".join(
            f"{f3((e.get(t) or {}).get('p'))} / {f3((e.get(t) or {}).get('r'))} / {f3((e.get(t) or {}).get('f'))}"
            for t in ("high", "s3", "nrf", "nrf_heldout", "nrf_tau")) + " |")
    L.append("| **mean** | | " + " | ".join(
        f"{f3(mean_of(rows, lambda r: (r['events'].get(t) or {}).get('p')))} / "
        f"{f3(mean_of(rows, lambda r: (r['events'].get(t) or {}).get('r')))} / "
        f"**{f3(mean_of(rows, lambda r: (r['events'].get(t) or {}).get('f')))}**"
        for t in ("high", "s3", "nrf", "nrf_heldout", "nrf_tau")) + " |")
    for ev in ("nrf_heldout", "nrf_tau", "nrf"):
        L.append(f"EVENT F ({ev} - high, paired per review): {V.line(events_check(rows, ev))}")
    if extra.get("sweeps"):
        L += tau_report(extra["sweeps"], extra["taus"], rows)
    L += h_report(extra.get("h_info") or {})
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
        L.append(f"- h = {h}, held-out events, tau by T3s (the verdict's): mean {f3(bc['mean_high'])} -> "
                 f"{f3(bc['mean_snare'])}: {V.line(bc['verdict'])}")
        bc = bar_check(rows, h, ev="nrf_heldout")
        L.append(f"  - held-out events, the fold's tau by F (until 2026-12-07): mean {f3(bc['mean_high'])} -> "
                 f"{f3(bc['mean_snare'])}: {V.line(bc['verdict'])}")
        bc = bar_check(rows, h, ev="nrf")
        L.append(f"  - in-sample events (SnareWeights.h, history): mean {f3(bc['mean_high'])} -> "
                 f"{f3(bc['mean_snare'])}: {V.line(bc['verdict'])}")
    L.append("HELD-OUT CHECK (the reference with the committed weights against the chip's own events on its dump): "
             + "; ".join(f"{r['track']} {r['heldout_check']}" for r in rows if r.get("heldout_check")))
    L += reset_report(rows)
    L += ["", "### Role verdict (D.1): events where the chosen memory predicted a snare (+-50 ms), reported only", "",
          "| track | s3 events / in share / precision in / out | nrf events / in share / precision in / out |",
          "|---|---|---|"]
    for r in rows:
        L.append(f"| {r['track']} | " + " | ".join(
            f"{(r['role'].get(t) or {}).get('events', '-')} / {f3((r['role'].get(t) or {}).get('in_share'))} / "
            f"{f3((r['role'].get(t) or {}).get('prec_in'))} / {f3((r['role'].get(t) or {}).get('prec_out'))}"
            for t in ("s3", "nrf")) + " |")
    return "\n".join(L)


def reset_cell(today, reset) -> str:
    return f"{f3(today)} -> {f3(reset)}"


def reset_bar(rows: list[dict], h: int, base: str, form: str = BAR_FORM, ev: str = VERDICT_EV) -> dict:
    """The proposed snare bar with the reset: the snare events (nrf) through the memory with the reset, against the
    high-band events through `base` ("today": the memory as on the chip; "reset": the same memory). Mean up, no track
    down by more than BAR_DROP."""
    pairs = []
    for r in rows:
        hi = (r["T3s"].get("high") if base == "today" else r["T3s_reset"].get("high")) or {}
        sn = r["T3s_reset"].get(ev) or {}
        a, b = hi.get(f"{form}_h{h}"), sn.get(f"{form}_h{h}")
        if a is not None and b is not None:
            pairs.append((r["track"], a, b))
    return _pairs_bar(pairs, V.snare_noise(form))   # ev: the held-out events at the T3s tau by default (2026-12-07)


def kick_bar(rows: list[dict], h: int = 1, form: str = BAR_FORM) -> dict:
    """The kick memory with the reset against today's, on the chip's kick events: must not hurt (mean not down, no
    track down by more than BAR_DROP)."""
    pairs = [(r["track"], r["T3_kick"]["today"].get(f"{form}_h{h}"), r["T3_kick"]["reset"].get(f"{form}_h{h}"))
             for r in rows]
    pairs = [p for p in pairs if p[1] is not None and p[2] is not None]
    b = _pairs_bar(pairs, V.kick_noise(form))
    b["met"] = bool(pairs) and b["mean_delta"] >= 0 and not b["down_tracks"]
    return b


def _pairs_bar(pairs, noise: dict | None = None) -> dict:
    if not pairs:
        return {"n": 0, "met": False, "mean_a": None, "mean_b": None, "mean_delta": 0.0, "up": 0, "down_tracks": [],
                "verdict": V.summarize({})}
    ma, mb = float(np.mean([a for _, a, _ in pairs])), float(np.mean([b for _, _, b in pairs]))
    down = [t for t, a, b in pairs if b < a - BAR_DROP]
    return {"n": len(pairs), "mean_a": round(ma, 3), "mean_b": round(mb, 3), "mean_delta": mb - ma,
            "up": sum(b > a for _, a, b in pairs), "down_tracks": down, "met": mb > ma and not down,
            "verdict": V.summarize({t: round(b - a, 3) for t, a, b in pairs}, noise)}


def reset_report(rows: list[dict]) -> list[str]:
    L = ["", "## The section reset on a new slot (plan 4.7, 2026-12-06; its h by ARL since 2026-12-07): today -> with the "
         "reset, every form and horizon",
         "", "New-slot resets per track (s): " + "; ".join(
             f"{r['track']}: " + ", ".join(f"{k} {len(v)}" for k, v in r.get("resets", {}).items()) for r in rows)]
    for tag in RESET_EVIDENCE + ("kick",):
        for h in HORIZONS:
            what = "T3 (the chip's kick events, against the human kicks)" if tag == "kick" else f"T3s ({tag})"
            L += ["", f"### {what}, h = {h}: today -> reset", "", "| track | " + " | ".join(FORMS) + " |",
                  "|---|" + "---|" * len(FORMS)]

            def get(r, which, f):  # noqa: E306
                if tag == "kick":
                    return r["T3_kick"][which].get(f"{f}_h{h}")
                src = r["T3s"] if which == "today" else r["T3s_reset"]
                return (src.get(tag) or {}).get(f"{f}_h{h}")
            for r in rows:
                L.append(f"| {r['track']} | " + " | ".join(reset_cell(get(r, "today", f), get(r, "reset", f))
                                                          for f in FORMS) + " |")
            L.append("| **mean** | " + " | ".join(
                f"**{reset_cell(mean_of(rows, lambda r: get(r, 'today', f)), mean_of(rows, lambda r: get(r, 'reset', f)))}**"
                for f in FORMS) + " |")
    L += ["", f"### The bars ({BAR_FORM}): mean up and no track down by more than {BAR_DROP}", ""]
    for h in HORIZONS:
        for base in ("today", "reset"):
            b = reset_bar(rows, h, base)
            L.append(f"- snare (h = {h}): the snare events with the reset against the high-band events {'as on the chip' if base == 'today' else 'with the reset'}: "
                     f"{f3(b['mean_a'])} -> {f3(b['mean_b'])}: {V.line(b['verdict'])}")
        k = kick_bar(rows, h)
        L.append(f"- kick (h = {h}): with the reset against today: {f3(k['mean_a'])} -> {f3(k['mean_b'])}: "
                 f"{V.line(k['verdict'])}")
    return L


def alarm_detail(run: X.Run, events: Provider, human: list[int], h: bool | int = True, n_cycles: int = 16) -> list[dict]:
    """Each new-slot alarm of the memory driven by `events` at threshold h: when, which slots, and whether the slot's
    rate rose. For the n_cycles learned cycles before and after the alarm (on the alarm's bins), the share of cycles with
    an event in the slot (+-1 bin) and with a human snare there. A rise in the events with no rise in the human snares
    is a false alarm (no section change at that slot); a rise in both is a real one."""
    rp = CX.Replay(new_slot=h)
    first_lock = X.first_lock_tracker()
    prev, cyc = None, []      # every learned cycle: (start, period, nb, event hits, human hits)
    alarms = []
    hum = np.asarray(human, float)
    for i, (kind, ins, o) in enumerate(run.trace):
        fl = first_lock(kind, ins, o)
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        if prev is not None:
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), (prev[0], prev[1]), (frame, back), at=i)
            e = rp.log[-1]
            if rp.rep is not None and e["on_lock"] and not e["frozen"] and e["hits"] is not None:
                nb = len(e["hits"])
                hh = REP.cycle_hits(hum / FPS, e["start"] / FPS, e["period"] / FPS, nb)
                cyc.append((e["start"], nb, REP.dilate(np.asarray(e["hits"], bool)), REP.dilate(hh)))
                if e.get("new_slot"):
                    alarms.append((len(cyc) - 1, tuple(rp.rep.last_alarm_bins)))
        prev = (frame, back, period, X.cycle_lock(fl, frame, back, o))
    out = []
    for k, bins in alarms:
        nb = cyc[k][1]

        def share(rng, col):
            c = [x for x in rng if x[1] == nb]
            return round(float(np.mean([any(x[col][b] for b in bins) for x in c])), 3) if c else None
        before, after = cyc[max(0, k - n_cycles):k], cyc[k + 1:k + 1 + n_cycles]
        out.append({"t": round(cyc[k][0] / FPS, 2), "bins": list(bins), "nb": nb,
                    "events_before": share(before, 2), "events_after": share(after, 2),
                    "human_before": share(before, 3), "human_after": share(after, 3)})
    return out


def diagnose(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path, bucket_s: float = 5.0,
             h: bool | int = True) -> str:
    """One review, per bucket of bucket_s: the chip's snare events (in-sample, SnareWeights.h) and the human snares in
    it; the cycle choice replay's cycles there (on the lock, frozen, re-formed, new-slot resets) and its chosen and 1x
    predictions (bins predicted at h = 1), for each evidence. Then every new-slot alarm (at threshold h) on the snare
    events with its slot's rate before and after, in the events and in the human snares (alarm_detail: a false alarm or
    a section change?). To find why a track's memory never predicts (snare doc 9 D.11), or why it resets."""
    rv = Review(run_review(stem, exe, fps, ffmpeg, tmpd))
    run, labels, end = rv.run, rv.labels, rv.end
    beat_f = rv.beat_f
    ev = rv.chip("nrf")
    human = [int(round((s + HL.KICK_EVENT_S) * FPS)) for s in labels.snares]
    streams = {"human": constant(human), "high": provider_of([(f, f) for f in rv.high]), "snare": provider_of(ev),
               "snare+reset": provider_of(ev)}   # the last: S3 with the section reset on a new slot (plan 4.7)
    L = [f"## Diagnosis: {stem} (beat {beat_f / FPS:.3f} s, {len(labels.snares)} human snares, {len(ev)} snare events, "
         f"{len(rv.high)} high-band events, {end:.0f} s; reset threshold {REP.SLOT_H if h is True else h})"]
    per = {}
    for tag, prov in streams.items():
        rp = CX.Replay(new_slot=h if tag.endswith("+reset") else False)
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
                             "formed": bool(e["formed"]), "new_slot": bool(e.get("new_slot")),
                             "hits": int(np.sum(e["hits"])) if e["hits"] is not None else 0,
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
        f"{tag}: cycles on / frozen / formed / new slot / hits / pmax / pred chosen / pred 1x / beats"
        for tag in streams) + " |")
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
                         f"{sum(x['formed'] for x in r)} / {sum(x['new_slot'] for x in r)} / "
                         f"{sum(x['hits'] for x in r)} / "
                         f"{(max(pm) if pm else float('nan')):.2f} / {sum(max(0, x.get('pred_chosen', 0)) for x in r)} / "
                         f"{sum(max(0, x.get('pred_1x', 0)) for x in r)} / "
                         f"{np.median([x['period_beats'] for x in r]):.2f}")
        L.append(f"| {t0:.0f} | {int(((hs >= t0) & (hs < t0 + bucket_s)).sum())} | "
                 f"{int(((ev_t >= t0) & (ev_t < t0 + bucket_s)).sum())} | " + " | ".join(cells) + " |")
        t0 += bucket_s
    L += ["", "NEW-SLOT ALARMS on the snare events (the slot's share of learned cycles with an event / a human snare "
          "there, 16 cycles before -> after; a rise in the events alone is a false alarm):"]
    for a in alarm_detail(run, provider_of(ev), human, h):
        L.append(f"- {a['t']:.2f} s, bins {a['bins']} of {a['nb']}: events {f3(a['events_before'])} -> "
                 f"{f3(a['events_after'])}; human snares {f3(a['human_before'])} -> {f3(a['human_after'])}")
    shutil.rmtree(rv.rv["dir"], ignore_errors=True)
    return "\n".join(L)


# --- the passes -------------------------------------------------------------------------------------------------------


@C.names_track()
def _sweep(stem: str, exe: str, fps: float, ffmpeg: str, tmp: str, fold: tuple[dict, object]) -> dict:
    rv = Review(run_review(stem, exe, fps, ffmpeg, Path(tmp)))
    return {"track": stem, "rv": rv.rv, "sweep": tau_sweep(rv.run, rv.scores(fold), rv.snares, rv.end, rv.beat_f)}


def sweep_job(job: tuple) -> dict:
    """Pass 1 (a process-pool job): the review's harness run (kept for the later passes) and its tau sweep on its own
    held-out p."""
    stem, exe, fps, ffmpeg, tmp, weights, variant = job
    return _sweep(stem, exe, fps, ffmpeg, tmp, (weights, variant))


def track_job(job: tuple) -> dict:
    """Pass 2: study_track on the kept run with the fold and the track's tau."""
    rv, weights, variant, tau = job
    return study_track(Review(rv), (weights, variant), tau)


@C.names_track()
def _reset(rv: Review, h: int, fold, tau) -> dict:
    return reset_part(rv, h, fold, tau)


def reset_job(job: tuple) -> dict:
    """Pass 3: the memories with the section reset at the chosen h."""
    rv, weights, variant, tau, h = job
    return _reset(Review(rv), h, (weights, variant), tau)


def choose_reset_h(rows: list[dict]) -> dict:
    """The reset's h from the rows' slot trials (cusum_arl.choose_h), and each review's numbers for the report."""
    tracks = {r["track"]: ARL.null_slots(r["slots"]["groups"]) for r in rows}
    h, tried = ARL.choose_h({t: n for t, (n, _) in tracks.items()})
    return {"h": h, "tried": {k: round(v, 4) for k, v in tried.items()}, "stream": rows[0]["slots"]["stream"],
            "tracks": {t: {"null": n, "rises": k, "fwer_29": ARL.fwer(ARL.H_FILL, n),
                           "fwer_h": ARL.fwer(h, n) if h else None} for t, (n, k) in tracks.items()}}


def main() -> int:
    from drum_errors_study import reviewed
    from parallel import map_tracks
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--diagnose", help="one review's per-bucket replay state and its new-slot alarms (not the study)")
    ap.add_argument("--diagnose-h", type=int, default=REP.SLOT_H, help="the reset threshold the diagnosis runs at")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    if a.diagnose:
        with tempfile.TemporaryDirectory() as tmp:
            text = diagnose(a.diagnose, a.harness, a.fps, ffmpeg, Path(tmp), h=a.diagnose_h)
        print(text)
        if a.json:
            a.json.write_text(json.dumps({"diagnosis": text}))
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(text + "\n")
        return 0
    import snare_stage_d_study as SD
    stems = reviewed()
    with tempfile.TemporaryDirectory() as tmp:
        sys.stdout.flush()
        # the chip's nRF52840 snare score held out per track (2026-12-07): stage D's rows at -50 dB (the fit's own
        # data), each track's weights fitted on the others
        rows_d = list(map_tracks(SD.one_track, [(s, SD.BASE, a.harness, a.fps, ffmpeg, tmp) for s in stems]))
        _, variant = SX.weights_and_variant(SX.header_sources()["nrf"])
        folds = heldout_folds(rows_d, variant)
        print("HELD-OUT FOLDS (nRF52840 variant, tau and lambda per track): "
              + ", ".join(f"{t} {w['tau']} {w['lam']}" for t, w in folds.items()), flush=True)
        runs = Path(tmp) / "runs"
        # pass 1: each review's run (kept) and its tau sweep; each track's tau from the others' sweeps
        sw = list(map_tracks(sweep_job, [(s, a.harness, a.fps, ffmpeg, str(runs), folds[s], variant) for s in stems]))
        sweeps = {r["track"]: r["sweep"] for r in sw}
        taus = loto_tau(sweeps)
        rvs = {r["track"]: r["rv"] for r in sw}
        print("TAU BY HELD-OUT T3S (leave one track out): " + ", ".join(f"{t} {x}" for t, x in taus.items()),
              flush=True)
        # pass 2: today's memories on every stream
        rows = list(map_tracks(track_job, [(rvs[s], folds[s], variant, taus[s]) for s in stems]))
        # the reset's h by average run lengths at the verdict stream's slot-hit rates; pass 3: the reset at it
        h_info = choose_reset_h(rows)
        h = h_info["h"] or ARL.H_MAX
        print(f"RESET H BY ARL: {h_info['h']} (mean FWER {h_info['tried'].get(h)})", flush=True)
        resets = list(map_tracks(reset_job, [(rvs[s], folds[s], variant, taus[s], h) for s in stems]))
    rows = [finish_row(r, x) for r, x in zip(rows, resets)]
    extra = {"sweeps": sweeps, "taus": taus, "h_info": h_info}
    text = report(rows, extra)
    print("\n" + text)
    if a.json:
        bars = {f"h{k}": {"snare_vs_high_today": reset_bar(rows, k, "today"),
                          "snare_vs_high_reset": reset_bar(rows, k, "reset"), "kick": kick_bar(rows, k)}
                for k in HORIZONS}
        snare_bars = {f"h{k}": {"verdict": bar_check(rows, k), "heldout_f_tau": bar_check(rows, k, ev="nrf_heldout"),
                                "in_sample": bar_check(rows, k, ev="nrf")} for k in HORIZONS}
        a.json.write_text(json.dumps({"tracks": rows, "reset_bars": bars, "snare_bars": snare_bars,
                                      "folds": {t: {"tau": w["tau"], "lam": w["lam"]} for t, w in folds.items()},
                                      "extra": extra},
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
