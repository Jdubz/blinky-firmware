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
frame the cycle is scored at (causal_events). A memory of such events scores a cycle once every event in its window is
decided, the events' decision latency after the cycle's report (provider_of; plan section 10 item 7). The memories are the references L3 shows equal the chip's code, run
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
import verdict as V  # noqa: E402

FPS = 62.5
DECISION_FRAMES = 2       # the snare score decides 2 frames after the candidate (D.3)
TOL = 0.05
HORIZONS = C.HORIZONS
FORMS = ("1x", "table", "chosen", "bar")
EVIDENCE = ("human", "high", "s3", "nrf", "nrf_heldout")   # nrf: SnareWeights.h, in-sample; nrf_heldout: each
#                                                            track's leave-one-track-out fold (study_track's fold)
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
            rp.cycle(prev[0] - prev[1], prev[2], prev[3], events(frame), at=i)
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


# --- one review -------------------------------------------------------------------------------------------------------


def heldout_events(frames: np.ndarray, fold: tuple[dict, object]) -> list[tuple[int, int]]:
    """(candidate frame, decision frame) of the events the chip's snare score gives with one fold's weights: the
    reference (snare_stage_d_ref.SnareRef) on the run's exact frame dump, candidates from upulse (the chip's shadow
    picker at any bias). fold: (weights fitted without this track, the nRF52840's variant)."""
    import snare_stage_d_ref as DR
    weights, variant = fold
    sframe = frames["sframe"].astype(np.int64)
    out = DR.run(frames, weights, variant, pulse="upulse")
    return [(int(sframe[o["n"]]), int(sframe[o["n"]]) + DECISION_FRAMES) for o in out if o["event"]]


def heldout_folds(rows_d: list[dict], variant) -> dict[str, dict]:
    """Each review's leave-one-track-out weights for the chip's nRF52840 variant: snare_stage_d_study.final_weights
    (the chip's own fit: the global rule, chosen inside the fold) on every other review's stage D rows (-50 dB,
    exact dump). The held-out track never reaches its fold."""
    import snare_stage_d_study as SD
    return {r["track"]: SD.final_weights([x for x in rows_d if x["track"] != r["track"]], variant) for r in rows_d}


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path,
                fold: tuple[dict, object] | None = None) -> dict:
    """One review. fold: this track's held-out snare weights and the nRF52840 variant (heldout_folds): its events
    (stream "nrf_heldout") are the chip's snare score as it would be without this track in its fit. The committed
    SnareWeights.h was fitted on all 15 reviews, so stream "nrf" is in-sample (F 0.697 against 0.637 held out)."""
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
    # the frame dump X.harness always writes, printed exactly (%.9g): the held-out snare score reads it
    files = X.harness(exe, pcm, d, ["--onset-pattern-bias=0.3", f"--snare-dump={sn}", f"--snare-full-dump={snf}",
                                    "--frame-features-exact=1"], fps=fps)
    frd = files["frames"]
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
    sw: dict = {"T3s": {}, "T3s_reset": {}}      # every snare stream's windows, shared before the means
    if len(snares) >= 8:
        sw["T3s"]["human"] = t3s_windows(run, constant(human), snares, starts, kchk.lag_s, beat_f)
    win = SA.window_mask(snares, ranges, WARMUP_S, end)
    high = [int(f) for f in X.frame_numbers(run)[X.fw_event_rows(run, X.O_HIGHS)]]
    if len(snares) >= 8:
        sw["T3s"]["high"] = t3s_windows(run, provider_of([(f, f) for f in high]), snares, starts, kchk.lag_s, beat_f)
    out["events"]["high"] = SA.prf(snares[win], np.asarray([f / FPS for f in high], float)[
        SA.window_mask(np.asarray([f / FPS for f in high], float) - kchk.lag_s, ranges, WARMUP_S, end)] - kchk.lag_s)
    ev_by = {"s3": chip_events(SX.read_dump(snf)), "nrf": chip_events(SX.read_dump(sn))}
    if fold is not None:
        frames = SX.read_dump(frd)
        ev_by["nrf_heldout"] = heldout_events(frames, fold)
        # the same reference with the committed weights must give the chip's own events (the dump is the chip's)
        chip_ref = heldout_events(frames, SX.weights_and_variant(SX.header_sources()["nrf"]))
        out["heldout_check"] = {"reference_events": len(chip_ref), "chip_events": len(ev_by["nrf"]),
                                "differ": len(set(chip_ref) ^ set(ev_by["nrf"]))}
    for tag, ev in ev_by.items():
        ev_t = np.asarray([n / FPS for n, _ in ev], float)
        chk = HL.known(ev_t[ev_t >= WARMUP_S], snares, end - WARMUP_S, HL.ONSET_S, f"{stem} {tag} snare events")
        lab = ev_t - chk.lag_s
        e_win = lab[SA.window_mask(lab, ranges, WARMUP_S, end)]
        out["events"][tag] = {**SA.prf(snares[win], e_win), "lag": chk.as_dict()}
        if len(snares) >= 8:
            prov = provider_of(ev)
            sw["T3s"][tag] = t3s_windows(run, prov, snares, PS.window_starts(end - chk.lag_s), chk.lag_s, beat_f)
            out["role"][tag] = role(ev_t[ev_t >= WARMUP_S], choice_wraps(run, prov, beat_f), snares, chk.lag_s)
    # The section reset on a new slot (plan 4.7, 2026-12-06), offline: the same memories with it, on the human snares,
    # the high-band events and the nRF52840's snare events (the S3's are identical), and on the chip's kick events
    # against the human kicks (the kick memory must not lose T3). "today" is the memory as on the chip.
    out["resets"] = {}
    nrf_ev = chip_events(SX.read_dump(sn))
    nrf_t = np.asarray([n / FPS for n, _ in nrf_ev], float)
    nrf_lag = HL.known(nrf_t[nrf_t >= WARMUP_S], snares, end - WARMUP_S, HL.ONSET_S, f"{stem} nrf snare events").lag_s
    streams = {"human": (constant(human), kchk.lag_s), "high": (provider_of([(f, f) for f in high]), kchk.lag_s),
               "nrf": (provider_of(nrf_ev), nrf_lag)}
    if "nrf_heldout" in ev_by:
        ho = ev_by["nrf_heldout"]
        ho_t = np.asarray([n / FPS for n, _ in ho], float)
        streams["nrf_heldout"] = (provider_of(ho), HL.known(ho_t[ho_t >= WARMUP_S], snares, end - WARMUP_S, HL.ONSET_S,
                                                            f"{stem} nrf held-out snare events").lag_s)
    if len(snares) >= 8:
        for tag, (prov, lag) in streams.items():
            st = PS.window_starts(end - lag)
            sw["T3s_reset"][tag] = t3s_windows(run, prov, snares, st, lag, beat_f, new_slot=True)
            out["resets"][tag] = new_slot_resets(run, prov)
    kp = kick_provider(run)
    # Every compared pair on the windows both cover: the snare streams (with and without the reset) together, the
    # kick memory's two together (plan section 6, 2026-12-07)
    if len(snares) >= 8:   # the trivial baseline (plan section 6, 2026-12-07): a snare on every beat of the chip's cycles
        sw["T3s"]["baseline"] = C.baseline_t3(C.trace_cycles(run.trace), snares, starts, kchk.lag_s)
    ssh = V.shared(sw)
    out["T3s"] = {k: window_means(v) for k, v in ssh["T3s"].items()}
    out["T3s_reset"] = {k: window_means(v) for k, v in ssh["T3s_reset"].items()}
    out["T3_kick"] = shared_means({"today": t3s_windows(run, kp, kicks, starts, kchk.lag_s, beat_f, gate=True),
                                   "reset": t3s_windows(run, kp, kicks, starts, kchk.lag_s, beat_f, new_slot=True,
                                                        gate=True),
                                   "baseline": C.baseline_t3(C.trace_cycles(run.trace), kicks, starts, kchk.lag_s, g,
                                                             end - kchk.lag_s)})
    out["resets"]["kick"] = new_slot_resets(run, kp, gate=True)
    for p in list(files.values()) + [sn, snf, pcm]:
        Path(p).unlink(missing_ok=True)
    return out


def new_slot_resets(run: X.Run, events: Provider, gate: bool = False) -> list[float]:
    """The times (s) S3 reset on a new slot, driven by `events` over the chip's cycles (cycle_choice_xref.Replay).
    gate: the kick gate (the kick memory)."""
    rp = CX.Replay(new_slot=True, decisions=run.decisions if gate else None)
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
                "down_tracks": [], "verdict": V.summarize({})}
    mh, ms = float(np.mean([a for _, a, _ in pairs])), float(np.mean([b for _, _, b in pairs]))
    down = [t for t, a, b in pairs if b < a - BAR_DROP]
    return {"n": len(pairs), "mean_high": round(mh, 3), "mean_snare": round(ms, 3), "mean_delta": ms - mh,
            "up": sum(b > a for _, a, b in pairs), "down": len(down), "down_tracks": down,
            "met": ms > mh and not down,
            "verdict": V.summarize({t: round(b - a, 3) for t, a, b in pairs}, V.snare_noise(form, ev))}


def report(rows: list[dict]) -> str:
    L = ["## Snares in the pattern: the chip's snare events as memory evidence (T3s, reported only)", "",
         f"{len(rows)} complete reviews. Evidence: human snares (the ceiling), the ESP32-S3's configuration (s3), the "
         "nRF52840's (nrf); events causal (decided by the cycle's scoring frame).", "",
         "### Snare events against the human snares (F at +-50 ms, reviewed window)", "",
         "| track | snares | high-band events P / R / F | s3 P / R / F | nrf P / R / F | nrf held out P / R / F |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        e = r["events"]
        L.append(f"| {r['track']} | {r['snares']} | " + " | ".join(
            f"{f3((e.get(t) or {}).get('p'))} / {f3((e.get(t) or {}).get('r'))} / {f3((e.get(t) or {}).get('f'))}"
            for t in ("high", "s3", "nrf", "nrf_heldout")) + " |")
    L.append("| **mean** | | " + " | ".join(
        f"{f3(mean_of(rows, lambda r: (r['events'].get(t) or {}).get('p')))} / "
        f"{f3(mean_of(rows, lambda r: (r['events'].get(t) or {}).get('r')))} / "
        f"**{f3(mean_of(rows, lambda r: (r['events'].get(t) or {}).get('f')))}**"
        for t in ("high", "s3", "nrf", "nrf_heldout")) + " |")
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
        bc = bar_check(rows, h, ev="nrf_heldout")
        L.append(f"- h = {h}, held-out events (the verdict's): mean {f3(bc['mean_high'])} -> {f3(bc['mean_snare'])}: "
                 f"{V.line(bc['verdict'])}")
        bc = bar_check(rows, h)
        L.append(f"  - in-sample events (SnareWeights.h, history): mean {f3(bc['mean_high'])} -> "
                 f"{f3(bc['mean_snare'])}: {V.line(bc['verdict'])}")
    L.append("HELD-OUT CHECK (the reference with the committed weights against the chip's own events on its dump): "
             + "; ".join(f"{r['track']} {r['heldout_check']}" for r in rows if r.get("heldout_check")))
    L += baseline_report(rows)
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


def baseline_report(rows: list[dict]) -> list[str]:
    """The trivial baselines (plan section 6, 2026-12-07), h = 1: a hit on every beat of the chip's own cycles
    (label-free) against the snares and the kicks, the human grid's beats against the kicks (context), and the
    memories against the beat baseline."""
    sb = mean_of(rows, lambda r: (r["T3s"].get("baseline") or {}).get("beat_h1"))
    kb = mean_of(rows, lambda r: (r["T3_kick"].get("baseline") or {}).get("beat_h1"))
    kg = mean_of(rows, lambda r: (r["T3_kick"].get("baseline") or {}).get("grid_h1"))
    L = ["", "### The trivial baselines (h = 1)", "",
         f"- T3s, a snare on every beat of the chip's cycles (label-free): {f3(sb)}",
         f"- T3 (the kick memory), a kick on every beat of the chip's cycles: {f3(kb)}; on every human-grid beat "
         f"(context): {f3(kg)}"]
    for ev in ("nrf_heldout", "nrf", "human"):
        d = {r["track"]: round(a - b, 3) for r in rows
             if (a := (r["T3s"].get(ev) or {}).get(f"{BAR_FORM}_h1")) is not None
             and (b := (r["T3s"].get("baseline") or {}).get("beat_h1")) is not None}
        L.append(f"- T3s {ev} {BAR_FORM} - beat baseline: {V.line(V.summarize(d, V.snare_noise(BAR_FORM, ev)))}")
    d = {r["track"]: round(a - b, 3) for r in rows
         if (a := r["T3_kick"]["today"].get(f"{BAR_FORM}_h1")) is not None
         and (b := (r["T3_kick"].get("baseline") or {}).get("beat_h1")) is not None}
    L.append(f"- T3 kick memory {BAR_FORM} - beat baseline: {V.line(V.summarize(d, V.kick_noise(BAR_FORM)))}")
    return L


RESET_EVIDENCE = ("human", "high", "nrf", "nrf_heldout")


def reset_cell(today, reset) -> str:
    return f"{f3(today)} -> {f3(reset)}"


def reset_bar(rows: list[dict], h: int, base: str, form: str = BAR_FORM, ev: str = "nrf_heldout") -> dict:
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
    return _pairs_bar(pairs, V.snare_noise(form))   # ev: the held-out events by default (2026-12-07)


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
    L = ["", "## The section reset on a new slot (plan 4.7, 2026-12-06): today -> with the reset, every form and horizon",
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
    streams = {"human": constant(human), "high": provider_of([(f, f) for f in high]), "snare": provider_of(ev),
               "snare+reset": provider_of(ev)}   # the last: S3 with the section reset on a new slot (plan 4.7)
    L = [f"## Diagnosis: {stem} (beat {g['beat_s']:.3f} s, {len(labels.snares)} human snares, {len(ev)} snare events, "
         f"{len(high)} high-band events, {end:.0f} s)"]
    per = {}
    for tag, prov in streams.items():
        rp = CX.Replay(new_slot=tag.endswith("+reset"))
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
                             "formed": bool(e["formed"]), "new_slot": bool(e.get("new_slot")), "hits": int(np.sum(e["hits"])) if e["hits"] is not None else 0,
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


def track_job(job: tuple) -> dict:
    """study_track with a fold, as a process-pool job (a top-level function: lambdas don't pickle)."""
    stem, exe, fps, ffmpeg, tmp, weights, variant = job
    return study_track(stem, exe, fps, ffmpeg, Path(tmp), (weights, variant))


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
    import snare_stage_d_study as SD
    stems = reviewed()
    with tempfile.TemporaryDirectory() as tmp:
        sys.stdout.flush()
        # the chip's nRF52840 snare score held out per track (2026-12-07): stage D's rows at -50 dB (the fit's own
        # data), each track's weights fitted on the others; then the study with each track's fold
        rows_d = list(map_tracks(SD.one_track, [(s, SD.BASE, a.harness, a.fps, ffmpeg, tmp) for s in stems]))
        _, variant = SX.weights_and_variant(SX.header_sources()["nrf"])
        folds = heldout_folds(rows_d, variant)
        print("HELD-OUT FOLDS (nRF52840 variant, tau per track): "
              + ", ".join(f"{t} {w['tau']}" for t, w in folds.items()), flush=True)
        rows = list(map_tracks(track_job, [(s, a.harness, a.fps, ffmpeg, tmp, folds[s], variant) for s in stems]))
    text = report(rows)
    print("\n" + text)
    if a.json:
        bars = {f"h{h}": {"snare_vs_high_today": reset_bar(rows, h, "today"), "snare_vs_high_reset": reset_bar(rows, h, "reset"),
                          "kick": kick_bar(rows, h)} for h in HORIZONS}
        snare_bars = {f"h{h}": {"heldout": bar_check(rows, h, ev="nrf_heldout"), "in_sample": bar_check(rows, h)}
                      for h in HORIZONS}
        a.json.write_text(json.dumps({"tracks": rows, "reset_bars": bars, "snare_bars": snare_bars},
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
