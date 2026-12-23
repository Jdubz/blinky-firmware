#!/usr/bin/env python3
"""RETIREMENT (owner, 2026-12-09: one implementation of chip logic, the C++): this module's candidate rules (the folds,
the hold, the lock series) re-implement in Python what blinky-things/audio/PatternLockSignal.h now computes. It drove
plan 4.27's first measurement only; don't extend it. The follow-up cleanup removes it once the studies read the
harness's pl_* columns and --pl-dump instead.

The pattern lock signal study (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.27): the candidates for the signal the LEDs
will read, on every complete review at the time of the run (the corpus's `complete` flag), at the chip's own cycles,
paired against the chip's fold, with every pre-registered row. Reported only: nothing here changes the chip.

Candidates (the primary family, one row each), all the fold's rule (memory_loss_study.fold_pattern) on the chip's
kick events gated as the chip gates them (an event the kick evidence has rejected by the cycle call is left out),
evaluated at each cycle call, KICK_EVENT_S lag:

  K         the fold's rule on the gated kick events (pattern_lock_study's sfold_kicks: the provisional winner)
  K_freeze  K whose epochs skip the breaks (an epoch with no event inside a silence of at least 2 s, S3's freeze),
            the skipped epochs not counting toward the fold's 12.7 s (at most 30 s back, S3's FREEZE_MAX): the
            pattern is held through a break, so the entry can be predicted; without a break it is K
  K_hold    K's mask, switched only once a new pattern has come twice in a row at an unchanged period (Davies &
            Plumbley's consistency before a switch, applied to the pattern)
  K_snare   the fold's rule on the gated kick events and snare stage D's events together (the anchors are both)

Beside them: the chip's fold (the reference every row pairs against) and the oracle (the fold's rule on the human
anchors, the input ceiling, never a candidate).

Rows (plan 4.27, pre-registered before the first run): the primary row per candidate is pattern_lock_study's (PL at
h = 1 minus the fold's, both readings, Holm over the 4); the secondary rows are 4.26's (PL h = 2, 4, T3, T3s, the lock
share, tau, H_E) plus 4.27's stability and repeatability rows, each per candidate minus the fold's, BH q over all:

  flips       the lock state's changes per minute (pattern_signal_ref.lock_series on each predictor's own predictions
              against the gated kick events; the same rule for every predictor)
  validity    per track, the mean window F (h = 1, PL_f's F) where the lock is on minus where it is off (a window is
              locked when the state is on for at least half of it; both groups need 3 windows)
  flicker     the share of consecutive cycles at an unchanged period whose predicted pattern changes
  spread      the max - min of the predictor's own PL_f (h = 1, rot-16ths) over the audio shifts (SHIFTS samples of
              silence prepended: sub-frame starts) and a second harness jitter seed (run to run)
  agree       the predicted times of each shifted run against the unshifted one's: one-to-one F within AGREE_TOL
  lock_agree  the share of time the shifted runs' lock state equals the unshifted run's

Before anything is scored, each track's real candidate outputs at shift 0 go through the independent reference
(pattern_signal_ref.py) and must equal the mirror: masks, lock states and every derived count exactly, floats within
1e-9.

    python tests/tracker/pattern_signal_study.py --harness build/tracker_harness [--json out.json] [--tracks a,b]
"""

from __future__ import annotations

import argparse
import functools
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
import pattern_lock_study as PS  # noqa: E402
import pattern_signal_ref as R  # noqa: E402
import rhythm_xref as X  # noqa: E402
import snare_memory_study as SM  # noqa: E402
import snare_xref as SNX  # noqa: E402
import verdict as V  # noqa: E402

FPS = CC.FPS
FOLD = PS.FOLD
CANDIDATES = ("K", "K_freeze", "K_hold", "K_snare")
ORACLE = PS.ORACLE
PREDICTORS = (FOLD,) + CANDIDATES + (ORACLE,)
READINGS = PS.READINGS
SAMPLE_RATE = 16000
SHIFTS = (0, 64, 128, 192)        # samples of silence prepended: quarter frames (a frame is 256 samples)
SEEDS = (1, 2)                    # the harness's loop-jitter seed: 2 is the run-to-run repeat, at shift 0
AGREE_TOL = 0.025                 # s: half the pattern lock's +-50 ms
AGREE_TIGHT = 0.010               # s: a diagnostic beside it
LOCK_GRID_S = 0.1                 # the lock state sampled every 0.1 s for lock_agree and validity
MIN_GROUP = 3                     # validity: windows needed on each side
FREEZE_BACK = int(R.FREEZE_BACK)


# --- the candidates' rules (the mirror) ------------------------------------------------------------------------------


def kick_fold(events_f, start_f: float, period_f: float, freeze: bool = False) -> np.ndarray:
    """K's mask (freeze: K_freeze's): the fold's rules (memory_loss_study.fold_pattern, fold_mask) on the events before
    the start, in numpy; freeze skips the break epochs (pattern_signal_ref.fold's freeze). The train is built from
    an integer origin `off`, and each epoch is read at its absolute position (e0 + j P / nb, as the reference computes
    it) less off: the subtraction is exact, so every epoch's values equal the reference's bit for bit. Exact epoch
    values matter: equal values (one event at the same phase in two epochs) decide which epoch the Winsorizing drops,
    and a position computed on another origin (pattern_lock_study.local_fold's) can break such a tie either way and
    move the pattern by a whole epoch's weight (found by the real-output parity, 2026-12-10)."""
    ev = np.sort(np.round(np.asarray(events_f, float)))
    ev = ev[ev < start_f]
    P = float(period_f)
    nb = max(2, int(P))
    pos = np.arange(nb) * (P / nb)
    off = max(0, int(math.floor(start_f)) - (FREEZE_BACK if freeze else M.FOLD_BUFFER) - 8)
    x = M.impulse_train(ev[ev >= off - 1] - off, int(math.floor(start_f)) - off + 4)
    idx = np.arange(len(x), dtype=float)
    vals = []
    k = 0
    skipped = 0
    while len(vals) < M.FOLD_EPOCHS:
        e0 = start_f - (k + 1) * P
        k += 1
        reach = min(M.FOLD_BUFFER + skipped * P, FREEZE_BACK) if freeze else M.FOLD_BUFFER
        if e0 < 0 or e0 < start_f - reach:
            break
        if freeze and in_break(ev, e0, P, start_f):
            skipped += 1
            continue
        vals.append(np.interp((e0 + pos) - off, idx, x, left=0.0, right=0.0))
    return M.fold_mask(weighted_fold(vals, nb))


def in_break(ev: np.ndarray, e0: float, P: float, s: float) -> bool:
    """ev sorted, all before s."""
    lo = int(np.searchsorted(ev, e0 - 1, side="left"))
    hi = int(np.searchsorted(ev, e0 + P + 1, side="right"))
    if hi > lo or lo == 0:
        return False
    before = ev[lo - 1]
    end = ev[hi] if hi < len(ev) else s
    return bool(end - before >= R.FREEZE)


def weighted_fold(vals: list, nb: int) -> np.ndarray:
    """memory_loss_study.fold_pattern's weighting, Winsorizing, CV blend and min-max on epochs given newest first."""
    if len(vals) < 2:
        return np.zeros(0)
    v = np.asarray(vals)
    w = np.exp(-M.FOLD_DECAY * np.arange(len(v)))
    keep = np.ones_like(v, bool)
    if len(v) >= 4:
        cols = np.arange(nb)
        keep[np.argmin(v, axis=0), cols] = False
        keep[np.argmax(v, axis=0), cols] = False
    ww = w[:, None] * keep
    tot = ww.sum(axis=0)
    mean = (ww * v).sum(axis=0) / tot
    var = np.maximum((ww * v * v).sum(axis=0) / tot - mean * mean, 0.0)
    cv = np.where(mean > 0.01, np.sqrt(var) / np.where(mean > 0.01, mean, 1.0), 1.0)
    rel = 1.0 / (1.0 + cv * cv)
    raw = mean * rel + mean.mean() * (1.0 - rel)
    rng = raw.max() - raw.min()
    return (raw - raw.min()) / rng if rng > 1e-10 else np.zeros(nb)


def same_pattern(a: np.ndarray, b: np.ndarray, tol: int = R.HOLD_BINS) -> bool:
    if len(a) != len(b):
        raise ValueError(f"masks of {len(a)} and {len(b)} bins")
    sa, sb = np.flatnonzero(a), np.flatnonzero(b)
    if not len(sa) and not len(sb):
        return True
    if not len(sa) or not len(sb):
        return False
    n = len(a)
    d = np.abs(sa[:, None] - sb[None, :]) % n
    d = np.minimum(d, n - d)
    return bool((d.min(axis=1) <= tol).all() and (d.min(axis=0) <= tol).all())


def comparable(p0: float, m0: np.ndarray, p1: float, m1: np.ndarray) -> bool:
    return len(m0) == len(m1) and RS_ratio_one(p0, p1)


def RS_ratio_one(a: float, b: float) -> bool:
    lo, hi = min(a, b), max(a, b)
    return hi - lo <= R.RATIO_TOL * lo


def hold_masks(seq: list[tuple[float, np.ndarray]]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for c, (P, m) in enumerate(seq):
        if c and comparable(seq[c - 1][0], seq[c - 1][1], P, m) and len(out[-1]) == len(m) \
                and not same_pattern(m, out[-1]) and not same_pattern(m, seq[c - 1][1]):
            out.append(out[-1].copy())
        else:
            out.append(np.asarray(m, bool).copy())
    return out


def flicker(seq: list[tuple[float, np.ndarray]]) -> float | None:
    pairs = [(seq[c - 1], seq[c]) for c in range(1, len(seq)) if comparable(seq[c - 1][0], seq[c - 1][1],
                                                                             seq[c][0], seq[c][1])]
    if not pairs:
        return None
    return sum(not same_pattern(b[1], a[1]) for a, b in pairs) / len(pairs)


def outcomes(pred: np.ndarray, ev: np.ndarray, tol: float = R.TOL) -> list[int]:
    p, e = np.sort(np.asarray(pred, float)), np.sort(np.asarray(ev, float))
    pr = C.pair_index(e, p, tol)
    ue = {i for i, _ in pr}
    up = {j for _, j in pr}
    items = [(e[i], 0, 1) for i, _ in pr] + [(p[j], 1, 0) for j in range(len(p)) if j not in up] + \
            [(e[i], 1, 0) for i in range(len(e)) if i not in ue]
    return [x[2] for x in sorted(items)]


def lock_series(cyc: list[tuple[int, float, float, np.ndarray]], known: list[np.ndarray],
                off: int = R.LOCK_OFF) -> dict:
    """The lock rule (plan 4.27) over the cycle reports (report frame, start f, period f, mask), as arrays: locked
    per report, history length, confidence (nan before any outcome), outcomes per report."""
    hist: list[int] = []
    locked = False
    L, N, Cf, O = [], [], [], []
    for c, (_rf, s, _P, _m) in enumerate(cyc):
        oc: list[int] = []
        if c:
            _, sp, Pp, mp = cyc[c - 1]
            pred = sp + np.flatnonzero(mp) * (Pp / len(mp))
            ev = np.round(np.asarray(known[c], float))
            ev = ev[(ev >= sp - R.TOL) & (ev < s - R.TOL)]
            oc = outcomes(pred, ev)
        for o in oc:
            hist = (hist + [o])[-R.HIST:]
            if len(hist) >= R.LOCK_ON and all(hist[-R.LOCK_ON:]):
                locked = True
            elif len(hist) >= off and not any(hist[-off:]):
                locked = False
        L.append(locked)
        N.append(len(hist))
        Cf.append(sum(hist) / len(hist) if hist else float("nan"))
        O.append(oc)
    return {"locked": np.asarray(L, bool), "n": np.asarray(N, int), "conf": np.asarray(Cf, float), "outcomes": O}


def flips_per_min(frames: np.ndarray, locked: np.ndarray, t_from: float, t_end: float) -> float | None:
    minutes = (t_end - t_from) / FPS / 60.0
    if minutes <= 0:
        return None
    ch = np.flatnonzero(locked[1:] != locked[:-1]) + 1
    return float((np.asarray(frames, float)[ch] >= t_from).sum()) / minutes


def state_on(times: np.ndarray, states: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """A step function (unlocked before the first report) sampled on a grid."""
    i = np.searchsorted(np.asarray(times, float), grid, side="right") - 1
    return np.where(i >= 0, np.asarray(states, bool)[np.maximum(i, 0)], False)


def agreement(a: np.ndarray, b: np.ndarray, span: tuple[float, float], tol: float) -> float | None:
    a = np.sort(a[(a >= span[0]) & (a < span[1])])
    b = np.sort(b[(b >= span[0]) & (b < span[1])])
    if not len(a) and not len(b):
        return None
    return 2 * len(C.pair_index(a, b, tol)) / (len(a) + len(b))


def validity(win_f: list[float], starts: list[float], times: np.ndarray, states: np.ndarray) -> float | None:
    """Mean window F where the lock is on for at least half the window, minus where it is less."""
    on, off = [], []
    for f, w0 in zip(win_f, starts):
        if not math.isfinite(f):
            continue
        g = np.arange(w0, w0 + C.WIN_S, LOCK_GRID_S)
        (on if state_on(times, states, g).mean() >= 0.5 else off).append(f)
    if len(on) < MIN_GROUP or len(off) < MIN_GROUP:
        return None
    return float(np.mean(on) - np.mean(off))


# --- one harness run's candidate outputs -----------------------------------------------------------------------------


def run_harness(exe: str, pcm: Path, d: Path, seed: int, fps: float) -> X.Run:
    sn = d / "snare.csv"
    f = X.harness(exe, pcm, d, [f"--snare-dump={sn}"], fps=fps, seed=seed)
    run = X.load(f)
    run.files["snare"] = sn
    return run


def kick_known(run: X.Run) -> tuple[np.ndarray, np.ndarray]:
    """(frame, trace index) of every kick event the chip's RhythmSignals pushed."""
    rows = X.fw_event_rows(run, X.O_KICKS)
    fr = run.f_rows
    return X.frame_numbers(run)[rows].astype(float), np.asarray([fr[n][0] for n in rows], int)


def candidate_cycles(run: X.Run, oracle_f: np.ndarray, parity_ref: bool = False) -> dict:
    """Per predictor, per cycle call: (report frame, start f, period f, mask). Also the events known at each call
    (the gated kick events: pushed before the call, not rejected by it), for the lock rule. parity_ref: also the
    reference's (pattern_signal_ref) masks and K_hold, for the parity check."""
    rej = X.Rejections(run.decisions)
    kf, kt = kick_known(run)
    snare = SM.chip_events(SNX.read_dump(run.files["snare"]))
    out: dict = {p: [] for p in PREDICTORS}
    known: list[np.ndarray] = []
    ref: dict = {"K": [], "K_freeze": [], "K_snare": []}
    ci = 0
    for i, (kind, ins, _o) in enumerate(run.trace):
        if kind != "C":
            continue
        frame, back, period = int(ins[0]), float(ins[1]), float(ins[2])
        start_f = C.report_start(frame, back) * FPS
        fold = CC.fold_at(run, ci, frame)
        fm = np.zeros(max(1, len(fold)), bool)
        fm[C.peaks(np.asarray(fold, float))] = True
        gone = rej.upto(i)
        kk = kf[kt < i]
        if gone:
            kk = kk[~np.isin(kk, np.asarray(sorted(gone), float))]
        known.append(kk)
        sd = np.asarray(SM.causal_events(snare, frame), float)
        ks = np.sort(np.concatenate([kk, sd]))
        row = (frame, start_f, period)
        out[FOLD].append((*row, fm))
        out["K"].append((*row, kick_fold(kk, start_f, period)))
        out["K_freeze"].append((*row, kick_fold(kk, start_f, period, freeze=True)))
        out["K_snare"].append((*row, kick_fold(ks, start_f, period)))
        out[ORACLE].append((*row, PS.local_fold(oracle_f, start_f, period)))
        if parity_ref:
            ref["K"].append(R.fold([e for e in kk if e < start_f], start_f, period))
            ref["K_freeze"].append(R.fold([e for e in kk if e < start_f], start_f, period, freeze=True))
            ref["K_snare"].append(R.fold([e for e in ks if e < start_f], start_f, period))
        ci += 1
    hm = hold_masks([(c[2], c[3]) for c in out["K"]])
    out["K_hold"] = [(*c[:3], m) for c, m in zip(out["K"], hm)]
    res = {"cycles": out, "known": known}
    if parity_ref:
        ref["K_hold"] = [(None, m) for m in R.hold([(c[2], list(c[3])) for c in out["K"]])]
        res["ref"] = ref
    return res


def chip_masks_of(cyc: list) -> list[tuple[float, float, np.ndarray]]:
    """(start s, period s, mask) on the harness clock, for pattern_lock_study.lock_cycles."""
    return [(s / FPS, p / FPS, m) for _rf, s, p, m in cyc]


def signal_of(cyc: list, known: list[np.ndarray]) -> dict:
    ls = lock_series(cyc, known)
    return {"frames": np.asarray([c[0] for c in cyc], float), **ls,
            "locked_sens": lock_series(cyc, known, R.LOCK_OFF_SENS)["locked"],
            "flicker": flicker([(c[2], c[3]) for c in cyc])}


# --- parity with the reference ---------------------------------------------------------------------------------------


TIE = 1e-9   # a mask bin may differ only where the reference's pattern ties a neighbour or the peak floor this closely


def tied(pat: list, j: int) -> bool:
    n = len(pat)
    return (abs(pat[j] - pat[j - 1]) <= TIE or abs(pat[j] - pat[(j + 1) % n]) <= TIE or abs(pat[j] - R.PEAK) <= TIE)


def parity(cc: dict, sig: dict) -> int:
    """Masks, K_hold, the lock series and the derived counts: the mirror against the reference. The folds' masks must
    be equal except at bins where the reference's pattern is tied within TIE (the epochs' values are equal bit for bit,
    kick_fold, but the bins' mean and the weights' exp may differ by an ulp, so an exact tie between bins can fall
    either way; counted in "ties"); K_hold and the lock series are the
    reference's rules run on the mirror's masks, and must be equal exactly. Returns the comparisons made; raises
    AssertionError at the first difference."""
    n = 0
    cc["ties"] = 0
    for p in ("K", "K_freeze", "K_snare", "K_hold"):
        mine = [list(map(bool, c[3])) for c in cc["cycles"][p]]
        theirs = cc["ref"][p]
        assert len(mine) == len(theirs), p
        for c, (a, (pat, b)) in enumerate(zip(mine, theirs)):
            b = list(map(bool, b))
            if a == b:
                continue
            assert p != "K_hold" and len(a) == len(b), f"{p} mask at cycle {c}: {np.flatnonzero(a)} vs {np.flatnonzero(b)}"
            for j in range(len(a)):
                if a[j] != b[j]:
                    assert tied(pat, j), f"{p} mask at cycle {c}, bin {j}: {np.flatnonzero(a)} vs {np.flatnonzero(b)}"
                    cc["ties"] += 1
        n += 1
    for p in PREDICTORS:
        cyc = cc["cycles"][p]
        rs = R.lock_series([(c[0], c[1], c[2], list(map(bool, c[3]))) for c in cyc],
                           [list(k) for k in cc["known"]])
        s = sig[p]
        assert [r["locked"] for r in rs] == s["locked"].tolist(), f"{p} lock states"
        assert [r["outcomes"] for r in rs] == s["outcomes"], f"{p} outcomes"
        assert [r["n"] for r in rs] == s["n"].tolist(), f"{p} history"
        rf = R.flicker([(c[2], list(map(bool, c[3]))) for c in cyc])
        assert (rf is None and s["flicker"] is None) or abs(rf - s["flicker"]) <= 1e-9, f"{p} flicker"
        n += 4
    return n


# --- one review --------------------------------------------------------------------------------------------------


def shifted_pcm(base: np.ndarray, shift: int, path: Path) -> Path:
    np.concatenate([np.zeros(shift, dtype="<i2"), base]).tofile(path)
    return path


@C.names_track()
def study_track(stem: str, exe: str, fps: float, ffmpeg: str, tmpd: Path) -> dict:
    from blinky_scoring import adtof_refine as AR
    from blinky_scoring.drum_scoring import load_drum_labels
    from run_tracker_eval import CORPUS, DEVICE_LEVEL_DB, WARMUP_S, decode
    pcm = tmpd / f"{stem}.pcm"
    decode(ffmpeg, CORPUS / f"{stem}.mp3", pcm, DEVICE_LEVEL_DB)
    base = np.fromfile(pcm, dtype="<i2")
    labels = load_drum_labels(CORPUS / "drums_human" / f"{stem}.drums.json", CORPUS / f"{stem}.onsets_consensus.json")
    anchors = C.pattern_anchors(labels.kicks, labels.snares)
    runs = [(s, SEEDS[0]) for s in SHIFTS] + [(0, s) for s in SEEDS[1:]]
    outs = []
    klag = None
    for k, (shift, seed) in enumerate(runs):
        run = run_harness(exe, shifted_pcm(base, shift, tmpd / f"{stem}_{k}.pcm"), tmpd / f"{stem}_{k}", seed, fps)
        sh = shift / SAMPLE_RATE
        if k == 0:
            end_a = float(len(run.f_rows)) / FPS
            kf, _ = kick_known(run)
            kicks = np.asarray([x for x in labels.kicks if WARMUP_S <= x <= end_a], float)
            kchk = HL.known(kf[kf / FPS >= WARMUP_S] / FPS, kicks, end_a - WARMUP_S, HL.KICK_EVENT_S,
                            f"{stem} kick events")
            klag = kchk.lag_s
        cc = candidate_cycles(run, (anchors.t + klag + sh) * FPS, parity_ref=(k == 0))
        sig = {p: signal_of(cc["cycles"][p], cc["known"]) for p in PREDICTORS}
        lags = {p: (HL.ONSET_S if p == FOLD else klag) + sh for p in PREDICTORS}
        n_par = parity(cc, sig) if k == 0 else None
        outs.append({"shift": shift, "seed": seed, "sh": sh, "cc": cc, "sig": sig, "lags": lags, "parity": n_par,
                     "end_a": float(len(run.f_rows)) / FPS - sh})
        for f in list(run.files.values()):
            Path(f).unlink(missing_ok=True)
    o0 = outs[0]
    lags0 = o0["lags"]
    end = min(o["end_a"] for o in outs) - max(lags0.values())
    starts = C.span_window_starts(end)
    kicks = np.asarray([x for x in labels.kicks if WARMUP_S <= x <= o0["end_a"]], float)
    snares = np.asarray([x for x in labels.snares if WARMUP_S <= x <= o0["end_a"]], float)
    breaks = C.label_breaks(labels.kicks)
    owner = C.owner_markers(CORPUS, stem)
    bnd = C.lock_boundaries(breaks, owner or [])
    g = AR.track_grid(np.asarray(labels.kicks), np.asarray(labels.snares), o0["end_a"])
    q = g["beat_s"] / 4
    minor, minor_src = C.dontcare_events(labels, CORPUS / f"{stem}.onsets_consensus.json", g["beat_s"])
    cycles0 = {p: PS.lock_cycles(chip_masks_of(o0["cc"]["cycles"][p]), lags0[p]) for p in PREDICTORS}
    sc = PS.score_track(cycles0, anchors, bnd, kicks, snares, starts, end, g, minor, predictors=PREDICTORS)
    # the lock state on the label clock, per predictor (shift 0)
    t_from = WARMUP_S * FPS
    stab = {}
    for p in PREDICTORS:
        s = o0["sig"][p]
        times = s["frames"] / FPS - lags0[p]
        stab[p] = {"flips": flips_per_min(s["frames"], s["locked"], t_from, (end + lags0[p]) * FPS),
                   "flips_off3": flips_per_min(s["frames"], s["locked_sens"], t_from, (end + lags0[p]) * FPS),
                   "validity": validity(sc["win_F"][p], starts, times, s["locked"]),
                   "flicker": s["flicker"],
                   "locked_share": float(state_on(times, s["locked"], np.arange(WARMUP_S, end, LOCK_GRID_S)).mean())}
    # repeatability over the shifts and the seed
    rep = {}
    dc = None if minor is None or len(minor) == 0 else np.asarray(minor, float)
    grid = np.arange(WARMUP_S, end, LOCK_GRID_S)
    for p in PREDICTORS:
        own, agree, tight, lagree = [], [], [], []
        base_pred = None
        for k, o in enumerate(outs):
            cyc = PS.lock_cycles(chip_masks_of(o["cc"]["cycles"][p]), o["lags"][p])
            r = C.pattern_lock(cyc, anchors.t, [b.t for b in bnd], starts, end, 1, PS.phases(cyc, q), dontcare=dc)
            own.append(r["micro"]["f"]["PL"])
            pred, span = r["pred"], r["span"]
            times = o["sig"][p]["frames"] / FPS - o["lags"][p]
            st = state_on(times, o["sig"][p]["locked"], grid)
            if k == 0:
                base_pred, base_span, base_st = pred, span, st
                continue
            sp = (max(span[0], base_span[0]), min(span[1], base_span[1], end))
            agree.append(agreement(pred, base_pred, sp, AGREE_TOL))
            tight.append(agreement(pred, base_pred, sp, AGREE_TIGHT))
            lagree.append(float((st == base_st).mean()) if len(grid) else None)
        fin = [x for x in own if x is not None and math.isfinite(x)]
        rep[p] = {"own_PL_f": [None if not math.isfinite(x) else round(float(x), 4) for x in own],
                  "spread": float(max(fin) - min(fin)) if len(fin) == len(own) else None,
                  "agree": mean_of(agree), "agree_tight": mean_of(tight), "lock_agree": mean_of(lagree)}
    fotf = C.four_on_the_floor(labels.kicks, g["beat_s"], g["origin_s"])
    return {"track": stem, "parity": o0["parity"], "ties": o0["cc"].get("ties", 0), "bpm": g["bpm"],
            "runs": [{"shift": o["shift"], "seed": o["seed"]} for o in outs],
            "four_on_the_floor": {"share": round(fotf[0], 3), "flag": fotf[1]},
            "grid": {"fit_within_12ms": g["fit_within_12ms"], "poor_fit": bool(g["fit_within_12ms"] < C.GRID_FIT_FLAG)},
            "minor": {"source": minor_src, "n": int(len(minor))},
            "boundaries": [{"t": b.t, "sources": list(b.sources), "type": b.type} for b in bnd],
            "rows": sc["rows"], "boundary_rows": {p: PS.boundary_rows(sc["per"], p) for p in PREDICTORS if p != FOLD},
            "own": {p: sc["per"][p]["own"] for p in PREDICTORS}, "stab": stab, "rep": rep}


def mean_of(v) -> float | None:
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else None


# --- the report ----------------------------------------------------------------------------------------------------

STAB_KEYS = ("flips", "validity", "flicker")
REP_KEYS = ("spread", "agree", "lock_agree")
LOWER_BETTER = {"flips", "flicker", "spread"}


def stat_deltas(rows: list[dict], p: str, key: str) -> dict:
    out = {}
    for t in rows:
        src = t["stab"] if key in STAB_KEYS or key == "locked_share" else t["rep"]
        a, b = src[p].get(key), src[FOLD].get(key)
        out[t["track"]] = None if a is None or b is None else a - b
    return out


def primary(rows: list[dict]) -> dict:
    s = {r: {c: V.summarize(PS.deltas(rows, c, f"PL_{r}_h1")) for c in CANDIDATES} for r in READINGS}
    adj = {r: V.holm({c: s[r][c]["p_two_sided"] for c in CANDIDATES}) for r in READINGS}
    return {c: {"f": s["f"][c], "u": s["u"][c], "holm_f": adj["f"][c], "holm_u": adj["u"][c],
                "reading": V.primary_reading(s["f"][c], s["u"][c], adj["f"][c], adj["u"][c])} for c in CANDIDATES}


def secondary(rows: list[dict]) -> dict:
    rs: dict = {}
    for p in CANDIDATES:
        for k in [f"PL_{r}_h{h}" for h in (2, 4) for r in READINGS] + ["T3", "T3s", "lock_share"]:
            rs[f"{p} {k}"] = V.summarize(PS.deltas(rows, p, k))
        rs[f"{p} tau"] = V.summarize(PS.boundary_deltas(rows, p, "tau"))
        rs[f"{p} H_E"] = V.summarize(PS.boundary_deltas(rows, p, "hit"))
        for k in STAB_KEYS + REP_KEYS:
            rs[f"{p} {k}"] = V.summarize(stat_deltas(rows, p, k))
    q = V.bh({k: s["p_two_sided"] for k, s in rs.items()})
    return {k: {"s": s, "q": q[k], "reading": V.secondary_reading(s, q[k])} for k, s in rs.items()}


def vs_k(rows: list[dict], p: str) -> dict:
    """A variant against K on the windows both score (the selection rule's non-inferiority row): per track the
    variant's PL_f h1 minus K's, each against the fold on its own shared windows (both are paired with the fold)."""
    out = {}
    for t in rows:
        a, b = t["rows"][p]["PL_f_h1"][0], t["rows"]["K"]["PL_f_h1"][0]
        out[t["track"]] = None if a is None or b is None else a - b
    return out


def f3(v) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:+.3f}"


def cond_mean(rows: list[dict], p: str, key: str, sel) -> str:
    d = [x for t, x in zip(rows, PS.deltas(rows, p, key).values()) if sel(t) and x is not None]
    return f"{f3(float(np.mean(d))) if d else '-'} (n {len(d)})"


def report(rows: list[dict]) -> str:
    L: list[str] = []
    L.append(f"PATTERN LOCK SIGNAL (plan 4.27): {len(rows)} complete reviews, the candidates at the chip's cycles, paired "
             "against the chip's fold")
    L.append(f"PARITY: the mirror equals the reference on every track ({sum(t['parity'] for t in rows)} comparisons; "
             f"{sum(t['ties'] for t in rows)} mask bins at exact ties)")
    if rows:
        runs = ", ".join(f"shift {r['shift']} seed {r['seed']}" for r in rows[0]["runs"])
        L.append(f"runs per track: {runs}")
    L.append("")
    pr = primary(rows)
    L.append("PRIMARY (pre-registered): PL at h = 1 minus the fold's; Holm over the 4 candidates per reading")
    for c, v in pr.items():
        L.append(f"  {c:10s} -> {v['reading']}")
        L.append(f"    PL_f: {V.line(v['f'])}; two-sided p {v['f']['p_two_sided']}, Holm {f3(v['holm_f'])}")
        L.append(f"    PL_u: {V.line(v['u'])}; two-sided p {v['u']['p_two_sided']}, Holm {f3(v['holm_u'])}")
    L.append("")
    L.append("SECONDARY (BH q over all rows; never gain or loss; flips, flicker and spread: lower is better)")
    for k, v in secondary(rows).items():
        L.append(f"  {k:24s} mean {f3(v['s']['mean'])} [{f3(v['s']['ci95'][0])}, {f3(v['s']['ci95'][1])}] "
                 f"n {v['s']['n']:3d}  {v['reading']}")
    L.append("")
    L.append("SELECTION (pre-registered): each variant against K, PL_f h1 (non-inferiority margin -0.005 on the mean)")
    for p in CANDIDATES[1:]:
        L.append(f"  {p:10s} {V.line(V.summarize(vs_k(rows, p)))}")
    L.append("")
    L.append("STABILITY AND REPEATABILITY, each predictor's own (mean over tracks)")
    for p in PREDICTORS:
        cells = []
        for k in STAB_KEYS + ("flips_off3", "locked_share"):
            v = [t["stab"][p][k] for t in rows if t["stab"][p][k] is not None]
            cells.append(f"{k} {np.mean(v):.3f}" if v else f"{k} -")
        for k in REP_KEYS + ("agree_tight",):
            v = [t["rep"][p][k] for t in rows if t["rep"][p][k] is not None]
            cells.append(f"{k} {np.mean(v):.3f}" if v else f"{k} -")
        L.append(f"  {p:10s} " + "  ".join(cells))
    L.append("")
    L.append("WHERE EACH CANDIDATE WINS (owner, 2026-12-09: viability is the contribution to the whole, not the mean)")
    L.append("  per track, PL_f h1 minus the fold's (4/4 marks four-on-the-floor; bnd: boundaries)")
    L.append(f"  {'track':28s} " + " ".join(f"{p:>9s}" for p in CANDIDATES + (ORACLE,)) + "  4/4 bnd")
    for t in rows:
        L.append(f"  {t['track']:28s} " + " ".join(f"{f3(t['rows'][p]['PL_f_h1'][0] - t['rows'][p]['PL_f_h1'][1] if None not in t['rows'][p]['PL_f_h1'] else None):>9s}"
                                                  for p in CANDIDATES + (ORACLE,))
                 + f"  {'Y' if t['four_on_the_floor']['flag'] else '-':>3s} {len(t['boundaries']):>3d}")
    L.append("  by condition, mean PL_f h1 delta: four-on-the-floor / not / tracks with a boundary / steady windows only")
    for p in CANDIDATES:
        L.append(f"  {p:10s} 4/4 {cond_mean(rows, p, 'PL_f_h1', lambda t: t['four_on_the_floor']['flag'])}  "
                 f"not {cond_mean(rows, p, 'PL_f_h1', lambda t: not t['four_on_the_floor']['flag'])}  "
                 f"bnd {cond_mean(rows, p, 'PL_f_h1', lambda t: len(t['boundaries']) > 0)}  "
                 f"steady {cond_mean(rows, p, 'steady_f', lambda t: True)}")
        up = [t["track"] for t, x in zip(rows, PS.deltas(rows, p, "PL_f_h1").values()) if x is not None and x > 0.02]
        L.append(f"    up by more than 0.02 on: {', '.join(up) if up else 'none'}")
    L.append("  re-lock per boundary (tau s and entry hit; the fold's beside):")
    for p in CANDIDATES:
        bs = [b for t in rows for b in t["boundary_rows"][p]]
        if bs:
            L.append(f"    {p:10s} n {len(bs)}  tau {np.mean([b['tau'] for b in bs]):.2f} (fold "
                     f"{np.mean([b['tau_fold'] for b in bs]):.2f})  H_E {np.mean([b['hit'] for b in bs]):.2f} (fold "
                     f"{np.mean([b['hit_fold'] for b in bs]):.2f})")
    return "\n".join(L)


def track_job(stem: str, harness: str, fps: float, ffmpeg: str, tmp: str) -> dict:
    """One track in its own directory (module level: the process pool pickles it)."""
    d = Path(tmp) / stem
    d.mkdir()
    return study_track(stem, harness, fps, ffmpeg, d)


def main() -> int:
    from drum_errors_study import reviewed
    from parallel import map_tracks
    from run_tracker_eval import find_ffmpeg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--ffmpeg")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--tracks", default="", help="comma-separated stems (default: every complete review)")
    ap.add_argument("--jobs", type=int, default=None)
    a = ap.parse_args()
    ffmpeg = find_ffmpeg(a.ffmpeg)
    stems = [s for s in a.tracks.split(",") if s] or list(reviewed())
    print(f"tracks: {len(stems)} ({', '.join(stems)})", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        job = functools.partial(track_job, harness=a.harness, fps=a.fps, ffmpeg=ffmpeg, tmp=tmp)
        for r in map_tracks(job, stems, a.jobs or 4):
            rows.append(r)
            print(json.dumps({"track": r["track"], "parity": r["parity"]}), flush=True)
    text = report(rows)
    print()
    print(text)
    if a.json:
        a.json.write_text(json.dumps({"tracks": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
