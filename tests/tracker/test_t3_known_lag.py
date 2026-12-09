"""T3 at the known lag, with the offset search as a cross-check only (owner, 2026-12-05; plan section 6).

Until 2026-12-05 T3 searched one constant offset per track (+-100 ms) on top of the run's known detection lag, so a
constant latency was not counted as failure. D3 then explained the offset (on the tracker's own cycles the median
residual is 0.0 ms) and the search's one visible effect was a false maximum (techno-minimal-01, -76 ms). Now T3 is
scored at the known lag with no further offset (confidence_study.T3_OFFSET_S), and the search is reported beside it
(confidence_study.offset_check, through harness_lag.cross_check), flagged beyond harness_lag.DISAGREE_S.

Known answers, each derived here from how the case is built:
  - a case whose search agrees with the known lag scores identically with and without the search's offset;
  - a planted false peak (decoy predictions 97 ms early where the tracker misses kicks: a narrow F maximum the search
    takes) leaves T3 at its derived value at the known lag, per window, and the cross-check flags it;
  - T3_30 and the horizons are at the same offset.
Must-fail mutants: the search re-enabled for the headline T3, for the horizons, for T3_30; the cross-check that never
flags (and one that reports the search as the offset used). A source check: no study searches the offset for a score.
"""

import ast
import inspect
import textwrap
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C
import harness_lag as HL

HERE = Path(__file__).resolve().parent
P_F = 31.25                 # cycle = one beat at 120 BPM, in spectral frames
BEAT = P_F / C.FPS_SPECTRAL  # 0.5 s
NB = 31                     # bins per cycle (round(P_F))
DECOY_BIN = 25              # a decoy at bin 25 of the cycle before a kick: 25/31 x 0.5 s = 403.2 ms after its start
DECOY_D = DECOY_BIN / NB * BEAT - BEAT   # its time relative to the next kick: -96.8 ms
DUR = 60.0


def rows_for(dur=DUR, fps=60.0):
    """Harness-style rows with the phase on the beat (T1/T2 only; T3 reads the cycles)."""
    t = np.arange(0.0, dur, 1.0 / fps)
    names = ["t_ms", "phase", "period_f", "onset", "rhythm", "periodicity", "slot"] + C.ROW_SIGNALS
    rows = np.zeros(len(t), dtype=[(n, float) for n in dict.fromkeys(names)])
    rows["t_ms"] = t * 1000.0
    rows["phase"] = np.mod(t / BEAT, 1.0)
    rows["period_f"] = P_F
    rows["slot"] = -1
    return rows


def cycles_for(on_kick, decoy_before, n):
    """n tracker cycles of one beat, cycle j starting at j x BEAT (report_start: (frame - back) / 62.5). Cycle j predicts
    a kick at its start if on_kick(j), and a decoy at DECOY_BIN if decoy_before(j + 1) (DECOY_D before kick j + 1)."""
    out = []
    for j in range(n):
        start_f = j * P_F
        frame = int(np.ceil(start_f))
        pat = np.zeros(NB)
        if on_kick(j):
            pat[0] = 1.0
        if decoy_before(j + 1):
            pat[DECOY_BIN] = 1.0
        out.append(C.TrackerCycle(frame, float(frame - start_f), P_F, pat))
    return out


def planted_case():
    """Kicks on every beat. The tracker predicts 2 of every 5 kicks exactly (j % 5 in {0, 1}); before each of the other
    3 it predicts a decoy DECOY_D (-96.8 ms) early. At the known lag (offset 0) only the exact predictions match: F =
    2 x 0.4 N / 2N = 0.4. The search's total F has a narrow maximum at -50..-47 ms, where both kinds match (+-50 ms):
    a false peak beside the true plateau at -50..+50 ms, as techno-minimal-01's was. Returns (rows, cycles, kicks,
    the exact predictions, the decoys)."""
    n = int(DUR / BEAT)
    exact = lambda j: j % 5 in (0, 1)  # noqa: E731
    cyc = cycles_for(exact, lambda j: 0 < j < n and not exact(j), n)
    kicks = np.arange(n) * BEAT
    ex = kicks[[exact(j) for j in range(n)]]
    dec = np.array([j * BEAT + DECOY_D for j in range(1, n) if not exact(j)])
    return rows_for(), cyc, kicks, ex, dec


def expected_t3(starts, span, kicks, exact, decoys):
    """T3 per window at offset 0, derived from the case (never from the scorer): the exact predictions match their
    kicks, every decoy is unmatched (96.8 ms from its kick, 403 ms from the one before), so in a window with E exact
    predictions, K kicks and D decoys F = 2E / (2E + (K - E) + D); nan outside the span."""
    out = []
    for w0 in starts:
        w1 = w0 + C.WIN_S
        if not (w0 >= span[0] and w1 <= span[1]):
            out.append(np.nan)
            continue
        inside = lambda x: int(((x >= w0) & (x < w1) & (x >= span[0]) & (x < span[1])).sum())  # noqa: E731
        e, k, d = inside(exact), inside(kicks), inside(decoys)
        out.append(2 * e / (2 * e + (k - e) + d) if k + d else np.nan)
    return np.array(out)


def score(rows, cyc, kicks, sw=None):
    return (sw or C.score_windows)(rows, cyc, kicks, np.zeros(0), kicks, 0.0, BEAT, DUR, "planted")


def col(wins, k):
    return np.array([w[k] for w in wins], float)


# --- known answers -----------------------------------------------------------------------------------------------------


def test_t3_offset_is_the_known_lag():
    assert C.T3_OFFSET_S == 0.0
    sig = inspect.signature(C.t3_windows).parameters
    assert "search_offset" not in sig and sig["offset"].default == C.T3_OFFSET_S
    assert "search_offset" not in inspect.signature(C.score_windows).parameters
    assert "search_offset" not in inspect.signature(C.t3_horizons).parameters


def test_a_known_lag_case_scores_identically_with_or_without_the_search():
    """Predictions jittered +-20 ms (stratified, zero median) around every kick, moved by a 30 ms detection lag that is
    given as the known lag: the search agrees with it (|offset| under a grid step), and T3 per window is the same at the
    known lag as at the search's offset (both 1: every prediction inside +-50 ms either way)."""
    kicks = np.arange(0.0, 200.0, BEAT)
    err = np.random.default_rng(4).permutation(np.resize(np.linspace(-0.020, 0.020, 41), len(kicks)))
    pred_h = kicks + err + 0.030                            # harness clock
    span = (0.0, 200.0)
    starts = list(np.arange(10.0, 190.0, 1.0))
    t3, used = C.t3_windows(pred_h - 0.030, span, kicks, starts)
    chk = C.offset_check(pred_h - 0.030, span, kicks, "jitter")
    assert used == C.T3_OFFSET_S and chk.lag_s == C.T3_OFFSET_S and not chk.disagrees
    assert abs(chk.search_s) < 0.004
    searched, _ = C.t3_windows(pred_h - 0.030, span, kicks, starts, offset=chk.search_s)
    assert np.array_equal(np.asarray(t3), np.asarray(searched))
    assert min(t3) == pytest.approx(1.0)


def test_the_case_plants_a_false_peak():
    """The planted case is what it says: the search answers the narrow maximum (both kinds matched, about half the
    decoys' -96.8 ms), more than DISAGREE_S from the known lag; at that offset T3 would read 1.0, not 0.4. (Until
    2026-12-08 its median refinement moved on to the decoys' -96.8 ms, where F is lower: the search now keeps a
    refinement only when it keeps the maximum.)"""
    rows, cyc, kicks, _, _ = planted_case()
    placed = C.cycle_predictions(cyc)
    pred = np.sort(np.concatenate([c[2] for c in placed]))
    span = (placed[0][0], placed[-1][0] + placed[-1][1])
    off = C.t3_offset_search(pred, span, kicks)
    assert off == pytest.approx(DECOY_D / 2, abs=0.004), off
    starts = C.window_starts(rows["t_ms"] / 1000.0, DUR)
    at_search = np.nanmean(C.t3_windows(pred, span, kicks, starts, offset=off)[0])
    assert at_search == pytest.approx(1.0, abs=0.03)


def test_a_planted_false_peak_no_longer_moves_t3(capsys):
    """Through score_windows: T3 per window is the value derived at the known lag (mean 0.4), T3_30 and every horizon's
    T3 the same (the predictions are exact or 96.8 ms off, so +-30 ms and +-50 ms agree, and a one-beat cycle with
    one kick a beat predicts the same at every horizon on these windows); the cross-check reports the search's -48 ms,
    flags it and prints it."""
    rows, cyc, kicks, ex, dec = planted_case()
    wins, chk, n = score(rows, cyc, kicks)
    assert n == len(cyc)
    placed = C.cycle_predictions(cyc)
    span = (placed[0][0], placed[-1][0] + placed[-1][1])
    want = expected_t3([w["t0"] for w in wins], span, kicks, ex, dec)
    got = col(wins, "T3")
    assert np.isfinite(want).sum() > 40
    assert np.allclose(got, want, equal_nan=True), (got[:8], want[:8])
    assert np.nanmean(got) == pytest.approx(0.4, abs=0.03)
    assert np.allclose(col(wins, "T3_30"), want, equal_nan=True)
    assert chk.lag_s == C.T3_OFFSET_S and chk.disagrees
    assert chk.search_s == pytest.approx(DECOY_D / 2, abs=0.004)
    out = capsys.readouterr().out
    assert "T3 offset check, planted: the search gives -4" in out and "scored at the known T3 offset" in out


def test_the_cross_check_summary_lists_the_disagreement():
    rows, cyc, kicks, _, _ = planted_case()
    _, chk, _ = score(rows, cyc, kicks)
    rec = {"track": "planted", **C.t3_offset_dict(chk)}
    assert rec["t3_offset_ms"] == 0.0 and rec["t3_offset_disagrees"]
    back = C.t3_offset_checks([rec])[0]
    assert back.search_s == pytest.approx(chk.search_s, abs=5e-5) and back.disagrees
    lines = HL.summary([back], kind="T3 offset")
    assert lines[0].startswith("T3 offset: known 0.0 ms on 1 tracks")
    assert "T3 offset disagreements (scored at the known T3 offset): planted -4" in lines[1]


def test_horizons_ignore_a_planted_false_peak():
    """t3_horizons on the planted predictions: every horizon at the known lag (the derived 0.4 per window), none at
    the search's offset."""
    rows, cyc, kicks, ex, dec = planted_case()
    placed = C.cycle_predictions(cyc)
    hz = C.t3_horizons(placed, kicks, C.window_starts(rows["t_ms"] / 1000.0, DUR))
    for h in C.HORIZONS:
        assert np.nanmean(hz[h]) == pytest.approx(0.4, abs=0.03), h


# --- mutants: each must fail a check above ---------------------------------------------------------------------------


def mutate(fn, *edits):
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        assert src.count(old) == 1, f"mutation site gone: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(C))
    exec(compile(src, f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


SEARCHED = "t3_offset_search(pred_h - lag, span, kicks) or 0.0"
MUTANTS = {
    # the old T3: the search's offset for the headline
    "headline_searched": (C.score_windows, [("t3, _ = t3_windows(pred_h - lag, span, kicks, starts)",
                                             f"t3, _ = t3_windows(pred_h - lag, span, kicks, starts, offset={SEARCHED})")]),
    # T3_30 at the search's offset (the old 'T3's own offset')
    "tight_searched": (C.score_windows, [("t3_30 = t3_tight(pred_h - lag, span, kicks, starts)",
                                          f"t3_30 = t3_tight(pred_h - lag, span, kicks, starts, {SEARCHED})")]),
    # the horizons' old rule: searched once at horizon 1, kept at every horizon
    "horizons_searched": (C.t3_horizons, [("per[h], _ = t3_windows(pred, span, hits, starts, tol=tol)",
                                           "per[h], _ = t3_windows(pred, span, hits, starts, tol=tol, offset="
                                           "t3_offset_search(*horizon_predictions(cycles, 1), hits) or 0.0)")]),
    # the cross-check that reports the search as the offset used, so nothing ever disagrees
    "check_trusts_the_search": (C.offset_check, [("T3_OFFSET_S, what", "t3_offset_search(pred, span, hits, tol) or 0.0, what")]),
}


def planted_checks(sw):
    """test_a_planted_false_peak_no_longer_moves_t3's assertions on a (mutated) score_windows, without capsys."""
    rows, cyc, kicks, ex, dec = planted_case()
    wins, chk, _ = score(rows, cyc, kicks, sw)
    placed = C.cycle_predictions(cyc)
    span = (placed[0][0], placed[-1][0] + placed[-1][1])
    want = expected_t3([w["t0"] for w in wins], span, kicks, ex, dec)
    assert np.allclose(col(wins, "T3"), want, equal_nan=True)
    assert np.allclose(col(wins, "T3_30"), want, equal_nan=True)
    for h in C.HORIZONS:
        assert np.nanmean(col(wins, f"T3_h{h}")) == pytest.approx(0.4, abs=0.03), h
    assert chk.lag_s == C.T3_OFFSET_S and chk.disagrees


def test_planted_checks_pass_on_the_real_scorer():
    planted_checks(C.score_windows)


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_fails_the_planted_checks(name):
    target, edits = MUTANTS[name]
    m = mutate(target, *edits)
    if target is C.score_windows:
        sw = m
    else:   # the real score_windows, calling the mutant
        sw = mutate(C.score_windows)
        sw.__globals__[target.__name__] = m
    with pytest.raises(AssertionError):
        planted_checks(sw)


# --- source check: no study searches T3's offset for a score -----------------------------------------------------------

T3_SCORE_CALLS = {"t3_windows", "t3_tight"}


def offset_violations(src: str, name: str) -> list[str]:
    """Why a module might score T3 at a searched offset (empty: fine): a call passing `search_offset`; t3_windows or
    t3_tight given an offset other than T3_OFFSET_S; t3_offset_search called anywhere but confidence_study's
    offset_check."""
    bad = []
    tree = ast.parse(src)
    owner = {}
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            for x in ast.walk(f):
                owner.setdefault(id(x), f.name)
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        fn = getattr(n.func, "attr", None) or getattr(n.func, "id", None)
        if any(k.arg == "search_offset" for k in n.keywords):
            bad.append(f"{name}:{n.lineno}: passes search_offset")
        if fn == "t3_offset_search" and not (name == "confidence_study.py" and owner.get(id(n)) == "offset_check"):
            bad.append(f"{name}:{n.lineno}: searches T3's offset outside offset_check")
        if fn in T3_SCORE_CALLS:
            given = [k.value for k in n.keywords if k.arg == "offset"]
            if fn == "t3_windows" and len(n.args) >= 6:
                given.append(n.args[5])
            if fn == "t3_tight" and len(n.args) >= 5:
                given.append(n.args[4])
            for v in given:
                if (getattr(v, "attr", None) or getattr(v, "id", None)) not in ("T3_OFFSET_S", "offset"):
                    bad.append(f"{name}:{n.lineno}: {fn} at an offset other than T3_OFFSET_S")
    return bad


def test_no_study_scores_t3_at_a_searched_offset():
    mods = [p for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")]
    assert any(p.name == "confidence_study.py" for p in mods)
    bad = [v for p in mods for v in offset_violations(p.read_text(), p.name)]
    assert not bad, bad


OLD_STUDY = '''
import confidence_study as C
def t3_table(p1, s1, hits, starts):
    _, off = C.t3_windows(p1, s1, hits, starts, search_offset=True)
    return C.t3_windows(p1, s1, hits, starts, offset=off)
'''
SEARCHING_STUDY = '''
import confidence_study as C
def t3_table(p1, s1, hits, starts):
    off = C.t3_offset_search(p1, s1, hits)
    return C.t3_tight(p1, s1, hits, starts, off)
'''


@pytest.mark.parametrize("src, n", [(OLD_STUDY, 2), (SEARCHING_STUDY, 2)])
def test_the_source_check_catches_a_searching_study(src, n):
    assert len(offset_violations(src, "x.py")) == n
