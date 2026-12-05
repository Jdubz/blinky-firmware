"""T3's cycles are the tracker's own (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.0, 10 item 7).

Until 2026-12-06 every study's T3 (and T3s, the horizons, the S3 and fold predictions) read the pattern dump's cycles:
the 60 fps rows' output phase falling by more than half a cycle. Those miss a forward phase correction near half a
cycle and add the re-crossing after a backward one (#298: 0-23 of the tracker's cycles missing and 0-55 extra per
reviewed track). T3 now scores the tracker's cycle reports (confidence_study.tracker_cycles: the --signals-trace C
calls, each with the pattern it held at the start), placed by one function (confidence_study.cycle_predictions /
place) in every study.

  - known answers: a synthetic tracker with two forward corrections near half a cycle, three backward ones and one
    forward correction landing well past the accent. The dump's wraps and the tracker's cycles differ by exactly 2
    missing and 3 extra; T3 is 1 in every window on the tracker's cycles, and on the dump's it is the value derived
    here from the misses and extras;
  - must-fail mutants: T3 on the dump's wraps; the start without `back`; the pattern of the next report;
  - parsing: the pattern is the P call immediately before its C call, none without one; decisions counted;
  - source: every study that scores T3 takes its cycles from the tracker's reports and none reads the pattern dump,
    rebuilds a start from the rows' phase or places predictions itself (an AST check, as test_harness_lag.py's), with
    must-fail sources for the checker.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import confidence_study as C

HERE = Path(__file__).resolve().parent
P = 32                       # frames per cycle: 0.512 s
FPS = C.FPS_SPECTRAL
DUR = 60.0
LAG = 0.030                  # harness clock = label clock + LAG
N_FRAMES = int(DUR * FPS)

# (from frame, at phase, correction): applied once, at the first frame from `from frame` whose phase after the advance
# is in [at, at + 1/P). Forward by 0.49 at phase 0.6: across the accent, and the rows' phase falls by only
# 1 - 0.49 - 1/32 = 0.479 (< 0.5): the dump misses it. Backward by 0.3 at phase 0.1: back across the accent, and the
# phase re-crosses 0 0.2 cycle later, which the tracker skips (it counted that accent) and the dump writes. Forward by
# 0.45 at phase 0.75: across the accent, landing at 0.2 (back = 6.4 frames, 102 ms): both see it, and a start that
# ignored `back` would be 102 ms late.
FWD_HALF = [(340, 0.6, 0.49), (1010, 0.6, 0.49)]
BACKWARD = [(580, 0.1, -0.30), (1203, 0.1, -0.30), (1604, 0.1, -0.30)]
FWD_FAR = [(820, 0.75, 0.45)]


def simulate(corrections=None):
    """A tracker's phase frame by frame (advance 1/P a frame, then any correction, as AudioTracker's advancePlpPhase
    and correctPlpPhase), its cycle reports (frame, back) by its rules (a report at each accent crossed forward, by an
    advance or a correction; a backward crossing sets skipNextWrap_ and the next advance's report is skipped), and the
    phase after each frame (the rows')."""
    pending = sorted(FWD_HALF + BACKWARD + FWD_FAR if corrections is None else corrections)
    phase, skip = 0.0, False
    reports, phases, applied = [], np.zeros(N_FRAMES + 1), []
    for f in range(1, N_FRAMES + 1):
        p = phase + 1.0 / P
        if p >= 1.0:
            p -= 1.0
            if not skip:
                reports.append((f, p * P))
            skip = False
        d = None
        if pending and f >= pending[0][0] and pending[0][1] <= p < pending[0][1] + 1.0 / P:
            d = pending.pop(0)[2]
            applied.append((f, d))
        if d is not None:
            q = p + d
            if q >= 1.0:
                q -= 1.0
                if not skip:
                    reports.append((f, q * P))
                skip = False
            elif q < 0.0:
                q += 1.0
                skip = True
            p = q
        phase = phases[f] = p
    assert not pending, pending
    simulate.applied = applied
    return reports, phases


def pattern(*bins: int) -> np.ndarray:
    pat = np.zeros(P)
    pat[list(bins)] = 1.0
    return pat


def rows_of(phases: np.ndarray) -> np.ndarray:
    """The rows, one per spectral frame on the harness clock (frame f at f / 62.5 s), with the tracker's phase."""
    names = ["t_ms", "phase", "period_f", "onset", "rhythm", "periodicity", "slot"] + C.ROW_SIGNALS
    rows = np.zeros(N_FRAMES, dtype=[(n, float) for n in dict.fromkeys(names)])
    rows["t_ms"] = np.arange(1, N_FRAMES + 1) / FPS * 1000.0
    rows["phase"] = phases[1:]
    rows["period_f"] = P
    rows["slot"] = -1
    return rows


def dump_wraps(rows: np.ndarray, pat: np.ndarray) -> list[C.TrackerCycle]:
    """The pattern dump's cycles as T3 read them until 2026-12-06, as TrackerCycles so score_windows takes them: a wrap
    where the rows' phase falls by more than 0.5 (the harness's --pattern-dump rule), its start the row time minus the
    row phase x the period (score_windows' old rebuild)."""
    ph = rows["phase"]
    return [C.TrackerCycle(i + 1, float(ph[i] * P), float(P), pat) for i in range(1, len(rows)) if ph[i] < ph[i - 1] - 0.5]


def trace_text(reports, patterns, decisions_at=()) -> str:
    """A --signals-trace: an F call every frame, a D call at each frame in decisions_at (after the frame's C), and for
    each report a P call with its pattern (None: no P, the tracker had no pattern yet) then the C call."""
    by_frame = {f: (b, pt) for (f, b), pt in zip(reports, patterns)}
    out = []
    for f in range(1, N_FRAMES + 1):
        out.append(f"F,{f},0,0,0|0")
        if f in by_frame:
            b, pt = by_frame[f]
            if pt is not None:
                out.append("P," + ",".join(f"{x:.9g}" for x in pt) + "|0")
            out.append(f"C,{f},{b:.9g},{P}|0")
        if f in decisions_at:
            out.append(f"D,{f},{P},{P},{P},{P},0.5,0.5,0.5|0")
    return "\n".join(out) + "\n"


def scenario(tmp_path: Path):
    reports, phases = simulate()
    sig = tmp_path / "sig.csv"
    sig.write_text(trace_text(reports, [pattern(0)] * len(reports)))
    cycles = C.tracker_cycles(sig)
    kicks = np.array([c.start for c in cycles]) - LAG          # the human kicks: on every cycle the tracker starts
    return reports, phases, cycles, kicks


def score(rows, cycles, kicks, search=False):
    return C.score_windows(rows, cycles, kicks, np.zeros(0), kicks, LAG, P / FPS, DUR, search_offset=search)


def t3(wins) -> np.ndarray:
    return np.array([w["T3"] for w in wins], float)


def expected_dump_t3(wins, kicks, missed, extra) -> np.ndarray:
    """T3 per window on the dump's wraps, derived from the case: every prediction is exactly on a kick except the
    extras (each 0.2 cycle, 102 ms, after a kick: unmatched), and the kicks of the missed cycles have none. So in a
    window with K kicks, M of them missed and E extras, F = 2 (K - M) / (2 (K - M) + M + E). The span is the dump's
    (its first wrap to its last + a period), the same as the tracker's here."""
    out = []
    for w in wins:
        w0, w1 = w["t0"], w["t0"] + C.WIN_S
        k = int(((kicks >= w0) & (kicks < w1)).sum())
        m = int(((missed >= w0) & (missed < w1)).sum())
        e = int(((extra >= w0) & (extra < w1)).sum())
        out.append(2 * (k - m) / (2 * (k - m) + m + e) if k + e else np.nan)
    return np.array(out)


# --- the scenario is what it says ------------------------------------------------------------------------------------


def test_the_dump_misses_two_cycles_and_adds_three(tmp_path):
    reports, phases, cycles, _ = scenario(tmp_path)
    dump = dump_wraps(rows_of(phases), pattern(0))
    tr = np.array([c.start for c in cycles])
    du = np.array([c.start for c in dump])
    missing = [s for s in tr if np.min(np.abs(du - s)) > 1e-6]
    extra = [s for s in du if np.min(np.abs(tr - s)) > 1e-6]
    assert len(cycles) == len(reports) and len(missing) == 2 and len(extra) == 3
    assert len(dump) == len(cycles) - 2 + 3
    # where both see a cycle the starts agree (the dump's rebuild is exact on this phase): the difference is only the
    # missing and extra cycles
    both = [s for s in du if np.min(np.abs(tr - s)) <= 1e-6]
    assert len(both) == len(cycles) - 2
    # the two missed are the forward corrections near half a cycle (reported at the correction's frame), the three
    # extra the re-crossings after the backward ones (0.2 cycle after the correction)
    applied = dict(simulate.applied)
    fwd_half = [f for f, d in applied.items() if d == 0.49]
    back = [f for f, d in applied.items() if d < 0]
    assert len(fwd_half) == 2 and len(back) == 3
    assert sorted(c.frame for c in cycles if c.start in missing) == fwd_half
    assert all(any(abs(s - (f + 0.2 * P) / FPS) <= 1 / FPS for f in back) for s in extra), extra
    # the far forward correction is a cycle whose start is 6.4 frames before its report
    far = [c for c in cycles if applied.get(c.frame) == 0.45]
    assert len(far) == 1 and far[0].back == pytest.approx(0.2 * P, abs=1.0)


# --- known answers ---------------------------------------------------------------------------------------------------


def test_t3_is_one_on_exactly_the_tracker_cycles(tmp_path):
    """Kicks on every cycle the tracker starts, one predicted at each start: T3 1 in every window (with the offset
    search on and off, the offset 0), and score_windows counts exactly the tracker's cycles."""
    reports, phases, cycles, kicks = scenario(tmp_path)
    rows = rows_of(phases)
    for search in (False, True):
        wins, off, n = score(rows, cycles, kicks, search)
        v = t3(wins)
        assert n == len(reports)
        assert np.isfinite(v).sum() > 40 and np.nanmin(v) == pytest.approx(1.0), search
        assert abs(off) <= 0.002


def test_t3_on_the_dump_wraps_is_the_derived_value(tmp_path):
    """The same run scored on the dump's wraps loses the two missed kicks and gains three false predictions, window by
    window as derived (expected_dump_t3): the size of the fault, from first principles."""
    reports, phases, cycles, kicks = scenario(tmp_path)
    rows = rows_of(phases)
    dump = dump_wraps(rows, pattern(0))
    tr = np.array([c.start for c in cycles])
    du = np.array([c.start for c in dump])
    missed = np.array([s for s in tr if np.min(np.abs(du - s)) > 1e-6]) - LAG
    extra = np.array([s for s in du if np.min(np.abs(tr - s)) > 1e-6]) - LAG
    wins, _, n = score(rows, dump, kicks)
    assert n == len(cycles) + 1
    got, want = t3(wins), expected_dump_t3(wins, kicks, missed, extra)
    assert np.allclose(got, want, equal_nan=True), [(w["t0"], a, b) for w, a, b in zip(wins, got, want) if a != b]
    # below 1 in exactly the windows that hold a difference (each of the 5 shows)
    hold = np.array([((missed >= w["t0"]) & (missed < w["t0"] + C.WIN_S)).any()
                     or ((extra >= w["t0"]) & (extra < w["t0"] + C.WIN_S)).any() for w in wins])
    assert np.array_equal(got < 1.0, hold) and hold.sum() >= 5


def test_mutant_t3_on_the_dump_wraps_fails(tmp_path):
    """Must fail: the known answers above with T3 reading the dump's wraps (what every study did until 2026-12-06)."""
    reports, phases, cycles, kicks = scenario(tmp_path)
    rows = rows_of(phases)
    wins, _, n = score(rows, dump_wraps(rows, pattern(0)), kicks)
    with pytest.raises(AssertionError):
        assert n == len(reports)
        assert np.nanmin(t3(wins)) == pytest.approx(1.0)


def test_mutant_start_without_back_fails(tmp_path):
    """Must fail: each start taken at the report's frame, without `back` (the far forward correction's kick is then
    102 ms from its prediction)."""
    reports, phases, cycles, kicks = scenario(tmp_path)
    no_back = [c._replace(back=0.0) for c in cycles]
    wins, _, _ = score(rows_of(phases), no_back, kicks)
    with pytest.raises(AssertionError):
        assert np.nanmin(t3(wins)) == pytest.approx(1.0)


def test_cycle_predictions_need_tracker_cycles():
    """T3 refuses anything but the tracker's cycles: a pattern-dump entry (row time, period frames, pattern) can't be
    passed by mistake."""
    with pytest.raises(TypeError):
        C.cycle_predictions([(1.0, 32.0, pattern(0))])
    with pytest.raises(TypeError):
        C.score_windows(rows_of(simulate({})[1]), [(1.0, 32.0, pattern(0))], np.zeros(0), np.zeros(0), np.zeros(0),
                        0.0, 0.512, DUR)


# --- the pattern each cycle predicts with ----------------------------------------------------------------------------


def pattern_case(tmp_path):
    """A steady tracker whose cycle 10 alone held a two-peak pattern at its start (an extra kick predicted half a cycle
    in), and whose cycle 0 had no pattern yet (no P call)."""
    reports, _ = simulate({})
    pats = [pattern(0, 16) if i == 10 else pattern(0) for i in range(len(reports))]
    pats[0] = None
    sig = tmp_path / "sig.csv"
    sig.write_text(trace_text(reports, pats, decisions_at=range(5, N_FRAMES, 100)))
    return reports, sig


def predicted(cycles) -> np.ndarray:
    return np.sort(np.concatenate([c[2] for c in C.cycle_predictions(cycles)]))


def check_pattern_case(cycles, reports):
    starts = np.array([(f - b) / FPS for f, b in reports])
    pred = predicted(cycles)
    assert len(cycles[0].pattern) == 0                             # no P before the first C: predicts nothing
    want = np.sort(np.concatenate([starts[1:], [starts[10] + 0.5 * P / FPS]]))
    assert np.allclose(pred, want), (len(pred), len(want))


def test_each_cycle_predicts_with_the_pattern_it_held_at_its_start(tmp_path):
    reports, sig = pattern_case(tmp_path)
    cycles = C.tracker_cycles(sig)
    assert [(c.frame, c.back) for c in cycles] == [(f, pytest.approx(b, abs=1e-6)) for f, b in reports]
    check_pattern_case(cycles, reports)
    # the decisions before each report (phase2_study's S1 order): one every 100 frames from frame 5, after that frame's C
    assert [c.decisions for c in cycles] == [len([d for d in range(5, N_FRAMES, 100) if d < f]) for f, _ in reports]


def tracker_cycles_next_pattern(path):
    """Mutant: each cycle takes the pattern of the next report (a pattern the tracker held only later)."""
    cyc = C.tracker_cycles(path)
    return [c._replace(pattern=n.pattern) for c, n in zip(cyc, cyc[1:])] + cyc[-1:]


def tracker_cycles_last_pattern_seen(path):
    """Mutant: the last P call seen before each C, not only the one immediately before it (a report without a pattern
    would inherit an old one)."""
    out, pat = [], np.zeros(0)
    for line in Path(path).read_text().splitlines():
        if line.startswith("P,"):
            pat = np.array([float(x) for x in line.split("|")[0].split(",")[1:]])
        elif line.startswith("C,"):
            v = line.split("|")[0].split(",")
            out.append(C.TrackerCycle(int(float(v[1])), float(v[2]), float(v[3]), pat))
    return out


@pytest.mark.parametrize("mutant", [tracker_cycles_next_pattern, tracker_cycles_last_pattern_seen])
def test_mutant_patterns_fail(tmp_path, mutant):
    reports, sig = pattern_case(tmp_path)
    if mutant is tracker_cycles_last_pattern_seen:   # a report without a pattern after one with
        txt = sig.read_text().splitlines()
        i = next(k for k, ln in enumerate(txt) if ln.startswith(f"C,{reports[20][0]},"))
        assert txt[i - 1].startswith("P,")
        del txt[i - 1]
        sig.write_text("\n".join(txt) + "\n")
        assert len(C.tracker_cycles(sig)[20].pattern) == 0          # the real parser: no pattern for it
    with pytest.raises(AssertionError):
        cyc = mutant(sig)
        if mutant is tracker_cycles_last_pattern_seen:
            assert len(cyc[20].pattern) == 0
        check_pattern_case(cyc, reports)


# --- every study scores T3 on the tracker's cycles, placed by the shared function -----------------------------------

T3_SCORERS = {"t3_windows", "t3_horizons", "score_windows", "score_track", "horizon_predictions", "t3_tight"}
CYCLE_SOURCES = {"tracker_cycles", "report_start", "harness_run"}     # harness_run: phase2_study's, calling tracker_cycles
PLACEMENT = {"cycle_predictions", "place", "score_windows", "score_track"}
DUMP_READERS = {"read_patterns"}
# Functions allowed to read the rows' phase, and why it isn't a cycle start.
ROW_PHASE_OK = {("phase2_study.py", "synthetic_debug"): "a debug dump of the rows' phase beside the cycles"}


def names_used(tree: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def _mentions(node: ast.AST, word: str) -> bool:
    return any(word in (getattr(n, "id", None) or getattr(n, "attr", None) or "") for n in ast.walk(node))


def violations(src: str, name: str) -> list[str]:
    """Why a module's T3 might not be on the tracker's cycles (empty: fine). Applies to modules that call a T3 scorer."""
    tree = ast.parse(src)
    used = names_used(tree)
    calls = {getattr(n.func, "attr", None) or getattr(n.func, "id", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    if not calls & T3_SCORERS:
        return []
    bad = []
    exempt = {id(x) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and (name, f.name) in ROW_PHASE_OK
              for x in ast.walk(f)}
    if not used & CYCLE_SOURCES:
        bad.append(f"{name}: scores T3 without the tracker's cycles (none of {sorted(CYCLE_SOURCES)})")
    if not calls & PLACEMENT:
        bad.append(f"{name}: scores T3 without the shared placement (none of {sorted(PLACEMENT)})")
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and (getattr(n.func, "attr", None) or getattr(n.func, "id", None)) in DUMP_READERS:
            bad.append(f"{name}:{n.lineno}: reads the pattern dump")
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "--pattern-dump" in n.value:
            bad.append(f"{name}:{n.lineno}: runs the harness with --pattern-dump")
        if (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)
                and n.slice.value in ("phase", "plp_phase") and id(n) not in exempt):
            bad.append(f"{name}:{n.lineno}: reads the rows' phase (a cycle start rebuilt from it?)")
        if (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.left, ast.BinOp)
                and isinstance(n.left.op, ast.Sub) and _mentions(n.left.left, "frame") and _mentions(n.left.right, "back")):
            bad.append(f"{name}:{n.lineno}: a cycle start computed here, not by report_start")
    return bad


def study_modules() -> list[Path]:
    return [p for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_") and p.name != "confidence_study.py"]


def test_every_study_scores_t3_on_the_tracker_cycles():
    scoring = [p.name for p in study_modules()
               if {getattr(n.func, "attr", None) or getattr(n.func, "id", None)
                   for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.Call)} & T3_SCORERS]
    # the studies that score T3 today (a new one is checked too; this list only proves the check sees them)
    for must in ("cycle_choice_study.py", "diagnostics_study.py", "pattern_loss_study.py", "pattern_sequence_study.py",
                 "phase2_study.py", "trust_study.py"):
        assert must in scoring, must
    bad = [v for p in study_modules() for v in violations(p.read_text(), p.name)]
    assert not bad, bad


def test_the_scorer_itself_places_at_the_tracker_cycles():
    """confidence_study: score_windows places T3 with cycle_predictions and never reads a dump or rebuilds a start from
    the rows' phase for it (it reads rows["phase"] only for T2); cycle_predictions places with place; phase2_study's
    harness_run takes its cycles from tracker_cycles."""
    def fn(path, name):
        tree = ast.parse((HERE / path).read_text())
        return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)

    def calls(node):
        return {getattr(n.func, "attr", None) or getattr(n.func, "id", None) for n in ast.walk(node)
                if isinstance(n, ast.Call)}
    sw = fn("confidence_study.py", "score_windows")
    assert "cycle_predictions" in calls(sw) and not calls(sw) & DUMP_READERS
    phase_reads = [n for n in ast.walk(sw) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)
                   and n.slice.value == "phase"]
    assert len(phase_reads) == 1                                    # phase = rows["phase"], T2's
    assert "place" in calls(fn("confidence_study.py", "cycle_predictions"))
    assert "tracker_cycles" in calls(fn("phase2_study.py", "harness_run"))


OLD_STUDY = '''
import confidence_study as C
def study(exe, pcm, pd):
    rows = run_harness(exe, pcm, out, 60, 0.25, 1, [f"--pattern-dump={pd}"])
    pats = C.read_patterns(pd)
    return C.score_windows(rows, pats, k, s, d, lag, b, e)
'''
OWN_START = '''
import confidence_study as C
def wraps(dumps, trace):
    cyc = C.tracker_cycles(trace)
    out = [((d.frame - d.back) / 62.5, d.period / 62.5, C.place(0.0, 1.0, [0], 1)) for d in dumps]
    return C.t3_windows(out, (0, 1), k, s)
'''
ROW_PHASE = '''
import confidence_study as C
def cycles(rows, pats, trace):
    C.tracker_cycles(trace)
    return [tw - rows["phase"][i] * p for i, (tw, p, _) in enumerate(pats)], C.score_windows(rows, [], k, s, d, 0, 1, 2)
'''
OWN_PLACEMENT = '''
import confidence_study as C
def t3(cycles, k, s):
    pred = [c.start + b / 32 * c.period_s for c in cycles for b in (0,)]
    return C.t3_windows(pred, (0, 1), k, s), C.report_start(1, 0)
'''
NO_SOURCE = '''
import confidence_study as C
def t3(wraps, k, s):
    return C.t3_windows([C.place(w.start, w.period, [0], 1) for w in wraps], (0, 1), k, s)
'''


@pytest.mark.parametrize("src", [OLD_STUDY, OWN_START, ROW_PHASE, OWN_PLACEMENT, NO_SOURCE],
                         ids=["dump", "own_start", "row_phase", "own_placement", "no_source"])
def test_the_source_check_catches_each_wrong_study(src):
    assert violations(src, "mutant")
