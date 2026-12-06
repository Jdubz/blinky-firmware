"""L1 for candidate 1's reference (stream_choice_ref.py, and its driver in kick_choice_whatif.py;
KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md section 3.1): known answers on synthetic event, flag and prediction
sequences, and the must-fail mutants (plan 3.3), each running the real reference with one rule changed.

Expected values are derived here from the definitions: J_s = TP_s / NC - FP_s / NU from leaky sums that every stream
shares; the switch after more than 0.05 of lead held for 4.5 s of cycles. Where both streams' sums are built from the
same per-cycle counts they are equal floats, so J differences are exact.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

import cycle_choice_xref as CX
import kick_choice_whatif as W
import stream_choice_ref as SC

HERE = Path(__file__).resolve().parent
T = 60 / 128             # a beat cycle at 128 BPM (s)
NB = 16
P_F = T * 62.5           # frames


def m(idx, nb=NB):
    out = np.zeros(nb, bool)
    out[list(idx)] = True
    return out


def run(seq, sc=None):
    """seq: per cycle (preds0, preds1, conf, unc) as bin lists; returns the choice after each cycle."""
    sc = sc or SC.StreamChoice()
    out = []
    for p0, p1, c, u in seq:
        sc.score([m(p0), m(p1)], m(c), m(u), T)
        out.append(sc.chosen)
    return out, sc


# --- known answers ---------------------------------------------------------------------------------------------------


def test_bass_slots_unconfirmed_kick_slots_confirmed():
    """Stream 0 predicts the kick and both bass slots, stream 1 the kick only: J0 = 1 - 1 = 0, J1 = 1 - 0 = 1 from the
    first cycle (both classes present), so stream 1 leads by 1 > 0.05 on every cycle and is chosen on the cycle where
    the lead reaches 4.5 s: the ceil(4.5 / T)-th (10th at 128 BPM)."""
    seq = [([0, 6, 10], [0], [0], [6, 10])] * 20
    ch, sc = run(seq)
    k = math.ceil(SC.DWELL_S / T)
    assert ch.index(1) == k - 1 and all(c == 1 for c in ch[k - 1:])
    assert sc.j(0) == 0.0 and sc.j(1) == 1.0


def test_uninformative_flags_never_switch():
    """P at random (50%): where P carries no information both memories fold the same slots, so the two predictions are
    the same and J0 = J1 exactly on every cycle: no switch, ever."""
    rng = np.random.default_rng(1)
    seq = []
    for _ in range(2000):
        ev = [0, 6, 10]
        c = [b for b in ev if rng.random() < 0.5]
        seq.append((ev, ev, c, [b for b in ev if b not in c]))
    ch, sc = run(seq)
    assert set(ch) == {0}


def test_the_bias_case_is_documented():
    """A hat on the bass note at slot 10 gets it confirmed every bar. Stream 0 predicts {0, 6, 10}, stream 1 {0, 10}.
    Against the flags (confirmed {0, 10}, unconfirmed {6}): J0 = 1 - 1 = 0, J1 = 1 - 0 = 1. Against the true classes
    (K {0}, B {6, 10}): J0 = 0, J1 = 1 - 1/2 = 1/2. Same order here, but the flags overstate stream 1's lead by 1/2:
    the limit research 3.1 names, which L5's bias check measures per track."""
    flags, human = W.Totals(), W.Totals()
    for _ in range(50):
        preds = [m([0, 6, 10]), m([0, 10])]
        flags.add(preds, m([0, 10]), m([6]))
        human.add(preds, m([0]), m([6, 10]))
    assert flags.j() == [0.0, 1.0] and human.j() == [0.0, 0.5]


def test_edges_margin_tie_and_undefined():
    assert SC.decide(0, 0.0, [0.5, 0.55], 10.0) == (0, 0.0)          # exactly the margin: never
    assert SC.decide(0, 0.0, [0.5, 0.5], 10.0) == (0, 0.0)           # a tie keeps the incumbent
    assert SC.decide(1, 0.0, [0.5, 0.5], 10.0) == (1, 0.0)
    assert SC.decide(0, 4.0, [float("nan"), 0.9], 10.0) == (0, 0.0)  # undefined holds and the lead restarts
    assert SC.decide(0, 0.0, [0.5, 0.5501], 4.5) == (1, 0.0)         # a lead held 4.5 s switches ...
    assert SC.decide(0, 0.0, [0.5, 0.5501], 4.4999) == (0, 4.4999)   # ... held less doesn't
    # no confirmed (or no unconfirmed) events: no decision, whatever the predictions
    ch, sc = run([([0], [], [], [0, 6])] * 30)
    assert set(ch) == {0} and math.isnan(sc.j(0))
    ch, sc = run([([], [0], [0], [])] * 30)
    assert set(ch) == {0} and math.isnan(sc.j(1))


def test_restart_returns_to_stream_0():
    seq = [([0, 6, 10], [0], [0], [6, 10])] * 20
    ch, sc = run(seq)
    assert sc.chosen == 1
    sc.restart()
    assert sc.chosen == 0 and sc.NC == 0 and math.isnan(sc.j(1))


# --- the driver: two memories at the cycles, candidate 1 on top --------------------------------------------------------


def stream_case(n_beats=200, seed=0, bass=True, conf_kicks=1.0, conf_bass=0.0):
    """Kicks on every beat (bin 0), bass between them (half a beat later) on every beat; flags by rate (seeded)."""
    rng = np.random.default_rng(seed)
    kicks = [int(round(i * P_F)) for i in range(n_beats)]
    bassf = [int(round(i * P_F + P_F / 2)) for i in range(n_beats)] if bass else []
    conf = [k for k in kicks if rng.random() < conf_kicks] + [b for b in bassf if rng.random() < conf_bass]
    allf = sorted(kicks + bassf)
    unc = [f for f in allf if f not in set(conf)]
    cycles = [(i * P_F, P_F) for i in range(n_beats + 2)]
    return allf, sorted(conf), unc, kicks, bassf, cycles


def drive(allf, conf, unc, cycles, truth=None, drive_fn=W.drive_cycles, cand_cls=W.Candidate1):
    lock = W.Lockstep({"all": CX.Replay(), "confirmed": CX.Replay()},
                      {"all": allf, "confirmed": sorted(set(conf) | (set(allf) - set(conf) - set(unc)))})
    c1 = cand_cls(("all", "confirmed"), conf, unc, truth)
    drive_fn(cycles, lock, P_F, c1)
    return lock, c1


def test_driver_chooses_the_confirmed_stream_where_bass_is_unconfirmed():
    allf, conf, unc, kicks, bassf, cyc = stream_case()
    lock, c1 = drive(allf, conf, unc, cyc, truth=(kicks, bassf))
    s = c1.summary()
    assert c1.choice["1x"].chosen == 1 and s["1x"]["J_flags"][1] > s["1x"]["J_flags"][0]
    assert s["1x"]["J_human"] == s["1x"]["J_flags"]      # here the flags are the truth


def test_808_case_stays_on_stream_0():
    """808 kicks: P rejects every kick and there is no bass: no confirmed event, J undefined, the choice holds stream 0
    on every cycle. With one kick in ten confirmed at random the confirmed memory never holds p >= 0.4 for long, and
    both J stay near each other: no switch."""
    allf, conf, unc, kicks, bassf, cyc = stream_case(bass=False, conf_kicks=0.0)
    _, c1 = drive(allf, conf, unc, cyc)
    assert all(e[f"{p}_chosen"] == 0 for e in c1.log for p in W.CHOICE_PREDICTORS)
    allf, conf, unc, kicks, bassf, cyc = stream_case(bass=False, conf_kicks=0.1, seed=4)
    _, c1 = drive(allf, conf, unc, cyc)
    assert all(e[f"{p}_chosen"] == 0 for e in c1.log for p in W.CHOICE_PREDICTORS)


def test_a_new_event_is_never_predicted_by_the_memory_that_just_learned_it():
    """Kicks from the start; a bass note appears first in beat 1 (bin 8, unconfirmed), the first cycle scored (S3
    learns beat 0 first). The prediction scored for beat 1 was made from beat 0 alone, where bin 8 had a miss (p 1/4):
    neither stream predicted it, so beat 1 adds no unconfirmed match. After learning beat 1, bin 8 holds p 1/2, a peak:
    a memory scored after learning would have predicted it."""
    kicks = [int(round(i * P_F)) for i in range(60)]
    bassf = [int(round(i * P_F + P_F / 2)) for i in range(1, 60)]
    allf = sorted(kicks + bassf)
    _, c1 = drive(allf, kicks, bassf, [(i * P_F, P_F) for i in range(62)])
    assert check_first_bass(c1)


def check_first_bass(c1) -> bool:
    e = next(x for x in c1.log if abs(x["start"] - 1 * P_F) < 1)
    return all(mu == 0 for _, mu in e["1x"])


def test_causality_of_the_choice_and_the_combined_prediction():
    """Changing the events or flags from cycle k on changes no choice and no combined prediction before cycle k (the
    combined prediction made at cycle k's start included)."""
    a = stream_case(seed=2, conf_kicks=0.9, conf_bass=0.2)
    k = 90
    rng = np.random.default_rng(9)
    cut = k * P_F - 2
    conf_b = [f for f in a[1] if f < cut] + [f for f in a[0] if f >= cut and rng.random() < 0.5]
    unc_b = [f for f in a[0] if f not in set(conf_b)]
    _, c1a = drive(a[0], a[1], a[2], a[5])
    _, c1b = drive(a[0], conf_b, unc_b, a[5])
    assert check_prefix(c1a, c1b, k)
    assert causal_use(c1a) and causal_use(c1b)


def causal_use(c1) -> bool:
    """Every combined prediction was made by a choice that had scored only cycles starting before its own."""
    return bool(c1.used) and all(last is None or last < start - 0.5 for start, last in c1.used)


def check_prefix(c1a, c1b, k) -> bool:
    for wa, wb in zip(c1a.combined[:k + 1], c1b.combined[:k + 1]):
        if (wa is None) != (wb is None):
            return False
        if wa is not None and not all(np.array_equal(wa.preds[p][h], wb.preds[p][h])
                                      for p in W.CHOICE_PREDICTORS for h in W.HORIZONS):
            return False
    la = [e for e in c1a.log if e["start"] < k * P_F - 2]
    lb = [e for e in c1b.log if e["start"] < k * P_F - 2]
    return la == lb


def test_section_restart_follows_stream_0s_memory():
    allf, conf, unc, kicks, bassf, cyc = stream_case()
    lock, c1 = drive(allf, conf, unc, cyc)
    assert c1.restarts == sum(1 for e in lock.replays["all"].log if e.get("formed") or e.get("novelty"))
    assert c1.restarts >= 1   # S3's activation is a section start

    class Fake:
        log = [{"formed": False, "novelty": True}]
    c1.section(Fake())
    assert all(c.chosen == 0 and c.NC == 0 for c in c1.choice.values())


def test_the_choice_reads_no_labels():
    """The human classes reach only the bias check's sums: the same events and flags with different truth give the
    same choices and combined predictions."""
    allf, conf, unc, kicks, bassf, cyc = stream_case(seed=3, conf_kicks=0.8, conf_bass=0.3)
    _, a = drive(allf, conf, unc, cyc, truth=(kicks, bassf))
    _, b = drive(allf, conf, unc, cyc, truth=(bassf, kicks))
    assert check_prefix(a, b, len(cyc))


# --- mutants (plan 3.3) ------------------------------------------------------------------------------------------------


class Circular(SC.StreamChoice):
    """Mutant: each stream scored by F against its own events (stream 0: all, stream 1: the confirmed ones)."""

    def restart(self):
        super().restart()
        self.M, self.D = [0.0, 0.0], [0.0, 0.0]

    def score(self, preds, conf, unc, T):
        import cycle_choice_ref as R
        lam = math.exp(-T / SC.TAU_S)
        own = [np.asarray(conf) | np.asarray(unc), np.asarray(conf)]
        for s, p in enumerate(preds):
            p = np.asarray(p, bool)
            self.M[s] = lam * self.M[s] + R.max_matching(own[s], p)
            self.D[s] = lam * self.D[s] + own[s].sum() + p.sum()
        self.chosen, self.lead = SC.decide(self.chosen, self.lead,
                                           [2 * self.M[s] / self.D[s] if self.D[s] else 0.0 for s in range(2)], T)
        return []


class Accuracy(SC.StreamChoice):
    """Mutant: plain accuracy against the flags, (TP + unpredicted unconfirmed) / all, not the balanced J."""

    def j(self, s):
        n = self.NC + self.NU
        return float("nan") if self.NC < 1 or self.NU < 1 else (self.TP[s] + self.NU - self.FP[s]) / n


def trance_case():
    """A regular rolling bass (slot 8, every cycle, unconfirmed) under confirmed kicks (slot 0): stream 0 predicts
    both, stream 1 the kicks. Each stream folds its own events perfectly (F 1 each: the circular rule sees a tie and
    stays), while J0 = 0 and J1 = 1: the right choice is stream 1."""
    return [([0, 8], [0], [0], [8])] * 30


def imbalance_case():
    """Kicks at slot 0 confirmed on 3 cycles in 10, four unconfirmed bass notes per cycle; stream 0 predicts the kick
    slot, stream 1 nothing. Accuracy: stream 0 (0.3 + 4) / 5 = 0.86, stream 1 (0 + 4.7) / 5 = 0.94, so plain
    accuracy switches to predicting nothing; J0 = 1 - 0.7 / 4.7 = 0.85 against J1 = 0 keeps stream 0."""
    return [([0], [], [0] if i % 10 in (0, 3, 6) else [], ([3, 6, 9, 12] + ([] if i % 10 in (0, 3, 6) else [0])))
            for i in range(200)]


def test_reference_on_the_mutant_cases():
    assert run(trance_case())[0][-1] == 1
    assert set(run(imbalance_case())[0]) == {0}


def test_mutant_circular_fails_the_trance_case():
    assert run(trance_case(), Circular())[0][-1] != 1


def test_mutant_plain_accuracy_fails_the_imbalance_case():
    assert set(run(imbalance_case(), Accuracy())[0]) != {0}


def test_mutant_no_hysteresis_fails_a_fill():
    """A fill: the confirmed stream leads by 0.1 for three cycles (1.4 s at 128 BPM, under 4.5 s), then trails. With
    the dwell it never switches; switching on any lead switches at once."""
    js = [[0.5, 0.6]] * 3 + [[0.5, 0.4]] * 10
    chosen, lead = 0, 0.0
    ref = []
    for j in js:
        chosen, lead = SC.decide(chosen, lead, j, T)
        ref.append(chosen)
    assert set(ref) == {0}
    chosen, lead = 0, 0.0
    mut = []
    for j in js:
        chosen, lead = SC.decide(chosen, lead, j, T, dwell=0.0)
        mut.append(chosen)
    assert 1 in mut


def drive_cycles_after_learning(cycles, lock, beat_f, cand1):
    """Mutant: the ended cycle is scored with the predictions made after the memories learned it."""
    prev = None
    for start_f, period_f in cycles:
        frame, back = int(round(start_f)), float(round(start_f) - start_f)
        if prev is not None:
            s0 = prev[0] - prev[1]
            lock.cycle(s0, prev[2], 0.0, (prev[0], prev[1]), (frame, back))
            cand1.prev = {k: W.wrap_of(rp, prev[0], prev[1], prev[2], beat_f) for k, rp in lock.replays.items()}
            cand1.ended(s0, prev[2])
            cand1.section(lock.replays[cand1.streams[0]])
        prev = (frame, back, period_f)
        cand1.after_call(lock.after_call(frame, back, period_f, beat_f))


def drive_cycles_lookahead(cycles, lock, beat_f, cand1):
    """Mutant: before the combined prediction of a cycle is made, that cycle is scored (its events read ahead)."""
    prev = None
    for i, (start_f, period_f) in enumerate(cycles):
        frame, back = int(round(start_f)), float(round(start_f) - start_f)
        if prev is not None:
            s0 = prev[0] - prev[1]
            lock.cycle(s0, prev[2], 0.0, (prev[0], prev[1]), (frame, back))
            cand1.section(lock.replays[cand1.streams[0]])
        prev = (frame, back, period_f)
        cand1.prev = lock.after_call(frame, back, period_f, beat_f)
        cand1.ended(start_f, period_f)
        cand1.after_call(cand1.prev)


def test_mutant_scoring_after_learning_is_caught():
    kicks = [int(round(i * P_F)) for i in range(60)]
    bassf = [int(round(i * P_F + P_F / 2)) for i in range(1, 60)]
    allf = sorted(kicks + bassf)
    _, c1 = drive(allf, kicks, bassf, [(i * P_F, P_F) for i in range(62)], drive_fn=drive_cycles_after_learning)
    assert not check_first_bass(c1)


def test_mutant_lookahead_is_caught():
    a = stream_case(seed=2, conf_kicks=0.9, conf_bass=0.2)
    k = 90
    rng = np.random.default_rng(9)
    cut = k * P_F - 2
    conf_b = [f for f in a[1] if f < cut] + [f for f in a[0] if f >= cut and rng.random() < 0.5]
    unc_b = [f for f in a[0] if f not in set(conf_b)]
    _, c1a = drive(a[0], a[1], a[2], a[5], drive_fn=drive_cycles_lookahead)
    assert not causal_use(c1a)


# --- the constants are the doc's, never the reviews' -------------------------------------------------------------------

REVIEW_READS = ("load_drum_labels", "drums_human", "CORPUS", "blinky_scoring", "json", "reviewed", "study.json")


def constant_violations(src: str) -> list[str]:
    """Why a reference module might take a constant from the reviews (empty: fine): it names a corpus or label reader,
    or reads a file."""
    tree = ast.parse(src)
    names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(tree)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    bad = [w for w in REVIEW_READS if w in names]
    bad += ["open()" for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "open"]
    bad += [f"{n.value}" for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and ("edm/" in n.value or ".json" in n.value)]
    return bad


def test_the_constants_are_derived_not_read_from_the_reviews():
    import cycle_choice_ref as R
    import slot_confirmation as SL
    for name in ("stream_choice_ref.py", "slot_confirmation.py"):
        assert constant_violations((HERE / name).read_text()) == [], name
    assert (SC.TAU_S, SC.MARGIN, SC.DWELL_S, SC.MIN_CLASS) == (R.TAU_S, R.MARGIN, R.DWELL_S, 1.0) == (16.0, 0.05, 4.5, 1.0)
    assert SL.TOP == (1, 2) and SL.GATE == (1, 2)


def test_mutant_constants_read_from_the_reviews_are_caught():
    src = (HERE / "slot_confirmation.py").read_text()
    assert constant_violations(src + "\nimport json\nGATE = tuple(json.load(open('study.json'))['gate'])\n")
    assert constant_violations(src.replace("GATE = (1, 2)", "from run_tracker_eval import CORPUS\nGATE = (1, 2)"))
