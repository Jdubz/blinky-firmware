"""L0 for the kick-evidence study (docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.25): the event classes, AUROC, precision and
recall on known lists; the confirmed stream decided by the trace's fields alone (a label-reading filter fails); the
bar rule; and, with the harness, the what-if driven by the chip's own events reproducing the chip's predictions and
driven by the truth predicting every kick.
"""

from __future__ import annotations

import inspect
import os

import numpy as np
import pytest

import kick_evidence_study as KS

EXE = os.environ.get("TRACKER_HARNESS")
FPS = 62.5


def test_event_table_known_answer():
    """Events at 1, 2, 3, 4 s (frames 62.5 x), lag 0; kicks at 1.0 and 3.02 s (both within 50 ms of an event) and 5 s
    (none): K = events 1 and 3, B = 2 and 4. P: K 20 and 10 dB, B 1 and 2 dB -> AUROC 1. Event 4 rejected, event 2
    confirmed: confirmed = {1, 2, 3}, precision all 0.5, confirmed 2/3; recall all 2/3, confirmed 2/3."""
    ev = [int(round(t * FPS)) for t in (1.0, 2.0, 3.0, 4.0)]
    dec = {ev[0]: (20 * 256, True), ev[1]: (1 * 256, True), ev[2]: (10 * 256, True), ev[3]: (2 * 256, False)}
    t = KS.event_table(ev, dec, np.array([1.0, 3.02, 5.0]), 0.0, 0.0, 10.0)
    assert (t["K"], t["B"], t["decided"]) == (2, 2, 4)
    assert t["auroc"] == 1.0 and t["precision_all"] == 0.5 and t["precision_confirmed"] == round(2 / 3, 3)
    assert t["recall_all"] == round(2 / 3, 3) and t["recall_confirmed"] == round(2 / 3, 3)
    assert t["K_confirmed"] == 1.0 and t["B_rejected"] == 0.5


def test_event_table_constant_p_is_half():
    ev = [int(round(t * FPS)) for t in (1.0, 2.0, 3.0, 4.0)]
    dec = {e: (5 * 256, True) for e in ev}
    assert KS.event_table(ev, dec, np.array([1.0, 3.0]), 0.0, 0.0, 10.0)["auroc"] == 0.5


def test_event_table_window_and_lag():
    """The lag moves events onto the label clock before the class: events 21.7 ms late still match."""
    ev = [int(round((t + 0.0217) * FPS)) for t in (1.0, 2.0)]
    t = KS.event_table(ev, {}, np.array([1.0, 2.0]), 0.0217, 0.0, 10.0)
    assert t["K"] == 2 and t["precision_all"] == 1.0 and t["decided"] == 0


def test_confirmed_stream_reads_no_labels():
    """Only the events and the chip's decisions decide the confirmed stream: undecided events stay, rejected go."""
    assert list(inspect.signature(KS.confirmed_frames).parameters) == ["events", "dec"]
    assert KS.confirmed_frames([10, 20, 30, 40], {10: (0, False), 20: (3000, True)}) == [20, 30, 40]


def check_confirmed_label_invariant(streams_for) -> bool:
    """The confirmed stream is the same whatever the labels: two different kick lists give the same stream."""
    ev, dec = [62, 125, 188, 250], {62: (3000, True), 125: (100, False)}
    a = streams_for(ev, dec, [1.0, 3.0], 0.0)["confirmed"]
    b = streams_for(ev, dec, [2.0, 4.0, 5.0], 0.0)["confirmed"]
    return a == b == [62, 188, 250]


def _leaky_streams_for(events, dec, kicks_label, lag):
    """A mutant: the confirmed stream keeps only events near a human kick (an oracle leak)."""
    out = KS.streams_for(events, dec, kicks_label, lag)
    kf = [k * FPS for k in kicks_label]
    out["confirmed"] = [e for e in events if any(abs(e - k) <= 3 for k in kf)]
    return out


def test_confirmed_stream_is_label_invariant():
    assert check_confirmed_label_invariant(KS.streams_for)


def test_a_leaky_filter_is_caught():
    assert not check_confirmed_label_invariant(_leaky_streams_for)


def test_bar_check_known_answers():
    def row(name, a, c):
        return {"track": name, "T3": {"all": {"chosen_h1": a}, "confirmed": {"chosen_h1": c}}}
    met = KS.bar_check([row("x", 0.40, 0.45), row("y", 0.50, 0.49)])
    assert met["met"] and met["mean_diff"] == 0.02 and not met["down_more_than_bar"]
    down = KS.bar_check([row("x", 0.40, 0.60), row("y", 0.50, 0.47)])
    assert not down["met"] and down["down_more_than_bar"] == {"y": -0.03}
    assert not KS.bar_check([row("x", 0.4, 0.39)])["met"]


needs = pytest.mark.skipif(not EXE, reason="TRACKER_HARNESS not set")


# --- what the chip has at a cycle call (ChipView; plan 9, "The kick-stream replay made causal", 2026-12-08) ---------


def _view_run():
    """A trace: onFrame at 10..16, cycle calls at 11 and 16 (after that frame's onFrame, as AudioTracker orders them).
    Kick events at 10, 13 and 16. Event 10 is rejected (P 1 dB) on the onFrame at 14, event 13 confirmed (P 9 dB) on
    the onFrame at 17; event 16 never decided."""
    from types import SimpleNamespace
    trace, ke, n = [], [], 0
    dec = {14: (10, 256, False), 17: (13, 9 * 256, True)}
    for f in range(10, 18):
        if f in dec:
            n += 1
        e = dec.get(f, (0, 0, False))
        trace.append(("F", [f], ()))
        ke.append((n, 0, 0, e[0], e[1], 0, int(e[2]), 0.0))
        if f in (11, 16):
            trace.append(("C", [f, 0.0, 20.0], ()))
            ke.append(ke[-1])
    return SimpleNamespace(trace=trace), ke


def check_view(view) -> bool:
    """Known answers: the events up to the call's frame (its own included); a decision counts from its own frame."""
    ev = [10, 13, 16]
    ok = view.events(ev)(11) == [10] and view.events(ev)(16) == ev
    ok &= view.confirmed(ev)(11) == [10]                     # 10 not yet decided at 11: the gate reads it confirmed
    ok &= view.confirmed(ev)(16) == [13, 16] and view.rejected(ev)(16) == [10]
    ok &= view.rejected(ev)(13) == [] and view.confirmed(ev)(17) == [13, 16]
    w = KS.AsOf(view, lambda p, k: (k, p))
    w.at(16)
    ok &= w.get(10, (True, 256)) == (False, 256) and w.get(13, (True, 256)) == (True, 256)   # 13 decided at 17
    w.at(17)
    ok &= w.get(13, (True, 256)) == (True, 9 * 256)
    return bool(ok)


def test_chip_view_known_answers():
    run, ke = _view_run()
    assert check_view(KS.ChipView(run, ke, wait=0))


def test_chip_view_waits_the_decision_latency():
    """With the default wait (the decision latency, 4 frames) the call at 11 reads event 10's rejection (made at 14)
    and the call at 13 event 13's confirmation (made at 17); events stay those up to the call."""
    run, ke = _view_run()
    v = KS.ChipView(run, ke)
    assert v.wait == 4 and not check_view(v)
    ev = [10, 13, 16]
    assert v.confirmed(ev)(11) == [] and v.rejected(ev)(11) == [10] and v.events(ev)(11) == [10]
    assert v.decided(13, 12) is None and v.decided(13, 13) == (9 * 256, True)


def test_mutant_views_fail():
    """The study's feed before 2026-12-08 (every event, the decisions as at the end of the run) fails, and so does
    each look-ahead on its own."""
    run, ke = _view_run()

    class EndDecisions(KS.ChipView):
        def made(self, frame):
            return len(self.dec)

    class WholeList(KS.ChipView):
        @staticmethod
        def events(frames):
            return lambda frame: sorted(frames)

    class Before(KS.ChipView):   # an event of the call's own frame left out (the trace's order: onFrame first)
        @staticmethod
        def events(frames):
            return lambda frame: [e for e in sorted(frames) if e < frame]
    for cls in (EndDecisions, WholeList, Before):
        assert not check_view(cls(run, ke, wait=0)), cls.__name__


@needs
def test_stream_all_reproduces_the_chip_and_the_truth_predicts(tmp_path):
    """On A1: driven by the chip's own events the what-if gives the chip's own 1x T3 (its dumps) window by window;
    driven by the truth, the 1x predicts the next cycle's kicks (T3 at least 0.95). A1, not A12h: on A12h the chip's
    own cycles (its period, moved by the bass notes) limit even perfect evidence, so the truth's T3 there measures the
    timing, not this what-if."""
    r = KS.synthetic_row("A1", EXE, 60.0, tmp_path)
    assert r["reproduces_chip"], r
    assert r["T3"]["human"]["1x_h1"] >= 0.95, r["T3"]["human"]


def test_parity_scores_both_sides_on_the_same_predictors():
    """CS.t3_table scores a window only where every predictor it is given is finite. Until 2026-12-08 the replay's side
    of the parity check was stream_t3's table (1x, bar, chosen) and the chip's chip_t3's (1x, chosen): a window where the
    bar form predicts nothing and no kick falls was nan on one side and 0 on the other with every prediction equal
    (amapiano, reggaeton). Both sides now take PARITY_PREDICTORS, and the wraps are compared too."""
    assert "PARITY_PREDICTORS" in inspect.getsource(KS.chip_t3)
    assert "PARITY_PREDICTORS" in inspect.getsource(KS.replay_1x)
    src = inspect.getsource(KS.parity)
    assert "replay_1x(" in src and 'wc["equal"]' in src and "stream_t3" not in src


@needs
def test_l3_the_replay_reproduces_the_chip_and_the_whole_list_does_not(tmp_path):
    """L3 (plan 9, "The kick-stream replay made causal", 2026-12-08): on A12h and A12p (bass notes under the kicks
    pull the tracker's phase, so corrections cut cycles short) stream "all", replayed through the gate with the events
    as the chip has them at each cycle call, gives the chip's own 1x window by window. The feed before 2026-12-08, every
    event of the run at every call, handed a cut-short cycle the events after its report. Since a cut cycle learns only
    the bins before the next start (plan 4.7, 2026-12-08), which is at or before its report, those events fall outside
    every window and the whole-list feed reproduces the chip too. The must-fail mutant is the defect itself: the
    whole-list feed with a cut cycle learning its whole window (repetition.HEARD_ONLY False)."""
    import repetition as REP
    import rhythm_xref as X
    rows = {n: KS.synthetic_row(n, EXE, 60.0, tmp_path / n) for n in ("A12h", "A12p")}
    for n, r in rows.items():
        print(f"\n{n}: parity {r['parity']}; cycles holding an event after their report {r['lookahead_cycles']}")
        assert r["reproduces_chip"] and r["parity"]["causal"] and r["parity"]["wraps"]["equal"], (n, r["parity"])
        assert r["parity"]["lookahead"], (n, r["parity"])
    assert any(r["lookahead_cycles"] for r in rows.values())
    with X._patch(REP, "HEARD_ONLY", False):
        mutant = {n: KS.synthetic_row(n, EXE, 60.0, tmp_path / f"{n}_whole") for n in ("A12h", "A12p")}
    assert not all(r["parity"]["lookahead"] for r in mutant.values()), {n: r["parity"] for n, r in mutant.items()}


# --- the label-free choice (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md section 3) ---------------------------------------


def test_flags_and_weights_read_no_labels():
    assert list(inspect.signature(KS.flags).parameters) == ["events", "dec"]
    assert list(inspect.signature(KS.p_weights).parameters) == ["events", "dec"]
    conf, unc = KS.flags([10, 20, 30, 40], {10: (0, False), 20: (3000, True)})
    assert conf == [20, 30, 40] and unc == [10]
    w = KS.p_weights([10, 20, 30], {10: (0, False), 20: (1542, True)})   # P at beta (1542, 2026-12-07): 1/2
    assert w == {10: (False, 0), 20: (True, 128), 30: (True, 256)}


def test_logistic_fit_recovers_known_parameters():
    """y ~ Bernoulli(sigma(a + b x)) with a = -2, b = 0.4 on 40,000 points: the MLE within 0.1 of each (its standard
    errors are about 0.03 and 0.005 here)."""
    import kick_choice_whatif as W
    rng = np.random.default_rng(0)
    x = rng.uniform(-5, 25, 40000)
    y = rng.random(40000) < W.sigmoid(-2 + 0.4 * x)
    a, b = W.fit_logistic(x, y)
    assert abs(a + 2) < 0.1 and abs(b - 0.4) < 0.02


def check_loto(fits_fn) -> bool:
    """Each track's fit doesn't depend on its own events: changing track t's labels leaves t's fit unchanged and moves
    another's."""
    rng = np.random.default_rng(1)
    data = {}
    for t in "abcd":
        x = rng.uniform(0, 20, 500)
        data[t] = (x, rng.random(500) < 1 / (1 + np.exp(-(x - 8) / 3)))
    f1 = fits_fn(data)
    data2 = dict(data)
    data2["a"] = (data["a"][0], ~data["a"][1])
    f2 = fits_fn(data2)
    return f1["a"] == f2["a"] and f1["b"] != f2["b"]


def test_logistic_is_fitted_leave_one_track_out():
    import kick_choice_whatif as W
    assert check_loto(W.loto_fits)


def test_mutant_logistic_fitted_on_all_tracks_fails():
    import kick_choice_whatif as W

    def all_tracks(per):
        ab = W.fit_logistic(np.concatenate([v[0] for v in per.values()]),
                            np.concatenate([v[1] for v in per.values()]).astype(float))
        return {t: ab for t in per}
    assert not check_loto(all_tracks)


def _row(name, t3, k=20, b=20, choice=None):
    return {"track": name, "T3": t3, "events": {"K": k, "B": b}, "choice": choice or {}}


def test_oracle_share_and_baselines_known_answers():
    rows = [_row("x", {"all": {"chosen_h1": 0.4, "1x_h1": 0.4}, "confirmed": {"chosen_h1": 0.6, "1x_h1": 0.3},
                       "slot": {"chosen_h1": 0.5}}),
            _row("y", {"all": {"chosen_h1": 0.6, "1x_h1": 0.5}, "confirmed": {"chosen_h1": 0.4, "1x_h1": 0.5},
                       "slot": {"chosen_h1": 0.6}})]
    assert KS.oracle_means(rows, "chosen") == (0.5, 0.6)
    b = KS.baselines(rows)
    assert not b["chosen"]["reproduced"] and b["chosen"]["used"] == (0.5, 0.6)
    assert KS.oracle_share(rows, "slot", "chosen", (0.5, 0.6)) == 0.5          # (0.55 - 0.5) / (0.6 - 0.5)
    assert KS.bar_check(rows, "chosen", 1, stream="slot")["met"]
    assert KS.bar_check(rows, "chosen", 1, stream="confirmed")["down_more_than_bar"] == {"y": -0.2}


def test_bias_check_known_answers():
    c_same = {"1x": {"J_flags": [0.1, 0.5], "J_human": [0.2, 0.4]}}
    c_diff = {"1x": {"J_flags": [0.1, 0.5], "J_human": [0.4, 0.2]}}
    rows = [_row("same", {}, choice=c_same), _row("diff", {}, choice=c_diff), _row("few", {}, k=3, choice=c_diff)]
    b = KS.bias_check(rows, "1x")
    assert b["judged"] == 2 and b["differ"] == ["diff"] and not b["trustworthy"]
    assert not b["per_track"]["few"]["both_classes"] and not b["per_track"]["few"]["same_order"]
    assert KS.bias_check(rows[:1], "1x")["trustworthy"]


@needs
def test_choice_whatif_on_a1(tmp_path):
    """On A1: the lockstep's streams all and confirmed equal the study's streams 1 and 2 window by window; a weighted
    memory with every weight 1 equals stream 1 window by window; candidate 1's predictions are causal."""
    import cycle_choice_xref as CX
    import kick_choice_whatif as W
    import slot_confirmation as SL
    r = KS.synthetic_row("A1", EXE, 60.0, tmp_path)
    assert r["lockstep_matches"], r["choice"]
    run, events = r["_run"], r["_events"]
    lock = W.Lockstep({"all": CX.Replay(), "w1": SL.WeightedReplay({e: (False, 256) for e in events}, "given")},
                      {"all": events, "w1": events})
    import synth as S
    W.drive(run, lock, S.scenario("A1")[1].beat_s * FPS)
    for wa, wb in zip(lock.wraps["all"], lock.wraps["w1"]):
        assert (wa is None) == (wb is None)
        if wa is not None:
            assert all(np.array_equal(wa.preds[p][h], wb.preds[p][h]) for p in ("1x", "chosen") for h in (1, 2, 4))
