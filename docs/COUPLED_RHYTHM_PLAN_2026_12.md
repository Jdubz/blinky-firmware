# Coupled rhythm estimators: the plan (2026-12-02, revised 2026-12-03, 2026-12-04 and 2026-12-05; status 2026-12-24)

**Owner direction (2026-12-02):** we over-estimate how reliable tempo, phase and pattern detection are. These estimators should assist and correct each other; none is independent. The chip should track reliability and repetition itself, something like `repS`: the more times a pattern has repeated recently, the more likely it is to happen again. New signals live beside the proven mechanisms, reported only, until they are shown to be reliable. Only then may they influence the pattern bias or anything else, and the owner decides each such step.

**Owner direction (2026-12-03):** update the plan from the phase 0 and 1 measurements. Every feature comes with a full test plan, so that we know the implementation is right.

**Owner direction (2026-12-03, later): the goal is pattern tracking, not tempo tracking, and the LEDs wait.** "We dont actually care what the tempo is if we can accurately identify, track, and predict musical patterns." So:
- **The headline measure is pattern prediction:** the next cycle's kicks and snares against the human reviews (T3, with T3s for snares, §6). Tempo correctness (T1) is a diagnostic of why a prediction failed, never a goal: a period that folds and predicts the pattern is right whatever its multiple.
- **LED-facing work is parked:** 4a (the beat gate on Q) stays built and off, and no more LED or camera work until the owner brings it back. Trust signals are judged by whether they predict pattern-prediction failures, for the tracker's own use.
- **Next steps are ranked by what they add to pattern prediction** (§7, "Next, pattern first").

**Owner direction (2026-12-04): "Record the research findings and update the plan accordingly."** The research is `PATTERN_RECOGNITION_RESEARCH_2026_12.md`; the owner's answers are its §7. In brief:
1. **No new model training for now.** Programmatic detection first, then see where NN assistance helps most. The S3 rhythm network and the offline teachers are deferred, not planned (§4.23).
2. **Phrase and section prediction:** useful, low priority, and it follows answer 3 (§4.21).
3. **Section truth first:** section markers in the drum reviewer (blinky_time's labels-service), then automatic seed markers from the kick and snare labels and harmonic changes, then the owner corrects them on the 18 test tracks (§4.20).
4. **The hi-hat grid:** test whether it helps the full system as a signal, reported only; hats stay non-targets (§4.16).

And: "be very careful about building carefully and testing thoroughly to guarantee the implementation is correct before measuring." Every new item in §4.13–4.23 has its test layers (R9, §3). On the nRF52840, as many features as possible go on both chips, and the nRF is trimmed by measured impact (§8).

**Inputs:**
- `RHYTHM_ESTIMATOR_MAP_2026_12.md`: every estimator, edge and confidence today.
- `COUPLED_RHYTHM_LITERATURE_2026_12.md`: the verified literature.
- `COUPLED_RHYTHM_RESEARCH_2026_12.md`: the summary.
- `ONSET_VERIFIER_DESIGN_2026_12.md`: the verifier, a shadow signal that joins this scheme.
- `PATTERN_RECOGNITION_RESEARCH_2026_12.md` and `PATTERN_RECOGNITION_LITERATURE_2026_12.md`: signals beyond kicks, snares and bass energy, ranked, with the measurements that decide them (§4.13–4.23).

**What done looks like:**
- At every moment the chip carries a measured answer to "how much should tempo, phase and pattern be trusted right now?".
- It also tracks how predictable the kick pattern has been in this section.
- Each coupling between estimators is one-way, bounded and justified by a measurement on the owner's reviews.
- It predicts the next cycle's kicks and snares well on most of the reviewed tracks, not only the steady four-on-the-floor ones (today 4 of 15 above T3 0.6, §9).

Phases 0–3 change no device behaviour. Phase 4 changes it one owner-approved step at a time.

### Where it stands (2026-12-24): the roadmap

The summary of the whole plan as it is now. §7 keeps the history of each item and §9 the measurements; this section is the one to read first.

**The goal** (owner, 2026-12-08 and 2026-12-21): lock in with the music's repetition, so the LEDs can build visual scenes on it. The measure is the pattern lock score (§4.26): the human kicks and snares are the timing anchors, chance-corrected on the bar null. Unlabelled repeats count as neither hits nor misses (§9 2026-12-21/22). Onset type is not the goal: a hat posing as a snare is fine if the lock rises. Tempo is a diagnostic. The LEDs don't read any of this until the rhythm work is done (owner, 2026-12-15).

**Owner direction (2026-12-24): finish building and testing every feature, then decide what to retire.** "each feature doesnt stand on it's own, they are intended to combine so that the whole is greater than the sum of it's parts." So no feature is removed on a standalone screen. Each one is judged by what the whole system loses without it (part C below).

**On the chips today.** Device behaviour has changed since phase 3 only through bug fixes and the tempo/phase corrections:
- 4g (the accent fold at the fractional period);
- the picker's δ from the ODF's recent peaks (#473);
- the lag-20 seed of pass 1's peak detector (#531);
- #537: bar candidates at their own ACF peak, one estimator for every candidate's strength, and the accent's continuity prior. On the chips, K_gate +0.039 (nRF52840) and +0.037 (ESP32-S3) against staging, on the bar null.

Everything else is reported only:
- S1 (period supervisor and lock), S2 (agreement), S3 (kick section memory with the kick gate), S4 (novelty: a partial reset of S3), fold peakiness and Q (trust);
- stage D, the snare score, whose hit weight `pHit` K_soft folds by;
- the pattern lock signal, eight values of `plvariant`. K_gate is the default (#520): K_soft while the tracker's period flaps, else K_snare. K_mem (§5.3) combines the memories by their certainty. K_q (§5.3b) reads K_soft while the trust Q is below 0.5.

**What the work through 2026-12-24 found.**
- **The period is the main loss**, and most of it changes family. 75% of the tracker's period switches on the 18 reviews are cross-family, mostly syncopation relations (3:2, 5:4, 8:5). The human kicks and snares on true 4-beat cycles score +0.179 over the tracker's cycles.
- **Flapping between levels of one family is not a loss.**
  - Restricting the decision to the beat drops K_gate −0.053, because the bar is the evidence that picks the family on broken beats.
  - Making the lock's cycle level-invariant is neutral (+0.002). It cuts within-family switches from 4.9 to 0.4 a minute, which matters for what the LEDs would see, not for PL.
  - Both are in §9, "The √m level rule and the decision between levels". No reference decides between nested levels in one argmax.
- **Weighting events is what carries the lock.** K_soft folds every candidate onset weighted by `pHit`, a logistic on band attack levels and prominence, fitted to any labelled kick or snare: a class-free importance weight. Without the weight the same fold scores 0.199 against 0.315.
  - Learning each sound group's weight on the chip from its own record (K_sig) scored 0.087. The fold already weights repetition: a sound at the same bar position accumulates.
  - On clean audio K_soft leads K_gate by +0.049 [+0.005, +0.106]. Through the chips' mics they tie.
- **Phase continuity matters:** with #537 the fold rose +0.04 on both chips; the accent's prior alone was +0.021 of it on the host.
- **Most standalone tuning is exhausted.** Every period-decision screen since 2026-12-21 landed within ±0.02. Per-track differences under about 0.05 from one run are noise; 18-track means decide.

**What the standalone screens can't show.** §5 designed these signals as one coupled system. The features were to feed each other through the couplings of phase 4 (§5.2), but only the internal loops run (S3 re-opening S1, S4 resetting S3). The pattern lock signal came after §5, and nothing feeds it from S1, S3, Q or the slot cache. The one combination tried, the evidence vote (§4.29), combined predictors' outputs, not these signals. So the combination itself is the untested part.

**The build-out (owner, 2026-12-24).** Every item keeps the plan's rules:
- reported only, behind a switch;
- test layers and mutants before any number;
- rules set before the run;
- host screen, then both chips.

*A. Features still to build or port:*

| Feature | State | Work |
|---|---|---|
| S5 phase synchrony (§4.8) | **Built 2026-12-24** (C++ in RhythmSignals, reported; §4.8); L5 done: weak alone, nearly independent of Q | Part C's combination |
| The onset verifier (4e; `ONSET_VERIFIER_DESIGN_2026_12.md`) | **Built 2026-12-24** on `SnareScore::pHit` (`RhythmSignals::onPick`, stream `vp`; reported). L5: held out by track, drum F 0.639 → 0.769 (+0.130 [+0.084, +0.179], 16/2), AUROC 0.877 against strength's 0.719 | 4e its vote, in part C |
| The hi-hat grid as period evidence (§4.16) | **Built 2026-12-24** (`Tatum.h` in RhythmSignals, stream `tt`, `tok`, `agt`; reported); matched the Python reference exactly, which is deleted; R6 raised to 5 KB for it. L5 done: `tatumOk` leans right where τ is present (6/1 of 12), but τ is present on about a quarter of windows; `agree_t` ≈ `agree` | L6 on the PR; H2 as a coupling in part B, part C's combination |
| Pumping as kick evidence (§4.19) | **Built 2026-12-25** (`Pumping.h` in RhythmSignals, stream `dk`, `pmp`; reported); matched the Python it replaced exactly (L3), which is deleted; `rsBytes` 5016 | L6 on the PR; its vote as kick evidence in part B, part C's combination |
| Swing-aware slots (§4.22) | Not built | No reviewed track swings over 25 ms, so nothing can test it yet |
| Minor-hit flags, section markers, then phrase position, bar vote, breakdown and drop events (§4.20, §4.21) | Waiting on the owner's review time | After the markers |

*B. The couplings, rewired to the pattern lock signal:*

| Step | Coupling | Its target |
|---|---|---|
| §5.3 | The three memories combined by their certainty (IDyOM's w = H^(−b)): S3 (this section), the slot cache (earlier sections), the templates (long-term), beside the lock's folds. **Built, reported only** (`K_mem`, `plvariant` 6; §5.3, "as designed"). First host screen: primary +0.043, CI [−0.019, +0.101], not met. S3 over-weighted after the tracker re-references its cycle (open: S3's alignment); b = 0 is +0.068 [+0.020, +0.117] | PL, and PL after breaks |
| Q → lock | Q and `repPred` choose or weight the lock's predictors, in place of K_gate's switch-rate proxy. **Built, reported only** (§5.3b: K_soft while Q < 0.5, else K_snare, as `K_q`, `plvariant` 7). Host screen 2026-12-25: primary +0.035, CI [+0.003, +0.076], 11 won and 5 lost, sign-flip p 0.061: the bar met, so a chip job against K_gate decides. Most of the gain is K_q reading K_soft (82% of cycles against K_gate's 52%) on steady techno and trance; trance-party −0.05 | PL |
| 4c | S1's lock as the cycle the fold and the lock signal read. **Designed 2026-12-25** (§5.3c: in one pass, under K_q; S1 keeps reading the unfiltered decision); building | PL, switches a minute |
| 4b | The slot cache seeds memory after a break (in C++; the retired Python what-if's "add" variant first) | PL15, τ |
| 4d | The picker's pattern bias scaled by Q, shaped by S3's `p_b` | Drum precision without recall loss |
| 4f | Phase correction weighted by S5, with a bounded gain and its stability test (loop L7) | T2, PL |
| 4e | The verifier as a vote | Its design doc's gates |

4a (Q gating LED effects) stays parked with the LEDs.

*C. Judge the whole, then decide:*
- The full coupled system against today: host, then both chips.
- Then leave-one-out from the full system, every feature and coupling (§4.28's contribution study generalised to signals). What the whole loses without an item is its value.
- Retirement is decided on that evidence, item by item, by the owner.

**The order.**
1. This roadmap.
2. Part A's ports: S5, the verifier, the hi-hat grid, the pumping score. The couplings need them.
3. Part B one coupling at a time: §5.3's memory combination and Q → lock first, since they carry the owner's "repetition weighs more".
4. Part C.

The owner's label work (minor flags, section markers) runs in parallel when there is time.

**Open with the owner.**

| Item | State |
|---|---|
| The deciding pattern-lock run (§4.26) | Waits on the minor-hit flags |
| Section truth (§7 item 11), then phrase, bar vote and drops (item 12) | Waits on the section-marker corrections |
| Trap under the kick gate (§10 item 7) | The owner's, for later |
| Repeating off-beats that aren't anchors (afrobeat; §7 7c) | The north star's question for the owner |
| LED beat pulses after #537 (the beat counter ticks per cycle; on trap the bursts move between beats and bars) | Unmeasured; LEDs parked |
| Phase 4 (the LEDs reading the signal) | Not proposed until the rhythm work is done |

### What changed in this revision (from §9's phase 0 and 1 results)

| Finding | Change |
|---|---|
| With the period right **and** the phase stable (T2 > 0.2), the tracker predicts the next cycle's kicks at F 0.74, near what the labels allow. With the period right but the phase unstable, 0.41. With the period wrong, 0.26. **Phase is the largest single loss**, and the plan left phase alone. (T2 measures phase stability, not alignment; a constant offset is D3's question.) | New **S5 phase synchrony** signal; new diagnostic **D3** for the constant 16–56 ms offset; phase becomes a phase 4 candidate. |
| On 6 tracks the period flips between right and wrong within windows; on dubstep (55% of windows) and dnb-energetic (40%) it is wrong and stable. | S1 is tested on the two cases separately. On stably wrong tracks a supervisor would hold the error, so the S2 kick-period vote must be able to re-open the lock. |
| The labelled music predicts best with **no forgetting** on every track, as IDyOM's per-piece short-term model does. | S3 becomes **section memory**: counts build up (T_half ≥ 32 s, with a count ceiling) and reset on events (lock change, long silence, novelty), not by fast decay. |
| The pattern bias is active where the pattern is wrong on dnb-liquid (92% of the time active; 68% of those windows wrong), reggaeton and amapiano. Vogl 2017: beat-informed drum gains vanish when the beat estimate is poor. | New diagnostic **D2**: bias on vs off per reviewed track, split by whether the pattern was right. |
| Meier 2024 found the onset activation, not the PLP stage, to be the bottleneck. We don't know whether ours is the bass-flux input or the decisions. | New diagnostic **D1**: run the tracker on the human kicks as its rhythm input. |
| Existing signals separate easy tracks from hard ones, not right moments from wrong ones within a track. Only fold peakiness (Grosche's analogue) works within tracks. | Every signal is judged mainly on per-track signs. Fold peakiness is exported. |
| Novelty fired twice in 11 labelled tracks: there is no truth to tune it against. | S4 drops to lowest priority; it stays reported only. |
| Snares repeat as much as kicks; the literature's priors helped snares most. | Kicks stay the on-chip evidence (they are detectable). Snares are an open question for the owner (§10). |

---

## 1. Ground rules

| # | Rule | Source |
|---|---|---|
| R1 | Every new signal ships **reported only**: stream and harness fields, no edge into picking, period, phase, the bias or the LEDs. Influence is a separate change the owner approves. | Owner, 2026-12-02 |
| R2 | **Truth is only the complete human reviews** (`blinky-corpus edm/drums_human/`, `complete: true`; 15 tracks on 2026-12-03, and the studies take whatever is complete at run time). **Kicks are the primary target. Snares are measured separately. Hats are never a target.** | Owner, 2026-12-02 |
| R3 | **No estimator updates from evidence its own output shaped.** Picked onsets (which the pattern bias shapes) never feed the pattern, repetition counts, tempo, phase signals or agreement. Those use an **un-biased kick-band event stream** (§4.4). | Literature §6 |
| R4 | **Confidence never reaches certainty.** Counts are capped, the synchrony is capped at 0.95, and a similarity drop or event triggers a reset. | Large & Jones; IDyOM escape; Krebs 2015 |
| R5 | **Time constants are in seconds; pattern positions are slots of whatever period is locked.** Periods related by ×2 or ×4 count as agreeing; stability of the held multiple is what matters. | Owner, 2026-11-30 |
| R6 | **Budgets:** total rhythm state (`rsBytes`: `RhythmSignals` plus any new rhythm structures) **under 5 KB on the nRF52840** (raised from 4 KB for the hi-hat grid's exact port, owner 2026-12-24: ask before going past it; the CPU-timing records, `rsProfBytes`, are measurement and don't count: owner, 2026-12-07), about 56 LEDs at 71 B each of the ~420 ceiling, which keeps more than 120 LEDs spare on the largest fleet nRF device (240 LEDs; the hats and cart strips are 70–104); **CPU: the spectral frame's mean time end to end (`frameUs`) within 75% of its 16 ms period (12 ms) in every 5 s window, the load governor's raise line** (owner, 2026-12-10; was "well under 0.2 ms per frame" of the rhythm code's own time, §8), `frames_late` 0 and no overruns; nothing new in the render path; the same code on both chips. The 32×32 display (1024 LEDs) needs RAM work regardless (HARDWARE.md). Was "under 1 KB new RAM" until the owner raised it on 2026-12-04, when `RhythmSignals` already held 1480 B. | HARDWARE.md; LED 60 fps rule; owner, 2026-12-04, 2026-12-10 |
| R7 | **A confidence is judged only by whether it predicts correctness on the reviews**, mainly within tracks. Never by `repS`, never by agreement with another of our signals. | Phase 1; Holzapfel asymmetry |
| R8 | **One influence change at a time**, each behind a setting, each with its own before/after on the reviews. | CLAUDE.md root-cause rule |
| R9 | **No feature is "done" until every test layer in §3 that applies to it passes.** A measurement made with an untested tool is not a result. | Owner, 2026-12-03; 2026-11-04 ("our first measurements are always wrong") |

## 2. The systems, today and planned

| System | Today (map ref) | Problem | Plan |
|---|---|---|---|
| **Onset picker + pattern bias** | SuperFlux → Böck picker; δ × (1 + 0.3·conf·(1 − pattern)) above conf 0.3 (B4, B5) | Gated by `plpConfidence_`; active where the pattern is wrong on 3 tracks | D2 measures it per track. Phase 4: gate or scale by measured trust |
| **ACF tempo + period decision** | Best period applied every 100 ms (B6–B8) | Applied blindly; flips on 6 tracks; stably wrong on 2 | The memoryless general estimate under **S1**, re-opened by **S2** |
| **Phase / accent** | Fold-derived target, gain 0.3 or a snap (B8, B10) | **The largest loss** (T3 0.41 with the period right but the phase unstable); a constant 16–56 ms offset (alignment) | **S5** measures it; **D3** explains the offset; phase 4 candidate |
| **PLP pattern fold** | Bass-flux fold, ≤ 12 epochs (B9) | Fine when period and phase are right (T3 0.74) | Unchanged; fold peakiness exported (§4.10) |
| **Slot cache** | 4 × 16-bin patterns (B11) | Recall raises confidence from stored evidence; the BPM reset can't fire on a decrease | Section memory between sections: seeds S3, never raises confidence (4b) |
| **Fixed templates** | 8 templates seeded into slots | Permanent writes | The weakest long-term prior (§5.3) |
| **Confidences** | `periodicityStrength_`, `plpConfidence_`, `plpMeanReliability_`, `plpNNAgreement_` (`beatStability_` retired 2026-12-03) | Measured (§9, 15 reviews): fold peakiness, `repPred` and `plpMeanReliability_` earn T3 votes, S2 `agree` a T1 vote; `plpNNAgreement_` carries nothing but feeds `plpConfidence_` | `plpNNAgreement_` goes with 4a/4d, since removing it changes the bias gate |
| **LED gates** | `rhythmStrength` = ACF height × onset recency | Tells tracks apart, not moments (within-track T3 signs 4/5) | Phase 4a: gate on **Q** |
| **Onset verifier** | **Built 2026-12-24**, reported (stream `vp`) | — | On `SnareScore::pHit` (owner, 2026-12-24); 4e its vote |

## 3. How every feature is tested

The owner asked for test plans that guarantee the implementation is right. **Everything is C++, in the code the chips run (owner, 2026-12-25; CLAUDE.md, "C++ Only for Audio Logic and Studies"): the feature, its variants, its tests and its study. There is no Python reference, mirror, what-if or study, and so no parity layer.** "Right" has two parts, each with its own tests:

1. **The code does what the design says.** C++ tests on inputs whose answers are known by construction, and must-fail mutants that prove the tests can fail.
2. **The measurement is valid.** The C++ scorer gives known answers on known cases before its numbers on real tracks are believed. It is being built: the drum and onset scores are ported (blinky-corpus `cpp/blinky_scoring/`), the pattern lock score is in progress, and until each lands the CI gates that still use the Python scorer are listed in `tests/tracker/PYTHON_GATES.txt`.

### 3.1 Test layers

Each feature in §4 says which layers apply and what each must show. (Feature sections written before 2026-12-25 name Python references, L3 parity runs and Python studies; those files are deleted, and the record of what they found stays.)

| Layer | What | Where it runs | Passes when |
|---|---|---|---|
| **L0 scorer validation** | The C++ scorer on synthetic truth: a perfect tracker, a phase-shifted one, a wrong-period one, a random one, each with its expected score | C++ unit tests, PR validation | Every case gives its expected value within a stated tolerance |
| **L1 unit, known answer** | The feature's C++ (`tests/unit/`) on synthetic sequences built to have one right answer, including the failure cases the design names, at -O1 and -Ofast under UBSan | PR validation | All pass, **and** every must-fail mutant (`<NAME>_MUTANT`, one build each) fails at least one (§3.3) |
| **L2 audio scenarios** | The full host harness on synthesized audio (§3.2) with known tempo, pattern and events | Harness checks, PR validation (the Python ones written before the rule are on `tests/tracker/PYTHON_GATES.txt` until rewritten in C++) | The feature's stated expectation per scenario |
| **L4 no influence** | With the feature compiled in, every pre-existing harness output on the scenarios and the corpus is byte-identical to the build without it | CI job | `cmp` equal on every track |
| **L5 measurement** | The feature's signal against the targets on the reviews, with the §6 bar: a C++ study program linking the same code and the C++ scorer | The build host | Reported. Earns a vote only by clearing the bar |
| **L6 on device** | Fields present and in range on both test chips; RAM and per-stage cost; `frames_late` 0 | Hardware gate | Ranges hold, cost within budget, no late frames |
| **L7 influence A/B** (phase 4 only) | Setting off vs on, on the reviews and the corpus gate | A C++ study + PR validation | The step's target improves and no gate regresses |

### 3.2 Shared fixture: synthetic audio (`tests/tracker/synth.py`, a Python gate until rewritten in C++)

One generator for every L2 test. It writes 16 kHz PCM for the harness and a truth file (event times per class, the beat grid, the section boundaries).

- **Sounds:**
  - kick: a decaying 50–60 Hz sine with a click;
  - snare: a band-passed noise burst with a body tone (1–5 kHz wire noise, 180 and 330 Hz shell modes: `snare_bp`, the kit's; since 2026-12-04 in A1–A13 too, replacing a differenced-noise burst);
  - hat: high-passed noise, short.
  - Levels are set to the corpus's device level (−50 dB).
- **Patterns** (16 steps per bar):
  - four-on-the-floor;
  - breakbeat (kicks on 1 and the "and" of 2, snares on 2 and 4);
  - half-time (snare on 3);
  - a 2-bar pattern;
  - a one-bar fill every 8 bars;
  - sparse breakbeat kicks alone (1, the "and" of 2, the "and" of 3);
  - a moving bass line under four-on-the-floor kicks.
- **Scenarios:**

  | id | Scenario | Exercises |
  |---|---|---|
  | A1 | Steady 128 BPM, four-on-the-floor, hats on 8ths | Everything: the baseline that must be right |
  | A2 | A1 with a tempo step to 132 BPM at 30 s | Period tracking, S1 ratio-1 tracking, S3 reset |
  | A3 | A1 with an 8-bar (15 s) breakdown (no drums) at 30 s, then the same pattern | Freeze, recall, S1 must not re-open |
  | A4 | A1, then breakbeat at the same tempo from 30 s | Section change: S3 reset, S4 |
  | A5 | Breakbeat at 174 BPM with a fill every 8 bars | Fills must not reset S3 or fire S4 |
  | A6 | Half-time feel at 140 BPM (kick 1, snare 3) | A period multiple that should be held |
  | A7 | Kicks displaced +40 ms from the grid for 16 bars | S5 must report the offset; T2 can't (it is blind to a constant offset, §4.0), at most dipping where the displacement starts and ends |
  | A8 | Hats only, no kicks | The kick-event detector must stay silent |
  | A9 | Room noise only (pink noise at −50 dB) | All signals at their floor; no locks claimed |
  | A10 | A1 with kicks randomly dropped at 20% | Robustness of S3, S5 and the kick-period vote |
  | A11 | A 2-bar pattern at 124 BPM: bar 2 moves a kick (step 10 → 3) and adds a snare pickup | S3 on a bar-cycle vs a 2-bar pattern; T3 when one bar doesn't predict the next |
  | A12 | A1 plus a moving bass line: notes on steps 0, 3, 6, 10, 13 of each bar, one pitch per bar (55, 65.4, 73.4, 49 Hz) | The main real failure of the kick events: bass notes in the kick band (reggaeton, amapiano, dnb-liquid). The picker finds the kicks but fires on the notes too (precision under 0.9) |
  | A13 | Sparse breakbeat kicks alone (steps 0, 6, 10) at 172 BPM | A stably wrong period: the kick train's autocorrelation peaks at 1.5× or 2.5× the beat, not at it (D1). Until 2026-12-07 the decision sat off the beat's family and S1 held it. With the exact ACF peak lag (§11) the syncopation-derived bar from the 1.5-beat peak (33 frames, not the rounded vertex's 32) is 88 frames against the true 87.2 (ACF 0.88) and wins: the decision and the lock are in the beat's family on every decision after 15 s, with no switch (`test_synth_scenarios_harness.py`, `test_rhythm_signals_l2.py`) |

  A3's breakdown is 8 bars (15 s), not the 16 s first written: the drums return on the grid, as in real music. A 16 s gap would put them 62 ms off the old grid and test phase re-acquisition, not memory. A1–A10 keep their audio and truth; only A4–A6, which have snares, changed with the band-passed snare.

- **Tests of the generator itself** (`test_synth.py`):
  - The same seed gives byte-identical output (A1–A13).
  - The truth matches the rendered audio, for kicks, snares and hats. Each class is rendered alone (`solo`, with the full scenario's truth), and its onsets must fall within 2 ms of the listed times. A truth shifted by 5 ms fails. A12's bass notes ramp in under the previous note's tail, so they are found by matched filtering, within 1 ms.
  - The snare has under 1% of its energy above 6 kHz; the old one had over 20%.
  - A11 repeats every 2 bars and not every bar.
  - A12's pitch moves bar to bar.
  - A13's kick autocorrelation in the tracker's lag range peaks outside the beat's family.

### 3.3 Mutation checks: proving the tests can fail

A test suite that passes on a broken implementation proves nothing. For each feature, at least one named wrong variant must fail at least one test. These variants are kept in the test file as parametrized "must fail" cases. Examples already met in this work:
- S3 freezing per cycle instead of per 2 s of silence (it pushes half-filled bins toward p = 1);
- a candidate-merge that chains (`adtof_adapt`).

## 4. Features, each with its test plan

### 4.0 The scorer (`confidence_study.py`, phase 1's tool): validate before trusting

Phase 1's numbers came from a scorer that had no tests yet. The tests below landed on 2026-12-04, and §9 was re-measured with them.

**Design:** unchanged (§6). The metric functions get factored so they can be called on synthetic data:
- T1–T4 per window;
- AUROC, Spearman and the low-quartile ratio;
- the T3 offset search (since 2026-12-05 a cross-check only: T3 is scored at the known lag, §6).

**Test plan:**
- **L0, the scorer on synthetic tracker output** (a CSV and pattern dump written by the test, no harness):
  - a perfect tracker (period = beat, phase at the true kicks, pattern peaks at the kick slots): T1 = 1, T3 = 1, and T2 = 1 minus the random-time null. With about 8 kicks in a 4 s window that null is about 0.4, so **T2's ceiling is about 0.6, not 1**: the best phase 1 tracks (0.51–0.54) are near it. The test computes the null's expected value and checks T2 against it;
  - the same with the phase shifted by a constant half beat: **T2 unchanged** (it measures how concentrated the kicks are in phase, so it is blind to a constant offset), while T3 drops to about 0. This documents that T2 is phase *stability*; T3's offset search hid constant *alignment* errors until D3 explained them and T3 moved to the known lag (2026-12-05);
  - a phase that drifts through a full cycle in each window: T2 at or below 0 (the lock is about 0, minus the null's ≈ 0.4: about −0.46 measured; the test asserts a mean under 0.15);
  - the same with a constant 40 ms shift: T3 stays 1, since 40 ms is inside the ±50 ms match, and the offset search (the cross-check) reports 40 ± 4 ms and flags it. An 80 ms or −60 ms shift gives T3 = 0 (until 2026-12-05 the search absorbed all three);
  - a wrong period (×1.5): T1 = 0, and T3 low;
  - a random phase over 20 seeds: the mean over the seeds within ±0.03 of 0, and the spread equal to the null's, which the test computes independently. Per window, the standard deviation is within 20% of the null's and the 5th, 50th and 95th percentiles within 0.05. Across seeds the standard deviation is 0.01–0.05. Windows overlap, so a single seed's mean varies by about 0.03–0.04, and "each seed within ±0.05" is not a valid bar;
  - T4 matches the detections once over the track and counts each pair in its human hit's window, as T3 does. A pair straddling a window edge is one hit (fixed 2026-12-04; per-window matching counted it as a miss plus a false hit).
- **L0, the statistics:**
  - AUROC equals the closed form on a hand case and a brute-force count over all success/failure pairs on 1000 random cases (no new dependency);
  - ties give 0.5;
  - Spearman agrees with an independent implementation written in the test (tie-averaged ranks, then Pearson; scipy isn't a dependency) on 300 random cases with ties and nans, and with a hand case. This found a bug, fixed 2026-12-04: tied values got arbitrary distinct ranks;
  - the low-quartile ratio is right on a hand case;
  - `evaluate()`: the per-track signs (a tie or a track with one class counts neither way), and the vote rule at each bar on hand-built tracks: pooled AUROC ≥ 0.7, the same sign on ≥ ⌈9/11 · n⌉ of the n judgeable tracks (`track_bar`, checked against exact fractions for n up to 59; ties count toward n, tracks with one class don't), low-quartile ratio ≥ 2, each inclusive. One case passes every bar but the pooled AUROC, which is 0.608 by hand and by brute force.
- **L0, clock alignment:** a synthetic detection lag of 30 ms, given as the known lag, is used exactly (`confidence_study.detection_lag`, then `score_track`), the search agrees with it, and rows, detections and cycles shift together. A signal step lands in its label-clock window, T4 precision is 1 and T3's offset is 0. The same test at 80 ms, beyond the match tolerance, catches a stage left on the harness clock. A wrong known lag is used and flagged, never replaced by the search.
- **L0, the known lag** (`harness_lag.py`, `test_harness_lag.py`; since 2026-12-05). The studies score the reviews at the rig's calibrated lags (onsets 23.7 ms, kick events 21.7 ms), and the search is a cross-check only (§9, "The known detection lag"). The tests:
  - the exact lag is used, and the search agrees with it;
  - techno-minimal-01's case (two peaks McNemar can't separate, the 0 ms prior taking −10 ms) takes the known lag, flagged;
  - a clear search 80 ms away never replaces the known lag;
  - no lag from the search is flagged;
  - the 20 ms disagreement threshold, the STALE summary, and the constants against their calibration medians;
  - four must-fail mutants: falling back to the search, trusting a clear search, the known lag as a tie-break prior, and no flag;
  - a source check that every study scoring the reviews takes the known lag and none searches one itself, and an AST check that every `detection_lag` call passes one.
- **Mutation** (mutated copies of the scorer's own code, `test_confidence_study.py`): cycles without the lag shift; the pattern indexed from bin 1; rows without the lag shift; detections without it; T2 without its null; the null drawn at the kicks; and in `evaluate()`, ties counted as positive, each bar made exclusive, the pooled AUROC from one track. Each fails a test.
- **Then:** re-run phase 1 and confirm §9's tables. If any number changes, §9 is corrected and the change explained.
- **T3's cycles are the tracker's own (2026-12-06, §10 item 7; `test_t3_cycles.py`).**
  - **What changed:** `tracker_cycles` reads the `--signals-trace` C calls, each with the P call just before it (the pattern held at the cycle's start). One placement, `cycle_predictions` / `place`, serves every study. `score_windows` refuses anything but TrackerCycles.
  - **L0, known answers:** a synthetic tracker with two forward corrections near half a cycle, three backward and one far forward. The dump misses exactly 2 cycles and adds 3; T3 is 1 in every window on the tracker's cycles, and on the dump's it is the per-window value derived from the misses and extras.
  - **Parsing:** a report without a P call predicts nothing; the decisions are counted.
  - **Must-fail mutants:** T3 on the dump's wraps; a start without `back`; the next report's pattern; the last pattern seen.
  - **Source check (AST):** every study that scores T3 takes the tracker's cycles and the shared placement. None reads the dump, rebuilds a start from the rows' phase, or computes `(frame − back) / FPS` itself. Five must-fail sources check the checker.
  - **L2 (A1):** every dump wrap is a report, and its start is the report's plus the row's lag behind the audio, within 1.5 ms (`test_tracker_cycles_are_on_the_audio_clock`).
  - **The tests above:** the synthetic tracker emits reports where it used to emit a dump, which gives the same starts on those phases, so the expectations are unchanged. The bin mutant now edits `place()`.
- **T3 at the known lag, the offset search a cross-check (2026-12-05, owner's decision; `test_t3_known_lag.py`).**
  - **What changed:** `t3_windows`, `t3_tight` and `t3_horizons` score at `T3_OFFSET_S` (0: the known detection lag is already applied) and take no `search_offset`. The search is `t3_offset_search`, called only by `offset_check`, which reports it beside the known value through `harness_lag.cross_check` (the detection lag's cross-check, shared): more than 20 ms away (`DISAGREE_S`), or no answer, is printed and flagged. `score_windows` returns that check where it returned the offset; D3 reads the search's offset from it (`search_s`). Every study changed with it: D4's variants, the pattern-sequence and cycle-choice tables (each predictor's search at h = 1 is now its cross-check), and the `fold` mode (its "without the search" column is T3 itself now).
  - **L0, known answers:** jittered predictions at a known 30 ms lag score identically at the known lag and at the search's offset (which agrees, under 4 ms). A planted false peak: the tracker predicts 2 of every 5 kicks exactly and puts a decoy 96.8 ms before each of the other 3, so total F has a narrow maximum where both kinds match and the search lands at −96.8 ms (T3 would read 0.6 there). Scored, T3 is the per-window value derived at the known lag (mean 0.4), and so are T3_30 and every horizon; the cross-check flags −96.8 ms and prints it; the report's summary lists it.
  - **Must-fail mutants:** the search's offset for the headline T3, for T3_30, and for the horizons (searched at h = 1 and kept, the old rule); a cross-check that reports the search as the offset used, so it never disagrees.
  - **Source check (AST):** no study passes `search_offset`, gives `t3_windows` or `t3_tight` an offset other than `T3_OFFSET_S`, or calls `t3_offset_search` outside `offset_check`. Two must-fail sources check the checker.
  - **Tests that changed expectation:** a constant shift beyond ±50 ms now costs T3 (it was absorbed); D4's today feels a 60 ms lag error (it was the must-fail companion before); the horizons at a constant 60 ms latency score 0 (they scored 1).

### 4.1 D1: input or decisions? Run the tracker on the human kicks (Meier 2024)

**Question:** is the tracker wrong because the bass flux it reads is a poor kick signal, or because its decisions (period choice, phase correction) are poor? Meier found the onset activation was the bottleneck for real-time PLP (74.7 with the real activation vs 91.9 with the true one).

**Design (harness only, `BLINKY_HOST_HARNESS`):**
- A hook replaces the value pushed into rhythm source 0, and therefore into the OSS ring that the ACF, the accent fold and the PLP fold read, with an oracle activation built from the human kicks.
- The oracle activation is a 2-frame raised pulse at each kick, placed at the frame where the real bass-flux peak for that kick lands. That frame is measured on the track itself as the median kick-to-peak delay, so the oracle carries the same latency.
- Variants:
  - O1: source 0 only;
  - O2: all three sources (sources 1 and 2 get the same oracle);
  - O3: the human kicks and snares together.
- Device builds are untouched.

**Decision rule:**
- If O2 lifts T1 and T2 near their ceilings on most tracks, the input is the bottleneck, and the work goes to kick evidence (§4.4).
- If O2 still flips or locks wrong, the decisions are the bottleneck, and the work goes to S1, S5 and phase correction.
- Mixed results are reported per track.

**Test plan:**
- **L2:**
  - with the oracle on synthetic A1 (truth from the generator), T1 = 1 and T2 within 0.05 of its ceiling. The ceiling is 1 minus the random-time null for the kicks a window holds, about 0.6 at 128 BPM (§4.0). The earlier "T2 ≥ 0.8" was above what T2 can reach;
  - with the oracle built from *shifted* kicks (+40 ms), T3's offset search finds +40 ms;
  - with the hook installed as a passthrough, the harness output is byte-identical to the same build without the hook installed. A build without the hook compiled in can't be made: it sits under `BLINKY_HOST_HARNESS`, which also selects the plain DFT and the NN stub the harness needs. Device builds compile without it.
- **L0:** the oracle builder places pulses at the right frames on a synthetic kick list: frame index = round((t + delay)·62.5), the nearest frame end (`diagnostics_study.oracle_frames`). It is tested in Python and through the harness (`--rhythm-oracle-dump`). This found a bug, fixed 2026-12-04: the harness took the frame holding t (ceil). `delay` is measured to frame-end times, so it sits about half a frame above the peak's own latency, and ceil put about half the pulses one frame late.
- **Mutation:** an oracle without the latency term must shift T3's offset by the delay (L2), and must fail the L0 placement test, as must the ceil placement.
- **L5:** T1–T3 per track for real input, O1, O2 and O3, in one table.

### 4.2 D2: does the pattern bias help or hurt, per track?

**Question:** measured as neutral overall (pre-#178). Phase 1 shows it active where the pattern is wrong on 3 tracks. Vogl predicts that hurts.

**Design:**
- A `bias_tracks` option on the reviewed tracks: the harness at the default bias, and again with `--onset-pattern-bias=0`.
- Both runs are scored with the `drum_errors` matching.
- Reported per track: drum F, kick recall, snare recall, precision.
- The same numbers are also given within windows where T3 ≥ 0.5 and where T3 < 0.5 (T3 from the bias-on run).
- `pattern_bias_study.py` predates the reviews and scores against the older cleaned labels. D2 replaces its use for this question.

**Test plan:**
- **L2:**
  - These run on A1 plus off-pattern ghost hats at graded levels (two per bar on odd 16ths, over 30 dB). On A1 itself the bias changes nothing (213 detections either way): every onset is far from the picker's threshold, and the bias raises δ by at most 1.3×. So A1 would test nothing.
  - the bias only removes detections: at least 99% of bias-on detections have a bias-off detection within one frame, and every exception is listed with its pattern value (a raised δ can shift the minimum-gap timing, so exact identity is not guaranteed);
  - the bias removes at least one detection (otherwise the test above tests nothing);
  - the removed detections sit where the pattern value is low (median below 0.5); on-pattern kicks are never removed.
- **L0:** the windowed split assigns each detection to exactly one window class. The counts add up to the totals. Detections are matched to the hits once over the track, and each pair counts in its hit's class, as the scorer does for T3. A pair straddling a window edge is one hit. This was fixed 2026-12-04, with a test the old per-class matching fails: it counted such a pair as a miss in one class and a false hit in the other.
- **Determinism:** two runs with the same settings are byte-identical.
- **L5:** the per-track table, plus the split.
  - It answers whether the bias helps on the steady tracks and hurts on dnb-liquid, reggaeton and amapiano.
  - If it does, gating the bias by a measured trust signal becomes a phase 4 candidate ahead of 4d.

### 4.3 D3: the constant 16–56 ms offset

**Question:** the best T3 alignment needed a positive constant offset on every track (median 40 ms). Candidates:
- (a) the harness's `phase` column is `control.phase`, extrapolated to draw time, not the internal `plpPhase_`;
- (b) the accent bin is chosen at the bass-flux peak, which lags the kick onset;
- (c) the detection lag used to align clocks is not the phase's lag.

**Design:**
- Add `plp_phase` (internal) as a harness column.
- Compute T3's offset from each of the two phases.
- On synthetic A1, measure the bass-flux peak delay after each true kick.

**Test plan:**
- **L2, on A1:**
  - report the delay from true kick to bass-flux peak;
  - report the offset from internal and from output phase;
  - the expected value of each is computed from the frame and extrapolation arithmetic, and the measured value must match it within one frame (16 ms).
- **L2, the `plp_phase` column:** wherever the output phase isn't held below an accent, 0 ≤ phase − plp_phase ≤ 4 frames / period (`PhaseClock::outputPhase`), and the difference is not always 0. T3's offset from the internal phase equals the output phase's plus the median extrapolation at the cycle starts, within 4 ms.
- **L2, on A7:** measured against the undisplaced grid, the offset from either phase moves by 40 ms once the tracker has followed the displaced kicks (the last 18 s of the section). Measured against the kicks themselves, it stays put.
- **Result:** a decomposition of the 40 ms into its parts. If it is all explained by (a) and (b), T3 is re-scored with the explanation and no offset search. If something is left over, that remainder is a real phase error and goes to S5 and phase 4.

### 4.4 Un-biased kick-band events (the input S1–S5 share)

**Design:**
- A second Böck online picker on the bass flux that feeds rhythm source 0 (bins 1–6, about 62–375 Hz), with **no pattern bias**.
- **Music-present gate** (added in phase 2): an event counts only within 2 s after an un-biased SuperFlux onset, from the flux picker with its own δ and no pattern bias. Without it, at the fitted δ, the picker fired about 50 times a minute on pink noise.
- These events are **bass** events. On tracks with moving bass lines their precision against the kicks is 0.31–0.49 (§9).
- Settings (SuperFlux's online values at 62.5 fps): look back 30 ms, average over 100 ms, minimum gap 50 ms. δ is fitted once against human kicks, leave one track out.
- **Output:** event frame, sub-frame time and strength.
- It never reaches `control.onset` or the LEDs.
- **Cost:** about 32 B, O(1) per frame.

**Test plan:**
- **L1** (Python reference on bass-flux sequences):
  - impulses at known frames → events at those frames;
  - two impulses 40 ms apart → one event (minimum gap);
  - a slow ramp → no event;
  - a constant floor with noise → no event above the fitted δ.
- **L2:**
  - A1 and A2: kick recall ≥ 0.98, median timing error ≤ 1 frame, no event without a kick within 50 ms;
  - A8 (hats only): **zero events**;
  - A9 (noise): fewer than 1 event per 10 s;
  - A10: recall of the kicks present ≥ 0.98.
- **R3 test** (the key one): on every reviewed track, events are byte-identical with `--onset-pattern-bias` at 0 and at 0.3. Any difference means the input is not un-biased.
  - It runs where the harness and corpus main are both present: `tracker-study.yml`'s test gate. The PR pin has no reviews. The test also checks that the picks differ on at least one track, so the comparison can see a difference.
  - On synthetic audio it runs on A1 and on A1 plus graded off-pattern ghost hats. The bias changes no pick on A1 itself, so A1 alone can't tell a biased input from an un-biased one.
- **L3:** the C++ event frames equal the Python reference's on A1–A10 and the 11 tracks.
- **L5:** kick recall and precision against the human kicks per track. This sets the ceiling for everything built on the events.
- **Leak test** for the δ fits (kick δ, and the high band's `HIGH_DELTA` in §4.6): on a known event-F table, `phase2_study.fit_delta` gives each track the δ that is best on the *other* tracks, never its own, and "all" (the chip's constant) is the fit on every track. A fit that sees the held-out track fails (`test_phase2_study.py`).
- **Mutation:** a variant that reads the biased picks must fail the R3 test. On the ghost-hat scenario the picks differ between bias 0.3 and 0.

### 4.5 S1: period supervisor (Davies & Plumbley 2007; Krebs 2015)

**Design** (revised in phase 2, §9; `tests/tracker/rhythm_ref.py` is the reference):
- Today's decision is the memoryless general estimate `g`, one every 100 ms.
- Decisions with no kick events in the last 2 s are ignored, so the lock holds through breakdowns. **"In the last 2 s"** means a kick event at most 125 frames before the decision, inclusive (decided 2026-12-04: the chip counted a kick exactly 2 s back, the reference didn't; inclusive matches the presence gate of §4.4, which is also "within 2 s", inclusive). Both sides compare integer frames.
- **Lock:** a family must hold 60% of a full `T_switch` window (start 4.5 s). Until then, `L` follows `g`.
- **Switch:** when another family holds 60% of the window and `L`'s family has fallen below 20%. The switch applies at the next cycle boundary, and phase is re-anchored from the fold.
- Within `L`'s family, `L` tracks `g`'s tempo at its own multiple: `L = g` at ratio 1, and at ×2 and ×4 `L` takes `g` moved onto it (`fold_to(g, L)`), so the multiple holds and the tempo follows. (Until 2026-12-08 `L` held its value at ×2 and ×4, so a tempo drift while the estimator sat at another multiple left it stale: `L` 31.25 with `g` drifting 62.5 → 61.5 kept 31.25.)
- **The window, exactly** (decided 2026-12-04; `rhythm_ref.Supervisor`, `RhythmSignals::decide`):
  - It holds the decisions S1 has read in the last `T_switch`. S1 reads a decision (with evidence and a candidate) only if it comes at least 6 frames (96 ms) after the last one it read. At the default `acfPeriodMs` (100 ms) that is every decision. At 50 ms it is every other one.
  - **Full** once the run of entries it holds has lasted the span − 0.15 s. A run starts at an entry that finds no other entry within the span.
  - **Shares are integer tests.** A family of n out of N entries holds 60% when 5n ≥ 3N, so exactly 60% counts. The lock's family is below 20% when 5n < N.
  - **Family boundaries are inclusive and cross-multiplied:** x is within 4% of m·y when |x − m·y| ≤ 0.04·m·y. An exact 4% (integer lags 26 and 25, or 48, 52 and 104 against 25) is in the family. This applies to `same_family`, `fold_to`, ratio-1 tracking and S3's remap.
  - **Why exact forms:** the old forms put exact ties on different sides in single and double precision. |r − 1| ≤ 0.04 rounded 26/25 below 1.04 in float and above it in double. `0.6f · 45` rounded to 27.000002, so 27 of 45 didn't lock on the chip. The parity tests needed tie exceptions for both; they need none now.
- **`acfPeriodMs` (fixed 2026-12-04).** S1 silently never locked at some decision spacings. Two causes:
  - At 3–5 frames (`acfPeriodMs` ≤ 88 ms), the chip's 48 entries spanned 235 frames, less than the 272 a full window needs.
  - At spacings with no multiple in [271.9, 281.25] frames (15, 18, 19, 22 and 24 frames: `acfPeriodMs` near 240–384 ms, or a load-shed 120–190 ms), the old "full" test needed an entry within 0.15 s of the span's start, which never came. The reference had this too.
  - **Fix:** the 6-frame read rule bounds the entries in a `T_switch` at 47, so the 48-entry ring holds them all (a `static_assert`). The run rule makes "full" reachable at any spacing. S1 locks within one read decision of 4.35 s at every spacing from 3 to 62 frames: `acfPeriodMs` 50–500, and load shedding's ×2. The default (6 frames) is unchanged.
- **The window through a re-open (decided 2026-12-04, found on A13).** "The window halves" halves the span the shares are taken over, not the history.
  - The decisions older than the half span stay in the window and count again when the re-open ends. The chip did this; the reference dropped them, so after a re-open its window refilled from half.
  - **Why:** the decisions are the same evidence whatever S3 says. With them dropped, how much evidence S1 judged on after a re-open depended on how long the re-open had lasted, and a switch could follow from half the decisions once the re-open was over.
  - Now a re-open that ends before its halved window turns over leaves the switch where no re-open would put it, 0.8 `T_switch` after the change.
- **Re-open:** the window halves while `repPred` (S3) has collapsed with kick events present: the last 2 cycles that have ended, of the S3 that follows the lock (§4.7), are below 0. The reference runs S3 online, so each cycle is scored once it ends, against the lock in force at its start. That adds no circularity in time: a cycle's lock comes from decisions before it. One consequence: while the tracker's cycle is outside the lock's family, the lock-following S3 has no `repPred`, so the re-open can't fire there and the switch waits for the full window. Until 2026-12-04 the reference read the raw-period S3 instead, which the chip never had.
- **Why a share, not a streak:** Davies' rule switches on 3 consecutive consistent frames of 1.5 s. Ours flip family 8–89 times a minute, so a streak never survives `T_switch` and a wrong first lock sticks. The share over the window is the same rule, robust to the flipping.
- **No vote takeover:** it ping-ponged against the decisions and was mixed on the reviews. A stably wrong lock is flagged by S2, not acted on.
- **Reported:** `lockSupport`, `switches`.
- **Cost:** about 24 B plus the window: 48 entries of a 4 B frame and a 4 B period, 384 B (the earlier "45 decisions of 2 B" was the design estimate, not what was built).

**Test plan:**
- **L1** (decision sequences, 100 ms apart):
  - `g` constant: `L = g`, zero switches;
  - `g` alternating L, 2L, L, 4L: zero switches, `L` held, `lockSupport` = 1;
  - `g` jitters ±3%: `L` tracks, zero switches;
  - `g` jumps to 1.5L for 3 s, then back: zero switches. Under the share rule the switch is due once 80% of the window has turned over (the lock's family below 20%), about 3.6 s, so 3 s is the "just short" case (the old "`T_switch` − 0.1 s" was a streak-rule figure);
  - `g` jumps to 1.5L and stays: one switch, due when 80% of the window has turned over (0.8 `T_switch` = 3.6 s after the jump). It applies at the next cycle boundary, never before;
  - re-open: with `repPred` collapsed (the last 2 *completed* cycles below 0), the window halves and the switch is due at 0.8 `T_switch`/2 = 1.8 s. Without the collapse it is due at 3.6 s. Tested in `Supervisor` and end to end through `phase2_study.run_signals` on synthetic tracker output. A decision with no kick events in the last 2 s is dropped before the re-open could matter, so the evidence gate is what "no events" tests: through a 10 s breakdown in which `g` sits in another family, no switch;
  - stably wrong: `g` constant at the wrong family while the kick vote says otherwise: **no switch** (the vote takeover was removed in phase 2, §4.5 design). S2's `agree` flags it instead (`test_votes_do_not_move_the_lock`).
- **L2:**
  - A1: zero switches after lock;
  - A2: `L` tracks 128 → 132 with zero switches (ratio 1): the median lock within 1% of each tempo's beat, before and after the step. The step is 3.1%, so a held lock fails;
  - A3: zero switches through the breakdown;
  - A6: the held multiple doesn't flip;
  - A4: zero switches (same tempo).
- **L3:** on the recorded `--acf-trace` decision sequence of every reviewed track, the C++ lock sequence equals the Python replay's.
- **L5:**
  - on the 6 flipping tracks: flips per minute and T1, raw vs supervised;
  - on dubstep and dnb-energetic: T1 raw vs supervised vs supervised with the kick-vote re-open.
  - Acceptance for building it on the chip (phase 3): fewer flips on the flipping tracks, T1 lower by no more than 0.02 on any track, and a stated result on the stably wrong ones.
- **L1, the exact boundaries and the window** (2026-12-04; Python reference `test_rhythm_ref.py`, `test_phase2_study.py`; the mirror `test_rhythm_signals_mirror.py`; the chip `tests/unit/test_rhythm_signals.cpp`; the same cases on all three):
  - evidence: a kick 125 frames back counts, 126 doesn't;
  - families at exactly 4% (×1, ×2 either way, ×4) are in, a hair past is out, in double and in float;
  - 27 of 45 entries (exactly 60%) lock, 26 don't;
  - S1 locks at every decision spacing of 3–62 frames, within one read decision of 4.35 s, and its window reaches back a whole `T_switch`;
  - a re-open of 1.7 s that then ends switches at the change + 3.6 s, as with no re-open; one of 2.0 s switches during it.
- **L3:** the xref replays one rule each; the evidence, share and window "rule switches" and the tie exceptions are gone.
- **Mutation:** a supervisor that treats ×2 as a different family must fail the alternating test; one that switches mid-cycle must fail the boundary test; one that holds instead of tracking at ratio 1, or at ×2, must fail the tempo-step tests; one whose re-open doesn't halve the window must fail the timing test; one without the evidence gate must fail the breakdown test. Since 2026-12-04:
  - an exclusive evidence boundary fails the 125-frame test;
  - the ratio form of the family test, or an exclusive boundary, fails the 4% test;
  - a strict or single-precision share fails the 60% test;
  - the old "full" fails the cadence test at 15 frames;
  - a window without the 6-frame rule doesn't reach back `T_switch` at 3 frames;
  - a re-open that drops the older entries switches at 7.6 s, not 8.8 s.

#### The period by PL (§7 item 8; designed and pre-registered 2026-12-09, before any number)

**The question:** does folding the pattern on S1's lock (4c's candidate) or on S2's kick+snare vote, instead of today's decision, make the fold lock in better with the music's repetition? Phase 2 could only bound S1's family flips (about +0.03 mean T3), because S1 is reported only and the tracker's cycles always follow today's period. This builds the follow-up tool phase 2 named.

**The what-if (harness only; `period_whatif.py`, the harness's `--family`, `--family-filter`):**
- One run with the hook off gives the signals trace. From it, per tempo decision: **S1's lock** (`lock_period` while locked; absent before the first lock), and **S2's kick+snare vote** (the merged kick and high-band interval mode, `RhythmSignals::onDecision`'s fifth vote, replayed by the mirror; absent without a kick event in the last 2 s or when it abstains). Each becomes a per-frame series: at a frame, the newest decision strictly before it, so a snapshot never reads its own decision.
- The harness re-runs with the period candidates filtered at the point the tatum what-if uses (§4.16, after pass 1 lists them, before pass 2 scores them). A dropped candidate is not scored; the winner among the rest is the period, its fold the pattern, its phase the cycles. When the series is absent or no candidate passes, every candidate is kept.
- **Why the series from the hook-off run holds for every run:** today's decision g comes from the ACF candidates and their scores on the three rhythm sources (input buffers), with no term from the period in force, and the kick and high-band events come from pickers on the spectral front end. So g, the events and the vote are the same with the hook on (an L2 test checks every decision's candidate list and the frame dump are unchanged). What differs: S1's re-open reads the lock-following S3, which learns on the tracker's cycles, so the lock is S1's as the chip computes it on today's cycles.
- **Variants (the primary family, 3 rows):**
  - **S1:** candidates in the lock's ×1/×2/×4 family (R5's family; the ACF still picks the multiple);
  - **S1_exact:** candidates at the lock's own multiple (ratio 1 within 4%), else its family (the multiple held too);
  - **vote:** candidates in the kick+snare vote's family.

**Test plan (every layer before the number, R9):**
- **L1** (`test_period_whatif.py`): the filter's keep on known periods (×1, ×2, ×4 both ways in; ×1.5, ×3 out; the 4% edges exact and inclusive), the exact mode and its fallback, absent, off and abstain; the per-frame series reads the newest decision strictly before the frame; S1's series is 0 until locked; the vote on a synthetic event trace (kicks every 30 frames, a high-band hit halfway: 15 frames; 0 before 5 events and 2 s after the last kick); the stability counts. **Mutants:** the ratio form of the family test, a family admitting ×3, a series that reads its own decision, the vote without the evidence gate, the kick vote alone.
- **L2 and L4** (`test_period_whatif_harness.py`, A2, A5, A13): the dump's keep equals the reference's on every decision; the spectral columns and every decision's candidate list are unchanged with each variant; on A2 with S1_exact the median decision is within 1% of each tempo's multiple; on A13 with S1 every decision after 15 s is in the beat's family; with `--family-filter=0` every output is byte-identical to no hook, and a filter acting at mode 0 (the mutant) changes the rows. A5 is reported.
- **L3, L6:** not applicable (harness only); a port follows only a pass.

**L5, the deciding measurement (`period_lock_study.py`, tracker-study mode `period_lock`):** every complete review at the run (18 at corpus 91fcacb), each variant's fold at its own cycles scored by §4.26's pattern lock and paired against today's fold at today's cycles (`pair_micro`, the windows both score). The variant outputs go through the independent reference first (`pattern_lock_study.parity`).
- **Primary rows (pre-registered, one per variant):** PL at h = 1 minus today's fold's, both readings, Holm over the 3 per reading; gain or loss only when PL_f and PL_u both decide (`verdict.primary_reading`).
- **Secondary (BH q, never deciding):** PL at h = 2 and 4, the entry-weighted rows, T3, T3s, the lock share, τ and H_E (§4.26's rows).
- **Stability (reported per track and group):** family flips and period jumps (> 10%) of the applied period per minute, the share of decisions in the beat's family (T1's test, a diagnostic), τ at the label breaks.
- **Groups, fixed now:** the stably wrong tracks (dubstep-edm-halftime, dnb-energetic-breakbeat, from phase 1); the flipping tracks (today's family flips at least 20 a minute, of the rest); the steady rest. Each primary row prints its mean per group, over the non-four-on-the-floor reviews, and the tracks it helps and hurts on.
- **Reading (owner, 2026-12-09):** a variant is judged by where it helps (per track, per group) as well as by its mean, and none is dropped on its mean alone; the holistic combination (§4.28) reads them as rows.
- **What a pass means:** 4c becomes a phase 4 proposal (the owner's call), with a reported-only port first. Nothing on the chip changes from the what-if.

### 4.6 S2: agreement between hypotheses (Zapata; Holzapfel)

**Design:**
- Votes: each ACF source's own best beat lag; the kick-event period (the mode of the inter-event histogram over 8 s, 74 bins of 16 ms over [100 ms, 1.28 s)); and, since D1 found kicks alone mislead on breakbeats while kicks with snares mislead on trap (§9), a kick-plus-snare-band event period from an un-biased high-band picker beside the kick one. Their agreement or disagreement arbitrates between them.
- `agree` = votes in the family of **the period in force** ÷ votes with evidence. Today that is the raw decision `g`; once S1 controls the period (4c) it is the lock `L`. Phase 2 reports both: `agree` against `g`, `agree_lock` against `L`.
- The kick-period vote also feeds S1's stably-wrong rule.
- **A source's vote, exactly** (2026-12-04):
  - It is the lag in 20–80 frames, every integer lag below the window's length, where the source's mean-subtracted autocorrelation over its zero-lag value is largest. Equal values go to the shorter lag.
  - It counts when that value is above 0.05. A silent or constant source (zero-lag energy below 1e-10) has none.
  - This is what phase 2 measured S2 with (the harness's `--acf-trace` `src*_lag`, now computed this way and printed in full) and what `rhythm_ref.best_beat_lag` defines.
- **The chip voted something else until 2026-12-04. The chip was wrong, not the reference.**
  - It voted pass 1's strongest local maximum on pass 1's 2-lag grid, parabolically refined (`srcBestLag_`).
  - That is a different quantity: it never reads odd lags or the range's edges, and it ranks the refined peaks, not the values.
  - On techno-minimal-01 its source-0 vote sat outside the study's family on every decision (1.5 beats). On a synthetic 29-frame beat it votes 58 where the largest value is at 29 (`test_mutant_grid_peak_fails`).
  - Now `AudioTracker::sourceVote` takes the maximum over every lag. It reuses pass 1's even-lag values and reads the odd ones and lag 80 itself, from the same integer ACF tables.
  - The harness also prints the old rule (`src*_lag_grid`), so the corpus run reports how often it left the definition's family per track.
- **The event votes, exactly:**
  - Over the events less than 8 s old: (t − 8 s, t], so an event exactly 500 frames old is out.
  - Intervals in [100 ms, 1.28 s): one of exactly 80 frames is out. 1.28 s is the longest beat lag the ACF votes search (80 frames), so a kick every two beats votes down to 94 BPM. Until 2026-12-08 the range ended at 1.024 s (64 frames): a kick every two beats below 117 BPM fell outside it and the vote abstained or took another interval.
  - The modal 16 ms bin; ties go to the shorter bin.
  - All on integer frames on both sides (`rhythm_ref.ioi_period_frames`). In seconds the 8 s edge was decided by rounding.
- **Event rings (decided 2026-12-04).** Each vote reads at most the newest 96 kick events, and the newest 96 high-band events for the merged vote (their union, one per frame). That is 8 s at 12 events a second, 16th notes at 180 BPM. Defined so on both sides: the study applies the same caps.
  - **Why it mattered:** the chip kept 32 kick and 48 merged events. On techno-minimal-01 (865 kick events in 127 s, 6.8 a second against about 2.1 kicks a second at 127.7 BPM) the kick ring bound on 1234 of 1272 decisions, so the 8 s vote read about 4.7 s.
  - **The cause is the events, not the ring:** the bass-flux picker fires on the bass notes too (§4.4, §9: the "kick" events are bass events).
    - The kick ring bound on 6 of 18 tracks: trance-infected (6.3 a second, 843 decisions), techno-minimal-emotion (612) and amapiano (333) besides techno-minimal-01.
    - The merged ring bound on 9, most on techno-minimal-01 (1225), trance-infected (815), trance-goa (805) and dnb-energetic (654).
    - (staging 7c17d95's corpus run.)
  - **Storage:** the rings store frames mod 65536 and drop an event 32768 frames old (8.7 min), so a stored age is never ambiguous; nothing reads an event older than about 6 s. They cost 384 B against the old 320 B (§8).
  - S3 reads the kick ring too. Its longest cycle (176 frames) at the picker's densest (an event every 3 frames) holds 58, inside the ring.

**Test plan:**
- **L1:**
  - three sources at the same lag: `agree` = 1;
  - one at 1.5×: 2/3;
  - one at ×2: still 1;
  - a source at or below the 0.05 evidence floor is excluded (r 0.06 counts, 0.05 doesn't; through `run_signals`);
  - kick histogram mode is right for a straight four-on-the-floor train, for a breakbeat (kicks on steps 0, 6 and 10: the gaps are 6, 4 and 6 steps, so the mode is 1.5 beats, off the beat's family, and the vote counts as a disagreement; the test accepts 1.5 beats or the beat), and for 20% drops;
  - swing at 60%: four-on-the-floor plus a swung kick on the "and" of 4 keeps the beat as its mode. Swung 8ths alone have no beat-long interval: the mode is one of the two swing intervals (0.6 or 0.4 beat), out of the beat's family, so the vote counts as a disagreement.
- **L2:**
  - A1: `agree` = 1 after lock;
  - A9: `agree` undefined, reported as such (not 0, not 1). Like S1's decisions, agreement needs music: with no kick events in the last 2 s it is nan. On room noise the ACF sources still clear the 0.05 floor and the decision stays valid, so the reference read 0–0.7 on A9 until this test (fixed 2026-12-04 in `phase2_study.run_signals`). The chip's `agree` needs the same gate (a port step, not done).
- **L1 (2026-12-04):**
  - `best_beat_lag` on odd, even and edge-of-range cases; the old grid rule fails them;
  - the vote's boundaries: an event exactly 500 frames old is out, 499 in; an interval of exactly 80 frames is out, 79 in;
  - the ring edge: 97 events in 494 frames vote 7 from the newest 96 and 9 from all 97; the unbounded and 32-event variants fail;
  - each on the reference, the mirror and the chip.
- **L3:** per-source best lags and `agree` identical to the reference on the 11 tracks. Since 2026-12-04 this is asserted on every scenario and corpus track (`rhythm_xref.source_votes_vs_study`, every decision, every source):
  - **What must match:** the same vote or no vote, the same lag, and values within tol.
  - **tol** = 2e-5 + the bound the chip's Q24 samples put on its value, 2⁻²³ (1 + |r|) Σ|x| / C[0]. The harness prints it per source (`src*_rtol`). It reaches 1e-4 and more on a quiet source: synthetic A8's hats at the device level differed by 2e-4 at the same lag.
  - **Precision ties:** two lags equal within 2 tol are a precision tie, recognised from the study's own runner-up (`src*_lag2`), and so is a value within tol of the 0.05 floor. These are counted and listed. They are not boundary ties: the definition has none left.
  - `agree` is exact: integer-frame votes and the cross-multiplied family test leave nothing for the two precisions to decide.
  - On A1, A6, A12 and A13, source 0's snapshot gives `best_beat_lag`, and the study and the chip both equal it.
- **Mutation:** counting ×2 as disagreement fails the family test (`FAMILY` = (1,)); agreement without the music gate fails the no-events test. Since 2026-12-04, source votes snapped to pass 1's even grid fail the source-vote parity (`s2_src_even_lags`).
- **L5:** AUROC and per-track signs for T1. Expectation from Holzapfel: low agreement predicts failure better than high agreement predicts success, so the low-quartile ratio is the headline.
### 4.7 S3: kick repetition tracker as section memory (owner's idea; IDyOM STM)

**Design, revised from phase 0:**
- Per 32 ms bin of the locked cycle, Beta counts of hits and misses from kick events.
- Counts build up with T_half ≥ 32 s. With a count ceiling: when a bin's count exceeds 200, both counts halve, so p is unchanged and the uint16 Q8 storage never overflows.
- **Resets** (IDyOM empties its short-term model per piece; a stream has no pieces, so events stand in):
  - a supervisor lock change: remap within the family (beat → bar tiles, bar → beat averages); reset across families;
    - **against the lock, since 2026-12-08:** with the same lock as the one S3's cycle was set against (within the family tolerance), the remap factor is the change of the cycle's multiple of the lock (¼ … 4), so a new in-family cycle never resets S3. Without a lock, or after a lock change, the new cycle is compared with S3's own, as before. Until then it always was, and the tolerance doesn't chain: on A3 with the exact ACF peak lag (#389) the breakdown's last decision (source 1's lag 20 × 3 = 60, 2.05 beats, on a nearly empty buffer) was held through the gap and remapped S3 from 116 to 60; the return's 28.6 (0.98 beats) was 4.7% off 60 / 2 and reset the counts (repN 57 → 1) with the lock at 29.3 throughout (`RhythmSignals::followLock`, `Repetition.remap(lock_s=)`).
    - **the same lock is S1's, since 2026-12-08:** no S1 switch since S3's cycle was set against it (`RhythmSignals::switches()`; the references carry it as `repetition.Lock`), not a value within the family tolerance of the one recorded. S1's lock follows its in-family decisions, so its value drifts with no lock change, and the record moved with every remap: the drift chained past the tolerance instead. On reggaeton-fuego-lento's second breakdown S1's lock went 20.37 → 19.67 → 19.58 → 20.38 frames with no switch (sparse false kick events revived its evidence); 20.38 against the recorded 19.58 is 4.1% off, so S3 compared 20.38 with its own 19.58, called it another family, and reset its counts (repN 101 → 1) in the breakdown, about 4 s before the drums returned. Over the 15 reviews this was the only S3 reset with no S1 switch (tracker-study 48087233616). Tests: the C++ unit (30 → 29.4 → 30.6 with no switch keeps the counts; staging's code leaves repN 6), its mirror twin and L1 twin (`test_repetition.py`), each with the value rule as the must-fail variant.
  - a silence longer than 30 s (likely a new track): reset;
  - a novelty event (S4): partial reset ×0.25.
- **Silences of 2–30 s freeze the counts.**
- **The silence clock runs on every cycle, on or off the lock** (decided 2026-12-04; a design gap, fixed on both sides).
  - **The gap:** a cycle outside the lock's family is skipped (nothing scored, learned or remapped), and until 2026-12-04 it skipped the silence clock too.
  - In silence S1 holds the lock (no evidence) while the ACF decides ×2 and ×3 periods, so the tracker's cycles wander off the lock exactly when the clock should run. A new track arriving after more than 30 s of silence then kept the old track's counts.
  - **The intent:** "a silence longer than 30 s (likely a new track): reset" is about time without kicks, not about the lock.
  - **The rule now:** every cycle that ends while S3 is active advances the clock. An off-lock cycle counts as hit if a kick lies in its own bins' window (from half a bin before its start to half a bin before its end, at its own bin count), and as silent otherwise. 30 s more after the 2 s freeze resets the counts, as on the lock.
  - Unchanged: before S3's first cycle, or while it is off because the cycles are too long for its bins, there are no counts to reset and the clock waits (`Repetition.silence`, `RhythmSignals::silenceStep`).
- **Kick-gated learning** (owner-approved 2026-12-06; §4.25, "The kick gate"): an event whose slot confirms under half the reference rate (the kick evidence's flags, whole counts per bin; the reference weights each slot's rate by its confirmed events since 2026-12-07) is learned as a miss, not a hit. The silence clock reads every event. **Scoring reads the kept hits** (fixed 2026-12-08, a code review): repPred, and with it novelty and the table's score, is taken on the events the memory learns as hits, with the snap and the gate read on the counts before the cycle (a novelty cycle reads them again on the quartered counts it is learned into). Scoring every event charged each gated one about 8.6 bits against the miss the memory had learned for it (a perfectly repeating cycle with 3 gated bass notes: repPred 0.25 → −0.28; 7: −0.54; ungated 0.98–0.99), so the gate drove repPred below 0 on steady tracks, and S1's re-open (the last two ended cycles below 0) held. The cycle choice's F has read the kept hits since 2026-12-07 (§4.24). Where the kick evidence rejects nothing, S3 learns and scores exactly as before.
- **One-bin jitter snaps to the established bin** (added with 4g; floor removed 2026-12-07, §10 item 7): events sit on 16 ms frame times while cycle starts are fractional, so an event near a bin edge alternates between neighbours and would split into two bins. A hit moves to a neighbour that isn't hit and expects it more than its own bin: the bin `score()` credits it to (the max of p over ±1). This is the scoring's ±1-bin tolerance applied to learning. Until 2026-12-07 the neighbour also needed p > 0.5, so a slot hit on half the cycles or fewer (a backbeat on a beat cycle) never joined: both halves stayed near 1/4, under the reading's 0.4, and the prediction came and went with the starts' sub-frame position. Ties stay; a pattern that moves two or more bins still migrates. The table and the cycle choice use the same snap, inside their cycle (§4.18, §4.24). **Exact since 2026-12-07:** the chip compares the two p's cross-multiplied in the Q8 integers (CycleChoice's `pGt`), not as floats. Without the floor, low-p ties such as (α 0, β 1) against (1, 4), both 1/4, are reachable, and the core's −Ofast may compute a division as a reciprocal product, which can break such a tie either way; L3 runs at −O2 only, so it couldn't see that. The references compare float64 quotients of Q8 counts, which are equal exactly when the fractions are.
- **A cycle cut short learns only what was heard** (2026-12-08, a code review; #392). A forward phase correction reports the next cycle at a decision, after it began, so the cycle that just ended can end before its period is out. Its window stayed [start − ½ bin, start + P − ½ bin): bins not yet heard were learned as misses, and a kick in [next start − ½ bin, now] was learned in this cycle's last bins and in the next cycle's first (S3, the cycle choice and the table; a steady 30-frame cycle cut at 20 frames scored repPred −0.06).
  - **The rule:** the cycle collects up to half a bin before min(next start, start + P), and only its **heard bins** learn and score: bin b with b·P/nb before the next start (`RhythmSignals::heardBins`: ceil(span·nb/P), exact in Q8-frame integers, at most nb). Bins at or after the next start are neither hit nor miss; the snap never moves a hit into them. A jitter-sized overlap (under a bin) keeps every bin, but its kick at the next start is the next cycle's alone.
  - **The cycle choice** scores each prediction over the heard bins and learns the same bins of its segment; its pointers still step by the cycle's time (§4.24). **The table** counts whole cycles (one n per pattern, §4.18): a truncated cycle is neither scored nor learned there, and its chain breaks, as off the lock.
  - **Tried first and dropped:** skipping cut cycles outright (as off the lock) broke L2's bar choice at both thresholds tried (½ bin: A4 and A11; 1.5 bins: A11, and the table's `peak_min_0.5` mutant went uncaught). With the heard-bins rule L2 holds. The table's PEAK_MIN 0.5 mutant now changes nothing on A1–A13 either: cut cycles had left the stored patterns with p in [0.4, 0.5). The harness mutant reads 0.6 instead, while the driver parity streams and the corpus gate still catch 0.5. The kick replay's whole-list feed (§9) reproduces the chip, because every window now ends before its report; its must-fail mutant is the whole-window learning.
  - **Tests:** C++ units (a cut cycle: bins 0–10 learned once, 11–15 untouched, repPred over the heard bins by hand, ×4's segment, the table skipped; a one-frame overlap: its kick learned once), the mirror's known answers (`heard`, the exact boundary) and the same cases; L1 (`test_repetition.py`, `test_cycle_choice.py`); the `--cc-driver` parity streams with truncated cycles. Must fail: the whole window (`HEARD_ONLY` False) in L1, the mirror, the driver parity and every harness replay (`s3_learns_unheard_bins`, `learns_unheard_bins`), and a snap past the next start.
- **Output:**
  - `repPred` = 1 − IC/IC₀ per cycle, with a ±1-bin tolerance and missed expected hits counted;
  - `repN`;
  - `repMap` (debug).
- **Cost:** about 550 B.

**Test plan:**
- **L1:** the 8 existing tests (`test_repetition.py`), plus:
  - the count ceiling: 10,000 cycles of the same pattern, no value above the ceiling, and each bin's count ratio α/(α+β) equal to the unbounded one within 1e-12. p itself, the posterior mean with the Jeffreys prior, (α + 0.5)/(α + β + 1), can't match within 1e-6: halving the counts doubles the prior's weight. It moves by at most 0.5/(n + 1) with n ≥ 100, so the test bounds it by that (about 5e-3). A bin hit 3 cycles in 4 keeps its 0.75 ratio within one cycle's evidence;
  - empty cycles count as misses: kicks on every other beat on a beat cycle give bin 0 p ≈ 0.5. A per-cycle freeze would push it toward 1;
  - remap: a beat-cycle pattern remapped to a bar gives the same `repPred` on the next bar as a bar tracker that saw the same history;
  - cross-family reset: counts at prior after a ×3/2 switch;
  - a silence over 30 s resets; 2–30 s freezes;
  - the same with the tracker's cycles off the lock (2026-12-04): 35 s of silence while the cycles run at 1.5 beats resets (the counts are empty when the kicks return), 20 s keeps them; reference (`SectionMemory`), mirror and chip;
  - fills: one different bar in 8 lowers `repPred` for that bar only, with no reset.
- **L1 regression:** phase 0 re-run on the labels with the revised design (the count ceiling) reproduces the no-forgetting run without the ceiling within 0.01 per class, the cross-check that "build up" ≈ "no forgetting" on this music. It needs corpus main. At one count per bar the ceiling is reached only after 200 bars, so on the reviews the two are nearly identical, while a ceiling of 20 (the must-fail case) is not (kick 0.711 vs 0.758). §9's phase 0 tables were re-measured with the cycle-edge fix (2026-12-04).
- **L2:**
  - A1: `repPred` ≥ 0.9 on every scored cycle after 8 bars of learning (from 16 s; with no forgetting it rises, 0.898 at 15.0 s);
  - A3: `repPred` back above 0.8 within 2 bars of the drums returning (memory kept);
  - A4: `repPred` drops below 0 at the change, then recovers above 0 (better than the hit rate) but not to A1's level, about 0.1–0.2. A one-bar breakbeat (kicks on steps 0, 6, 10) repeats only on a bar-long cycle: on a beat or 2-beat cycle successive cycles hold different kicks, and S3 has nothing stable to learn. Which cycle the tracker holds on A4's breakbeat is not recorded in any existing output; it needs a harness run.
  - **What cycle S3 learns on, in the firmware:** S3 follows whatever cycle the tracker holds (88 bins, cycles up to 2.8 s). Nothing limits that cycle to a beat. The ACF scans beat lags of 20–80 frames, but each of its top peaks becomes a candidate at ×1, ×2, ×3 and ×4 (plus syncopation-derived ones), up to 264 frames with two epochs in the buffer.
    - **Why the beat usually wins** (`AudioTracker::acfScoreCandidates`):
      - a candidate's score is the ACF peak strength × the standard deviation of its recency-weighted epoch fold ÷ √multiplier;
      - the 120 BPM log-Gaussian tempo prior is applied to the *beat* lag (period ÷ multiplier), so it is the same for a peak's ×1 and ×4 candidates;
      - the ACF strength is the peak's too, so it is also the same.
      - So a peak's ×4 (bar) candidate beats its ×1 only if the bar fold's variance is more than 4 times the beat fold's, and ×2 only if it is more than twice. Four identical beats fold to the same variance, so on four-on-the-floor the beat always wins. The bar wins only where the beats within a bar differ strongly in the bass-flux source.
    - **On the reviews** (D4, `pattern_loss`, 15 complete reviews; share of tracker cycles nearest each multiple of the human beat, by log ratio, no tolerance; confirmed by the 2026-12-04 re-measure, §9):

      | track | ×½ | ×1 | ×2 | ×4 |
      |---|---|---|---|---|
      | afrobeat | 0.30 | 0.54 | 0.11 | 0.04 |
      | amapiano | 0.01 | 0.88 | 0.10 | 0.01 |
      | dnb-energetic | 0 | 0.36 | 0.58 | 0.06 |
      | dnb-liquid | 0 | 0.06 | 0.46 | 0.49 |
      | dubstep | 0 | 0.88 | 0.05 | 0.07 |
      | trap | 0 | 0.72 | 0.23 | 0.06 |
      | reggaeton | 0 | 0.78 | 0.08 | 0.14 |
      | techno-deep | 0 | 0.86 | 0.08 | 0.06 |
      | techno-dub | 0 | 0.87 | 0.05 | 0.08 |
      | techno-machine | 0 | 0.61 | 0.35 | 0.04 |
      | techno-minimal-01 | 0 | 1.00 | 0 | 0.00 |
      | techno-minimal-emotion | 0 | 1.00 | 0 | 0 |
      | goa | 0 | 0.95 | 0.03 | 0.01 |
      | trance-infected | 0 | 0.94 | 0.04 | 0.03 |
      | trance-party | 0 | 0.92 | 0.04 | 0.05 |

      "Nearest" includes wrong periods (dubstep's T1 is 0.22), so the ×1 column is not "right at the beat". The cycle is shorter than a bar most of the time on every track but dnb-liquid. Where the pattern is bar-long, that costs prediction. In D4's O-timing variant (the fold on cycles placed on the human grid), moving the cycle from the beat to a 4-beat bar raises T3 on trap from 0.36 to 0.67, and on techno-machine from 0.52 to 0.80. A1 holds the beat on every cycle (phase 2 synthetic run, 2026-12-03).
  - A5: no reset and no novelty at fills;
  - A10: `repPred` stays above 0.5 (every scored cycle after 8 bars) with 20% drops.
- **L3:** counts, `repPred` and `repN` identical to the reference (it mirrors the Q8 quantization) on A1–A10 and the 11 tracks' event streams.
- **L5:**
  - `repPred` on detected kick events vs on the human kicks per track: how close the chip gets to the music's ceiling;
  - T3 predicted from S3's bins vs from the PLP fold;
  - AUROC and per-track signs; and against `plpMeanReliability_`, which it must beat.
- **Mutation:** the per-cycle freeze, and a variant without the ±1-bin tolerance, must each fail at least one test. Since 2026-12-04, off-lock cycles that skip the silence clock fail the off-lock silence test.

#### The section reset on a new slot (designed 2026-12-06; offline, reported only)

**The gap it closes** (§9, "techno-dub-groove's zero"): S3 resets only after 2 s + 30 s with no events. That assumes dense events, as kicks are. On the chip's snare events, sparse false positives in a snare-free intro (1–3 every 5 s) restart the silence clock, so the memory learns about 40 s of "no snare" with no forgetting, and the backbeat that follows can't lift any p to the 0.4 a prediction needs. S3's novelty (S4: repPred below its 8 s average by 0.3) never fires there either: the memory predicted nothing, so the backbeat's surprise equals the false positives'. What tells them apart is repetition **at a position**, which only a per-slot statistic sees.

**The research, and why the other two families are not the design:**
- **Forgetting (leaky counts; IDyOM's STM has none within a piece, Pearce 2005, 2018 [V]; exponential forgetting has a memory of about 1/(1 − λ) samples, Ljung 1999 [V]).** A half-life long enough not to cost the kicks (phase 0: no forgetting predicts best; the plan's floor T_half ≥ 32 s) holds about 1/(1 − λ) cycles of misses at equilibrium. A slot hit every other cycle then needs 2.3 half-lives to pass p 0.4 on the 1× (74 s at 32 s), and 0.74 (24 s) on a two-beat candidate: too slow for techno-dub-groove's 45 s of backbeat. A variable forgetting factor driven by prediction error (Fortescue, Kershenbaum & Ydstie 1981 [U]) needs a surprise that separates the backbeat from the false positives, and per cycle they are the same surprise.
- **Silence relative to the stream's own rate** (Poisson surprise is measured against the train's own mean rate, Legéndy & Salcman 1985 [V]; it is defined for bursts, not silences). Relative to its own rate, the snare stream's intro is the normal state, never a silence. An absolute rate floor can't separate the false positives (0.2–0.6 per s) from real sparse snares (a half-time snare at 140 BPM is 0.58 per s).
- **Novelty as a rise in a new slot** (Foote 2000's novelty marks section boundaries [V]; the plan's S4). The textbook detector for a step in a Bernoulli rate is Page's CUSUM (1954; the recursion read in secondary sources), optimal for a known step (asymptotically, Lorden 1971 [V]; exactly, Moustakides 1986, as restated by Moustakides, Polunchenko & Tartakovsky [V]). Its Bernoulli form weighs hits and misses by their log-likelihood ratios (Reynolds & Stoumbos 1999, as restated by Ross et al. 2012 [V]); rounding the weights to whole numbers is ours. Bayesian online changepoint detection (Adams & MacKay 2007 [V]) is the Bayesian alternative, with memory that grows with the run length unless pruned. **This is the design.**

**Design** (`tests/tracker/repetition.py`, `Repetition(new_slot=True)`; off by default, so every existing use and the chip are unchanged):
- **A slot** is a bin with its ±1 neighbours, the scoring's tolerance. The memory's probability of a hit there is π_b = 1 − Π(1 − p_j) over the three bins, p_j S3's Jeffreys posterior mean.
- **Tested slots:** π_b < 1/4, compared exactly (cross-multiplied in the Q8 integers: 4 Π(β_j + ½) > 3 Π(α_j + β_j + 1), a uint64 product on the chip). Elsewhere the statistic is 0.
- **The statistic,** per learned cycle (on the lock, not frozen), on the hits as S3 learns them (after the snap): g_b ← max(0, g_b + 7) if a hit lies within ±1 bin of b, else max(0, g_b − 4).
  - **A slot hit twice is not a new slot (2026-12-08, #385).** A hit the snap left beside a hit bin that expects a hit more (higher p, the snap's own test, circular) doesn't count: the snap would have moved it there but for that bin's own hit, and S3's scoring credits it to that bin (`repetition.same_slot_twice`). Synthetic A7, while the phase follows its 40 ms kick displacement, starts its cycles about half a bin late against the kicks: on two cycles in three the next kick arrives a bin early at bin 15, beside the cycle's own kick at bin 0, and slot 14 counted it, so the memory reset at 31.47 s (30.06 s) on 3 of 6 loop-jitter seeds, on staging as with plan 11's per-frame level. With the rule: no reset on any of the 6 seeds, either build. Learning and scoring are unchanged.
  - 7 : 4 is the log-likelihood ratio of a slot hit every other cycle (1/2, the backbeat on S3's usual beat cycle) against the gate's 1/4: ln 2 : ln 1.5 = 1.71, rounded to whole numbers (within 3%), so a chip port is exact integer arithmetic.
  - Under the null (a tested slot hit at its own rate π_b < 1/4) the drift is below 1/4 · 7 − 3/4 · 4 = −1.25 per cycle.
- **The alarm:** g_b ≥ 29, the smallest threshold a one-bar fill on a beat cycle (4 consecutive hits, 28) can't reach. A slot hit every other cycle gets there on its 9th hit, 16 cycles after its first; a slot hit every cycle (a two-bar fill), on its 5th.
- **On the alarm,** the counts reset, exactly as at S3's 30 s silence: the candidates of the cycle choice re-form, the pattern-sequence table resets, and the section restarts. The alarm cycle is learned into the fresh counts (the choice scores it as a new section's first cycle). A quarter (S3's novelty ×0.25) is not enough: it leaves about 25 cycles of the intro's misses per bin (L1 mutant).
- **Frozen and off-lock cycles** leave g as it is; a remap or any reset zeroes it.
- **With S3's own novelty:** where the memory predicted the old pattern (A4), the novelty quarters the counts first, the quarter lifts the new slot past the gate, and no new-slot reset follows. The new rule acts where the memory predicted nothing.
- **Cost if ported:** one byte per bin (88 B) and per learned cycle three integer products per bin.

**Test plan** (every layer before any measurement, R9):
- **L1** (`test_section_reset.py`, 32 tests), expected values derived from the constants:
  - the weights against the LLR; the exact gate (random Q8 counts, the Fraction path, the exact boundary π = 1/4 not tested);
  - **sparse false positives (one every 3–4 cycles, random bins, 41.5 s), then a jittered backbeat:** today p never reaches 0.4 in 60 cycles (each bin's p derived from its counts); with the reset, one alarm at backbeat cycle 16 (7, 3, 10, 6, …), and the counts are then only the backbeat's; unjittered, the backbeat's bin holds p ≥ 1/2 on every cycle after it;
  - the cycle choice's driver on the same stream: today no predictor predicts a backbeat hit in 50 cycles; with the reset the alarm comes at the same cycle and a bar candidate is chosen and predicts;
  - false positives continuing through the backbeat: the alarm within 30 cycles; 20 minutes of the false positives alone: none;
  - kicks: 10 minutes of four-on-the-floor with 20% drops and one-bin jitter, with and without random bass false positives: none; a one-bar fill every 8 bars: none (each fill slot peaks at 28); a two-bar fill: the alarm at its 5th cycle (the limit); a breakdown and the same pattern: none; a slot at 2/5: never tested;
  - a section change the memory predicted (A4 on masks): with S3's novelty off, the alarm at the derived cycle 14; with it on, the novelty takes it and no new-slot reset follows;
  - a 3.9 s gap inside the backbeat: g held over the frozen cycles; remap and reset zero it.
- **Mutation (§3.3), must fail:** no ±1 dilation; a per-bin gate; misses not subtracted; threshold 28; detection without the reset; frozen cycles counted; a gate at 1/2; the statistic on the unsnapped hits; a quarter instead of a reset; every hit counted (the next kick a bin early beside this cycle's own then alarms at the 8th such cycle, 2026-12-08).
- **L2** (`test_section_reset_harness.py`, the memories with the reset over the chip's own cycles and lock, on the chip's kick events, the nRF52840's snare events and the truth's snares): no new-slot reset on A1–A13; **A14** (new in `synth.py`: A1 with one snare per bar at a random step for 21 bars, then a backbeat; techno-dub-groove's shape) resets once on both snare streams at the derived cycle (the 17th beat cycle of the backbeat, its first hit on beat 2), never on the kicks; on A14's backbeat S3's 1× predicts with the reset (T3s ≥ 0.3) and never today (≤ 0.05), and the chosen cycle is no worse.
- **L0 of the study** (`test_snare_memory_study.py`): the chip's kick events through the study's loops reproduce the chip's own 1× and chosen predictions (A1, A4); the provider is causal; the bars' known answers.
- **L5** (`snare_memory_study.py`, tracker-study `snare_memory`): every form and horizon, per track and mean, for the human snares, the high-band events and the nRF52840's snare events, and for the chip's kick events against the human kicks; today against the reset.
  - **The snare bar** (as before): the snare events with the reset against the high-band events, chosen, mean up and no track down by more than 0.02; read against the high-band events as on the chip and through the same memory.
  - **The kick bar:** with the reset against today on the kick events, chosen: mean not down and no track down by more than 0.02.
- **L3, L4, L6:** with a port only (the owner's decision, after L5).

**Sized by average run lengths (2026-12-07, the snare review; §9 "The snare review's fixes"):** h = 29 came from the fill bound alone.
- At the tested slots' measured rates it gives a mean per-review family-wise false-alarm probability of 0.173.
- The ARL rule (`cusum_arl.py`: the integer CUSUM's exact Markov chain, Sidak over the slots, 5% per review) gives h = 38. The detection at p 0.46 then takes 27.7 cycles, not 19.9.
- At 38 the reset fires 3 times on the verdict's stream, each a loss, and never on techno-dub-groove.
- techno-minimal-emotion's reset is a false alarm: false-positive events on the downbeat slot, with no human snare there.
- A per-slot null rate (analytic) and PPM-Decay (Harrison et al. 2020) don't change the trade-off. Neither is built.
- The reset stays a reference.

**Result (2026-12-06, §9, "The section reset on a new slot"):** every test layer passed; L5 misses the snare bar (0.286 chosen, 7 tracks down) and doesn't hurt the kicks (+0.006). On techno-dub-groove it fires 21 s into the backbeat, too late; on the chip's irregular cycles the backbeat hits 12 of 26 cycles in 45–65 s, and the cycles are fewer than the beats. It stays offline.

### 4.8 S5: phase synchrony (new; Large & Jones 1999, B-Keeper)

**Built on the chips, reported only (2026-12-24; roadmap part A).**
- **Where:** `blinky-things/audio/Synchrony.h`, fed by `RhythmSignals::onFrame` at each un-biased kick event. `PatternLockSignal::foldOffset` gives the event's signed offset from the nearest bin the tracker's fold predicts (the pattern lock's reference bins). It looks over the cycle in force and the one either side, and it is causal: an event just before a report is placed on the cycle that is ending. A tie goes to the earlier position.
- **Outputs:** stream `sy` and `dph` (null until an event was placed); harness columns `sync` and `sync_dph`. `--s5-dump` writes every placed event (frame, sync, dph, own offset), and every frame checks the range.
- **Cost:** 12 B; `sizeof(RhythmSignals)` is 3688 B.
- **Tests:**
  - Known answers in `tests/unit/test_rhythm_signals.cpp`: the cap (an uncapped copy fails it), +40 ms, beyond the clamp, uniform offsets at 469 and 300 ms, no clock, and RhythmSignals with and without a fold.
  - `foldOffset`'s known answers in `test_pattern_lock_signal.cpp`, with PL_MUTANT 32 (this cycle only) and 33 (the signal's bins) caught.
  - L2 and R3 in `tests/tracker/test_synchrony_harness.py`. On A1–A13 and the scenarios, every existing output is byte-identical to staging (L4).
- **The L3 parity against the Python reference is not run:** the C++ is the one implementation (owner, 2026-12-09), and its known answers replace it.
- **L5 (2026-12-24; host, the 18 reviews, exact bar null, unlabelled repeats don't-care, 4 s windows from 10 s; report only, no gate).** Each signal is read at a window's start; the target is whether the lock beats chance in that window (PL_w > 0). On those windows the lock is lost 13–21% of the time.

  | signal | K_gate's lock: pooled AUROC | within-track +/− | fold's lock: pooled AUROC | within-track +/− |
  |---|---|---|---|---|
  | S5 `sync` | 0.564 | **13/4** of 17 | 0.576 | 11/7 |
  | S5 abs(`dph`) | 0.445 | 4/13 | 0.474 | 8/10 |
  | `repPred` | 0.573 | 9/8 | 0.670 | 9/8 of 17 |
  | Q | **0.704** | 10/7 | 0.686 | **13/5** |
  | fold peakiness | 0.694 | 9/8 | **0.693** | 12/6 |

  - **S5 is weak alone but new information.** Within tracks it agrees in sign with K_gate's lock most often (13/4), while its pooled AUROC is the lowest of the positive signals.
  - **It is nearly independent of the others** (per-track Spearman, median: Q 0.01, peakiness −0.04, `repPred` 0.15). So what it adds is for part C's combination to show.
  - **abs(`dph`) runs backwards** (larger offsets in kept windows): the running offset is a steady bias (−3 to −20 ms on the locked tracks, D3), not a failure signal.
  - **Q's within-track signs against the lock (10/7, 13/5) are far below its 13/0 against T3 (§9, "4a").** The bar null and the 4 s windows are a harder target than T3.

**Why:** phase is the largest loss (§9), and no current signal measures it.

**Design:**
- For each kick event, Δ = signed time from the nearest predicted kick position (the fold's peaks ≥ 0.5, placed by the current phase and period), clamped to ±100 ms.
- Synchrony, the Large & Jones update in time units: s ← s − η(s − cos(π·Δ/100 ms)), capped at 0.95. η starts at 0.2 (Large & Palmer's focus rate).
- A second average gives the **mean signed Δ** (ms): a running estimate of the phase bias, which D3 and phase 4 need.
- s changes only on events. Missed predictions are S3's job, so the two don't double-count.
- **Reported:** `sync`, `dPhaseMs`.
- **Cost:** about 16 B.

**Test plan:**
- **L1:**
  - events exactly at predicted positions: s rises to the 0.95 cap and stays there;
  - all events +40 ms: s settles at cos(0.4π) ≈ 0.31 and `dPhaseMs` at +40 ± 1;
  - events uniformly random: s settles at the closed form −(1 − 200 ms / D) for predicted positions D apart: within ±100 ms the clamped cosine averages 0, and every event beyond that counts −1. That is −0.57 at D = 469 ms (128 BPM, four-on-the-floor). The test checks within ±0.05 over 1000 events, at two spacings;
  - no events: s and `dPhaseMs` hold. Synchrony keeps no clock, so after any gap the next update depends only on the last state. Through `run_signals`, across a 10 s gap in the kicks, the first update continues exactly from the state before it; a variant that leaks toward 0 with time fails.
- **L2:**
  - A1: `sync` ≥ 0.9 after lock;
  - A7: `dPhaseMs` moves toward +40 ms when the kicks move, until the tracker's phase follows them. That takes a few events, so at η 0.2 it reaches only part of the step (≥ +10 ms within 1.5 s). It sees the tracker's overshoot as a negative excursion and is back within 8 ms of its earlier level before the section ends. "Moves by +40 ms while the displacement lasts" assumed a tracker that doesn't follow; the raw per-event Δ does show the full 40 ms on the first events (`test_synchrony_sees_displaced_kicks_and_the_tracker_realigns`);
  - A3: holds through the breakdown (no update in the silence; the first update after continues from the last state).
- **L3:** identical to the reference within 1e-5 on A1–A10 and the 11 tracks.
- **L5:** AUROC and per-track signs against T2 and T3. It is expected to be the best predictor of T3 among the new signals, since it measures the loss T3 is most sensitive to.
- **Mutation:** a variant that uses the biased picks must fail the R3 test of §4.4 (it shares the event input); one without the cap (a mutated copy of `Synchrony`) must fail the cap test.

### 4.9 S4: novelty (lowest priority)

**Design:** unchanged. `repPred` below its 8 s average by 0.3 for 2 cycles, with kick events present, fires a partial reset of S3. Reported only.

**Test plan:**
- **L1:** existing novelty test.
- **L2** (reference, `test_phase2_harness.py`):
  - fires within 2 bars of the change on A4;
  - **does not fire** on A5 (fills) or A10 (drops).
- **L5:** event rate per track, reported; no truth to judge it against (§9).
- Not built on the chip unless A4/A5 pass and the owner wants it.

### 4.10 Fold peakiness (export an existing quantity)

**Design:** 1 − mean of the normalized PLP pattern, computed at each analysis. Phase 1 found it the best existing predictor of T3 within tracks (8 of 9).

**Test plan:**
- **L1:** flat pattern → 0; a single spike → 1 − 1/len; two equal spikes → 1 − 2/len; the same for a pattern scaled below 1 (the max normalizes). Mutation: 1 − mean without the max fails the scaled case.
- **L3:** the firmware samples peakiness at each PLP analysis (the start of the cycle it predicts), not at the pattern dump's wrap. So "equals the pattern-dump value" doesn't hold by design. L3 compares against a reference evaluated at the same analysis instants.
- **L4:** the existing columns are unchanged.
- **L5:** already measured (§9); re-measured with the rest after §4.0's scorer tests.

### 4.11 Trust Q (phase 4a)

**Design:** formed only from signals that earned a vote in L5. Failure flags pull it down at once; support rises slowly (a time constant starting at 2 s). Monotone maps are fitted on the reviews, leave one track out.

**Test plan:**
- **L1:**
  - an immediate fall when any voting failure flag drops;
  - the rise time constant is right within 10%;
  - bounded to [0, 1].
- **L5:**
  - leave-one-track-out AUROC of Q, against each component alone;
  - Q must beat its best component within tracks, or it isn't worth combining;
  - the leave-one-track-out loop (`trust_study.loto_q`) has a leak test like snare stage A's. On tracks that a monotone map can only learn from themselves, every held-out AUROC is exactly 0.5; a loop that fits on all tracks scores above 0.54 on every track (`test_trust.py`).
- **L7:**
  - generators gating on Q vs `rhythmStrength`: beat-synced effects drop in windows where T1 or T3 fail, and are kept where they pass;
  - per-track table;
  - camera check as the secondary review, with its delay budget.

#### The refit on the 18 reviews, judged by PL (§7 Next item 3; pre-registered 2026-12-09, before any number)

**Why:** the maps compiled into `RhythmSignals.h` (`PEAK_X/Y`, `REP_X/Y`) and `trustToGate`'s thresholds are the fit of 2026-12-03, on 11 reviews, before the known lag, the tracker's own cycles and #422's PAV fix (tied x pooled). The owner's measure is now the pattern lock (§4.26), so the refit is judged by whether Q predicts where the lock is lost.

**Method (`trust_study.py`, tracker-study mode `trust`):**
- **Windows:** trust_study's, unchanged (4 s, 1 s hop after warm-up, the tracker's own cycles at the known lag), on every complete review at run time (18 at corpus 91fcacb).
- **The lock per window:** the fold's PL_w = F_w − F0_w at h = 1, exactly §4.26's (anchors = the human kicks and snares deduplicated, rot-16ths over 20 seeded draws, label breaks and reviewed markers as boundaries), on the same windows. Both readings, PL_f and PL_u. **The lock is lost in a window where PL_w ≤ 0** (no better than chance); kept where PL_w > 0; unscored windows are left out.
- **Three Qs, each the min of its two maps (peakiness at the cycle start, `repPred`), applied to the window inputs as trust_study does:**
  - **compiled:** the maps the chip runs, read from the header, through the firmware lookup;
  - **refit_T3:** the existing method on the 18 reviews: leave one track out, PAV with tied x pooled (#422), the label T3 ≥ 0.5;
  - **refit_PL:** the same method with the label PL_f,w > 0 (the lock itself).
- **Primary rows (2 per reading, Holm over the 2):** per track, the refit's within-track AUROC for the lock kept against lost, minus the compiled Q's; the mean over tracks with the paired bootstrap 95% interval and the two-sided sign-flip p (`verdict.summarize`). A row reads gain or loss only when PL_f and PL_u both decide it (`verdict.primary_reading`, §4.26's rule).
- **Secondary (never deciding):** each Q's pooled AUROC, low-quartile failure ratio and tracks +/− against the lock (both readings) and against T3; components alone; `rhythmStrength`. **What the trust feeds:** the beat gate (4a; `beatgatetrust` is off, so no LED changes today): at each generator's `rhythmStrength` open share (Water 0.3, Fire 0.5), the share of open windows whose lock is lost, for `rhythmStrength`, the compiled Q and each refit, with the matched Q thresholds (`trustToGate`'s knots).
- **Caveat stated in advance:** the compiled maps were fitted on 11 of the 18 reviews, so on those they are partly in-sample, which favours them; the refits are held out on every track.
- **Kept as a candidate.** The refit maps (all 18, 16 knots) are printed, not compiled. A refit changes `tq` and `beatTrust`, and the beat gate when `beatgatetrust` is on; it is a refit of fitted constants, not a correctness fix, so nothing on the chip changes without the owner.

### 4.12 D4: where is pattern prediction lost? (oracle substitution, as D1)

**Question:** when the tracker fails to predict the next cycle's kicks (T3), is it the timing (where each cycle starts and how long it is: period and phase) or the pattern content (where in the cycle it expects kicks, from the bass-flux fold)? Phase 1 suggests timing: T3 0.74 with the phase stable, 0.41 without. D4 measures it per track, offline, with no firmware change.

**Design (`tests/tracker/pattern_loss_study.py`, study `pattern_loss`):**
- A prediction is a list of cycles (start, length) and, for each, the kick times it expects. Each half comes from the tracker or from the review:

  | variant | cycles | expected kicks |
  |---|---|---|
  | today | the tracker's (pattern dump at each wrap) | the tracker's fold peaks |
  | O-timing | the human grid | the bass-flux fold on those cycles (today's evidence) |
  | O-pattern | the tracker's | the human kicks' pattern at those cycles |
  | both | the human grid | the human kicks' pattern (the ceiling with this pattern model) |

- **The human grid:** `track_grid` on the human kicks and snares (beat and origin). Its cycles last the tracker's own multiple of the beat at that moment (its period snapped to ×½, 1, 2 or 4), so O-timing replaces period and phase but keeps the tracker's choice of multiple. Variants at a fixed 4-beat bar (`*_bar`) show what that choice costs.
- **The bass-flux fold, emulated** (`fold_pattern`): `updatePlpAnalysis` on clamp(bassflux^1.25) from the frame dump: up to 12 epochs that fit in the 792-frame buffer, recency weights exp(−0.2k), Winsorized from 4 epochs, the CV blend toward the fold mean, min-max normalized, one bin per frame; peaks ≥ 0.5 as the tracker's. A `refold` column runs it on the tracker's own cycles and must come out near today, or O-timing isn't the tracker's evidence.
- **The human pattern** (`repetition_predictions`): S3's section memory (`phase2_study.section_memory`, no forgetting, as phase 0 found best) over the human kicks at the given cycles, learned from the whole label history (the scored hits start after warm-up, as the fold reads its whole buffer). Each cycle is predicted from the counts **before** it. A cycle whose collection window runs past the next cycle's start isn't learned: the tracker's cycles overlap after a backward phase correction, and learning one would put hits after the next start into the next prediction. The hit probabilities are min-max normalized and read as the tracker reads its fold (peaks ≥ 0.5), so the oracle swaps only the content, not the reading. The first CI run read p absolutely (bins with p ≥ 0.4). That reading abstains where the human pattern doesn't fit the cycle (a syncopated kick in beat-long cycles), while the tracker's reading always predicts its strongest bins. It put "both" at 0.00 on dubstep and dnb-energetic, below O-timing, so it compared readings, not contents.
- **Scoring:** T3 with the validated scorer (`confidence_study.t3_windows`, factored out of `score_windows` with no change): ±50 ms one-to-one, at the known lag (the per-track offset search until 2026-12-05, now a cross-check reported per variant). Every variant is averaged over the same windows: those inside the tracker's span that hold at least one human kick (for snares, a snare). A window without kicks only counts false predictions, and which variants predict in a breakdown differs, so a variant-dependent set would compare them on different music. So D4's today is phase 1's T3 without the kickless windows, and higher where the tracker predicts through breakdowns. `analyze()` refuses to report if its today differs from `confidence_study`'s T3 on the same run.
- **Snares (T3s):** O-pattern and both with the human snares. Today's tracker predicts no snares, so there is no today or O-timing for them.
- **Pooled numbers** (means, dominance counts) leave out tracks whose human grid fits below 0.95 (`track_grid`'s share of hits within 12 ms of its 16th grid, §6). All tracks stay in the per-track tables, with an all-tracks mean beside the pooled one.
- **Which loss dominates, per track:** the oracle that recovers more T3 from today (gain timing = O-timing − today, gain pattern = O-pattern − today), by more than 0.05. It is "neither" unless the better oracle itself recovers more than 0.05 (an oracle that does worse than today doesn't make the other dominate), and "mixed" when the two are within 0.05. The ceiling view (both − O-pattern, both − O-timing) is reported beside it.
- **What D4's numbers rest on:** `t3_windows` (§4.0 L0: perfect, shifted and wrong-period trackers, the offset search; plus D4's own cases below), S3's repetition counts (`repetition.py`, S3's L1; D4's own causal loop over them), `track_grid` (D4's L0 below), and `confidence_study.detection_lag` (§4.0 L0). Not `evaluate()` or the vote rule. The run's lag moves the tracker's cycles to the label clock, and since 2026-12-05 T3 is scored at it: a test shows D4's today fall to 0 with the lag 60 ms wrong (until then the offset search absorbed it, and the test showed it unchanged).

**Decision rule:**
- Timing dominates on most tracks: phase stability (4f) and the period (item 8) come before snares in the pattern (§7, "Next, pattern first").
- Pattern content dominates: better evidence (the verifier, kick events) comes first.
- O-timing near both: today's evidence is enough once the timing is right.

**Test plan** (`tests/tracker/test_pattern_loss_study.py`):
- **L0, the oracles on known answers** (synthetic cycles, bass-flux frames and hits, no harness):
  - a perfect click track: every variant > 0.97, dominant "neither", offsets within 6 ms (the fold variants within one frame late);
  - a breakbeat at 174 BPM (a fractional 86.2-frame bar): every variant > 0.95;
  - cycles 60 ms late with the right pattern: today < 0.03 while O-timing, O-pattern and both > 0.97; the offset search (the cross-check) reports 60 ± 6 ms for today. Until 2026-12-05 the search absorbed it (today > 0.97);
  - cycles whose start wanders ±120 ms with the right pattern: today < 0.7, O-timing and both > 0.97, O-pattern < 0.8, dominant "timing";
  - breakbeat kicks with a bass line on every beat as the evidence, exact bars: today, refold and O-timing = 1/3 (4 predicted, 2 kicks, 1 match), O-pattern and both > 0.97, dominant "pattern";
  - a wrong period (1.5 beats): today 0.4, O-timing and both > 0.97, O-pattern 2/3 (derivations in the tests);
  - backbeat snares: 2/3 at beat-long cycles, 1 at the bar; kicks at random 16ths (p 0.3): both below 0.5, the bound for any causal prediction (precision 0.3, so F ≤ 0.46);
  - the timing helpers (snap to a multiple, grid cycles stay on the grid) and the dominance rule.
- **L0, causality:** on overlapping cycles (starts wandering ±0.1 s), each cycle's human pattern and fold are unchanged when every hit from its start on is removed (the unmodified `section_memory`, which learns overlapping cycles, is a must-fail mutant); the oracles learn the warm-up (the first scored bar is predicted); the fold at a cycle start sees no evidence that begins at that start; the first breakbeat bar after four-on-the-floor is predicted as four-on-the-floor; an every-other-cycle bin is predicted every cycle whichever cycle came first.
- **L0, the windows:** in a 20 s breakdown where the tracker keeps predicting, every variant is averaged over the windows holding kicks, and today there is above its all-window mean.
- **L0, same content, same score:** when the fold's evidence is exactly the human kicks, O-timing and both score alike on the same cycles, even where the pattern doesn't fit the cycle (half-time kicks in beat-long cycles: F 2/5 for both).
- **L0, the scorer path:** `analyze()`'s today equals `confidence_study`'s T3 on harness-style rows with a 30 ms lag, and a wrong today makes it raise; the lag-error test above.
- **L0, the human grid:** `track_grid` recovers the synthetic beat within 0.1% and its origin on a beat within 5 ms on A1, A5, A6 and A10. It needs `blinky_scoring.adtof_refine`, which the corpus pin predates, so in PR validation it is skipped while that module is absent (a `skipif` on the module, so it runs once the pin moves). `tracker-study.yml`'s test gate runs it on corpus main, where nothing may skip.
- **L2, the harness on synthetic audio:**
  - A1: both and both-bar > 0.95, O-timing > 0.9, refold within 0.05 of today;
  - A1: the emulated fold's main peak within 1.5 frames of the dumped pattern's in ≥ 90% of cycles after warm-up;
  - A5 (breakbeat with a fill every 8 bars) and A6 (half-time): both-bar at the derived ceilings (A5 kicks 44/46, snares 32/39; A6 1 and 1) within 0.04;
  - A7 (kicks 40 ms late for 16 bars): both-bar > 0.9, O-timing ≥ today − 0.02.
- **Mutation (§3.3), kept as parametrized must-fail cases:** the cycles left on the harness clock (latency dropped); a pattern oracle that predicts each cycle from its own hits (peeking); an off-by-one slot index; the first run's absolute reading of the human pattern (it fails the same-content check); learning overlapping cycles (it fails the causality check); training only on the scored hits (it misses the first scored bar).
- **The test gate:** every `tracker-study.yml` run first runs the whole `tests/tracker` suite with the harness, always on corpus main (then the corpus goes back to what the study reads), and the tracker's C++ unit tests. Any failure or skip fails the job before a study runs.
- **L5:** per track: T1, today, refold, O-timing, O-pattern, both, the bar variants, the gains and the dominant loss; snares; the tracker's multiples and the offsets.

### 4.13 M1: the ceiling decomposition (labels only)

**Question:** even the human labels predict the next bar's kicks only to `repPred` ≈ 0.7 (phase 0, §9). How much of the gap to 1.0 is two-bar patterns folded on one bar, and how much is fills? Where in the phrase do the bars that break the section's pattern fall? M1 decides the two-bar memory (§4.18) and phrase position (§4.21). Research §4.0, §1 ("the ceiling").

**Design (offline, the human labels only; no harness, no firmware):**
- Input: the human kicks and snares of each complete review, at the human bar, as phase 0.
- Predictors, each S3's section memory (`phase2_study.section_memory`, no forgetting, as phase 0 found best), each predicting the next bar from past bars only:
  - **P1:** cycles of 1 bar (phase 0's setting);
  - **P2, P4:** cycles of 2 and 4 bars, so bar n + 1 is predicted from bars n − 1, n − 3, … (P2) or n − 3, n − 7, … (P4);
  - **PS, a bar-sequence model:** the track's bars clustered online into at most 4 stored patterns (Dixon's k = 4, research §2.2), and a 4 × 4 count table of which stored bar follows which (candidate 3's table form).
- **Phrase position:** bar index mod 8 and mod 16, counted from the first downbeat of each section. A bar "breaks" the section's pattern when P1's prediction of it scores F < 0.5 (T3's fail mark). Reported: the share of breaks at each phrase position.
- **Section starts come only from the owner's reviewed markers** (`sections_reviewed: true`, §4.20). The phrase part waits for them. Seeds may exercise the code path, never give a result.
- **Scores:** per predicted bar, kick F at ±50 ms (T3's matching, no offset search: the labels share one clock) and `repPred`; the same for snares. Also P1 and P2 at horizons 1, 2 and 4 bars (§6 extensions).

**What it decides (proposed bars; the owner may change them):**
- **The two-bar memory (§4.18) is built** only if P2 or PS beats P1 by more than 0.05 F (D4's margin) on at least one track, and the tracks where it does are named.
- **Phrase position (§4.21a) is built** only if breaks concentrate in the last bar of a phrase: at least twice the uniform share (1/8 for bar 8, 1/16 for bar 16; the same ratio as §6's low-quartile bar) on most tracks. Tracks with fewer than 4 breaks are reported, not counted: research §5 warns there are few phrase events per track, so M1 may not decide this on its own.

**Test plan** (L0 only: M1 is a measurement tool on labels, so its known answers are synthetic labels):
- **L0, known answers:**
  - a steady one-bar pattern for 64 bars: P1 = P2 = P4 = PS = 1 after warm-up; no breaks;
  - A11's two-bar pattern as labels (bar 2 moves a kick from step 10 to 3 and adds a snare pickup): P2, P4 and PS = 1 after warm-up; P1 below 1, at the value derived in the test from the one moved kick and the pickup;
  - a one-bar fill every 8 bars: every break at phrase position 7 (mod 8), and at 7 and 15 (mod 16);
  - a fill every 7 bars: breaks spread over the positions, the share at position 7 near 1/8, so the bar is not met;
  - a section marker moved one bar later: the break histogram shifts by one position;
  - an extra bar before a section (producers add them; Rocha 2013): the count restarts at the marker, so the histogram doesn't move;
  - PS on the sequence A B A C repeating: after B and after C it predicts A with p → 1; after A, B and C at 0.5 each;
  - **causality:** shuffling the bars after bar n doesn't change any prediction up to bar n + 1.
- **L0 regression:** on the current complete reviews, P1's `repPred` equals the `repetition_labels` study's no-forgetting value per class within 0.01.
- **Mutation:**
  - P2 that ignores its cycle length (folds at 1 bar) fails the A11 case;
  - phrase position counted from the track start, not the marker, fails the moved-marker and extra-bar cases;
  - a 1-based phrase index fails the fill-every-8 case;
  - PS that sees the bar it predicts fails the causality case.
- **L5:** the per-track table (P1, P2, P4, PS; the break histogram) on the complete reviews, after §7 items 1 and 2. No fitting.

**As built (2026-12-04; `tests/tracker/ceiling_study.py`, study `ceiling`; tests `test_ceiling_study.py`).** Choices the design left open, each covered by a test:
- **Reading a probability as hits:** a predicted hit is a local maximum of the hit probability at or above 0.4 (D4's peak rule on p itself, not min-max normalized: there is no tracker reading to mirror here). Not 0.5: a bin hit every other bar sits within one count of 0.5 (0.5, or 0.5 − 0.5/(n + 1)), and at 0.5 it was predicted in alternate bars in lockstep with the pattern. The first CI run (tracker-study 47391919547, discarded) read a dubstep kick on every other grid bar as P1 F 0.04 that way, where the same kick one bar later reads near 1. At 0.4 it is predicted in every bar from the 5th seen, whichever bar came first (a test runs both phases; 0.5 is its must-fail mutant). With A11's kicks P1 then predicts both moved kicks in every bar: 6/7 per bar (snares 0.9), derived in the test from the counts.
- **Which bars are scored:** from phase 0's warm-up (the 5th bar with hits, never before P4 has seen a whole cycle), every bar holding a hit, plus one-bar drop-outs (an empty bar with hits either side: everything predicted is missed, F 0). Breakdowns and the empty bar after the music ends are not scored. Every predictor is scored on the same bars.
- **Matching:** predictions and hits are matched once over the track, one to one (T3's rule), so a kick just across a bar line still meets its prediction; a pair counts in its prediction's bar.
- **P2, P4:** S3's `Repetition` on 2- and 4-bar cycles, whose bin count is S3's `n_bins` of the cycle; a bar's bins are its slot's share. The memory at bar n is the counts after every cycle that ended by then (a test checks it equals `phase2_study.section_memory` on the same cycles).
- **PS:** online clustering: a bar joins the stored pattern it matches best (F at ±1 bin against the pattern's predicted bins) and founds a new one below F 0.8 while fewer than 4 are stored; the table row carries a Jeffreys 0.5 per cell over the stored patterns; S3's silence clock governs learning. PS has no Beta counts for the next bar, so it reports F and Brier, not repPred.
- **Horizons:** bar T from the memory at bar T − h + 1, on the bars every horizon reaches from a warmed memory.
- **Phrase position:** markers come through the corpus's reader (`blinky_scoring.sections.reviewed_starts`, §4.20); the count restarts at every reviewed marker (in the corpus format every marker is a phrase boundary, typed or not); the bars are re-phased to start on the first marker's beat (`track_grid`'s origin is a beat, not necessarily the reviewer's downbeat), and markers more than an eighth of a bar off a bar line are counted in the table.
- **Mutation checks as run:** "phrase position counted from the track start" is the anchor fixed at the track's first bar; "a 1-based phrase index" is the position shifted by one and wrapped into the 8 positions (unwrapped it would index past the histogram).

### 4.14 M2: swing offsets per track (labels only)

**Question:** do the human off-16th hits sit late enough off the straight grid to put hits in the wrong slot? Measured swing in groove music is about 9–40 ms (Senn 2016, Danielsen 2023; research §2.3), 1–2.5 frames: inside T3's ±50 ms and inside a 16th slot (about 113 ms at 133 BPM), except triplet swing, which moves an off-16th a third of a slot. No peer-reviewed swing measurement exists for garage, amapiano or afrobeat. M2 decides swing-aware slots (§4.22).

**Design (offline, labels only):**
- The 16th grid from `track_grid` (beat and origin) on each review's kicks and snares.
- Each hit goes to its nearest 16th position. Per track: the median offset of the hits on off-16ths (odd positions), the same for on-16ths (even positions) as the control, their difference, the counts, and the IQR.
- **Every track is reported, including those whose straight-grid fit is low.** A swung track fits a straight 16th grid poorly by construction, so leaving out low-fit tracks (as pooled numbers do, §6) would hide the effect M2 looks for. A track whose on-16th median is more than one frame off zero is flagged: its grid origin is suspect.

**What it decides:** swing-aware slots are built only if some track's off-16th offset, less its on-16th offset, is above about 25 ms (research §4.1, candidate 9), with at least 20 off-16th hits (proposed).

**Test plan:**
- **L0, known answers** (synthetic hit lists):
  - straight 16ths: both medians 0 ± 1 ms;
  - off-16ths delayed 30 ms: off median 30 ± 1 ms, on median 0;
  - triplet swing at 128 BPM: the off-16th lands at 2/3 of the 8th, 39 ms late (156 against 117 ms; derived): 39 ± 1 ms;
  - uniform jitter of ±10 ms on top: medians within 2 ms (over 200 hits or more);
  - the grid origin 20 ms off: both medians 20, difference 0, and the track flagged;
  - 10% of off-16th hits at +50 ms on a straight track: the median stays within 2 ms of 0;
  - a hit at 0.49 of a 16th from a position goes to that position, deterministically.
- **Mutation:** hits assigned to the nearest 8th fail the 30 ms case; the mean in place of the median fails the outlier case; no on-16th control fails the origin case.
- **L5:** the per-track table on the complete reviews.

**As built (2026-12-04; `tests/tracker/swing_study.py`, study `swing`; tests `test_swing_study.py`).**
- **Found while testing: `track_grid` can hide swing.** It fits a straight 16th grid, and swung off-16ths sit near a 16th-triplet grid. On a synthetic groove (breakbeat kicks and backbeat snares, plus a kick on step 11 and a ghost snare on 15 swung 30 ms) it chose 192 BPM for 128 with a perfect fit, and the swing read about 0. So M2 checks the tempo first (`swing_grid`): swing never moves the beats, where EDM's kicks and snares sit, so the grid is kept unless 2/3 or 3/2 of its tempo puts at least 5% more of the hits within 12 ms of a beat grid; every tempo, `track_grid`'s included, is scored at the origin found for it (the straight hits' 16th phase, then the 16th of the beat holding the most hits), and the winner's origin is used. The first version scored `track_grid`'s tempo at `track_grid`'s own origin; the PR review found that origin is not always on the beat phase holding the most hits (on 4 reviewed tracks it held about a quarter of the hits against 0.56–0.79), so wrong tempos won there. The table reports how many 16ths the origin moved from `track_grid`'s: an odd shift means `track_grid`'s off-16ths were the on-16ths. (A `track_grid` origin off the downbeat moves M1's and D4's bar lines by that much too; their bars still repeat with the pattern.) `track_grid` itself was fixed in blinky-corpus#57 (§9, "The human grid fixed"): its beats are now the 16th phase holding the most onsets, so the shift is 0 on every review. An end-to-end test (`track_grid`, the check, the offsets) recovers 0, 20, 30 and 39 ms within 2 ms.
- **The limit, stated, and settled since blinky-corpus#57:** with every beat's last 16th swung to the triplet, the hits fit the true and the 3/2 tempo's beats equally, so the beats can't settle it and `swing_grid` keeps what it is given. The bar can: the pattern repeats every 4 true beats, which is 6 beats at 3/2 the tempo. `track_grid` now checks that (`three_halves`: 3/2 or 2/3 of the fitted tempo where the hits repeat at that tempo's bar by 0.2 more), gives 128 on that case, and M2 reads the 39 ms (test). The study still prints the corpus manifest's tempo beside the grid's.
- **`beat_origin` counts onsets** (a kick and a clap together once), as `track_grid` does since #57: counting hits put edm-trap-electro's beat on its kick-and-clap unison (known answer and mutant in `test_swing_study`).
- **Beside the plan's numbers:** the median offset at each of the four 16ths of the beat, so 8th-note swing (the "and" late: position 2, inside the even-position control) shows too.
- **Assignment:** floor(x + 1/2), so exact halves go up on every platform (`np.round` rounds them to even).

### 4.15 M3: ducking after kicks against bass notes (labels and the frame dump)

**Question:** in much EDM the bass and pads duck under each kick (sidechain compression), and a bass note does not duck itself. Does the level dip 30–300 ms after an event tell human kicks from bass-only events? No detector is published: one paper describes kick-keyed pumping qualitatively (Brøvig-Hanssen 2020) and gives no ms, dB or time constants (research §2.4; literature §1.4). We have the kick truth to measure it. M3 decides the pumping index (§4.19).

**Design (offline; the harness's frame dump, no firmware change):**
- Events: the un-biased kick-band events (§4.4). Classes:
  - **K:** within ±50 ms of a human kick, after the clock alignment of §4.0;
  - **B:** matching no human kick (bass-only; plentiful where kick-event precision is 0.31–0.49, §9).
- Per event and per band, the **dip**: the band's level over the 100 ms before the event (a start value), less the minimum of its sustained level 30–300 ms after, in dB (so a track's loudness cancels).
  - "Sustained" means a short minimum filter over the band level, so the kick's own transient in the low band doesn't count as level. Its length is fixed on the synthetic scenario A12p below, never on the reviews.
  - Bands: the frame dump's bands covering about 60–250 Hz (low) and a pad band above the kick's energy (mid), named in the study before the run. The pad band is expected to be the cleaner cue, since the kick has little energy there.
- Score: within-track AUROC of the dip, K against B, per band; per-track signs; pooled.

**What it decides (proposed):** the pumping index (§4.19) is built only if K dips more than B (AUROC > 0.5) on at least two-thirds of the tracks that have both classes, with the per-track AUROC reported on reggaeton, dnb-liquid and amapiano, where the kick events need it most. Pumping is a production choice. A track without it should read near 0.5, and that is not a failure.

**Test plan:**
- **L0** (synthetic band levels, no audio):
  - a 6 dB dip 50–250 ms after each K event and none after B: AUROC 1;
  - no dips: AUROC 0.5 within the sampling spread the test computes;
  - dips after both: 0.5;
  - a decay that starts before the event: no dip counted (the baseline ends at the event);
  - a 30 ms detection lag between the clocks, recovered as in §4.0: the classes are right.
- **L2** (synthetic audio):
  - **A12p, new:** A12 plus a sustained pad, with the pad and bass ducked by a kick-keyed gain envelope. Depth and release are set in the generator and listed in its truth file (no published values exist). Generator tests (as §3.2): byte-identical by seed; the pad's level dips after every kick by the set depth within 0.5 dB and not after bass notes; A12's own audio and truth unchanged.
  - A12p: AUROC ≥ 0.9 in the pad band.
  - A12 as it is: AUROC within 0.5 ± 0.1 (no sidechain, so no separation).
- **Mutation:** B defined as all events (K included) fails the AUROC 1 case; a baseline window that runs past the event fails the decay case; no lag alignment fails the lag case.
- **L5:** the per-track table.

**As built (2026-12-04; `tests/tracker/ducking_study.py`, study `ducking`; tests `test_ducking_study.py`; A12p in `synth.py`).** The dip as first written does not do what the plan asks, so it changed. In each case the plan's expectation stands and the definition was fixed to meet it:
- **The levels are pre-compressor.** The frame dump's bands are the compressed magnitudes, and the soft-knee compressor (instant attack, 2 s release) lowers every band after any loud frame: louder events (kicks) would read as ducking whatever the music does. The harness dump gains the same 11 bands' mean raw magnitude (`r0`–`r10`, `getPreWhitenMagnitudes`; a harness change, no firmware change). Low = FFT bins 1–4 (about 60–280 Hz), pad = bins 7–19 (about 410–1220 Hz).
- **"Base level less the minimum 30–300 ms after" separates kicks from bass notes without any sidechain.** Emulated on A12 (the frame analysis in numpy, events at the truth times), it gave AUROC 0.7–0.8: it read the bass line's own decay after a kick, the next kick's duck inside a bass note's 300 ms, and the frame analysis's beating (a 55 Hz note in 62.5 Hz bins of 16 ms frames swings its band level by 20 dB at 7.5 Hz) as dips. A12's L2 expectation (0.5 ± 0.1) fails by design with it.
- **The dip as built:** pre = the median level over the 100 ms before the event (frames ending at or before it); the window runs from 30 ms after the event to the next event or 300 ms; S = a 3-frame running median over the window (the "sustained" level: a minimum filter, as first written, keeps exactly the one-frame nulls that need removing; a median removes those and the kick's transient alike); trough = the minimum of S before the window's last 96 ms; late = the median of S over the last 96 ms; **dip = max(0, min(pre, late) − trough)**: the level falls below where it was and where it returns. Emulated: A12 0.55–0.57, A12p 1.0 in the pad band. The constants (3 frames, 96 ms) were set on A12p and A12, never on the reviews. An event whose next event follows within about 130 ms has no room for a trough and a return and is not scored; the table counts them.
- **The decay case:** a decay that started before the event and continues gives no dip (no return). The plan's must-fail "baseline that runs past the event" can't fail that case under the return rule (a later baseline only raises pre, and min(pre, late) takes late). It fails the case that rule protects instead: an event inside an earlier kick's duck that releases after it. Correct: no dip; with the baseline taken over the window too, the release reads as a 1.6 dB dip.
- **The AUROC-1 case** (a 6 dB dip 50–250 ms after each K event, none after B) gives AUROC 1, but reads the dip as about 3 dB, since the return reaches the last 96 ms only partly: the dip is a separation score, not a depth estimate. A duck that has returned before the last 96 ms reads 6.0 dB (a separate test).
- **The lag case:** the 30 ms lag is recovered by blinky_scoring's lag search (`lag.estimate_lag`, what `score_drums` runs) on the events against the kicks. With a 30 ms lag and ±50 ms classes the unaligned mutant still classes plain events right, so the case adds a bass pickup 70 ms before every other kick: unaligned it sits 40 ms from its kick and passes for one.
- **The decision** counts tracks with at least 10 scored events of each class (proposed); it is applied to the pad band, the low band reported beside.
- **A12p:** A12 plus an A-major triad pad (440, 554, 659 Hz), the pad and the bass multiplied by a kick-keyed gain: −6 dB over 5 ms, held 60 ms, back linearly in dB over 150 ms (in its truth, `sidechain`). Its builder with depth 0 and no pad renders A12 bit for bit.

### 4.16 The hi-hat grid (tatum) as period evidence (owner answer 4; §7 item 5; designed 2026-12-06)

**Why:** D1 found the period decision to be the bottleneck. Given perfect kicks, it still picks wrong periods on syncopated material. Kicks with snares fix the drum & bass periods but break trap and amapiano (§9). The tatum, the fastest regular pulse (usually hats on 8ths or 16ths), stays regular when the kick is syncopated, and a beat is a small whole number of tatums (research §2.1). S2's high-band vote already raises its tempo flag (firmware T1 AUROC 0.66 → 0.70, §9).

**Owner (2026-12-04, 2026-12-06):** test whether it helps the full system as a signal, reported only. Hats stay non-targets: nothing scores against hats. **It is judged by T3 and T3s** through a harness-only what-if, with T1 as the diagnostic. Pattern, not tempo.

**Not a "Don't retry" item.** The band-specific epoch fold that regressed 8–10 of 18 tracks (`AUDIO_ARCHITECTURE.md`) replaced the fold's source. Here the high band only marks period candidates. The fold stays on bass flux.

#### What the published methods say (read for this design, 2026-12-06)

[V] read in full; [U] abstract only. Klapuri 2006 was read as the authors' in-press preprint.

- **Klapuri, Eronen & Astola, IEEE TASLP 14(1), 2006** [V]:
  - Tatum, tactus and measure are estimated jointly by an HMM over comb-filter periodicities of four accent channels (lags up to 4 s). Priors are lognormal: tatum 0.18 s (shape 0.39), tactus 0.55 s (0.28), measure 2.1 s (0.26).
  - **The tatum comes from the spectrum of the periodicity function**, because "every other pulse period is an integer multiple of the tatum": the tatum is the fastest pulse whose multiples explain the rest.
  - The tactus/tatum relation g(x) is a mixture of Gaussians at integer ratios 1–9 (variance 0.3) favouring 2, 4 and 6, with 5 and 7 much less likely. Its weights are given only as a figure, set by hand.
  - **The relation is measured:** replacing g by a flat distribution drops the tactus from 73 to 68 (continuity required) and 80 to 75 (individual estimates), accept d/h, non-causal (their Table IV). It is the clearest published evidence that a tatum constraint helps the beat's metrical level.
  - Tatum accuracy (376 pieces, ±17.5%): causal 44% correct with continuity required, 57% accepting doubles and halves. **The stated failure:** the tatum alternates between the true value and double it.
- **Seppänen, Eronen & Hiipakka, ISMIR 2006** [V]:
  - Four band accents at 125 Hz, a causal ACF over 512 samples (4.1 s), a DCT periodicity summary, beat and tatum chosen jointly with lognormal priors and the same 9-component relation, favouring ratios 2, 4, 6 and 8 over 1, 3, 5 and 7. Fixed point, on phones.
  - No explicit 8th-against-16th rule. Tatum accuracy was never evaluated; beats were (192 songs, 60% continuity required).
- **Gouyon, Herrera & Cano, AES 22nd conf. 2002, and Gouyon's thesis 2005** [V]:
  - The tick (tatum) is the most frequent inter-onset interval divided by one of {1, 2, 3, 4, 6, 8, 9}, chosen by two-way mismatch against the IOI histogram.
  - 77% right on 1000 synthetic drum tracks, 86% on 57 real drum tracks, 56% on 112 polyphonic excerpts (25% multiples or related values).
  - **Swing:** at a 2:1 swing the straight 8th's interval is absent, and the tatum comes out at a third of the beat; above 2:1, a third or a quarter.
- **Dittmar, Pfleiderer & Müller, ISMIR 2015** [V]: swing ratios from picked onsets correlate with the truth at about 0.66, even with onset F about 0.93; from a log-lag autocorrelation of the cymbal signal at about 0.9. **The grid comes from the band's autocorrelation, not from picked onsets.**
- **Peeters, EURASIP 2007** [V]: scoring tempo candidates on periodicity at related ratios (meter templates) helps on some sets and hurts on others (Accuracy 1 about −10% on "songs" without templates, about +3% on ballroom and loops). Such a constraint is judged per track.
- **Seppänen, WASPAA 2001** [U]: a causal IOI-histogram "quantum" (shortest-note) estimator; no numbers reachable.
- **Not found:** a published result for hi-hat-band periodicity constraining the metrical level on EDM.

**What transfers, and where this design deviates:**
- From Seppänen 2006: a causal ACF over 4.1 s of one band's accent, fixed point, and the beat/tatum ratios 2, 4, 6, 8. **Deviations:** one band (2–8 kHz, the chip's existing high flux), not four. A filter on the tracker's existing candidates, not a joint argmax: the tracker keeps its own scoring, and the tatum only marks candidates.
- From Klapuri: the tatum is the **fastest** regular pulse, and ratio 3 stays allowed. **Deviation:** a hard ratio set instead of a soft g().
- From Gouyon: ratios 3 and 6 stay (swung and triplet hats move the tatum to a third of the beat).
- From Dittmar: the band's ACF, never the picked onsets (R3 too).

#### Design (reference first: `tests/tracker/tatum_ref.py`)

1. **Input:** `getHighFlux()` each spectral frame. It is the chip's 2–8 kHz half-wave flux per bin (bins 33–127, the high-band picker's signal, §9). **This is the evidence named for analysis:** the high band, not the ADTOF hat labels, which nothing here reads.
2. **Samples:** quantized to Q24 as the tempo ACF's (`SlidingAcf::quantize`). A value outside [0, 1] is an error, not a clamp.
3. **Window:** W = 256 frames (4.096 s), Seppänen's 512 samples at 125 Hz. Causal: τ at frame f reads frames f − 255 … f. Absent until the window is full.
4. **ACF:** the exact mean-subtracted lag sums of `SlidingAcf` (int64, as `centered()`), lags 0–21. Normalized unbiased, as the tempo refinement: r(L) = (C[L]/(n − L)) / (C[0]/n), in float32. Absent when C[0] < 1e-10 (silence or a constant).
5. **τ:**
   - the **shortest** lag L in 4–20 frames (a 16th at 187 BPM to an 8th at 94 BPM) where r has a local maximum (r(L) > r(L − 1), r(L) ≥ r(L + 1)) at or above the floor: the fastest regular pulse (Klapuri); *(changed 2026-12-07: and with harmonic support at 2τ and 4τ, "Review fix" below)*;
   - refined by the parabola through r(L − 1), r(L), r(L + 1) (offset clamped to ±0.5, as the tempo ACF's);
   - then refined again at the largest multiple m ≥ 2 with m·τ ≤ 20 that has its own local maximum within one lag of m·τ: that peak's parabola, divided by m. Integer lags sample a fractional period's peak coarsely, and the error divides by m. Derived on synthetic trains: −1.9% → −0.5% for 16ths at 174 BPM, −1.5% → +0.8% at 128 BPM.
   - **Why the shortest, not the largest, peak (found while designing):** on 16ths at 174 BPM (5.39 frames) the largest peak is at 3 sixteenths, 16.09 frames, because that multiple is nearly an integer lag and its peak is sharpest. Its vote lands at 1.5 beats, and H2 would then keep a ×1.5 period and drop the beat.
6. **The evidence floor R_FLOOR = 0.40.** Set on synthetic room noise (A9, seeds 0–4, the device level), never on the reviews. Its largest peak over every full window was 0.26–0.35 (0.35 on seed 1); the floor is the next multiple of 0.05 above it.
   - What it means on the scenarios (measured 2026-12-06, design only): A5, A6 and A8 (hats on 8ths) read τ on every frame once the window is full, within 1.5% of the 8th. A13h (16ths) reads τ within 1.2% of the 16th.
   - **A1 reads absent.** Its high band holds the kick clicks on the beats and the hats on the off-beats. That is a quarter-note hat, whose 8th peak reaches r ≈ 0.17, under the floor. The earlier expectation (τ at the 8th on A1) is replaced. Off-beat-only hats are common in house and techno, so the L5 reports the share of decisions with τ present per track.
7. **Reported quantities:**
   - `tatum`: τ in frames, or absent.
   - `tatumOk(P)`: P reduced by halving until it is at most 80 frames (so a held 2-beat cycle or a bar counts as its beat's family, R5), is k·τ for some k in {2, 3, 4, 6, 8}, within ±4% (T1's tolerance, cross-multiplied as `rhythm_ref.within`). Null when τ is absent.
   - The **tatum vote** v: τ doubled until it is at least 20 frames, so it sits in its beat's family by construction (τ = 7.31 → 29.25; 5.39 → 21.6; 14.63 → 29.25; 4.2 → 33.6).
   - `agree_t`: S2's agreement against today's decision g, with v added to the chip's five votes. It is undefined without kick events in the last 2 s, as `agree`. It is reported beside the unchanged `agree`.
8. **What each catches** (derived):
   - A ×1.5 period is 6 sixteenths or 3 eighths, an allowed ratio, so `tatumOk` can't reject it. The vote can, since ×1.5 is outside the tatum's ×2/×4 family.
   - A ×2.5 period (10 sixteenths, 5 eighths) fails `tatumOk`.
   - A13's kick train peaks at 1.5× or 2.5× the beat (§3.2), so both are needed.
   - **H2's risk:** a triplet tatum (swing, shuffle, 12/8; Gouyon's swing case) doubled lands at 4/3 of the beat, outside the beat's family, so H2 drops the right beat there. H1 keeps it (3τ). That is why the two are measured separately.
9. **The what-if (harness only).**
   - The harness reads the reference's τ per frame from a file (`--tatum=PATH`: one "sframe,tau" line per frame, on RhythmSignals' clock). The reference computes τ from the same harness's frame dump (`--frame-features-exact=1`, the float32 high flux).
   - `--tatum-filter=N`: bit 1 is **H1** (drop candidates that fail `tatumOk`), bit 2 is **H2** (keep only candidates in the vote's family); 3 is both. At each decision, after pass 1 has listed the candidates and before pass 2 scores any, the harness filters them by τ at the snapshot's frame. A dropped candidate is not scored.
   - **Abstain:** when τ is absent, or no candidate passes, every candidate is kept. A filter that left no candidate would freeze the period (the no-candidate path keeps the last one), a decision the tatum didn't make.
   - `--tatum-filter-dump=PATH`: one row per candidate (the frame, τ, the mode, the action (off, absent, abstain, filter), the period, multiplier, derived flag and keep).
   - **The hook:** `AudioTracker::setCandidateFilterHook`, under `BLINKY_HOST_HARNESS` like D1's oracle. Device code is untouched. Off by default. (As built, #339's `Firmware image vs base` read CHANGED: the nRF52840 image is identical and the ESP32-S3's differs. The likely cause, not verified, is the ESP32-S3 app descriptor's ELF hash, which covers the debug line tables the harness-only lines shifted. The box re-ran its hardware checks on both chips, and they passed.)
   - **Why the harness reads the reference's τ rather than a C++ tatum:** the L5 then measures the reference design itself. A chip port (only if the bar is met) must equal the reference (L3), and its L5 is re-run on the port's own τ.
   - **Why this is valid:** the high flux comes from the spectral front end, before any decision. The frame dump's high flux and frame clock with a filter on must equal the run with it off (an L2 test; the picks in the same dump do move with the decisions), so τ from the run with it off is τ for every run.
10. **Cost (derived; L6 measures it, only at a port):**
    - `SlidingAcf<256, 21, 1>`: a 257-sample Q24 ring (1028 B), 22 int64 lag sums (176 B), and the sum and counters, about **1.22 KB**. A uint16 ring would halve the ring, but its scale would saturate: the high flux reached 0.061 on synthetic A8, and a 2^20 scale saturates at 0.0625. So a smaller ring needs its own quantization analysis and its own reference.
    - CPU: two SMLALs per lag per frame (22 lags at the sliding table's ~14 cycles a lag, about 5 µs a frame on the 64 MHz M4); at each decision, the prefix sums and 22 normalizations in soft-float double (derived, about 20–40 µs every 100 ms).
    - **R6 on the nRF52840:** `rsBytes` is 3872 B today, and about 4048 B with the gated S3 change in flight (§4.25), leaving about 48 B. The tatum's ~1.22 KB does not fit (about 5.27 KB). The ESP32-S3 holds it. If the bar is met, the nRF52840 port's measured size is reported, and no other feature is trimmed for it (owner, 2026-12-06).
11. **Risks:** no hats (techno-deep's high band never reaches the event delta, §9); off-beat-only hats (absent, as A1); swung or shuffled hats (a triplet tatum, H2's risk); syncopated hat patterns; the tatum doubling (Klapuri's failure mode: harmless to both filters, since 2τ keeps the family and the ratios 2–8 cover a doubled tatum's beat at 2 or 4). On those the tatum must read absent, not wrong.

#### Test plan (every layer before any real-track number, R9)

- **L1** (`test_tatum_ref.py`: the reference on synthetic high-flux sequences, at the high flux's scale, pulses placed at fractional frames by linear interpolation; expectations derived in the test):
  - **The ACF:** the integer sums equal a from-scratch sum at every frame of a random sequence, and `centered()` equals `SlidingAcf`'s formula. Absent before 256 frames; absent on silence and on a constant.
  - **Causality:** changing frames after f leaves τ(f) unchanged.
  - **Known answers, within 1%** (the refinement's measured error is at most 0.8% on these):
    - 16ths at 128 BPM (7.32 frames): τ at the 16th;
    - 8ths at 128 (14.65): τ at the 8th;
    - 16ths with every fourth accented 3× (open hats on the beat): τ stays at the 16th;
    - 16ths with 20% dropped (fixed seed): τ at the 16th;
    - **16ths at 174 BPM (5.39): τ at the 16th**, not the dotted 8th;
    - a triplet tatum (8th triplets at 128, 9.77 frames): τ at the triplet;
    - swung 16ths (60%, the off-16ths late by 0.2 of a 16th): τ at the 8th, derived (the 16th intervals become 1.2 and 0.8 sixteenths, so the 16th lag loses its peak).
  - **Absent:** white noise at A9's level, a constant, silence.
  - **`tatumOk`:** P = 4τ and 6τ pass; 5τ fails; 4.2τ (5% off) fails; 4.1τ (2.5% off) passes; a bar (16τ at 128 BPM) passes after the reduction (to 8τ); 1.5 beats (6 sixteenths) passes; 2.5 beats (10 sixteenths) fails; null when τ is absent.
  - **The vote:** τ = 7.3125 → 29.25, 5.4 → 21.6, 14.625 → 29.25, 4.2 → 33.6. Each is in the beat's family and not in 1.5× the beat's.
  - **The family test:** beat, 2 beats, 4 beats and half a beat are in; 1.5 and 2.5 beats are out; the 4% edges (exact, cross-multiplied).
  - **The filter:** H1 keeps ×1.5 and drops ×2.5; H2 drops both; both together; abstains when nothing passes or τ is absent. On a triplet tatum H1 keeps the beat and H2 drops it (the documented limit, which the L5 "no track down" bar must catch on swung tracks).
  - **`agree_t`:** equals `agree` when τ is absent; with τ, it counts v as one more vote (known answers).
- **L2** (`test_tatum_harness.py`: the harness on synthetic audio; τ from the reference on the harness's own frame dump):
  - **A5, A6, A8 (hats on 8ths):** τ present on every frame once the window is full, and within 2% of the 8th.
  - **A1, A9, A13 (no tatum: off-beat quarter hats, noise, no hats):** τ absent on every frame, every filter abstains as "absent", and the decisions equal the hook off.
  - **A13h (new, A13 with closed hats on every 16th; generator tests as §3.2: deterministic by seed, the hat and kick truth within 2 ms when rendered alone):**
    - τ within 2% of the 16th;
    - with the hook off, the decisions after 8 s sit at ×1.5 or ×1 of the beat (the test records the shares; measured in design: about 60 / 40);
    - with H1, the ×1.5 decisions stay (6 sixteenths pass);
    - with H2 and with both, every decision after 8 s is in the beat's family, and T3 against the truth kicks rises.
  - **A6 (half time, the period right and τ present):** the decision sequence with H1, H2 and both is identical to the hook off: no loss where the period is right. (A5 is not such a case: today it holds ×1.5 on most decisions, and H2 moves it into the family; the test records it.)
  - **The filter's parity:** each candidate's keep in the dump equals the reference's `keep` on the same τ and periods, on every scenario above.
  - **The input is valid:** the frame dump's high flux and frame clock are identical with each filter on and off.
- **L3** (only at a port): the C++ τ within 1e-3 frames and `tatumOk` identical to the reference on A1–A13, A13h and the reviews; boundary ties listed, as S2's.
- **L4:** with `--tatum` given and `--tatum-filter=0`, every harness output (rows, the signals trace, the pattern dump) is byte-identical to the run without `--tatum`, on synthetic scenarios and in the corpus check. Device images are IDENTICAL.
- **L5, the deciding measurement** (`tracker-study.yml` study `tatum`, 15 complete reviews, run on the then-current staging; a staging control in the same hour (`confidence` and `snare_memory`), whose T3 and T3s must equal the what-if's hook-off columns):
  - **Per track, for the hook off, H1, H2 and both:** T3 at h = 1, 2 and 4 (phase 1's T3: the fold's prediction at the tracker's own cycles, at the known lag; §6), T3s at h = 1, 2 and 4, T1 (the diagnostic), the share of decisions with τ present, filtered and abstaining. Then the means.
    - T3s is the chip's nRF52840 snare events as the snare memory's evidence on the cycle choice's chosen form (§9's snare L5). T3s with the human snares at the run's own cycles (perfect evidence) is reported beside it.
  - **The bar, each filter on its own** (fixed now, before any number):
    1. mean T3 at h = 1 up over the 15;
    2. mean T3 at h = 1 up over the period-loss tracks, those with T1 < 0.9 with the hook off (computed in the study, not chosen);
    3. no track's T3 at h = 1 down by more than 0.02 (S1's acceptance rule, so no loss on the steady techno and trance tracks either);
    4. mean T3s at h = 1 not down, and no track's T3s down by more than 0.02.
    - h = 2 and 4 are reported with the same verdicts.
  - **The flags:** `tatumOk` (the share of the window's decisions with `tatumOk` true, where τ is present) and `agree_t`, with the hook off, through §6's vote bar on T1 and T3 (`confidence_study.evaluate`).
  - **What a pass means:** "candidates filtered by the tatum" becomes a phase 4 proposal, the owner's call, and the reported-only port (step 4) follows. Nothing changes on the chip from the what-if itself.
- **L6** (only at a port): fields present and in range on both chips; the spectral frame's time within R6 (`spectral_frame_time`, ≤ 12 ms) with the stage's own cost reported; `frames_late` 0; `rsBytes` measured on both.
- **Mutation** (each runs the real reference or harness with one rule changed, and must fail):
  - τ searched over the beat range (20–80 frames) fails the 16ths case;
  - **the largest peak instead of the shortest fails the 16ths at 174 BPM;**
  - no refinement at a multiple fails the 1% accuracy at 174 and 128 BPM;
  - no floor fails the noise case;
  - a window reaching past f fails causality;
  - `tatumOk` without the reduction fails the bar case;
  - `tatumOk` without the ±4% tolerance fails the 4.1τ case;
  - a vote not doubled into the beat range fails the 2-beat family case;
  - H1 standing in for H2 fails the ×1.5 case (L1) and A13h's family case (L2);
  - no abstain fails the nothing-passes case;
  - a filter on by default fails L4;
  - a tatum read from the picked onsets (the rows' pulse) instead of the high flux fails the R3 test of §4.4: on A1 with graded ghost hats, τ must be identical with the pattern bias at 0.3 and at 0.

#### As built (2026-12-06): the reference, its tests and mutants

**Built (#339):** `tests/tracker/tatum_ref.py` (the reference), `tatum_whatif.py` (the what-if's runs), the harness options `--tatum`, `--tatum-filter` and `--tatum-filter-dump`, the hook `AudioTracker::setCandidateFilterHook` (under `BLINKY_HOST_HARNESS`), and scenario A13h in `synth.py`. No device code (the image note is under the hook, above).

**Tests as run** (every layer of the plan above that applies before a port; nothing on the reviews yet):
- **L1 `test_tatum_ref.py` (48 cases and 10 must-fail mutants):**
  - the integer sums equal a from-scratch sum, `centered()` the mean-subtracted sum; causality; absent before the window fills;
  - the known answers within 1%: 16ths and 8ths at 128 BPM, accented 16ths, 20% dropped, **16ths at 174 BPM (the 16th, not the dotted 8th)**, the triplet, swung 16ths at the 8th; absent on noise, a constant and silence;
  - `tatumOk`, the reduction, the vote, the family and its exact 4% edges, the filters and their abstain, `agree_t`, the file's float32 round trip.
  - **Every mutant fails:** the beat-range search, the largest peak, no refinement at a multiple, no floor, a look-ahead window, no reduction, no tolerance, an undoubled vote, H1 standing in for H2, no abstain.
- **L2 and L4 `test_tatum_harness.py` (22 cases, 2 of them mutants), as measured:**
  - **A5, A6, A8 (8ths):** τ present on every frame from frame 300, at +1.5%, −1.4% and +1.3% of the 8th (median).
  - **A13h:** τ at −1.2% of the 16th.
  - **A1, A9, A13:** τ absent on every frame. All 599 decisions read "absent", and the rows with both filters equal the hook off byte for byte.
  - **A13h's decisions after 8 s, hook off:** ×1.5 on 61%, ×1 on 39%. **H1:** unchanged (6 sixteenths pass). **H2 and both:** ×1 on every decision; T3 against the truth kicks 0.355 → 0.420.
  - **A6 (half time, period right):** every filter leaves every decision unchanged.
  - **A5 (reported):** with the hook off, ×1.5 on 78% and ×8 on 22% (T3 0.365); H1 unchanged; **H2 and both: ×8 (two bars) on 99.6%, T3 0.365 → 0.572.** A5 was not a "period right" scenario, as the design assumed; A6 is.
  - **The filter's parity:** each candidate's keep in the C++ dump equals `tatum_ref.keep` on the same τ and periods, 599 decisions × 3 filters × 3 scenarios, 0 differences.
  - **The input:** the high flux and frame clock are identical with every filter on.
  - **L4:** with `--tatum` and `--tatum-filter=0`, the rows, signals trace, pattern dump, ACF trace and frame dump equal the run without the hook, byte for byte (A5, A13h). The mutant (a filter acting at mode 0) fails.
  - **R3:** τ is identical with the pattern bias at 0.3 and at 0 on A1 with graded ghost hats; the mutant (a tatum read from the picks) differs.
- **Generator tests:** A13h is deterministic by seed, and its hat and kick truths match the audio within 2 ms.

#### Review fix (2026-12-07): harmonic support for τ

A review found that the τ rule as built (the shortest local peak ≥ 0.40) is none of the cited methods: Klapuri uses harmonic support, Seppänen picks jointly with priors, Gouyon uses two-way mismatch. Fixed in `tatum_ref.py`, tests first:
- **The rule:** a candidate lag is accepted only if r reaches **H_FLOOR = 0.40** within one lag of 2τ and of 4τ (rounded): the fastest pulse whose multiples are regular too (Klapuri: the tatum is the pulse every other period is a multiple of). It is then refined as before.
  - H_FLOOR is set as R_FLOOR was, on synthetic room noise only (A9, seeds 0–4, device level). Its largest r over lags 8–81 in every full window was 0.30–0.35 (0.35 on seed 0); the floor is the next multiple of 0.05.
  - The synthetic tatums hold 0.44 or more at 2τ and 4τ: 16ths with 20% dropped give 0.44 and 0.47; accented 16ths 0.45 at 2τ.
- **The table** now reaches lag 81 (4τ at τ = 20, plus the parabola's neighbour).
- **A flam is not a tatum** (new L1 case): two hits 5 frames apart on every beat put a peak at lag 5 (r about 0.6), but r at 10 and 20 is about 0.
  - As built, τ read 5 on 94% of frames, and its vote (20) is outside the beat's family, so H2 would drop the right beat.
  - With harmonic support τ is absent there. The mutant (no harmonic support) fails the case.
  - The no-floor mutant now removes both floors.
- **L2 changed:** A5's τ is present on 99.3% of frames instead of all of them. The absent frames are the windows holding a fill (every 8th bar breaks the hats' regularity at 2τ). The test now asserts that every absent frame's window holds a fill. A6, A8, A13h and every other L2 case are unchanged: A13h's H2 still lifts T3 against the truth from 0.355 to 0.420, and the C++ filter's keep still equals the reference's.
- **Cost, if ported:** the table's 82 int64 lag sums make about **1.7 KB** (from 1.22 KB) and about 18 µs a frame on the nRF52840's M4. That is still for the ESP32-S3 only (R6, as before).

The L5 is re-run after the measurement-layer PRs (§6), with the review's measurements added: H2 together with the bar-length cycle choice (the kick memory's forms), T3 on the windows whose T1 flipped, and whether trap's 3-3-2 makes ×1.5 a genuine local period that H2 forbids. The numbers go in §9.

#### Result (2026-12-06, §9): the bar is missed

**Re-measured 2026-12-07 after the review's fix (§9):** H2 gives T3 +0.005 [95% +0.001, +0.009], 6 tracks up and none down; trap is untouched. Through the chip's kick memory and its cycle choice it gives −0.013 [−0.067, +0.033] (dnb-liquid −0.30). The first measurement follows.

The L5 study (`tatum_study.py`, tracker-study mode `tatum`) ran after its test gate and beside a same-hour staging control, which its hook-off columns equal exactly. **H1, H2 and both each miss the bar at h = 1, 2 and 4.** The best, H2 at h = 1, gives mean T3 +0.007 (+0.010 on the period-loss tracks), with trap −0.053, and the chip's snare memory down by more than 0.02 on dnb-liquid, reggaeton and techno-machine. The tatum lifts T1 (amapiano 0.49 → 0.87 under H2), and `tatumOk` and `agree_t` earn T1 votes, but T3 barely moves. No port (step 4) and no phase 4 proposal; the owner's choices are in §9.

#### C++ port (2026-12-24): built on both chips, reported only

The owner's roadmap ports every feature before part C judges them in combination (owner, 2026-12-24); the what-if's miss above is not a retirement. The owner raised R6 to 5 KB for the exact port (2026-12-24).
- **Where:** `blinky-things/audio/Tatum.h`, a member of `RhythmSignals`. `onFrame` pushes the high flux each frame; `onDecision` reports τ, `tatumOk(g)` and `agree_t`. Stream `tt` (τ, frames), `tok` (1/0) and `agt`, each null until measured; harness columns `tatum`, `tatum_ok`, `agree_t`; cost stage `rsStageUs` 8 (`RS_STAGE_TATUM`).
- **Exact, without the lag table:** the samples are Q24 as designed, but each lag is summed from scratch in int64 when τ is asked for (a decision), only at the lags the search reads. So it costs the 1028 B ring, not the 1.7 KB of a running 82-lag table. `sizeof(RhythmSignals)` is 4780 B on both chips (was 3736 B).
- **No silent clamp:** a high-flux sample outside [0, 1] is refused and counted (`tatumRejected`); the harness fails a run with any.
- **The Python reference is deleted** (`tatum_ref.py`, `test_tatum_ref.py`). The C++ is the one implementation (owner, 2026-12-09). The what-if (`--tatum-filter`), `tatum_whatif.py`, `tatum_study.py` and the contribution study's H2 read the chip's own τ and flags (`--tatum-dump`, `--tatum-decisions`); `--tatum=PATH` is gone.

**Tests:**
- **L1** (`tests/unit/test_tatum.cpp`, in CI at -O1 and -Ofast under UBSan): the centered sums against a direct double sum at every lag; out-of-range samples refused; absent until the window fills, then causal. The known answers within 1%: 16ths and 8ths at 128, accented 16ths, 16ths at 174 (the 16th, not the dotted 8th), the triplet, swung 16ths at the 8th. 16ths with 20% dropped over five seeds read absent on some frames but are never wrong: within 2% wherever present, median within 1%, present on at least half. Absent on a flam, white noise, a constant and silence. Also harmonic support, `ok` (the multiples, the 4% edges), the reduction, the vote, the vote family, and the triplet limit (`ok` keeps the beat, the vote's family drops it).
  - **Mutants (`TATUM_MUTANT` 1–8, CI):** the beat-range search, the largest peak, no refinement, no floor, no harmonic support, no reduction, no tolerance, an undoubled vote. Each fails. The reference's other three mutants are covered elsewhere: the look-ahead window by causality, and H1-for-H2 and no abstain by the harness's action checks.
- **L2** (`test_tatum_harness.py`, on the chip's τ): A5, A6, A8 within 2% of the 8th (A5 present on 0.993 of frames: its fills); A13h within 2% of the 16th; A1, A9, A13 absent with every filter action "absent" and the rows unchanged; A6 unchanged by every filter. At every snapshot the filter's τ is the per-frame τ at that frame (599 decisions × 3 filters × 3 scenes, 0 differences). τ, the high flux and the frame clock are identical with each filter on. At each decision the reported τ is the per-frame τ, `tatumOk` is present exactly where τ and a period are, and `agree_t` equals `agree` where τ is absent.
  - **Changed since 12-07, from the tracker's own changes:** A13h's hook-off decisions are now all ×1 (no longer 61% ×1.5), so H2 has nothing to fix there; A5 is still ×1.5 on 98.7%, and H2 moves it to ×1 on 99.1%.
  - **R3 found vacuous and fixed:** A1's off-beat hats read absent, so the ghost-hat identity compared two all-absent series. The scene now has 8th hats under the ghosts: τ present on 93% of frames, the bias moves 28 picks, τ identical. The mutant (the chip's tatum fed the picks, through `--rs-driver`) differs.
- **L3** (one-off, before the Python was deleted): on A1–A13, A13h and the 18 reviews (about 140k frames), τ present on exactly the reference's frames and within 5×10⁻⁸ frames of it.
- **L4:** on A1–A13, A12h, A12p, A13h, A16 and A17, every harness output against the base build (the rows less the three new columns, the signals trace, the pattern, ACF and frame dumps) is byte-identical.
- **L5** (rule set before the numbers, as S5's: per 4 s window from 10 s, the lock kept is PL_w > 0 against the exact bar null; signals read causally at the window's start; reported only, no gate):

  | Signal | K_gate lock: pooled AUROC | within-track +/− | fold lock: pooled AUROC | within-track +/− |
  |---|---|---|---|---|
  | `tatumOk` | 0.622 | 6/1 of 12 | 0.670 | 7/1 of 12 |
  | τ present | 0.566 | 8/7 | 0.581 | 7/9 |
  | `agree_t` | 0.571 | 10/6 | 0.620 | 9/8 |
  | `agree` | 0.563 | 10/6 | 0.606 | 9/8 |
  | Q (reference) | 0.704 | 10/7 | 0.686 | 13/5 |
  | peakiness (reference) | 0.694 | 9/8 | 0.693 | 12/6 |

  - **`tatumOk` leans the right way on nearly every track where it is measured;** its limit is coverage. τ is present on a median of about a quarter of the scored windows, and on almost none of breakbeat-background, trap, dubstep, reggaeton and techno-dub (0–1%). On dnb-liquid, techno-deep, techno-minimal-01 and trance-goa it is present on 84–95%.
  - **`agree_t` is `agree` with one more vote:** their per-track Spearman has a median of 0.99, so the tatum's vote adds little to S2. `agree_t` and Q are nearly independent (median 0.11).
  - Weak alone, as the what-if found. Part C measures it in combination.
- **L6** (the hardware test on the PR): fields present and in range, `rsBytes` 4780, the stage's cost, `frames_late` 0.

### 4.17 A pattern-template phase filter (PIPPET), beside today's phase (§7 item 7; designed 2026-12-06)

**Why:** phase 1 found phase the largest single loss: T3 0.74 with the period right and the phase stable, 0.41 with it unstable (§9). D4 found the timing (period and phase together) the dominant loss on 4 tracks: afrobeat, dubstep, techno-dub and techno-machine, and reggaeton outside the pool (§9). After a 40 ms kick displacement today's phase overshoots (A7, §9). PIPPET (Cannon 2021; research §2.8, literature §4.3) is a causal Bayesian phase filter whose expectation template is a bar pattern:
- an expected hit that doesn't arrive moves the estimate;
- its gain falls as its variance falls (as it becomes certain);
- it is the published form of 4f (research §6).
It was shown in simulations only, with no fit to data. It is unimodal, its template isn't learned, and strong syncopation after silence breaks it.

**Judged by pattern prediction, not tempo** (owner, 2026-12-03): T3 and T3s at h = 1, 2 and 4 on the complete reviews, with T2 as the diagnostic. It changes the phase only, never the period or its multiple, so on D4's timing tracks it can recover at most the phase part of their loss.

**This sits in a "Don't retry" family.** `AUDIO_ARCHITECTURE.md` lists a forward filter, a particle filter and an HMM phase tracker (removed v64), and the PLL (phase consistency about 0.04; replaced by PLP in v6). The new reason is measured: the phase loss in T3 and the A7 overshoot (§9), found with tools those removals didn't have (T2, T3, A7). So it runs **beside today's phase, reported only**, offline first, and replaces nothing until it wins on its own L7 as 4f (§7, phase 4).

#### What today's phase is (read for this design)

- **Today's phase follows the fold, not the events.** Every decision (about every 100 ms) the accent fold (`acfDecide`: bass flux folded at the decision's period over every epoch in the 792-frame buffer, recency weights exp(−0.2k)) gives an accent bin, so a target phase; `correctPlpPhase` moves the phase toward it with gain 0.3, or snaps it on a period jump (> 10%). The kick events never enter it directly.
- **The pattern is the fold's, rotated to that accent** (`updatePlpAnalysis`): end-aligned on the snapshot's frames at the period, then rotated so bin 0 is the accent. So its bin 0 moves in time with every analysis, and today's phase 0 is that accent smoothed.
- **Correction to the earlier text and to §5.4's L8:** the fold does not fold at today's phase. Its epochs are frames at the period, independent of the phase; only its rotation follows the accent. So the shadow can never shape its own template while it is reported only, and in 4f the loop would close only through whatever the filter's phase were allowed to set (the rotation, or the cycles S3 learns on).
- **Today's A7 response, measured at the kick events** (design run on the harness, this design's residual: each event's distance from the pattern's nearest slot as the phase placed it): after the step the events come 1.8, 2.6, 2.3 and 1.8 frames late, then today's phase lands at the 5th event and overshoots to 1.94 frames (31 ms) early; when the displacement ends it overshoots by 1.35 frames. S5's raw delta saw the same hunting as 20–62 ms (§9, phase 2).

#### What the published methods say (read for this design, 2026-12-06)

[V] read; [U] abstract only.
- **Cannon, PLoS Comp. Biol. 17(6):e1009025, 2021 (PIPPET)** [V: the text up to the methods, and the reference code in full, `joncannon/PIPPET`: `run_PIPPET.m`, `PIPPET_stream_params.m`, `PIPPET_params.m`, `expectation_func.m`; the paper's equations are images, so the formulas below are the code's]:
  - The phase drifts at rate 1 (seconds) with diffusion σ² between events. Events are a point process with rate λ(φ) = λ₀ + Σᵢ λᵢ N(φ; φᵢ, vᵢ). The posterior is held as a Gaussian, mean μ and variance V.
  - Λᵢ = λᵢ N(μ; φᵢ, vᵢ + V), Λ = λ₀ + Σᵢ Λᵢ; each peak's conditional posterior has mean μ̂ᵢ = (μ/V + φᵢ/vᵢ)/(1/V + 1/vᵢ) and variance Kᵢ = 1/(1/V + 1/vᵢ); μ̂ = (λ₀μ + Σᵢ Λᵢμ̂ᵢ)/Λ; V̂ is the mixture's variance about the new mean (the repository's correction of 2020-11-30).
  - Between events (Euler, dt = 1 ms): μ += dt (1 − Λ(μ̂ − μ)), V += dt (σ² − Λ(V̂ − V)). At an event: μ ← μ̂, V ← V̂. An absence pushes μ away from the expected peak: before it the phase lags, after it it runs ahead, in proportion to Λ.
  - Defaults: σ = 0.05 s/√s, peak variance 10⁻⁴ s² (10 ms), λᵢ = 0.02, λ₀ = 0.01, dt = 1 ms. No variance floor or ceiling, no wrapping: the template is tiled explicitly over a finite number of cycles.
  - mPIPPET: the streams' terms add between events, and an event jumps with its own stream's template.
- **Large & Jones 1999; Large & Palmer 2002** [V] (S5's sources, §4.8): the oscillator corrects only at events, and its focus κ rises with synchrony, capped at 0.95. PIPPET's 1/V is the probabilistic counterpart of κ, and its absence term fills the gap the literature record found (an expected hit that never arrives doesn't lower s).
- **B-Keeper (Robertson & Plumbley 2007, 2013)** [V]: phase correction from a kick microphone, weighted by a per-bar-position kick prior and gated on accuracy; fills break it "unless its synchronisation is already accurate". The per-slot weights λᵢ are that prior here.

#### Design (reference first: `tests/tracker/phase_filter_ref.py`)

1. **State:** the phase φ as a fraction of the period in force (as `plpPhase_`), and its variance V in frames² (the timing uncertainty is physical, so it doesn't rescale with the period). The tempo is the tracker's: the period in force, from the last decision. PATIPPET's 5-number form is not used.
2. **The template:** the tracker's current pattern's peaks (local maxima ≥ 0.5 on the circle, as T3 reads them; at most 16, the highest), each with its copies one cycle either side (the template repeats every cycle; Cannon tiles it explicitly). Slot i at uᵢ = bin / bins of the cycle, with **λᵢ = the peak's height** (the pattern is min-max normalized: the accent is 1) and one timing variance **v = 10⁻⁴ s² + 1/12 frame² = 0.473 frame²** (Cannon's 10 ms peak plus the frame grid's own spread: derived, not tuned). *(Changed 2026-12-07, "Review fixes" below: λᵢ is S3's per-bin p on the same kick events, and each slot sits at its peak's sub-bin vertex, bin frames after bin 0.)*
3. **Each spectral frame** (the exact discrete-time form of Cannon's equations):
   - prior: φ += 1/P, V += σ²;
   - the frame holds a kick event or it doesn't. Each slot copy contributes Λᵢ = λᵢ N(dᵢ; 0, V + v), the probability of an event from it this frame (dᵢ the slot's offset from φ, in frames), and its conditional posterior: mean shifted by V/(V + v)·dᵢ, variance V v/(V + v). **An event:** the mixture of the background (weight λ₀, the prior unchanged) and the slots (weights Λᵢ), moment-matched to one Gaussian: Cannon's μ̂ and V̂. **No event:** the prior times (1 − λ(φ)), moment-matched.
   - **Deviation:** Cannon's between-event Euler step is the first-order term of the no-event update. At one step per frame, about a peak's width, the exact update divides the shift by 1 − Λ, which the Euler step leaves out; Λ reaches about 0.5 at a slot. The update stays a probability (Λ < 1, asserted: λᵢ ≤ 1 and N ≤ 0.58 at v = 0.473).
   - **V is capped at P²/12:** a spread wider than uniform over the cycle means no phase is known (no lock). It is a bound of the circle, not a clamp of bad state.
4. **The background λ₀ = one event per 2 s** (0.008 per frame): an event more than 4 standard deviations from every slot is the background's, not a slot's. *(Changed 2026-12-07: λ₀ is estimated online from the events outside the slots, from this prior.)*
5. **Decisions:** the period in force becomes the decision's (φ kept as a fraction; *changed 2026-12-07: φ becomes φP/P′, keeping the frames since bin 0*). On a period jump (today's phase snaps) and at the first decision the filter **restarts at today's target**, V = V0 = 4 frames² (32 ms): the multiple and which beat of it is bin 0 are the tracker's decision, not the filter's. Until the next pattern it holds no template (the tracker's is the old period's; as built, below).
6. **Re-anchoring (found while designing).** Each analysis rotates the new pattern to the accent it found, so bin 0 moves in time; the filter re-anchors (φ −= the move) so the change of origin doesn't move its predictions. **The rotation alone isn't enough:** the fold is itself a timing estimate (every epoch in the buffer), and on A7 it grows a peak at the displaced kicks while the old one decays. Re-anchored by the rotation alone, that move inside the template reaches the predictions on top of the events, the step counted twice: on A7 the shadow then overshot by 2.4 frames (design run, σ² = Cannon's ÷ 16). So **each new template is laid over the recent kick events**: the shift within ±3 frames of the rotation's move (more than A7's 40 ms; under half the closest slot spacing the fold holds at 16ths above 150 BPM) under which the last 8 kick events, at the phases the filter gave them, are most likely (the template's own likelihood, background included; a 0.1-frame grid; ties to the rotation's move). Overshoot on A7 then 0.59 frame. **The template's shape comes from the fold, its placement from the events.** A slot check's blend keeps bin 0 (move 0), aligned the same way. After a restart, the next pattern is taken as rotated (nothing to align it to).
7. **Cycles:** a forward crossing of φ past 1 (by the prior, an event or a re-anchor) reports a cycle (frame, back = φ × P, P), as `signalsCycle`; a backward crossing skips the next forward one, as `skipNextWrap_`. Each reported cycle predicts with the pattern the tracker holds then. So **the shadow's T3 differs from today's by the phase alone**: same patterns, same reading (peaks ≥ 0.5), same placement (`confidence_study.place`).
8. **Observations:** RhythmSignals' un-biased kick events (§4.4), all of them.
   - The kick gate (§4.25, #338) decides an event up to 9 frames after it; a causal filter would need an out-of-sequence update to take a later rejection back. Not in this step.
   - **mPIPPET (a second stream) is not built here.** It needs an un-biased template for the high-band or snare events in the same frame as the fold's, and the chip has none (the fold is bass flux; a high-band fold as the fold's source regressed 8–10 of 18 tracks, `AUDIO_ARCHITECTURE.md`). It is worth designing only if the one-stream filter earns its bar.
9. **σ², the one constant set on synthetic audio** (Cannon gives no fitted value; never set on the reviews): the smoothest value on Cannon's halving grid, σ² = 0.05² s²/s ÷ 2ᵏ (k = 0–12), that passes A7's stability rule with a quarter-frame margin on A7's seeds 0–3: from the 5th kick event after each transition (the step and its end) every residual within 0.75 frame, and no residual of the opposite sign beyond 0.75 frame (the overshoot). Design runs (worst residual from the 5th event, frames, every seed alike): k = 0: 1.17, 1: 0.86, 2: 0.68, 3: 0.67, 4: 0.74, **5: 0.72**, 6: 1.33, 7: 1.11, 8: 0.88, 9: 0.92, 10–12: 1.07–1.20. So **k = 5, σ² = 0.00488 frame²/frame** (8.8 ms per √s). On A1 the shadow then sits 0.09 frame (1.4 ms) before the events on average (today's: 0.17), with a 0.34-frame spread (today's 0.29).
10. **Reported:** `pfPhase`, `pfVar` (as `pfSdMs`, √V in ms: the phase confidence), `pfDiffMs` (the filter's phase less today's, wrapped to half a cycle, in ms).
11. **R3 and the loop (L8, §5.4):** the template is the fold (bass flux) and the events are the un-biased kick events, so nothing the pattern bias shapes reaches the filter. Nothing reads `pfPhase`; the fold and the rotation don't depend on it.
12. **Cost (derived; L6 measures it, only at a port):**
    - **State:** φ, V, the anchor (frame of bin 0) and the period's copy 4 B each, flags 1 B, the last 8 events' phases (int16, Q15) 16 B: about **36 B** with the template read from `plpPattern_` when needed. A cached template (16 × (uint16 bin + uint8 height) + a count) adds about 49 B.
    - **CPU per frame:** one Gaussian term per slot copy near φ (≤ 16 slots × 3 copies, the far ones skipped below e⁻¹²): 1–3 terms locked (a few µs), up to 48 terms with V at its bound (≈ 50–80 µs). **Per analysis (about 10 a second):** the alignment, 61 shifts × 8 events × the slots, the dominant cost as written (≈ 10⁴ Gaussian terms per analysis); a port would search only near the events' offsets from the slots.
    - **R6 on the nRF52840:** `rsBytes` is 4060 of 4096 (§8, the kick gate). About 36 B would leave none; the cached template doesn't fit. How to make room is the owner's decision, only if the bar is met.

#### The what-if (harness only)

- **The hook:** `AudioTracker::setPhaseTraceHook`, under `BLINKY_HOST_HARNESS` like D1's oracle and the tatum's filter; unset by default and in every device build. It reports each applied decision (target phase, fractional period, jump), each analysis's pattern with the frame where its bin 0 sits, and each slot check's pattern. The harness's `--phase-trace=PATH` writes them, with today's phase, period and kick-event count at every frame's end (the existing frame hook).
- **The reference** (`phase_filter_ref.run`) replays a run's phase trace causally, in the tracker's order (each frame's prior and kick event, then its decision and analysis, then its end; slot checks after the update's frames), and gives the shadow's phase, variance and cycles.
- **T3:** the shadow's cycles as `confidence_study.TrackerCycle`s, each with the tracker's pattern then, through `score_track` (phase 1's T3, at the onsets' known lag, horizons 1, 2 and 4).
- **T3s:** the snare memory's references (`snare_memory_study.t3s`: the chip's nRF52840 snare events on the cycle choice's chosen form, and the human snares) re-run with the shadow's cycles in place of today's cycle calls in the signals trace. S3's lock is read from the trace as it stands at each shadow cycle.
- **T2:** on the frame clock for both phases (the phase at each human kick's frame, the run's lag applied), beside phase 1's T2 on the rows for today's.
- **Why this is valid:** every input (the patterns, the period, today's phase, the kick events) is the tracker's own, recorded as it ran, and the shadow writes nothing back. So one harness run gives both today's and the shadow's numbers (L2 below checks that the phase trace's pattern at each of today's cycle calls is the P call's, and that the hook changes no other output).

#### Test plan (every layer before any real-track number, R9)

- **L1** (`test_phase_filter_ref.py`: the reference on synthetic event sequences and patterns at a known period; expectations derived in the test):
  - **The update is Bayes:** the event and no-event moments equal the exact posterior's (a Gaussian prior times the Bernoulli likelihood, by quadrature on a fine grid) within 1e-9, for one slot, several, copies across the wrap and the background alone.
  - **Events exactly on the slots:** φ within 0.1 frame of the truth after 8 cycles; V falls from V0 and settles at the closed-form fixed point of the prior-then-event cycle within 10%.
  - **A missing strong hit** (one beat-1 event dropped): before the slot passes, the absence moves φ back (later predictions) and after it forward, as the no-event shift −Σ Λᵢ gain dᵢ/(1 − Λ) gives (derived); V at the next slot is larger than with the hit.
  - **A +2.5-frame step** (40 ms) at a beat cycle: residual within 1 frame from the 5th event, overshoot at most 1 frame (4f's stability rule).
  - **Uniformly random events** (fixed seed, 7.5 a second, one slot): V's median at least twice its settled value on events on the slot. V measures how well the events fit the filter's own phase, not whether a phase exists: with λ₀ fixed at one event per 2 s, dense random events near a slot still pull, and V doesn't reach its bound (design run: median 0.72 frame² against 0.2 locked). Its worth as a flag is measured (L5), not assumed.
  - **The bound:** with no events for 300 s, V stops at P²/12.
  - **A far event** (beyond 4√(V + v) from every slot): φ moves by under 0.1 frame.
  - **A 10 s gap:** V grows through it; after the events return on the grid, φ is within 1 frame by the 2nd cycle.
  - **Re-anchoring:** the same pattern rotated by δ (bin 0 moved δ frames) with no events changes no predicted slot time by more than the grid's 0.05 frame.
  - **The template laid over the events** (A7's fold, emulated: the old peak decaying over 4 cycles, a new one 2.5 frames later growing, the rotation jumping to it when it becomes the larger; events on the new peak): the 4f stability rule holds.
  - **Cycles:** a forward crossing reports (frame, φP, P) once; a backward crossing skips the next forward one; a restart sets φ to the target and V to V0.
  - **The template:** peaks ≥ 0.5 on the circle; at most 16, the highest; heights as λ.
  - **Causality:** changing the events after frame f changes nothing at or before f.
  - **The trace:** the parser reads every line kind back exactly.
- **L2** (`test_phase_filter_harness.py`: the harness on synthetic audio, the reference on its phase trace):
  - **L4:** with `--phase-trace` the rows, signals trace, pattern dump, frame dump and ACF trace are byte-identical to the run without it (A1, A7).
  - **The trace is the tracker's:** at every cycle call in the signals trace, the phase trace's pattern then (the last A or S line before it) equals the P call's, exactly (A1, A5, A7, A12). On A1, after lock, each kick event is within 1.5 frames of a bin-0 frame the A lines give (the anchor means the accent).
  - **The T3 path:** the snare memory's T3s with today's own cycles re-inserted through the shadow's insertion equals `snare_memory_study.t3s` on the run (A5); T3 on today's cycles rebuilt from their reports equals phase 1's.
  - **A1:** `pfDiffMs` within one frame (16 ms) of 0 on at least 95% of the frames after 10 s; the shadow's mean residual within 0.25 frame of 0.
  - **A7, the headline case:** the stability rule (from the 5th event after the step and after its end, every residual within 1 frame; overshoot at most 1 frame) on the shadow. Today's is reported (it fails: 1.94 frames).
  - **A3:** after the breakdown, every residual within 1 frame from the 9th kick event of the return (2 bars).
  - **A10** (20% drops): every residual within 1 frame after 10 s, and `pfDiffMs` within 16 ms on 95% of frames.
  - **A5 and A12** (fills; bass notes in the kick band): the share of kick events within 1 frame of a slot is not more than 0.05 below today's.
  - **A9** (room noise): no kick events reach the filter; its median V at least 4 times A1's (design run: 4.1 against 0.23 frame²; the tracker's period jumps restart it at V0, and absences alone narrow it a little).
  - **R3:** the phase trace (patterns, decisions, kick counts) is identical with the pattern bias at 0.3 and at 0 on A1 with graded ghost hats; the mutant (the picked onsets as the events) differs.
  - **T3 against the synthetic truth** on A1 and A7: the shadow's at least today's − 0.02.
- **L3** (only at a port): the C++ within 1e-5 of the reference on A1–A13 and the reviews.
- **L4:** the hook is harness-only, so device images are unchanged in their code (`Firmware image vs base`: the nRF52840 IDENTICAL expected; the ESP32-S3 may read CHANGED from its debug line tables, as #339's did); and the byte-identity above.
- **L5, the deciding measurement** (`tracker-study.yml` study `phase_filter`, 15 complete reviews; a staging control in the same hour, `confidence` and `snare_memory`, whose T3 and T3s must equal the study's today columns):
  - **Per track, today and the shadow:** T3 at h = 1, 2 and 4; T3s (the chip's nRF52840 snare events, chosen form) and T3s with the human snares at h = 1, 2 and 4; T2 on the frame clock for both (and phase 1's T2 for today); T1 (the diagnostic; it doesn't change); `pfDiffMs` (median and 95th percentile of |·|); the share of frames at V's bound; restarts per minute. Then the means, and **D4's timing tracks called out** (afrobeat, dubstep, techno-dub, techno-machine; reggaeton beside them).
  - **The bar** (fixed now, before any number):
    1. mean T3 at h = 1 up over the reviews;
    2. T3 at h = 1 up on most tracks: more than half of them (8 of 15);
    3. no track's T3 at h = 1 down by more than 0.02;
    4. mean T3s at h = 1 (nRF events) not down, and no track's down by more than 0.02.
    - h = 2 and 4 are reported with the same verdicts.
  - **`pfSdMs` as a flag:** −√V (higher means surer) against T3 and T1, through §6's vote bar (`confidence_study.evaluate`).
  - **What a pass means:** a phase 4 proposal (4f), the owner's call, with the size above. Porting it to the chip, even reported, is an owner checkpoint: it is in the "Don't retry" family. Nothing on the chip changes from the what-if.
- **L6** (only at a port): fields present and in range on both chips; the per-frame cost within R6; `frames_late` 0; `rsBytes` measured.
- **L7 (4f, if approved):** the filter's phase drives the predictions (and, if so chosen, the rotation) behind a setting; T2 and T3 on the reviews, no gate regresses, and the A7 step settles within 4 cycles with the loop closed.
- **Mutation** (each runs the reference with one rule changed and must fail; kept as parametrized must-fail cases):
  - Cannon's Euler step between events instead of the exact update fails the Bayes test;
  - a filter that ignores absences (as Large & Jones do) fails the missing-hit case;
  - a fixed gain (no variance) fails the "V falls" case;
  - no background term fails the far-event case;
  - no cap fails the bound case;
  - no copies (the template's slots on one cycle only) fails an event a frame before the wrap;
  - no re-anchoring fails the rotation case, and re-anchoring by the rotation alone fails the emulated A7 fold (and A7 in L2);
  - no skip after a backward crossing fails the cycle case;
  - the picked onsets as the events fail the R3 test.

#### As built (2026-12-06): the hook, the reference, its tests and mutants

**Built:** `tests/tracker/phase_filter_ref.py` (the reference), `phase_filter_whatif.py` (one harness run, the shadow on its phase trace, the shadow's cycles for T3, the signals trace with the shadow's cycle calls for T3s, the pattern check, T2 on the frame clock), the harness option `--phase-trace`, and the hook `AudioTracker::setPhaseTraceHook` (under `BLINKY_HOST_HARNESS`: three call sites, each reporting only). No device code.

**Tests as run** (every layer of the plan above that applies before a port; nothing on the reviews yet):
- **L1 `test_phase_filter_ref.py` (40 cases, 11 of them must-fail mutants):**
  - the event and no-event moments equal the quadrature of the exact posterior within 1e-9 (six cases: one slot, several, copies across the wrap, the background alone); the no-event shift's signs;
  - events on the slots: the mean residual within 0.1 frame after 8 cycles, V settled at under V0/4. **Changed from the plan:** the last cycles' post-event V agree within 10%, not to a fixed point: the events' rounding to whole frames moves it by up to 7%;
  - a missing hit moves the phase around the slot both ways and leaves V larger at the next slot; the ±2.5-frame step meets the stability rule; random events at 7.5 a second keep V's median above twice its locked value; with no events for 300 s V stops at P²/12; a far event (mid-cycle, beyond 4 sd) moves φ by under 0.1 frame; after a 10 s gap, events back 4 frames off the old grid are followed within 1 frame from the 2nd cycle;
  - **the rotation:** **changed from the plan,** no predicted slot time moves by more than 0.15 frame, not 0.05: the alignment lays the template over events the filter places about 0.1 frame early (the absences' own pull, a 0.09-frame mean residual on A1), on its 0.1-frame grid;
  - **A7's fold, emulated** (`winsorized_fold`: the tracker's Winsorized, CV-blended fold over clean epochs, whose new peak stays under 0.5 for 2 cycles while the accent fold's rotation follows at the 4th): the stability rule holds with the template laid over the events;
  - cycles, restarts, the template's slots, causality, the trace's parser, and the state's size (36 B; 88 B with a cached 16-slot template, not the 85 B estimated above).
  - **A restart drops the old period's template** (found in the L5 study's first run, which raised the reference's own assertion on dubstep and techno-machine: after a jump from a bar to a beat, the tracker still holds the bar's pattern until its next analysis, and its 16 peaks as fractions of a beat overlap past a probability). Until the next pattern the filter holds no template; the shadow's cycles still predict with the tracker's pattern. A test and its mutant (the old template kept: the assertion fires) cover it.
  - **Every mutant fails:** Cannon's Euler step (the Bayes test), no absences (the missing hit), a fixed gain (V never falls), no background (the far event), no cap (the bound), no copies (an event a frame before the wrap), no re-anchoring (the rotation), the rotation alone without the alignment (the emulated A7 fold), no skip (the cycles), the old period's template kept after a restart (the overlap assertion); the picked onsets as events fail R3 in L2.
  - Found while testing: through a 10 s gap the absences drag the phase about 3 frames forward (Cannon's "time warping"); the first events back correct it at the gap's large V. Reported, not hidden: the gap test starts its check at the 2nd event.
- **L2 and L4 `test_phase_filter_harness.py` (22 cases, 1 of them a mutant), as measured:**
  - **L4:** the rows, signals trace, pattern dump, frame dump and ACF trace with `--phase-trace` equal the run without it, byte for byte (A1, A7).
  - **The trace is the tracker's:** at every cycle call the phase trace's pattern equals the P call's: A1 126, A5 105, A7 126, A12 65 cycles, 0 mismatches. Every shadow cycle predicts with the tracker's pattern then. On A1 the kick events sit 0.30 frame (median, 0.53 at most) from the A lines' bin 0: the anchor is the accent.
  - **The T3s path:** today's cycles re-inserted through `shadow_run` give `snare_memory_study.t3s`'s numbers exactly (A5).
  - **A1:** `pfDiffMs` within 16 ms on 98.3% of the frames after 10 s (median 3.3 ms); the shadow's mean residual −0.09 frame, today's −0.17.
  - **A7:** the shadow's worst residual from the 5th event after each transition 0.72 frame, its overshoot 0.72; **today's 1.94 and 1.94** (it fails the stability rule).
  - **A3:** the tracker re-acquires its period over the first 3 bars back (two period jumps restart the shadow; until the period settles every third event lands 1–2 frames late on both phases). **Changed from the plan:** every residual within 1 frame from the 13th event back (3 bars, not 2), and the shadow no worse than today's over the first 12 (mean |residual| 0.86 against 1.16 frames).
  - **A10:** worst residual 0.73 frame after 10 s (today's 0.60), `pfDiffMs` within 16 ms on 98.5% of frames.
  - **A5 and A12:** kick events within 1 frame of a slot, shadow 0.535 / today 0.332 (A5), 0.400 / 0.421 (A12).
  - **A9:** no kick events; median V 4.00 frame² against A1's 0.23.
  - **R3:** the phase trace and the shadow are identical with the pattern bias at 0.3 and at 0 (A1 with graded ghost hats); the picked onsets as the events differ (the mutant).
  - **T3 against the synthetic truth:** A1 1.000 / 1.000, A7 0.981 today, 0.990 shadow.

#### Review fixes (2026-12-07): the alignment, the rates, the anchor

A review against Cannon 2021 and `joncannon/PIPPET` (`run_PIPPET.m`, `PIPPET_params.m`, `expectation_func.m`) found four faults in the reference as built. Each is fixed in `phase_filter_ref.py`, with tests first and a must-fail mutant for each. The L5 is re-run after the measurement-layer PRs (§6); its numbers go in §9.

1. **The alignment was a second phase estimator, not Cannon's model.**
   - About 10 times a second it re-fitted every new template to the last 8 kick events within ±3 frames and moved φ by the whole fit, regardless of V. Its event phases (`recent`) were kept at arrival and moved only by re-anchors, so it counted the filter's own corrections twice.
   - On kick events of precision 0.25 (techno-minimal-01's) the phase error's sd was 3.8 frames with it and 0.4 without (the review's experiment, reproduced here). That fits the L5's losses on techno-minimal-01 and dnb-liquid.
   - **Fixed:** the template is laid over the events only when the accent moves to another peak (A7's case): the new template's accent slot (its slot nearest bin 0), re-anchored by the rotation's move, lands a frame or more from the old one's. Peaks are local maxima two bins or more apart. Every other pattern is re-anchored by the rotation's move alone. The event phases follow every posterior update, so they stay in the filter's current frame.
2. **The re-anchor followed the trace's sub-bin accent, not the pattern** (found while fixing 1, on the harness).
   - The fold's bins are whole frames of the newest epoch, rotated by whole bins. The A line's bin 0 adds the accent's sub-bin estimate, which moves by up to 0.3 frame between analyses with no move of the pattern. The whole-bin grid also slides against a fractional period by the period's fraction every epoch.
   - Re-anchored at that bin 0, with each slot on a whole bin, every analysis moved φ by the estimate's noise: on A7 a sawtooth of about a frame.
   - **Fixed:** the anchor is the pattern's own whole-bin origin, round(bin 0) (an exact integer: the snapshot's frame less the bins plus the whole-bin rotation). Each slot sits at the vertex of the parabola through its peak and its neighbours, j frames after bin 0 (the fold's bins are frames, so it is j / P of the cycle, not j / bins). A bin rotated past the end is placed on the nearer side of bin 0.
3. **λᵢ and λ₀ didn't describe the event stream.**
   - In Cannon's model λ(φ) is an event rate: λᵢ, the mass of slot i's Gaussian, is the expected number of events from it per pass, and λ₀ the rate of events from no slot. As built, λᵢ was the fold's min-max-normalised bass-flux height, a shape. λ₀ was fixed at 0.5 a second, while techno-minimal-01's kick stream runs at 6.8 a second against 2.1 true kicks.
   - **Fixed:** λᵢ is S3's per-bin hit probability on the same kick events, the chip's section memory replayed with its cycles, lock and kick gate (`phase_filter_whatif.s3_timeline`). It is read at the slot's frame with S3's ±1-bin tolerance, re-read whenever S3 learns a cycle, and averaged over the positions when S3's cycle is 2 or 4 times the template's. It is S3's prior, 0.5, before S3 has a cycle of the template's family.
   - λ₀ is estimated online from the events outside the slots (more than 3 frames from every slot copy: S3's one-bin read plus half a bin). It is events per frame there, from the old prior (one in 2 s, worth 2 s of exposure), forgotten with a 32 s half-life (S3's memory floor).
4. **A period change without a jump moved the template by φ·ΔP.** φ was kept as a fraction, so bin 0 moved by φ (P − P′) in absolute time, and the next re-anchor was off by that much. **Fixed:** φ becomes φP/P′, keeping the frames since bin 0.

**σ², re-chosen on synthetic A7 only** (seeds 0–3, the plan's rule; `phase_filter_whatif.sigma2_scan`). The worst residual from the 5th event after each transition, or the overshoot, over the four seeds, in frames: k = 0 1.27, 1 0.98, 2 0.86, 3 0.80, 4 0.78, **5 0.77**, 6 0.81, 7 1.10, 8 1.16, 9 0.96, 10–12 1.06–1.22. No k keeps the quarter-frame margin. The worst residuals are single events the detection placed about a frame off: today's phase is −1.00 frame off at the same event. **k = 5 stays** (the smallest worst residual), and L2's 1-frame bar holds. As first built, with every pattern aligned to the events, k = 5 gave 0.72.

**Tests added, each with its must-fail mutant** (L1 `test_phase_filter_ref.py`, 57 cases; L2 `test_phase_filter_harness.py`, 25):
- **Precision 0.25:** three random events per kick, the kicks jittered by half a frame, the template re-supplied every analysis and λ from S3 on the same events. The phase error's sd is 0.33–0.38 frame on seeds 0–3, within the events' own timing sd (0.58). Aligning every pattern (the mutant) gives 3.05, 4.86, 4.20 and 1.02.
- **The rotation:** no predicted slot time moves by more than 0.05 frame. The plan's tolerance is restored from 0.15; the measured change is under 10⁻¹⁴.
- **A7's fold, emulated:** worst 0.52 and overshoot 0.60 frame. Must fail: re-anchored by the rotation alone (2.46), the events kept at their arrival phases (2.29), every pattern aligned (1.62).
- **The fold's grid and the accent's noise** (A lines emulated: whole-frame bins sliding against 128 BPM, an accent estimate ±0.3 frame): the residuals' sd 0.377 frame, against 0.358 with an exact estimate. Anchored at the trace's bin 0 with whole-bin slots (the mutant, as first built): 0.513.
- **The rates:**
  - S3's reading, with known answers;
  - λ follows S3 and uses its prior before S3 has a state;
  - a fold peak the kicks don't fill raises the phase error's sd by 11% with λ from S3, and by 32% with the fold's heights (the mutant; the bar is 15%);
  - λ₀ reads 4.26 a second against 4.56 of random events (the bar is 10%; held at its prior, the mutant reads 0.50).
  - On the harness, the S3 replay equals the snare memory study's replay of the chip's kick memory at every cycle both hold (A1 124 of 125, A12 35 of 64). On A1 after 16 s the kick slot's λ is at least 0.98 and λ₀ 0.04 a second; on A12 (bass notes as kick events) λ₀ is 2.28 a second.
- **A period change without a jump:** the next residual is −0.124 against the settled −0.122. Keeping φ as a fraction (the mutant): +0.309.
- **The size:** 44 B of state (λ₀'s two floats added; λ is read from S3's counts), 96 B with a cached template.

**L2 on synthetic audio, as measured after the fixes** (before → after):
- A1: `pfDiffMs` within 16 ms on 98.3% → 100% of frames; mean residual −0.09 → −0.11 frame (today's −0.18).
- A7: worst 0.72 → 0.75 frame (today's 1.78).
- A10: worst 0.73 → 0.71 (today's 0.88).
- A5: kick events within a frame of a slot 0.535 → 0.510 (today's 0.337). A12: 0.400 → 0.456 (today's 0.410).
- A9: median V 4.07 frame² (A1's 0.22).
- A3: every residual within 1 frame from the 13th event back.
- T3 against the truth: A1 1.000 / 1.000; A7 0.981 today, 0.990 shadow.

#### Result (2026-12-06, §9): the bar is missed

**Re-measured 2026-12-07 after the review's fixes (§9):** T3 +0.005 [95% −0.007, +0.019], −0.001 without its top track, up/down 8 / 7: up, within the noise. T3s (nRF events) −0.089 [−0.175, −0.017], a loss on the steady tracks: the cycle choice's pointer bug (§10 item 7, fixed in #362), which the shadow's starts, jittering by about a frame, expose (diagnosed in §9). **Re-run after #362 (2026-12-07, run 47908731087): the T3s loss is gone,** −0.005 [−0.028, +0.018] at h = 1 (7 up / 8 down; techno-minimal-01 −0.522 → −0.101), as the pointer diagnosis predicted. T3 is unchanged, +0.005 [−0.006, +0.020], up within the noise (§9). The first measurement follows.

The L5 study (`phase_filter_study.py`, tracker-study mode `phase_filter`) ran after its test gate and beside a same-hour staging control. **The shadow phase misses the bar at h = 1, 2 and 4:** mean T3 0.490 → 0.488 at h = 1, up on 8 of 15 tracks, with dnb-liquid −0.060 and techno-minimal-01 −0.077 (kick events that are bass events). On D4's timing tracks it gains +0.013 on average (techno-dub +0.037, techno-machine +0.028), but not where the period is wrong (afrobeat +0.001, dubstep −0.015), and T2 doesn't move on the mean. The snare memory's T3s falls by 0.098, mostly through its sensitivity to sub-frame cycle starts (§9, §10 item 7), which moves it by up to 0.35 under shifts that change nothing audible. `pfSd` earns a T3 vote as a flag. No 4f proposal and no port; the owner's choices are in §9.

### 4.18 Two-bar pattern memory (conditional on M1)

> **Removed 2026-12-08** (owner). Given the same kick input, the pattern-sequence table never beat the fold's own rule, and nothing on the chip read it: §9, "The memories against the fold". `PatternSequence.h`, its stream fields (`rps`, `rpc`, `psk`), its harness outputs and its references, tests and study are gone. The rest of this section is its history.

**Question:** phase 0 says two-bar patterns folded on one bar are part of why perfect labels stop near 0.7 (§9). Can section memory hold a pattern longer than the cycle it follows? Built only if M1 (§4.13) shows P2 or PS beating P1.

**Which cycle S3 follows is open.** S3 follows the tracker's held cycle (§4.24 adds bar-length predictions beside it without moving it). The claim that this cycle is always a beat is being checked in §4.7 (A4) and is not settled here. A "2×" hypothesis is two bars only where the held cycle is a bar (§10).

**Design** (two forms, chosen by M1's result):
- **(a) Multi-cycle S3:** counts at 2× (and 4×) the held cycle beside the 1× counts. Each section uses the hypothesis with the higher `repPred` so far; ties go to the shorter one. S3's bin cap doubles (88 → 176 bins of 32 ms, about 5.6 s). The 2× counts follow S3's remap, reset, freeze and ceiling rules (§4.7).
- **(b) A pattern-sequence table:** a 4 × 4 table of which slot-cache pattern follows which (research candidate 3; Dixon 2004's bar clusters).
- **Reported:** `rp2` (`repPred` at 2×), the chosen multiple. S3's existing outputs are unchanged (L4).
- **Cost:** +0.55 KB for (a), 64 B for (b) (research, derived).

**Test plan:**
- **L1:**
  - A11's events on a bar cycle: 2× wins after warm-up, and its next-cycle prediction scores F = 1;
  - A1's events: 1× is chosen on every cycle (2× ties after saturation and learns more slowly before);
  - (b) on A B A B: after A, B with p → 1; on A B A C: B and C at 0.5 each;
  - each S3 rule applied to the 2× counts: remap within the family, reset across families, a silence over 30 s resets, 2–30 s freezes, the count ceiling holds over 10,000 cycles;
  - fills (one bar in 8 different): neither hypothesis resets, and a fill doesn't make 2× win.
- **L2:**
  - A11: the test first records which cycle the tracker holds, then asserts for that cycle. On a bar cycle: 2× wins within 16 bars, and T3 from it beats 1× (the margin derived from the moved kick). On a beat cycle: no gain expected, which documents the limit;
  - A1: 1× chosen; `repPred` identical to today's;
  - A4: both hypotheses reset at the change.
- **L3, L4:** as S3 (§4.7).
- **L5:** T3 at horizons 1, 2 and 4 (§6 extensions) and T3s on the tracks M1 names, chosen hypothesis against 1×; `rp2` against M1's P2 on the labels (how close the chip gets to the music's ceiling). The bar: T3 up on M1's tracks, no track down by more than 0.02.
- **Mutation:** 2× counts that alias onto the 1× bins fail the A11 case; ties broken toward 2× fail the A1 case; no reset across families fails the reset case.

**As built (2026-12-04, #287): form (b), reported only.** `blinky-things/audio/PatternSequence.h`, owned by `RhythmSignals` and driven from S3's `scoreCycle` with S3's own per-cycle kick hits (R3). It runs on both chips. Stream fields: `rps` (the table's repPred of the cycle: same hits, tolerance and IC0 as `rp`), `rpc` (the hypothesis chosen for the next cycle: 1 = S3's 1×, 2 = the table) and `psk` (patterns stored). Harness: `ps_pred`, `ps_choice`, `--ps-dump`, `--no-pattern-sequence=1`, `--ps-driver`. The L5 study is `pattern_sequence` (§9).
- **The patterns it indexes are formed here, not taken from the slot cache.** The slot cache (B11) holds 16-bin digests of the PLP fold, a recency-weighted average over up to 12 epochs that is re-seeded from templates and written back into the fold. It is checked every 4 cycles behind confidence gates. It says which section the fold is in, not what each cycle held, so it can't separate an A cycle from a B cycle that alternate.
  - Instead, each cycle S3 scores is clustered online into at most 4 stored patterns, as M1's PS does. A cycle joins the pattern it matches best: F at ±1 bin against the pattern's hits read at p ≥ 0.4.
  - It starts a new pattern below F 0.8 while fewer than 4 are stored.
  - A 4 × 4 Q8 table counts which pattern followed which. The prediction is the table's mixture, with a Jeffreys 0.5 per cell.
- **Storage:** every learned cycle adds one count, hit or miss, to each bin of its pattern, so a pattern's α + β is the same in every bin. Only α per bin and one n per pattern are kept: 704 B for the patterns instead of 1408 B.
- **S3's rules, applied to the patterns and the table:**
  - the count ceiling: a pattern's n and each table row are capped at 200;
  - remap within the family: the patterns follow S3's exact remap, and the table and the chain restart, since the table's transitions were between cycles of the old length;
  - reset: on S3's resets;
  - freeze: not learned, and the chain is kept (M1's PS rule);
  - off the lock: a cycle off the lock breaks the chain;
  - S3's novelty ×0.25 is **not** applied. A section change starts new stored patterns or switches between them.
- **The choice** is §4.18's: repPred summed over the section (since S3's last reset, remap or novelty event), with ties to 1×. A table sum within 1e-3 of S3's counts as a tie: with one stored pattern the table's prediction is S3's own, and the two sums differ only by float rounding.
- **Horizons:** h cycles ahead is the table's row stepped through the table h − 1 more times. S3's 1× gives the same pattern at every horizon.

**What the tests found against this section (each recorded in its test):**
1. **"64 B" understates form (b).** The table is 32 B, but the patterns it indexes are 712 B. `sizeof(RhythmSignals)` went 1480 → 2244 B (+764 B; `PatternSequence` is 746 B). That is within R6's 4 KB (§8).
2. **The choice rule and "2× wins within 16 bars" don't fit together.** On A11's kicks at the bar, the table predicts every bar exactly from bar 5 (F 1, against S3's 6/7). But it learns each pattern from half the cycles, so its repPred passes S3's only at cycle 22, and its summed repPred passes S3's at cycle **73**. Both are derived in closed form in `test_pattern_sequence.py`. Form (a)'s 2× counts learn equally slowly (M1: P2's repPred is below P1's on 13 of 15 tracks). The L1 and L2 tests assert the derived cycle, not 16.
3. **"On a beat cycle: no gain expected" holds for two bars, not for the table.** A first-order table over beat-level patterns can hold the alternation of beats with and without kicks, which S3's 1× on a beat cycle can't. On the reviews this shows on snares: T3s 0.21 → 0.44 with the table (§9).
   - **On A11 the chip's kick stream hides it (found 2026-12-08, #385).** The stream carries A11's snares (76 of 167 events; the kick gate keeps them), on the beats without kicks, so on a beat cycle every beat has an event. Replayed on the chip's own cycles, the truth's kicks give the table +0.19 over 1×, the truth's kicks plus those snare events −0.013, the chip's own value exactly. The L2 test now compares the chip with the reference on the events its stream carries, and asserts the gain on A11 rendered without snares, where chip and truth agree exactly (two-beat cycles, +0.065; must fail: the table replaced by its 1×).
4. **A4: "both hypotheses reset at the change"** is, for form (b), the section restarting: S3's novelty event and the choice back to 1×. The table keeps its patterns by design; on the synthetic audio it already holds 4 before the change.
5. **Mutants as run:** "2× counts that alias onto the 1× bins" is a table whose prediction is S3's own counts. "Ties broken toward 2×" is ties to the table. Added: no predecessor, look-ahead, the table kept at a remap, no ceiling, learning while frozen. Against the C++: a founding threshold of 0.7 or 0.95, hits read at 0.5, no snap, and the chain kept off the lock.

**Tests as run (all pass; tracker-study's gate 719 passed, nothing skipped):**
- **L1:** `test_pattern_sequence.py`, 19 tests on the reference (`pattern_sequence_ref.py`: M1's `BarSequence` itself, unchanged, plus S3's rules from `repetition.py`): A B A B, A B A C, one pattern (a tie: 1× on every cycle), fills, causality, remap ×4 and ×¼, cross-family reset, the 20 s freeze and the 35 s reset, the 10,000-cycle ceiling, horizons; 8 mutants. The same cases in C++: 8 units in `test_rhythm_signals.cpp`, at -O1 and -Ofast.
- **L3:** `test_pattern_sequence_parity.py`, 9 tests: the C++ driven directly against the reference on 6 random streams (clusters, collisions, overflow past 4, remaps, breaks) and the 10,000-cycle ceiling; **on every complete review's kicks and snares at the human bar, the chip's table gives M1's PS's prediction of every bar** (1e-5); mutants.
- **L3, L4, L2 on the harness:** `test_pattern_sequence_harness.py`, 34 tests (36 since 2026-12-08): A1–A13 against the reference (every field and dumped prediction after every cycle call), A1–A13 byte-identical with the table off, 4 mutants, and L2 on A11 (and A11 without snares, with its must-fail variant), A1 and A4. The same L3 and L4 on all 18 corpus tracks (`rhythm_signals_corpus.py`).
- **L0 of the study:** `test_pattern_sequence_study.py`, 8 tests (placement, fallback, known T3 on a two-bar pattern, the lag, a look-ahead mutant, the bar check, held shares).
- **L6:** §8.

**Revised 2026-12-07 (a review's findings 3–6; reported only, so nothing on the chip changes):**
- **Founding: a pattern only once it is seen twice; replacement once stale.** Until now any cycle below F 0.8 against every stored pattern founded one while fewer than 4 were stored, so false events filled the 4 slots in cycles 3–7, and nothing was ever replaced: a later section's patterns could only join old ones.
  - **The method:** DenStream (Cao, Ester, Qian & Zhou, SDM 2006 [U]), which clusters a stream with noise into potential micro-clusters and outlier micro-clusters. An outlier micro-cluster is promoted once its weight passes a floor, and a potential one is deleted once its faded weight falls below it.
  - **Here:** a cycle below F 0.8 against every stored pattern is an outlier. It founds a pattern only when it matches (F ≥ 0.8) one of the last 4 outliers held, its second sighting. The held cycle is learned first, then this one. A lone outlier is held and joins its nearest stored pattern, without counting as a match.
  - **Replacement:** with 4 stored, the new pattern replaces the one matched least recently, once that one has gone 32 learned cycles unmatched (16 s of beat cycles at 120 BPM, the cycle choice's τ). Until then the pattern seen twice stays held. Its table row and column are cleared.
  - **Recency, not a faded weight.** DenStream deletes by faded weight. Tried first, a faded use always ranks the newest pattern lowest, so two new patterns kept evicting each other (an L1 check found it).
  - **The constants (4 held, 32 cycles) were set on synthetic cycle streams, never on the reviews.** These are the reference's table predictions against the truth, F, 20 seeds, with false events at random bins (Poisson per cycle):

    | stream (16 bins; F from cycle 100) | false events per cycle | before | after |
    |---|---|---|---|
    | A B | 0 / 0.5 / 1 / 2 | 1.000 / 0.971 / 0.904 / 0.828 | 1.000 / 0.978 / 0.891 / 0.826 |
    | A B, then C D from cycle 200 (F from 250) | 0 / 0.5 / 1 / 2 | 1.000 / 0.761 / 0.752 / 0.535 | 1.000 / 0.972 / 0.935 / 0.788 |
    | A B A C | 0 / 0.5 / 1 / 2 | 0.825 / 0.778 / 0.726 / 0.656 | 0.825 / 0.802 / 0.757 / 0.647 |
    | A D C | 0 / 0.5 / 1 / 2 | 1.000 / 0.977 / 0.954 / 0.700 | 1.000 / 0.983 / 0.938 / 0.715 |

    "Before" is the old rule with the circular match and snap; "after" the whole revision (the scripts: the PR's description). The staleness floor was chosen from 0, 8, 16 and 32 cycles on these streams: without it, replacement churns false patterns (A B at one false event: 0.835).

  - **Founding was not the main cost of the noise.** With the assignment given (each cycle learned into its true pattern), the table predicts A B at F 1.00 at one false event per cycle. The whole loss is the assignment: a B cycle plus a false event matches A when the event lands within a bin of A's extra kick. Admission (seen twice) alone leaves the stationary case unchanged (0.901 against 0.904) and costs section changes (0.690); replacement without the staleness floor churns false patterns on stationary noise (0.835). So the finding's "1.00 → 0.875 at one false event" stays about where it was (0.904 → 0.891 here, within ±0.02 at every noise level), and the gain is at section changes (+0.18 to +0.25), which the old rule could never learn once its slots were full.
- **The snap, the matching and the score stay inside the cycle.** The table snapped, matched (`binF`) and scored (the ±1-bin tolerance) circularly. Bin 0 and bin nb − 1 of one pattern are a cycle apart in time, since the next cycle follows from another pattern. So a bin-0 hit could be learned at bin nb − 1, a cycle later (goa's T3s fell 0.91 → 0.15 at +0.2 frame, §10 item 7), and a bin-0 hit matched a bin-(nb − 1) prediction. Now all three stop at the cycle's edges, as `CycleChoice::learn` does. The reading (circular local maxima) is unchanged. M1's PS (`ceiling_study.BarSequence`, the table's reference core) follows: M1's PS numbers move.
  - **One consequence:** with one stored pattern the table's repPred is no longer S3's own where a kick sits on bin 0, since S3's 1× scores circularly and the table doesn't. The choice's tie rule is unchanged; the L1 tie case now uses a pattern off the edges.
- **The table learns the kick gate's verdicts** (§4.25), as S3 and the cycle choice do. The assignment, the held outliers and the counts take the kept hits; a dropped hit still takes part in the snap and is learned as a miss. Until now it learned every raw hit.
- **The snap compares alpha** (within a pattern every bin has the same n, so p orders as alpha does): exact integers.
- **A cycle cut short by the next start** (2026-12-08, §4.7): the patterns count whole cycles, so a truncated cycle (fewer heard bins than nb) is neither scored nor learned by the table, and the chain breaks.
- **The reference models the chip's Q8 storage exactly.** `pattern_sequence_ref` halved and divided in float where the chip floors, so its parity was relaxed to `Q8_TOL` 0.02 once they parted. Now it keeps alpha and n per pattern as the chip does, and floors after every division (`cycle_choice_ref.q8`: the ceiling's halving, the remap's tiling and summed halvings, a table row's halving). L3 is exact: every count, and every probability within 1e-5. S3 in the table's replay is `Q8Repetition`.
- **Cost:** `sizeof(PatternSequence)` 746 → 796 B (the 4 held outliers as bits, 44 B; recency 4 B; counters). R6: see §8.
- **Tests:**
  - **L1** (`test_pattern_sequence.py`, 28): A B A B, A B A C and the horizons re-derived for the founding (the table first predicts exactly at cycle 5; the choice passes at cycle 68); new known answers: false events on B cycles found nothing (2 stored throughout, F 1 on the clean tail); a new section replaces the two least recently matched patterns (A and B, 34 cycles stale); the snap and the match stay inside the cycle; the gate's verdicts are learned.
  - **Mutants, must fail:** founding any outlier (as before), never replacing, circular matching, circular snap, learning the raw hits.
  - **L3** (`test_pattern_sequence_parity.py`): exact, on random streams with keep masks and section changes, an edge stream (kicks on the first and last bins), and the 10,000-cycle ceiling. Driver mutants: founding any outlier, never replacing, circular matching, no Q8 floor.
  - **C++ units** re-derived the same way.
  - **M1** (`test_ceiling_study.py`): A11's PS F is 1 on every bar but the first scored one, (n − 1 + 6/7)/n; A B A C after B is (n − 1.5)/(n − 0.5).

### 4.19 Sidechain pumping as kick evidence (conditional on M3)

**Why:** the "kick-band" events are bass events where bass lines move under the kicks (precision 0.31 on reggaeton, 0.35 on dnb-liquid, 0.49 on amapiano, §9), which is why S3's bins lose to the fold. A ducking score per event could say which events are kicks. Built only if M3 (§4.15) separates kicks from bass notes.

**Design:**
- Per un-biased kick event, the dip M3 defines (the same reference function, frozen from M3), in the low and pad bands 30–300 ms after the event: a per-event score `duck`, in dB relative to the band's own level just before (scale-free). Research §5: Q didn't carry across mics, so every new score needs scale-free inputs.
- A 16-bin fold of the dips per slot (research candidate 5).
- **It is confirmation, not detection:** the duck follows the kick by tens of ms, so the score is ready up to 300 ms after the event. That suits S3, which updates at cycle ends, not the picker.
- **Reported only.** Weighting S3's evidence by `duck` would be a later phase 4 step.
- **Cost:** about 0.1 KB (research, derived). Both chips.

**Test plan:**
- **L1** (synthetic band levels): a 6 dB dip gives `duck` 6 ± 0.1 dB; no dip gives 0; a dip that starts before the event gives 0; the same levels 20 dB lower give the same `duck`.
- **L2:**
  - A12p (§4.15): `duck` separates kick events from bass-note events, AUROC ≥ 0.9, at the device level (−50 dB) and 20 dB below it;
  - A12 as it is: AUROC within 0.5 ± 0.1;
  - A1: `duck` near 0 (no sidechain).
- **L3:** within 1e-4 dB of the reference on A1–A13, A12p and the reviews.
- **L4:** byte-identical existing columns.
- **L5, the deciding measurement:** kick-event precision on reggaeton, dnb-liquid and amapiano with events ranked by `duck`; within-track AUROC, kick against bass event, per track. Then offline: S3's bins with events weighted by `duck` against unweighted, T3 against the fold (the "9 of 11" comparison, §9). The bar: the AUROC sign right on most tracks that pump (tracks near 0.5 without pumping are expected); T3 from S3's bins up on the moving-bass tracks.
- **L6:** both chips, cost within R6.
- **Mutation:** `duck` on the raw level (not relative) fails the −20 dB case; a window that starts at the event (not 30 ms after) fails A1, where the kick's own decay fills the window; events from the picked onsets fail the R3 test of §4.4.

**The L5 measurement, offline, before any build (designed 2026-12-06; `tests/tracker/pumping_study.py`, tracker-study `pumping`).** M3 met its rule on the pad band, so this section's own deciding measurement runs first.
- **Events:** the chip's kick events (RhythmSignals' count steps), at the kick events' known lag; K and B as M3. `duck` is M3's frozen reference (`ducking_study.dip`, pad band), anchored as M3 anchored it.
- **The ranking:** within-track AUROC, K against B; precision of the events dipping more than 0, 1 and 3 dB, against all events.
- **As evidence, a causal, label-free rule** (set on the synthetic A1, A12 and A12p only, never on the reviews):
  - an event's `duck` is decided once its window has ended (the next event or 300 ms) and the frame holding its last centre has ended;
  - pumping is in force while at least half of the last 32 decided, scored events dipped more than 1 dB (M3's "dipping");
  - an event decided not to dip while pumping is in force is rejected; an unscored one never is;
  - at each cycle call, S3's evidence is the chip's events less those already rejected. An event not yet decided counts: S3 learns at cycle ends, and a dip comes up to 300 ms later.
  - A second stream applies every event's final decision, as if S3 waited 300 ms for each dip. It is not causal at h = 1 (a cycle learned 300 ms late is a horizon later), so its fair comparison is at h = 2.
  - **The gate's limit, found by L2:** on A12 (moving bass, no sidechain) a third of the events dip more than 1 dB from the bass line's own dynamics and the frame analysis's beating; on A12p, half. A first choice (a third over 16 events) dropped 38% of A12's events. Half over 32 drops 14% of A12's (recall −16%, no precision gain) and keeps A12p's separation (precision 0.54 → 0.76, recall 0.92). The share of dipping events separates the two cases only partly.
- **Through the memories** (S3's 1×, the table, the cycle choice and the bar oracle at the chip's cycles and lock, `snare_memory_study`'s loops): all events (the chip's own predictions), the causal stream, the decided stream, the human kicks; T3 at h = 1, 2 and 4; the fold's own T3 beside S3's 1×.
- **The rule (this section's L5 bar, as written):** the AUROC's sign right on most tracks that pump (a track pumps when its K events' median `duck` is at least 1 dB, with at least 10 scored events of each class), **and** S3's 1× T3 (h = 1) up with the causal stream on each of reggaeton, dnb-liquid and amapiano. Both: build on the chip, reported only. The plan's usual evidence bar (chosen, h = 1: mean up and no track down by more than 0.02) is reported beside it.
- **Tests** (`test_pumping_study.py`, before any review is measured):
  - **L0:** precision above a threshold; the decision frame; the causal stream (pending and unscored events kept); the event table on synthetic band levels (K dipping 6 dB: AUROC 1, precision 0.5 → K / (K + 16), recall unchanged; no dips: everything kept).
  - **L1:** pumping in force (the window, the share, the strict 1 dB, unscored events ignored); rejections from earlier decisions only, in decision order; the decision rule's known answers.
  - **L2** (harness): A12p (AUROC ≥ 0.9; precision kept at least 0.1 above all; recall within 0.1); A1 (everything kept); A12 (AUROC within 0.5 ± 0.1, the gate's limit as above).
  - **Mutants, must fail:** a look-ahead stream (the final decision applied before it is made); the rule without the gate; unscored events dropped.
- **Result (2026-12-06, §9):** every test passed; the AUROC half of the rule is met (10 of 10 pumping tracks), the T3 half is missed (0 of 3 moving-bass tracks up), so **build on the chip: no**. Ranking by `duck` lifts kick-event precision on 13 of 15 tracks, but on only one of the three it was for.


#### C++ port (2026-12-25): built on both chips, reported only

The owner's roadmap ports every feature before part C judges them in combination (owner, 2026-12-24); the L5 study's "build on the chip: no" above is not a retirement. `blinky-things/audio/Pumping.h`, a member of `RhythmSignals` fed in `onFrame` with the frame's 11 pre-compressor band means and the un-biased kick events (the kick evidence's inputs), is the one implementation:
- **The level:** the pad band (bands 3–5, FFT bins 7–19) as the frame dump's bin-weighted mean, 20 log10, in a 32-frame float ring.
- **The frames:** M3's windows in seconds, at the kick events' known lag (21.7 ms) and each frame ending at f/62.5 s, become whole frames with no ties. For an event at e: pre e−7..e−2; window e+2..e+17, cut at e2−1 by a next event e2 ≤ e+18; late from e+12 (e2−6); decided on e+20 (e2+1). The unit test derives these from the seconds for every e and e2.
- **The dip and the rule:** as M3 and the L5 study set them (3-frame running median, the return condition; in force with half of the last 32 decided, scored events dipping more than 1 dB; a decided non-dip rejected while in force; unscored never).
- **Outputs:** stream `dk` (the latest scored event's duck, dB) and `pmp` (pumping in force, null until 32 scored); harness columns `duck`, `pump`, `--pumping-dump` (every decided event: frame, decision frame, scored, duck, rejected, the state it was judged by) and `--pump-band=low` (host only, M3's second band). A lost event fails a harness run.
- **One implementation:** the Python dip and rule are deleted. M3's study, the L5 study and the contribution study's `pump` streams read the chip's dump.
- **RAM:** `sizeof(RhythmSignals)` 4780 → 5016 B on both chips, under R6's 5 KB.

**Tests (all before any number):**
- **L1** `tests/unit/test_pumping.cpp`, in CI at -O1 and -Ofast under UBSan, with 9 must-fail mutants (`PUMP_MUTANT`: the raw level, the window from the event, no gate, unscored rejected, the event in its own history, a non-strict 1 dB, a 16-event window, no return condition, the baseline past the event), each caught. Cases:
  - the level against a double; the frames against the definition in seconds;
  - a 6 dB duck reads 6 dB, at −40 and −60 dB, and from the onset;
  - no dip on a flat level, a dip that starts before the event, a dip on the attack's frames only, a continuing decay, a swell, an earlier duck's release;
  - the window ends at the next event; a close pair unscored; the decision frames;
  - the rule (32 needed, exactly half, strict 1 dB, unscored ignored, earlier decisions only); a jump in frames.
- **L2** (`test_ducking_study.py`, `test_pumping_study.py`, on the chip's dump): A12p separates (AUROC ≥ 0.9) and the rule drops bass notes; A12 at 0.5 ± 0.1 with the gate's limit; A1 keeps everything.
- **L3** (one-off, before the Python was deleted): on A1–A17, A2d, A12h, A12p, A13h, A15c and the 18 reviews, both bands on A12, A12p and the reviews (57 runs, 14,671 events): every decision frame, scoring and rejection equal to the Python's, ducks within 1.2×10⁻⁵ dB.
- **L4:** on A1–A13, A12h, A12p, A13h, A16 and A17, every harness output byte-identical to staging (rows less the two new columns, signals trace, pattern, ACF and frame dumps).
- **L5** is the study above (2026-12-06), unchanged by the port: the C++ gives the same ducks and rejections.
- **L6** on the PR: `dk` and `pmp` in range on both chips, `rsBytes` 5016, `frames_late` 0.
### 4.20 Section truth (owner answer 3; prerequisite for the structure items)

**Why:** phrase and structure signals have no truth today: novelty fired twice in 11 labelled tracks (§9). The owner's order (2026-12-04):
1. Section markers in the drum reviewer, in blinky_time's labels-service: per-track section start markers, with optional types (intro, build, drop, breakdown, outro, other) and a `sections_reviewed` flag. Done (blinky_time#565).
2. Automatic seed markers from the kick and snare labels and from harmonic changes. Seeds, never truth. Done (blinky-corpus#56, blinky_time#567): the seeds are `edm/section_seeds/<stem>.json` in the corpus (`scripts/section_seeds.py`, rules in `blinky_scoring/section_seeds.py`), drawn hollow in the reviewer for the owner to use, move, retype or ignore; the studies' reader is `blinky_scoring.sections.load_reviewed_sections`, with the L0 and mutation tests below in the corpus.
3. The owner corrects them on the 18 test tracks.

Nothing structural (M1's phrase part, §4.21, S4's truth) is measured before step 3 on a track.

**What this plan needs from it:**
- **The reader:** studies take section starts only from reviews with `sections_reviewed: true`, the same rule as `complete: true` for drums (R2). A track with seeds only is skipped and listed, never scored.
- **The seed rules** (where they live is the labels-service's call; their tests go with them):
  - a seed where the bar pattern of the kick and snare labels changes and stays changed for at least 2 bars, placed on the downbeat;
  - a breakdown seed where the kicks stop for several bars, and a drop seed where they return (Yadati 2018: a break is "usually marked by the removal of the bass drum");
  - a harmonic-change seed from an offline chroma novelty (offline, so the chip's pitch limit, research §2.5, doesn't apply).
- **The seeds are scored** once the owner has corrected them: hit rate within 0.5 s and 3 s (mir_eval's boundary measure, literature §6) against the owner's markers. Reported only: it says how good a starting point the seeds are.

**Test plan (the seed rules and the reader):**
- **L0:**
  - a pattern change at bar 33 → one seed at bar 33;
  - a one-bar fill → no seed;
  - a 16-bar gap in the kicks → a breakdown seed at its start and a drop seed at its end;
  - an extra bar before a section (Rocha 2013) → the seed on the actual change, not on the 8-bar grid;
  - the reader: a track with `sections_reviewed: false` is skipped and listed; one with true and no types still gives its starts.
- **Mutation:** a seed rule that fires on single-bar changes fails the fill case; seeds snapped to an 8-bar grid fail the extra-bar case; a reader that falls back to seeds when markers are missing fails the skip case (no silent fallback).

### 4.21 Phrase position, multi-cue bar voting, breakdown and drop events (low priority; after section truth)

**Owner answer 2:** phrase and section prediction are useful, low priority, and follow section truth (§4.20). These are written at the level the evidence allows. The designs firm up after M1's phrase part has run on the owner's reviewed sections.

**What the evidence says** (research §2.6, §2.7):
- EDM phrasing is regular but not strict: 156 of 160 dnb songs had every boundary on a multiple of 8 bars (Vande Veire 2018); most EDM-CUE tracks follow 16-bar, then 8-bar phrasing (Argüello 2024); 81% of Harmonix segments start on a downbeat.
- Producers add extra bars (Rocha 2013); 36% of an every-4-bars rule's misses are tracks with no strict 4-bar period (Zehren 2020).
- No causal structure tracker is published (Nieto 2020).
- Long accumulation wins for bar phase: a per-beat downbeat classifier right 75.4% of the time is right 95.3–98.1% summed over the song (Vande Veire).

**(a) Phrase position** (candidate 4):
- **Design:** a bar counter mod 8 and 16, re-phased when a breakdown or drop (c) lands within a bar of the predicted boundary. Reported: phrase position, and "change expected" in a phrase's last bar. Its later use: S3 doesn't reset on a fill in a phrase's last bar (4x). It counts bars only where the held cycle's relation to the bar is known (§4.7, §10). About 16 B.
- **Decided by M1:** do breaks concentrate in bars 8 and 16?
- **L1:** 64 bars with a drop at bar 33 → re-phased there; a breakdown one bar early (an extra bar) → re-phased to it; a breakdown 3 bars off the grid → not re-phased; "change expected" only in bars 8 and 16.
- **L2:** A5's fills fall where "change expected" is true.
- **L5:** T3 across phrase boundaries; S3 reset counts on A5 and the reviews; predicted boundaries against the owner's markers (hit rate within one bar).
- **Mutation:** no re-phasing fails the drop case; re-phasing at any distance fails the 3-bars-off case.

**(b) Multi-cue bar-position vote** (candidate 6):
- **Design:** per slot, leaky sums of low-band and high-band onsets with a time constant in seconds, minutes long (Goto's 0.99 per beat is about 100 beats). The peak gives a bar-phase vote independent of the accent. Spectral change (candidate 8) is not an input while 8 is deferred (§4.23). About 0.2 KB.
- **Caution:** the slots are placed by today's phase, so its vote on that phase is a closed loop if it is ever used (L10, §5.4).
- **Decided by:** whether its disagreement with the accent flags wrong T3 windows (AUROC, §6 bar). Then, possibly, as an observation in the phase filter (§4.17).
- **L1:** low-band onsets on beat 1 and high on 2 and 4 → the peak at slot 0; the accent shifted one beat → disagreement of one beat; the time constant within 10% on a step change; a breakbeat that restarts on 1 and 3 → two peaks, documented without a claim about which is beat 1 (literature §2.5: beat 1 against 3 is the recurring failure).
- **L2:** A1, A4 and A6.
- **Mutation:** a pure sum (no leak) fails the time-constant case; slots placed by the vote's own output fail the independence case.

**(c) Breakdown and drop events** (candidate 7):
- **Design:** a breakdown when kick events are absent for several seconds; a drop when kicks and the low band return after it. The threshold is in seconds (R5), set on the owner's typed markers. The chip already sees both as rhythm presence and S3's freeze. About 16 B.
- **Its use:** recall after sections (4b's slot cache): after a breakdown, does the pattern that returns match the stored one? Yadati 2018: 80% of drops sit on a structure boundary. Vande Veire: a low-to-high loudness change matched the drop in 82.4% of 160 dnb songs.
- **L1:** kicks absent 15 s, then back → one breakdown, and one drop at the return frame ±1; a 1 s gap → nothing; the same gap at a different tempo → the same events (seconds, not cycles).
- **L2:** A3 → one breakdown and one drop, within one cycle of the drums' return.
- **L5:** events against the owner's markers (hit rate within 0.5 s and 3 s, and types where given); T3 in the 15 s after a drop, with and without slot-cache recall (4b).
- **Mutation:** a threshold in cycles fails the tempo case.

### 4.22 Swing-aware slots (conditional on M2)

**Why:** on swung material (garage, amapiano, afrobeat) off-16th hits land late, and a large enough offset puts them in the wrong slot. Research §2.3 rates it low priority: typical swing stays inside T3's ±50 ms and inside a 16th slot. Built only if M2 (§4.14) finds a track above about 25 ms.

**Design:** a per-track offset for the odd 16th slots, estimated in the periodicity domain on the high-band flux (Dittmar 2015: the ACF beat picked onsets) and held as a slowly changing per-track constant (Fuentes 2019: microtiming profiles change very slowly). It is applied where events go into slots (S3's bins) and where predictions are placed. About 16 B.

**Test plan:**
- **L1:** off-16ths 30 ms late → offset 30 ± 2 ms; straight → 0; triplet swing at 128 BPM → 39 ± 2 ms (as M2); swung hits then land in their own slot.
- **L2:** **A1s, new:** A1 with its off-16th hits delayed by a set offset (generator tests as §3.2). The offset is found within 2 ms. On A1 itself it is 0 and T3 is unchanged.
- **L3, L4:** as the other signals.
- **L5:** T3 and T3s on the tracks M2 names, with and without the offset.
- **Mutation:** the offset applied to the even slots fails the 30 ms case; an estimate from the picked onsets fails the R3 test of §4.4.

### 4.23 Deferred, not planned

- **Chord-change score** (candidate 8; Goto-style spectral change per beat, about 0.2 KB). The evidence on dance music is weak: a chroma-only heuristic was 8 points worse on Ballroom (Durand 2017), and chroma systems do worse where bars are defined by rhythm (Böck & Davies 2020). It was only ever an input to the multi-cue vote (§4.21b), itself low priority. Real chroma and bass pitch (candidate 12) need a 4096-sample window, on the S3 only, and wait for 8 to show value. Offline harmonic-change seeds (§4.20) are a different use.
- **Crash at phrase starts** (candidate 10). Evidence only from pop MIDI (a crash on a downbeat about 3× as likely to start a top-level phrase; Jiang 2022), with no audio or EDM measurement. It waits until phrase boundaries have truth (§4.20) and M1 has run, then is measured by its hit rate at those boundaries, and dropped if near chance.
- **The S3 rhythm network and the offline teachers** (candidates 11–12, research §4.2–4.3). Owner answer 1: no new model training for now. Programmatic detection comes first, then a look at where NN assistance helps most. If it returns, CLAUDE.md's rule still applies (no beat-tracker output as training targets): a pattern-continuation target from the human or ADTOF drum labels avoids beat labels entirely (research §2.9).

### 4.24 Cycle choice: predict over a bar where that predicts better (§7 item 9)

> **Removed 2026-12-08** (owner). Given the same kick input, the cycle choice never beat the fold's own rule, and nothing on the chip read it: §9, "The memories against the fold". `CycleChoice.h`, its stream fields (`ccm`, `ccf`, `cc1`), its harness outputs and its references and tests are gone. Its study, `cycle_choice`, is now `memory_fold`: S3's 1× against the fold, with the same timing, return and steady splits. The rest of this section is its history.

**Question:** the tracker's cycle is about a beat most of the time (§4.7), while a 4-beat bar predicts better than the tracker's multiple on 10 of 15 tracks at the human grid (D4, §9: trap 0.36 → 0.67, techno-machine 0.52 → 0.80) and worse on 4 (trance-party −0.18, techno-dub −0.12). M1's two-bar gain (+0.35, +0.47 F on dnb-energetic and dubstep) needs a cycle at least a bar long, and the chip holds a beat (dubstep, 94% of cycles) or two beats (dnb-energetic, 75%). Can the chip choose, causally and per section, the cycle that has been predicting the kicks better?

**Reported only (R1).** A shadow prediction beside S3's. It moves no period, phase or bias, and nothing the LEDs read. S3's counts and outputs (`rp`, `rn`), the pattern-sequence table's (`rps`, `rpc`, `psk`) and every other existing output are byte-identical with it on or off (L4). The same header runs on both chips.

**What the design rests on:**
- **Memory longer than the beat, phase-aligned to it:** a bar-pointer state holds the position in the bar, and its patterns live at that position (Whiteley 2006 [V]). Bar patterns are folds of one bar (Dixon 2004 [V]). Here the bar is m of S3's cycles, cut at the tracker's own wraps, so no downbeat is needed: a pattern that repeats every m cycles folds the same from any of them (patterns fold the same at any period multiple: `COUPLED_RHYTHM_LITERATURE_2026_12.md`'s preamble).
- **The bar length is the decision that matters:** "a wrong class means a wrong bar length" (Holzapfel 2014, with errata [V]). Peeters 2005 [V] found ratios 1/3, 2/3, 1, 2, 3 and 4 of the beat the most informative for rhythm, so ×3 is a candidate beside ×2 and ×4.
- **Choose by realised prediction, causally:** each candidate is judged by how its predictions made before each cycle scored once the cycle arrived. This is the prequential principle (Dawid 1984 [U]), and IDyOM's short-term model "takes control as the piece repeats" by its predictive record (Pearce 2005 [V]). Recent cycles weigh more, since the best predictor changes with the section (Herbster & Warmuth 1998, "tracking the best expert" [U]).
- **The score is F on the predicted hits, not repPred.** T3 scores F (§6), and §9 found that summed repPred chooses the table on dubstep, where it doesn't help, and loses 0.035 on techno-minimal-emotion, where the table alone gains 0.069. #290 proposed F; it is the rule here.
- **Switching needs a lead held over time:** Davies & Plumbley 2007 [V] switch only when the new state is consistent for about 4.5 s (S1's `T_switch`); Robertson 2011 [V] uses hysteresis. Whiteley 2006 changes meter and pattern only at a bar line; here every candidate predicts every held cycle, so a switch at any wrap changes only which prediction is read.
- **Horizons:** MIREX Patterns for Prediction (Janssen 2019 [V]) scores accuracy against distance into the future; a cycle that is right decays slowly (§6).

**Design (`blinky-things/audio/CycleChoice.h`, owned by `RhythmSignals`, driven from S3's `scoreCycle` with S3's own per-cycle kick hits: un-biased kick events, R3):**
- **The candidates are ×2, ×3 and ×4 of S3's cycle when they form.** They form whenever S3's counts reset: activation, a cross-family reset, the 30 s silence. At that moment S3's cycle has nb₀ bins (S3's 32 ms bins), and candidate m is a circular bar of m·nb₀ of the same bins, with Beta counts per bin (Q8 α and β as S3's, Jeffreys prior).
  - **Storage:** one pool of 216 bins (864 B), allocated in the order ×4, ×2, ×3 while it fits. 216 = 9 × 24 holds all three on dnb-energetic's two-beat cycle (24 bins, so ×4 is 96 bins, two bars at 174 BPM). On a beat cycle at 128 BPM (16 bins) all three fit (144). On a two-beat cycle at 128 BPM (32 bins) ×4 and ×2 fit and ×3 does not.
  - **Their lengths are fixed in time until S3's next reset.** S3's within-family remaps (×2, ×½, ×4, ×¼; same bin width) don't move them: a bar of four beats stays four beats when the tracker flips between one and two beats (dnb-energetic's ×1/×2 flips). A candidate no longer than S3's current cycle is dormant: not learned, not scored, not choosable (its counts kept).
  - **The limit:** what the candidates span depends on S3's cycle when they formed. Formed on a beat: 2, 3 and 4 beats (a bar, not two). Formed on two beats: 4, 6 and 8 beats (a bar and two bars). Formed on half a beat: 1, 1.5 and 2 beats, so no bar. L2 and L5 report which (the held cycle and the candidate lengths in human beats).
- **Phase-aligned to the held phase, then following time:** each candidate keeps a pointer, the bin of its bar where the next S3 cycle starts, anchored at a held wrap. Every cycle S3 sees while active (learned, frozen or off the lock) advances it by the time from its start to the next cycle's start, in S3's current bins, rounded: S3's bins for contiguous cycles. (As designed it counted wraps; the A11 L2 test changed it, see "As built".)
- **Learning (each cycle S3 learns: on the lock, not frozen):** S3's hit mask for the cycle (nb bins, its collection window) is written at the pointer, circularly, into each awake candidate. Before writing, S3's ±1-bin snap (§4.7) against the candidate's p at those bins, within the cycle's segment only: a hit never moves into another cycle's bins. Then α += hit, β += miss per bin, S3's ceiling (α + β over 200 halves both), and the pointer advances. Since 2026-12-06 (owner-approved; §4.25, "The kick gate") a hit the kick gate drops still takes part in the snap and is learned as a miss where it lands; scoring reads every hit.
- **Prediction of the coming cycle:** a candidate's predicted hits are its bar's circular local maxima (≥ left, > right) with p ≥ 0.4 (M1's reading, §4.13), among bins learned as a hit (α > 0; until 2026-12-08 "learned at least once", α + β > 0, which an unvisited segment's flat 0.5 needed. A code review found that a bin seen only as misses, whose β a novelty quarter or a ×4 remap took to ¼ or less, has p = 0.5 / (β + 1) ≥ 0.4 and was predicted where no hit was ever heard. L1 `test_a_bin_never_hit_is_never_predicted` and the C++ unit, with a must-fail mutant. The table's reading needs α above its right neighbour's, so α > 0 already); the coming cycle's are those in the nb bins from its pointer. h cycles ahead: from pointer + (h − 1)·nb. S3's 1× is read the same way on S3's own p (the same at every horizon). Every comparison is exact in the Q8 integers (cross-multiplied), so the chip and the reference read the same bins.
- **Scoring, causal:** at each cycle S3 learns, before anything learns it, the 1× and every awake candidate's prediction of that cycle (from the counts before it) is matched against its hits: the maximum one-to-one matching within ±1 bin, not circular (a hit at the cycle's first bin and a prediction at its last are a cycle apart). Per predictor c: matches m_c, and d_c = hits + predictions. Leaky sums in seconds: M_c ← λM_c + m_c, D_c ← λD_c + d_c, λ = exp(−T/τ), T the cycle's length in seconds, τ = 16 s (about one 8-bar phrase at 120 BPM: a one-bar fill weighs about an eighth). F_c = 2M_c/D_c, undefined while D_c = 0. Cycles with no hits count (a predicted kick that doesn't come is a false prediction).
- **The choice and its hysteresis (R5: seconds):**
  - the incumbent starts as 1× at every new section;
  - after each scored cycle, the challenger is the predictor with the highest F other than the incumbent (undefined F counts as 0; ties to the shorter cycle);
  - while the same challenger leads the incumbent by more than 0.05 (D4's margin), its lead time grows by the cycle's length; otherwise it restarts at 0;
  - after 4.5 s of lead (S1's `T_switch`, Davies & Plumbley's ≈ 4.5 s), the challenger becomes the incumbent;
  - a dormant incumbent hands back to 1× at once, on every cycle S3 sees (as built: on learned cycles only at first; L6 found it).
- **Sections, as S3 (§4.7):**
  - S3's reset (activation, cross-family, 30 s of silence): the candidates re-form, and the section restarts (1×, sums zeroed);
  - S3's novelty event: the candidates' counts ×0.25 as S3's, and the section restarts;
  - S3's freeze (2–30 s without kicks): nothing learns or scores; the pointers advance;
  - S3's within-family remap: the candidates keep their counts and lengths, the sums carry on, and the 1× carries on with S3's remapped counts.
- **What S3 and the pattern-sequence table follow: unchanged, S3's held cycle.** The candidates add predictions; they don't move S3. Moving the table to the chosen cycle would change its outputs (`rps`, `rpc`, `psk`), and a second table on the chip would cost about 750 B more (§8). So **whether the two-bar table should follow the chosen cycle is measured offline first:** L5 runs the table's reference (`pattern_sequence_ref.TableRef`, which L3 shows equals the chip's table) over each candidate's bars, from the chip's kick events, and reads the chosen candidate's. That is a two-bar memory on dnb-energetic and dubstep if a bar is chosen there. Moving the chip's table is a later step, only if that measurement earns it.
- **A cycle cut short by the next start** (2026-12-08, §4.7): every predictor is scored over the cycle's heard bins only (a prediction after the next start is neither right nor wrong), and the candidates learn those bins of their segment; the pointers still step by the cycle's time.
- **Snares:** none in the choice (kicks only, as S3). No beat-3 rule, or any rule about where a snare falls.
- **Reported:** stream `ccm` (the chosen cycle in S3 cycles: 1 for the 1×, else the candidate's length ÷ S3's cycle), `ccf` (the chosen predictor's F; null while undefined), `cc1` (the 1×'s F; null while undefined). Harness columns `cc_mult`, `cc_f`, `cc_f1`; the trace's fields after the table's four; `--cc-dump=PATH` (after every cycle call: the choice, each candidate's length, pointer, awake flag, sums and bar p); `--no-cycle-choice=1`; `--cc-driver` (the header driven directly, as `--ps-driver`).
- **Cost (derived; L6 measures):** about 0.93 KB (the 864 B pool, pointers, sums and the choice), so `rsBytes` about 3.2 KB of R6's 4 KB. Per learned cycle a few hundred integer comparisons and one pass over at most 216 bins: tens of µs on the nRF52840, about 1–2 µs per frame on average.

**Test plan** (every layer before any measurement, R9; expected values derived in the tests from the inputs, never from the reference's output):
- **L1, the reference** (`tests/tracker/cycle_choice_ref.py`, written from this section, float64 numpy, independent of the C++: S3's own `repetition.snap` and `n_bins`, a maximum matching by augmenting paths where the chip uses a greedy scan; `test_cycle_choice.py`), known answers on a beat cycle (nb = 16) unless named:
  - **a beat-periodic one-bar pattern** (a kick on every beat): 1× from the second cycle, ×2 from the third, ×4 from the fifth each predict every cycle exactly (F 1 per cycle); no candidate ever leads by more than 0.05, so 1× is chosen on every cycle;
  - **a pattern that only repeats at the bar** (a kick on beat 1 of 4): 1× predicts a kick only in its first cycles (the 2nd, 3rd and 6th; after that its p stays below 0.4), so its F → 0; ×4 predicts every cycle from the second bar (F → 1); ×2 predicts the kick on every other beat (F 2/3). ×4 is chosen at the cycle derived from the sums, λ and 4.5 s;
  - **×3 meter** (a kick on beat 1 of 3): ×3 chosen at its derived cycle; ×2 and ×4 don't fold it;
  - **a section change** (32 beats of a kick per beat, then a kick on beat 1 of 4): ×4 chosen within the derived number of bars after the change;
  - **a fill** (×4 chosen; one bar in 8 different): the choice stays ×4, nothing resets;
  - **phase alignment:** frozen cycles (a 4 s gap on the lock) and an off-lock cycle of 1.5 S3 cycles keep the bar aligned: the first bar after them is predicted exactly;
  - **S3's rules:** a within-family remap keeps counts, lengths and sums; a candidate no longer than S3's cycle is dormant, and a dormant incumbent hands back to 1×; a cross-family reset and the 30 s silence re-form; novelty ×0.25 and the section restarts; the ceiling holds over 10,000 cycles;
  - **the pool:** 16-bin and 24-bin cycles get all three candidates; 32 bins get ×4 and ×2; 56 bins (a 2-beat cycle at 67 BPM) get ×2 alone;
  - **matching and reading:** known small cases (one-to-one, ±1 bin, not across the cycle's edge; plateaus; p exactly 0.4);
  - **hysteresis:** a lead of more than 0.05 held 4.5 s switches, held less doesn't; a lead of exactly 0.05 never does; ties go to the shorter cycle;
  - **causality:** changing the hits from cycle k on changes no prediction, sum or choice before cycle k;
  - **horizons:** h ahead reads pointer + (h − 1)·nb.
- **Mutation (§3.3), kept as must-fail cases running the real reference:** scoring after learning (non-causal); a candidate whose pointer starts half a cycle off the held wraps (not phase-aligned); pointers that don't advance on frozen or off-lock cycles; no hysteresis (switch on any lead at once); ties to the longer cycle; matching circular across the cycle's edge; the snap crossing into the neighbouring cycle's bins; no re-form at S3's reset; the section not restarted at novelty.
- **L2, the harness on synthetic audio** (`test_cycle_choice_harness.py`). Each test first records which multiple of the beat S3's cycle is and the candidates' lengths in beats, then asserts for that cycle:
  - A1: 1× chosen on every cycle (`ccm` 1), and the chosen prediction is 1×'s;
  - A11 (two-bar pattern at 124 BPM; the tracker held two beats on 88% of cycles in #287's run): with candidates formed on two beats, the 8-beat (two-bar) candidate is chosen within the bound derived from A11's truth, and its predictions meet A11's moved kick where 1×'s can't; formed on a beat, no two-bar candidate exists and no gain is expected (the limit, documented);
  - A4 (four-on-the-floor, then a one-bar breakbeat from 30 s): 1× before the change; after it the bar candidate is chosen within the derived bound if S3's cycle is a beat;
  - A5 (breakbeat at 174 BPM, a fill every 8 bars): once the bar is chosen, the fills don't switch it away;
  - A1–A13: the fields in range on every cycle (`ccm` in [1, 8], F in [0, 1]).
  A new scenario is added only if these leave a rule unexercised on audio.
- **L3, parity of the C++ with the reference** (`test_cycle_choice_parity.py`): `--cc-driver` against the reference on random streams (formation, learning, freezes, off-lock advances, remaps, dormancy, novelty, resets, the 10,000-cycle ceiling): every count, pointer and predicted bin identical while the Q8 counts are exact; sums within 1e-5; the choice identical except within 1e-4 of the margin. The full harness on A1–A13 and on all 18 corpus tracks (`rhythm_signals_corpus.py`): the reference replays the chip's cycles, lock and kick events, and every field and dumped prediction is compared after every cycle call.
- **L4, no influence:** with `--no-cycle-choice=1`, every pre-existing output is byte-identical (the harness rows without the new columns, the trace without the new fields, the pattern-sequence dump, the pattern dump, the frame dump, the ACF trace) on A1–A13 and all 18 corpus tracks; and the choice really was on in one run and off in the other.
- **L6, on both chips (the PR's hardware gate):** `ccm`, `ccf` and `cc1` present and in range (blinky_time's rhythm-signals check, as for `rps`); `rsBytes` under 4 KB; `rsUs` within 200 µs; `frames_late` 0.
- **L0 of the study** (`test_cycle_choice_study.py`): predictions placed over the coming cycle and extrapolated by horizon (no later wrap read); the fixed bar (the predictor nearest 4 human beats, within 4%) picked correctly; the offline table over a candidate's bars predicts an A B A B bar sequence; a look-ahead mutant fails.
- **L5, only after every layer above passes** (`tracker-study.yml`, study `cycle_choice`, test gate on): per complete review, T3 at horizons 1, 2 and 4 and T3s (the reference driven by the human snares at the chip's cycles) for today's multiple (S3's 1×), the fixed bar and the chosen cycle; the share of cycles each candidate is chosen, in human beats; the offline table on the chosen cycle against M1's P2 and PS on dnb-energetic and dubstep. **Proposed bar (the owner may change it): mean T3 up (chosen against 1×), and no track down by more than 0.02.** It stays reported only; any influence is a separate owner decision.

**If a test contradicts this design,** the PR says so and this section records it, as §4.18's "What the tests found" does.

**As built (2026-12-05, #294; reported only).** `blinky-things/audio/CycleChoice.h`, owned by `RhythmSignals`; stream `ccm`, `ccf`, `cc1`; harness `cc_mult`, `cc_f`, `cc_f1`, `--cc-dump`, `--no-cycle-choice=1`, `--cc-driver`. The box's rhythm-signals check carries the three fields (blinky_time#573, #578).

**What the tests found against this section (each recorded in its test):**
1. **The bars follow time, not wrap counts** (found by L2 on A11). With the truth as the kick evidence over the chip's own A11 cycles, the two-bar candidate was never chosen: the tracker's phase corrections start some cycles 0.2–0.45 beat off, and a pointer that counted wraps wrote those cycles' hits into the wrong bar bins. The pointer now steps by the time from a cycle's start to the next one's, in S3's current bins, rounded (S3's bins for contiguous cycles; an off-lock or frozen cycle the same way). The bar is anchored at a held wrap and keeps time: a cycle that starts off the beat writes its hits where they fell. L1 known answer (a 0.1 s phase correction) and a must-fail mutant (wrap-counted).
2. **A dormant incumbent hands back on every cycle S3 sees, not only learned ones** (found by L6: `ccm` 0.5 on the chip). S3's cycle grew past the chosen candidate on a frozen cycle, and the rule ran only on learned cycles, in the chip and in the reference alike, so L3 couldn't see it. L1 known answer and a must-fail mutant.
3. **"Chosen at the derived cycle" on A11** was first written as "by 15 s": wrong, it started the lead when the two-bar candidate first predicts and ignored its first pass's zeros in the leaky sums. On exact two-beat cycles the lead starts at cycle 9 and the choice comes at cycle 13 after formation (L1, derived from the Beta formula). On the chip's own cycles (the truth as evidence) the bound is 13 + 5 per irregular cycle; it came at cycle 14.
4. **The 1× is a challenger like any other.** A5's L2 assumed only a new section could return the choice to 1×; the design lets the 1× win the hysteresis (it did, at about 29 s). The test checks every switch is a new section, a dormant hand-back or a completed 4.5 s lead.
5. **On A11 the chip's own kick events don't separate the two-bar candidate** (1× and two-bar F about 0.7 each): the gain needs the evidence, as §9 found for the table.
6. **On A5 S3 formed on 1.5 beats** (the off-family hold of A13), so no candidate is a bar there: the limit this section names.

**L3 is exact, with no state taken from the chip.** The references model the chip's Q8 storage as a separate rounding step: `cycle_choice_ref.q8` after each division of a candidate's counts (the novelty quarter, the ceiling's halving), and `Q8Repetition` for S3, flooring after each update. That equals the chip's flooring at each division because floor((x + c)/2) = floor((floor(x) + c)/2) for whole c; it adds the chip's ceiling on a remap to a shorter cycle. Every count and pointer must match on every cycle of A1–A13 and the 18 corpus tracks. The choice is float32 on the chip and float64 in the reference: a decision the chip takes the other way is accepted only if it is one of the reference's outcomes with one F (an exact tie moving together), the margin or the dwell moved by 2e-4, about 200 times the float difference. Such a decision needs a gap within about 1e-6 of a boundary, about one cycle in 10^4 at F steps of 1e-2, so at most 3 are allowed per run (counted per track). Chip-side mutants on the recorded output (a wrong novelty decay, one count one Q8 LSB off) must fail.

**Tests as run:** L1 `test_cycle_choice.py` 36 (the known answers, 11 must-fail mutants); study L0 `test_cycle_choice_study.py` 12; C++ units in `test_rhythm_signals.cpp` (4 groups, -O1 and -Ofast); L3 `test_cycle_choice_parity.py` (8 random streams with phase steps and skipped cycles, the tie stream, the 10,000-cycle ceiling, segment reads, 7 mutants); `test_cycle_choice_harness.py` (A1–A13: L3, L4, fields in range, 4 replay mutants, 2 chip-side mutants, L2 on A1, A11, A4, A5); `rhythm_signals_corpus.py` on all 18 tracks (L3, L4).

**Revised 2026-12-07 (a review's findings 1–2 and the measurement agent's pointer finding; reported only):**
- **F is scored on the kick gate's kept hits.** Each predictor's prediction was matched to every hit of the cycle, the ones the gate dropped included, so the choice favoured the cycle that best folds the bass line. With four-on-the-floor kicks and a per-bar bass line, ×4 won 93% of cycles (the reviewer's driver). Now matches and d count the kept hits only. The candidates already learned the verdicts; S3's repPred, its novelty and its silence clock still read every event.
- **One lead time per predictor.** The single timer followed the best challenger and restarted whenever the best changed, so two candidates trading the best F delayed the first switch from about 13 cycles to about 100 (the reviewer's measurement). Now each predictor other than the incumbent has its own lead time. It grows by T while its F leads the incumbent's by more than 0.05 and restarts at 0 otherwise. The first to reach 4.5 s takes over; several on one cycle go to the highest F, ties to the shorter. Then every lead restarts. The dump's `challenger` and `lead` report the longest running lead, and each predictor's own lead follows its sums (`L0`, and `L` per candidate).
- **The pointer follows a fixed anchor** (revised twice on 2026-12-07). `toNextBins` used to round each cycle's step to whole bins on its own, so the rounding error random-walked whenever the cycle starts jittered. A candidate longer than one cycle reads bins it wrote n/nb cycles earlier, at a pointer that had drifted since. On a steady 128 BPM tracker with perfect four-on-the-floor kicks and starts jittered ±0.6 frame, the bar's T3 fell from 1.00 to 0.17–0.37, its predictions 21–42 ms late (the measurement agent's `choice_wraps` runs; the +26 to +31 ms flag on A12p, A15, A15c and A16).
  - **First fix: carry the remainder.** It fixed the jitter, but it integrated any gap between S3's stored cycle and the start spacing across the whole run: A1's bar fell 1.00 → 0.91 and A11's 0.42 → 0.35.
  - **Second rule (2026-12-07 to 12-08), from an anchor** (`cycle_choice_xref.anchored_pos`, the `pointer_anchored` mutant now):
    - each step is the next start's position less the last one, counted from an **anchor**: the start of the cycle where S3's bins were last set (formation, a remap, or any change of S3's `cycle_`);
    - the position is the elapsed time since the anchor × nb / `cycle_`, rounded half away from zero;
    - it is exact in integers: the elapsed time in Q8 frames (int64), `cycle_` in Q8.
    - **What follows:** a start's own jitter never accumulates, since each position is computed afresh from the anchor, and the time-to-bins conversion spans one stretch of a constant `cycle_` only.
  - **The limit, derived and recorded (L1):** within one stretch, a steady gap between `cycle_` and the start spacing still accumulates. A stored period 0.2% long puts the 47th start a whole bin behind, and only a period change re-anchors. No rule that turns time into bins with the stored period escapes this. Counting cycles (per-step rounding) does, but at the cost of the jitter walk. A rule that took the bin width from the starts' own least-squares slope would avoid both. It is not built.
  - **Third rule (2026-12-08, a code review): carry the remainder, converted with each cycle's own period** (`RhythmSignals::toNextBins`; `cycle_choice_xref.carried_step`; `cycle_choice_ref.Driver._bins`):
    - **Why the anchor failed.** "Any change of S3's `cycle_`" (more than 0.1%) happens on most cycles of a real tracker, whose reported period moves by a few tenths of a percent. Each one re-anchored at that cycle's jittered start, so the jitter random-walked again. The reviewer's repro: 128 BPM, 16 bins, four-on-the-floor plus a per-bar kick, starts ±0.6 frame, the period moving 0.2% per cycle. There ×4's F ranged 0.02–0.93 over 6 seeds; with a fixed 0.05% gap and no re-anchoring it was still 0.02–0.6.
    - **The rule.** Each step is the time from this cycle's start to the next one's × nb / the cycle's own period on the lock (S3's `cycle_` off it). It is added to a carried remainder and rounded half away from zero; the step is the whole bins and the carry the rest (Q16, |carry| ≤ ½ bin). Nothing re-anchors; the carry restarts at S3's reset.
    - **What follows.** A start's jitter cancels between its two steps. The first carried fix's integration came from converting with the stored `cycle_`, up to 0.1% off the cycle's own period without a remap. With the cycle's own period, a step is nb exactly whenever the next start follows the period, and a phase correction is counted as time.
    - **The limit is unchanged:** a reported period that differs from the start spacing on every cycle (corrections all one way) still accumulates (L1 `test_pointer_drift_under_a_biased_stored_period_is_the_limit`). A clock fitted to the starts (draft #375) would remove it; it is not built.
    - **L1:** `test_pointer_keeps_time_through_a_wandering_period` (the reviewer's repro, x4's F ≥ 0.95 on 6 seeds). The anchored rule and per-step rounding are mutants.
  - **On the chip's own cycles,** with each scenario's truth as the evidence (the study's `choice_wraps`), the bar's T3 at h = 1:

    | rule | A1 | A11 | A12p | A15 | A15c | A16 | A4 | A5 | mean |
    |---|---|---|---|---|---|---|---|---|---|
    | per step (before) | 1.00 | 0.42 | 0.90 | 0.67 (+30 ms) | 0.73 (+27 ms) | 0.68 (+27 ms) | 0.90 | 0.51 | 0.726 |
    | carried remainder | 0.91 | 0.35 | 0.90 | 0.95 | 0.95 | 0.83 | 0.90 | 0.51 | 0.787 |
    | **anchored** | **1.00** | **0.42** | 0.90 | 0.93 | 0.94 | 0.79 | 0.90 | 0.51 | **0.799** |

    Synthetic steady tracker: jitter ±0.6 and ±0.9 frame give 1.00 with the anchored rule, against 0.20 and 0.66 per step. A 0.2% stored-period bias gives 0.15 (per step 1.00). Two rules were tried and not adopted: a deadband (corrections under a bin ignored) was 0.729 on the chip's cycles, and an average-bias removal lost A12p and A15. A11's truth-driven two-bar choice comes back (share 0.235, as per step).
- **Cost:** `sizeof(CycleChoice)` unchanged at 928 B (the leads replace the lead and challenger); the anchor is 12 B in `RhythmSignals` (frame, back, position) and a flag. R6: see §8.
- **Tests:**
  - **L1** (`test_cycle_choice.py`, 44): predictors trading the best F both reach 4.5 s on the 9th cycle and the higher F takes over; scoring the kept hits returns the choice to 1× once the bass the bar learned is dropped; jittered starts keep every pointer at k·nb exactly and ×4's prediction exact; `expected_choice` re-derived with one lead per predictor.
  - **Mutants, must fail:** scoring every hit, one lead timer, rounding each step (the last also against the harness replay). Known answers for the anchor: jittered starts (every pointer k·nb exactly), a remap re-anchors (two-beat steps of 32 bins), and the stored-period bias's derived drift (the limit).
  - **L3:** the driver's cycles carry keep masks (`C … keep`), and the parity compares every predictor's lead; the replay mutants include the per-step rounding and scoring every hit.

### 4.25 Kick evidence: a percussive confirmation of each kick event (§7 item 10; next, owner 2026-12-05)

**Question:** the un-biased kick events (§4.4) are bass-flux events. Wherever a bass line moves under the kicks, its notes fire them as well. Kick-event precision is 0.31 on reggaeton, 0.35 on dnb-liquid, 0.49 on amapiano, and 0.25–0.35 on techno-minimal-01, techno-minimal-emotion and trance-infected (§9, phase 2). Three things learn from those events, and with perfect evidence each one works:
- S3's section memory;
- the pattern-sequence table (§4.18);
- the cycle choice (§4.24): T3s 0.21 → 0.41 with the human snares.

On the chip's events none of them predicts the human kicks better. A predictor that folds the bass notes better is not one that predicts the kicks better (§9, "The cycle choice"). D1 shows the same from the input side: given the human kicks, T3 rises from 0.48, 0.69 and 0.56 to 0.96, 0.99 and 0.92 on the three pattern-loss tracks whose timing is already right. Can each kick event say, from the spectrum alone, whether it was a drum hit or a bass note?

**Reported only (R1).** The score is computed and reported per kick event (stream, harness columns, trace) and fed to the offline what-if below. On the chip nothing reads it: not S1–S3, the table, the cycle choice, the picker, the bias, the period, the phase or the LEDs. Every existing output is byte-identical with it on or off (L4). The same header runs on both chips.

**What the design rests on:**
- **A kick overlaps the bass in frequency, not in shape.** Wu et al.'s review of drum transcription (TASLP 2018 [V]) names the overlap directly: "the KD may overlap with bass guitar", and a kick's activation "may also contain the interference from a bass guitar". The low band can't separate them. In the same review a kick at 55 Hz has an "initial transient … followed by a slow decay spread over several hundred milliseconds". So the decay of the low band isn't a reliable cue either; 808 kicks decay slower still.
- **What has worked is removing the harmonic part before detecting.** Yoshii, Goto & Okuno (TASLP 2007 [V]) suppress the harmonic structure of the spectrogram before matching drum templates: bass drum onsets at 83% on 70 songs. Wu et al. cite this as the example of preprocessing that helps. Gillet & Richard (ISMIR 2005; TASLP 2008 [V]) remove the band-wise harmonic ("deterministic") part with a noise-subspace projection first. Both run offline, at FFT sizes the chip doesn't have.
- **The cheap form of that separation is harmonic/percussive separation by median filtering** (FitzGerald, DAFx 2010 [V]). Harmonic sound is horizontal in the spectrogram: steady in time, so a median along time keeps it. Percussive sound is vertical: broadband and short, so a median along frequency keeps it. Driedger, Müller & Disch (ISMIR 2014 [V]) make the mask strict with a separation factor β ≥ 1: a bin is percussive only if its percussive estimate is at least β times the harmonic one (β = 1 is FitzGerald's mask). They evaluate β from 1 to 10 on magnitude estimates, so β = 2 is 6.02 dB (20 log10 2). The reference implementation in Müller's FMP notebooks (C8S1, harmonic-residual-percussive separation [V]) defaults to β = 2 too, but its `hrps` compares squared magnitudes (power), where β = 2 is 3.01 dB (corrected 2026-12-07: this section cited FMP for 6.02 dB). The design keeps 6.02 dB, the paper's magnitude form. FitzGerald's median is non-causal (17 frames, ±8 at a 23 ms hop). Real-time versions shorten the time median and accept a delay; the percussive estimate holds up better than the harmonic one (the Zen implementation's notes [U]).
- **Applied to one event:** a kick is a percussive column at the event frame above the kick band: beater, click and the body's attack spread across the spectrum. A bass note's partials above the kick band are horizontal: they last as long as the note. A drum hit's broadband attack is the classic percussive cue (HFC, Masri 1996; Bello et al. 2005 [V]; Duxbury et al. 2002's transient/steady split [V]).

**Design (`blinky-things/audio/KickEvidence.h`, owned by `RhythmSignals`, fed from `onFrame`):**
- **Input: the 11 band levels before the compressor.** `AudioTracker` passes `onFrame` the 11 bands' mean magnitude of `getPreWhitenMagnitudes()`, the frame dump's `r0`–`r10` (FFT bins 1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128: 62.5 Hz to 8 kHz).
  - They are pre-compressor because the soft-knee compressor (instant attack, 2 s release) lowers every band after any loud frame. That would make a loud event look percussive whatever it is: M3 found the same (§4.15, "As built").
  - The band means are computed in `AudioTracker` (`KickEvidence::bandMeans`) and traced as inputs, so L3 replays them.
- **Per frame, in Q8 dB:**
  - L_b = 256 · 20 log10(m_b), rounded, for the 8 bands above the kick band, b = 3…10 (437 Hz–8 kHz), clamped to ±127 dB;
  - the frame's loudest band M = the same of the max over all 11 band means;
  - these go into a ring of the last 2K + 1 = 9 frames (int16).
  - **The log is a table, in integers:** log2 from the float's exponent plus a 33-knot table of its mantissa with linear interpolation. The error is under 0.0011 dB, a quarter of a Q8 step. Zero, negative and subnormal magnitudes read as −127 dB.
  - So the reference computes the same levels bit for bit. `log2f` would differ from numpy's float32 log2 in the last bit, and under the chip's −Ofast the compiler may reassociate the scaling: a Q8 level would then round differently on a few percent of frames. With the table, every decision is exact (L3).
- **Per kick event at frame t** (the existing un-biased, music-gated events: R3; queued until the frame K = 4 later, a 64 ms delay):
  - **Floor (one per event):** F = max(M over t−1…t+1) − 60 dB. Every level below F is raised to F before it is used.
    - Without a floor, a band that is empty except for the attack's spectral splatter reads as percussive.
    - 60 dB is about the microphone's signal-to-noise ratio (the XIAO's PDM microphone is specified near 64 dB). It is relative to the event's own loudest band, so it is scale-free.
  - **Percussive margin per band:** m_b = max(u_b(t−1), u_b(t), u_b(t+1)) − median(u_b(t−4…t+4)), where u_b = max(L_b, F).
    - The median of 9 frames is the harmonic (time-median) estimate. It ignores anything shorter than 5 frames (80 ms).
    - The ±1 frame peak allows for the click landing a frame before or after the bass-flux peak the picker fires on.
  - **The event's percussiveness P:** the lower median of the 8 margins (the 5th largest). P ≥ β means a majority of the upper bands (5 of 8) rose at least β above their own sustained level. This is the frequency-median (vertical) side of FitzGerald's filter, taken over bands.
  - **Kick:** P ≥ β, with **β = 2 on magnitudes (6.02 dB, Driedger et al.'s separation factor)**: 20 log10 2 = 6.0206 dB = 1541.27 in Q8, so an integer P is at least β from **1542** (rounded up since 2026-12-07; the truncated 1541 confirmed P = 6.0195 dB). The kick evidence's flag changes only for an event with P exactly 1541.
  - An event within K frames of the ring's start (fewer than 9 frames held) is not scored ("abstained", counted).
- **Why these constants:** β is the published separation factor at its reference default, and the floor is the microphone's range, so nothing is fitted.
  - K = 4: a bass note has to last longer than K + 1 = 5 frames (80 ms) to read as harmonic. A 16th note at 174 BPM lasts 86 ms, and FitzGerald's ±185 ms would class shorter notes as percussive.
  - The upper bands start at band 3 (437 Hz): the kick's fundamental and the bass's lowest partials live below it.
  - The majority rule (5 of 8): a hat lifts the top 2–3 bands, so on its own it can't confirm a bass note.
  - All of these were set from the papers and the band layout before any run. A numpy emulation of the frame analysis on A12 checked that they behave on synthetic audio (kicks 20 dB, solo bass notes 2–3 dB, the same at −60, −50 and −40 dB). They are not tuned on the reviews.
- **What it can't do (expected, and reported in L5):**
  - A snare or clap on a bass note is a broadband percussive column too: about 1–5 kHz noise, 4–5 of the 8 bands. It may read as a kick. The snare score (snare stage D) could later tell them apart; that would be a new coupling, and the owner's decision.
  - A bass sound with a hard attack that falls more than 6 dB within 80 ms (amapiano's log drum, plucked basses) is percussive, and reads as a kick.
  - A kick with no attack above 437 Hz (some 808s) reads as a bass note.
  - The synthetic fixture's hat (`synth.hat`, differenced white noise) is broadband, only about 18 dB down at 875 Hz. On the otherwise empty upper bands of A12, a hat on a bass note reads as a kick. Real closed hats sit above about 5 kHz. L2 adds a band-limited hat for this case (A12h, below), and A12's hat steps are reported, not asserted.
- **Reported:**
  - **Per event:** P (dB), the number of percussive bands, and the kick flag. Trace fields after the cycle choice's: the decided event's frame, P (Q8), n and the flag, plus the decided, confirmed and abstained totals.
  - **Stream:** `kcf`, an exponential average of the kick flag over decided events (time constant 8 s, as `lockSupport`), null before the first decision. `kpd`, the last decided event's P in dB.
  - **Harness:** columns `kick_conf_share` and `kick_p_db`. `--no-kick-evidence=1` turns it off (L4).
  - The decisions themselves reach the studies through the trace.
- **Cost (derived; L6 measures):**
  - **RAM:** the ring, 9 × 9 int16 = 162 B; the pending events, 4 × 5 B; totals and the last outputs, about 30 B. About 210 B in all, so `rsBytes` goes from 3164 to about 3375 B, 82% of R6's 4 KB. The snare score (snare stage D) is budgeted against what is left (agreed with its author).
  - **CPU:** per frame, 9 table logs (a few integer operations each), the band sums (127 adds) and a ring write: about 5–10 µs on the nRF52840. That is inside `rsUs`'s 200 µs (118–149 µs today), but the largest new per-frame cost so far, so L6 reports it. Per event, eight medians of 9 and one of 8, under 5 µs.

**The offline what-if (L5; it changes nothing on the chip):**
- S3's reference and the cycle choice's (`cycle_choice_xref.Replay`, which L3 shows equals the chip), and the table's (`pattern_sequence_xref.Replay`), are driven at the chip's own cycles and lock (as the snare T3s are, §9) by three event streams:
  1. **all of the chip's kick events:** today's evidence;
  2. **the confirmed events** (kick flag set; the abstained ones stay in);
  3. **the human kicks** (placed at the known lag): perfect evidence, the ceiling.
- T3 at h = 1, 2 and 4 for the 1× (S3's counts), the table's choice, the cycle choice's chosen cycle and the fixed-bar oracle.
- Stream 1 must reproduce the chip's own predictions exactly (the replay check the cycle-choice study already makes). Otherwise the what-if isn't measuring the chip.
- T3s is untouched by construction (kick evidence never sees snares). It is reported from the same runs so the T3/T3s picture stays complete.

**Test plan** (every layer before any measurement, R9; expected values derived in the tests from the inputs, never from the reference's output):
- **L1, the reference** (`tests/tracker/kick_evidence_ref.py`, written from this section, separate from the C++ mirror; `test_kick_evidence.py`). Known answers on synthetic band-level sequences (no audio), each built so the answer follows from the definition:
  - **an impulse:** an impulse of +X dB in all 8 upper bands for one frame at t, on a flat background: P = X (in Q8), n = 8, a kick for X ≥ 6.02 dB and not for X = 6.00;
  - **a sustained note:** a step up by 20 dB in all 8 bands at t, lasting at least 5 frames, after silence (at the floor) or after another level: P = 0, not a kick. This is the harmonic case, and the key one;
  - **a short note:** a step lasting 4 frames reads as percussive (P = 20 dB), the documented limit of K = 4;
  - **the majority:** +30 dB impulses in 4 of the 8 bands give P = 0 and no kick; in 5 of the 8, P = 30 dB and a kick;
  - **the floor:** an event 40 dB louder in band 0 than anything else, with empty upper bands that rise only by splatter: every upper level is at F, P = 0. With F computed per frame instead (the mutant below), P > 0;
  - **scale:** every band ×10^(±20/20) gives the same P within 1 Q8 LSB (the levels' rounding) and the same flag;
  - **the levels:** powers of two give 256 · 20 log10(2^k) exactly; over 12 decades the table log is within 1 Q8 step of 256 · 20 log10(m); zero, negative and subnormal magnitudes read −127 dB;
  - **the click a frame early:** the impulse at t − 1 still gives P = X; at t − 2 it gives P = 0;
  - **causality and delay:** the decision is made on the call K frames after the event and reads nothing later (changing frame t + 5 changes nothing; changing t + 4 changes the median);
  - **the start:** an event in the first K frames of the ring is abstained;
  - **two events 3 frames apart** (the picker's minimum gap): each is decided with its own window, in order;
  - **a reset** empties the ring and the queue;
  - **the band means** (`band_means`): known magnitudes give the per-band means at the frame dump's edges.
- **Mutation (§3.3), kept as must-fail cases running the real reference:**
  - a causal-only harmonic estimate (median of t − 8…t, no look-ahead) fails the sustained-note case;
  - no harmonic estimate (the rise over the previous frame) fails it too;
  - the mean over bands, not the lower median, fails the majority case;
  - the floor per frame, not per event, fails the floor case;
  - the peak at t only fails the click-a-frame-early case;
  - deciding at t + 3 fails the causality case;
  - β applied as ≥ 6 dB without the Q8 constant fails the 6.00 dB edge (rounding the threshold the wrong way).
- **The synthetic fixture** (`synth.py`):
  - **A12h, new:** A12 with its hats band-limited to 6–8 kHz (`hat_hi`; a closed hat's band), everything else identical.
  - Generator tests (as §3.2): byte-identical by seed; A12h's hats have under 1% of their energy below 4 kHz; A12h equals A12 bit for bit with the hats solo-muted.
- **L2, the harness on synthetic audio** (`test_kick_evidence_harness.py`; kick events matched to the truth within 1.5 frames; as revised by "What the harness tests found" below):
  - **A1:** at least 95% of the kick events at kicks confirmed, at −60, −50 and −40 dB;
  - **A12h and A12p:** at least 95% of the events at kicks confirmed (alone or on a bass note), and at least 90% of the events at lone bass notes rejected; the AUROC of P, kicks against lone bass notes, at least 0.95. Bass notes under a hat are reported;
  - **A12** as it is: lone bass notes (steps 3 and 13) at least 90% rejected; steps 6 and 10 (the hat on the note) reported;
  - **the kit** (`kit_track`): the lone bass note at least 90% rejected, the kick at least 95% confirmed. Snares, claps and the tom are reported (percussive, expected confirmed);
  - **A8, A9 and every scenario:** the fields stay in range;
  - **scale:** A12h at −40 dB gives the same decision as at −50 dB on at least 98% of the kick and lone-bass-note events decided at all three levels (at least 50), and at −60 dB on at least 85%; the rest reported.
- **R3:** on every reviewed track the kick-evidence trace fields are byte-identical with the pattern bias at 0 and at 0.3, as the events are (§4.4's test, extended, in `tracker-study.yml`'s gate). On synthetic audio the same holds on A1 with the ghost hats. A mutant that scores the picked (biased) onsets fails.
- **L3, the C++ against the reference** (`test_kick_evidence_parity.py`):
  - a driver (`--ke-driver`) on random band streams with events, steps, impulses, empty bands and resets;
  - the full harness on A1–A13, A12h, A12p and the kit, and on all 18 corpus tracks (`rhythm_signals_corpus.py`).
  - The Python mirror replays the traced band means and events, and every decision must match exactly: frame, P, n and flag (the levels are integer on both sides). The totals match too, and `kcf` within 1e-6.
  - The level table in the header equals the reference's (parsed from the header).
  - Chip-side mutants on the recorded output fail: P off by 1 LSB, a flag inverted.
- **L4, no influence:** with `--no-kick-evidence=1`, every pre-existing output is byte-identical on A1–A13 and all 18 corpus tracks: the harness rows without the two new columns, the trace without the new fields, and the pattern, cycle-choice, pattern-sequence, frame and ACF dumps. The feature was really on in one run and off in the other.
- **L0 of the study** (`test_kick_evidence_study.py`):
  - the event classes (K: a human kick within ±50 ms after the known kick-event lag; B: none) on known event and label lists;
  - the AUROC and the precision and recall on known cases (a perfect score gives AUROC 1, a constant one 0.5);
  - the what-if driven by stream 1 reproduces the chip's own wraps on a synthetic run;
  - driven by the truth on A12h, the 1× predicts every kick (T3 1);
  - a mutant that filters events with a label (an oracle leak) fails a test built to catch it.
- **L5, only after every layer above passes** (`tracker-study.yml`, study `kick_evidence`, test gate on), per complete review:
  - **events:** kick-event precision and recall against the human kicks, all events against the confirmed ones; the AUROC of P, K against B, within track, and its sign; the share confirmed;
  - **pattern:** the what-if's T3 at h = 1, 2 and 4 for each predictor and each stream, and T3s from the same runs.
  - **Proposed bar (the owner may change it):** stream 2 against stream 1 for the cycle choice's chosen cycle at h = 1: mean T3 up, and no track down by more than 0.02. The 1× and the table are reported beside it on the same rule. The event-level AUROC must be above 0.5 on most tracks with both classes (at least 10 of each) for the score to count as kick evidence at all.
  - It stays reported only. Feeding the confirmed events to S3, the table or the cycle choice on the chip is a later step, the owner's decision.
- **L6, on both chips (the PR's hardware gate):** `kcf` and `kpd` present and in range (blinky_time's rhythm-signals check, as for `ccm`); `rsBytes` under 4 KB; `rsUs` within 200 µs; `frames_late` 0.

**If a test contradicts this design,** the PR says so and this section records it, as §4.24's "What the tests found" does.

**What the harness tests found (stage 3, #313; L2 on synthetic audio).** Every L3, L4, R3 and mutation test passed first time. Of the L2 expectations, the ones that encoded a false claim are now reported instead of asserted. The true ones still hold: kicks confirmed at three levels, lone bass notes rejected, the AUROC of P for kicks against lone bass notes.
1. **A hat on a bass note reads as a kick where the mid bands are otherwise empty.**
   - This holds even for A12h's band-limited hat (6–8 kHz). The hat's onset splatters about 35 dB down across every band, and above an empty band's time median that is a percussive column by this design's definition (and by FitzGerald's).
   - Confirmed shares: A12h bass notes with a hat 70%, A12p 100%, A12h hats alone (where a kick event fired) 59%. Lone bass notes: 6–9%. A numpy emulation of the frame analysis reproduces each share within 0.05.
   - "A hat lifts only the top 2–3 bands" holds only where other sound fills the mid bands. On sparse real mixes (bass and hats alone, for example techno-minimal), this joins snares and claps on bass notes as a known limit, and L5 shows it per track.
   - Two variants were tried in the emulation, not adopted: a column rule (bands within X dB of the strongest percussive band) and adding the kick band to the vote. Each lost kicks: 70–85% confirmed (the kick's low-mid attack is 20–30 dB above its click), or bass notes passed (the low bands beat at 7.5 Hz, as M3 found).
2. **The kit's tom reads as percussive on half its hits.** It is an abrupt sine onset, which splatters broadband. A tom is a drum: the score tells percussive from harmonic, not a kick from other drums. Reported, as snares and claps are.
3. **The level test compared events across levels,** but the kick events themselves differ by level (the picker's δ is absolute). It now compares decisions on the events decided at all three levels. On those, 80% of the decisions agreed at −60 dB. The ones that changed are the ambiguous splatter cases of item 1: whether an onset's splatter clears an otherwise empty band depends on that band's noise floor, and the int16 audio's rounding sets the floor 10 dB closer at −60 dB. On the device the microphone's noise sets it. On the kicks and lone bass notes, 90% agreed at −60 dB (6 of 62 moved: the synthetic kick's click is weak, and at −60 dB the rounding noise is 10 dB closer under it). The test holds those to 98% at −40 dB and to 85% at −60 dB (a floor that catches a collapse, not a target), and reports the rest.

**As built (2026-12-05; reported only):**
- **Built in:** `blinky-things/audio/KickEvidence.h` (#313), owned by `RhythmSignals`.
- **Stream:** `kcf` and `kpd`, carried by the box's check (blinky_time#580).
- **Harness:** `kick_conf_share`, `kick_p_db`, the trace's 8 fields, `--no-kick-evidence=1` and `--ke-driver`.
- **Reference:** `tests/tracker/kick_evidence_ref.py` (#314).
- **Study:** `kick_evidence` (#316).
- **L6 and L5:** §8 and §9.

**Changed while building the reference (stage 2):** the levels were first specified as `log2f` in float32, rounded with `lroundf`, with L3 allowing 1 Q8 LSB. Counting what that tolerance would have to cover changed it. A last-bit difference in the log, or the −Ofast compiler reassociating the scaling, moves a level across a rounding edge about 0.4% of the time. With 81 levels behind each decision, P would then differ by a step on about 1% of events, not the 1 in 10⁴ first written. The table log above makes the levels integer on both sides, so L3 is exact. It is also cheaper than `log2f`.

**Tests as run (stage 2):** L1 `test_kick_evidence.py` 18 known answers and 7 must-fail mutants, each failing its intended case:
- causal median: the sustained note, the delay;
- attack rise only: the sustained note, the attack window, the delay, the scale;
- mean over bands: the majority;
- floor per frame: the floor;
- peak at t only: the attack window;
- decided a frame early: the delay, the start, the minimum gap, the powers of two;
- β as 6.00 dB: the β edge.

Generator tests `test_synth.py` for A12h (deterministic, its hats' truth within 2 ms, under 1% of the hat's energy below 4 kHz, A12 bit for bit with the hats muted).

#### The label-free choice between the kick-event streams (offline, 2026-12-06; research §3)

**Question:** the confirmed events beat all of them on the bass-note tracks and lose as much where the events were already kicks (§9). Can the chip choose, or weight, causally and without labels? The literature, the candidates and their test plans are in `KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md` §3; the owner approved its offline study on 2026-12-06 (candidates 1 and 2 with the control, plus a logistic calibration of P as one more offline control). Nothing here touches the chip.

**What was built** (one extension of the `kick_evidence` study; no firmware):
- **Candidate 1** (`tests/tracker/stream_choice_ref.py`): S3 and the cycle choice fed all events (stream 1) and the confirmed ones (stream 2), each predicting every coming cycle. When a cycle ends, before anything learns it, both predictions are matched against the same events and their P flags (confirmed: flag set or undecided; unconfirmed: rejected), one-to-one within ±1 bin. J = TPR − FPR from leaky sums (τ 16 s). Stream 2 takes over after leading by more than 0.05 for 4.5 s, and stream 1 wins it back the same way. A section restart of stream 1's memory (S3's reset or novelty) returns the choice to stream 1. While either class holds less than one event's weight, the choice holds. It runs separately for the 1× and for each stream's chosen cycle.
- **Candidate 2** (`tests/tracker/slot_confirmation.py`): every event feeds one memory with weight w = min(1, ρ_b/ρ*). Here ρ_b = (c_b + ½)/(n_b + 1) is the event's (snapped) bin's confirmation rate, read before the event is counted. ρ* is the pooled rate of the bins holding at least half the most events. S3 and every awake cycle-choice candidate add α += w, β += 1 − w (Q8 storage modelled as the chip's). The **gated variant** uses w = 1 where ρ_b ≥ ½ρ*, else 0. c_b and n_b follow S3's section rules.
  - n_b is a count of its own: with weights, α is no longer the count of all events, which the research's ~190 B assumed.
- **The control:** a fixed soft weight from P, w = clip((P − β)/β + ½, 0, 1), in the same weighted memory.
- **The logistic control** (offline only): w = σ(a + b·P_dB), fitted leave-one-track-out on the reviews' K/B classes.
- **The what-if** (`tests/tracker/kick_choice_whatif.py`): every stream's memory, in lockstep at the chip's cycles and lock. Each candidate is scored against the lockstep's own stream 1 on the windows all of them cover (h = 1, 2 and 4; the 1× and the chosen cycle).
- **New scenarios:** A15 (808-style kicks, a sine at 49.5 Hz with a half-tone sweep and no click, Deruty 2025's constants, over a sparse bass line), A15c (A15 with the synthetic kick's click on one kick in four) and A16 (21 bars of A15, then A12h). A14 was already taken by the section reset (#329).
- **Constants:** τ, the margin and the dwell are the cycle choice's; the ½ thresholds are the research's. None was set on the reviews, and an L1 check fails a reference module that reads them.

**Tests as run** (every layer before the measurement, R9):
- **L1 `test_stream_choice.py`** (19), known answers:
  - bass unconfirmed and kicks confirmed: J₁ = 0, J₂ = 1, the switch on the ⌈4.5/T⌉-th cycle;
  - uninformative flags: never a switch;
  - the bias case's derived J (flags 0 / 1, truth 0 / ½);
  - the margin, tie and undefined edges;
  - restarts;
  - the 808 case with the full memories;
  - a new event never predicted by the memory that just learned it;
  - causality of the choice and the combined prediction;
  - labels never reach the choice.
- **Must-fail mutants (candidate 1):**
  - the circular rule (each stream's F on its own events) fails the regular-bass case;
  - plain accuracy fails the imbalance case;
  - no hysteresis fails the fill;
  - scoring after learning fails the new-event case;
  - look-ahead fails the causal-use check;
  - constants read from the reviews fail the source check.
- **L1 `test_slot_confirmation.py`** (23), known answers:
  - the snap with destinations equals S3's and the choice's;
  - the weights' known answers in exact fractions, and the gated edge (ρ_b = ½ρ* exactly goes to 1);
  - expected counts;
  - every weight 1 reproduces S3 and the cycle choice count for count, through remaps, freezes, resets and novelty;
  - the section rules on c and n;
  - the ceiling over 10,000 cycles;
  - an event's own flag doesn't set its weight;
  - the mixed slot.
- **Must-fail mutants (candidate 2):**
  - counting before reading fails causality;
  - one rate per track (the `kcf` proxy) fails the mixed slot;
  - hits only fails the expected counts.
- **L0 `test_kick_evidence_study.py`** (+8):
  - the flags and weights read no labels;
  - the logistic MLE recovers known parameters;
  - leave-one-out (a fit on all tracks fails);
  - the oracle share, baselines, bar and bias check on known rows;
  - on A1 the lockstep equals the study's streams, and a weight-1 memory equals stream 1 window by window.
- **Generator tests `test_synth.py`:** A15, A15c and A16 deterministic. Their truths match the audio: the 808s by matched filtering within 1 ms, A16's later kicks and hats within 2 ms. The 808's pitch and sweep hold. The click layer puts at least 10× the energy above 437 Hz.
- **L2 `test_kick_evidence_choice_harness.py`:** see below.

**What the L2 tests found** (the chip's events, flags, cycles and lock on synthetic audio). Several of the research's expectations were false; they are reported now, not asserted, and the constants were not changed:
1. **A12h:** "stream 2 is chosen" is false, and stream 2 isn't better there anyway.
   - The chip's cycles on A12h restart S3 ten times in 35 scored cycles, and perfect evidence predicts no better than the chip's events (T3 1× 0.209 against 0.229).
   - Candidate 1 stays on stream 1 (J lead 0.03 < 0.05), and so does the truth-driven choice.
   - On **A12p** the confirmed stream is better (1× 0.885 against 0.863). Candidate 1 takes it for the chosen cycle on 49% of cycles (+0.011), not for the 1× (lead 0.029).
2. **Candidate 2's weights don't separate as A12h was expected to:** lone bass notes weigh 0.66 (A12h) and 0.61 (A12p), not under 0.3. Kicks weigh 0.85 and 0.97. On the chip's thin, often-restarted counts the rates sit near their priors.
3. **A15: "P rejects the 808s" is false on the chip.**
   - P confirmed 17% of them. A numpy emulation with the chip's Hamming window puts them on the beats where no bass note sounds: there the upper bands hold only noise, whose 9-frame P is about 4 dB with a tail past 6 dB. That is §4.25's known limit (empty bands), now slot-dependent.
   - Both candidates follow those confirmations, the research's named risk:
     - candidate 1 moves to stream 2 on 22% of cycles (1× T3 0.852 → 0.637);
     - the slot weights cost 0.852 → 0.592, the gated ones 0.852 → 0.772;
     - the control, which down-weights every 808, scores 0.
4. **A15c** (the click on beat 1 of every bar):
   - candidate 1 keeps the 1× but takes stream 2's chosen cycle on 72% of cycles, a bar candidate predicting beat 1 only (0.752 → 0.234): the bias case on audio;
   - candidate 2 is unchanged (0.86 / 0.755).
5. **A16:** "stream 2 within τ + the dwell after the change" is false.
   - Candidate 1 never leaves stream 1.
   - After the change, stream 2 isn't the better stream on the chip's cycles: its whole-run T3 is 0.115, and J₁ = 0.355 against J₂ = 0.176.
6. **What holds and stays asserted:**
   - on every scenario, the lockstep's streams 1 and 2 are the study's, and every combined prediction is causal;
   - on A1, no switch, and the kicks weigh at least 0.95;
   - on A16, stream 1 before the change.

**Result (2026-12-06, §9, "The label-free choice"):**
- **The gated variant of candidate 2 clears the bar:** chosen cycle h = 1 +0.030, no track down by more than 0.02. It captures 59% of the oracle's gain window for window. At 1× it is +0.022, also clear (42%).
- **Candidate 1, the slot weights and both controls miss.**
- **Candidate 1's bias check fails:** J against P's flags and against the human classes order the streams differently on 5 (chosen) and 6 (1×) of the 14 judged tracks.
- **Proposed, not built:** a reported-only port of the gated variant (§9).


#### The kick gate: S3 and the cycle choice learn the gated evidence (owner-approved 2026-12-06)

**Decision (owner, 2026-12-06):** "why do we need a duplicate? cant it simply read the existing memory? you can change working code to support these new features, just dont break anything that's currently implemented." So there is no shadow copy. S3 and the cycle choice learn the gated slot-confirmation weights themselves, on both chips.
- **May change:** S3's, the cycle choice's and (through S3) the pattern-sequence table's outputs: `rp`, `rn`, `ccm`, `ccf`, `cc1`, `rps`, `rpc`. Nothing on the chip acts on them; the serial stream reads them.
- **Must not change:** everything else, byte-identical (L4).

**Design** (`RhythmSignals::scoreCycle`, `CycleChoice::cycle`; the gated variant of research §3.2 in whole counts):
- **Slot counts:** per S3 bin, two uint8 counts. n_j counts the events learned there and c_j the confirmed ones, both after S3's snap. They follow S3's section rules, each a floor: zeroed at a reset, quartered at a novelty event, tiled or summed at a within-family remap (halved with α and β while the sum is over the ceiling), halved with α and β at the 200 ceiling.
  - n_j ≤ α_j + β_j ≤ 201 whole events, so uint8 holds them.
- **Confirmed:** an event is confirmed unless the kick evidence rejected it by the time its cycle is learned. Its flag is marked in the kick ring, one bit per slot.
  - An event in the last 64 ms (K = 4 frames) of a cycle's window is still undecided when that cycle is learned, and counts as confirmed. This is the confirmed stream's rule, "not rejected".
  - The offline L5 read every flag at its final value. **Corrected 2026-12-07:** this rule is not what parts the chip's path from the offline result. Read with every flag at its final value, the chip's path gives the chip's T3 on all 15 reviews (a review's `pending_diag.py`); the gap comes from the whole uint8 slot counts, which floor at a quarter, a remap and the ceiling where the offline Q8 counts didn't. #338 said otherwise.
- **The gate** (exact integer test): an event in snapped bin j keeps as a hit when ρ_j ≥ ½ρ*, ρ_j = (c_j + ½)/(n_j + 1).
  - **The reference rate since 2026-12-07:** ρ* = (C₂ + ½)/(N₂ + 1), C₂ = Σ c_j² and N₂ = Σ c_j n_j: each bin's rate weighted by its confirmed events, the rate the slot of a confirmed event shows. The test is 2(2c_j + 1)(N₂ + 1) ≥ (n_j + 1)(2C₂ + 1), in uint64 on the chip. (Until then C and N were summed over the bins with 2n ≥ max n; "Redesigned" below.)
  - The counts are read before this cycle counts its events, quartered first on a novelty cycle, so an event never votes for itself.
  - With every event confirmed (c = n) every bin keeps: ρ_j ≥ ½ > ½ρ*. So S3 learns exactly as before wherever the kick evidence rejects nothing, and whenever it is off.
- **Learning:**
  - **S3:** a kept event adds α += 1, a gated one β += 1 (a miss), and n_j += 1, c_j += confirmed.
  - **The cycle choice:** it receives each raw hit's verdict, the gate's at S3's snapped bin. Each candidate snaps the raw hits as before, a dropped hit included, and learns it as a miss where it lands.
  - **Unchanged:** the silence clock reads every event. Only the counts' increments change. *(Changed: the cycle choice's F reads the kept hits since 2026-12-07, and repPred, novelty and the table's score since 2026-12-08, §4.7.)*
- **S3's snap** is read on S3's counts as they will be after this cycle's novelty quarter. This is the same snap as before, computed before the cycle choice learns so that it can take the verdicts.
- **Cost:** 2 × 88 B of counts plus 12 B of rejected flags and a flag: `sizeof(RhythmSignals)` 3872 → **4060 B** on the host (the chip's own `sizeof`, as before; L6 measures `rsBytes`). Per learned cycle, three passes over S3's bins.
- **Couplings (by design, now carried):**
  - The trust Q maps S3's repPred (reported; the LEDs read it only with `beatgatetrust` on, off by default).
  - S1's re-open reads the last two ended cycles' repPred.
  - The table reads S3's rate and repPred.
  - L4 reports whether S1 or S2 moved on any track.

**Test plan** (every layer before the measurement, R9):
- **L1, `test_kick_gate.py`:**
  - `repetition.gate_keep` against the definition in exact fractions;
  - every event confirmed keeps every bin;
  - all-confirmed learning equals today's S3 through novelty, remaps and the ceiling;
  - the derived case: kicks confirmed at bin 0, bass unconfirmed at bin 8. Bin 8 keeps on cycles 1–2 (cycle 2 at the edge, 6 ≥ 6) and is gated from cycle 3 (10 < 15);
  - an event's own flag doesn't set its verdict;
  - the slot counts' section rules, and n ≤ 201 over 10,000 cycles;
  - the cycle choice learns the verdicts;
  - a dropped hit still takes part in the snap.
- **Must-fail mutants:** a gate at a quarter of ρ* fails the derived cycle; counting before reading fails causality.
- **L3:** the references replay the chip's kick-evidence decisions as of each cycle call (`rhythm_xref.kick_decisions`, `Rejections`; the trace's order).
  - **Covered:** the mirror (`rhythm_signals_ref`, written from this section), S3 (`rhythm_xref.replay_section_memory`), S3 and the cycle choice with exact Q8 counts (`cycle_choice_xref.replay`), and the table (`pattern_sequence_xref.replay`).
  - **Where:** A1–A13 (the existing parity tests), A12h, A12p, A15, A15c, A16 and the kit (`test_kick_gate_harness.py`), and all 18 corpus tracks (`rhythm_signals_corpus.py`).
  - **Mutants that must fail the parity:** a quarter threshold; the decisions read a cycle late; the cycle choice learning every hit. Reading them at the end of the run (a look-ahead) differs only where an event still pending at its cycle call is later rejected, which no scenario guarantees (on A16 none was: the first CI run dropped it). **Restored 2026-12-07** on a driver case built for it (`--rs-driver`, below).
- **L4, with the gate off** (`--no-kick-gate=1`): every output except S3's, the trust Q's, the table's and the cycle choice's is byte-identical (`rhythm_xref.gate_l4_check`): the harness rows, every trace field (S1's and S2's included), and the pattern, frame and acf dumps.
  - Where nothing is rejected (A1), everything is identical.
  - The kick evidence's own L4 now runs with the gate off on both sides, since the gate reads the kick evidence.
- **Existing tests whose expected values changed:** none of their known answers. Their replays now carry the chip's decisions, because the chip's S3 learns through the gate:
  - `cycle_choice_study.chip_wraps`, `snare_wraps(gate=)`;
  - `snare_memory_study`'s kick memory (`gate=True`) and its reproduction test;
  - `kick_evidence_study`'s stream "chip", which must reproduce the chip;
  - `test_rhythm_signals_parity` and `rhythm_signals_corpus` (the mirror with the decisions).
  - `repetition.snap_dest` reads destinations off `snap()`, so the existing snap mutants still act.
- **L5:** the tracker study `kick_evidence` reports the chip's path. Stream "chip" (the gated memory, which reproduces the chip's own dumps) is set against the same memory without the gate, on the windows both cover, with the plan's bar, beside the offline result (+0.030 chosen, +0.022 1×).
- **L6, both chips:** the fields in range, `rsBytes` under 4096 on the nRF52840, `rsCleanUs` within 200 µs, `frames_late` 0; then the box's hardware gate.

**What the gate is, re-described (2026-12-07).** It was described here and in the research note as co-training (Blum & Mitchell) and its counts as EM's expected counts. Neither holds:
- co-training needs two views each sufficient alone and conditionally independent given the class. The slot view isn't independent of P: a slot's rate is made of P's own flags;
- the weights are a hard classification (keep or drop), not expected counts;
- ρ_j/ρ* isn't a posterior.

What it is: **rhythm-informed smoothing of P.** Each slot's Jeffreys-smoothed confirmation rate pools P's flags over the events that fall there, so a single event's flag is replaced by its slot's. An event is then dropped where that rate is under half the rate that confirmed events' slots show. It is the same family as Degara et al.'s rhythmic rescoring of onset candidates (2011) and Gillet & Richard's sequence models (2007): position informs detection.

**Redesigned 2026-12-07: the reference rate.** A review found ρ* diluted after #347. With the snap's floor gone, bass hits pool into bins that count among the busiest, and "busiest by event count" assumes the kicks are the densest events, which fails where the bass is as dense. trance-infected's gated 1× fell 0.827 → 0.551 and its kept bass events rose 145 → 252. The reviewer's what-if (the busiest bins by confirmed events, c ≥ max c / 2) restored trance-infected to 0.851 but cost trap.
- **The design question:** a reference that represents the kick slots' confirmation rate without assuming the kicks are the densest events.
- **The assumption it uses instead:** confirmed events are mostly kicks, which is the kick evidence's own claim (its precision), not a claim about density. So the reference is the confirmation rate a confirmed event's slot shows: each slot's rate weighted by its confirmed events, c_j ρ_j summed over c_j summed. In the pooled (ratio-estimator) form that keeps it an exact integer test, ρ* = (Σ c_j² + ½)/(Σ c_j n_j + 1). It is size-biased sampling (Cox 1969; Patil & Rao 1978 [U]) of the slots by confirmed events, applied in Cochran's ratio-estimator form (1977 [U]). No constant is added; the ½ is the research's.
- **What it tolerates (closed form, the L1 records it):** kick slots confirming θ_K and holding a share s of the events, bass slots confirming θ_B. The bass is dropped while θ_B < ½ (sθ_K² + (1 − s)θ_B²)/(sθ_K + (1 − s)θ_B). With θ_K = 0.9 and θ_B = 0.2, it holds up to bass nine times the kicks' events (s = 0.1). Pooled over equally busy bins, the old rule kept the bass from 2.5 times (s = 2/7). Where no slot's rate is under half another's (θ_K = 0.6, θ_B = 0.35), nothing is dropped.
- **Set on synthetic scenarios only:** `test_kick_gate.py`'s dense bass (kicks on bin 0 always confirmed, bass on bins 4, 8 and 12 of every cycle, each confirmed a quarter of the time). Under the old rule the bass keeps for ever (ρ* → 0.4375, half 0.219 < ¼); under the new one it is dropped from cycle 40 on (ρ* → 0.679, half 0.339 > ¼). Every verdict is checked against the definition on hand-kept counts.
- **What it can't do:** a percussive non-kick in a fixed slot (trap's clap on 3 sharing the kick's bin on a two-beat cycle) raises ρ* like a kick. Near-threshold kicks elsewhere are then dropped, as under any reference made of confirmed events (Blum & Mitchell's ambiguity, research §2.4).

**Tests added 2026-12-07:**
- **L1** (`test_kick_gate.py`): the definition in fractions; the derived cycle re-derived (the bass is dropped from cycle 2); the dense bass, and its must-fail mutant (the busiest-bins rule keeps it); the closed-form tolerance; **the novelty ordering:** a novelty cycle's verdicts read the quartered counts. 40 cycles with c0 = n0 = 40 and c8 = 1, n8 = 3, then a new pattern: quartered, bin 8 keeps (C₂ = N₂ = 100), and read before the quarter it would be dropped (C₂ = 1603, N₂ = 1605). A mutant reading the counts before the quarter fails in L1, not only in parity. The self-vote mutant re-derived (the second cycle's flag).
- **The pending rule's driver case** (`test_kick_gate_harness.py`): a constructed call trace through `tracker_harness --rs-driver=DIR` (RhythmSignals driven directly; the dumps as in a harness run). Every cycle (32 frames) has a kick on its first frame, confirmed, and a bass event on frame 29, under a 20 dB step held over its window, rejected on the frame after the next cycle's call. The chip learns every bass event as confirmed (its bin keeps: S3's α grows every cycle). The mirror, S3's, the cycle choice's and the table's references match it exactly. **The look-ahead mutant** (every flag final) drops the bass from its second cycle and fails.
- **Found by it:** the references binned an event with numpy's round (half to even), the chip with `lroundf` (half away from zero). The references now round as the chip does (`repetition.round_half_away`). An exact half needs a whole-frame cycle start, so no harness run had shown it.
- **The kick evidence's β edge:** P = 1542 is a kick, 1541 and 1536 are not; mutant: β truncated to 1541.

**Result (2026-12-06, #338; §9, "The kick gate on the chip"):**
- **Every test layer passed**, after one fix to a must-fail case: L3 is exact on A1–A16, the kit and all 18 corpus tracks.
- **L4 with the gate off:** byte-identical outside the allowed outputs on every scenario and track. S1 and S2 never moved.
- **L6:** `rsBytes` 4060, `rsCleanUs` 118 µs on the nRF52840, `frames_late` 0 on both chips.
- **The chip's path on the reviews:**
  - **1×:** h = 1 +0.022 (0.440 → 0.461), no track down by more than 0.02: the bar met, as offline. (At today's sub-frame alignment only: averaged over the shifts, and after the snap fix, trap falls by more than 0.02; §9, "The memories against a sub-frame shift".)
  - **Chosen cycle:** h = 1 +0.029 (0.431 → 0.460), but dnb-energetic falls 0.021 (offline −0.009). That misses the bar by 0.001 on one track.
- **Re-measured after the snap fix (2026-12-07, §9 "The memories against a sub-frame shift"):** 1× +0.014 and chosen +0.021, each with trap the one track down by more than 0.02 (−0.054, −0.025). The mean gain is positive at every sub-frame shift.
- **Redesigned and re-measured on the chip's own dumps (2026-12-07, #362; §9 "The review's fixes"):** chosen +0.033 [−0.010, +0.096] (staging's gate +0.017), 1× +0.012 (unchanged); trance-infected chosen 0.421 → 0.832; trap −0.077 / −0.098, the one loser.

**The gate stays on (owner, 2026-12-07)**, judged by the revised bar (§6): "we need to pay attention to the average gains. if all styles improve slightly, and only one loses, then that is an overall win. We can likely figure out what is wrong with the single track at a later time." trap's loss is a §10 item 7 loose end.

### 4.26 Pattern lock: a score for locking in with the music's repetition (owner's north star, 2026-12-08; built and tested 2026-12-08: the scorer, L0, mutants, the reference and its parity, the scenarios and the study, #407–#417; null, aggregation and minor hits decided 2026-12-08; 2026-12-09: parity on the 18 complete reviews did not complete (§7, item 14), so there is no real-track number yet; the deciding run waits for the owner's minor flags, pinned)

**The owner's north star (2026-12-08, verbatim):**

> "dont get too caught up in 'what is a kick & what is a snare' the true goal, north star for this project is identifying repeated patterns and matching the LED displays to those patterns in a way that matches how humans understand music. We have to be able to evaluate accuracy, but if an algorithm mislabels bass notes as kicks, but accurately identifies patterns and hit timing, especially high impact musical events, then that is a win. kicks and snares are simply the most easily labeled and consistent musical events to tune to, but they arent the absolute truth and sole source of patterns. whatever gets us to locking in with musical repetition to build visual scenes with is our true goal."

**Why a new score.** T3 (§6: next-cycle kick prediction, ±50 ms at the known lag, `confidence_study.t3_windows`, horizons h = 1, 2, 4) and T3s (snares) each score against one human class. A predictor that locks onto a repeating bass line is marked down even where its hits land on the music's repeated accents. Today's evidence:
- The chip's best predictor, the PLP bass-flux fold, never classifies kicks.
- The memories' losses after breaks came from false events that did not repeat: stray events in a breakdown defeated the freeze and fired novelty, breaking the lock (§9, "The memories after a break", #399, and "The memories against the fold", #401). The bass notes as such were not the cause.
- Given the same input, the memories only tied the fold (`memory_loss`, run 48119568632), and they are being removed (#402).

So the question the score must answer is the owner's: does a predictor lock in with the music's repetition, keep the lock, get it back fast after a break, and land the high-impact hits? Which instrument it thinks it is following does not matter.

**Scope.** A scorer and study change only, offline. Nothing on the chip changes, and nothing is built until the owner has reviewed this design.

#### What the published methods say (read for this design, 2026-12-08)

[V] read (for code, the source itself); [U] abstract, or a secondary statement only.

- **Beat continuity: Davies, Degara & Plumbley, C4DM-TR-09-06, 2009** (the report itself was not reachable; its definitions as implemented in mir_eval's `beat.py` [V], and as restated by Davies & Böck, ISMIR 2014 [V]).
  - A beat counts toward continuity only if it is within ±17.5% of the inter-annotation interval (IAI) of its annotation, and the interval from the previous estimated beat is within 17.5% of the IAI. Each annotation is matched at most once.
  - CMLc is the longest continuously correct region over the excerpt; CMLt is the total share of correct beats. AMLc and AMLt take the best of five variants of the annotations: as is, off-beat, double, and two halves.
  - Davies & Böck: listener ratings correlate best with Continuity-T (0.89) at a ±9% tolerance, not the default 17.5%; most published accuracies are "somewhat inflated due to the use of artificially generous parameterisations".
- **Information gain** (same sources): a histogram of beat errors, normalised by the local IAI into (−0.5, 0.5), compared with a uniform histogram by KL divergence. It runs both ways and takes the worse. The maximum is log2 K bits for K bins (40 by default; mir_eval 41 and normalised to 1). It is the measure least sensitive to metrical level. It rewards a consistent error, so a tracker locked steadily to the off-beat scores as well as one on the beat.
- **Continuity does not test transitions: Collins & Cross, "Beat tracking and reaction time", RPPW 10, 2005** [U]. Measures like "the longest continuously tracked segment … do not adequately test behavior at transitions". Their reaction time after an abrupt period or phase change is the first of three consecutive taps matched to the truth. Humans were not clearly faster than the computational trackers, but more reliable. Grosche, Müller & Sapp (ISMIR 2010) [U] evaluate with a context of L consecutive beats ("L-correct" detection).
- **Onset and drum-transcription matching: mir_eval `onset.f_measure` and `util.match_events`** [V]. The window is ±50 ms. Matching is a maximum one-to-one bipartite matching (Hopcroft–Karp), with P = matches / estimates and R = matches / references. T3's `pair_index` already does the same (§4.0).
  - Wu et al.'s drum-transcription review (TASLP 2018) [V] scores each instrument on its own, with F = 2TP / (2TP + FP + FN) at ±50 ms ("consistent with many previous studies on ADT … and onset detection"). Humans separate two clicks only from about 8–10 ms apart.
- **Prediction scored on what follows.** IDyOM (Pearce 2005, 2018) [V] scores each event by its information content, −log2 of the probability the model gave it before it happened. The per-piece short-term model "takes control as the piece repeats". This is the prequential principle (Dawid 1984 [U]). MIREX Patterns for Prediction (Janssen, Collins & Ren, ISMIR 2019) [V] scores continuations against the truth that follows, at growing distances; its translation invariance is a listed flaw. Predictive-processing accounts of rhythm (Vuust & Witek 2014 [V]; Vuust et al. 2022 [V-pre]) treat the metre as the prior and repeated rhythm-section patterns as piece-specific ("veridical") expectations. They give no metric.
- **High-impact moments in dance music.** Solberg & Jensenius (Empirical Musicology Review 11(3–4), 2017) [U]: 16 dancers rated "the build-up and drop as particularly pleasurable and motivational in terms of dancing", and the group's movement changed most across breakdown, build-up and drop. Yadati 2018 (§4.20): a break is "usually marked by the removal of the bass drum", and 80% of drops sit on a structure boundary.
- **Chance level by surrogates.** Theiler et al. (Physica D 58, 1992) [U]: compare a statistic with its value on surrogates that keep some properties of the data and destroy the one under test. The existing studies' "ABOVE ITS CHANCE LEVEL" rows (`memory_loss_study.rotated`) rotate each cycle's predictions by a random whole number of bins.
- **Censored times.** The restricted mean of a time-to-event outcome, capped at a horizon (Royston & Parmar, BMC Med. Res. Methodol. 13:152, 2013) [U], summarises times when some events never happen before the cap.
- **Multiple comparisons.** Holm 1979 [U] (step-down, family-wise error); Benjamini & Hochberg 1995 [U] (step-up, false discovery rate), valid under positive dependence (Benjamini & Yekutieli 2001 [U]).
- **Not found:** no published measure of "predicting the repeated pattern" from audio events, and no published impact weighting for onset or beat scores.

**Added for the owner's open questions (researched 2026-12-08; used in "Open questions" below):**
- **Metric validity against listeners: Davies & Böck, ISMIR 2014** [V]. 48 excerpts of 15 s, rated 1–5 by 22 listeners. Beat F-measure correlates 0.77 with the ratings on the annotations alone. Continuity-C reaches 0.86 with the off-beat and double/half readings, and every measure but Goto's is above 0.80 with them. The authors aim "towards a single unambiguous measurement", but allow that the right one may depend on "the goal of the evaluation".
- **mir_eval** [V]: `segment.detection` counts a boundary hit within a window (0.5 s by default; MIREX also reports 3 s). `beat.trim_beats` drops beats before 5 s, "a common preprocessing step". Beat F uses ±70 ms. Every unmatched estimate lowers precision.
- **SALAMI: Smith, Burgoyne, Fujinaga, De Roure & Downie, ISMIR 2011** [V].
  - 974 pairs of independent expert annotations. Boundary F between annotators: 0.69 at ±0.5 s and 0.77 at ±3 s (large scale); 0.73 and 0.82 (small scale); 0.80 and 0.89 at the best-matching levels.
  - The annotators adopted "a preference to have segment boundaries fall on downbeats, even in the presence of pickups".
  - An annotation took 15–20 minutes (mode) for a 4:21 song.
- **Nieto, Farbood, Jehan & Bello, ISMIR 2014** [V]: 48 listeners, then 23. For section boundaries, "precision is perceived as more relevant than recall"; an F_β with β = 0.58 predicts their choices.
- **McFee, Nieto, Farbood & Bello, Frontiers in Psychology 8:1337, 2017** [V]: 884 SALAMI tracks with two annotators. Flat boundary scores are "confounded by superficial differences between otherwise consistent hierarchical annotations": annotators mark different levels.
- **The Harmonix Set: Nieto et al., ISMIR 2019** [V]: 912 tracks, sections coded by professional musicians in a DAW on a MIDI tempo map. 81.1% of segments start on a downbeat and 10% on beat 4 (one-beat count-ins).
- **Isophonics: Mauch et al., OMRAS2 metadata report, 2009** [V]: no boundary placement rule is stated.
- **Bruderer, McKinney & Kohlrausch, ISMIR 2006** [V]: 18 listeners, 6 songs. A boundary's salience rating correlates with how many listeners mark it within 2.4 s. The cues with the highest mean salience are "change in the strength of the rhythm" and a change in drums, though named only 5 and 32 times; the strongest cue named more than 100 times is a change in rhythm.
- **Drop labels: Yadati, Larson, Liem & Hanjalic, ISMIR 2014** [V].
  - One author marked the drops of 100 tracks in about 6 hours, at "the point where the buildup ends and the bassline is re-introduced". There was no second annotator.
  - Scoring windows were 3–15 s, with 5 s judged "acceptable to listeners" (the authors' estimate).
  - SoundCloud timed comments were noisy weak labels. In MediaEval 2014's drop task (Yadati, Ayyanathan & Larson [V]), three crowd labels per 15 s segment were aggregated, with experts' labels as the truth.
  - Yadati 2018 (§4.20): only 60% of annotated breaks sit on a structure boundary (drops 80%), and build-ups are the hardest to place, even for people.
- **Sound event detection: Mesaros, Heittola & Virtanen, Applied Sciences 6(6):162, 2016** [V].
  - A false positive is where "the reference indicates an event to be inactive in that segment, but the system output indicates it as active". The annotations are taken as correct, though "highly subjective".
  - They recommend several metrics, since "the different measures disagree".
- **PSDS: Bilen et al., ICASSP 2020** [V]: a false positive on another labelled class (a cross-trigger) is counted separately, at a user-set cost α_CT. **DCASE 2024 Task 4** [V] ranks with α_CT = 0. It scores each dataset only on the classes that dataset annotates (missing labels are masked in training).
- **Don't-care regions: PASCAL VOC's `voc_eval.py`** [V, the code]: a detection matched to an object marked "difficult" counts as neither a true nor a false positive, and difficult objects are left out of the positives. A person marks the ignored objects; they aren't inferred from missing labels.
- **Positive-unlabelled evaluation: Jain, White & Radivojac, AAAI 2017** [V]. Scoring unlabelled items as negatives underestimates performance. Correcting precision needs the share of positives among the unlabelled, which is estimated, not known.
- **Primary and secondary endpoints: ICH E9, Statistical Principles for Clinical Trials, 1998** [V].
  - §2.2.2: "There should generally be only one primary variable", the one "capable of providing the most clinically relevant and convincing evidence directly related to the primary objective". It is specified in the protocol with its rationale, and "Redefinition of the primary variable after unblinding will almost always be unacceptable". Secondary variables are pre-defined, with their roles stated, and "should be limited".
  - §2.2.3: a composite is allowed by "a pre-defined algorithm", and its components may be analysed separately.
  - §2.2.5: when every one of several primary variables must show the effect, "there is no need for adjustment of the type I error".
  - §2.2.6: a surrogate "may not be a true predictor of the clinical outcome of interest".
- **Composite weights: OECD/JRC, Handbook on Constructing Composite Indicators, 2008** [V]: "Regardless of which method is used, weights are essentially value judgements". Step 7 is uncertainty and sensitivity analysis. Trial reviews find composites' components often of unequal importance and ask for them to be reported (Freemantle et al., JAMA 2003; Cordoba et al., BMJ 2010) [U].
- **Drop response: Solberg & Dibben, Music Perception 2019** [U]: drop sections drew higher skin conductance than the rest of the break routine.
- **Metrical accent and attending: Lerdahl & Jackendoff 1983; Large & Jones, Psychological Review 1999** [U]. They rank metrical positions and model attention peaking at expected times. Neither gives a weight for a section's first hit.
- **Also not found:**
  - a validation of a drum-dropout or kick-gap proxy against human section boundaries;
  - a published inter-annotator agreement for drop, fill or vocal-hit times;
  - any MIR treatment of predictions on real but unlabelled events;
  - a source for the number of tracks a paired verdict needs.

#### Design (`confidence_study.py` extension, mirror; `tests/tracker/pattern_lock_ref.py`, the independent reference)

**Truth: anchors, not classes.**
- The anchors are the union of the human kicks and snares of every complete review (R2; hats are still never targets). A kick and a snare in unison are one musical event, so the union is deduplicated:
  - clusters are non-chaining: a hit starts a cluster, and each later hit within 50 ms of the cluster's first hit joins it (a chaining merge is the known mutant, §3.3);
  - the anchor's time is the cluster's first hit, and its classes are kept (kick, snare or both) for the class diagnostics.
- **Why 50 ms, not track_grid's 12 ms:** with one-to-one matching at ±50 ms, one prediction can't be credited with two anchors closer than the tolerance. On the 15 reviews it makes no practical difference: 880 snares lie within 12 ms of a kick, and one (dnb-liquid) at 12–50 ms. That gives 4386 anchors at 50 ms against 4387 at 12 ms, from 5268 hits.

**Boundaries: owner markers first, label breaks named.**
- An **owner boundary** is a section marker on a review with `sections_reviewed: true`, read by `blinky_scoring.sections.load_reviewed_sections`. Never seeds (§4.20).
- **0 of the 15 complete reviews have owner markers today** (corpus `main` at #57; the labels-sync workflow reports nothing pending, and the reviewer's export holds no changed track, 2026-12-08). Seeds exist for all 18 tracks.
- So a **label break** is used, named as such in every report, and it stays once owner markers come (below). A label break is a gap of at least G = 6 s between consecutive human kicks; its boundary is the returning kick. This follows Yadati's removal of the bass drum, in seconds (R5).
  - On the 15 reviews that gives 9 breaks on 6 tracks: amapiano 3, reggaeton 2, dnb-energetic, dubstep, techno-machine and trance-party 1 each. That is the same set as the existing `T3_return` split (4 human bars).
  - The kick only places the boundary here. What is scored is the anchors.
- **Two sources, kept side by side (open question 1, changed 2026-12-08 on the literature).** Owner markers don't replace label breaks. A label break and an owner marker within 3 s of each other (the wide MIREX boundary window) are one boundary. τ and H_E are reported per source, and per marker type for owner markers. The overlap between the two sources is printed, as §4.20 does for the seeds. Each report lists, per track, which source each boundary came from.

**Predictions: T3's, unchanged.**
- Each predictor predicts at the tracker's own cycles (`tracker_cycles`, `cycle_predictions`, `place`). Horizons are as T3's (`horizon_predictions`: the pattern held at the wrap, extrapolated h − 1 periods, no later wrap read).
- Each prediction stream is scored at its known lag (`harness_lag`: the fold at `ONSET_S`, kick events at `KICK_EVENT_S`, snare and candidate events at `CANDIDATE_S`), with no search (§6).
- Compared predictors are scored on the windows both score (`confidence_study.pair_micro`), each charged for every prediction in them wherever the other predicts.

**Cycles in report order (2026-12-09; T3's rule).**
- **What stopped parity:** on breakbeat-drive (tracker-study 48455813461) the chip reported a cycle starting 32.7 ms before the one before it, which the reference refused and the mirror accepted. Traced through the harness (tracker-study 48464973883 and 48465489993, staging 9b0e271):
  - The tracker held 80 frames, snapped to 20 at frame 566 and back to 80 at frame 572, each a snap (gain 1 at a period jump). The second snap's phase error compared a phase of the 20-frame period with a target of the 80-frame one, and read as a forward crossing of the accent. So the cycle counted at frame 557.2 (reported at 558) was reported again at 572, as one starting at 555.2.
  - On the 18 reviews, 21 reports did the same, every one at a snap. 12 started before their predecessor (−0.4 to −338 ms: breakbeat-drive 1, dnb-energetic-breakbeat 2, garage-uk-2step 5, reggaeton-fuego-lento 2, techno-machine-drum 1, techno-minimal-01 1). 9 started 0.4–47 ms after it (afrobeat, breakbeat-background, edm-trap, garage 2, reggaeton 3, techno-dub). The next nearest start was 81 ms after its predecessor.
- **A firmware bug, fixed on the chip (#431).** The same accent was counted twice. Each consumer of the cycle starts, checked:
  - `beatCount` ticked twice, so the generators got a second beat event for one accent;
  - S3 learned the kicks between the two starts twice: the cycle before ends at the earlier start with no heard bin, the one before that learned up to the later start, and the restated cycle collects from the earlier one. Its silence clock also counted the unheard cycle as a full period of silence. The kick gate's slot snapping runs inside S3's cycle, so it was hit the same way;
  - the fold and the pattern bias read no cycle start (the fold comes from the ACF snapshot, the bias from the phase), and S1's pending switch applying at the extra report changes nothing it reports.

  Now a forward correction counts a new accent (a cycle report and a beat) only if the cycle it implies begins more than 50 ms after the last one counted (`PhaseClock::newAccent`). 50 ms is the tolerance within which every score here treats two hits as one event. No correction at a constant period comes that close (it lands at least half a period on), and none of the 18 reviews' constant-period corrections changes. The study prints each run's count (`CYCLE ORDER`), 0 on the 18 reviews since the fix.
- **The scorer's rule is T3's:**
  - the cycles are the tracker's reports in report order, each predicting its own times over its own period from its own start;
  - the predictions are pooled and matched one-to-one over the track;
  - the span runs from the first report's start to the last report's end.
  - A cycle that starts before its predecessor (from an older build, or any other source of cycles) is kept as reported: not reordered, dropped or clipped. Where two cycles overlap both predict, and a prediction left unmatched is false, as in T3 (`t3_windows`: two predictions at one time are two predictions).
  - The reference no longer refuses such a cycle; the mirror never did. So PL and T3 agree on what a cycle is: with the kicks alone as anchors, PL's per-window F is T3's on the same cycles (L0).

**(a) Lock F: next-cycle hit timing, precision counted.**
- **Matching** as T3 (`pair_index`: maximum one-to-one at ±50 ms), predictions against anchors.
- **Windows** as T3: 4 s with a 1 s hop after warm-up. Each pair counts in its anchor's window, and each unmatched prediction in its own.
- **Per window:** P, R and the weighted F_w = 2M / (2M + U_a + U_p). M is the summed weight of the matched anchors, U_a that of the missed anchors, and U_p the number of unmatched predictions (each weight 1). With every weight 1 this is T3's F. P and R are reported unweighted beside it, so a dense predictor's low precision is visible.
- **Windows with no anchor: two readings (open question 2, changed 2026-12-08 on the literature).** The truth can't say whether a prediction in a drumless stretch is wrong, since the bass, synths and vocals that carry the pattern there are unlabelled.
  - **PL_f** scores those predictions as false, as T3 does (§6) and as every published event score does.
  - **PL_u** leaves windows with no anchor unscored.
  - A decision row needs both readings to agree (see "Multiple comparisons"). Stray events in a break also delay the re-lock (b), and they are reported as **break predictions per second**.
- **The headline, PL = F − F⁰:** the lock F above its own chance level, at h = 1, with h = 2 and 4 beside. Every weight is 1 by default (open question 3); the entry-weighted form is a sensitivity row.
  - **A track's F is micro (owner's decision, 2026-12-08):** the counts M, U_a and U_p are summed over the track's windows, then F = 2M / (2M + U_a + U_p) once (`micro_f`). This is how segment-based sound event detection is scored: the intermediate statistics "are aggregated over the entire test data, and the metrics are calculated based on the overall values" (Mesaros, Heittola & Virtanen, "Metrics for Polyphonic Sound Event Detection", Applied Sciences 6(6):162, 2016, §3.3 [V]; their "instance-based averaging or micro-averaging gives equal weight to each individual decision"). It has no 0/0 window: a window with no anchor and no prediction adds nothing, and one with predictions adds them to U_p. So PL_f charges a predictor for firing in a drumless stretch whatever the other predictor does there; a mean of per-window F on shared windows drops those windows for both when one is silent (the mutant below). PL_u leaves out the counts of the windows with no anchor. T3 and T3s are unchanged (per-window means, diagnostics). The per-window F, P and R stay in the output as diagnostics.
  - **F⁰, the deciding null: rot-16ths (owner's decision, 2026-12-08).** The mean over 20 seeded draws (`NULL_DRAWS`, `SEED`) of the same micro F with every cycle's predictions rotated by its own uniform whole number k of the music's 16ths, q = beat_s / 4 from `track_grid` on the human labels (the truth's beat on synthetic fixtures), k in [0, round(P / q)), wrapping within the cycle (`deciding_phases`, `grid_phases`). *(2026-12-22: the study and the chip scorer now take this mean exactly, without draws: §9, "The exact chance level".)*
    - **Why:** one chance level shared by every compared predictor, tied to the music's own 16ths rather than to a predictor's bins. The design first rotated by a continuous phase. Building it showed that a shuffled pattern on the 16th grid then sits above chance (+0.056 on 4/4, +0.0625 on brk: the grid credit), so "a shuffled pattern sits at chance" could not hold. Whole-bin rotation (rot-bins) puts the shuffled pattern at chance, but its chance level depends on each predictor's bins: a 32-bin grid with every other bin predicted keeps half its score. Rot-16ths puts both the shuffled pattern and every 16th exactly at chance, whatever a predictor's nb.
    - **Diagnostics, never deciding:** rot-bins (each predictor's own bins) and the continuous phase are printed beside it. The continuous one's margin over rot-16ths is the grid and timing alignment credit.
    - **Swing:** on a swung grid (odd 16ths late, as in 2-step) an even k keeps the swing aligned and an odd k moves the odd 16ths onto the straight positions. With swing within the tolerance (25 ms; 2-step's 62% at 130 BPM is about 28 ms) every k still matches and a shuffled pattern sits at chance (L0). With swing beyond it (70 ms; at 66% that needs a tempo under about 96 BPM) odd k match nothing, F⁰ about halves, and a shuffled pattern on the swung grid sits above chance (PL ≈ +0.16 on the L0 case). **Flagged, not tuned away:** on a heavily swung track rot-16ths credits any prediction on the swung grid.
    - **Grid quality:** each track's `track_grid` fit (the share of its kicks and snares within 12 ms of the fitted 16ths) and source (the human labels) are printed beside its rows, and a fit under 0.90 (`GRID_FIT_FLAG`) is flagged POOR (garage-uk-2step: 0.878 on the automatic grid). A flag, never a filter.
    - **Wrap remainder:** when a cycle's period P isn't a whole number of 16ths, a prediction that wraps lands |P − nq| off the grid (n = round(P / q)). Printed per track (median and maximum over the chip's cycles, ms); L0 has a non-integer-period case.
  - Rotating whole cycles keeps each cycle's count and spacing and destroys only where they sit against the music. An empty cycle's rotation is empty, so an abstainer's PL is 0, never below.
- **Minor hits (owner's decision, 2026-12-08):** hits that are real but not musically important (ghost snares among them) are flagged minor in the reviewer. They are out of the kick and snare truth; a prediction matched to one is neither a hit nor false (the don't-care set below); missing one is no miss. The share of a predictor's predictions landing on minor hits is printed as a diagnostic (lower is better), never deciding. The set comes from blinky_scoring's loader (`load_drum_labels`' `minor_kicks` and `minor_snares`, read by `confidence_study.minor_hits`) once the pinned corpus has it, and is empty until then, which every report says. On corpus `main` at 577bebd the loader exists and the 18 complete reviews carry no minor flag yet. This repo's pin has the loader since #428 (corpus 91fcacb, 2026-12-09); still no review carries a flag.
- **Lock share** (continuity, as CMLt): the share of the anchors that sit in a run of at least K = 3 consecutive matched anchors with no unmatched prediction between the run's first and last anchor. Reported beside PL.

**(b) Re-lock time after a boundary.**
- Let a₀ be the first anchor at or after the boundary (the entry). The predictor is **locked at** the first anchor a_j ≥ a₀ that starts a run of K = 3 consecutive anchors, all matched by h = 1 predictions, with no unmatched prediction between a_j and a_{j+2}.
  - K = 3 is Collins & Cross's three consecutive taps. K = 2 and K = 4 are printed as a sensitivity check, never chosen on the reviews.
  - "No unmatched prediction inside the run" is continuity's period condition carried over to aperiodic events: a stray light between two hits breaks the lock as an off-period beat breaks continuity.
- **τ = t(a_j) − t(a₀)** in seconds, with the number of anchors before the lock beside it. τ = 0 when the lock survived the boundary.
- **Capped:** if no lock comes before the next boundary, the end of the track or 30 s after a₀, τ is that cap C, and the boundary is counted "not locked".
- **Per track:** the mean of the capped τ over its boundaries, the restricted mean (Royston & Parmar). Lower is better. Its chance level is τ of the rotated predictor (the same draws as (a)).

**(c) High-impact moments.**
- **Today:** each boundary's entry a₀, the first hit after an owner marker, or the returning kick of a label break: the drop. Kicks and snares are the other anchors, at weight 1.
- **No weight in PL; the entry scored on its own (open question 3, changed 2026-12-08 on the literature).** No source gives an impact weight, and a weight is a value judgement (OECD/JRC). So the entries are reported as their own secondary outcome:
  - **H_E**, the share of entries matched by an h = 1 prediction, with its own chance level (the rotated predictor). It is pooled over boundaries: 9 entries on 6 tracks today is too thin for a per-track verdict, so H_E never decides one. With owner markers, it is also reported for the drop-typed ones alone.
  - **Sensitivity row:** PL with each entry weighted w_E = the track's mean number of anchors per human bar (on `track_grid` bars that hold any anchor; about 2–6 on the reviews), and with w_E = 8. Missing a weighted entry costs as much as missing w_E ordinary anchors. It is printed beside PL so the value judgement is visible, and it never decides a verdict.
- **Slot for later, not required:** owner-labelled impacts (fills, vocal hits), once the reviewer offers them, become entries with their type, scored in H_E. Drops already come from drop-typed section markers (§4.20). Nothing waits on this.

**Abstention.**
- A cycle with no prediction adds no false predictions, and its anchors are misses.
- Its rotation is empty too, so a predictor that always abstains scores PL = 0, never below.
- A predictor that abstains after a boundary delays its own lock (b).
- This is T3's rule ("abstention scores as misses", §9 #399's entry).

**Guards.**
- **Chance:** every predictor is read above its own chance level (PL), never on raw F alone. Its raw F, F⁰ and the diagnostic nulls (rot-bins, the continuous phase) are printed beside it.
- **No every-beat baseline or prior** (owner, 2026-12-07). No study or verdict uses a predictor that puts a hit on every beat. It appears only as an L0 fixture that must lose on syncopated patterns.
- **The test set is mostly four-on-the-floor.** Every PL verdict also prints its mean over the non-four-on-the-floor reviews. A review counts as four-on-the-floor when at least 75% of its human bars that hold a kick hold one within ±50 ms of each of their 4 beats. This is a label property of the track, not a predictor. A gain that holds only on the four-on-the-floor tracks is named in the reading. It is a report, never a veto (§6's mean-gain bar).
- **Verdicts:** `verdict.summarize` rows as every study: the mean of the per-track deltas, the paired bootstrap 95% interval, the exact sign-flip p, without the top track, the median, up and down, and the tracks down beyond their own noise.
- **Multiple comparisons, new in `verdict.py` (the family narrowed 2026-12-08, open question 4):**
  - **One primary row per candidate** (ICH E9 §2.2.2): PL at h = 1 against the fold. The four candidates of the first use make a Holm family of 4 rows, not 16. The "above its chance level" rows are a second family.
  - **Pre-specified secondary rows, never deciding:** PL at h = 2 and 4, τ, H_E, the lock share, the entry-weighted sensitivity row, and T3 and T3s. They are printed with their direction and BH's q as the exploratory read.
  - Each row gets a two-sided sign-flip p (the one-sided p reads only gains).
  - **A primary row reads "gain" or "loss" only when `verdict.reading` says so for both readings, PL_f and PL_u (open question 2), and each one's Holm step-down adjusted p is at most 0.05.** Requiring both needs no further adjustment (ICH E9 §2.2.5). When the readings disagree, the row reads "decided by drumless stretches", with break predictions per second beside it. Otherwise it reads "within noise" with the direction, as now.
  - With 15 tracks the smallest two-sided sign-flip p is 2 · 2⁻¹⁵ ≈ 6 × 10⁻⁵. **Power, derived** (exact two-sided sign-flip, per-track deltas normal with standardised mean d_z, 400 draws each, about ±0.03):

    | tracks | threshold | d_z = 0.5 | d_z = 0.8 | d_z = 1.2 |
    |---|---|---|---|---|
    | 6 | 0.05 | 0.14 | 0.25 | 0.47 |
    | 9 | 0.05 | 0.26 | 0.52 | 0.90 |
    | 12 | 0.05 | 0.36 | 0.71 | 0.96 |
    | 15 | 0.05 | 0.46 | 0.83 | 0.98 |
    | 15 | 0.0125 (Holm's first step, 4 rows) | 0.21 | 0.58 | 0.95 |
    | 15 | 0.003 (Holm's first step, 16 rows) | 0.08 | 0.38 | 0.84 |

    On 15 reviews only a large, consistent effect is likely to be confirmed, and narrowing the family from 16 rows to 4 raises that chance at d_z = 0.8 from 0.38 to 0.58. Below 6 tracks no p can reach 0.05.
  - **τ has boundaries on 6 tracks today** (power 0.25 at d_z = 0.8 even unadjusted). It is secondary, reported per boundary (9 today). A τ comparison worth reading needs about 12 tracks with boundaries (open question 1).

**Where this departs from the published metrics, and why:**

| Published | Here | Why |
|---|---|---|
| Drum and onset F, per instrument (Wu 2018; mir_eval) | One class-agnostic F over the kick and snare union, deduplicated at 50 ms | The north star: the hit and its timing count, not the class. T3 and T3s keep the per-class view |
| Beat F at ±70 ms (mir_eval beats) | ±50 ms, at the known lag | The onset and drum convention, already T3's. Davies & Böck: tighter tolerances track listeners better. ±30 ms stays reported (§6) |
| Continuity: one beat plus its predecessor, IAI-relative tolerance and period check | K = 3 consecutive matched anchors, absolute ±50 ms, no unmatched prediction inside the run | Anchors are a pattern, not a periodic sequence, so an IAI tolerance would mix 16th and bar gaps. The stray-prediction condition replaces the period check |
| AML (off-beat, double, half variants) | None | The anchors are events, so a cycle at any multiple that predicts them scores the same (patterns fold the same at any multiple). Accepting the off-beat would credit a light on the off-beat while the music accents the beat: a visible miss |
| CMLc (longest continuous segment) | Re-lock time per boundary, and lock share | Collins & Cross: the longest segment doesn't test transitions, and re-locking after breaks is where the memories lost (#399) |
| Information gain | Not used as a score | It needs a beat sequence to normalise errors by, and it rewards a consistent wrong phase. The known lag already absorbs a constant latency |
| IDyOM information content | Not used for set predictions | A yes/no prediction has p ∈ {0, 1}, so IC is infinite on any miss. Its principle is kept: each prediction is scored causally, on what follows. §6's Brier score stays beside for probabilistic predictors |
| MIREX PfP translation invariance | None | The known lag (§6); PfP lists its invariance as a flaw |
| Unweighted F | Unweighted F, with the entry hit rate H_E as its own secondary outcome and an entry-weighted row for sensitivity | No published impact weighting was found, and weights are value judgements (OECD/JRC). The drop matters perceptually (Solberg & Jensenius), so it is scored on its own rather than folded into PL |
| Unmatched estimates are false (mir_eval, Wu 2018, Mesaros 2016) | Two readings, false (PL_f) and unscored where nothing is labelled (PL_u); a verdict needs both | The published scores assume every target event is labelled. Here the pattern's carriers in drumless stretches aren't, so the conventional reading underestimates a predictor that follows them (Jain 2017) |

#### How it relates to T3 and T3s: report beside, and PL becomes the deciding headline

**Recommendation:** once PL has passed every test layer below, it becomes the headline that new verdicts are decided on: PL at h = 1, the single primary row per candidate, fixed in this plan before the first real-track number and not redefined after it (ICH E9 §2.2.2). T3 and T3s stay in every report, beside it, as pre-specified secondary class diagnostics. They are not removed.
- **Why not replace them:** every §9 verdict to date is in T3 and T3s, so they are the continuity with that history. They are also the diagnostic that tells which class a predictor follows: a predictor with PL high and T3 low is locked to the pattern through non-kick events. That is the north star's "mislabels bass notes as kicks … then that is a win", and it's worth seeing as such.
- **Why not keep T3 the headline:** it marks down exactly the predictors the owner calls a win.
- T3 and T3s also gain the same chance-level row (T3 − T3 at the rotated phase), since their raw values carry density as PL's do.

#### Test plan (every layer before any real-track number, R9)

**L0, the scorer on synthetic tracker output** (`test_pattern_lock.py`; synthetic cycles, bins and hit times, no harness).
- **Fixtures:** 120 BPM (16th 125 ms, bar 2 s), bar cycles of nb = 16, 64 bars, lag 0, T3's windows.
  - Pattern **4/4**: kicks on 0, 4, 8 and 12, snares on 4 and 12, so 4 anchors a bar after deduplication.
  - Pattern **brk** (A13's breakbeat with a backbeat): kicks on 0, 6 and 10, snares on 4 and 12, so 5 anchors a bar.
- **Values:** F is exact. The null's expected values are within ±0.03 of the values below (window edges move a few rotated predictions across windows); each test derives its expected values from the definitions. Under rot-16ths, shift k matches each anchor-prediction pair once over the 16 shifts, so E[F⁰] = 2|A||B| / (16(|A| + |B|)). The continuous phase's values (the design's first null, now a diagnostic) are kept beside, and L0 checks them too.

  | predictor (bins) | fixture | F | F⁰ rot-16ths | PL | F⁰ continuous | PL continuous |
  |---|---|---|---|---|---|---|
  | perfect (the anchors) | 4/4 | 1.000 | 0.250 | 0.750 | ≈ 0.19 | ≈ 0.81 |
  | every 16th (0–15) | 4/4 | 0.400 | 0.400 | 0 | ≈ 0.30 | ≈ 0.10 |
  | bass line not on the accents (0, 4, 6, 10, 12, 14) | 4/4 | 0.600 | 0.300 | 0.300 | ≈ 0.23 | ≈ 0.37 |
  | perfect | brk | 1.000 | 0.313 | 0.688 | ≈ 0.26 | ≈ 0.74 |
  | **bass line doubling the accents** (0, 4, 6, 10, 12, 14) | brk | 0.909 | 0.341 | 0.568 | ≈ 0.27 | ≈ 0.64 |
  | kicks only, perfect (0, 6, 10) | brk | 0.750 | 0.234 | 0.516 | ≈ 0.19 | ≈ 0.56 |
  | every beat (0, 4, 8, 12) | brk | 0.667 | 0.278 | 0.389 | ≈ 0.22 | ≈ 0.44 |
  | every 16th | brk | 0.476 | 0.476 | 0 | ≈ 0.36 | ≈ 0.12 |

- **What the table asserts:**
  - **A dense grid can't win:** every-16th has PL exactly 0 under rot-16ths on both fixtures, under every other predictor's PL in the table, and stays exactly 0 as every other bin of a 32-bin cycle (rot-bins would keep half its score there, 0.2).
  - **The every-beat predictor loses on the syncopated fixture:** below the perfect, bass-locked and kick-only predictors on brk. On 4/4 it ties the perfect one, which is why it is never a baseline.
  - **Locking to a bass line that doubles the accents is a win:** on brk the bass-locked predictor beats a perfect kick-only one on PL (0.568 against 0.516). On T3, against the kicks alone, the ranking flips (0.667 against 1.000), and the test asserts both. The same bass line, not on the accents (4/4), loses to the perfect predictor by 0.45, so what is rewarded is landing the accents, not the bass.
  - Micro and the window mean agree on the table (the same F in every window) within 0.01, and PL_u equals PL_f (every window holds anchors).
- **A shuffled pattern sits at chance:** a predictor drawing 5 uniform random bins in each cycle, independent of the music. Its PL is 0 within 3 standard errors under rot-16ths and under rot-bins, derived in the test from the draws' spread, on 5 seeds. Under the continuous phase it is the grid credit instead, E[PL] = 2|A||B|(1/16 − 2 tol/bar)/(|A| + |B|) (+0.056 on 4/4, +0.0625 on brk), also checked. (This was the contradiction found while building, which the owner settled by choosing rot-16ths.)
- **Swing** (2-step: kicks on 0, 7 and 10, snares on 4 and 12, odd 16ths late): a perfect predictor rotated by each k of 16 matches the straight grid's count on even k and nothing on odd k at 70 ms of swing, and the straight grid's count on every k at 25 ms. A shuffled pattern on the swung grid sits at chance at 25 ms; at 70 ms its F⁰ is the derived same-parity value, (|A_e||B_e| + |A_o||B_o|)/16 matches a bar, and its PL is above 0.1 (the flag above).
- **A period that isn't whole 16ths:** a 2.05 s cycle of 125 ms 16ths has |P − 16q| = 50 ms; rot-16ths draws k from all of 0–15 and a prediction on the 15th 16th rotated by 2 lands 50 ms short of the 16th.
- **Micro aggregation:** a hand case of two scored windows and one unscored (F = 2/9 over both, 0.4 on the first alone, and reading u counting only the anchored one); and A3's shape with two predictors identical but for the break, one predicting the pattern in bars 18–21 (windows with no anchor), the other silent there: PL_f charges the first (derived 0.75 × 2S/(2S + U) against 0.75), PL_u is equal for both.
- **Minor hits through one interface:** blinky_scoring's loader when it exists (sorted, its source named), else an empty set whose source says it is absent.
- **Don't-care events** (owner, 2026-12-08: ghost snares are real but don't matter musically; PASCAL VOC's "difficult"): the scorer takes an optional don't-care set. After the anchors are matched, the predictions still unmatched are matched one-to-one (the same rule) to the don't-care events inside the span. Those predictions are neither hits nor false: not in U_p, not strays, not break predictions. A don't-care event is never an anchor, so missing one costs nothing. L0 case: brk with a ghost a 16th before each snare on 12; a predictor lighting the ghost scores F = 1 with the ghosts as don't-care (10/11 without), and one skipping it scores 1 either way. Mutants: don't-care matches counted as false; don't-care events matched before the anchors. The source is the owner's minor hits (above).
- **Unlabelled repeats are don't-care too** (owner, 2026-12-22: "the labels only name the most important kick and snare events, other unlabeled repeated onsets should not be considered "misses" if they help improve the pattern lock"). `confidence_study.dontcare_events` adds them to the minor hits for every study and the chip scorer:
  - the events are the corpus's offline onset consensus (five detectors, `<stem>.onsets_consensus.json`), computed off the chip and the harness, so the score never forgives the chip's own events;
  - farther than 50 ms from every labelled kick, snare or minor hit (those stay the anchors' or the minor hits');
  - each repeats: another onset within 50 ms of 1, 2 or 4 human beats before or after it (`track_grid`, scorer-side as the bar null). A lone fill or crash doesn't pass.
  - This answers §6 question 2's objection to an inferred don't-care: it isn't inferred from missing labels, and a breakdown with nothing playing has no consensus onsets, so lights there are still false. The anchors still demand recall; the change only stops charging predictions that land on real, repeating sound (hats, percussion, bass notes).
  - Tests: `test_pattern_lock_unlabelled_repeats.py` (known answers at each lag and the tolerance, anchors left to the anchors, the three named wrong variants, the match through `lock_windows`, no consensus = today's set, missing or malformed files raise).
- **A cycle that starts before its predecessor** (breakbeat-drive's shape, on 4/4): bar 20's cycle reported 60 ms late, then restated 2 frames (32 ms) earlier, 28 ms late. The restated cycle matches bar 20's anchors and the late one's 4 predictions are false, window by window as derived (F_w = 2m / (2m + u_p)); the micro F follows from the same counts. With the kicks alone as anchors, every window's F equals T3's (`t3_windows`) on the same cycles. With the restatement as the last report, the span ends at its end (report order). Mutants: dropping it, clipping it to its predecessor's start, refusing it (the reference until 2026-12-09), and sorting the cycles by start.
- **Deduplication:**
  - the perfect predictor on 4/4 scores F = 1. Without deduplication it scores R = 4/6, F = 0.8;
  - a flam (a snare 30 ms after a kick) is one anchor;
  - three hits at 0, 40 and 80 ms make two anchors (0 and 80), not one.
- **Re-lock** (A3's shape): 16 bars of 4/4, an 8-bar break with no anchors, then 16 bars. The returning kick at 48 s is a label break (gap ≥ 6 s); in a variant it is an owner marker on a review with `sections_reviewed: true`, with the same result.
  - holds through the break: τ = 0, H_E = 1;
  - abstains for 2 cycles, then perfect: τ = 4.0 s (8 anchors before the lock), H_E = 0;
  - a 16th late (125 ms) for 3 cycles, then right: τ = 6.0 s;
  - never right again: τ = C = 30 s, counted "not locked";
  - one chance match at 48.5 s, then nothing until 52 s: τ = 4.0 s;
  - perfect, plus an extra prediction 0.25 s after each anchor for 2 cycles after the return: τ = 4.0 s;
  - 80 predictions at random times in the 16 s break, perfect outside it: τ = 0; in PL_u the windows wholly inside the break are not scored (nan), in PL_f they score 0; every window wholly outside it scores as the perfect predictor's in both, and break predictions per second = 5.0.
- **The entry-weighted sensitivity row:** on brk with an 8-bar break, w_E = 5. With the entry matched in a window, F_w equals the hand count, 2M / (2M + U_a + U_p) with the entry counted 5 times. Missing only the entry costs as much as missing 5 ordinary anchors in that window.
- **Abstention:** an always-empty predictor gives F = 0, F⁰ = 0 and PL = 0 on every window with anchors.
- **Horizons:** T3's L0 cases (§6) repeated on the anchors: a perfect predictor scores 1 at h = 1, 2 and 4; a 4%-long period decays as derived there.
- **The four-on-the-floor flag:** 4/4 is flagged and brk is not; 4/4 with 30% of its bars' beat-3 kicks removed is not flagged.
- **`verdict.py`'s Holm and BH:** textbook cases with hand-computed adjusted values (Holm's monotone step-down, BH's step-up with its running minimum); ties; a family of one, where both equal the raw p; nan rows left out; the family holds only the primary rows (secondary rows get BH's q and never read "gain" or "loss").

**Mutation checks (§3.3; each must fail at least one L0 test):**
- no deduplication (the 4/4 perfect case);
- chaining clusters (the 0/40/80 ms case);
- precision dropped, scoring R alone (every-16th wins);
- deciding on the continuous phase, or on the predictor's own bins, instead of rot-16ths (every 16th, as 16 bins and as every other bin of 32, is no longer exactly at chance);
- a track's F as the mean of per-window F on shared windows instead of micro (the drumless case ties);
- micro F without precision, and micro PL_u counting the windows with no anchor (the drumless case);
- PL_u scoring every window, including those with no anchors (the break's windows score 0, not nan);
- a primary row reading "gain" when only one of PL_f and PL_u does (a hand case where they disagree reads "decided by drumless stretches");
- K = 1 (the chance-match case gives 0.5 s);
- runs that ignore unmatched predictions (the extra-prediction case gives 0);
- τ measured from the boundary's marker instead of the entry anchor, with a marker 1 s before the first hit (τ off by 1 s);
- the uncapped τ (the never case has no finite value);
- reading seeds when `sections_reviewed` is false (the reader's skip case, §4.20);
- the horizon reading a later wrap (§6's 4%-period case);
- Bonferroni in place of Holm (a hand case where only step-down rejects); BH step-down in place of step-up.

**L1, reference against mirror.** `pattern_lock_ref.py` is written from this section alone, by a different hand from the mirror:
- plain loops;
- maximum matching by augmenting paths;
- runs counted anchor by anchor.

The `confidence_study` mirror must equal it: integer outputs exactly (matches, runs, lock anchors, "not locked" counts), floats within 1e-12. It is checked on the L0 fixtures, on 200 random fixtures (random patterns, cycles jittered ±1 frame, period jumps, some restating the cycle before so that it starts before its predecessor, random breaks and abstentions), and on the stored predictor outputs of one tracker-study run on every complete review.

**L2, audio scenarios through the harness** (`synth.py` truths as anchors; each compares predictors at the same cycles, so the chip's cycle length affects both sides):
- **A3:** the fold's rule on the truth's anchors (`sfold`) has τ = 0. The scorer's τ for the chip's fold equals a count by hand from its dumped predictions.
  - **Found while building (2026-12-08):** τ = 0 for `sfold` can't hold on A3. The fold reads epochs inside the last 792 frames (12.7 s), and A3's breakdown is 15 s, so every epoch is silent at the return. The Winsorized fold then drops the one epoch that holds kicks, so `sfold` predicts nothing in the entry's cycle or the next and locks in the one after: P < τ ≤ 2P + one beat. The L2 test asserts τ > 0 with the entry missed, and that the scorer's τ equals the hand count for both the chip's fold and `sfold` (first run: `sfold` locked 4.2 s after the entry, on the chip's 0.96 s cycles, 2.05 beats).
- **A12:** a bass line not on the accents. The bass-flux fold's PL is below that of the fold's rule on the truth's anchors.
- **A17, new:** A13's sparse breakbeat at 128 BPM with a backbeat (kicks on 0, 6 and 10, snares on 4 and 12) and a bass line doubling its accents (bass on steps 0, 4, 6, 10, 12, 14).
  - **Found while building (2026-12-08), for the owner:** on A17 the chip's bass-flux fold does not lock above `sfold` on the truth's kicks alone (PL_f 0.195 against 0.264, window means under the continuous null; re-read under rot-16ths and micro F below). The L2 test checks the scorer's win case with the fold's rules on A17's bass line against the same rules on its kicks (same chip cycles); the plan's form is kept as a strict xfail.
  - As in L0: the bass-flux fold's PL is above that of the fold's rule on the truth's kicks alone, and its T3 is below it.
  - Generator tests as in §3.2: deterministic by seed; the truth matches the audio; the bass coincides with the accents within 2 ms.
- A failed expectation here is a finding to trace, as in every L2, not a number to tune.

- **A2d, a period jump** (128 BPM, then 60 BPM from 30 s): the chip's cycles change period by more than 10% after the step, and the study's real-output parity passes on them (`test_pattern_lock_study.py`).

**L3, L4, L6: not applicable.** No firmware changes. (The cycle-order fix above is a firmware change of its own, with its own tests in #431.)

**L5, measurement:** only after L0–L2 pass. See "First use" below.

#### First use, once built

Re-score on every complete review at the time of the run (the corpus's `complete` flag, `drum_errors_study.reviewed()`; never a fixed list: 15 on 2026-12-08, 18 once the three newly labelled tracks are published), at the chip's cycles, paired against the chip's fold, at h = 1, 2 and 4:
- the bass-flux fold (the chip's), the reference every other predictor is paired against;
- S3's 1× memory (study `memory_fold` after #402);
- the fold's rule fed the chip's kick events (`sfold`, gated as the chip);
- the fold's rule on all onsets (full-band flux). Its input is the picker's un-biased candidates (`CANDIDATE_S`), not the picked onsets, which the pattern bias shapes (R3);
- the fold's rule on snare stage D's events.

And the oracle beside them: the fold's rule on the human anchors (the input ceiling, as `memory_loss` reads it for kicks).

Every report also prints, per track, the grid rot-16ths rotates by (its `track_grid` fit and source, POOR flagged), the wrap remainder |P − nq| of the chip's cycles, the minor hits' count and source, and per predictor its own micro PL under each null (rot-16ths, rot-bins, continuous, and the continuous margin) and its share of predictions on minor hits. The BH family holds the plan's pre-specified secondary rows only (PL at h = 2 and 4, the two entry-weighted rows, T3, T3s, the lock share, τ and H_E); the steady-window rows, the diagnostic nulls and the break predictions per second are diagnostics outside it. Each primary row also prints its mean over the non-four-on-the-floor reviews, its deltas on POOR-fit grids, and, when it reads "decided by drumless stretches", the break predictions per second beside it.

**Where the next work goes is where the lock is lost** (reported, then proposed to the owner):
- steady-state PL far under the oracle's: the input (event precision or recall);
- τ long, or H_E low: break handling (the freeze and novelty against stray events, #399);
- PL high and T3 low: the predictor is locked through non-kick events, and that is the win the north star describes. No kick work follows from it.

#### Open questions for the owner, with what the literature says (researched 2026-12-08)

The owner asked for proven approaches backed by the literature. Each question below gives what the sources say, then the options and the recommendation. The sources are in "What the published methods say" above, marked [V] or [U]. Numbers marked *derived* are ours. Where the evidence changed a recommendation, it says **Changed** and what the recommendation was. Three changed (1, 2 and 3), one was narrowed (4), and two stand (5 and 6).

1. **Section boundaries while no review has owner markers.**
   - *What the literature says:*
     - Human boundaries are uncertain themselves. SALAMI's 974 pairs of expert annotations agree at boundary F 0.69 within ±0.5 s and 0.77 within ±3 s (Smith et al. 2011). Much of the disagreement is the level marked, phrase against section (McFee et al. 2017).
     - A change in the drums or in the rhythm's strength is among the boundary cues listeners rate most salient (Bruderer et al. 2006). In EDM a break is "usually marked by the removal of the bass drum" (Yadati 2018).
     - **No validation of a kick-gap or drum-dropout proxy against human boundaries was found.** The nearest number points away from it: only 60% of Yadati's annotated breaks sit on an annotated structure boundary.
     - The convention for scoring boundaries is the hit rate within ±0.5 s and ±3 s (MIREX, mir_eval `segment.detection`).
     - No source says how many tracks a paired verdict needs. Derived (the power table under "Multiple comparisons"): with 6 tracks, as τ has today, the power at α = 0.05 is 0.25 for a large effect (d_z = 0.8). About 12 tracks with boundaries give 0.71.
   - *So:* a label break and an owner marker measure different things. A label break is the moment the kick returns, which is the event (b) measures re-lock after, and it comes from labels placed to the millisecond. An owner marker is where the owner hears a section start, which is the north star's definition. But it can be a phrase change where the lock never breaks, and the literature hasn't shown the two coincide.
   - (a) Label breaks until you mark sections, with owner markers replacing them track by track. *Was recommended.*
   - (b) Wait for your markers before reporting (b) and (c).
   - **(c) Both sources, kept side by side.** *Recommended. Changed from (a).*
     - Label breaks stay permanently. Owner markers are added as a second named source, not a replacement.
     - A label break and an owner marker within 3 s are one boundary.
     - τ and H_E are reported per source, and per marker type for owner markers. The overlap between the sources is printed.
     - τ is a secondary outcome (question 4). Its comparisons become worth reading at about 12 tracks with boundaries, which only owner markers on more tracks can give.

2. **Predictions where no kick or snare is labelled** (drumless stretches).
   - *What the literature says:*
     - Every published event score counts them as false: mir_eval's onset and beat F, drum transcription (Wu 2018), and sound event detection (Mesaros et al. 2016: a false positive is where "the reference indicates an event to be inactive" and the system says active). Each assumes every target event is labelled.
     - Where the truth is known to be incomplete, the literature has two principled answers, and neither is "drop the region":
       - **a marked don't-care:** PASCAL VOC counts a detection on an object an annotator marked "difficult" as neither true nor false. A person marks what to ignore; it isn't inferred from missing labels. DCASE 2024 scores each dataset only on the classes that dataset labels;
       - **a positive-unlabelled correction** (Jain, White & Radivojac 2017): scoring unlabelled items as negatives underestimates performance. The correction needs the share of real events left unlabelled, which we don't know.
     - PSDS counts a false positive on another labelled class (a cross-trigger) separately (Bilen et al. 2020). The bass and hats aren't labelled here, so that split isn't available.
     - The only published settling allowances are the 5 s beat trim at a track's start (mir_eval) and onset collars of about ±100 ms (Mesaros). No source supports a one-bar allowance as in (c).
     - No MIR source treats predictions on real but unlabelled events.
   - *So:* (b) is the published convention, and it is biased against a predictor that follows unlabelled events, which is the north star's win (Jain). (a) is a don't-care inferred from missing labels, which the VOC practice doesn't license, and it also forgives lights in a breakdown where nothing plays. The truth can't settle it, so the score shouldn't pretend to.
   - (a) Not scored in F, reported as break predictions per second. *Was recommended.*
   - (b) Scored as false, as T3 does.
   - (c) Scored as false only after the first bar of the stretch.
   - **(d) Both readings, and a verdict needs both.** *Recommended. Changed from (a).*
     - PL is computed with drumless predictions false (PL_f) and unscored (PL_u).
     - A primary row reads "gain" or "loss" only when both do. Requiring both needs no further type I adjustment (ICH E9 §2.2.5).
     - When they disagree, the row reads "decided by drumless stretches", with break predictions per second beside it.
     - If that happens often, the literature's answer is a marked don't-care: an owner mark meaning "the pattern carries on here", as VOC's "difficult" flag. Not a rule.

3. **The section entry's weight.**
   - *What the literature says:*
     - The drop matters to listeners. Dancers rate the build-up and drop as "particularly pleasurable" and move most across breakdown, build-up and drop (Solberg & Jensenius 2017 [U]). Drop sections raise skin conductance above the rest of the break routine (Solberg & Dibben 2019 [U]).
     - **No source gives a weight.** The metrical-accent and attending literature (Lerdahl & Jackendoff; Large & Jones [U]) ranks metrical positions and models expectancy, but gives no weight for a section's first hit. No published onset, beat, drum or event score weights events by impact. PSDS's one event-type cost is set by the user, and DCASE 2024 sets it to 0.
     - On composites: "Regardless of which method is used, weights are essentially value judgements", to be checked by sensitivity analysis (OECD/JRC 2008). ICH E9 allows a pre-defined composite with its components analysed separately (§2.2.3). Trial reviews ask for the components to be reported (Freemantle 2003; Cordoba 2010 [U]).
     - Derived: there are 9 entries among 4386 anchors. A weight on the scale of a bar barely moves the mean PL, and a weight large enough to matter, such as 8, is a value judgement with nothing to set it.
   - (a) One bar's anchors (w_E ≈ 2–6). *Was recommended.*
   - (b) A fixed larger weight, such as 8.
   - **(c) No weight in PL; the entry hit rate H_E reported as its own secondary outcome, with its chance level.** *Recommended. Changed from (a).* H_E says plainly whether the drop is landed, which a weight inside PL would hide. It is pooled (9 entries today), so it can't decide a verdict on its own. PL with w_E = one bar's anchors and with w_E = 8 is printed as a sensitivity row, so the value judgement is visible rather than built in.

4. **PL as the deciding headline.**
   - *What the literature says:*
     - ICH E9 §2.2.2: "There should generally be only one primary variable". It is the one most directly related to the objective, specified with its rationale before the data are seen, and "Redefinition of the primary variable after unblinding will almost always be unacceptable". Secondary variables are pre-defined, with their roles stated, and "should be limited".
     - ICH E9 §2.2.6: a surrogate "may not be a true predictor of the clinical outcome of interest". T3 scores one class, which makes it a surrogate for the north star's lock.
     - Metric validity is judged against listeners. On 48 excerpts rated by 22 listeners, beat F correlated 0.77 with the ratings, and most measures exceeded 0.80 once off-beat and double/half readings were allowed (Davies & Böck 2014). They aim for "a single unambiguous measurement", while allowing that the right one may depend on "the goal of the evaluation". Mesaros et al. 2016 report several metrics because "the different measures disagree".
     - Neither PL nor T3 has been checked against listener ratings, and no published pattern measure has been.
   - **PL as the deciding headline, narrowed to one primary row.** *Recommended.* PL as the headline is unchanged. **Changed: what decides.**
     - Each candidate has one deciding row: PL at h = 1 against the fold, on both readings of question 2.
     - PL at h = 2 and 4, τ, H_E, the lock share and T3 and T3s are pre-specified secondary rows. They are reported with BH's q and never decide.
     - Holm runs over the primary rows only: 4 in the first use, not 16. Derived: at 15 tracks this raises the power at d_z = 0.8 from 0.38 to 0.58.
     - This is fixed in the plan before the first real-track number and not changed after it.
   - T3 as the headline, with PL beside it. Not recommended: T3 is a single-class surrogate for the objective.
   - *Left open:* a listener check of PL, in Davies & Böck's design (the lights against the music, rated), is the published way to validate a metric. It isn't proposed now.

5. **Owner-labelled impacts** (drops, fills, vocal hits).
   - *What the literature says:*
     - Drop times are cheap to label, but their agreement hasn't been measured. Yadati 2014: one author marked the drops of 100 tracks in about 6 hours, at "the point where the buildup ends and the bassline is re-introduced", with no second annotator. The scoring windows were 3–15 s, far coarser than ±50 ms.
     - Crowd drop labels needed several workers per segment (MediaEval 2014), and SoundCloud's timed comments were noisy. Build-ups are the hardest to place, even for people (Yadati 2018).
     - No published agreement for fill or vocal-hit times was found. ICH E9 asks for inter- and intra-rater reliability of a rated primary variable (§2.2.3).
     - Drops can already be marked: the reviewer's section markers have a "drop" type (§4.20).
   - **(a) Later; drops come from drop-typed section markers.** *Recommended, unchanged.* H_E is also reported for the drop-typed owner markers alone. A marker for fills and vocal hits waits: there is no agreement evidence to score them against. If it is built, re-marking a few tracks blind is the cheapest check of one annotator's consistency.
   - (b) An "impact" marker type in the reviewer now, marked alongside the sections.

6. **Where the reviewer places section markers: bar, beat or a finer grid** (added 2026-12-08). Today a marker lands on the nearest bar line of the track's grid, and Shift places it exactly.
   - *What the literature says:*
     - SALAMI's annotators adopted "a preference to have segment boundaries fall on downbeats, even in the presence of pickups" (Smith et al. 2011).
     - The Harmonix Set was annotated on a DAW tempo map: 81.1% of segments start on a downbeat and 10% on beat 4, one-beat count-ins (Nieto et al. 2019).
     - The Isophonics report states no placement rule.
     - Expert boundaries agree only coarsely: F 0.69 at ±0.5 s (SALAMI).
     - Derived: at 128 BPM a beat is 0.47 s and a bar 1.875 s. A one-beat error stays inside ±0.5 s; a one-bar error doesn't.
   - **As built: the nearest bar line, Shift for anything else (count-ins, extra bars).** *Recommended, unchanged.* Not a finer grid: human agreement isn't finer than ±0.5 s. Also, τ and H_E start from the first anchor at or after the marker, so any placement between the last hit before the boundary and the entry gives the same scores.


### 4.27 The pattern lock signal for the LEDs (owner, 2026-12-09; designed and pre-registered 2026-12-09, before any measurement of its rows)

**The owner's direction (2026-12-09, verbatim):** "focus on improving the pattern lock in. dont get distracted by specific hit identification and work to get a consistant repeatable signal that can be incorporated into the led design". And, the same day: "a features viability is not necessarily in its absolute score, but in the way it contributes to the whole."

**The goal.** A chip-side signal that:
- locks to the music's repetition well (high PL, §4.26);
- stays steady: no flicker, and a quick re-lock after a break;
- repeats: the same audio gives the same signal whatever its sub-frame start or the run-to-run timing.

The LED generators read it later. Kick or snare detection quality matters here only as far as it moves these numbers. This section designs the signal, pre-registers the rows that judge it, and ranks the candidates. The study is `tests/tracker/pattern_signal_study.py`; the independent reference is `tests/tracker/pattern_signal_ref.py`.

#### What the published methods and systems say (read for this design, 2026-12-09)

The stability literature already in the record (`COUPLED_RHYTHM_LITERATURE_2026_12.md` §1, §3, §6; `PATTERN_RECOGNITION_LITERATURE_2026_12.md` §4) isn't repeated here. It covers Davies & Plumbley's 3-frame consistency before a switch, Krebs's tempo changes only at beats, the bar pointer's pattern switches only at a bar line, Large & Jones's capped synchrony, and Collins & Cross's three taps. What follows is new. [V] means the paper or code itself was read; [U] means an abstract or a secondary source only.

- **Robertson, Stark & Plumbley, "Real-time Visual Beat Tracking using a Comb Filter Matrix", ICMC 2011** [V].
  - The switch rule: "if w(τnew,θnew)·Y(τnew,θnew) > Y(τf,θf) then set τf,θf to τnew,θnew", with w = g(|Δτ|, σ = 4)·g(|Δθ|, σ = 10). It is a margin that grows with the distance of the move, not a dwell time. A half-beat phase move needs about 7.4× the current score (*derived*).
  - The authors built it to "synchronise lighting, video…", for "a stability of output which is valuable for aesthetic reasons". Its Hainsworth score is 60.5, against BTrack's 63.7: stability bought with some accuracy.
  - The record's "hysteresis before switching" (§5 there) paraphrases this rule. The word isn't in the paper.
- **B-Keeper: Robertson's thesis, QMUL 2009, ch. 3** [V, text without figures]. An accuracy measure gates every tempo and phase update in three zones:
  - above a threshold plus headroom: sync, raise the threshold, narrow the window;
  - inside the headroom: sync, change nothing (a dead band);
  - below the threshold: no sync; widen the window and lower the threshold.

  Drum fills misread unless sync is already good.
- **IBT (Oliveira et al. 2012; the Marsyas code, `ibt.cpp`)** [V, code]. An agent is lost after **8 consecutive** predictions outside its inner window. A new best agent must beat the old one by a factor (1.0–1.1). State recovery re-runs induction when the 3 s mean of the best score falls.
- **BTrack (`BTrack.cpp`)** [V, code]. The tempo is re-estimated only when a beat is output, through a Gaussian transition about 10 BPM wide. The next beat is predicted at the midpoint between beats by extending the cumulative score with zero input. There is no lock state.
- **madmom's online DBN** [V, code]: a per-frame argmax with no lock state. Beats closer than 60/max_bpm are dropped, because the forward path "often reports multiple beats close together".
- **How lighting and visualizer systems use rhythm:**
  - **Generated offline:**
    - rekordbox Lighting needs phrase analysis: "If tracks are not phrase-analyzed, you cannot perform lighting in sync with the tracks" [V, FAQ].
    - SoundSwitch's Autoscript works offline on the beat grid, and its users report that loose grids break the phrase analysis [V, support pages; U, forums].
  - **Live:**
    - SoundSwitch's live BPM mode re-estimates every 5–10 s. After 3 s below threshold it blacks out or holds its state [V].
    - LedFx's `bar_oscillator` is a flywheel: each beat reloads the period, and between beats it free-runs, "useful when audio cuts" [V, code].
    - WLED's audio-reactive peak is "high activity in a frequency bin", with a 100 ms refractory time and no clock [V, code].
    - MilkDrop and projectM give presets band levels relative to a ~4 s average. There is no beat decision [V, code].
  - **Generated light shows:** Skip-BART (ICLR 2026) [V, via a summary] scores 2.54 of 7 for rhythmic sync with rules, against 4.61 for human designers. It "fails to maintain the long-term rhythmic stability" of human designs.
  - **No published study of false flashes or flicker** was found.
- **Perception:**
  - For repeating pulse trains, people can't tell sync from async above about 4 Hz (Fujisaki & Nishida 2005) [U].
  - The flash–beep simultaneity window is about 300 ms wide at the 75% criterion, wider when the light leads (+150 / −140 ms) [U].
  - Sensorimotor synchronisation to flashes fails above about 2.5 Hz (Repp 2006) [U].
  - Interval discrimination is about 5 ms for sound and about 15 ms for vision [U].
  - No study of tolerated visual jitter was found.
- **Repeatability:** no published test of a beat tracker under sub-frame shifts, resampling or small gain changes was found. A test-retest measure here is new.

**What this design takes from it:**
1. **A lock state with a dead band, not an argmax:** on and off at different evidence (B-Keeper's headroom, IBT's 8 misses), and switches only after consistency (Davies & Plumbley; Robertson's margin).
2. **A flywheel phase with predicted hits** (LedFx, BTrack). It holds through short losses. The chip already has one: the PLP phase at the period in force.
3. **Timing slack, but no false flashes.** Perception forgives tens of ms. A flash where nothing repeats, or a pattern that flickers between cycles, is what lighting systems avoid (Robertson's "stability of output").
4. **Repeatability is ours to measure**, by sub-frame audio shifts and a second loop-timing seed.

#### The signal's contents (on the chip, in `RhythmSignals`, reported only)

| Part | What | Source | Update |
|---|---|---|---|
| Cycle position | phase in [0, 1) within the cycle | the PLP phase (exists; `AudioControl.phase`) | every frame |
| Period in force | frames per cycle | `plpPeriodF_` (exists) | every decision |
| **Predicted hits** | the cycle's predicted bins (`nb = int(P)` bins, bin 0 at the cycle start) | **the winning candidate below** (K: the fold's rule on the gated kick events) | each cycle report |
| **Next hit** | frames until the next predicted hit | the predicted bins and the cycle start; past the last bin, the same pattern extrapolated one period (§6's h = 2 rule) | every frame (derived, not stored) |
| **Lock state** | on or off, with a dead band | the lock rule below | each cycle report |
| **Confidence** | the share of hits among the last 16 outcomes, with the history length | the same history | each cycle report |

**The lock rule** (label-free and causal: the signal checks its own predictions against the events it is built from):
- At each cycle report, the cycle that just ended, [s₋₁, s), is checked. Its predicted times are matched one to one, within ±50 ms (PL's tolerance, 3.125 frames), against the gated kick events known at the report whose frames lie in [s₋₁ − 50 ms, s − 50 ms).
  - The window is shifted by the tolerance, so an event just before a cycle's first bin is checked against that bin, and each event is checked once.
  - The matching is the pattern lock's rule (closest pairs first, then augmenting paths), so which of two events a prediction takes is defined.
- Each pair is a hit (1). Each unmatched prediction or event is a miss (0). The outcomes enter a 16-outcome history in time order.
- **On** after **3** consecutive hits: Collins & Cross's three taps, and §4.26's own lock definition, so the chip's lock is the causal analogue of τ.
- **Off** after **8** consecutive misses: IBT's "lost" rule. At beat-length cycles that is about 2–4 s of a broken pattern, close to SoundSwitch's 3 s hold.
- Unchanged in between: the dead band. Off after 3 misses (Davies & Plumbley's 3) is printed as a sensitivity row, never chosen on the reviews.
- No outcome (no prediction and no event in a cycle) leaves the state unchanged.

**Why the kick events, and why the fold's rule.** §9's provisional run found the fold's rule on the gated kick events (`sfold_kicks`) the only candidate above the chip's fold: PL_f +0.056 [+0.022, +0.095], Holm 0.015. The week's equal-input finding agrees: the input limits the chip, not the memory structure. The bass-flux fold stays what the pattern bias and `plpPulse` read. Nothing here changes it (R1).

**Cost on the nRF52840 (R6), derived; L6 measures it:**
- **State:**
  - a bit ring of the gated kick events per frame over the reach: 30 s for K_freeze, 2048 bits = 256 B; K alone needs 792 + 8 frames, 100 B;
  - the predicted mask, up to 264 bins (`MAX_PATTERN_LEN`), 33 B;
  - the cycle start and period, 8 B;
  - the history, its length and the state, 4 B.

  About 0.3 KB in all, against `rsBytes` 2340 of 4096.
- **Scratch:** the fold's per-bin values for at most 264 bins, borrowed from `AudioTracker::scratchRaw_`, which `updatePlpAnalysis` uses only within its own call on the same task. So no new RAM.
- **CPU:** one fold per cycle, at most 12 epochs × 264 bins of two bit reads and one multiply-add, plus the Winsorized mean per bin. That is a few hundred µs once per cycle on the nRF52840, about 5–15 µs per frame on average (derived). The lock check reads at most a cycle's predictions and events.
- **The 60 fps path is untouched:** nothing in the render path, and the LED frame clock is the hardware timer's.

#### The candidates, ranked

All four use the fold's rule (§9's `sfold`: up to 12 epochs, recency decay 0.2 per epoch, the Winsorized mean, the CV blend, min-max, peaks ≥ 0.5) on the kick events gated as the chip gates them (an event the kick evidence has rejected by the cycle call is left out). They are evaluated at each cycle call, on the chip's own cycles, at the kick events' known lag.

1. **K, the fold's rule on the gated kick events** (the provisional winner, `sfold_kicks`). Its primary row repeats the provisional run on the same 18 reviews, so it confirms rather than tests afresh. The new information is its stability and repeatability rows.
2. **K_freeze: K holding its pattern through a break.**
   - An epoch is skipped when no event lies within it (±1 frame) and the silence around it is a break: the events on either side are at least 2 s apart (S3's freeze, `FREEZE`; the present stands in for the next event during an ongoing silence).
   - Skipped epochs don't count toward the fold's 792 frames, and the reach is at most 30 s (`FREEZE_MAX`). So without a break K_freeze is K.
   - **Target:** τ and H_E. The fold forgets a break longer than 12.7 s (§4.26's A3 finding), so nothing predicts the entry.
   - **Cost:** it predicts through the break, which PL_f charges and PL_u doesn't (§4.26, question 2).
3. **K_hold: K with a switch hold.** A new pattern is taken only once it has come twice in a row at an unchanged period (the same bins, the period within 4%). Patterns are the same when every predicted bin of each has one of the other within ±1 bin.
   - This is Davies & Plumbley's consistency before a switch, and Robertson's "stability of output", applied to the pattern.
   - **Target:** flicker and agreement under shifts.
   - **Cost:** one extra cycle of the old pattern at each real change.
4. **K_snare: the fold's rule on the gated kick events and snare stage D's events together.** The anchors are kicks and snares. Snare D alone was +0.018 (n.s.). **Since 2026-12-14 the train is stage D's events alone** (§9, "The kick events leave the lock signal"), and its lock is checked against those and the gated kicks.
   - **Target:** the snare-only anchors, matched at 0.237 by `sfold_kicks` (§9).
   - **Cost:** more false events.
   - The harness runs the nRF52840's trimmed snare score. The ESP32-S3's full score would differ.

Beside them: the chip's fold (the reference every row pairs against) and the oracle (the fold's rule on the human anchors, the input ceiling, never a candidate).

#### The pre-registered rows (fixed here before the first run; not changed after it, ICH E9 §2.2.2)

**Primary:** per candidate, PL at h = 1 minus the chip's fold's, on both readings (PL_f, PL_u), with Holm over the 4 candidates per reading. A row reads gain or loss only when both readings decide it. This is §4.26's rule, unchanged.

**Secondary:** each per candidate minus the fold's, mean over tracks with a paired bootstrap interval and BH q over every row. They never read gain or loss.
- **§4.26's rows:** PL at h = 2 and 4, T3, T3s, the lock share, τ and H_E.
- **Stability:**
  - `flips`: lock-state changes per minute after warm-up. The same lock rule runs on each predictor's own predictions against the gated kick events, so the fold has a lock state too.
  - `validity` (R7: a confidence is judged by whether it predicts correctness): per track, the mean window F (PL_f's window F, h = 1) where the lock is on for at least half the window, minus where it is less. It needs 3 windows on each side.
  - `flicker`: the share of consecutive cycles at an unchanged period whose predicted pattern changes (beyond ±1 bin).
- **Repeatability.** Each review runs 5 times: shifts of 0, 64, 128 and 192 samples of prepended silence (quarter frames: the sub-frame start), and a second harness loop-jitter seed at shift 0 (run to run). Each run's clock is moved back by its shift.
  - `spread`: the max − min of the predictor's own PL_f at h = 1 (rot-16ths) over the 5 runs.
  - `agree`: each other run's h = 1 predicted times against the unshifted run's, as one-to-one F within ±25 ms (half PL's tolerance; perception forgives more, but a light that moves between runs is a defect). ±10 ms is printed beside it as a diagnostic.
  - `lock_agree`: the share of time (on a 0.1 s grid) where the lock state equals the unshifted run's.
- **Diagnostics, never deciding:** each predictor's own value of every stability and repeatability row; flips with off after 3; the locked share; per track and by condition (below).

**Where each candidate wins (owner, 2026-12-09: viability is the contribution to the whole).** No candidate is dropped because its mean misses a bar. The report prints:
- every candidate's per-track PL_f delta, the tracks it lifts by more than 0.02, and its means over four-on-the-floor tracks, the others, tracks with a boundary, and the steady windows;
- its re-lock (τ, H_E) per boundary.

**Decision rules:**
- **Clears the bar:** the primary row reads gain (both readings, Holm ≤ 0.05).
- **Repeatability and stability guards** (a candidate that clears the bar but fails a guard is reported, not ported):
  - the mean `spread` is no more than the fold's + 0.01;
  - the mean `agree` is at least the fold's − 0.02;
  - the mean `flips` is no more than the fold's + 1 per minute.
- **Selection for the port:** K, unless a variant clears the bar and the guards, is not below K by more than 0.005 on mean PL_f at h = 1, and improves its own target on the mean:
  - K_freeze: τ lower and H_E higher;
  - K_hold: `flicker` lower and `agree` higher;
  - K_snare: PL_f higher.

  If two variants qualify, the one with the larger PL_f gain over K wins.
- **The lock state** is ported with the winner either way: it is the signal's lock. Its `validity` row decides only whether a phase 4 proposal may use it as a gate (positive on most tracks, sign-flip p ≤ 0.05).

#### Test plan (every layer before any real-track number, R9)

| Layer | What | Where |
|---|---|---|
| L0, L1 | **The reference on known answers.** K's fold of a steady kick is its bin; fewer than 2 epochs give nothing; it equals `memory_loss_study.fold_pattern` where both compute positions identically; it never reads the start. K_freeze predicts through a 15 s silence where K can't, reaches at most 30 s, changes nothing without a break (also at a bar-long cycle), and needs 2 s (inclusive). K_hold waits for a second sighting, and follows a period change at once. The lock goes on after 3 hits and off after 8 misses; events a frame early are checked with the cycle they hit. Flips, agreement and lock agreement on hand cases | `test_pattern_signal.py` |
| L1 | **The study's mirror against the reference** on random fixtures: the folds (masks equal except at exact ties of the reference's pattern), K_freeze, the hold, flicker, the lock series at off 8 and 3, flips, agreements and validity | `test_pattern_signal.py` |
| Mutants | K_freeze skipping every empty epoch (breaks the no-break identity); a hold that never switches, or switches at once; no dead band (off after 1); a check window without the tolerance shift. Each must fail a test | `test_pattern_signal.py` |
| L2 | **Through the harness on the synthetic scenarios, with the real-output parity on each:**<br>A1: K locks (at least 90% of the time after 10 s), at most 1 flip per minute, and K_freeze and K_hold equal K.<br>A3: K predicts nothing at the entry and K_freeze predicts it; the lock is off in the break and back within 4 s.<br>A9: no candidate ever locks.<br>A10 (20% of kicks dropped): K holds its lock for at least 90% of the time.<br>A1 shifted by 64 samples: agreement and lock agreement at least 0.9 | `test_pattern_signal_harness.py` |
| L3 (the port) | The chip's field against the mirror replaying the signals trace (`rhythm_signals_ref.py`): the masks, the lock state and the history identical; the scratch arithmetic in single precision as the chip does it | `test_rhythm_signals_parity.py` |
| L4 (the port) | Every pre-existing harness output byte-identical with the signal compiled in | as phase 3 |
| L5 | `tracker-study.yml -f study=pattern_signal`, the rows above | CI |
| L6 (the port) | The stream field present and in range on both chips; `rsBytes`, the stage's own time; `frames_late` 0; `Hardware test (PR)` | the box |

A failed L2 expectation is a finding to trace, not a number to tune.

#### Where each built feature could feed the signal (owner's scope, 2026-12-09)

What each feature already on the chip or built offline could contribute to the lock signal, and the weakness it could cover. Agent B's contribution study (§4.28) measures them per window, with the restored cycle choice and pattern table.

| Feature | Feeds | Weakness it could cover |
|---|---|---|
| S1 lock (§4.5) | period in force; a lock-change reset of the history | period flips that rebuild the fold's epochs at a new period: a reset there is honest, a flip back costs a re-lock |
| S2 agree (§4.6) | confidence (a failure flag: low agreement predicts failure, Holzapfel) | a lock held at a wrong period whose own predictions still match (the self-check can't see a consistent error) |
| S3 section memory (§4.7) | predicted hits (an alternative to K, on the same events); `repPred` as confidence | its freeze is K_freeze's source; as a predictor it ties `sfold` on equal input (§9) |
| S5 synchrony (§4.8, not ported) | confidence of the cycle position | phase jitter against the events; not on the chip |
| Fold peakiness (§4.10) | confidence | a flat fold (no clear pattern) that still yields a peak after min-max |
| Kick events (§4.4) | the predicted hits' input (K's train) and the lock's evidence | this is the input; its precision bounds everything (§9) |
| Kick gate (§4.25) | removes the bass-note events from K's train and from the lock's evidence | false events that don't repeat break the lock (#399) |
| Gated slot weights (§4.25) | a per-bin weight on K's train | bins confirmed by percussive evidence could outweigh bass notes |
| Snare D (snare research §9) | predicted hits (K_snare) | the snare-only anchors K misses |
| The hi-hat grid H2 (§4.16) | period and cycle position (tatum as a period vote) | a period off the 16th grid; T1, not T3, moved |
| Phase filter PIPPET (§4.17) | cycle position (a smoother phase) | phase jitter that moves predicted hits between runs (the repeatability rows) |
| Pumping score (§4.19) | confidence of each kick event (the duck after it) | bass notes on moving-bass tracks, where it failed (§9) |
| Trust Q (§4.11) | confidence | Q predicts T3 failures; it could gate the lock's use, not its state |
| 4g, the fractional-period fold (§7) | predicted hits' placement (already the fold's rule) | integer-period rounding of the bins; K places bins at P / nb |

#### Port (reported only, R1): built 2026-12-09 (#443), one implementation in C++

The owner, 2026-12-09: "why are we maintaining 2 implementations? that just seems wasteful and prone to drift." The signal and all four variants are in firmware C++ only (`blinky-things/audio/PatternLockSignal.h`). The Python candidate code that drove the first measurement (`pattern_signal_ref.py`, and the folds and lock in `pattern_signal_study.py`) is marked for retirement and is not extended.

- **The field:** `PatternLockSignal`, held by `RhythmSignals`.
  - Fed at `onFrame`: gated kick events and snare D events, pushed into bit rings.
  - Fed at `onCycle`: the fold of the ring into AudioTracker's idle scratch, then the lock's matching.
- **Variants are a runtime switch:**
  - serial `plvariant`: 0 K, 1 K_freeze, 2 K_hold, 3 K_snare. It is runtime only: never saved, and `restore_runtime_settings` puts it back to K;
  - harness `--pl-variant=K|K_freeze|K_hold|K_snare`;
  - `--pl-lock-off=N` sets the off count for the sensitivity row.
  - The chips run K.
- **The lock's matching, changed from the rule above:**
  - The rule above checked each cycle against the events in [start − 50 ms, next start − 50 ms). A correct prediction in a cycle's last 50 ms then had its event in the next window, and counted as two misses. The C++ unit tests found it (`testKicksNearTheCycleBoundaryCount`).
  - The fix: predictions and events are matched one-to-one at ±50 ms as one stream.
  - A run of items closer than 50 ms is settled (closest pairs first, then augmenting paths) once nothing later can join it.
  - A run still open at a report waits for the next report.
- **Debug stream**, in "m":
  - `plk`: the lock, 0 or 1;
  - `plc`: `[hits, n]` over the last n ≤ 16 outcomes;
  - `pln`: frames to the next predicted hit, or null;
  - `plm`: the cycle's predicted hits.
  - `sf`: the frame `pln` counts from (the chip's frame clock, on every line).
  - `plr`, the cycle record (2026-12-10; on the first line after each cycle report): `[cycle, variant, frame, backQ, pQ, lock, len, "mask", foldLen, "fold", foldLock]`. The start and period are Q16 frames, and each mask is ceil(len / 8) bytes of hex, bit k of byte i being bin 8i + k. It carries the signal's whole mask and the chip's fold's predicted bins (the peak rule on the pattern the tracker holds at the report, as §9's fold row reads it), and both locks: the same lock rule runs on the fold's predictions, against the same gated kick events. From it a scorer places both predictors on the chip's frame clock, at every horizon, and reads the fold's flips (§9, "The pattern lock signal on the box's chips"). The host harness's `--pl-record` writes the same text (`PatternLockSignal::formatRecord`). Cost: about 170 B of state (the fold's mask and its check), the fold's peaks and its check once per cycle, and about 200 characters a cycle on the stream.
- **json info:** `plBytes` and `plVariant`, and a `rsStageUs` PATTERN_LOCK stage (index 7).
- **Harness:**
  - the rows CSV gains `pl_lock,pl_hits,pl_n,pl_next,pl_nmask`, appended;
  - `--pl-dump=PATH` writes one line per cycle, `frame,back,period,len,lock,hits,n,run_splits|bins`, and checks invariants (exit 1 on a violation).
- **Tests:**
  - `tests/unit/test_pattern_lock_signal.cpp`: known answers at -O1 and -Ofast under UBSan, plus 9 must-fail `PL_MUTANT` builds;
  - `test_pattern_lock_signal_harness.py`: L2 on the C++'s own outputs (A1, A3, A9, A10);
  - L4: the switches change only the `pl_*` outputs, and the existing outputs are byte-identical (`test_rhythm_signals_parity`);
  - L6: blinky_time#609 adds the four fields to the box's hardware check.
- **Nothing reads it:** no generator, the bias, the phase or the period. Phase 4 (§7) would be the step that makes the LEDs read it.

### 4.28 The feature contribution study: what each predictor adds to the whole (owner, 2026-12-09; built 2026-12-09)

**Why.** Owner, 2026-12-09: "once all aspects are complete we will compare the strengths of each feature to find a wholistic combination that make up for each weakness. we also need to re-review the recently removed feature to see if it succeeds in any place where the current architecture is weak. a features viability is not necessarily in its absolute score, but in the way it contributes to the whole." This study is the combination stage's tool. It measures where each predictor locks in better or worse than the fold, and how far a combination could go. It makes no combination decision, and no feature is dropped on its mean (§6's revised bar).

**Host-harness screening, not a verdict (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that").** Every table this study produces comes from the host harness. The combination stage uses them to choose candidates, and the chosen combination is then confirmed on the box's chips. The scoring half (`score_masks`) is separate from the source: it takes each feature's (start, period, mask) per cycle on the recording's clock plus a lag. Chip-recorded stream fields from box runs (the chip's own cycles and masks, with the run's seek offset in the lag) can therefore be scored by the same PL, as a second data source, once the box records them.

**What it scores.** Each predictor gives one (start, period, bin mask) per cycle call. The pattern lock (§4.26) scores it at h = 1 with the rot-16ths chance level, and the study keeps the per-window counts (M, U_a, U_p, and the same for the null: 20 draws until 2026-12-22, now one row of exact expected counts). Every statistic below is computed from those counts, micro, as PL itself. The predictors (`tests/tracker/contribution_study.py`, `FEATURES`):

| Group | Features |
|---|---|
| Today | `fold`: the chip's fold (4g fractional) |
| Evidence | `sfold_kicks` (the kick gate on), `sfold_kicks_ng` (gate off), `sfold_onsets` (full-band candidates), `sfold_snareD`, `sfold_pump` (the events the pumping score keeps, causally) |
| Memory | `1x` (the chip's S3), `1x_ng` (gate off), `1x_slot` (the gated slot-confirmation weights), `1x_pump` (the pumping score's causal stream) |
| Timing | `fold_pf` (the fold at the PIPPET shadow's cycles), `fold_H2` and `1x_H2` (the hi-hat grid's H2 what-if run), `fold_int` (integer fold, `--plp-fold-integer=1`) |
| Period (item 8, §4.5) | `fold_S1`, `fold_S1_exact`, `fold_vote`: the fold in item 8's what-if runs (the harness's `--family`/`--family-filter`, #439), at each run's own cycles. The family series come from the base run's trace and, for `fold_vote`, from the harness's `--vote-dump`: S2's vote as `RhythmSignals::kickHighVote` computes it (since 2026-12-10; until then `period_whatif` replayed it through the Python mirror) |
| Lock signal (§4.27) | `K` (the fold's rule on the gated kick events known at each call), `K_freeze`, `K_hold`, `K_snare`: the chip's C++ (`PatternLockSignal.h`, #443) through the harness's `--pl-variant` and `--pl-dump`; `K` is the base run's own dump. No Python copy of the rule |
| Restored | `cc_chosen` (the cycle choice, §4.24), `ps_table` and `ps_chosen` (the pattern-sequence table, §4.18): removed from the chip in #402. They are restored from their own C++ (e58f70e^, with #362's fixes) in a harness-only build of today's firmware (`tests/tracker/restored_402.patch`, built by `build_restored_harness.sh`), so they read today's cycles, #431 included. Its `--restored-dump` gives their masks. Nothing is re-implemented in Python (owner, 2026-12-09: one implementation of chip logic, the C++) |
| Snare memory (§7 Next item 5, 2026-12-10) | `1x_snareD`, `ps_table_snareD`, `cc_snareD`: S3's 1x, the restored table and the restored cycle choice learning snare stage D's events instead of the kick events. References, scored but not pooled: `1x_high`, `ps_table_high`, `cc_high` (the same on the high-band events), and the unions `1x+cc_snareD`, `1x+1x_snareD`, `K+cc_snareD`. All from the restored build's C++ (below, "The snare memory by PL") |
| Ceiling | `oracle`: the fold's rules on the human anchors. It is never part of a combination |

A new variant is one decorated function, `@feature(name, lag, group, doc)`, returning its masks on the harness clock from a `Ctx` (the run, its dumps, cached derived streams, `ctx.variant(key, args)` for an extra harness run). §4.27's candidates are wired in this way (above). Item 8's period variants, 4b's seeded 1× and the trust refit's Q (as per-window condition columns, not as features) are added when they land.

**Per-window conditions** (shift 0): period right or wrong (T1 ≥ 0.5); phase stable (T2 > 0.2); S1 lock (S1 reports locked at at least half the window's cycle calls, from the signals trace; `lock_period` stays above 0 from the first lock on, so it cannot split windows); kick events clean or bass-heavy (the share matched one to one to a human kick at ±50 ms, at least 0.5 or below it); density (anchors per beat: < 1, 1–2, ≥ 2); re-lock (the window's centre 0–8 s or 8–30 s after a label break's entry, steady, or drumless); four-on-the-floor; style and track. **The trust Q (§4.11) as condition columns,** low or high at 0.5: `Q_compiled`, the chip's own trust Q from its signals trace (the compiled maps as the firmware runs them), averaged over the window's calls; `Q_min` and `Q_min_pl`, `trust_study`'s leave-one-track-out refits on T3 and on the fold's PL (#438; candidates, not on the chip).

**Statistics.**
- **Win map.** Each feature minus the fold, on the windows of a condition level that both score. Per track (at least 8 such windows), then the mean over tracks. The 95% interval comes from a moving-block bootstrap of windows within each track: 8-window blocks, 1000 draws. Also per track over all windows. The interval holds the 18 tracks fixed, so it is narrower than the verdict's interval over tracks.
- **Error correlation.** The Pearson correlation of per-window PL_f on the windows every feature scores, averaged over tracks by Fisher's z.
- **Ceilings.** The hindsight oracle takes the best feature per window. The causal rule takes the feature with the best micro PL over the windows that ended by this window's start, within 8, 16 or 32 s, or since the start; with no past it uses the fold. The causal rule reads past labels, so it is a first stand-in for a label-free choice.
- **Marginal contribution.** The ceiling with every candidate minus the ceiling without one: hindsight, and causal at 16 s. The hindsight marginal is taken on the oracle's own objective, the mean per-window PL, so it is never negative. The micro PL of the oracle's choice is also reported; it is not monotone, because ties go to the first-listed feature and the per-window choice pools counts it did not maximise.
- **The label-free lock signal.** For the four lock-signal rows, the chip's own lock flag per cycle call (`--pl-dump`): the share of calls locked and the flips per minute. The chip runs its lock rule on its own variants only, so other features have no label-free lock; the label-based stability row covers every feature. Every feature also gets its flicker: the share of consecutive cycles at an unchanged period (same bins, periods within 4%) whose predicted mask changes.
- **Stability.** Lock flips per minute: an anchor is locked when it is in a run of 3 matched anchors with no stray, as the lock share counts. Also the mean unlocked stretch, τ at the label breaks, and the lock share. **Repeatability:** the spread (max − min) of each track's PL_f over audio shifts of 0, ±1/4 and ±1/2 frame (whole samples prepended or dropped; every lag moves by the shift).

**Tests (§3).**
- **L0** (`test_contribution_study.py`):
  - The study's micro PL, per-window PL and paired PL equal `confidence_study`'s `lock_micro`, `PL_f`/`PL_u` and `pair_micro` on scorer output.
  - The bootstrap's draw matrix equals the single-draw reading.
  - The oracle, the combination, the marginals, the correlation and the conditions have known answers. The hindsight marginal is never negative where the micro one is.
  - `lock_state` counts what `lock_share` counts.
  - The shift's direction and size are checked.
  - The plug-in contract has a test.
  - Must-fail mutants: a causal rule that reads windows still running, and the hindsight oracle passed off as causal, both fail the causality test (choices must not change when every window not yet ended is replaced). A window-by-window bootstrap fails the block test.
- **L0, the restored dump:** its reader and `pre402_compare` have known answers, and the comparison catches a must-fail mutant (each call checked against the next call's fields).
- **L2** (`test_contribution_harness.py`, synthetic audio):
  - The study's fold, 1×, sfold and oracle masks equal `pattern_lock_study.chip_masks`.
  - Every feature predicts at every cycle call of the run it reads.
  - The restored build gives today's harness's every other output byte for byte (rows, frame dump, traces, S3, snare and phase dumps), with a dump line per cycle call, and its structures predict.
  - Half a frame of shift delays the kick events by about half a frame.
  - One track runs end to end.
- **Parity with the pre-#402 firmware** (in the study run): the workflow builds the harness at e58f70e^. Its signals trace carried the two structures' 7 fields, and they must equal the restored build's, call for call, while both runs give the two structures the same inputs: the call (frame, back, period), S1's lock period, lock and switches, S3's repPred, the kick-event total and the kick evidence's 8 fields. Outputs the structures never read (the trust Q, S2's agreement, repN on skipped cycles; #421 changed them) are not compared. The fixes since #402 (#421, #431) change some cycles, and the comparison stops at the first call whose inputs differ; the number compared and the input that parted the runs are reported. The checks run on A1–A13 and the 18 reviews, and the late mutant must be caught. On every run and every shift, the restored build must also equal today's harness in every other output. The study refuses to report if any of these fails.

**The snare memory by PL, and the group marginals (pre-registered 2026-12-10, before any number of these rows).**

*Why.* Stage D's memory forms missed T3s's bar (§7 item 6: chosen T3s 0.299 against the high-band events' 0.231, the mean up but 6 tracks down by more than 0.02). §7 Next item 5 re-judges them by PL. §4.28's first run showed that leave-one-out marginals hide near-duplicates (the fold's marginal is 0 because `fold_H2` and `fold_S1` cover it), so item 8's first step removes whole families.

*How the memory forms are run (one implementation, the C++).* The restored build runs with three host-only switches in `RhythmSignals.h` (`BLINKY_HOST_HARNESS`; the chip's image has none of them):
- `--s3-events=snare|high`: S3 learns snare D's events (each at its candidate frame, pushed when decided) or the high-band picker's events instead of the kick events. The restored cycle choice and table ride on S3's hits, so they follow. The kick gate is off in these runs, since its evidence is the kick events'.
- `--s3-couple-from`: S3 feeds the rest of the tracker in two places only, S1's re-open (its repPred collapse) and the snare normaliser's restart (its silence reset). The reference run records both (`--s3-couple-dump`) and the memory run replays them. So S1, the cycles, the kick events and the snare events are the reference run's, and only the memory's events differ. The study checks this on every run: the frame dump, ACF trace, pattern dump, snare, phase and pattern-lock dumps byte for byte, every signals-trace input, S1's outputs, the event totals and the kick evidence. A mismatch stops the study.
- Snare D's events sit at the candidate lag (16.7 ms). The high-band events and the unions use the kick events' lag, following `K_snare`'s precedent (§4.27), so the snare half of a union is placed 5 ms late.

*Primary rows* (§4.26's rules: PL at h = 1, rot-16ths, micro; B minus A per track on the windows both count; Holm over the two rows within each reading; a row reads gain or loss only when PL_f and PL_u both decide it):
- **P1, the old bar by PL:** `cc_snareD − cc_high`. This is the cycle choice, the old "chosen" form, on snare D against the high-band events.
- **P2, beside the kick memory:** `(1x ∪ cc_snareD) − 1x`. S3's kick 1x united with the snare cycle choice, against the kick 1x alone. This is the question the memory exists for: does a snare memory add predicted hits that the kick memory misses?

*The bar.* A primary row passes when it reads gain. The old "no track down by more than 0.02" rule is retired (§6, owner 2026-12-07: the mean gain decides). The tracks that fall are listed as a later investigation, and the mean over the tracks that aren't four-on-the-floor is reported beside each row.

*Secondary rows* (BH within each reading; direction and q, never gain or loss):
- S1: `1x_snareD − 1x_high`.
- S2: `ps_table_snareD − ps_table_high`.
- S3: `(1x ∪ 1x_snareD) − 1x`.
- S4: `(K ∪ cc_snareD) − K_snare`, the memory form against the chip's existing way of adding snare events to the lock signal.
- S5–S7: each snare form minus the fold.
- Descriptive, no test: τ at the label breaks, the lock share, lock flips a minute and the spread over shifts for each snare form (§4.28's stability table).

*Group marginals* (descriptive, for the combination stage; item 8). The pool's features fall into seven families, each feature in exactly one:
- fold: `fold`, `fold_pf`, `fold_H2`, `fold_int`;
- period: `fold_S1`, `fold_S1_exact`, `fold_vote`;
- S3 kick memory: `1x`, `1x_ng`, `1x_slot`, `1x_pump`, `1x_H2`;
- kick events and K: `sfold_kicks`, `sfold_kicks_ng`, `sfold_pump`, `K`, `K_freeze`, `K_hold`;
- snare: `sfold_snareD`, `K_snare`, `1x_snareD`, `ps_table_snareD`, `cc_snareD`;
- onsets: `sfold_onsets`;
- restored: `cc_chosen`, `ps_table`, `ps_chosen`.

Per track, on one fixed window mask (the windows every pool feature counts), the study reports:
- **Removed:** the ceiling with every family minus the ceiling without the family. Hindsight on the oracle's own objective (never negative), its micro PL, and causal at 16 s. Without the fold family, the causal rule falls back to the first remaining feature.
- **Alone:** the family's own three ceilings.
- **Complementarity:** for each pair of families, the hindsight ceiling of the two together less the better of the two alone. This is never negative, and it is high where two families fail in different windows.

*Literature.* Grouped importance follows Gregorutti, Michel & Saint-Pierre (2015, *Computational Statistics & Data Analysis* 90: 15–35). With strongly correlated predictors, single-variable importance understates each one, and the importance of the whole group measures their joint contribution. **Where we deviate:** they permute a group's variables inside a random forest. Here the group is removed from the chooser's pool and the choice is made again, on PL. This is a leave-group-out ablation. The chooser is the hindsight or causal rule above, not a fitted model, so nothing is refitted.

*Deviations from the old snare memory study* (`snare_memory_study.py`), stated in advance:
- h = 1 only, PL in place of T3s, so there are no h = 2, 4 rows.
- The C++ at the chip's own cycle calls replaces the Python mirror's replay. An event decided after S3 scores its cycle is lost, as on the chip; the mirror let a cycle wait for the decision latency.
- The snare weights are the chip's in-sample `SnareWeights.h`, as for `sfold_snareD` and `K_snare`, not the held-out refits. This flatters every snare form equally, the references excepted.
- No threshold choice by held-out T3s: stage D's events are the chip's.

*Tests before any number (§3):*
- **C++ units:** `tests/unit/test_s3_source.cpp`, built with `-DBLINKY_HOST_HARNESS` at -O1 and -Ofast. Four known answers (S3 on the high band learns half a cycle in; the replayed re-open decides S1's switch; the replayed restart owns the snare restarts; under `snare` the high-band events stay out of the high ring), with four must-fail mutants (`RS_HOST_MUTANT` 1–4), in `pr-validation.yml` and the study's test gate. `test_rhythm_signals.cpp`: S2's vote and its gate as `--vote-dump` reads them.
- **L2** (`test_s3_source_harness.py`):
  - The new dumps move nothing.
  - The kick replay is the reference run byte for byte.
  - Snare and high runs move only S3's outputs, S2's agreement and the trust Q.
  - The snare cycle choice predicts A4's, A5's and A14's snares, not their kick-only positions.
  - The restored build's S3 is the plain build's in every mode.
  - A moved, cut-short or over-long couple file, and `--s3-events` without `--no-kick-gate=1`, exit non-zero.
  - One vote line per decision, near the beat on A1.
- **L0** (`test_contribution_study.py`): the unions on the common grid; the family partition; the group removal against a duplicate pair, with a must-fail mutant (removing only one member, the leave-one-out row, reads 0 where the family brings 1/2); one window mask for every set; and the primary family Holm over both rows. 6 of 6 tracks up reads within noise (raw p 0.031, Holm 0.0625), 8 of 8 reads gain, and a reading PL_u doesn't decide reads "decided by drumless stretches".
- **L0, period_whatif:** the vote reader, its refusals and a mutant without the gate.

**Run.** `tracker-study.yml`, study `contribution`, on corpus main. The results are in §9.

### 4.29 The combination: an evidence vote for the predicted hits (§7 Next item 8; designed and pre-registered 2026-12-12, before any number of its rows; **not adopted the same day**)

**Result: neither candidate passed the host screen, so the stage's answer is `K_snare` alone** (§9, "The evidence vote"). The code isn't merged: it is #474's last commit, `368130dd`. What follows is the design as it was registered.

**What §4.28 left open.** `K_snare` is the best fixed predictor (+0.080 over the fold). A hard choice of one predictor per window has little room: even reading past labels, the causal rule gains +0.014 over `K_snare`. The hindsight ceiling is another +0.087 above that, because the predictors miss at different times. So the combination blends the evidence for each coming cycle instead of choosing one predictor.

**What the literature says.**
- **A blend can be weighted online, without labels, with a bound on its regret.** Fixed share (Herbster & Warmuth 1998 [U]; Cesa-Bianchi, Gaillard, Lugosi & Stoltz, NIPS 2012, arXiv 1202.3323 [V]): v_s ∝ w_s·exp(−η·ℓ_s), then w_s = α/d + (1 − α)·v_s. The share α keeps every source alive, so the blend follows a source that becomes good later. Their setting covers convex losses by using the loss's gradient as each source's loss (their §2).
- **Why the gradient and not each source's own score:** a snare-only source misses every kick, so its own score is poor, yet it adds exactly the hits the others lack. The gradient credits what a source adds to the blend.
- **Equal weights are a serious rival.** In forecasting, simple averages often beat estimated weights, because estimating the weights adds error (Smith & Wallis 2009 [U], "the forecast combination puzzle"). So the equal vote is a candidate, not only a control.
- **Beat tracking combines by agreement:** Zapata, Davies & Gómez 2014 [V] take the committee member that agrees most with the others. No published label-free weighting of drum-pattern evidence was found (one search, 2026-12-12).

**The sources** (d = 4). Each gives its own predicted hits for the coming cycle, by the rule the signal already has (the fold's rule, the peaks, one prediction per match window):
1. the gated kick events (`K`);
2. snare stage D's events;
3. the un-biased picker's onset candidates, full band;
4. the chip's bass-flux fold.

**The vote.** At time t of the cycle, k_s(t) = max(0, 1 − distance to source s's nearest predicted hit / 50 ms), on the cycle's circle. 50 ms is the match tolerance, so hits that would match the same drum support each other.
- V(t) = Σ w_s·k_s(t) over the sources that predict anything this cycle, their weights rescaled to sum to 1.
- The predicted hits are V's peaks by the signal's own rule: min-max, local maxima ≥ 0.5, one per match window. A hit only the onsets predict (a hat, say) is left out wherever stronger agreement exists in the cycle.
- **Nothing is predicted when neither the kicks nor the snares predict** (added 2026-12-12 from the synthetic tests, before any real-track number). On hats alone (A8) the onset source was the only one awake, so the vote predicted the hats. The onsets and the fold may back a hit but never make one (R2).

**The two candidates** (`PatternLockSignal.h`, `plvariant` 4 and 5; reported only, the chips keep K):
- **`V_eq`**: w_s = ¼, always.
- **`V_share`**: the weights by fixed share. At each cycle report the cycle that ended is checked:
  - **The target, label-free:** the gated kick events and snare D's events together, one per 50 ms. These are the chip's best estimate of the anchors. Checking against the kicks alone, as the lock does, would favour the kick source.
  - **The loss:** the squared error of V at each site, (V − y)². The sites are the events (y = 1) and each predicted hit with no event within 50 ms (y = 0, one per 50 ms). Its gradient for source s is g_s = mean over the sites of (V − y)·k_s, in [−1, 1]. The loss is ℓ_s = (1 + g_s)/2.
  - **A source that predicted nothing** takes the blend's loss (a sleeping expert), so its standing doesn't change.
  - **Only the predicted cycle counts** (the same day, same tests). When the tracker reports no cycle for minutes (A12), what follows the predicted cycle is neither right nor wrong. Counting the whole gap drove every weight to 0. A cycle whose events have already left the 17 s rings isn't checked at all.
  - **A break** (no event in the last 2 s) changes nothing, the freeze rule K_freeze and S3 have.
  - **The constants come from the bound, not from the reviews.** One round is one second, so a cycle of T seconds counts T times. For a best source that changes every S rounds, the bound is smallest at α = 1/S and η = √(8·(ln d / S + h(1/S))). S = 16 s, the project's one-phrase constant (§4.24's τ), gives α = 1/16 a second and η = 1.60.

**Rows** (PL at h = 1, rot-16ths, micro; per track on the windows both count; §4.26's rules).
- **Primary:** P1 `V_eq − K_snare`, P2 `V_share − K_snare`. Holm over the two within each reading. The reference is the best fixed predictor, because a combination that only beats the fold adds nothing.
- **Screen rule (host, decides only whether the box is used):** a candidate goes to the box if its mean PL_f and PL_u are both above `K_snare`'s. If neither is, the stage's answer is `K_snare` alone, and that is recorded.
- **Deciding test (both chips, two runs, 18 reviews):** one job per variant set on one build. **Adopt a candidate as the signal's rule** when its PL_f and PL_u minus `K_snare`'s, averaged over the two chips per track, both have a Holm-adjusted p ≤ 0.05, and on neither chip is the mean below −0.01. If both candidates pass, `V_eq` stays unless `V_share` is above it by more than 0.005: the simpler rule wins a tie.
- **Guards** (§4.27's, against `K_snare`): the PL_f spread between runs at most +0.01, and the lock's flips at most +1 a minute.
- **Secondary, no decision:** each against the fold; the win map's conditions; the weights' means per track; V_share minus V_eq (what the adaptation adds).
- The tracks are the ones the predictors were studied on, and the host harness is a screen (owner, 2026-12-09). No constant above is changed after the first number.

**Loops (§5.4):** open. The target is un-biased events, which depend on neither the weights nor the prediction. Nothing reads the vote.

**Cost (derived; L6 measures):** state about 0.29 KB (the onsets' ring 136 B, the four masks 132 B, the weights 16 B), so `rsBytes` 3156 → about 3440 of 4096. Time: three folds a cycle instead of one, at the cycle report only.

**Tests before any number (§3):**
- **C++ units:** known answers for the sources, the kernel, the vote, the sites, one hand-computed weight step, the break rule and the sleeping source; K, K_freeze, K_hold and K_snare unchanged; must-fail mutants.
- **L2 through the harness:** A1 (steady kick), A9 (noise: never locks), and a kick and snare pattern where the vote must predict both. The existing variants' outputs stay byte for byte.
- **L6:** the pattern-lock stage's time and `frames_late` on both chips.

## 5. How the systems interact

### 5.1 Target graph

```
   mic ──► spectral ──► SuperFlux ODF ──► picker ──► onsets ──► LEDs (pulse, hits)
                │                           ▲
                │                           │ (4d) bias = f(Q, p_b)          ✗ onsets never feed back (R3)
                │                           │
                ├─► bass flux ──► kick events (un-biased, §4.4)
                │        │              │
                │        │              ├──► S2 agreement (kick-period vote) ──► S1 (stably-wrong re-open)
                │        │              ├──► S3 section memory ──► repPred, repN, p_b
                │        │              │          ▲     └──► S4 novelty ──► partial reset (S3), re-open (S1)
                │        │              │  seed n₀ │
                │        │              └──► S5 phase synchrony ◄── predicted kick positions (fold + phase)
                │        ▼                          │                    └──► sync, dPhaseMs
                ├─► 3 ACF sources ──► general estimate g ──► S1 supervisor ──► lock L
                │                         └──► S2 (source votes)                │
                │                                                               ▼
                │                                                   phase, fold, pattern (+ peakiness)
                │                                                   slot cache (section memory between sections)
                │                                                   templates (long-term prior)
                ▼
   Q = trust(votes that earned it)  ──► (4a) LED beat-effect gate
                                     └─► (4d) bias scale / gate
```

### 5.2 The interaction matrix

What flows from each row to each column. "today" = exists now; "rep" = reported side by side, no influence (phase 3); "4x" = influence in that owner-approved step; "✗" = forbidden.

| from ↓ / to → | Picker / bias | Supervisor (period) | Phase | Pattern fold | Section memory (S3) | Slot cache | Trust Q | LED gates |
|---|---|---|---|---|---|---|---|---|
| **Picked onsets** | — | ✗ (R3) | ✗ | ✗ | ✗ | ✗ | ✗ | today (pulse, hits) |
| **Kick events (§4.4)** | ✗ (no new path) | rep: kick-period vote (S2) | rep: S5; the phase filter's observations (§4.17) | — | rep: counts | — | rep | — |
| **ACF general estimate** | — | rep (S1 input); today it *is* the period | today | today | — | — | rep (S2 votes) | — |
| **Supervisor lock** | — | — | 4c (replaces the raw decision) | 4c | rep: bins follow `L`; remap/reset on switch | 4b: reset on switch (fixes the decrease bug) | rep (`lockSupport`) | — |
| **Pattern fold** | today (bias reads it) | — | today (accent); rep: the phase filter's template (§4.17) | — | — | today | rep (peakiness, reliability) | today (`plpPulse`) |
| **S5 synchrony** | — | — | 4f: phase correction weighting (if earned) | — | — | — | rep (`sync`) | — |
| **S3 repetition** | 4d: shape by `p_b` | rep: re-open on collapse (L1) | — | — | — | — | rep (`repPred`, `repN`) | — |
| **S4 novelty** | — | rep: re-open | — | — | rep: partial reset | 4b: consult | rep | — |
| **Slot cache** | — | — | — | today: recall blends pattern | 4b: seed `n₀ = 2` | — | **✗ (no confidence from stored evidence)** | — |
| **Templates** | — | — | — | today (seed) | 4b: weakest prior | today | ✗ | — |
| **Trust Q** | 4d: bias scale / gate | — | — | — | — | 4b: save gate | — | 4a: replaces `rhythmStrength` |
| **Verifier score** | ✗ until the owner approves | — | — | — | — | — | rep | — |
| **`repS` (offline)** | ✗ never a tuning target (R7) | — | — | — | ✗ | — | ✗ | — |
| **Tatum, the hat grid (§4.16)** | ✗ (no new path) | rep: `tatumOk` mark and the tatum vote (`agree_t`); 4x: candidates filtered by the tatum, if L5 earns it | — | — | — | — | rep | — |
| **Phase filter (§4.17)** | — | — | rep: shadow phase `pfPhase`; 4f: replaces today's correction, if it wins L7 | — | — | — | rep (`pfVar`) | — |
| **Multi-bar memory (§4.18)** | 4d: via `p_b`, as S3 | — | — | — | rep: 2× hypothesis beside 1× | — | rep (`rp2`) | — |
| **Pumping score (§4.19)** | ✗ (no new path) | — | — | — | 4x: weight S3's evidence by `duck` | — | rep | — |
| **Phrase position, breakdown/drop (§4.21)** | — | — | — | — | 4x: no reset on a fill in a phrase's last bar | 4b: recall at a drop | rep | — |
| **Multi-cue bar vote (§4.21)** | — | — | rep: bar-phase vote; 4x: an observation in the phase filter | — | — | — | rep | — |
| **Swing offset (§4.22)** | — | — | — | 4x: slot offsets | 4x: slot offsets | — | — | — |
| **Section markers and seeds (offline, §4.20)** | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ (markers are L5 truth only; seeds are never truth) |

### 5.3 The pattern model as three memories (IDyOM's structure)

| Memory | Horizon | Ours | Role |
|---|---|---|---|
| Short-term | This section (builds up; resets on events) | S3 counts | What this section's cycles did |
| Between sections | Minutes, until reset | Slot cache | Patterns heard earlier in this set: recall after a breakdown longer than the freeze |
| Long-term | Fixed | 8 templates | Genre prior, weakest |

- **Combination (phase 4d only):** weight each memory's per-bin prediction by its certainty, `w = H^(−b)` (IDyOM's rule; b was 2–16 there, so it is measured here).
- Stored memories contribute **predictions, never confidence**.

#### §5.3 as designed (2026-12-24; pre-registered before any number)

**The rule's source.** IDyOM's own code (github.com/mtpearce/idyom): `mvs/prediction-sets.lisp` takes each model's relative entropy H/H_max (1.0 when H_max is 0), weights it `w = H_rel^(−bias)` (`safe-expt` caps the overflow), drops empty prediction sets, and combines geometrically, `p(e) ∝ Π_m p_m(e)^(w_m/Σw)`, renormalised; `mvs/params.lisp` defaults to `*ltm-stm-combination*` geometric with `*ltm-stm-bias*` 7 (`*viewpoint-bias*` 2). Pearce, Conklin & Wiggins (CMMR 2004, LNCS 3310, 2005) found the weighted geometric mean better than the arithmetic one.

**Built as `K_mem`** (`PatternLockSignal::K_MEM`, `plvariant` 6, `--pl-variant=K_mem`; reported only, the chips keep K_gate). At each cycle report, for the cycle in force (nb = (int)P bins, bin j at `offsetQ(j, pQ, nb)`), each memory present gives a per-bin hit probability p_m(j) in (0, 1):
1. **F, the lock's own fold** (very short term: the last E ≤ 12 epochs), on the train K_gate reads at this report (stage D's events, or K_soft's candidates by their p while the gate reads K_soft; K_soft's train is read at the cycle's own period here, not the bar, so every memory is on one grid). Per bin the epochs' evidence as counts, S3's estimator: h_r(j) = the largest over the train's values near the bin (an event is 1, a candidate its p) of value × max(0, 1 − |d|/2), d the frame's distance from the bin's position in epoch r: an event on the bin counts 1, a frame off 0.5, two frames off 0. Unweighted (no recency weights, no Winsorizing); p_F(j) = (Σ_r h_r(j) + 0.5) / (E + 1). Absent when E < 2. **Revised 2026-12-24, before any number:** the count was first a box (any value within ±1 frame counting 1). An exactly repeated hit then made a 2–3 bin plateau and the peak rule took its last bin, a frame late; the triangle keeps a tolerance for jitter with one peak at the event's own frame.
2. **S3, section memory** (kick events): S3's own p at the S3 bin that holds bin j's phase, read after S3 learned the cycle that ended (RhythmSignals scores S3 before the lock's report). The S3 bin is the one S3 would learn an event at that position into (`lround(j·nb_S3/nb)`, the last half-bin wrapping to bin 0, as `scoreCycle` places events; S3's bins are P/nb_S3 ≤ 2 frames wide, not exactly `BIN_FRAMES`). Present only while S3 is active, holds counts, and its cycle is within the 4% family tolerance of the cycle in force (else it predicts another cycle). RhythmSignals passes a read-only view (pointers to the counts, nb, its period), no copy.
3. **T, the templates** (long term, fixed): the `SEED_TEMPLATES` row (`audio/SeedTemplates.h`, shared with AudioTracker's seeding, unchanged) with the highest cosine against F's counts resampled to 16 bins (AudioTracker's resampling), used only above 0.5 (the seeding rule); p_T(j) = (2·t(j)/max t + 0.5)/3, t resampled onto nb (two pseudo-cycles, as 4b's recall). The templates are 4/4 bar priors ("never assume 4/4"), so **T is off in the primary**, on behind a host switch only (a secondary row). Needs F.
4. **The slot cache is not in this version:** it holds bass-flux amplitude digests, not event probabilities. 4b rebuilds it as a cache of S3's posteriors, and it joins the combination then, as a fourth memory.

**Weights**, per memory per cycle: H_rel,m = (1/nb) Σ_j H2(p_m(j)) (binary entropy in bits; H_max = 1 bit a bin, the cycle read as nb independent binary events); w_m = max(H_rel,m, 10⁻³)^(−b). The floor stands in for `safe-expt` (ours is a floor on H, documented); the normalised weights are computed in the log domain, so no power overflows. b = 7 in the primary (IDyOM's STM–LTM default); a host switch sets it (secondary rows b = 0, 2, 16).

**Combination per bin**, geometric over {hit, no hit}: g1 = Σ_m (w_m/W) ln p_m(j), g0 = Σ_m (w_m/W) ln(1 − p_m(j)), p(j) = 1/(1 + e^(g0 − g1)). One memory present: p = p_m exactly. None: nothing predicted.

**The reading is the lock's, unchanged:** min-max of p, the peak rule (local maxima ≥ 0.5), one prediction per match window; the lock checked as K_snare's (kicks and stage D events). No CV blend: p already carries the evidence. S3's bins are 2 frames wide, so S3 alone gives two equal lock bins per hit; F's single peak decides between them. At b = 7 that margin can be small: on the end-to-end test (kicks and stage D events every 32 frames, 128-frame cycles, 30 cycles) S3's weight rounds to 1 and the right bin leads its neighbour by 7·10⁻⁶ in p (0.983867 against 0.983860), correct but decided by F's small weight.

**No influence, no new state:** nothing reads K_mem but the stream's record and the harness; stored memories give predictions, never confidence. 4 B in the signal (the memories present and their normalised weights, for the harness; on the host `PatternLockSignal` 1324 → 1328 B, `RhythmSignals` 5016 → 5020 B of R6's 5 KB); b and T are function-local host switches (the chips run b = 7, F + S3); scratch: the fold's two arrays. The stream's `plr` is unchanged (the box's parser takes exactly 11 fields and variants 0–5): the memories and weights are host only (`--pl-mem-dump`). The box needs variant 6 in its list before a chip job runs K_mem.

**Tests** (`tests/unit/test_pl_memory.cpp`, known answers by construction; PL_MUTANT 34–44 must fail them; 39 is RhythmSignals' order, S3 read before it learns): the combination (one memory exact, two identical, b = 0 the plain geometric mean, a certain memory outweighing a flat one at b = 7 by the formula's number, the floor, none present), F's triangular counts (on the bin, a frame off, half a frame off; the box is a must-fail mutant), S3's bin mapping, period and empty checks, T's choice and refusal, end to end through RhythmSignals (a kick train locks; with S3 and F agreeing the bins are K_snare's, on even and odd frames), and L4 (every other variant's record byte-identical to staging's on corpus tracks).

**Next: the host screen**, a C++ study on the C++ pattern lock scorer being ported (no Python studies), on the 18 reviews, K_mem against K_gate on the bar null, primary b = 7 with F + S3; secondary rows b = 0, 2, 16 and +T.

**The decision rule, set before any number (2026-12-24).**
- **The unit:** a track's PL on the exact chance level, with reading f and the lock signal's cycles placed at the kick events' known lag (harness_lag's KICK_EVENT_S, K_snare's precedent). There are 18 complete reviews, at 60 fps and −50 dB.
- **Primary:** K_mem (b = 7, F + S3) minus K_gate.
  - Report the mean over the tracks, a paired bootstrap 95% CI (10 000 resamples, seeded) and the tracks won and lost.
  - The bar is K_soft's (§9, 2026-12-14): a mean of at least +0.03 with the CI's lower end above 0. If it clears the bar, K_mem goes to both chips, which decide.
  - A mean inside the noise (the CI spans 0) isn't a shelve by itself. The mechanism is judged per track (which memory carried the weight, and where the lock was lost) before any call ("Judge near-misses on evidence").
- **Secondary** (Benjamini–Hochberg over the rows, reported, none decides):
  - b = 0, 2 and 16, and +T;
  - PL in the 15 s after each label break (relock), K_mem against K_gate;
  - the share of cycles each memory carried more than half the weight.
- **Per the owner's rules:** the mean gain across styles decides, and a single losing track is a later investigation. A track whose labels aren't complete isn't scored.

**The first screen (2026-12-25; C++ `tests/tracker/pl_study.cpp`, the 18 reviews, run on the build host).**
- **Primary, not met:** K_mem (b = 7, F + S3) minus K_gate gave a mean of +0.043, 95% CI [−0.019, +0.101], with 10 tracks won and 8 lost.
- **Secondary rows** (Benjamini–Hochberg):
  - b = 0: +0.068 [+0.020, +0.117], q 0.08;
  - b = 2: +0.057 [+0.003, +0.111];
  - b = 16: +0.040;
  - +T: +0.043;
  - PL in the 15 s after each break: −0.006 over 9 breaks.
- **The mechanism:**
  - The gains come where S3 carries the weight: trance and techno, +0.13 to +0.26.
  - The largest loss, techno-minimal-emotion at −0.302 (−0.09 at b = 0), is S3's coordinates. S3 indexes its counts by position in the tracker's cycle. At 34.65 s the tracker re-referenced its cycle 70 ms early, and at 106.42 s 78 ms late. Between them S3 kept predicting the old position while F followed within 1–2 cycles. At b = 7, S3's longer counts give it about 220/255 of the weight.
- **Two fixes tried on S3, both failing their sanity check (repPred on the smoke tracks), so neither was kept:**
  - A carry of the tracker's own corrections, turning the counts. The corrections that keep a slightly long period on the music (0.013 frames a cycle on techno-minimal-01) added up as if the music had moved: repPred 0.725 → 0.580.
  - Alignment by likelihood, turning the counts by the best offset over 2 cycles with an MDL penalty. After 34.65 s the kept kick events sit in two bins (0 and 3), so whole-pattern shifts swapped one for the other back and forth: repPred fell on all three smoke tracks.
- **Open:** a memory indexed by the tracker's phase can't tell a re-referenced cycle from a moving pattern. It needs the alignment inferred jointly, as a bar-pointer model does; that isn't built. Until then, S3's certainty overstates it after a re-reference, and how much it costs grows with b.

### 5.3b Q → lock: the trust chooses the lock's predictor (part B; designed 2026-12-25, before any number)

**The question.** K_gate (the chips' default) reads K_soft's prediction while the tracker's period flaps and K_snare's otherwise. Its gate is the switch rate: a proxy, the tracker's own state, chosen because it split the steady tracks from the broken ones (§9, "The switch rate as the choice"). The trust Q (§4.11) measures the thing the proxy stands for. Q is min(map(fold peakiness at the cycle start), map(`repPred`)), and the maps are monotone fits of P(the pattern prediction holds) (T3, 12-03). In L5, Q predicted where K_gate's lock is lost better than any other signal (pooled AUROC 0.704). The owner's "repetition weighs more" is the same idea: when the cycle's pattern repeats and is predicted, read the event predictor (K_snare); when it doesn't, read the tolerant soft one (K_soft).

**Precedent.** Choosing between predictors by a reliability estimate of the current output:
- Degara et al., "Reliability-informed beat tracking of musical signals" (IEEE TASLP 20(1), 2012), estimate how reliable the tracker's output is and use that estimate to act on it.
- Zapata, Davies & Gómez, "Multi-feature beat tracking" (IEEE/ACM TASLP 22(4), 2014), choose among a committee of trackers by their agreement.

Here the committee is the lock's two predictors and the reliability is Q. It is the choice form of the coupling. §5.3 (K_mem) is the weighting form, by each memory's certainty.

**The rule (`K_q`, `plvariant` 7):**
- At each cycle report, K_soft's prediction while Q < 0.5, else K_snare's. The lock is checked as K_snare's, as K_gate's is.
- Q is RhythmSignals' trust at that frame: causal, falling at once and rising with its 2 s time constant. Until Q has a value, read K_snare, K_gate's choice at a rate of 0.
- **Why 0.5 and nothing tuned:** the maps are fitted as a probability that the prediction holds, so 0.5 is the decision point at equal costs. The switch rate's 10 a minute was likewise fixed before its screen.
- Q's maps are the compiled ones (fitted on clean audio). They are not refitted for this.

**Loops.** Q → the lock's choice is open: nothing reads the lock signal back (the LEDs are parked). Q's own inputs don't depend on the lock.

**Known risk, stated in advance.** Q's inputs read lower on the ESP32-S3's mic (§9 "4a": `repPred` 0.34 against 0.52 on goa), so the chips may choose K_soft more than the host. The host screen can't show it; the chip job reports each platform's K_soft share per track. S3's alignment defect (§5.3, "The first screen") lowers `repPred` after a re-referenced cycle. Through Q that pushes the choice toward K_soft, which is the reaction wanted there.

**Tests:**
- known answers: Q above and below 0.5, exactly 0.5 (K_snare), no Q yet, Q falling mid-run;
- the choice report by report against K_snare and K_soft on the same input;
- every other variant byte-identical (L4);
- must-fail mutants: the threshold's side flipped, the switch rate read instead of Q, and a Q from the previous report.

**The host screen** (C++ `tests/tracker/pl_study.cpp`, the 18 reviews, exactly as §5.3's: PL_f on the exact chance level, 60 fps, −50 dB, the known lag):
- **Primary:** K_q minus K_gate: the mean over tracks, a paired bootstrap 95% CI (10 000 seeded resamples), the tracks won and lost, and the exact sign-flip p. The bar is the same as K_mem's: a mean of at least +0.03 with the CI's lower end above 0, then a chip job against K_gate on both chips (the box's rule as K_gate's own: at least +0.03 on both chips' mean, neither chip down).
- **Secondary** (Benjamini–Hochberg, reported, none decides):
  - K_q minus K_snare;
  - the gate read from each of Q's maps alone (`repPred`'s, peakiness's);
  - the gate from either signal (rate ≥ 10 or Q < 0.5) and from both (rate ≥ 10 and Q < 0.5);
  - the share of cycles on K_soft per track, against K_gate's.
- A mean inside the noise is judged per track on its mechanism (where the two gates disagree, and which predictor scored there), as §5.3's rule says.

**As built (2026-12-25):** `PatternLockSignal::K_Q` (`plvariant` 7, `--pl-variant=K_q`), the trust passed into `onCycle` by RhythmSignals at the report (after the cycle's update), the choice kept for every variant (`qSoft()`). The secondary gates are a host switch (`--pl-q-gate`); rep and peak read that map's value at the report as `updateTrustTarget` computed it (Q's rise filter is Q's only), K_snare without a value. `--pl-gate-dump` writes each report's rate, both choices, Q and the map values; the harness checks K_q's choice against the trust at every report. PatternLockSignal 1328 B (unchanged), RhythmSignals 5020 → 5028 B (the two map values). Tests: `tests/unit/test_pl_q.cpp` and PL_MUTANT 45–47; L4 byte-identical to staging (every other variant and the default, records, dumps, rows, signals trace, S3, pattern and ACF dumps) on techno-minimal-01 and breakbeat-drive. The `plr` record is unchanged; the box's record check needs variant 7 before a chip job runs K_q.

**The host screen (2026-12-25; `pl_study --screen kq`, the 18 reviews, run on the build host).**
- **Primary, the bar met:** K_q minus K_gate gave a mean of +0.035, 95% CI [+0.003, +0.076], with 11 tracks won, 5 lost and 2 tied (6 won and 1 lost by more than 0.02), exact sign-flip p 0.061. By the rule this goes to a chip job against K_gate on both chips, which decides (at least +0.03 on both chips' mean, neither chip down).
- **Per track** (K_q − K_gate): techno-minimal-01 +0.244, trance-infected-vibes +0.258, techno-dub-groove +0.071, techno-minimal-emotion +0.034, trance-goa-mantra +0.033, amapiano-vibez +0.023, techno-machine-drum +0.016, breakbeat-drive +0.008, techno-deep-ambience +0.004, reggaeton-fuego-lento +0.003, garage-uk-2step +0.002; dnb-energetic-breakbeat and dubstep-edm-halftime 0.000; breakbeat-background −0.001, afrobeat-feelgood-groove −0.002, edm-trap-electro −0.003, dnb-liquid-jungle −0.009, trance-party −0.051.
- **Secondary rows** (Benjamini–Hochberg, none decides):
  - K_q − K_snare: +0.033 [−0.006, +0.078], q 0.29;
  - repPred's map alone: +0.010 [−0.005, +0.026], q 0.35;
  - peakiness's map alone: +0.024 [−0.002, +0.058], q 0.29;
  - Q or the rate: +0.034 [+0.002, +0.075], q 0.29;
  - Q and the rate: +0.001 [−0.002, +0.005], q 0.61.
- **Shares of cycles on K_soft** (mean over tracks, from the warm-up): K_gate 0.52, K_q 0.82 (+0.29 [+0.12, +0.48] per track), rep alone 0.20, peak alone 0.49, Q or the rate 0.85, Q and the rate 0.49.
- **What carried it:** Q is below 0.5 on most cycles of most tracks, so K_q reads K_soft far more than K_gate does. The maps are fitted probabilities that the next cycle's kicks are predicted, and that probability is under one half most of the time; peakiness's map reaches 0.5 only above a peakiness of about 0.88. The gain is on the steady tracks where K_gate never leaves K_snare: K_q reads K_soft on 100% of techno-minimal-01's cycles, 94% of trance-infected-vibes', 81% of techno-dub-groove's and 70–99% of minimal-emotion's and goa's. Those are K_soft's own gains on clean audio (§9: K_soft leads K_gate by +0.049 on the host). The one real loss, trance-party (−0.051), is the same choice the other way: K_q reads K_soft on 23% of its cycles where K_snare holds. On the broken-beat tracks both gates are mostly on K_soft and tie.
- **Read with the known risk:** through the chips' mics K_soft and K_gate tied (§9, 2026-12-14/15), and Q's inputs read lower on the ESP32-S3, so the chips may read K_soft even more. The host's gain is mostly "K_soft more often". The chip job decides whether that holds through the mics; it needs the box's record check to take variant 7, and it reports each platform's K_soft share per track.

### 5.3c 4c: S1's lock as the cycle (part B; designed 2026-12-25, before any number)

**What was found before.**
- **Item 8** (2026-12-09): folding on S1's lock gave the fold +0.011 PL_f, within noise, while cutting family flips from 43 to 16 a minute.
- **The hold under K_gate** (§9, "Holding the period under K_gate", 2026-12-16): K_gate −0.009 at S1's family and −0.040 at S1's own multiple. The mechanism: the hold took K_gate's cue away. K_gate reads K_soft while the period switches 10 or more times a minute, so with fewer switches it read K_soft less (36% → 30% → 13%), and K_soft carried the broken-beat tracks.
- **What has changed:** K_q (§5.3b) gates on the trust Q, not on switches, so that interaction is gone. 4c under K_q is a new combination, not a re-run.
- Both earlier screens took S1's lock from a separate run with the hook off: two passes, no feedback.

**Precedent.** Davies & Plumbley, "Context-dependent beat tracking of musical audio" (IEEE TASLP 15(3), 2007): a general state that follows the evidence, and a context-dependent state that holds the period once observations agree with it, leaving only when they consistently disagree. S1 is that supervisor (§4.5). 4c lets its context state set the period in force.

**The rule (built in AudioTracker, the chip's own decision path; a host switch first, a chip setting only if the host screen passes):**
- At each ACF decision, while S1 has a lock (`lockPeriod()` > 0), the period in force is chosen only from the candidates in the lock's ×1/×2/×4 family (`RhythmSignals::sameFamily`, 4% inclusive, cross-multiplied). Among those, the same rule picks the best as today.
- None in the family, or no lock: every candidate is kept (abstain), as the what-if's hook did.
- **S1 reads the unfiltered decision.** S1's window must keep counting the best candidate before the filter, or no other family could ever reach 60% and S1 could never switch (a self-locking loop). The filter changes only the period in force, and everything that reads it: the fold, the phase, the cycles and the lock signal.
- Family only. S1's own multiple lost −0.040 under K_gate and stays a secondary row.

**Loops.** L1 (§5.4: lock → bins → `repPred` → S1 re-open) now runs in one pass: the cycles that S3 and `repPred` read follow the lock, and a collapse still re-opens S1. That is corrective, as before. It is the loop the two-pass what-if couldn't show. S1 → its own input is cut by the rule above.

**Tests:**
- known answers: a locked S1 and an off-family best candidate → the in-family candidate in force; none in family → today's choice; no lock → today's choice;
- S1 switching family while the filter is on: it still switches, from the unfiltered decisions;
- the switch off → every output byte-identical (L4);
- must-fail mutants: S1 fed the filtered decision (it must then fail the switching test), no abstain, own multiple instead of family.

**The host screen** (C++ `tests/tracker/pl_study.cpp`, the 18 reviews, exactly as §5.3's: PL_f on the exact chance level, 60 fps, −50 dB, the known lag):
- **Primary:** K_q with 4c minus K_q without: the mean over tracks, a paired bootstrap 95% CI (10 000 seeded resamples), wins and losses, and the exact sign-flip p. The bar is a mean of at least +0.03 with the CI's lower end above 0. If it clears the bar, the chip setting is built and a chip job decides (both chips, at least +0.03 on their mean, neither chip down).
- **Secondary** (Benjamini–Hochberg, reported, none decides):
  - K_gate with 4c minus K_gate: the 12-16 result, now on clean audio and in one pass;
  - K_q with 4c minus K_gate: the combination against today;
  - the fold with 4c minus without;
  - S1's own multiple under K_q;
  - family flips and period jumps a minute;
  - K_q's share of cycles on K_soft with and without 4c, since a steadier period may raise Q and move K_q toward K_snare.
- A mean inside the noise is judged per track on its mechanism, as §5.3's rule says.

### 5.4 Loops: each one and why it is safe

| Loop | Path | Type | Why it can't run away | Tested by |
|---|---|---|---|---|
| **L1** wrong-lock recovery | lock → bins → `repPred` → S1 re-open | Corrective | Kick events don't depend on the lock; gated on events being present | §4.5 re-open tests; A3 |
| **L1b** stably wrong | kick period (S2) → S1 challenger | Corrective | The kick period comes from un-biased events | §4.5 stably-wrong test; L5 on dubstep, dnb-energetic |
| **L2** bias | pattern → bias → picks | Open | Picks never feed back (R3) | §4.4 R3 test; L4 |
| **L3** slot recall (today) | recall → `plpConfidence_` ↑ → gates → reinforce | **Self-reinforcing today** | 4b removes the boost; recall only seeds S3 at `n₀ = 2` | 4b's L1 and L7 |
| **L4** repetition-shaped bias (4d) | counts → bias → picks | Open | Counts come from kick events | §4.4 R3 test |
| **L5** trust → LEDs (4a) | Q → generators | Output only | Nothing reads the LEDs back | — |
| **L6** novelty → reset | `repPred` drop → partial reset | Corrective | A sustained drop with events present; a partial reset | §4.9 A4/A5 |
| **L7** phase weighting (4f) | S5 → phase correction → predicted positions → S5 | **Closed** | S5's events are un-biased, but its reference positions come from the phase it would correct: a wrong phase corrected toward the events is the intent, but the gain must be bounded and the loop gain measured (stability test in 4f's L7) | 4f's L7 |
| **L8** phase-filter template (§4.17, 4f) | fold → template → filter phase → (in 4f) whatever the filter's phase is allowed to set (the rotation, the cycles S3 learns on) | Open while reported (the fold's epochs are frames at the period and don't depend on any phase; only its rotation follows the accent); **closed** in 4f only through what it sets | The template is bass flux, not picks; σ² keeps the gain from falling to 0; nothing reads `pfPhase` until L7 | §4.17 A7 step (settles within 4 cycles, overshoot ≤ 1 frame); L4; 4f's L7 |
| **L9** tatum → period (§4.16) | high-band flux → tatum → mark and vote → period | Open | The tatum reads raw high-band flux, which depends on neither the period nor the picks | §4.16 L4; the R3 mutation |
| **L10** bar vote → phase (§4.21b, in §4.17) | onsets placed by the phase → per-slot sums → bar-phase vote → phase | **Closed**, as L7 | Leaky sums over minutes; a bounded observation weight; reported only | §4.21b independence test; L7 |
| **L11** phrase position → S3 resets (§4.21a) | breakdown/drop events → phrase counter → no S3 reset on a phrase-final fill | Open | The events come from kick presence, not from S3; at most one bar per phrase is spared | §4.21a L1; A5 |
| **L12** pumping → S3 evidence (§4.19) | band levels after kick events → `duck` → S3 weights | Open | The band levels depend on neither S3 nor the picks | §4.19 L4; the R3 mutation |

Forbidden edges, collected: picked onsets into any estimator (R3); stored evidence into any confidence (L3); `repS` as a tuning target (R7); agreement used as truth (R7); hats as a target (R2), also when their grid serves as period evidence (§4.16); section seeds or any teacher's output as truth (R2, §4.20, §4.23); the verifier into picking until the owner approves (R1).

## 6. How correctness is measured (on all complete reviews)

Truth is the human kicks and snares only.
- **Grid:** `track_grid` on the human hits. A track whose grid fits below 0.95 (its share of hits within 12 ms of the 16th grid; `confidence_study.POOL_MIN_FIT`) is reported, but kept out of the pooled numbers that read the grid: T1 and phase 1's pooled AUROC, low-quartile ratio and Spearman (`evaluate()`, since 2026-12-07), and pattern_loss's means. On the 15 reviews that is reggaeton-fuego-lento (0.899). T3, T3s and the L5 bars score against the human hits themselves and never read the grid, so their means and verdicts are over every complete review.
- **Windows:** 4 s with a 1 s hop, after warm-up.
- **Shared windows (2026-12-07):** two streams, variants or predictors that are compared are scored on the windows both cover (`verdict.shared`, `verdict.shared_records`; tests `test_shared_windows.py`). Until then the kick evidence study, the snare memory and the section reset, the pumping study, the phase filter, the hi-hat grid and the sub-frame gate gain scored each stream on its own windows, which moved a track by up to 0.036. A stream that never predicts on a track constrains nothing.

| Target | Definition | Scores |
|---|---|---|
| **T1 period (diagnostic)** | The tracker's period within ±4% of the human beat × {½, 1, 2, 4}, per window (fails < 0.5). Explains T3 failures; never a target | Tempo, S1 |
| **T2 phase stability** | Phase-lock of human kicks at the tracker phase in the window (max over m = 1, 2, 4), minus a random-time null. Blind to a constant offset; its ceiling with about 8 kicks per window is about 0.6 | Phase stability, S5 `sync` |
| **T3 next-cycle kick prediction (headline)** | At each of the tracker's cycles (its own reports, with the pattern it holds at the cycle's start; `confidence_study.tracker_cycles`, since 2026-12-06), predicted kick positions for the coming cycle against the human kicks, ±50 ms, F (fails < 0.5). Scored at the run's known detection lag (`harness_lag`) with no further offset (`confidence_study.T3_OFFSET_S`), since 2026-12-05 by the owner's decision: D3 explained the offset the ±100 ms search used to absorb (median residual 0.0 ms on the tracker's cycles, §9), and its one visible effect left was a false maximum on techno-minimal-01. The search is a cross-check only (`offset_check`): reported per track, printed and flagged more than 20 ms from 0 | Pattern tracking: tempo + phase + pattern jointly |
| **T3s next-cycle snare prediction (headline)** | The same for snares, once the tracker predicts snare positions (the snare score, `SNARE_DETECTION_RESEARCH_2026_12.md`) | Pattern tracking, snares |
| **T4 detection** | Windowed precision of the picked onsets, and kick recall | The bias (D2, 4d) |

**How a signal earns a vote (the owner decided the track bar on 2026-12-04; the other bars are as proposed):**
- **Within tracks first:** the same sign of AUROC (higher means right) on at least ⌈9/11 · n⌉ of the n judgeable tracks, those with both right and wrong windows: 9 of 10 or 11, 10 of 12, 11 of 13, 12 of 14, 13 of 15.
- **Low-quartile failure ratio ≥ 2** (Holzapfel's asymmetry).
- **Pooled AUROC ≥ 0.7.** It is reported, but phase 1 showed that it mostly measures differences between tracks.
- No fitting beyond monotone maps and thresholds, checked leave one track out.

**Why the track bar is proportional (owner's decision, 2026-12-04).** The fixed 9 was set when 11 tracks had reviews: 9 of 11, about 82%. With 15 reviews, 13 tracks are judgeable on T3 and 10 on T1, and a fixed 9 is 69% of 13, so a fixed count loosens as reviews are added. ⌈9/11 · n⌉ keeps the 82%.
- **Unchanged:** the low-quartile ratio and the pooled AUROC.
- **What it changed on the 15 reviews:** only `repN` and the firmware's Q, at 10 of 13 tracks on T3. They voted under the fixed 9 and don't under the proportional bar.
- **In code:** `confidence_study.track_bar(n)`, used by `evaluate()` for every study that votes (phase 1, phase 2, trust). Its L0 tests and mutants (floor, rounding, one over, the fixed 9, n over all tracks, ties left out of n) are in `test_confidence_study.py`.

**How a feature passes its bar (revised by the owner, 2026-12-07).** A feature is judged mainly by its **mean gain** across the complete reviews, with the counts of tracks that rose and fell (by more than 0.02) reported beside it. In the owner's words: "we need to pay attention to the average gains. if all styles improve slightly, and only one loses, then that is an overall win. We can likely figure out what is wrong with the single track at a later time."
- **One track falling** is a loose end to investigate (§10 item 7), not a veto.
- **Several tracks falling** still counts against a feature, weighed with the mean.
- **Was:** "the mean up and no track down by more than 0.02", in every feature's bar (§4.16, §4.17, §4.24, §4.25, the snare memory and the section reset), until the owner revised it on 2026-12-07. The studies' `bar_check` functions still compute that rule and print the tracks down, so both readings are in every report.
- **How a verdict is read (2026-12-07, from the review of the measurement layer).** With 15 reviews the noise on a mean T3 delta is about ±0.02–0.05, and decisions had rested on deltas inside it. Every study's bar now reports, through one shared helper (`tests/tracker/verdict.py`, `summarize`; tests and mutants in `test_verdict.py`):
  - **the mean gain** across the reviews;
  - **its paired bootstrap 95% interval** over tracks (the per-track deltas resampled, 10 000 draws, seeded);
  - **an exact one-sided sign-flip p** (the share of the 2ⁿ sign assignments of the per-track deltas whose mean reaches the observed one);
  - **the leave-one-track-out minimum:** the mean without the track that gained most, and which track that is;
  - **the median, and the counts of tracks up and down;**
  - **the tracks down beyond their own noise:** each track's sub-frame spread, the range of its T3 over #347's 21 sub-frame shifts of the cycle starts (`subframe_noise.json`, regenerated by `subframe_study.py --noise-out`; never under 0.02). This replaces the fixed 0.02 per track: a track's T3 moves by about 0.1 between two sets of cycles that differ by a fraction of a frame (§9), so a smaller drop says nothing on its own;
  - **the old reading** (no track down by more than 0.02), printed as history.
- **No every-beat baseline (owner, 2026-12-07):** a predictor that puts a kick on every beat (of the tracker's cycles or the human grid) is never used as an indicator of system performance, in any study or verdict. The reviewed tracks are mostly four-on-the-floor, so it scores well there by coincidence. The system must detect the kicks and react to them, never assume a pattern that happens to fit most of the test set. (Added and removed on 2026-12-07.)
- **The kick gate is measured on the chip (2026-12-07):** `kick_evidence_study` runs every review twice, once as the chip runs and once with `--no-kick-gate=1`, and compares the chip's own predictions (its dumps) on the windows both cover (`chip_gate`, `chip_gate_bar`). The replay of the gate (`onchip`) mismatched the chip on 5 of 15 tracks, so its per-track numbers are reported only where the replay reproduces the chip in both runs (`onchip_bar(..., reproducing_only=True)`). Tests: `test_kick_gate_chip.py`.
- **The snare memory's evidence is held out (2026-12-07):** the chip's `SnareWeights.h` was fitted on all 15 reviews, so T3s on its events is in-sample (event F 0.697 against 0.637 held out). `snare_memory_study` fits each track's leave-one-track-out weights for the nRF52840 variant (stage D's rows at −50 dB; `heldout_folds`), runs the chip's score (`SnareRef`) with them on the run's exact frame dump (upulse, pattern bias 0.3; `heldout_events`), and reads its bars from those events (`nrf_heldout`). The in-sample stream is printed as history, along with a check that the reference with the committed weights gives the chip's own events. Tests: `test_snare_heldout.py`.
- **The snare memory's threshold is chosen by held-out T3s (2026-12-07):** each review's tau is the one that maximises the other reviews' mean chosen T3s on their held-out p (`snare_memory_study.loto_tau`; stream `nrf_tau`, the verdict's). The fold's F tau (`nrf_heldout`) is printed as history. The chip's snare events and stage D's candidates sit at `harness_lag.CANDIDATE_S` (16.7 ms, the frame clock), not `ONSET_S` (the rows').
- **The reading** (`verdict.reading`, never a gate): a **gain** when the mean is up, its interval excludes 0 and it survives without its top track; **up, within noise** when the interval reaches 0; **up, rests on its top track** when the mean without it is not up; **loss** and **down, within noise** the same way for a mean that is down. The verdict is the mean gain, its interval, and whether it survives without its top track.
- **Every verdict of the week re-read with its uncertainty (2026-12-07):** §9, "The week's verdicts on the fixed measurement layer". It supersedes the readings below where they differ (the kick gate's, the hi-hat grid's at h = 1 and 2).
- **Earlier verdicts the revised bar reads differently** (listed, not re-decided; the owner's call):
  - **The kick gate on the chip (§4.25, §9):** chosen +0.029 with only dnb-energetic down (missed by 0.001) and, after the snap fix, 1× +0.014 and chosen +0.021 with only trap down. Each passes. The gate stays on (owner, 2026-12-07).
  - **The hi-hat grid's H2 filter (§4.16, §9):** T3 passes at every horizon (h = 1: +0.007, only trap down; h = 2: +0.008, only techno-dub down; h = 4: +0.016, none). T3s is still mixed at h = 1 and 2: the mean is up (+0.004, +0.001) but 3 tracks fall (dnb-liquid, reggaeton, techno-machine). At h = 4 it passes (+0.003, only techno-machine down). H1 and "both" still miss: their mean T3s is down at h = 1.
  - **Unchanged:** every other verdict either had its mean down or several tracks down. That covers S1's acceptance rule (T1 up, dnb-energetic and dubstep down), the snare memory and the section reset (5–7 tracks down), the cycle choice and the phase filter (mean T3 down), the two-bar table (flat means, two or more down), the pumping score, the first kick-evidence L5, and the kick-evidence choice's candidates 1 and 2 (three tracks down each).

### Extensions for pattern prediction (2026-12-04; research §3)

These are added beside the definitions above and change none of them. Each is a scorer extension (`confidence_study.py`), and no number from it is used before its L0 tests pass (§4.0's rule).

| Extension | Definition | Why |
|---|---|---|
| **T3 at horizons 1, 2 and 4 cycles** | At each wrap, the kicks predicted for the cycle h cycles ahead (today's pattern, placed by today's period and phase, extrapolated from this wrap; no later wrap is used), scored as T3. h = 1 is T3 | MIREX Patterns for Prediction: accuracy falls with distance into the future (Janssen 2019). A pattern model that is right decays slowly; one merely locked to the last cycle does not |
| **T3 at ±30 ms** beside ±50 ms | T3's matching at ±30 ms | Davies & Böck 2014: listener ratings correlate best at tighter tolerances than the defaults; ±50 ms hides phase loss |
| **A probabilistic slot score** beside F | For predictors that give a hit probability per bin (S3's α/(α+β), the multi-bar memory of §4.18): the Brier score per bin of the predicted cycle, against whether a human kick falls in that bin. Reported with the base-rate predictor's Brier as the reference. Brier is bounded, so it needs no clipping (log-loss would) | A calibrated "maybe" should score better than a confident miss. The ±1-bin snap of §4.7 is not applied, so the score also carries timing: it sits beside T3, never instead of it |

**L0 tests** (synthetic tracker output, as §4.0):
- **Horizons:**
  - a perfect tracker: 1 at every horizon;
  - a two-bar pattern predicted by a copy of the last bar, on a bar cycle: horizons 2 and 4 score 1, horizon 1 below 1 (the value derived in the test);
  - a period 4% long, at the known lag: the score falls with the horizon as the drift passes ±50 ms (the values derived in the test from 4% of the cycle per cycle).
- **±30 ms:**
  - a constant 40 ms shift, at the known lag: 1 at ±50 ms, 0 at ±30 ms;
  - uniform jitter of ±40 ms: 1 at ±50 ms, 0.75 ± 0.03 at ±30 ms (the share within 30 ms).
- **Brier:**
  - a certain, correct predictor: 0;
  - the base rate r everywhere: r(1 − r);
  - 0.5 everywhere: 0.25;
  - a confident, wrong predictor: 1;
  - a bin hit 3 cycles in 4: p = 0.75 scores 0.1875, better than p = 1 (0.25).
- **Mutation:** horizons that read the wrap of cycle k + h (look-ahead) fail the 4%-period case, since later wraps undo the drift; ±30 using ±50 fails the jitter case; Brier with the bins offset by one fails the certain-predictor case.

**As built (2026-12-04; `confidence_study.py`: `horizon_predictions`, `t3_horizons`, `t3_tight`, `brier`; tests `test_scorer_extensions.py`).** `score_windows` adds `T3_30`, `T3_h1`, `T3_h2` and `T3_h4` beside T3, which is unchanged. Every horizon and ±30 ms are scored at T3's offset: a constant latency doesn't depend on the horizon or the tolerance, and a search per horizon would absorb the drift the horizons exist to show. (Until 2026-12-05 that offset was searched once, at horizon 1; it is now the known lag, §6.) The horizons are compared on the windows all of them cover. The 4%-period case is built on a two-beat cycle with a kick on each beat at 120 BPM, so the derived values are 1, 0.5 and 0 (the predictions land 0/20, 40/60 and 120/140 ms late); the copy-the-last-bar case scores exactly 2/3 at horizon 1 in every window.

## 7. Phases

### Phase 0: done (§9)

Repetition of the labelled kicks and snares.

### Phase 1: done, re-run with the validated scorer (§9)

Existing confidences against correctness.

### Phase 1b: validate and diagnose (no firmware change)

In order:
1. **§4.0 scorer tests**, then re-run phase 1.
2. **§3.2 synthetic audio fixture** with its own tests.
3. **D3 (§4.3)**: the offset.
4. **D1 (§4.1)**: input or decisions.
5. **D2 (§4.2)**: the bias per track.

**Owner checkpoint:** D1 decides whether phase 2 leads with kick evidence or with decisions (S1, S5). D2 decides whether gating the bias joins phase 4 early.

### Phase 2: reference implementations offline (done, §9)

- **What:** in this order, since D1 found the period decision to be the bottleneck: the kick events (§4.4), S1, S2 (with the kick-plus-snare vote), S5, S3 (revised) and fold peakiness, in Python, each with its L1, L2 and L5 tests. S4 last. Before S5, the D3 follow-up: test whether the accent fold's integer period explains the 19–29 ms residual on 4 tracks, with synthetic tempos of different fractional beat lengths.
- **Parameters:** they start from the literature and phase 0.
- **One fit:** the kick δ, leave one track out.
- **Owner checkpoint:** which signals go on the chip.

### Phase 3: on the chip, reported only

**Owner checkpoint after phase 2 (§9):** which signals go on the chip as reported fields. The recommendation:
- port S2 `agree`, S3 `repPred` (following S1's lock) and fold peakiness, the three best flags, so the chip carries them;
- port S1 as a reported lock and `lock_support`, since S3 needs its lock;
- make 4g (the accent fold at the fractional period) the first phase 4 step to propose, since it is a measured bug.


- **Work:** port the chosen signals, then add stream fields and harness columns.
- **Built (2026-12-03):** `blinky-things/audio/RhythmSignals.h`. Ported: the music-gated kick and high-band events, S1 (reported lock and `lockSupport`), S2 (`agree` against the period in force and `agree_lock` against the lock), S3 section memory following the lock, and fold peakiness. About 1.38 KB of state (measured on the host; the hardware test reports the heap).
  - Debug stream fields: `lp`, `lsup`, `agr`, `agl`, `rp`, `rn`, `fpk` (null until measured; `pk` is the mic peak in "a").
  - Harness columns: `lock_period` … `peakiness`.
  - S5 synchrony was not ported (owner's phase 3 choice).
- **Gates:**
  - L3 parity;
  - L4 byte-identical existing outputs;
  - L6 on both chips;
  - the usual hardware gate and a staging release. The owner promotes.

### Next, pattern first (2026-12-03)

**Where the list stands (2026-12-09; the current summary is "Where it stands (2026-12-22)" at the top).** Details per item below; results in §9. Corpus pin 91fcacb (#428): all 18 test tracks are complete reviews, and drum F counts a kick and a snare in unison as one target (corpus#68).

| Item | State |
|---|---|
| 1. Close the test gaps | Done |
| 2. Re-run every study on all complete reviews | Done (15 reviews). 18 have been complete since corpus#61 (2026-12-08); the re-runs on 18 follow parity (Next, below) |
| 3. D4: where pattern prediction is lost | Done: timing 4, pattern 4, neither 6; on the tracker's own cycles (2026-12-06) timing 4, pattern 4, mixed 1, neither 5 |
| 4. M1, M2, M3 | Done. Two-bar memory's rule met (2 tracks); pumping met on the pad band with a caveat; swing not met. M1's phrase part waits for item 11 |
| T3 at the known lag (owner, 2026-12-05) | Done: the offset search is a cross-check only (§6, §4.0); the numbers are in §9, "T3 at the known lag" |
| 9. Bar-length cycle | **Removed (owner, 2026-12-08; #402).** Built (#294) and measured (§9): it missed the bar, and against the chip's fold it was within noise. It went out with the pattern-sequence table, their stream fields, references, tests and studies (`rsBytes` 4088 → 2340 B) |
| 5. Hi-hat grid | **Designed, built offline and measured (owner, 2026-12-06; #336, #339, the L5 PR): the bar is missed by every filter.** The harness-only what-if (§4.16) filters the period candidates by the tatum of the chip's high band. Best: H2 (the vote's family), mean T3 0.490 → 0.497 at h = 1 (+0.016 at h = 4), with trap −0.053, and the chip's snare memory down by more than 0.02 on dnb-liquid, reggaeton and techno-machine. T1 rises far more than T3 (amapiano 0.49 → 0.87, techno-machine 0.72 → 0.85). `tatumOk` and `agree_t` earn T1 votes, not T3 votes. No port; nothing on the chip changes (§9). **Re-measured 2026-12-07 after the review's fix (τ needs harmonic support, #361):** H2 T3 +0.005 [95% +0.001, +0.009], up 6 / down 0, trap untouched; with the chip's kick memory and its cycle choice −0.013 [−0.067, +0.033] (dnb-liquid −0.30); trap's 3-3-2 is no genuine ×1.5 period (the labels predict at the bar). A port is the owner's call |
| 6. Snares in the pattern | **Stage D built on both chips, reported only (#309, #312, #315); L5 measured (§9).** The snare events score F 0.697 in-sample (0.637 held out), against the chip's old high-band events at 0.422. As memory evidence (chosen form, T3s h = 1): **0.299**, against the high-band events' 0.231 and the human ceiling's 0.408. **The proposed bar is missed:** the mean is up (+0.067) but 6 tracks fall by more than 0.02 (techno-dub-groove 0.251 → 0, trance-party −0.160, trap −0.070, dnb-liquid, dnb-energetic, amapiano). techno-dub-groove's zero is S3's silence gate meeting sparse false positives (§9), not a bug. **The section reset on a new slot (§4.7, 2026-12-06; offline, #329) misses the bar too:** the snare events with it score 0.286 (chosen, h = 1), 7 tracks down by more than 0.02 against the high-band events as on the chip. It fires on techno-dub-groove at 68.9 s, 21 s into its backbeat, too late to help (0 → 0.046), and twice on techno-minimal-emotion (0.645 → 0.403). The kick memory isn't hurt (0.426 → 0.432; only amapiano moves, +0.089). The memory's port waits; the R6 cap stays 4 KB. **Re-judged by PL (2026-12-11, §9, tracker-study 48719646237; host-harness screening): neither pre-registered row passes.** The snare cycle choice against the high band reads +0.005 PL_f (Holm 0.91); united with the kick 1x, against the kick 1x, it reads −0.012 (Holm 0.77). `K_snare`, which puts the snare events into the fold's rule, beats the lock signal united with the snare memory by 0.051 (BH 0.055 / 0.046). The memory is not a candidate on PL; no port |
| 7. Phase stability (4f) | **Designed, built offline and measured (2026-12-06, §4.17; #343, #344, the L5 PR): the bar is missed at every horizon.** The shadow phase (PIPPET, its template the fold's shape laid over the kick events) gives mean T3 0.490 → 0.488 at h = 1, up on 8 of 15, with dnb-liquid −0.060 and techno-minimal-01 −0.077; D4's timing tracks +0.013 (techno-dub +0.037, techno-machine +0.028; afrobeat and dubstep, whose period is wrong, not). T2 unchanged on the mean. The snare memory's T3s −0.098, mostly its sensitivity to sub-frame cycle starts (§10 item 7). `pfSd` earns a T3 vote. No port; about 36 B of state had it passed. Nothing on the chip changes (§9). **Re-measured 2026-12-07 after the review's fixes (#360):** T3 +0.005 [95% −0.007, +0.019], −0.001 without its top track, 8 up / 7 down (within the noise; techno-minimal-01 −0.077 → −0.023, dnb-liquid −0.060 → −0.015); T3s −0.089 [−0.175, −0.017] on the steady tracks: the cycle choice's pointer bug (§10 item 7, fixed in #362), diagnosed on techno-minimal-01 (§9). **Re-run after #362 (run 47908731087): T3s −0.005 [−0.028, +0.018], the loss gone; T3 +0.005 [−0.006, +0.020].** Up within the noise on T3, flat on T3s. No 4f proposal |
| 8. The period, judged by T3 | Judged by PL instead (2026-12-09, §4.5 "The period by PL", §9): no variant decides; S1 cuts family flips by 62% for +0.011 PL_f |
| 10. Section memory that predicts | **The pattern-sequence table (#287) was removed with the cycle choice (#402, 2026-12-08);** S3's 1× stays, paired against the fold by study `memory_fold`. The history below is as it was. **Better kick evidence: built on both chips, reported only (§4.25; #311, #314, #313, #316). Its L5 misses the bar:** chosen T3 +0.004 on the mean. Up on trance-infected +0.38, techno-minimal-01 +0.23 and trance-party +0.14; down by more than 0.02 on 6 tracks (trap −0.19, techno-minimal-emotion −0.17, techno-dub −0.17). AUROC above 0.5 on 13 of 14. A label-free choice between the streams is the open question (§9). **The pumping score's deciding measurement (§4.19 L5, offline, 2026-12-06): build on the chip, no.** Ranking by the pad-band dip lifts kick-event precision on 13 of 15 tracks (mean 0.585 → 0.738 above 1 dB, keeping 45% of the events), and the AUROC is above 0.5 on all 10 pumping tracks; but not on two of the three moving-bass tracks it was for (amapiano 0.504 → 0.402, dnb-liquid 0.382 → 0.218), and as evidence S3's 1× T3 is up on none of them (§9). **The label-free choice between the streams (§4.25, research §3; offline, 2026-12-06):** the gated slot-confirmation weights (candidate 2, gated) clear the bar, chosen T3 +0.030 (0.436 → 0.465 on common windows), no track down by more than 0.02, 59% of the oracle's gain (1× +0.022, 42%). Candidate 1 (the choice by balanced agreement with P) misses (+0.011; trap −0.061) and its bias check fails on 5–6 of 14 tracks; the slot weights miss narrowly (+0.024, three tracks −0.021 to −0.028); the fixed soft weight from P (−0.044) and the logistic calibration (−0.107) miss. A reported-only port of the gated variant is proposed, not built (§9). **The kick gate is built on both chips (owner-approved 2026-12-06, #338):** S3 and the cycle choice learn the gated evidence; on the chip's path 1× T3 +0.022 (bar met), chosen +0.029 with dnb-energetic −0.021 (bar missed by 0.001; owner kept the gate on, 2026-12-06). Re-measured after the snap fix (2026-12-07, §9 "sub-frame shift"): 1× +0.014 with trap −0.054 (missed), chosen +0.021 with trap −0.025; the gain is positive at every sub-frame shift. **Owner, 2026-12-07: the gate stays on** (§6's revised bar: the mean gain decides; trap's loss is a §10 item 7 loose end); `rsBytes` 4060, `rsCleanUs` 118 µs (§9, §8). **The review's fixes (2026-12-07, #362):** the table founds a pattern only once seen twice and replaces a stale one, all three structures match and snap inside the cycle, the cycle choice scores the kept hits with one lead per predictor and an anchored pointer, the gate's reference weights slots by confirmed events; against a same-minute staging control, chosen T3 +0.033 [+0.001, +0.076], the table +0.032 [+0.000, +0.070], the gate on the chip's dumps chosen +0.033 [−0.010, +0.096] (staging +0.017), 1× +0.012 (unchanged), trap the one loser (−0.077 / −0.098); `rsBytes` 4088, within R6 (§9) |
| 11. Section truth | Reviewer markers, seed markers and the labels' own grid in the reviewer done (blinky_time #565, #567, #572; corpus #56, #57). **Waits on the owner's corrections:** 0 of the 18 reviews have `sections_reviewed` at corpus 91fcacb (2026-12-09) |
| 12. Phrase, bar vote, breakdown and drop | To do, after item 11 (low priority) |
| 13. Swing-aware slots | Not built: M2 found no track above 25 ms |
| 14. Pattern lock score (owner's north star, 2026-12-08) | **Built and tested (§4.26; #407, #408, #409, #412, #417). Parity passes on the 18 reviews (2026-12-09):** 252 comparisons, tracker-study 48473806460, staging `962068c`, corpus 91fcacb. It first stopped on breakbeat-drive (tracker-study 48455813461): the chip reported a cycle starting 32.7 ms before its predecessor. That was a firmware bug, an accent counted twice at a snap to another period, fixed on the chip in #431. The scorer now reads cycles in report order, as T3 does (§4.26, "Cycles in report order", #432). **Provisional measurement done** (§9, "The pattern lock on the 18 reviews (provisional: before the owner's minor flags)", tracker-study 48470392011): numbers only, no verdicts. **Waits on the owner:** the minor flags (schema, loader and reviewer built: corpus#62, #63, blinky_time#600; 0 flags on the 18 reviews) for the deciding run, and the section markers (0 of 18 marked; label breaks stand in) |
| 15. Feature contribution study (owner, 2026-12-09) | **Built (§4.28):** every predictor, including the cycle choice and the table restored from their C++ in a harness-only build, scored window by window with PL; win map, error correlation, oracle and causal ceilings, marginal contributions, stability and repeatability. **Run 2026-12-10 (§9, tracker-study 48525792310; host-harness screening):** K_snare is the best fixed feature (+0.080 over the fold); the causal choice reaches +0.330 against K_snare's +0.316 and the hindsight oracle's +0.417; snare D has the most independent errors; the restored cycle choice and table add little over S3's 1x and are weakest at re-entry. No combination decided. **Group marginals (2026-12-11, §9, tracker-study 48719646237):** the snare family (`K_snare`, `sfold_snareD` and the snare memory forms) costs the most to remove (+0.024 hindsight, +0.014 causal) and is the best family alone (causal +0.311 against every family's +0.329); next the period family (+0.011 / +0.008, mostly `fold_vote`) and the kick events and K (+0.009 / +0.004). The fold, onsets, restored and S3 kick memory families are covered by the rest (≤ 0.004). `fold_vote`'s series now comes from the C++ (#455) |
| Copilot audit fixes (2026-12-08; #418–#422, #426) | Done. No detector, picker or gate changed. The fixes to the reported-only signals (#421) and to the studies (#422) moved 3 of the 75 sub-frame noise values (all on reggaeton-fuego-lento, #426); the committed snare weights, phase 2's deltas and the trust maps are unchanged |

**Next (2026-12-09), in order:**
1. ~~**Pattern lock parity on every review**~~ **Done 2026-12-09:** a cycle starting before its predecessor was a firmware bug, fixed in #431; the scorer reads cycles in report order, as T3 does (§4.26, #432). Parity passes on all 18 (tracker-study 48473806460).
2. **The first pattern-lock measurement (§4.26, "First use"):** the provisional run is done (§9, tracker-study 48470392011; numbers only). The deciding run follows once the owner's minor flags are pinned: the rows §4.26 pre-registers, on the 18 reviews.
3. ~~**Refit the trust maps on the 18 reviews**~~ **Done 2026-12-09 (§9, tracker-study 48484645633):** neither refit decides the per-track AUROC row (the T3-label refit −0.015 PL_f, Holm 0.22; the PL-label refit +0.009, Holm 0.72). The compiled maps stay, and the PL-label refit is kept as a candidate: it helps strongly on dubstep (0.52 → 0.79), the one track where the compiled Q can't see the lock. Nothing on the chip changed.
4. ~~**Item 8, the period, judged by PL**~~ **Done 2026-12-09 (§9, tracker-study 48482854818):** no variant decides its row. Folding on S1's lock: +0.011 PL_f (Holm 0.44), with family flips cut from 43 to 16 a minute. S1 at its own multiple: +0.003. The kick+snare vote: −0.001. S1 helps most on the flipping tracks (+0.015) and does nothing for the two stably wrong ones: a lock in the wrong family stays wrong. 4c stays unproposed; S1 stays a row for the combination study (§4.28).
5. ~~**Re-judge the snare memory by PL**~~ **Done 2026-12-11 (§9, "The snare memory by PL and the group marginals", tracker-study 48719646237; host-harness screening).** Pre-registered 2026-12-10 (§4.28): primary rows `cc_snareD − cc_high` and `(1x ∪ cc_snareD) − 1x`, Holm within each reading, both readings must decide. Neither passes: +0.005 (Holm 0.91) and −0.012 (Holm 0.77) PL_f. The T3s gain over the high band disappears under PL, and the snare forms re-lock slowly after breaks (τ 24–28 s). The snare events earn their place through the fold's rule (`K_snare`, `sfold_snareD`), not a separate memory. No port.
6. ~~**4b, slot-cache seeding**~~ **Offline what-if done 2026-12-09 (§9, tracker-study 48488757107):** it doesn't clear its bar. No seed falls in the 15 s after any of the 9 label breaks, because S3 freezes through them rather than forgetting. Over the whole tracks the cache seeds 18 times on 7 tracks and is cleared 55 times by S1's switches. Not ported; 4b stays a design. The Python what-if is retired under the owner's one-implementation rule: it is kept at tag `whatif-4b-slot-seed-2026-12-09`, and a return would be built in the C++.
7. **The pattern lock signal for the LEDs (§4.27, owner 2026-12-09):** measured on the host (§9, 2026-12-09). K, K_freeze and K_snare are a gain over the fold; every candidate fails the spread guard. Ported to both chips with all four variants switchable, reported only (#443). **Measured on the box's chips 2026-12-10** (§9, "The pattern lock signal on the box's chips"; job `0411d2d3e88d`, 144 runs): every variant is above chance on both chips, and K_snare leads K (S3 +0.057, both readings decide; nRF52840 +0.024, within noise). **Against the chip's fold, 2026-12-11** (§9, "The pattern lock signal against the chip's fold"; blinky-firmware#454's cycle record, job `758ea1d5a889`, 144 runs): no variant is a gain over the fold on either chip. K_snare is ahead within noise (S3 +0.036, nRF52840 +0.027 at h = 1, the same at h = 2 and 4). K_snare's lead over K holds (S3 +0.079, decided; nRF52840 +0.016, within noise), so it is the candidate. Its phase 4 conditions read:
   - 1, gain over the fold on both readings: not met on either chip.
   - 2, spread within the fold's + 0.01: met on the S3, not met on the nRF52840 (0.0340 against 0.0337).
   - 3, flips within the fold's + 1 per minute: met on both.
   - 4, `frames_late` 0 and `overrun_growth` 0 with the spectral frame's mean time (`frameUs`, worst 5 s window) ≤ 12 ms: met on both (worst 8.2 ms nRF52840, 4.4 ms S3).

   **The proposal doesn't go to the owner, and the LEDs don't read the signal.** **Run again 2026-12-15** (§9, "The pattern lock signal against the chip's fold, again"; job `cf06099820de`, with the mics at a clean level and today's K_snare): K_snare +0.082 (nRF52840) and +0.091 (S3) over the fold, within noise on both (Holm 0.65 and 0.46), so condition 1 still fails and the proposal still doesn't go. ~~**Next:** find where the signal loses to the fold, track by track~~ **Done 2026-12-11** (§9, "Where the signal loses to the fold, track by track"; blinky-firmware#463, run 48826524811). The signal predicts less and more precisely than the fold. It loses mainly through missed anchors where its chip's events are thin, most of all on the nRF52840. Narrower causes are two peaks in one match window (trance-goa on the S3) and repeating off-beats that aren't anchors. The nRF52840 hears 29% fewer transients than the S3 on all 18 tracks, and loses kicks in its detection decision, not its level. K_snare's lock passes §4.27's validity rule on both chips. A lock-based switch to the fold doesn't help (exploratory). **Next, in order:**
   - **a. The chips' onset decisions on music.** The nRF52840 detects 16% of dubstep's kicks against the S3's 97%, at 0.89 of the S3's flux at the kicks, and both chips detect every synthetic kick. The host harness (the shared code on clean audio) sits between them, at 0.58 (§9), so both front ends move the decision, in opposite directions. **The hypothesis to test first:** the flux picker's delta is absolute, 8.0 SuperFlux units above the 100 ms mean (`FluxOnsetDetector::DELTA_DEFAULT`, `OnsetDetector.h`), so it reads each front end's scale. Kicks that are borderline on clean audio would then pass on the hotter, noisier S3 and fail on the nRF52840, whose flux is about 13–15% lower. **The test:** stream the picker's SuperFlux and its mean (reported only), then read them at the human kicks and between them, on one run of each chip, beside the host's on the same span. If the kicks sit at the delta and the chips' scales differ, the remedy is a picker that doesn't depend on scale. That is a design question for the published peak pickers (research first), not a per-chip tuning. **The reading, fixed before any `pkf` data (2026-12-11):**
     - **Data:** one pattern-lock job on the box (K_snare, one run, every complete review) on the staging commit with `pkf` (blinky-firmware#466), scored in CI by `chip_pattern_lock.py` (#468: `input.<chip>.margin`, `margin_verdict`). The staging quality suite keeps no raw captures, so it can't carry the reading.
     - **Per human kick** after the warm-up, on each chip: the largest `pkf` odf within −20 to +80 ms of the kick, at the run's measured lag, and the mean beside it. The kick's margin is r = (odf − mean) / 8 (the delta; the pattern bias is left out, since §9 found it at most 1.10 at the kicks on either chip). Beside it: whether the chip detected the kick (kickR50's rule), and the median odf between the hits.
     - **Rows per chip and track:** the median odf at the kicks; the median between the hits; the share of kicks with r ≥ 1; the share with 0.5 ≤ r < 1 (the near misses).
     - **The hypothesis holds when both of these do:**
       - (i) on at least 5 of the 7 tracks where the chips' kick recall differs by more than 0.15 (run 48826524811's input table: dubstep, trap, techno-dub, dnb-energetic, minimal-emotion, techno-machine, and techno-minimal-01, where the S3 is lower), the chip with the lower recall has the larger share of near misses;
       - (ii) the nRF52840's median odf at the kicks is below the S3's on at least 14 of the 18 tracks.

       Otherwise the scale isn't the cause, and the next reading is the ODF's shape: the max rule and the gap at the kicks.
     - **Diagnostics only:** no verdict on any variant or the fold. A host row on the same spans (the tracker harness's own picker values) is added if the chip rows leave the question open. This is input work: by §9 the input limits the chip, and it moves every variant and the fold at once.
     - **Result (2026-12-11; §9, "The picker's margin at the kicks"): the hypothesis holds.** (i) 7 of 7, (ii) 18 of 18. The floor between the hits is the same on both chips, though, so this is the kicks' contrast, not a uniform gain. **Next:** a scale-free peak picker, researched first from the published pickers (`ONSET_DETECTION_LITERATURE_2026_05_02.md` and beyond), with its test fixed before any measurement. It is input work, so it moves every variant and the fold at once.
     - **The screen (2026-12-11; exploratory, decides nothing):** every ODF peak in job 6079eb96cec0's captures, one threshold per rule shared by both chips and all tracks, each rule matched to the fixed delta's rate of peaks that are neither kick nor snare (2.8/s). Kick recall, S3 / nRF52840: the fixed 8: 0.92 / 0.78; a ratio to the 100 ms mean: 0.86 / 0.82; aubio's median + α·mean: 0.87 / 0.83; a share of a decaying peak over seconds: 0.87–0.90 / 0.88–0.90. So §9's guess that a threshold relative to the 100 ms mean would close most of the gap was wrong: the slower level closes it. Time constants of 1–16 s and floors of 1–4 all read alike. The cost: the drum F is flat on the nRF52840 (techno-deep-ambience and trance-party lose about 0.15, dubstep gains 0.4), and the S3 loses quiet snares on techno-dub and techno-machine.
     - **The design (`blinky-things/audio/OnsetPeakLevel.h`):** δ = max(4.5, 0.215·v), v the largest ODF step so far with a 4 s decay, in place of the fixed 8; Böck's mean, max and gap rules, and the pattern bias as a factor on δ, stay. Glover, Lazzarini & Timoney (EURASIP JASP 2011:68, eq. 1–2) add w·v to a causal threshold and advise updating it with the dynamic level; the decaying peak is adaptive whitening's update (Stowell & Plumbley 2007, read through aubio's code). The floor is the lowest δ that steady noise crosses less than once in 10 minutes (host harness, 160 minutes of white and pink noise at −90 and −60 dBFS). The weight is the matched one above (0.209–0.221 leaving out any one track).
     - **The deciding test, fixed before its data (2026-12-11):** two pattern-lock jobs on the box back to back (K_snare, two runs, all 18 complete reviews, both chips): the old picker on staging 62847d99, the new one on its PR's build, before it merges. Scored by `chip_pattern_lock.py --baseline` (`picker_verdict`), new minus old, per track.
       - **Adopt** when the nRF52840's kickR50 rises (two-sided sign-flip p ≤ 0.05), and on both chips the mean change is at least −0.02 for drum F, for the fold's PL and for K_snare's PL (h = 1, the mean of both readings), and at least −0.05 for kickR50 and snareR50. The usual `Hardware test (PR)` gates apply as well.
       - **Otherwise** it isn't merged, and the next reading is the front end's kick contrast (§9, point 2).
       - The weight was set on the same 18 tracks, so this tests the chips' real behaviour on fresh captures, not new music.
       - The old picker's job is also 7b's first measurement (its build has one prediction per match window), read against job 758ea1d5a889 as a description only.
     - **Result (2026-12-12; §9, "The picker's delta from the ODF's recent peaks"): the rule says adopt.** The nRF52840's kickR50 +0.098, no guard broken on either chip. The host corpus gate's on-drum floor blocked it (0.499 against 0.51); the loss was traced before the floor moved (§9, "Where the on-drum share went").
     - **Closed 2026-12-13 (§9, "The box played too loud"):** the gap between the chips was the rig. The box overloaded both mics, and the S3's distortion read as stronger kicks. At a level neither clips at, the chips agree.
     - **The floor, closed 2026-12-13 (§9, "The picker's floor"):** dubstep's and trap's missed kicks sit under the fixed floor. Lowering it doesn't change the pattern lock, so it stays.
   - **b. One prediction per match window:** in the signal's peak rule, two peaks closer than PL's tolerance keep the higher one. It is a C++ change with tests; trance-goa on the S3 is its only large case, so it is measured with the next box run, not alone. **Built 2026-12-11** (`PatternLockSignal::oneMatchWindow`, the signal's bins only; the fold, the reference, keeps the chip's own rule): greedy from the highest, the later of two equal, across the cycle's end; exactly 50 ms apart both stay. Known answers and mutants 14–16 in `test_pattern_lock_signal.cpp`. **Measured 2026-12-12** (§9, the same section): it fixes trance-goa on the S3; the means barely move.
   - **c. Repeating off-beats that aren't anchors** (afrobeat on the nRF52840) are the north star's question for the owner, not a defect to fix by default.
   - **d. The chips' K_snare against the host's (open):** K_snare loses about 0.07 PL between the host and both chips on the same seconds, and the fold nothing (§9, "Where the chips' pattern lock falls short"). Compare the kick and snare D events themselves, host against chip, on the five tracks that lose most, before changing anything.
     - **Compared 2026-12-13 (§9, "The events behind the gap"):** on the chips the kick events fire on bass notes, the snare score sits low, and the kick check confirms half as many real kicks as on the host. Fixing the first alone, a kick delta that follows the bass flux's peaks, gained +0.060 on the host and nothing on the chips (#492, not adopted).
     - **Closed for the snare score 2026-12-13 (§9, "The host on the chips' own mics"):** run on the chips' mic recordings, the host gives the chips' K_snare (per-track correlation 0.96 and 0.97), so the gap is mostly the sound. The snare cut-off goes from 0.30 to 0.05: K_snare +0.028 on the nRF52840 and +0.034 on the S3, adopted (#499).
     - **Closed for the kick events 2026-12-14 (§9, "The kick events leave the lock signal"):** no cut-off of the kick check helps, and K_snare without any kick events does better on both chips (+0.024 and +0.035), adopted. Its lock is checked against kicks and snare events together.
     - **What limits it now, found 2026-12-14 (§9, "What limits K_snare now"):** the cycle's length. On 5 of the 18 tracks half or more of the tracker's cycles are none of ½, 1, 2 or 4 beats. Better hits can add at most 0.08, and two better detectors added almost nothing. The period lock (S1) as the cycle adds +0.002, S2's vote loses 0.022.
     - **Closed 2026-12-14:** choosing better among the tracker's own period candidates. A perfect choice is worth about +0.04; S1's lock, S2's vote and the events' own repetition (with and without a margin) all miss the rule (§9).
     - **Recall and a bar, found 2026-12-14 (§9, "Recall and a bar-long memory, together"):** the two limits are one. Missed hits cost the pattern lock only on a bar-long memory, and a bar-long memory pays only with more of the hits: with the refitted hit score on the true bar, +0.10 over K_snare on common windows. The pattern lock score favours longer cycles; comparisons across cycle lengths now use common windows.
     - **The hit score's soft fold, 2026-12-14 (§9, "The hit score's soft fold"): not adopted.** A beat-or-bar chooser missed (+0.006). Folding every scored candidate weighted by a refitted hit score over the bar met its screen (+0.043 on common windows; a leak in the screen's reading was found and removed first). Built in C++ as `K_soft` (#507), it gave +0.026 on the tracker's cycles, under the +0.03 rule, so there was no chip job. The port is faithful; the gain was the scoring window.
     - **Closed 2026-12-15 (§9, "A check that favours neither"): K_snare stays.** A per-track choice between K_snare and K_soft checked each variant against its own fold's evidence, chance-corrected: +0.027 over K_snare, under the +0.03 rule. It picks the right side on most tracks, but the gain it can reach on these recordings is K_soft's own.
8. **The combination stage (owner, 2026-12-09). Done 2026-12-12 (§4.29, §9 "The evidence vote"): an evidence vote of kicks, snares, onsets and the fold didn't beat `K_snare`, so `K_snare` alone is the answer and nothing was merged. The brief, as it stood:** once the aspects above are complete, compare what each feature contributes to the whole with the contribution study (§4.28, item 15; `contribution_study.py`, tracker-study `contribution`). New variants plug in as one `@feature` function each. No feature is dropped on its mean. The first results are in §9 ("The feature contribution study on the 18 reviews", 2026-12-10): start from its win map, error correlation and ceilings, and add group marginals (whole families removed at once), since near-duplicates hide each other in the leave-one-out marginals. **The group marginals are done (2026-12-11, §9):** the snare family carries the most, then the period vote's family and the kick events with K; the fold variants, onsets, S3's kick memory and the restored structures are covered by the rest. `fold_vote`'s series now comes from the chip's C++ (`--vote-dump`), not the mirror. **What the combination stage still needs:** a label-free choice (the causal rule reads past labels; the chips' own lock flag per variant is the obvious input), the chips' masks as the data source (§4.27's box runs, with the fold row now streamed, #454), and a chip form for each candidate it keeps (§9 lists what each needs: `sfold_snareD` is one more lock-signal variant; `fold_vote` needs the vote's family in the chip's decision path).

Also done on 2026-12-04, outside the numbered list: the proportional vote bar (owner's decision, §6), R6 raised to 4 KB (owner's decision, §1), the human grid fixed (`track_grid`, corpus #57, §9), and the late-frame diagnostics on the chips (#271). The loose ends found along the way are in §10, item 7.

Ranked by what each adds to pattern prediction (T3, T3s), from §9's findings, revised 2026-12-04 with the pattern-recognition research and the owner's answers. All reported only or offline until a phase 4 step is approved. Every item is built and tested at every layer that applies before anything is measured with it (R9).

1. **Close the test gaps** (done 2026-12-04: #249–#253, #255, #256, #262, #272). The RhythmSignals units, firmware L2 and L3 against the independent references, and the scorer faults found on 2026-12-04. It came first because a measurement made with an untested tool is not a result (R9).
2. **Re-run every study on all complete reviews** (done 2026-12-04, §9: 15 reviews, T3 as the headline). trance-infected-vibes, afrobeat-feelgood-groove, techno-minimal-01 and techno-minimal-emotion joined; the studies take whatever is complete at run time.
3. **D4: where pattern prediction is lost** (was 2). Oracle substitution, as D1: give the tracker the human period and phase (from `track_grid`) and score T3 (the pattern-content ceiling with today's evidence); give it the human pattern at its own period and phase (the timing loss). Phase 1 says timing dominates (T3 0.74 with the phase stable, 0.41 without); D4 measures it per track and says where to invest. Done 2026-12-04, and confirmed unchanged by the re-run (§9): neither loss dominates overall, and it splits per track (timing on 4, pattern on 4, neither on 6). So its decision rule leaves items 6–8 in their order. On the tracker's own cycles (2026-12-06, §9) amapiano moves from neither to mixed; neither loss dominates overall, and the order stands.
4. **M1, M2 and M3: the label-only measurements** (done 2026-12-04, §9: #279, #281; M1's phrase part waits for item 11). The §6 extensions (horizons, ±30 ms, Brier) are built and tested with them. Their decision rules, applied as proposals for the owner (§9): the two-bar memory's rule is met (two tracks), the pumping index's is met on the pad band (12 of 14 tracks, but not on two of the three moving-bass tracks it was for), the swing slots' is not.
5. **The hi-hat grid as period evidence** (new; §4.16; owner answer 4). Judged by T3 and T3s through the harness-only what-if, with T1 as the diagnostic. **Measured 2026-12-06 (§9): the bar is missed by H1, H2 and both, at every horizon.** The tatum flags wrong periods (T1 votes) and lifts T1, but not T3: the fold's evidence, not the period's family, limits the pattern there.
6. **Snares in the pattern** (was 3). The snare score (snare stage D, reported only) gives the tracker snare evidence; then a snare section memory beside S3's kicks and T3s. Phase 0: snares repeat as much as kicks. **Approved 2026-12-05; design and test plan: `SNARE_DETECTION_RESEARCH_2026_12.md` §9.** In brief: the raw score (sound) is reported for every un-biased candidate, and role evidence comes only from a snare memory downstream of the timbre events, reported separately (the score fires on lone claps, §9 below). The full score goes on the ESP32-S3; the nRF52840 gets a variant trimmed by measured impact under R6, with the kick evidence taking priority. The memory forms (S3's 1×, the table, the cycle choice) are measured first on the chip's own snare events against the perfect-evidence T3s already in §9.
7. **Phase stability (4f)** (was 4). The overshoot after a kick displacement (A7) and the unstable-phase windows are pattern-prediction loss directly. Its design candidate is the pattern-template phase filter (§4.17), built as a shadow phase beside today's and scored on T2 and T3 before 4f is proposed.
8. **The period, judged by T3** (was 5). S1 and the kick + snare vote are kept or dropped by what they do to T3, not T1. On dubstep and dnb-energetic the question is whether the held period folds a predictable pattern. Item 5's result feeds this one. The re-measure bounds what S1's family flips can add to T3 at about +0.03 on the mean (§9, phase 2), so the cycle length (item 9) is the larger question.
9. **Predict over a bar-length cycle where that predicts better** (new, 2026-12-04; reported only; **next, ahead of item 5, by the owner's choice on 2026-12-04**, see below). **Removed 2026-12-08 (#402), with the pattern-sequence table.** Designed in §4.24 with its full test plan. **Built 2026-12-05 (#294), reported only; its L5 (§9) misses the proposed bar:** chosen against today's multiple −0.009 on the mean T3 at h = 1 (up on trap +0.076, techno-machine +0.024, dnb-energetic +0.017; down by more than 0.02 on trance-party, techno-dub, trance-infected and amapiano). The fixed bar, an oracle, is flat too (+0.004). On the chip's kick evidence the longer cycles fold the bass-note events better without predicting the human kicks better; with perfect snare evidence the same choice doubles T3s (0.20 → 0.41). So the kick gain waits on item 10's evidence, and item 6's snare memory should choose its cycle this way.
   - **Why:** the tracker's cycle is about a beat most of the time (§4.7). D4's re-measure confirmed the cycle length as a third loss. At the human grid, a 4-beat bar predicts better than the tracker's multiple on 10 of 15 tracks (trap 0.36 → 0.67, techno-machine 0.52 → 0.80) and worse on 4 (trance-party −0.18, techno-dub −0.12; fewer bar-long epochs fit the fold's buffer).
   - **So the choice can't be a fixed bar:** it is made causally, per track or section, by which cycle has been predicting better. It moves no period that the LEDs or the bias use.
   - It sits beside item 8: both decide the cycle the pattern is held on. It decides what item 10's two-bar memory means (§4.18).
   - **The two-cycle memory's L5 (2026-12-04, §9) says item 9 should come next for kicks.** M1's two-bar gain (+0.35, +0.47 F at the human bar) needs a bar-length cycle, and the chip doesn't hold one on either track.
10. **Section memory that predicts** (was 6; S3's bins lose to the fold on 11 of 15 tracks because their evidence is bass events): better kick evidence (§4.25, a percussive confirmation of each kick event: the verifier's kick-against-bass half, `ONSET_VERIFIER_DESIGN_2026_12.md`; next, by the owner's choice on 2026-12-05) and 4b's slot-cache seeding. Two new parts, each only if its measurement says so:
   - the pumping score as kick evidence (§4.19), if M3 separates kicks from bass notes;
   - the two-bar memory (§4.18), if M1 shows multi-bar gains. It depends on which cycle S3 follows (§4.7, §10, item 9). **Built 2026-12-04 as form (b), the pattern-sequence table, reported only (#287).** Its L5 (§9) misses the bar: on M1's two tracks the chip holds a beat (dubstep, 94% of cycles) or two beats (dnb-energetic, 75%), not two bars. Chosen against 1× it gains +0.010 and 0.000 there, and loses 0.035 and 0.034 on techno-minimal-emotion and trance-infected. It stays reported only. Its kick gain waits on item 9. With perfect snare evidence at the chip's cycles, the table predicts snares far better than 1× (T3s 0.21 → 0.44 on the mean), which bears on item 6.
11. **Section truth** (new; §4.20; owner answer 3). Markers in the drum reviewer and seed markers (both done), then the owner's corrections on the 18 test tracks. It runs in parallel in blinky_time, and is a prerequisite for item 12 and for M1's phrase part.
12. **Phrase position, multi-cue bar voting, breakdown and drop events** (new; §4.21; owner answer 2: low priority, after item 11).
13. **Swing-aware slots** (new; §4.22), only if M2 finds a track above about 25 ms.
14. **Pattern lock score** (new, 2026-12-08; §4.26; the owner's north star: "whatever gets us to locking in with musical repetition to build visual scenes with is our true goal"). A scorer change, offline: the human kicks and snares as timing anchors, not classes, scored above chance, with re-lock time after breaks and the section entries' hit rate. Built and tested 2026-12-08 (#407–#417); parity passes on all 18 reviews and the provisional measurement is in §9 (2026-12-09; table above). Its first use re-scores the fold, S3's 1× and the fold's rule on the kick, full-band and snare events.

**Order of work (owner, 2026-12-04): item 9 comes next, ahead of item 5 (the hi-hat grid).** The numbers stay, so references to them hold. Why:
- **The two-bar memory (#287, §4.18) can't show M1's gain on the chip** because the tracker holds a cycle about a beat long: on dubstep a beat on 94% of cycles, on dnb-energetic two beats on 75%. A two-cycle memory there spans two or four beats, not two bars, so M1's +0.35 and +0.47 F at the human bar can't appear (§9, "The two-cycle memory, form (b)").
- **A bar beat the tracker's multiple on 10 of 15 tracks** at the human grid (D4, §9). The cycle length is a measured loss on most tracks, while the hat grid (item 5) is a period signal whose gain is unmeasured.

**After item 9 (2026-12-05):** item 5 (the hi-hat grid) was next, as the owner ordered. Item 9's L5 adds weight to item 10's better kick evidence, since both the cycle choice and the two-cycle table are limited by it.

**Order of work (owner, 2026-12-05): better kick input comes next, ahead of item 5.** The kick evidence of item 10 (§4.25) goes first. S3's memory, the pattern-sequence table and the cycle choice each work with perfect evidence (T3s 0.21 → 0.41 with the human snares), and on the chip each is limited by kick events that count bass notes as kicks. The verifier's other half, drum hits against hats in the picker (`ONSET_VERIFIER_DESIGN_2026_12.md`), is unchanged and not part of this step.

**After item 10's kick evidence (2026-12-05):** built, tested at every layer and measured (§4.25, §9). It stays reported only: as a filter it gains on the bass-note tracks and loses as much where the events were already kicks. Next is the owner's call: a label-free, causal choice between the event streams (offline what-if first), or item 5 as ordered before.

**After the label-free choice (2026-12-06):** the owner chose the offline study (research §3). Its gated slot-confirmation variant clears the bar, the first label-free route here to do so (§9). The kick evidence itself stays reported only. **The reported-only port was asked for and stopped on the nRF52840:** its shadow memory measures 5348–5524 B of `rsBytes` (4432–4608 B for the 1× alone) against R6's 4096 B (#334). **The owner then chose the gate in S3 itself, no shadow** (2026-12-06): built on both chips (#338), measured on the chip's path (§9, "The kick gate on the chip"). Next is item 5 (the hi-hat grid), as ordered before.

Items 6, 7, 8 and 10 (were 3–6) keep their order among themselves. They move down only because new items go above them: the test gaps and the re-run as the owner's "test before measuring", and M1–M3 and the hat grid as the owner's ordering (2026-12-04).

**The re-measure (2026-12-04) changes no ranking.** D4's split is unchanged (timing 4, pattern 4, neither 6), so its decision rule keeps the order. It adds one item: item 9, inserted beside item 8 because D4 confirmed the cycle length as a loss.

**Deferred, not planned** (§4.23): the S3 rhythm network and the offline teachers (owner answer 1), the chord-change score and the crash at phrase starts.

### Phase 4: influence, one owner-approved step at a time

Each step sits behind a setting. It must pass L7 on its own target, with no regression on the tempo gate, phase excess, drum F on the reviews, `repS`, `frames_late` or cost.

| Step | Change | Target | Notes |
|---|---|---|---|
| **4a** | Generators gate beat-synced effects on **Q** instead of `rhythmStrength` | Beat effects only where T1/T3 pass | **Parked (owner, 2026-12-03: LEDs wait).** Built behind `beatgatetrust` (off). On the chips: small gain on the nRF, a loss on the S3 (Q depends on the mic) |
| **4b** | Slot cache: no confidence boost on recall; recall seeds S3 at `n₀ = 2`; reset on a lock change; save gate on Q | PL in the 15 s after label breaks and τ (pre-registered below, 2026-12-09); no self-reinforcement | The decrease bug was fixed separately (#384). Offline what-if first (below) |
| **4c** | S1 controls the period | Flips per minute, T1, T2, T3 | Needs phase 2's flipping and stably-wrong results |
| **4d** | Pattern bias gated or scaled by Q (and, later, shaped by `p_b`), bounded, a strong onset overrides | T4 precision without recall loss | Moves earlier if D2 shows harm on low-T3 tracks |
| **4e** | The verifier as a vote | Its design doc's gates | Only if its shadow numbers earn it |
| **4f** | Phase correction weighted by S5 (a B-Keeper-style accuracy gate), with a bounded gain | T2, T3 | Closed loop L7: needs a stability test (a step displacement on A7 must settle without oscillation within 4 cycles). Design candidate: the phase filter (§4.17), run beside today's phase first (loop L8) |
| **4g** | Fold the accent at the fractional period (`plpPeriodF_`), not the integer one | The accent residual on synthetic tempos (§9, D3 follow-up) falls to within one frame at every tempo; T2, T3 on the reviews | A correctness bug in a proven path, confirmed at correlation 0.95: the cheapest real improvement phase 2 found |

#### 4b, slot-cache seeding: the offline what-if (§7 Next item 6; designed and pre-registered 2026-12-09, before any number)

**Retired 2026-12-09, after its measurement (owner: one implementation of chip logic, the C++, with no Python reference or mirror copies).** The Python what-if below (a slot cache in the mirror `rhythm_signals_ref`, its reference `slot_seed_ref.py`, `slot_seed_whatif.py`, `slot_seed_study.py` and their tests) was not merged. It is kept for provenance at tag `whatif-4b-slot-seed-2026-12-09` (`a3886ea`, the measured commit). If 4b returns, it is built in RhythmSignals' C++ behind a harness switch, with host-built C++ known answers (`tests/unit/`), harness invariants, mutants, L4, L6 and `Hardware test (PR)`.

**The design (4b's four rules, made concrete):**
- **Where:** beside S3 in RhythmSignals' mirror (`rhythm_signals_ref.SlotSeed`, off unless enabled), since the cache's only write is now S3's counts. The keys stay today's (`AudioTracker::checkPatternSlots`): the pattern at the cycle start resampled to 16 bins, cosine similarity, recall over 0.70, a new slot under 0.40, reinforcement at 0.15, 4 slots by LRU. A check runs every 4th cycle call (today: every 4 beats behind `plpConfidence_ > 0.1`; the confidence gate goes with the boost).
- **No confidence boost on recall.** Nothing reads the cache but S3.
- **Save gate on Q:** a slot opens or is reinforced only with Q ≥ 0.462 (the Q where Fire's 0.5 opens under `trustToGate`). Each slot carries S3's posterior per bin at its last save, written only when S3 holds at least N₀ cycles per bin on average and no seed was written at that check.
- **Recall seeds S3 at N₀ = 2:** at a recall (the best slot over 0.70 isn't the active one, today's rule) or when the active slot matches over 0.70 after S3 was weakened since the last check (reset, or a novelty quarter: §4.13's "4b: consult"), S3's counts become the slot's posterior at 2 cycles per bin (**replace**). A pre-registered second variant adds them instead (**add**). Saved bins of 2 or 4 times today's count (or a half or a quarter) are tiled or averaged (S3's remap rule); any other count gives no seed.
- **Reset on a lock change:** every slot clears when S1 switches.
- **Templates seed nothing.** They are 4/4 shapes, and the owner's rule is to detect, never assume 4/4 (2026-12-07).

**Why offline is exact:** the cache writes only S3's counts. Nothing in the tracker reads S3: it feeds repPred, Q and S1's re-open, all inside RhythmSignals, which the mirror replays in full from the chip's signals trace. With the cache off, the replay must equal the chip's `--s3-dump` bin for bin on every track, and the study stops if it doesn't.

**Expected: small at the label breaks.** S3 freezes rather than forgets through a gap of up to 32 s (2 s to freeze, 30 s to reset), and a lock change clears the slots. So a seed at a break needs S3 weakened in the gap, or another section's slot active. The secondary row "15 s after each seed" reads 4b where it acts.

**Test plan (every layer before the number, R9):**
- **L0:** the constants are the chip's (`AudioTracker.h`, `trustToGate`); resampling and cosine known answers.
- **L1** (`test_slot_seed.py`): A, B, A recalls A and seeds its posterior (the 1x then reads A's peaks); the same slot seeds only after S3 was weakened; the save gate is Q (NaN saves nothing); a lock change clears; a weak S3 saves no posterior, and a seed isn't saved back; bin counts tile, average or refuse; add halves at the ceiling. The mirror equals the reference (`slot_seed_ref.py`, written from this section in double precision) decision for decision on random check sequences in both modes. **Mutants** in the reference (each must disagree): recall at 0.95, no lock reset, a seed on every match, no Q gate.
- **L2, L4** (`test_slot_seed_harness.py`: ABA, A3, A1): with the cache off, S3 equals the chip's dump at every cycle call, every traced output equals the mirror's, and the what-if's 1x is `pattern_lock_study`'s. With it on, every check equals the reference on the chip's own inputs, a replace seed writes 2 cycles per bin, and the seeded 1x equals today's until the first seed. A3: no seed after the return unless S3 was weakened in the breakdown. T3 after each section start is reported.
- **L3, L6:** after a pass only (the reported-only port).

**L5, the deciding measurement (`slot_seed_study.py`, tracker-study mode `slot_seed`):** every complete review at the run (18 at corpus 91fcacb). The seeded 1x is set against today's 1x (the same replay with the cache off), on the label clock at the kick events' known lag.
- **Primary rows (per variant, Holm over the 2 variants per row; the unit is the label break, a gap of at least 6 s between human kicks):**
  - **PL15_f, PL15_u:** §4.26's PL at h = 1 over the windows in the 15 s after the break, seeded minus today's (`pair_micro`). Gain or loss only when both readings decide.
  - **τ:** the re-lock time at the break (K = 3, capped), seeded minus today's.
- **Secondary (BH q, never deciding):** the same rows per track; the whole-track PL at h = 1, 2 and 4; the lock share; the entry hit; PL in the 15 s after each seed.
- **Reported:** every break's row, every seed, and the cache's actions per track.
- **The bar:** a variant clears it with a PL15 gain and τ not slower (Holm), and no whole-track PL loss at BH q ≤ 0.05. A pass leads to a reported-only port to both chips (L3 parity, L4 byte-identical off, L6, `Hardware test (PR)`) and a phase 4 proposal; device behaviour is the owner's switch. Without a pass, 4b stays a design and the per-break rows say where it would act.

## 8. Costs (nRF52840, the tighter chip)

| Item | RAM | CPU |
|---|---|---|
| Kick-event picker (§4.4) | ~32 B | O(1) per frame |
| S1 supervisor | ~24 B | O(1) per decision |
| S2 agreement | ~70 B | O(1) per event, O(3) per decision |
| S3 section memory | ~550 B | O(≤ 132) per cycle, < 0.5 ms |
| S5 synchrony | 12 B (built 2026-12-24) | O(bins × 3) per kick event |
| S4 novelty | ~8 B | O(1) per cycle |
| Fold peakiness | 4 B | O(len) per analysis |
| **Total** | **≈ 0.7 KB** (about 10 LEDs of the ~420 ceiling) | well under 0.1 ms per frame on average |

The diagnostics (D1–D3) and the synthetic fixture are host-only and cost nothing on devices.

**Measured on the chips (L6, 2026-12-04), within R6's 4 KB** (over the 1 KB R6 had until the owner raised it the same day):
- The ported `RhythmSignals` held **1412 B** of state (`rsBytes` in `json info`), twice the 0.7 KB estimated above. It was about 1.38 KB at phase 3, before the high band. At 71 B per LED it costs about 20 LEDs of the nRF52840's ~420.
- Its time per spectral frame (`rsUs`, the mean of the worst 5 s window) is 84–118 µs: the box's hardware checks, both chips, idle and with the response stimulus.
  - The estimate above was "well under 0.1 ms"; R6's budget is "well under 0.2 ms".
  - The ESP32-S3's worst single frame (`rsMaxUs`) read 282 µs while idle.
- No action needed: the owner raised R6 to 4 KB of total rhythm state on 2026-12-04. The nRF52840's worst frame under music is recorded by blinky_time's hardware checks since blinky_time#566.

**The 2026-12-04 parity fixes** (§4.5–§4.7). Measured as `sizeof(RhythmSignals)` on the host, whose layout gives the nRF52840's 1412 B:
- **RAM: 1412 → 1480 B, +68 B** (about one LED of the ~420).
  - Event rings: 2 × 96 uint16 frames, 388 B with their counts, against 336 B for the old 32 + 48 uint32 rings.
  - Plus the last kick's and last frame's full frames and S1's run start, 12 B.
  - Why 96, not the 8 s at the picker's ceiling (one event per 3 frames: 167 per ring, 668 B): no corpus track averages over 6.8 kick events a second, 12 a second is 16th notes at 180 BPM, and past it the vote reads the newest 96 by definition on both sides.
- **CPU, derived, not measured (L6 measures it):**
  - **S2's source votes** read about 31 more ACF lags per source per decision (the odd lags and lag 80; pass 1 already reads the even ones). That is about 93 table reads with a soft-float double each, roughly 0.2–0.4 ms in the decision's snapshot frame, every 100 ms (about 0.05 ms a frame on average). It is not in `rsUs`: the reads are in the tracker's ACF stage, gated on the signals being on.
  - **The event votes** walk up to 192 events twice per decision instead of 80 once: a few µs.
**New candidates from the pattern-recognition research** (research §4.1; *derived* estimates, not measured):

| Item | RAM | CPU |
|---|---|---|
| Hi-hat (tatum) grid (§4.16) | 0.3–0.6 KB (int16 history); as designed ≈ 1.22 KB; **built (2026-12-24): 1032 B measured** (the 4.1 s Q24 ring; no lag table: each lag summed from scratch at a decision) | one ring write per frame; at each decision about 25–35 lag sums of up to 252 int64 MACs (L6 measures it, stage `rsStageUs` 8) |
| Phase filter (§4.17) | ≈ 0.1 KB; **as designed, ≈ 36 B** (φ, V, the anchor, the period, flags, 8 event phases in Q15), ≈ 85 B with a cached 16-slot template | 1–3 Gaussian terms per frame locked (≤ 48 with V at its bound, ≈ 50–80 µs); the template's alignment per analysis (≈ 10⁴ terms as written) dominates |
| Two-bar memory (§4.18) | +0.55 KB (S3's bins doubled), or 64 B (a 4 × 4 table). **Built as (b): +764 B measured** (the patterns the table indexes are 712 B of it) | as S3, per cycle |
| Pumping score (§4.19) | built: 236 B measured (the pad band's 32 levels, 4 events in flight, the rule's 32-event bits) | O(1) per frame (one log10); per event, medians of at most 16 |
| Phrase position (§4.21a) | ≈ 16 B | O(1) per bar |
| Multi-cue bar vote (§4.21b) | ≈ 0.2 KB | O(1) per frame |
| Breakdown and drop events (§4.21c) | ≈ 16 B | O(1) per frame |
| Swing offset (§4.22) | ≈ 16 B | O(1) per event |
| Cycle choice (§4.24) | ≈ 0.93 KB (a 216-bin pool of ×2, ×3, ×4 bars, 864 B) | one pass over ≤ 216 bins per learned cycle, ≈ 1–2 µs per frame |
| Kick evidence (§4.25) | ≈ 210 B derived; **236 B measured** (a 9-frame ring of 9 Q8 band levels, 162 B; 4 pending events; totals) | 9 table logs and 127 adds per frame, ≈ 5–10 µs; < 5 µs per event |
| Deferred (§4.23): chord-change score, crash | ≈ 0.2 KB, ≈ 16 B | — |

**The pattern-sequence table, measured (L6, 2026-12-04, #287 on both test chips, `b211-dev-98c99416`):**
- **RAM:** `rsBytes` 2244 B on both chips (1480 B before; the host's `sizeof` is the same). That is 55% of R6's 4 KB, and the table's 764 B is about 11 LEDs at 71 B.
- **CPU:**
  - `rsUs` (mean per frame over a 5 s window) on the nRF52840 was 78–127 µs in six idle reads, and 127 µs at worst over the PR's hardware checks, response stimulus included (rule ≤ 200 µs). Before the table: 84–118 µs.
  - On the ESP32-S3: 54–55 µs.
  - `rsMaxUs` on the S3: 197–310 µs (282 µs before).
  - On the nRF52840 `rsMaxUs` read 977–4883 µs. Every reading is a whole multiple of 976.6 µs, so the chip's `micros()` steps at about 1 ms there and the worst single frame can't be resolved below that. No baseline at that resolution exists from before the table.
  - Derived: the table's per-cycle work is about 1,100 probability evaluations plus 88 `log2f` in its score, and small integer loops to assign and learn. That is a few hundred µs on the nRF52840 once per cycle (about 30 frames), or roughly 10–15 µs a frame on average.
- **`frames_late` 0 on both chips.** The hardware checks passed (upload, lights, audio, response, interfaces).
- **The stream fields** (`rps`, `rpc`, `psk`) present and in range: blinky_time#569 adds them to the box's rhythm-signals check when firmware streams them. #287's hardware run predates its deployment on the box (the box's deployer refused master after an unrelated flaky test; it deploys when master next moves). The next hardware check of a staging head checks them. The host tests check their ranges by construction.

**The cycle choice, measured (L6, 2026-12-05, #294 on both test chips):**
- **RAM:** `sizeof(RhythmSignals)` 3164 B on the host, whose layout gives the nRF52840's (2244 B before; `CycleChoice` is 916 B of it: the 864 B pool, pointers, sums and the choice). That is 77% of R6's 4 KB; about 13 LEDs at 71 B.
- **CPU:** `rsUs` 118–149 µs on the nRF52840 over the PR's hardware runs (rule ≤ 200 µs; 78–127 µs before). Derived: a learned cycle costs at most about 0.5 ms (an 88-bin cycle with the full pool), once per cycle.
- **`frames_late` 0** on the passing runs; 3 of #294's 14 runs read 1, each in the same window between the lights and audio phases, outside the music (other PRs show it too: #258 3 of 7, #272 2 of 4). Diagnosed with blinky_time#577's late-slot fields: the render ran long, not late, most likely Fire's first frame after the box's test pattern catching up its ~15 s pause (the frame clock not restarted), a path fleet devices never run; not the cycle choice.
- **The stream fields** (`ccm`, `ccf`, `cc1`) present on 100% of lines and in range on both chips (blinky_time#573, #578).

**The kick evidence, measured (L6, 2026-12-05, #313 on both test chips, `b211-dev-87a0c198`):**
- **RAM:** `sizeof(RhythmSignals)` 3164 → **3400 B** on the host, whose layout gives the nRF52840's. That is +236 B (`KickEvidence` is 224 B: the 162 B ring, the pending events, totals and the last decision) against the 190–210 B derived, and 83% of R6's 4 KB. The heap read the same before and after: 165832 of 181444 free on the nRF52840, 150652 of 299844 on the S3.
- **CPU:**
  - `rsUs` on the nRF52840 was 174–200 µs at worst over the PR's three hardware runs (rule ≤ 200 µs).
  - Staging and other PRs without the kick evidence read 152–196 µs over the same days: staging `5eddc07` reached 196 µs after breakbeat-drive.
  - So most of the margin to 200 µs was used before this step, and the kick evidence's own share (derived about 5–10 µs a frame) is inside the run-to-run spread. The rule warns and doesn't block yet. Snare stage D's runs read 215–240 µs. **The CPU side of R6 is at its limit: an owner decision** (the rule, or trimming by measured impact, R6). Decided 2026-12-10: R6's CPU budget is the spectral frame's time (below).
- **`frames_late` 0** and `stream_dropped` 0. The stream fields `kcf` and `kpd` were on 100% of lines and in range on both chips (blinky_time#580).
- **The stream line passed 768 B.** The debug stream line, with `kcf` and `kpd`, is about at `LineBuffer::CAPACITY` (768 B). The first hardware run's S3 timed out waiting for `stream fast`'s "OK", for the first time on record.
  - A longer line is committed in pieces, and `streamRoom()` reserved room for only one. The rest could stall, and SerialOut's stall then drops output until its ring drains, the next "OK" included.
  - `streamRoom()` now reserves a whole line (2 × 768 B), and an assert reports a longer line. Snare stage D's fields fit in it too.

**R6's CPU budget is the spectral frame's time (owner, 2026-12-10; blinky_time #618 and the `spectral_frame_time` PR).**

- **The budget:** the spectral frame's mean time end to end (json info `frameUs`, the mic read through the rhythm work) in every 5 s window, at most 75% of its 16 ms period: 12 ms. That is the line where the load governor starts shedding (`core/audio/LoadGovernor.h` `kRaisePermille`, calibrated in #188). On the nRF52840 the listener is a task below the LED loop, so the wall time counts the renderer and the SoftDevice too: it says how much of the frame is left for everything. The failures themselves block on the box: `frames_late` and `overrun_growth`. The box's rule is `spectral_frame_time`. It warns, as every new rule starts.
- **Why it changed:** "well under 0.2 ms" of the rhythm code's own time was a round allowance, not derived from headroom (the first estimate was "well under 0.1 ms"). The rhythm code is about 0.2 ms of the frame, roughly 2%. With the frame at about 8 ms, the 200 µs line said nothing about the LEDs or the audio, and §8 had left "the CPU side of R6 is at its limit" as an open owner decision since 2026-12-05.
- **Readings since 2026-12-08** (the box's Prometheus, every window): the nRF52840 reads 8.0 ms median, 8.9 ms p99 and 9.2 ms at worst; the ESP32-S3 reads 4.3, 4.5 and 4.7 ms. Both are flat across the week. No overruns and no late frames.
- **The rhythm code's own time stays measured, as context on that row:** the figures below and the per-stage split. Since blinky_time #618, a stage that ran but was never in a clean span is counted at its wall time and the rest at their own time, instead of judging the whole window's wall. On the nRF52840, S3 and the pattern lock signal's cycle work (§4.27) are each one long span a cycle, which an interrupt nearly always lands in. So the old rule read the whole wall in 25 of 27 runs from 2026-12-08 to 2026-12-10, 200–495 µs on unchanged code (#454's head read 282 and 401 µs). The bound reads 116–242 µs over the same runs, and 180 µs for #454's 401 µs window.

**R6's time is judged on the rhythm code's own time (2026-12-06, #320, #321, #315).**

- **Why own time:**
  - On the nRF52840, `micros()` is the FreeRTOS tick, which steps in about 977 µs. So every `rsUs` before #320 was a dithered tick count.
  - The audio task wakes on that tick, so the timed spans could also lock to the tick's phase. The readings then moved with where the code sat in the frame, not only with how long it ran.
  - That explains the earlier jump: 118–149 µs at #306, then 174–200 µs with the kick evidence, whose derived cost is 5–10 µs.
- **The measurement since #320:**
  - `rsUs` counts a 16 MHz hardware timer (TIMER4, `hal/nrf52840/CostClock.h`). #320 first counted DWT CPU cycles, but the core's `micros()` returns `CYCCNT / 64` whenever the cycle counter runs, so that moved every `micros()` in the firmware onto a count that wraps every 67.1 s (render peaks read 2³² − 2²⁶ µs on the box). The cycle counter stays off, and the cost clock turns it off at boot if it finds it on: the DWT keeps its state through every reset but a power-on one, so a chip that ran b271–b275, or had a debugger attached, carries it into later firmware.
  - An interrupt that lands inside a timed span (PDM DMA, the LED frame tick, USB CDC, the SoftDevice) still counts as wall time there. Those are other code's time, and they would preempt any code that happened to be running.
  - So `json info` adds `rsCleanUs`, the code's own time, from the spans no interrupt landed in (DWT EXCCNT). It also adds the share of frames preempted (`rsIntPct`) and not (`rsCleanPct`), and each stage's wall and own time (`rsStageUs`, `rsStageCleanUs`). The box records them beside the worst window (blinky_time#583, #584).
  - **How own time is estimated** (`audio/RsOwnTime.h`): each stage's mean per call over its clean spans, times its calls per frame over every frame of the window, summed over the stages. A stage that ran but was never in a clean span is unknown (null), and so is the total. The window is `rsUs`'s.
  - Until the fix of the #320 review, `rsCleanUs` was the mean over the clean frames. That is biased low: a long span is preempted more often, so the frames carrying the heavy stages were dropped more. On the box the decision stage's own time came out at 33% of its wall time, against 41–51% for the other stages. The own figures in the table below are that older estimate.
  - The profiling state itself (the cost windows and counters, about 0.5 KB) is reported apart from `rsBytes`, as `rsProfBytes`. Whether it counts against R6's 4 KB is the owner's call.
- **R6's "well under 0.2 ms per frame" is judged on own time**, with the wall time and the preempted share reported beside it. The box's `rhythm_signals_cost` rule does the same (blinky_time #586): it warns on own time where the chip counts preemption and enough of the window's frames were clean (at least half, from the fix of the #320 review), and on wall time otherwise.
- **The worst window under music on the nRF52840** (µs per frame; the ESP32-S3 has no exception counter, so it reports wall time only):

| build | wall | own | preempted | the largest stages (wall / own) |
|---|---|---|---|---|
| staging with the kick evidence (#320) | 209 | (not yet counted) | (not yet counted) | decision (S1/S2) 110 / – |
| + S2's event votes made cheaper, outputs unchanged (#321) | 159 | 89 | 17% | decision 53 / 20, kick-evidence bands 36 / 19, pickers 23 / 17 |
| + the snare score (#315) | 274 | **118** | 21% | snare score 77 / 37, decision 42 / 14, kick-evidence bands 41 / 21, pickers 41 / 17 |

- **Where the jump really was:** S2's event votes.
  - They walk 96 and 192 events twice per decision, with a modulo on every read and a linear search for the window's start.
  - #321 replaced both: a conditional subtraction for the modulo, and a binary search on the ring's rising ages.
  - Byte-identical outputs: the parity and corpus checks pass unchanged.
- **The ESP32-S3, with the snare score:** 201 µs wall in its worst window (snare score 38 µs), 141 µs idle.
- **State:** `rsBytes` 3872 on both chips (the snare score 468 B; the kick evidence 236 B). `frames_late` 0 on both.
- **The kick gate (#338, 2026-12-06; L6 on the box's hardware gate, `json info` read right after it):**
  - **State:** `rsBytes` **4060 on both chips**, up 188 B (2 × 88 B of slot counts, 12 B of rejected flags), within R6's 4096 B with 36 B to spare.
  - **nRF52840:** `rsUs` 197 µs wall, `rsCleanUs` **118 µs own** (max 417), 21% preempted. The S3 stage, which now holds the gate, is 5 / 0 µs.
  - **ESP32-S3:** 136 µs wall (= own; no exception counter).
  - **Both:** `frames_late` 0; every rhythm-signals field present and in range.
  - The box's `rhythm_signals_cost` rule then judged the worst window's wall time: 197 µs against 200, pass. Since blinky_time #586 it judges own time where it is counted (118 µs here).
- **The review's fixes (#362, 2026-12-07; L6 on the box's hardware gate):** the fixes first came to `rsBytes` 4128 on both chips (+68 B: the table's held outliers 44 B, recency 4 B, the pointer's remainder 4 B, alignment), 32 B over R6's 4096. **R6 is the owner's hard cap**, so nothing was merged over it and no feature was trimmed: the members were packed instead. `RhythmSignals`' lone bools sat between 4-byte members, each padded to 4; they now sit together at the end, and KickEvidence's small members were reordered (224 → 216 B). With the anchored pointer (+12 B of anchor), `sizeof(RhythmSignals)` is **4140 → 4088 B** on the host (no pointers, so the chip's `rsBytes` is the same). A `static_assert` in `RhythmSignals.h` now holds R6. **L6** (head 98c77ae, both chips): `rsBytes` **4088**; nRF52840 `rsCleanUs` 135 µs own (#352's unbiased accounting, so not comparable with the 110–118 µs above), 168 µs wall, the S3, table and choice stages 0 µs own on a mean frame; ESP32-S3 142 µs; `framesLate` 0 on both; the box's `rhythm_signals_cost` 198 µs, pass.

**The nRF52840 budget:**
- All ten candidates come to about 1.5–2 KB by the research's estimate. The rows above sum to about 1.0–1.8 KB, depending on the hat history and the two-bar form. On top of `RhythmSignals`' 1480 B that is about 2.5–3.5 KB of rhythm state: **within R6's 4 KB** (raised from 1 KB of new RAM by the owner, 2026-12-04), with about 0.5–1.5 KB to spare. 4 KB is about 56 LEDs of the ~420 ceiling (71 B each); the largest fleet nRF device has 240 LEDs.
- The table's ≈ 0.7 KB is the design estimate for the signals above. The built `RhythmSignals` measures about 1.38 KB of state on the host (§7, phase 3).
- **The owner's rule:** implement as many features as possible on both chips, and trim the nRF by measured impact. Each feature's measured gain (L5) against its measured cost on the nRF (L6) decides whether it stays there. Nothing is dropped from the nRF in advance, and trimming applies to the nRF only.

## 9. Results

Filled in as phases complete. Full tables: the `tracker-study.yml` runs below (artifact `study`).

### The re-measure (2026-12-04): what every number in this section rests on

Every reviewed-track study was re-run after the test gaps closed (§7 items 1 and 2). These numbers replace the provisional ones.
- **Code:** staging `eeb246c`, with every test-gap PR merged: #248 (D4 and the test gate), #249, #250, #251, #252, #253, #255, #256, #262 and #272.
- **Truth:** blinky-corpus main `9388bde`, **15 complete reviews**: the 11 the first tables used, plus afrobeat-feelgood-groove, techno-minimal-01, techno-minimal-emotion and trance-infected-vibes. 1714 windows of 4 s, device level, 60 fps.
- **The test gate passed first on every run:** 542 tests on corpus main, no skips, and the tracker's C++ units (SlidingAcf, RhythmSignals at -O1 and -Ofast, AudioBus, LoadGovernor).
- **Runs:**

  | study | run | | study | run |
  |---|---|---|---|---|
  | `pattern_loss` (D4) | 47318390522 | | `bias_tracks` (D2) | 47318424507 |
  | `confidence` (phase 1, firmware signals) | 47318395588 | | `fold` (4g on the reviews) | 47318429095 |
  | `phase2` | 47318400089 | | `trust` (4a offline) | 47318433144 |
  | `repetition_labels` (phase 0) | 47318404899 | | `snare_stage_a` | 47318437287 |
  | `drum_errors` | 47318408887 | | `snare_stage_b` | 47318443054 |
  | `offset` (D3) | 47318413979 | | `fractional` (D3 follow-up, synthetic) | 47318447942 |
  | `oracle` (D1) | 47318419953 | | `phase2_synthetic` | 47318453289 |

- **Not re-run:** 4a's LED-gate comparisons and the box review (the LEDs are parked).
- **A "before" for the test-gap PRs:** the same studies on staging `64512b7` with the same 15 reviews (runs 47270784759 to 47271104380) and D4's provisional run (47282425065). Where a fix moved a number, that pair isolates it.

**What moved, overall:**
- **The tracker's own outputs did not move.** T1–T3, D3, D4, drum F and the 4g comparison are the same as the `64512b7` runs to the last digit; T4 moved by at most 0.01 (below). The test-gap PRs changed the study tools, the harness's oracle and the reported-only signals, not the tracker.
- **Most changes from what this section said come from two things:**
  - four more reviews;
  - 4g (#225), which the phase 1, D1, D2 and D3 tables predated. Those tables were made with the integer fold.
- **What the test-gap fixes themselves moved:**
  - S1 in the reference, on 5 tracks (#251, #272);
  - the firmware's `agree` (#253, #272);
  - the D1 oracle runs (the pulse placement, #249);
  - Spearman's ρ for tied signals (#249);
  - T4, by at most 0.01 (#249).

  Each is shown where it lands.

### The known detection lag (2026-12-05): what moved

Until 2026-12-05 every study searched each track's detection lag from its own detections (blinky_scoring's simulated-rig search, tie-break prior 0 ms). On techno-minimal-01 that search was ambiguous and took −10 ms (D3, below). The kick events' search against kicks + snares gave −57.7 and −20.0 ms on the two techno-minimal tracks.

**The known lag now** (`tests/tracker/harness_lag.py`, §4.0's L0). The harness feeds the audio straight in, so the lag behind the labels is the detector's delay plus where the reviewers place a hit. That is a property of the rig, removed as one calibrated constant the way madmom's `delay` is, never fitted per file.
- **Onsets: 23.7 ms**, the median of the searches on the 14 reviews other than techno-minimal-01 (20.0–29.2 ms).
- **Kick events: 21.7 ms**, the median of the 15 searches against kicks (16.0–32.2 ms).
- The search stays as a cross-check. A track more than 20 ms from the known lag is printed and flagged in the JSON; each report gives the median of the unambiguous searches, marked STALE if it is more than 5 ms off.
- On these runs it flagged two tracks: techno-minimal-01's onsets (−10 ms, ambiguous with 220) and techno-minimal-emotion's kick events (−72.1 ms; its coarse search sat at the window's −50 ms edge). The medians were 23.7 ms for onsets and 19.1 ms for kick events (20.4 without the flagged track), both inside 5 ms.

**Runs:** each study ran on #296's head after its test gate passed with nothing skipped. A control run of each study on the base (`aded2f6`, corpus main `b8aa699`) reproduces the old numbers exactly. So every old → new below is the lag alone.

| study | new run | control | | study | new run | control |
|---|---|---|---|---|---|---|
| `confidence` | 47457883625 | 47462759107 | | `phase2` | 47457901580 | 47462774603 |
| `drum_errors` | 47462512963 | 47462761888 | | `trust` | 47457905301 | 47462777301 |
| `offset` (D3) | 47457889830 | 47462764219 | | `pattern_loss` (D4) | 47457908351 | 47462780034 |
| `oracle` (D1) | 47457892850 | 47462766769 | | `pattern_sequence` | 47457910982 | 47462782647 |
| `bias_tracks` (D2) | 47457895673 | 47462769354 | | `ducking` (M3) | 47457913806 | 47462785144 |
| `fold` (4g) | 47457898856 | 47462772188 | | | | |

**What can't have moved, and why:**
- **The tracker's own outputs** (rows, pattern and frame dumps): the lag is applied only in scoring.
- **T3, D4's "today" and O-timing:** the ±100 ms offset search absorbs a constant shift, up to its 4 ms grid. Only dubstep's T3 moved (0.183 → 0.185).
- **T1:** a window shifts by the lag change, a few rows at most. Only dnb-energetic moved (0.331 → 0.330).
- **D3's residual and phase after the kick:** both subtract the lag that the offset absorbs. Only the 4 ms grid moved them: dubstep 51 → 55 and 88 → 92 ms, techno-minimal-emotion 4 → 2 and 28 → 27 ms.
- **Drum F and T4 where the lag changed by under 6 ms:** a ±50 ms match changes only for pairs near its edge. All identical except afrobeat's T4 precision (0.628 → 0.629).
- **Untouched:**
  - the label-only studies (phase 0, M1, M2);
  - snare stages A and B (their own candidates, re-centred by `refine_lag`; stage A already had techno-minimal-01 at 15.2 ms);
  - frame_phase and pattern_bias (every corpus track, kick_weighted labels where there's no review);
  - the synthetic modes, which keep the search.

**What moved, per track** (old → new):
- **Phase 1** (the table below):
  - techno-minimal-01: T4 kick recall 0.967 → 0.988, precision 0.296 → 0.302, T3 offset 40 → 7 ms;
  - every track's T3 offset moved by its old lag minus 23.7 ms;
  - T2 moved by at most 0.013 on 12 tracks (dnb-liquid 0.097 → 0.084, dnb-energetic −0.017 → −0.026).
  - **Every vote is the same.** Firmware fold peakiness on T3 went 12/1 → 11/1: goa's AUROC is 0.502 → 0.500, a tie. 11 of 13 still meets the bar exactly. Low-quartile ratios moved by at most 0.03, ρ by at most 0.012.
- **drum_errors:** drum F moved only on techno-minimal-01, 0.439 → 0.449 (kick R 0.968 → 0.991, snare R 0.949 → 0.983, precision 0.284 → 0.291). The mean stays 0.627.
  - Off-pattern false detections by place: off the 16th grid 590 → 311, 16th 1128 → 1272, 8th 1051 → 1226, beat 186 → 183. That track's 33 ms error had pushed its detections off the grid.
  - Near misses 588 → 545, off pattern 2955 → 2992.
- **D2:** only techno-minimal-01 moved (its row below): drum F on / off 0.439 / 0.434 → 0.449 / 0.444; Δ in T3-right windows +0.006 → +0.007, in T3-wrong windows −0.019 → −0.017.
- **D1** (table below; 15 tracks):
  - mean T3: O1 0.597 → 0.599, O2 0.630 → 0.623, O3 0.570 → 0.574; T2 by at most 0.002.
  - One track drives it: dnb-energetic O1 0.198 → 0.237, O2 0.167 → 0.062, O3 0.076 → 0.148. It is a wrong-period track whose oracle T3s are near chance, and a 4 ms shift swings them. Every other track moved by at most 0.004.
- **4g (fold):** the means are unchanged but integer T3 (0.450 → 0.449). Integer-fold residuals moved by up to 4 ms (techno-dub 27.6 → 23.6). techno-minimal-01's integer T3 without the offset search went 0.402 → 0.368.
- **D4** (table below):
  - "today" moved only on dubstep (0.225 → 0.228);
  - the emulated fold by up to 0.05: trap 0.322 → 0.275, techno-minimal-01 0.569 → 0.596, dnb-liquid 0.559 → 0.579;
  - O-pattern by up to 0.02: reggaeton 0.421 → 0.441, techno-dub 0.516 → 0.530;
  - "both" on afrobeat 0.705 → 0.691;
  - the snare O-pattern by up to 0.025 (techno-dub 0.447 → 0.422).
  - These columns place the tracker's cycles (moved by the lag) on the frame dump or the human pattern (not moved), so the offset search doesn't absorb the shift.
  - "Dominant" is the same on every track. Pooled means: O-timing 0.641 → 0.642, O-pattern 0.626 → 0.628, both 0.735 → 0.734.
- **Phase 2:** S2's T3 signs moved by one track each (agree 7/5 → 8/4, agree kicks only 8/4 → 9/3, agree_lock 6/6 → 7/5). Pooled AUROCs, the T1 columns and every vote are unchanged; `dPhaseMs` moved by at most 0.04 ms.
- **4a:** Q on the firmware inputs went 13/0 → 12/1 on T3 (AUROC 0.825 → 0.823); `repPred`'s low-quartile ratio went 2.76 → 2.51. Votes are unchanged.
  - The refitted maps move by at most 0.02 in y, and Fire's matched threshold 0.477 → 0.470.
  - The chip's maps aren't refitted: the beat gate is parked and Q is reported only.
- **Pattern sequence (§4.18's L5):** kick T3 moved on two tracks (dnb-energetic chosen 0.080 → 0.067; techno-minimal-emotion table 0.613 → 0.608).
  - The snare T3s, placed with the lag, moved more: techno-minimal-emotion 1x 0.000 → 0.103 and chosen 0.572 → 0.605; techno-dub 1x 0.000 → 0.076; goa chosen 0.810 → 0.776.
  - Every L5 bar verdict is unchanged (not met at any horizon).
- **M3:** pad band 12 → 11 of 14 (techno-dub-groove 0.528 → 0.494, within its spread). The rule is still met (10 needed). Pooled 0.648 → 0.637; low band 3 → 2 of 14. Per track it moved by up to 0.06; see M3 below for why M3 is sensitive to the lag.

### T3 at the known lag (2026-12-05): what moved

**The owner's decision (2026-12-05): drop the ±100 ms offset search from T3.** §6 kept the search only until D3 explained the offset. On the tracker's own cycles D3's median residual is 0.0 ms (below), and the known detection lag is already applied (#296). So T3, T3_30, the horizons, D4's variants and the pattern-sequence and cycle-choice tables are now scored at the known lag with no further offset (`confidence_study.T3_OFFSET_S`, #310). The search is a cross-check only (`offset_check`, through `harness_lag.cross_check`): reported per track, printed and flagged more than 20 ms from 0. Tests: §4.0.

**Runs:** each study ran on #310's head after its test gate passed with nothing skipped; the control is the same study on staging `d18628c` in the same hour (corpus main `b8aa699`). So every old → new below is the search alone.

| study | new run | control | | study | new run | control |
|---|---|---|---|---|---|---|
| `confidence` | 47564405795 | 47564408561 | | `bias_tracks` (D2) | 47564428621 | 47564430858 |
| `pattern_loss` (D4) | 47564410826 | 47564413014 | | `phase2` | 47564433190 | 47564435582 |
| `fold` (4g) | 47564415221 | 47564417312 | | `trust` (4a) | 47564437858 | 47564440022 |
| `offset` (D3) | 47564419534 | 47564421566 | | `pattern_sequence` | 47564442105 | 47564444842 |
| `oracle` (D1) | 47564423645 | 47564425777 | | `cycle_choice` | 47564446814 | 47564448617 |

**Per track, phase 1's T3** (old with the search → new at the known lag). "Search" is the cross-check's answer (it equals the old T3 offset); flagged marks more than 20 ms.

| track | T3 | search ms | T3 ±30 ms | T3 h4 |
|---|---|---|---|---|
| afrobeat | 0.455 → 0.454 | −7.4 | 0.432 → 0.426 | 0.410 → 0.411 |
| amapiano | 0.300 → 0.293 | −9.0 | 0.280 → 0.267 | 0.219 → 0.226 |
| dnb-energetic | 0.173 → **0.161** | 58.9, flagged | 0.105 → 0.112 | 0.145 → 0.169 |
| dnb-liquid | 0.465 → 0.464 | 5.4 | 0.460 → 0.458 | 0.449 → 0.453 |
| dubstep | 0.187 → **0.176** | 42.9, flagged | 0.110 → 0.132 | 0.148 → 0.148 |
| trap | 0.332 → 0.341 | −3.8 | 0.297 → 0.302 | 0.300 → 0.301 |
| reggaeton | 0.217 → 0.217 | 2.4 | 0.213 → 0.217 | 0.199 → 0.199 |
| techno-deep | 0.829 → 0.824 | 4.0 | 0.824 → 0.824 | 0.813 → 0.813 |
| techno-dub | 0.543 → 0.543 | −0.1 | 0.495 → 0.498 | 0.559 → 0.559 |
| techno-machine | 0.343 → 0.343 | −2.7 | 0.319 → 0.319 | 0.272 → 0.272 |
| techno-minimal-01 | 0.479 → **0.556** | −76.1, flagged | 0.479 → 0.556 | 0.478 → 0.550 |
| techno-minimal-emotion | 0.685 → 0.685 | −4.6 | 0.682 → 0.682 | 0.685 → 0.685 |
| goa | 0.927 → 0.927 | 4.1 | 0.927 → 0.927 | 0.916 → 0.916 |
| trance-infected | 0.563 → 0.563 | 1.7 | 0.548 → 0.548 | 0.557 → 0.556 |
| trance-party | 0.804 → 0.804 | −3.4 | 0.804 → 0.804 | 0.771 → 0.771 |
| **mean (15)** | **0.487 → 0.490** | median −0.1 | 0.465 → 0.471 | 0.461 → 0.469 |
| mean (14, pooled) | 0.506 → 0.510 | | | |

The horizons: h1 0.487 → 0.490, h2 0.474 → 0.481, h4 0.461 → 0.469. T1, T2 and T4 are identical.

**What moved, and why:**
- **techno-minimal-01 0.48 → 0.56:** the false −76 ms maximum is gone ("T3 on the tracker's own cycles", below). Its T3 is now what the `fold` mode reported without the search (0.556).
- **dnb-energetic −0.012 and dubstep −0.011:** the two wrong-period tracks (T1 0.33 and 0.22). The search had found +59 and +43 ms, fitting the predictions of a wrong cycle to the kicks; at the known lag that fit is gone. dnb-energetic's one T3-right window was the search's.
- **The rest move by at most 0.009** (trap +0.009, amapiano −0.007), from pairs at the edge of ±50 ms. Their searches are −9 to +5 ms.
- **The cross-check flags the three tracks above on every run.** The median of the 15 searches is −0.1 ms, so the known lag is not stale.

**The other studies:**
- **Phase 1's votes.** 13 tracks are judgeable on T3, not 14 (dnb-energetic has no right window now), so the bar is 11. The firmware's Q (`beat_trust`) gains its T3 vote: 0.832, 11/3, 2.47 → 0.820, 11/2, 2.54. Every other vote holds: `plpMeanReliability_` 12/1, fold peakiness 11/2, firmware fold peakiness 11/2, `agree` (T1). The firmware's `repPred` stays one short (10/3).
- **D4** (pooled):
  - today 0.558 → 0.560, refold 0.583 → 0.578, O-timing 0.645 → 0.631, O-pattern 0.626 → 0.621, both 0.735 → 0.737, O-timing bar 0.688 → 0.681, both bar 0.873 → 0.873;
  - gains: timing 0.087 → 0.071, pattern 0.069 → 0.060;
  - **the split is unchanged:** timing 4, pattern 4, mixed 1, neither 5, the same tracks;
  - the largest moves are on the wrong-period tracks, whose O-timing offsets were −134 ms: dubstep O-timing 0.419 → 0.316 (its timing gain 0.188 → 0.099, still dominant), dnb-energetic O-timing 0.276 → 0.182. techno-minimal-01's today 0.502 → 0.583, so its pattern gain is 0.440 → 0.359;
  - the snare O-pattern 0.444 → 0.437 (techno-machine 0.148 → 0.061); both and both bar are unchanged.
  - **Found:** the emulated-fold variants (refold, O-timing, O-timing bar) search to +13 to +32 ms on the right-period tracks (refold's median 20 ms), and the cross-check flags most of them. The likely cause: the emulation folds the frame dump's bass flux, whose peak sits about 20 ms after the kick (D3's bass-flux delay), at cycle starts already on the label clock, so its peak bin carries that delay. The tracker's own cycles start on the bass-flux peak, so after the 23.7 ms onset lag its predictions land on the kick. The delay is inside ±50 ms: refold moved by at most 0.021 on the right-period tracks. Not yet confirmed; listed in §10 item 7.
- **4g (`fold`):** integer 0.458 → 0.450, 4g 0.487 → 0.490, so 4g's gain is +0.029 → +0.040, exactly the old "without the search" column. That column is gone, since T3 is that now. techno-minimal-01 is +0.06 → +0.21 (integer 0.422 → 0.343). The D3 residuals read the search and are unchanged (median |residual| 10.9 and 2.7 ms).
- **D3 (`offset`):** identical; it reads the search's answer, the cross-check. The median residual is 0.0 ms.
- **D1 (`oracle`):** real 0.487 → 0.490, O1 0.600 → 0.598, O2 0.655 → 0.653, O3 0.585 → 0.578. T1 and T2 are identical. dubstep's O3 0.289 → 0.189 and techno-machine's O2 0.325 → 0.287 move most; what D1 says is unchanged.
- **D2 (`bias_tracks`):** 11 tracks have both kinds of window, not 12 (dnb-energetic). The bias adds +0.006 in T3-right windows and +0.002 in wrong ones (+0.006 / +0.002 before). techno-minimal-01's T3-right share is 0.61 → 0.85 and its wrong-window cost −0.012 → −0.017. The conclusion stands.
- **Phase 2:** the fold's T3 0.487 → 0.490, S3's bins 0.416 → 0.413; S3 still loses to the fold on 12 of 15. No vote changes: the reference `repPred` 12/1 of 13, peakiness 11/2, `agree` for T1.
- **4a (`trust`):** the single components get their T3 votes back at the bar of 11: peakiness, firmware peakiness and `repPred` 11/3 → 11/2 each. Every Q keeps its vote (12/2 → 12/1). The matched thresholds are Water 0.010 → 0.000 and Fire 0.411 → 0.458; the chip's maps aren't refitted (the beat gate is parked).
- **The two-cycle table (§4.18's L5):** kick T3 at h1/h2/h4, 1× 0.441/0.438/0.436 → 0.438/0.443/0.433, table 0.431/0.444/0.440 → 0.411/0.426/0.423, chosen 0.438/0.442/0.435 → 0.436/0.443/0.434. The table loses most on techno-minimal-emotion (0.608 → 0.362 at h1). The search had moved its predictions by −89 ms there: its kick events are bass events, whose own lag search gives −72 ms against the known 21.7 ms. T3s moved by at most 0.01. **Every bar verdict is unchanged (not met at any horizon).**
- **The cycle choice (§4.24's L5):** mean T3 at h1/h2/h4, 1× 0.441/0.439/0.437 → 0.439/0.444/0.434, the fixed bar 0.445/0.436/0.430 → 0.428/0.426/0.418, chosen 0.433/0.425/0.422 → 0.426/0.428/0.421, the table on the chosen cycle 0.430/0.430/0.428 → 0.400/0.406/0.407. Chosen against 1× at h = 1 is −0.009 → −0.012. The fixed bar, an oracle, is +0.004 → −0.011: its searches ranged from −127 to +40 ms. **Every bar verdict is unchanged (not met).** T3s: 1× 0.183 → 0.180, bar 0.462 → 0.459, chosen 0.382 → 0.376.
- **No §7 decision changes.** D4's split, 4g, D1, D2 and every L5 verdict stand. One vote returns (the firmware's Q on T3) and 4a's single components get theirs back, both because the bar fell with dnb-energetic's judgeability.

### T3 on the tracker's own cycles (2026-12-06): what moved

Until now, every study's T3 read the pattern dump's cycles: wraps of the 60 fps rows' output phase, each start rebuilt as row time minus row phase × period. That includes T3s, the horizons, ±30 ms, S3's bins, S5 and peakiness. #298 found that these wraps are not the tracker's cycles (§10 item 7). T3 now scores the tracker's own cycle reports.
- **Where the cycles come from:** `confidence_study.tracker_cycles`, the `--signals-trace` C calls.
- **Which pattern each cycle predicts with:** the one in the P call just before its C call. That is `plpPattern_` at `AudioTracker::signalsCycle`, the pattern the tracker starts the cycle with: the pattern bias reads it from that frame until the next analysis, and the chip's fold peakiness is taken from it. Nothing after the start is read.
- **Placement:** one function, `cycle_predictions` / `place`, with `horizon_predictions` for the horizons.
- **What these numbers rest on:**
  - known-answer tests: a synthetic tracker where the dump misses 2 cycles and adds 3, scored on exactly the tracker's cycles;
  - must-fail mutants: T3 on the dump, a start without `back`, and the next report's pattern;
  - an AST check that every study takes these cycles (`test_t3_cycles.py`);
  - §4.0's tests, unchanged in their expectations.

**Runs:** each study ran on #303's head after its test gate passed (795 tests, nothing skipped). The control is the same study on staging `591bcb4`, run the same hour. Two staging merges come between them. Snare stage B's refit (#304) touches none of these studies. The second is the cycle-choice PR (#294), whose study is below.

| study | control (old) | new | | study | control (old) | new |
|---|---|---|---|---|---|---|
| `confidence` | 47473865128 | 47477659991 | | `bias_tracks` (D2) | 47473894111 | 47477691467 |
| `pattern_loss` (D4) | 47473869392 | 47477665460 | | `phase2` | 47473899016 | 47477697130 |
| `fold` (4g) | 47473874121 | 47477670897 | | `trust` (4a) | 47473903453 | 47477702190 |
| `fractional` | 47473878998 | 47477675586 | | `pattern_sequence` | 47473907737 | 47477707456 |
| `oracle` (D1) | 47473883841 | 47477680244 | | `offset` (D3) | 47473889924 | 47477685859 |

**Two things changed, and the second was found here.**
1. **The cycles.** The tracker reports fewer cycles than the dump wrote: 102–513 per track against 110–539. The two techno-minimal tracks have the same count on both sides.
2. **The clock.** The dump's starts were late. On A1 every wrap is a report, and the dump's start is the report's plus the row's lag behind the audio it has processed: 0–17 ms, median 7 ms (CI run 47475785458; `test_tracker_cycles_are_on_the_audio_clock` now checks this to 1.5 ms).
   - Why: in the harness the PDM blocks arrive at loop time, so the output phase's extrapolation sees none of that lag. The reports are on the audio clock.
   - Effect: every steady track's T3 offset falls by about 7 ms, and T3 loses up to 17 ms of per-cycle jitter.

**Per track, old → new** (phase 1's T3 over all windows; D4's today over the windows holding a kick):

| track | cycles | T3 | T3 offset ms | D4 today | D4 dominant | T3 ±30 ms | T3 h4 |
|---|---|---|---|---|---|---|---|
| afrobeat | 327 → 299 | 0.43 → **0.46** | −1 → −7 | 0.44 → 0.47 | timing | 0.41 → 0.43 | 0.38 → 0.41 |
| amapiano | 539 → 513 | 0.30 → 0.30 | −3 → −9 | 0.49 → 0.48 | neither → **mixed** | 0.29 → 0.28 | 0.23 → 0.22 |
| dnb-energetic | 291 → 250 | 0.18 → 0.17 | 61 → 59 | 0.25 → 0.24 | neither | 0.11 → 0.10 | 0.14 → 0.14 |
| dnb-liquid | 110 → 102 | 0.46 → 0.47 | 14 → 5 | 0.54 → 0.55 | pattern | 0.45 → 0.46 | 0.44 → 0.45 |
| dubstep | 282 → 267 | 0.18 → 0.19 | 68 → 43 | 0.23 → 0.23 | timing | 0.09 → 0.11 | 0.16 → 0.15 |
| trap | 200 → 182 | 0.31 → **0.33** | 6 → −4 | 0.31 → 0.33 | neither | 0.28 → 0.30 | 0.33 → 0.30 |
| reggaeton | 242 → 236 | 0.23 → 0.22 | 11 → 2 | 0.34 → 0.33 | timing | 0.22 → 0.21 | 0.20 → 0.20 |
| techno-deep | 235 → 222 | 0.82 → 0.83 | 12 → 4 | 0.92 → 0.92 | neither | 0.82 → 0.82 | 0.81 → 0.81 |
| techno-dub | 158 → 151 | 0.55 → 0.54 | 8 → 0 | 0.58 → 0.57 | timing | 0.48 → 0.49 | 0.57 → 0.56 |
| techno-machine | 239 → 225 | 0.34 → 0.34 | 1 → −3 | 0.42 → 0.42 | timing | 0.32 → 0.32 | 0.28 → 0.27 |
| techno-minimal-01 | 262 → 262 | 0.56 → **0.48** | 7 → **−76** | 0.59 → 0.50 | pattern | 0.56 → 0.48 | 0.56 → 0.48 |
| techno-minimal-emotion | 255 → 255 | 0.69 → 0.69 | 3 → −5 | 0.69 → 0.69 | pattern | 0.68 → 0.68 | 0.69 → 0.68 |
| goa | 237 → 231 | 0.92 → 0.93 | 11 → 4 | 0.95 → 0.96 | neither | 0.92 → 0.93 | 0.91 → 0.92 |
| trance-infected | 215 → 201 | 0.58 → **0.56** | 11 → 2 | 0.63 → 0.59 | pattern | 0.55 → 0.55 | 0.58 → 0.56 |
| trance-party | 224 → 215 | 0.79 → 0.80 | 3 → −3 | 0.88 → 0.87 | neither | 0.79 → 0.80 | 0.75 → 0.77 |
| **mean (15)** | | **0.491 → 0.487** | | 0.55 → 0.54 | | 0.465 → 0.465 | 0.469 → 0.461 |
| mean (14, pooled) | | 0.510 → 0.506 | | 0.564 → 0.558 | | | |

**techno-minimal-01's drop is the offset search, not the cycles.**
- Its T3 without the search is 0.563 → 0.556 (`fold` mode).
- Its total F against the offset has a flat plateau at −28 to +20 ms (0.520), and a narrow maximum at −40 ms that now beats the plateau by 0.007 (0.527 against 0.520; before, 0.523 on the plateau and 0.504 at −40).
- The search takes the maximum and refines it by the matched pairs' median error, which gives −76 ms.
- This is a dense, low-precision track: 2.3 predictions per kick, precision 0.36. The integer fold sits at that maximum too (−43 ms on both sides).
- Without this track the mean T3 is 0.486 → 0.487. Without the search on any track (`fold` mode) it is 0.486 → 0.490.

**What changes, and what doesn't:**
- **The headline: mean T3 0.49 either way** (0.491 → 0.487 with the search, 0.486 → 0.490 without it).
  - Up by 0.02 or more on afrobeat and trap; down by 0.02 or more on trance-infected and techno-minimal-01 (the search, above).
  - The tracks predicted well are the same 4.
- **D3 is now fully explained, which bears on §6.**
  - The median residual (offset − (bass-flux delay − detection lag)) is 7.2 → 0.0 ms. The 7 ms D3 left over was the dump's late starts, not the tracker.
  - On the steady tracks the offsets are now −9 to +5 ms (techno-minimal-01's −76 aside), and phase 0 lands 15–29 ms after the kick: the bass-flux peak's delay.
  - §6 keeps the offset search "until D3 explains the offset". It now does, and the search's one visible effect is techno-minimal-01's false maximum.
  - **Proposed, then done (owner, 2026-12-05):** T3 is scored without the offset search ("T3 at the known lag", above). Without the search, T3 is 0.490 on the means above.
- **D4's split: timing 4 / pattern 4 / neither 6 → timing 4 / pattern 4 / mixed 1 / neither 5.**
  - amapiano moves from neither to mixed: its timing gain is +0.052, over the 0.05 bar by 0.002, with the pattern gain +0.041 within the margin.
  - Pooled: today 0.564 → 0.558, O-timing 0.642 → 0.645, O-pattern 0.628 → 0.626, both 0.734 → 0.735, both bar 0.873 → 0.873. Gains: timing 0.078 → 0.087, pattern 0.063 → 0.069.
  - The conclusion stands: neither loss dominates overall, and the per-track split is the same tracks.
  - The snare oracles move by under 0.005 (0.442 / 0.607 / 0.870 → 0.444 / 0.604 / 0.870).
- **4g: still net positive, by less with the search.**
  - With the search: integer 0.449 → 0.458, fractional 0.491 → 0.487, so the gain is +0.041 → +0.029. Without it: +0.045 → +0.040.
  - 4g is better by more than 0.02 on 9 tracks, as before: techno-machine joins, and dnb-energetic falls to +0.010.
  - It is worse by more than 0.02 only on trance-infected: −0.19 → −0.24 (integer 0.78 → 0.80, 4g 0.59 → 0.56). Its precision is 0.36 against 0.59 for the integer fold, and 2.1 predictions per cycle against 1.4: the same bass-note cause (§10 item 7).
  - trap's −0.03 is now −0.01. techno-minimal-01's +0.14 is now +0.06, because of the search.
  - The median |D3 residual| is 15.7 → 10.9 ms for the integer fold and 7.2 → 2.7 ms for 4g. **4g stays.**
- **D1 is unchanged in what it says:**
  - real 0.491 → 0.487;
  - O1 0.599 → 0.600, O2 0.623 → 0.655, O3 0.574 → 0.585 (T1 and T2 identical);
  - on the three pattern-loss tracks O2 is 0.96, 0.99 and 0.92 (techno-minimal-01's real T3 is 0.48 now, through the search).
- **D2:**
  - 12 tracks have both kinds of window, against 10 before (dnb-energetic now has a right window, trance-infected a wrong one);
  - the bias adds +0.005 in right windows and +0.002 in wrong ones (+0.008 / +0.001 before);
  - techno-minimal-01's wrong-window cost is −0.017 → −0.012, techno-minimal-emotion's still −0.018;
  - the conclusion (net positive, less where the pattern is wrong) stands.
- **Phase 1's votes: the firmware's `repPred` loses its T3 vote.**
  - It goes from 0.865, 11/1, 2.75 to 0.829, 11/3, 2.45. 14 tracks are judgeable now, so the bar is 12.
  - The causes: dnb-energetic now has a right window and so becomes judgeable; trance-infected flips (0.681 → 0.499); one tie becomes negative. It isn't techno-minimal-01: without that track it is 10/3, still short of 11.
  - The others hold: fold peakiness 12/1 → 12/2 (exactly the bar), firmware fold peakiness 11/1 → 12/2, `plpMeanReliability_` 11/2 → 13/1, and `agree` for T1 (T1 doesn't read the cycles).
  - The reference S3 `repPred` (phase 2) still votes, at 13/0 → 13/1.
- **Phase 2:**
  - S3's bins: mean T3 0.418 → 0.416, trance-infected 0.59 → 0.55. They lose to the fold on 12 of 15 tracks (11 before: trance-infected, a tie before, is a loss now) and win on dnb-liquid, techno-deep and goa.
  - S5's `dPhaseMs` moves toward 0 on the steady tracks: goa −13.5 → −8.0, techno-deep −15.2 → −10.1, techno-minimal-01 −21.0 → −16.4, trap +10.8 → +1.8. That is the dump's late starts again.
  - No reference signal's vote changed: `lock_support` on T3 7/3 → 9/2, `sync` 9/4 → 9/5.
- **4a (trust):**
  - every Q combination keeps its T3 vote: Q_min 13/0 → 12/2, product 12/1 → 12/2, min on firmware inputs 12/1 → 12/2;
  - the single components lose theirs: peakiness 12/1, firmware peakiness 11/2 and `repPred` 12/1 → 11/3 each;
  - the product loses its T1 vote (0.80, 9/1 → 0.79, 7/3);
  - Water's matched Q threshold is 0.042 → 0.010 and Fire's 0.470 → 0.411. The beat gate is parked; the chip's maps aren't refitted.
- **The two-bar table (§4.18's L5) is identical.** Every T3 and T3s, and every bar verdict (not met at any horizon), is the same to three decimals: `pattern_sequence` already read the C calls. Its cycles now go through `report_start` and `place`.
- **The cycle choice's L5 (§4.24) is identical.** Its study output is byte for byte the same on #303 (run 47481103984) and on staging `25ba945` (control 47481106038), every T3, T3s, share and synthetic row. Every bar verdict is unchanged: chosen, the fixed bar and the table on the chosen cycle each miss at every horizon. Its cycles were already the C calls too; `make_wrap` now takes the call's frame and back and goes through `report_start`, and `predicted_times` through `place` and `horizon_predictions`.
- **No §7 decision changes.** One decision was the owner's: the offset search (above; done 2026-12-05). One signal row changes: the firmware's `repPred` no longer earns a phase 1 vote, though its reference and Q still do. 4a is parked, so nothing on the chip depends on it.

### T3: next-cycle kick prediction, and where it is lost (D4)

**The headline.** T3 is the next cycle's kick F against the human kicks (±50 ms, §6), at the tracker's own cycles (since 2026-12-06) and at the known lag with no offset search (since 2026-12-05, "T3 at the known lag"; the subsections above have old → new). The table below is from before the known-lag change. "T3" here is phase 1's, over all windows after warm-up. D4's columns are over the windows that hold a human kick, the same windows for every variant (§4.12).
- Timing = the cycles: period and phase.
- Pattern = where in the cycle kicks are expected.
- O-timing and both use the human grid at the tracker's multiple of the beat; the bar columns use 4 beats.

| track | grid fit | T1 | **T3** | D4 today | refold | O-timing | O-pattern | both | O-timing bar | both bar | dominant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| afrobeat | 0.97 | 0.53 | **0.46** | 0.47 | 0.48 | 0.81 | 0.48 | 0.69 | 0.89 | 0.90 | timing |
| amapiano | 1.00 | 0.49 | **0.30** | 0.48 | 0.53 | 0.54 | 0.53 | 0.57 | 0.58 | 0.84 | mixed |
| dnb-energetic | 0.99 | 0.33 | **0.17** | 0.24 | 0.26 | 0.28 | 0.23 | 0.30 | 0.38 | 0.53 | neither |
| dnb-liquid | 0.99 | 0.71 | **0.47** | 0.55 | 0.58 | 0.65 | 0.74 | 0.85 | 0.70 | 0.96 | pattern |
| dubstep | 0.98 | 0.22 | **0.19** | 0.23 | 0.24 | 0.42 | 0.23 | 0.42 | 0.43 | 0.57 | timing |
| trap | 1.00 | 0.73 | **0.33** | 0.33 | 0.32 | 0.36 | 0.33 | 0.43 | 0.67 | 0.97 | neither |
| reggaeton (out of the pool) | 0.90 | 0.75 | **0.22** | 0.33 | 0.39 | 0.52 | 0.44 | 0.45 | 0.59 | 0.72 | timing |
| techno-deep | 1.00 | 0.98 | **0.83** | 0.92 | 0.94 | 0.95 | 0.93 | 0.95 | 0.95 | 0.95 | neither |
| techno-dub | 1.00 | 0.67 | **0.54** | 0.57 | 0.67 | 0.75 | 0.56 | 0.76 | 0.62 | 0.85 | timing |
| techno-machine | 1.00 | 0.72 | **0.34** | 0.42 | 0.44 | 0.53 | 0.23 | 0.49 | 0.80 | 0.81 | timing |
| techno-minimal-01 | 1.00 | 1.00 | **0.48** | 0.50 | 0.61 | 0.62 | 0.94 | 0.97 | 0.72 | 0.97 | pattern |
| techno-minimal-emotion | 1.00 | 1.00 | **0.69** | 0.69 | 0.67 | 0.65 | 0.87 | 0.99 | 0.62 | 0.99 | pattern |
| goa | 1.00 | 0.99 | **0.93** | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.92 | 0.96 | neither |
| trance-infected | 1.00 | 0.99 | **0.56** | 0.59 | 0.60 | 0.63 | 0.87 | 0.98 | 0.68 | 0.98 | pattern |
| trance-party | 1.00 | 0.95 | **0.80** | 0.87 | 0.87 | 0.88 | 0.87 | 0.92 | 0.68 | 0.92 | neither |
| **mean (14, pooled)** | | 0.74 | **0.51** | 0.56 | 0.58 | 0.64 | 0.63 | 0.73 | 0.69 | 0.87 | |
| mean (all 15) | | 0.74 | **0.49** | 0.54 | 0.57 | 0.64 | 0.61 | 0.72 | 0.68 | 0.86 | |

The pooled means and the counts leave out reggaeton: its grid fits at 0.90, below §6's 0.95. "Dominant": the oracle that recovers more T3 from D4's today does so by more than 0.05, and itself recovers more than 0.05.

**On the fixed human grid** (blinky-corpus#57, run 47409864335): the O-timing and "both" columns moved on four of the five tracks whose bar moved, by at most 0.05 (trap's bar moved a whole beat, and its row is identical): afrobeat "both" 0.75 → 0.70, dubstep O-timing 0.40 → 0.42 and its bar 0.45 → 0.43. The rows above are the re-run's. The other 11 tracks are identical. So are the pooled means to two places (O-timing 0.640 → 0.641, both 0.739 → 0.735, both bar 0.872 → 0.873), the snare means and every track's "dominant". O-timing's offset search over the cycle absorbed most of the old origin's error; "both bar"'s offset fell from 15, −14 and −12 ms to under 3 ms on afrobeat, dubstep and reggaeton.

**Snares (T3s), the human snare pattern, 14 tracks (today's tracker predicts no snares):**
- at the tracker's cycles: 0.45 (0.13–0.82);
- at the human grid, at the tracker's multiple: 0.61 (0.38–0.94);
- at the human bar: **0.87** (0.62–0.99).

**What it says:**
- **The tracker predicts the next cycle's kicks well on 4 of 15 tracks** (T3 > 0.6): techno-deep, goa, trance-party and techno-minimal-emotion. On 9 it is below 0.5. The mean is 0.49 (0.490 at the known lag, 0.487 with the search), and 0.51 pooled (0.510). On techno-minimal-01 the search took a false −76 ms maximum; at the known lag that track is 0.56.
  - On the 11 earlier reviews the mean is 0.463, against 0.416 in phase 1's first table. That is 4g (#225), not a test fix: the first table was made with the integer fold. Per track, see "Phase 1" below.
- **D4 is confirmed.** Its table was identical to the provisional run. The tracker's cycles moved it by at most 0.09, on techno-minimal-01 through the offset search. Neither loss dominates overall:
  - fixing the timing gains 0.09 (0.06 against the emulated fold, `refold`);
  - fixing the pattern gains 0.07.
- **Per track it splits:**
  - timing on 4: afrobeat +0.35, dubstep +0.19, techno-dub +0.18, techno-machine +0.11; reggaeton, outside the pool, +0.19 (on the dump's cycles: +0.38, +0.19, +0.16, +0.10, +0.19);
  - pattern content on 4: techno-minimal-01 +0.44 (the offset search lowers its today), trance-infected +0.28, dnb-liquid +0.19, techno-minimal-emotion +0.19;
  - mixed on 1: amapiano (timing +0.05, pattern +0.04; neither on the dump's cycles);
  - neither on 5.
- **Where the pattern is the loss, the evidence is the cause: confirmed by D1.**
  - D4 left this check for the re-measure. Given the human kicks as its rhythm input (D1's O2, below), the tracker's T3 rises on three of the four tracks:
    - techno-minimal-01: 0.48 → 0.96;
    - techno-minimal-emotion: 0.69 → 0.99;
    - trance-infected: 0.56 → 0.92.
  - Their timing is already right (T1 0.99–1.00), and their kick events are bass events: kick-event precision 0.25, 0.35 and 0.29 (phase 2).
  - dnb-liquid is the exception: with the human kicks its period breaks (T1 0.71 → 0.59) and T3 falls to 0.39.
- **The cycle length is a third loss, confirmed.** At O-timing, a 4-beat bar instead of the tracker's multiple:
  - predicts better on 10 of 15 tracks: trap 0.36 → 0.67, techno-machine 0.52 → 0.80, dnb-energetic +0.11, and +0.02 to +0.07 on seven more (+0.04 to +0.06 on the old grid; dubstep +0.05 → +0.02);
  - predicts worse on 4: trance-party −0.18, techno-dub −0.12, goa and techno-minimal-emotion −0.04. Fewer bar-long epochs fit the fold's 792-frame buffer;
  - is the same on techno-deep.

  The tracker's cycle is about a beat most of the time on every track but dnb-liquid (§4.7's table, now confirmed). So a fixed bar is not the answer. Choosing the cycle that predicts better is (§7, new item 9).
- **The ceiling with today's evidence is 0.68 at the bar, against 0.87 for the human pattern** (both bar). At the bar the evidence leaves at least 0.1 on 10 of the 14 tracks.
- **dnb-energetic is hard even for the oracles:** 0.30 at the human grid on the tracker's multiple, 0.53 at the bar. Its kicks vary: phase 0 kick `repPred` is 0.39.
- **Snares are as predictable as kicks at the bar** (0.87 each). At the tracker's cycles they reach only 0.45, mostly because a backbeat needs at least two beats.
- **Checks:**
  - The emulated fold is within 0.07 of the tracker's own on every track, so O-timing measures today's evidence.
  - **On dnb-energetic and dubstep, O-timing's offset is −134 and −127 ms (confirmed).** The offset search places the fold's predictions about 130 ms early, about 0.4 beat at 180 BPM. On the human grid the fold's peak is not the kick there. Both are the wrong-period tracks (T1 0.33 and 0.22): the bass-flux fold learned on the tracker's wrong cycles, so its strongest bin, placed on the grid, is another sound.

**What these numbers rest on:**
- D4's own L0, L2, mutation and leakage tests (§4.12).
- `confidence_study.t3_windows`: the T3 match and offset search, tested in §4.0's L0 and in D4's cases.
- `track_grid` (D4's L0), and the test gate on every run.
- The lag: the harness's known lag (`harness_lag`, §4.0's L0) since 2026-12-05. D4's T3 ("today") is unchanged with the lag 60 ms wrong (tested); its refold and O-pattern columns are not, and moved by up to 0.05 with the known lag ("The known detection lag", above).
- Not `evaluate()` or the vote rule.

### Phase 1: how often the tracker is right, and which signals predict it

**On the tracker's own cycles (2026-12-06):** T3 0.491 → 0.487 (techno-minimal-01 0.56 → 0.48 through the offset search, afrobeat and trap +0.03), every T3 offset about 7 ms lower, T1, T2 and T4 unchanged. One vote changed: the firmware's `repPred` loses its T3 vote (0.865, 11/1, 2.75 → 0.829, 11/3, 2.45 of 14 judgeable, bar 12). Fold peakiness (12/2), firmware fold peakiness (12/2), `plpMeanReliability_` (13/1) and `agree` (T1) keep theirs. The rest of this section is on the pattern dump's cycles; "T3 on the tracker's own cycles" (above) has the per-track old → new.

**How often the tracker is right:** 15 tracks, 1714 windows of 4 s, device level.

| track | T1 period ok | T2 phase stability | T3 next-cycle kick F | T4 precision | T4 kick recall | T3 offset ms |
|---|---|---|---|---|---|---|
| afrobeat | 0.53 | 0.19 | 0.43 | 0.63 | 0.92 | −1 |
| amapiano | 0.49 | 0.17 | 0.31 | 0.70 | 0.99 | −3 |
| dnb-energetic | 0.33 | −0.03 | 0.18 | 0.71 | 0.95 | 61 |
| dnb-liquid | 0.71 | 0.08 | 0.46 | 0.79 | 0.97 | 14 |
| dubstep | 0.22 | 0.04 | 0.19 | 0.91 | 0.57 | 68 |
| trap | 0.73 | 0.06 | 0.31 | 0.46 | 0.50 | 6 |
| reggaeton | 0.75 | 0.37 | 0.23 | 0.27 | 1.00 | 11 |
| techno-deep | 0.98 | 0.51 | 0.82 | 0.76 | 0.98 | 12 |
| techno-dub | 0.67 | 0.14 | 0.55 | 0.43 | 0.78 | 8 |
| techno-machine | 0.72 | 0.03 | 0.34 | 0.80 | 0.98 | 1 |
| techno-minimal-01 | 1.00 | 0.53 | 0.56 | 0.30 | **0.99** | **7** |
| techno-minimal-emotion | 1.00 | 0.51 | 0.69 | 0.38 | 0.85 | 3 |
| goa | 0.99 | 0.54 | 0.92 | 0.32 | 1.00 | 11 |
| trance-infected | 0.99 | 0.50 | 0.59 | 0.29 | 0.99 | 11 |
| trance-party | 0.95 | 0.49 | 0.79 | 0.57 | 0.99 | 3 |
| **mean** | 0.74 | 0.28 | 0.49 | 0.55 | 0.90 | |

**At the known lag (2026-12-05, run 47457883625):** T4 and the T3 offset of techno-minimal-01 (0.97 → 0.99 kick recall, 40 → 7 ms), every offset, and T2 by up to 0.013 moved ("The known detection lag", above). The rest of this section's old → new is from before.

**Old → new on the 11 earlier tracks: T2, T3 and the offsets moved, all from 4g (#225).** The first table was made with the integer fold, and its numbers equal the integer column of the 4g table below.
- **T3:**
  - dnb-liquid 0.34 → 0.46, techno-dub 0.46 → 0.55, goa 0.79 → 0.92, trance-party 0.67 → 0.79, reggaeton 0.18 → 0.23;
  - trap 0.34 → 0.31;
  - the rest within 0.02.
- **T2:** reggaeton 0.29 → 0.37, techno-machine −0.07 → 0.02, dnb-liquid 0.06 → 0.10.
- **Offsets:** dnb-liquid 27 → 9 ms, techno-dub 22 → 4, techno-machine 16 → 2, trance-party 17 → 4.
- **T1 is unchanged.**
- **T4 moved by at most 0.01** with #249's matching once per track (amapiano kick recall 0.977 → 0.986).

**Each signal against correctness: harness and firmware signals** (`confidence`, 15 tracks). Tracks +/− count only the judgeable tracks, those with both right and wrong windows: 10 for T1, 13 for T3. A track whose AUROC is exactly 0.5 counts neither way, but counts toward n. Two bars are shown:
- **prop:** §6's bar, the owner's decision on 2026-12-04: at least ⌈9/11 · n⌉ of n judgeable tracks, 9 of 10 for T1 and 11 of 13 for T3. **This is the vote.**
- **abs:** the old fixed 9 tracks, kept for comparison with earlier tables.

Both bars also need a pooled AUROC ≥ 0.7 and a low-quartile ratio ≥ 2.

| signal | T1 AUROC | T1 +/− | T1 low-q | T3 AUROC | T3 +/− | T3 low-q | ρ T2 | ρ T3 | vote, abs | vote, prop |
|---|---|---|---|---|---|---|---|---|---|---|
| fold peakiness (pattern dump at wrap) | 0.79 | 7/3 | 4.59 | 0.81 | **12/1** | 2.74 | 0.38 | 0.60 | **T3** | **T3** |
| firmware fold peakiness (cycle start) | 0.79 | 7/3 | 4.39 | 0.80 | **12/1** | 2.69 | 0.38 | 0.57 | **T3** | **T3** |
| firmware `repPred` | 0.78 | 7/3 | 2.77 | 0.87 | **11/1** | 2.76 | 0.69 | 0.68 | **T3** | **T3** |
| `plpMeanReliability_` | 0.74 | 5/5 | 2.49 | 0.89 | **11/2** | 2.72 | 0.67 | 0.73 | **T3** | **T3** |
| firmware `agree` | 0.79 | **9/1** | 3.01 | 0.77 | 8/4 | 2.02 | 0.68 | 0.52 | **T1** | **T1** |
| firmware `repN` | 0.61 | 6/4 | 1.30 | 0.74 | 10/3 | 2.14 | 0.51 | 0.40 | T3 | no |
| firmware Q (`beat_trust`, in-sample maps) | 0.78 | 7/3 | 3.64 | 0.82 | 10/3 | 2.48 | 0.47 | 0.61 | T3 | no |
| firmware `lockSupport` | 0.80 | 6/4 | 2.88 | 0.83 | 5/5 | 2.18 | 0.75 | 0.54 | no | no |
| firmware `agree_lock` | 0.72 | 7/3 | 2.13 | 0.74 | 6/6 | 1.93 | 0.57 | 0.50 | no | no |
| `plpConfidence_` (the bias's gate) | 0.78 | 8/2 | 2.75 | 0.80 | 10/3 | 1.86 | 0.66 | 0.51 | no | no |
| `rhythmStrength` (LEDs) | 0.80 | 7/3 | 2.19 | 0.82 | 8/5 | 1.77 | 0.73 | 0.57 | no | no |
| `periodicityStrength_` | 0.80 | 8/2 | 2.35 | 0.80 | 7/6 | 1.71 | 0.73 | 0.49 | no | no |
| ACF peak | 0.80 | 8/2 | 2.35 | 0.80 | 7/6 | 1.72 | 0.73 | 0.49 | no | no |
| slot active | 0.64 | 8/2 | 2.10 | 0.66 | 8/2 | 1.68 | 0.52 | 0.32 | no | no |
| `plpNNAgreement_` | 0.50 | 7/3 | 1.46 | 0.46 | 9/4 | 1.20 | −0.24 | −0.10 | no | no |

Presence (onset recency) is 1 almost always and carries no information.

**What it says:**
- **Five signals earn a vote under both bars:**
  - for T3, fold peakiness (both readings), firmware `repPred` and `plpMeanReliability_`;
  - for T1, firmware `agree`.
- **`repN` and the firmware's Q don't earn a vote:** each is at 10 of 13 tracks, short of the proportional bar's 11. They would have voted under the old fixed 9.
- **Old → new:**
  - **`plpMeanReliability_` now earns a T3 vote** (0.76, 7/3, 1.35 on the 11 → 0.89, 11/2, 2.72). Two causes:
    - 4g raised it on the 11 (0.88, 7/2, 2.25 there today);
    - the four new tracks all point the right way.
  - **The firmware `agree` now earns a T1 vote** (0.66, 7/2, 1.74 in phase 3 → 0.79, 9/1, 3.01).
    - On the same 15 reviews before the test-gap PRs it was 0.73, 8/2, 2.85. The music gate (#253) and the parity fixes (#272) moved it.
    - It now matches the reference's `agree` (0.79, 9/1, 3.05, phase 2 below).
  - **Fold peakiness and `repPred` were near or at the bar on the 11** (peakiness 0.85, 9/0, 2.12 still). The 15 confirm them with more tracks.
- **The LED gate's signals still tell tracks apart, not moments:** `rhythmStrength`, `periodicityStrength_` and the ACF peak split 7/6 to 8/5 on T3.
- **`plpNNAgreement_` still carries nothing** (T3 AUROC 0.46).
- **Spearman's ρ for tied signals moved with #249's tie-averaged ranks.** On the same 15 tracks: presence ρ T2 0.44 → 0.03, slot active ρ T3 0.40 → 0.32. The AUROC and sign columns don't use ρ and are unchanged.

**What these numbers rest on:** §4.0's L0 (T1–T4, AUROC, Spearman with ties, the low-quartile ratio, `evaluate()`'s signs and bars, clock alignment) and its mutation checks. The firmware columns rest on RhythmSignals' L1–L4 (§4.4–§4.7: C++ units, firmware L2 on A1–A13, L3 parity against the independent references, L4 byte-identity).

### 4g on the reviews: the fold at the fractional period, per track

`fold` study, 15 tracks: the tracker as built (fractional fold) against `--plp-fold-integer=1`. At the tracker's own cycles since 2026-12-06 (run 47477670897; on the dump's cycles, control 47473874121, the means were integer 0.449 → 4g 0.491, without the search 0.441 → 0.486, median |residual| 15.7 → 7.2 ms; "T3 on the tracker's own cycles", above).

| track | T3 integer → 4g | T3 without the offset search | T2 integer → 4g | D3 residual ms |
|---|---|---|---|---|
| afrobeat | 0.38 → **0.46** | 0.38 → 0.45 | 0.20 → 0.19 | −22 → −4 |
| amapiano | 0.31 → 0.30 | 0.30 → 0.29 | 0.15 → 0.17 | −6 → −4 |
| dnb-energetic | 0.16 → 0.17 | 0.15 → 0.16 | −0.02 → −0.03 | 96 → 51 |
| dnb-liquid | 0.36 → **0.47** | 0.35 → 0.46 | 0.05 → 0.08 | 21 → 2 |
| dubstep | 0.19 → 0.19 | 0.17 → 0.18 | 0.02 → 0.04 | 23 → 30 |
| trap | 0.34 → **0.33** | 0.34 → 0.34 | 0.07 → 0.06 | 3 → −0 |
| reggaeton | 0.19 → 0.22 | 0.19 → 0.22 | 0.29 → 0.37 | 5 → −1 |
| techno-deep | 0.83 → 0.83 | 0.83 → 0.82 | 0.51 → 0.51 | −3 → −3 |
| techno-dub | 0.46 → **0.54** | 0.45 → 0.54 | 0.15 → 0.14 | 22 → 2 |
| techno-machine | 0.32 → 0.34 | 0.32 → 0.34 | −0.07 → 0.03 | 11 → 3 |
| techno-minimal-01 | 0.42 → **0.48** | 0.34 → 0.56 | 0.54 → 0.53 | −43 → −76 |
| techno-minimal-emotion | 0.60 → **0.69** | 0.60 → 0.69 | 0.46 → 0.51 | −8 → −5 |
| goa | 0.81 → **0.93** | 0.81 → 0.93 | 0.54 → 0.54 | −6 → 2 |
| trance-infected | 0.80 → **0.56** | 0.80 → 0.56 | 0.55 → 0.50 | 9 → 2 |
| trance-party | 0.68 → **0.80** | 0.68 → 0.80 | 0.48 → 0.49 | 11 → 0 |
| **mean** | **0.458 → 0.487** | 0.450 → 0.490 | 0.261 → 0.276 | median \|residual\| 10.9 → 2.7 |

T1 is the same under both folds on every track. Drum F is 0.626 → 0.627.

**What it says:**
- **4g holds on 15 reviews:** T3 +0.029 on the mean, +0.040 without the offset search. On the dump's cycles it was +0.041 and +0.045 (and +0.047 on the 11). techno-minimal-01's search maximum (above) costs 4g's side 0.08 there.
  - It is better by more than 0.02 on 9 tracks and worse on 1: trance-infected −0.24. trap is now −0.01; on the dump's cycles it was −0.03, and trance-infected −0.19.
  - The median accent residual falls from 10.9 to 2.7 ms.
- **The flag is confirmed: 4g makes trance-infected worse,** 0.80 → 0.56 (0.78 → 0.59 on the dump's cycles), and T2 falls there too (0.55 → 0.50).
  - It is not the offset search: without it T3 falls the same way (0.80 → 0.56).
  - Its residual is small under both folds (9 and 2 ms; 16 and 11 on the dump's cycles).
  - **Why (explained 2026-12-05, `fold` mode's prediction detail, #297, run 47456102297): 4g is right, and the integer fold was right by accident.** The candidate above holds, with two bass notes, not one. The table is on the dump's cycles; on the tracker's (run 47477670897), precision / recall are 0.59 / 1.00 → 0.36 / 0.89 and predicted kicks per cycle 1.43 → 2.09, the same picture:

    | trance-infected | integer fold | 4g |
    |---|---|---|
    | T3 precision / recall | 0.52 / 1.00 | 0.34 / 0.95 |
    | predicted kicks per cycle | 1.56 | 2.22 |
    | cycles predicting 2 or more | 34% | 74% |
    | predictions at 0.44–0.50 / 0.69–0.75 of the cycle (matched) | 15 (0) / 49 (0) | 81 (0) / 108 (0) |
    | mean pattern: kick bins 0, 1 | 0.97, 0.52 | 1.00, 0.29 |
    | mean pattern: bass notes at 0.48 and 0.74 of the beat | 0.34, 0.28, 0.20 / 0.38, 0.29, 0.19 (bins 13–15 / 20–22) | 0.48 / 0.48 (bins 13 / 20) |

    - The tracker holds the beat (×1) in every window under both folds. The loss is in precision, over the whole track wherever the bass line plays: both folds score 0.9–1.0 at 28–36 s, where it doesn't.
    - The extra predictions are the bass line's off-beat 8th and last 16th of each beat, and none is a kick. The integer fold drifts 27 − 26.786 = 0.21 frame per epoch, 2.6 frames over its 12 epochs: it smeared those narrow bass-flux peaks over three bins, below the 0.5 peak threshold. 4g folds them in place, at the threshold.
    - So it is the evidence: the fold source is bass flux, and here the kick events are bass events. With the human kicks as its input the tracker's T3 is 0.92 on this track (D1). That is D4's pattern-content loss.
    - trap's −0.03 on the dump's cycles was the same kind, smaller: precision 0.19 → 0.18, recall 0.49 → 0.45. On the tracker's cycles it is −0.01 (precision 0.20 → 0.20, recall 0.46 → 0.45).
- **No step back:** 4g stays. It is a correctness fix (the synthetic residual is within a frame at every tempo, below), and it is net +0.03 on the reviews (+0.04 without the offset search). trance-infected's loss is the evidence question of D4's pattern tracks, not the fold's arithmetic.

The 18-track corpus gate (`tracker-ab.yml`, ADTOF labels, run after #225) is unchanged by the test-gap PRs, which didn't touch the tracker:

| | integer fold | fractional fold (4g) |
|---|---|---|
| phase excess (mean) | 0.078 | 0.081 |
| lock / worst 20 s | 0.170 / 0.156 | 0.174 / 0.160 |
| tempo gate | 0.688 | 0.688 |
| `repS` | 0.714 | 0.713 |
| kick recall ±50 ms / drum F | 0.890 / 0.620 | 0.889 / 0.620 |

No gate regresses.

**Synthetic tempos (`fractional`; at the tracker's own cycles since 2026-12-06, run 47477675586; before → now):**

| BPM | period − integer (frames) | predicted shift ms | residual ms, integer fold | residual ms, 4g |
|---|---|---|---|---|
| 120 | 0.25 | −13 | −1 → −8 | 7 → −1 |
| 122 | −0.26 | 14 | 18 → 9 | 8 → 0 |
| 123 | 0.50 | −26 | −8 → −12 | 8 → 1 |
| 125 | 0.00 | 0 | 7 → 0 | 7 → 0 |
| 126.7 | −0.41 | 22 | 19 → 10 | 6 → −1 |
| 128 | 0.30 | −16 | −3 → −9 | 8 → 0 |
| 131.3 | 0.57 | −30 | −26 → −28 | 8 → 0 |
| 135 | −0.23 | 12 | 14 → 8 | 6 → −1 |

The integer fold's residual follows the predicted shift (correlation 0.95 both times). 4g's residual was 6–8 ms at every tempo on the dump's cycles and is now within ±1.2 ms. The constant 7 ms was the dump's late cycle starts ("T3 on the tracker's own cycles", above), not the fold.

**Tests (R9):**
- L2 (independent): the residual is within a frame at four tempos far from an integer period, and larger with the old fold (`test_rhythm_harness.py`).
- L3: `fold_reference.py` folds from the definition (numpy, epochs at the fractional period). `test_fold_reference.py` checks that reference on pulse trains, then checks the firmware's accent against it on six tempos. The integer fold must fail both checks.
- Mutation: done.

### D3: where the T3 offset comes from (after 4g)

All values in ms; "residual" = T3 offset − (bass-flux delay − detection lag). The detection lag is the harness's known 23.7 ms on every track (`harness_lag.ONSET_S`, since 2026-12-05; the search's per-track lag is the cross-check column). **"→": the dump's cycles → the tracker's own** (2026-12-06; control run 47473889924 → run 47477685859; "T3 on the tracker's own cycles", above). The dump's starts lagged the audio by the row's latency, a median 7 ms in the harness, so every steady track's offset, residual and phase after the kick fall by about 7 ms.

| track | the search's lag (cross-check) | kick → bass-flux peak | T3 offset | residual | phase 0 after the kick |
|---|---|---|---|---|---|
| afrobeat | 22 | 20 | −1 → −7 | 3 → −4 | 23 → 16 |
| amapiano | 21 | 19 | −3 → −9 | 2 → −4 | 21 → 15 |
| dnb-energetic | 28 | 32 | 61 → 59 | 53 → 51 | 84 → 83 |
| dnb-liquid | 29 | 27 | 14 → 5 | 10 → 2 | 38 → 29 |
| dubstep | 29 | 37 | 68 → 43 | 55 → 30 | 92 → 67 |
| trap | 27 | 20 | 6 → −4 | 10 → 0 | 30 → 20 |
| reggaeton | 22 | 28 | 11 → 2 | 7 → −1 | 35 → 26 |
| techno-deep | 24 | 30 | 12 → 4 | 5 → −3 | 35 → 28 |
| techno-dub | 27 | 22 | 8 → 0 | 10 → 2 | 32 → 24 |
| techno-machine | 23 | 18 | 1 → −3 | 7 → 3 | 25 → 21 |
| techno-minimal-01 | **−10 (ambiguous with 220)** | 24 | 7 → **−76** | 7 → **−76** | 30 → −52 |
| techno-minimal-emotion | 23 | 24 | 3 → −5 | 2 → −5 | 27 → 19 |
| goa | 20 | 26 | 11 → 4 | 8 → 2 | 34 → 28 |
| trance-infected | 26 | 24 | 11 → 2 | 11 → 2 | 35 → 25 |
| trance-party | 22 | 20 | 3 → −3 | 6 → 0 | 27 → 20 |

**What it says:**
- **The offset is explained (2026-12-06).** The median residual is 0.0 ms. It was 7 ms on the dump's cycles, and that 7 ms was the dump's late starts, not the tracker. 4g had already removed the 19–29 ms residuals (trance-party, techno-machine, techno-dub, dnb-liquid).
  - On the tracks with a stable period the residual is −5 to +3 ms.
  - Only the two wrong-period tracks are far off (dnb-energetic 51 ms, dubstep 30), where an offset means little.
  - techno-minimal-01's −76 ms is the offset search taking a false maximum on a dense, low-precision track ("T3 on the tracker's own cycles", above). Without the search its T3 is 0.56.
- **Phase 0 lands 15–29 ms after the kick on the tracks with a stable period** (median 22 ms). That is the bass-flux peak's delay (18–31 ms) plus a residual of a few ms.
- **The output phase is not the cause:** the output and internal phases gave the same offset on every track. T3's cycles no longer read either: they are the tracker's reports, on the audio clock (`test_tracker_cycles_are_on_the_audio_clock`, A1).
- **techno-minimal-01's detection lag of −10 ms was a scorer artifact, not a negative latency. Resolved 2026-12-05.**
  - The lag search (blinky_scoring's `estimate_lag`) logs it as **ambiguous**: −10 ms (245 matches) against 220 ms (237), which McNemar's test can't tell apart. Its detections are dense (T4 precision 0.30), so the match count is flat.
  - A tie went to the lag nearest the simulated rig's prior of 0 ms: the −10 ms plateau, not the detector's 20–29 ms.
  - The studies now score every review at the harness's known lag, 23.7 ms, with the search as a cross-check that flags this track on every run. This track's T3 offset is now 7 ms, among the other tracks' −3 to 14 ms. Its residual and phase after the kick were already normal, because both subtract the same lag.
  - The median residual was still 7.2 ms then. It is 0.0 ms on the tracker's cycles.

**What these numbers rest on:** D3's L2 on A1 and A7, the `plp_phase` column's L2 and the reports' audio-clock L2 (§4.3); `detection_lag`'s L0 (§4.0); `test_t3_cycles.py`.

### D1: the tracker on the human kicks: input or decisions?

**On the tracker's own cycles (2026-12-06):** mean T3 real 0.491 → 0.487, O1 0.599 → 0.600, O2 0.623 → 0.655, O3 0.574 → 0.585. T1 and T2 are identical. What D1 says is unchanged. The rest of this section is on the pattern dump's cycles; "T3 on the tracker's own cycles" (above) has the per-track old → new.

The rhythm sources were replaced by pulses at the human kicks, each placed at its own track's kick → bass-flux delay.
- O1: source 0 only.
- O2: all three sources.
- O3: kicks and snares into all three.

| | T1 period | T2 stability | T3 kick prediction |
|---|---|---|---|
| real input (15 / 11) | 0.737 / 0.685 | 0.276 / 0.219 | 0.491 / 0.463 |
| O1 | 0.753 / 0.676 | 0.302 / 0.225 | 0.599 / 0.492 |
| O2 | 0.704 / 0.604 | 0.325 / 0.246 | 0.623 / 0.514 |
| O3 | 0.684 / 0.577 | 0.334 / 0.259 | 0.574 / 0.450 |

**Per track:**
- **Perfect kick input improves the pattern on some tracks**, with O2:
  - trap 0.31 → 0.62, reggaeton 0.23 → 0.50;
  - the three pattern-loss tracks of D4: techno-minimal-01 0.56 → 0.93, techno-minimal-emotion 0.69 → 0.99, trance-infected 0.59 → 0.92.
- **It does not improve the period on average** (T1 0.74 → 0.70): with O2, dnb-energetic falls to 0.00, amapiano to 0.33, dubstep to 0.18, techno-machine to 0.27.
- **Adding snares (O3) fixes the drum & bass periods but breaks trap and amapiano:** dnb-energetic 0.64, dnb-liquid 0.87, trap 0.22, amapiano 0.11.
- **afrobeat is the one track where the input is the period's bottleneck:** T1 0.53 → 0.99 with O1.

**Old → new:**
- **Real input's T3 is +0.047 on the 11** (0.416 → 0.463): that's 4g.
- **The oracles' T1 moved on two tracks with the pulse placement fix** (#249: round, not ceil). Against the same 15 reviews before it:
  - dnb-liquid O2 0.38 → 0.59;
  - dnb-energetic O3 0.43 → 0.64.
- **The oracles' mean T3 moved by up to 0.03.** On the 11, O2's T3 is 0.523 (0.550 in the first table, which was also before 4g).

**What it says (unchanged):** the period decision is the bottleneck, not the kick signal, on most tracks. Given perfect kicks, the ACF candidate scoring still chooses wrong periods on syncopated material. Which evidence finds the beat depends on the genre: kicks for four-on-the-floor, kicks with snares for breakbeats. **New:** on the three steady tracks where D4 found the pattern to be the loss, the kick input is the bottleneck for T3.

**What these numbers rest on:** D1's L0 (the oracle's frame placement, Python and harness) and L2 (A1, shifted kicks, the passthrough byte-identity), and its mutation checks (§4.1).

### D2: the pattern bias on vs off, per reviewed track

**On the tracker's own cycles (2026-12-06):** only the T3 window classes move. 12 tracks now have both classes (10 before); the bias adds +0.005 in T3-right windows and +0.002 in T3-wrong ones (+0.008 / +0.001 before); techno-minimal-01's wrong-window cost is −0.017 → −0.012. Drum F, precision and recall are unchanged, and so is the conclusion. The rest of this section is on the pattern dump's cycles; "T3 on the tracker's own cycles" (above) has the per-track old → new.

Drum F with the bias at its default and at 0 (`bias_tracks`), and the same inside windows where the bias-on run's T3 ≥ 0.5 (right) and < 0.5 (wrong).

| track | drum F on / off | precision on / off | kick R on / off | Δ drum F, T3 right | Δ drum F, T3 wrong |
|---|---|---|---|---|---|
| techno-deep | 0.791 / 0.736 | 0.690 / 0.610 | 0.984 / 0.984 | +0.058 | – |
| trance-party | 0.667 / 0.625 | 0.508 / 0.461 | 0.989 / 0.989 | +0.043 | +0.015 |
| dnb-liquid | 0.850 / 0.829 | 0.750 / 0.712 | 0.964 / 0.982 | +0.018 | +0.032 |
| goa | 0.480 / 0.466 | 0.316 / 0.303 | 1.000 / 1.000 | +0.014 | – |
| techno-minimal-emotion | 0.477 / 0.469 | 0.330 / 0.320 | 0.857 / 0.878 | +0.009 | **−0.018** |
| techno-minimal-01 | 0.449 / 0.444 | 0.291 / 0.286 | 0.991 / 0.995 | +0.007 | **−0.017** |
| afrobeat | 0.715 / 0.711 | 0.597 / 0.589 | 0.923 / 0.923 | +0.009 | 0.000 |
| amapiano | 0.812 / 0.806 | 0.685 / 0.676 | 0.991 / 0.994 | +0.004 | +0.008 |
| dnb-energetic, reggaeton, techno-dub, techno-machine, trance-infected | within ±0.005 | | | | |
| dubstep | 0.675 / 0.686 | 0.883 / 0.885 | 0.573 / 0.594 | – | −0.011 |
| trap | 0.542 / 0.557 | 0.457 / 0.464 | 0.508 / 0.540 | −0.010 | −0.016 |

"–": the track has no windows of that class.

**What it says:**
- **The bias helps:** mean drum F +0.010 (up on 10 tracks, down on 2), up to +0.055 on techno-deep, all through precision.
- **It costs a little on dubstep and trap** (−0.011, −0.015), through kick recall.
- **Changed: it helps less where the pattern is wrong.**
  - On the 10 tracks with both kinds of window, it adds +0.008 in the right windows and +0.001 in the wrong ones.
  - On the 11 earlier tracks the two stay alike (+0.008 / +0.007), as the first table said.
  - The difference is two new tracks: on techno-minimal-01 and techno-minimal-emotion the bias costs about 0.02 in the windows where the pattern is wrong and helps in the right ones. That is Vogl's prediction, seen on two tracks.
  - The first table's split also predated 4g, which moved windows between the classes. The window-edge fix (#249) moved the split by at most 0.002 (amapiano).
- **Consequence, unchanged in kind:** 4d stays where it is. The bias is net positive. Gating it by trust could recover about 0.02 in the wrong windows of the two minimal tracks plus the ~1.5 points on dubstep and trap.

**What these numbers rest on:** D2's L2 (A1 with graded ghost hats: the bias only removes detections, and removes off-pattern ones) and L0 (each detection in one window class, pairs matched once per track), and determinism (§4.2).

### Phase 2: the reference signals on the reviewed tracks

**On the tracker's own cycles (2026-12-06):** the fold's T3 is phase 1's (0.487). S3's bins are 0.418 → 0.416 (trance-infected 0.59 → 0.55: S3 loses to the fold on 12 of 15 now). S5's `dPhaseMs` moves toward 0 on the steady tracks (goa −13.5 → −8.0, techno-deep −15.2 → −10.1, trap +10.8 → +1.8), and no reference signal's vote changed (`repPred` 13/0 → 13/1). S1, events and kick-event tables are unchanged. The rest of this section is on the pattern dump's cycles; "T3 on the tracker's own cycles" (above) has the per-track old → new.

**S1 period supervisor** (revised rule, §4.5):

| track | flips/min, today | switches/min, S1 | T1 today | T1 S1 | old → new T1 S1 |
|---|---|---|---|---|---|
| afrobeat | 56.2 | 3.5 | 0.53 | 0.51 | (new track) |
| amapiano | 39.7 | 2.3 | 0.49 | **0.48** | 0.54 → 0.48 |
| dnb-energetic | 88.9 | 3.0 | 0.33 | **0.29** | 0.21 → 0.29 |
| dnb-liquid | 33.6 | 0.6 | 0.71 | 0.79 | 0.82 → 0.79 |
| dubstep | 69.2 | 1.0 | 0.22 | **0.14** | 0.14 |
| trap | 68.4 | 2.1 | 0.73 | 0.89 | 0.90 → 0.89 |
| reggaeton | 44.1 | 0 | 0.75 | **1.00** | 0.89 → 0.76 → 1.00 |
| techno-deep | 7.9 | 0 | 0.98 | 1.00 | 1.00 |
| techno-dub | 49.3 | 0.6 | 0.67 | 0.88 | 0.76 → 0.88 |
| techno-machine | 88.2 | 0.9 | 0.72 | 0.84 | 0.84 |
| techno-minimal-01 | 0.5 | 0 | 1.00 | 1.00 | (new track) |
| techno-minimal-emotion | 0 | 0 | 1.00 | 1.00 | (new track) |
| goa | 8.8 | 0 | 0.99 | 1.00 | 1.00 |
| trance-infected | 11.4 | 0 | 0.99 | 1.00 | (new track) |
| trance-party | 23.1 | 0 | 0.95 | 1.00 | 1.00 |

- **Fewer flips:** S1 cuts flips from up to 89 a minute to at most 3.5.
- **T1:** mean 0.737 → 0.788 (0.772 before #298). Better on 9 tracks (by more than 0.02 on 5); worse on dnb-energetic (−0.04), dubstep (−0.08), afrobeat (−0.02) and amapiano (−0.01).
- **It still fails its acceptance rule** (no track down by more than 0.02): it locks the dominant wrong family on the stably wrong tracks.
- **Old → new: the reference's S1 fixes moved 5 tracks.** On the same 15 reviews before the test-gap PRs:
  - trap 0.73 → 0.89, techno-dub 0.81 → 0.88;
  - amapiano 0.54 → 0.48, afrobeat 0.50 → 0.51, dnb-energetic 0.28 → 0.29.

  The fixes are #251's re-open, which reads ended cycles of the lock-following S3, and #272's evidence, window and boundary rules. The rest of the change from the first table (reggaeton 0.89 → 0.76) predates them: the run before the test-gap PRs already read 0.76.
- **reggaeton: the study's S1 wasn't the chip's (found and fixed 2026-12-05, #298; §10 item 7).** It read 0.76 because the study's S3, and so its re-open, differed from the chip's at the first lock, and the two locks (×1 and ×4, one family) then disagreed about a ×8 from 86 s. With the study on the tracker's cycle reports and one lock rule on every side, its lock equals the chip's at every decision on all 15 reviews (`lock_parity`, run 47465530573), and L3 now checks that on every harness run. The other 14 tracks move by at most 0.002 (amapiano 0.483 → 0.485, dnb-energetic 0.292 → 0.291).
  - **Runs:** before, staging `66c75f0` (47469427993); after, #298's head (47469574528).
- **S1 by T3: not measurable from these outputs.** S1 is reported only, so the tracker's cycles, and T3, always follow today's period.
  - **A bound from the windows:** S1 changes which period is right in 227 of 1709 windows (13%). It is right on 134 where today's period is wrong, and wrong on 93 where today's is right.
  - Today's T3 in both sets is about 0.20, against 0.57 where both are right.
  - Even if every one of S1's 134 windows predicted as well as the steady ones, the mean T3 would rise by at most about 0.03 (134 × 0.37 / 1709), less what the 93 would lose.
  - Measuring it needs the harness to run the tracker's cycles on the lock (4c's L7), a follow-up tool. The bound says S1's T1 gain is worth little to the pattern. The question for the period is the cycle length (D4), not the family flips.

**Kick events** (un-biased bass-flux picker, δ 0.02 leave one track out; unchanged by the integer-frame presence gate at three decimals):
- recall 0.60–1.00, precision 0.25–0.97;
- excellent on four-on-the-floor (techno-machine F 0.98, techno-deep 0.90);
- poor where bass lines move under the kicks: techno-minimal-01 precision 0.25, trance-infected 0.29, reggaeton 0.31, dnb-liquid 0.35, techno-minimal-emotion 0.35, amapiano 0.49.

So the "kick-band" events are bass events, on 6 of 15 tracks now.

**S3 section memory vs the fold, next-cycle kick prediction (T3):**

| track | fold | S3 bins | | track | fold | S3 bins |
|---|---|---|---|---|---|---|
| afrobeat | 0.43 | 0.30 → 0.40 | | techno-dub | 0.55 | 0.14 → 0.35 |
| amapiano | 0.31 | 0.12 → 0.15 | | techno-machine | 0.34 | 0.32 → 0.31 |
| dnb-energetic | 0.18 | 0.07 → 0.05 | | techno-minimal-01 | 0.56 | 0.61 → 0.45 |
| dnb-liquid | 0.46 | **0.56 → 0.59** | | techno-minimal-emotion | 0.69 | 0.52 → 0.48 |
| dubstep | 0.18 | 0.01 → 0.02 | | goa | 0.92 | **0.90 → 0.95** |
| trap | 0.31 | 0.04 → 0.12 | | trance-infected | 0.59 | 0.59 → 0.59 |
| reggaeton | 0.23 | 0.00 → 0.21 | | trance-party | 0.79 | 0.62 → 0.77 |
| techno-deep | 0.82 | **0.82 → 0.84** | | **mean** | **0.49** | **0.37 → 0.42** |

"→": S3 on the tracker's cycle reports, each cycle scored when the next is reported (#298; runs 47469427993 → 47469574528). Before, it ran on the pattern dump's wraps, which miss some of the tracker's cycles and add others (§10 item 7).

- **S3's bins lose to the fold on 11 of 15 tracks** (12 before #298). They win on dnb-liquid, techno-deep and goa, and tie on trance-infected; techno-minimal-01 is a loss now (0.45 against 0.56).
  - The first table said 9 of 11, with goa the one win; on the same 11 it is now 10 of 11, and goa is a loss (0.90 against the fold's 0.92).
  - The changes are the snap and the cycle-edge and family fixes (#225, #226), plus 4g, which raised the fold.
- **The cause is unchanged:** S3's evidence is the bass events above, so its pattern includes bass notes. The fold, built from the same bass flux but at the tracker's period and phase, predicts better.
- **As a confidence, S3 is the best signal there is** (`repPred`: T3 13/0, below).

**S5 synchrony** (unchanged): its `dPhaseMs` is −13 to −21 ms on goa, techno-deep and techno-minimal-01, −8 to −10 ms on techno-dub, techno-machine, trance-party and trance-infected, and within ±5 ms on 7 tracks. Trap reads +11. It agrees in sign with D3's residual where the predictions are late.

**The tracker's phase overshoots (L2 scenario A7, unchanged).** After a 40 ms kick displacement, the phase runs 20–62 ms early for about 10 s before it settles. It does the same when the displacement ends. Phase correction itself creates this error; it is 4f's case (§7 item 7).

**Each reference signal against correctness** (15 tracks; bars as in phase 1):

| signal | T1 AUROC | T1 +/− | T1 low-q | T3 AUROC | T3 +/− | T3 low-q | vote, abs | vote, prop |
|---|---|---|---|---|---|---|---|---|
| S3 `repPred` | 0.80 | 8/2 | 3.08 | **0.88** | **13/0** | 2.93 | **T3** | **T3** |
| fold peakiness | 0.79 | 7/3 | 4.59 | 0.81 | **12/1** | 2.74 | **T3** | **T3** |
| S2 `agree` (live high vote) | 0.79 | **9/1** | 3.05 | 0.77 | 8/4 | 2.01 | **T1** | **T1** |
| S3 `repN` | 0.65 | 7/3 | 1.84 | 0.76 | 10/3 | 2.33 | T3 | no |
| S1 `lock_support` | 0.77 | 7/3 | 2.62 | 0.81 | 7/3 | 2.12 | no | no |
| S2 `agree`, kicks only | 0.75 | 8/2 | 2.86 | 0.76 | 9/3 | 2.04 | no | no |
| S2 `agree_lock` | 0.72 | 7/3 | 2.10 | 0.74 | 6/6 | 1.93 | no | no |
| S5 `sync` | 0.66 | 7/3 | 1.69 | 0.69 | 9/4 | 1.64 | no | no |
| `plpConfidence_` (today) | 0.78 | 8/2 | 2.75 | 0.80 | 10/3 | 1.86 | no | no |

- **#298 (the study's S1 and S3 on the tracker's cycles, 2026-12-05) moved the S3 and S1 rows:** `repPred` 0.76, 5/5, 2.92 / 0.85, 13/0, 2.93 → 0.80, 8/2, 3.08 / 0.88, 13/0, 2.93; `repN` T3 0.72 → 0.76; `lock_support` 0.77, 8/2 / 0.83, 8/2 → 0.77, 7/3 / 0.81, 7/3; `agree_lock` 0.74 / 0.73 → 0.72 / 0.74. No vote changed. The firmware's own `repPred`, `repN` and `beat_trust` (phase 1) moved by at most 0.002 in AUROC, and 4a's Q by at most 0.001 (runs 47469430584 → 47467777529, 47469433359 → 47467779837); the chip's lock didn't move.
- **Old → new (the first table: 11 tracks):**
  - `repPred` 0.83, 8/2, 1.93 → 0.85, 13/0, 2.93: it now votes, as the phase 3 re-run already found (9/0 on the 11).
  - S2 `agree` 0.73, 8/1, 1.93 → 0.79, 9/1, 3.05: it now votes for T1.
  - `lock_support` 0.68, 6/3 → 0.77, 8/2 on T1: closer, still short.
- **What phase 2 says, revised:**
  1. **For tempo,** S2's agreement with the period in force flags a wrong period, and earns the T1 vote (reference and chip alike).
  2. **For pattern and phase,** `repPred` and fold peakiness are the best flags, and both earn the T3 vote. `repPred` is the more consistent now (13/0).
  3. **S1 is not ready to take control:** it locks the wrong family on the stably wrong tracks.
  4. **The kick-band events are bass events** on 6 of 15 tracks. Anything built on them inherits bass-line noise.

**What these numbers rest on:** the reference's L1 (known-answer units for S1–S5, the events and the boundaries, §4.4–§4.8), L2 (A1–A13 through the harness), its mutation checks, the δ fit's leak test, the R3 byte-identity test on every reviewed track (in the test gate), and §4.0's scorer tests.

### Phase 0: the labelled music itself (15 complete reviews)

Repetition tracker on the human kicks and snares, separately, at the human bar (bins of 32 ms), with the cycle-edge fix.

**Mean `repPred` over tracks, by half-life:**

| class | 1 s | 2 s | 4 s | 8 s | 16 s | 32 s | no forgetting |
|---|---|---|---|---|---|---|---|
| kick | −0.02 | 0.22 | 0.44 | 0.60 | 0.69 | 0.73 | 0.76 |
| snare | −0.36 | −0.03 | 0.29 | 0.50 | 0.62 | 0.67 | 0.72 |

**Per track at 8 s, kick and snare:**

| track | kick | snare | | track | kick | snare |
|---|---|---|---|---|---|---|
| afrobeat | 0.42 | 0.41 | | techno-dub | 0.60 | 0.39 |
| amapiano | 0.53 | 0.53 | | techno-machine | 0.64 | 0.25 |
| dnb-energetic | 0.39 | 0.68 | | techno-minimal-01 | 0.73 | 0.53 |
| dnb-liquid | 0.67 | 0.76 | | techno-minimal-emotion | 0.72 | 0.41 |
| dubstep | 0.34 | 0.44 | | goa | 0.71 | 0.56 |
| trap | 0.65 | 0.66 | | trance-infected | 0.72 | 0.54 |
| reggaeton | 0.53 | 0.56 | | trance-party | 0.68 | 0.33 |
| techno-deep | 0.69 | 0.47 | | | | |

**On the fixed human grid** (blinky-corpus#57, run 47409881089; "The human grid fixed", below): the five tracks whose bar moved changed by at most 0.05 at 8 s, all up but techno-dub's kick (0.61 → 0.60). Reggaeton's snare rose most (0.51 → 0.56), then techno-dub's snare (0.35 → 0.39). The means rise by at most 0.01. Kicks now lead on 10 of 15, not 11: reggaeton's snare passes its kick. No conclusion below changes.

**Old → new:** the first table predated the cycle-edge fix (a kick just before the next cycle start was credited to the wrong cycle).
- **On the same 11 tracks:** kick 0.54 → 0.58 at 8 s and 0.69 → 0.73 with no forgetting; snares unchanged (0.50, 0.71). The phase 3 re-run had found the same.
- **Per track:** techno-machine 0.57 → 0.64, goa 0.65 → 0.71, techno-deep 0.56 → 0.69, dnb-liquid 0.50 → 0.67, trance-party 0.62 → 0.68.
- **With the 4 new tracks** (three steady four-on-the-floor), kicks lead on 11 of 15 (7 of the 11).

**What it says:**
- **The music rewards long memory** (unchanged). Every track and both classes predict best with no forgetting, and 8 s gives up 0.12–0.17 against 32 s. S3 builds up counts with `T_half` ≥ 32 s.
- **Kicks are slightly more predictable than snares, by genre.** In techno and trance the kick is the steady part, in drum & bass the snare is.
- **Even perfect labels top out near 0.7–0.76.** Bars vary (fills, two-bar patterns folded on one bar), so `repPred` is not a "has it locked" flag near 1.
- **Novelty almost never fired** on the labels: S4 stays unjudged.

**What these numbers rest on:** S3's L1 (the 8 repetition tests, the count ceiling, cycle edges, families) and its L1 regression (§4.7).

### Phase 3: the chip's S1 lock (reported only)

The firmware's lock against today's period (`confidence`; T1 over the windows after the first lock):

| track | T1 today | T1 lock | | track | T1 today | T1 lock |
|---|---|---|---|---|---|---|
| afrobeat | 0.53 | 0.51 | | techno-dub | 0.67 | 0.87 |
| amapiano | 0.49 | 0.49 | | techno-machine | 0.72 | 0.87 |
| dnb-energetic | 0.33 | **0.31** | | techno-minimal-01 | 1.00 | 1.00 |
| dnb-liquid | 0.71 | 0.79 | | techno-minimal-emotion | 1.00 | 1.00 |
| dubstep | 0.22 | **0.14** | | goa | 0.99 | 1.00 |
| trap | 0.73 | 0.89 | | trance-infected | 0.99 | 1.00 |
| reggaeton | 0.75 | 1.00 | | trance-party | 0.95 | 1.00 |
| techno-deep | 0.98 | 1.00 | | | | |

- **The lock raises T1 on 9 tracks** (reggaeton 0.75 → 1.00, techno-dub 0.67 → 0.87, trap 0.73 → 0.89, techno-machine 0.72 → 0.87, dnb-liquid 0.71 → 0.79). It is worse on the two stably wrong tracks (dnb-energetic 0.33 → 0.31, dubstep 0.22 → 0.14), on afrobeat (−0.02) and amapiano (−0.01).
- **Old → new:** the chip-side fixes (#253's re-open on ended cycles, #272's parity fixes) moved the chip's lock by at most 0.015 in T1 (dnb-energetic 0.29 → 0.31, amapiano 0.50 → 0.49).
- **The chip carries the two best "is the pattern about to be wrong?" flags,** peakiness and `repPred`, and both earn the T3 vote on 15 reviews (phase 1's table). S1 is still not ready to take the period.

### 4a: the trust Q (offline; the beat gate is parked)

**On the tracker's own cycles (2026-12-06):** Q_min 0.83, 13/0 → 0.84, 12/2; product 12/1 → 12/2 on T3, and it loses its T1 vote (0.80, 9/1 → 0.79, 7/3); min on firmware inputs 12/1 → 12/2. The three Q variants keep their T3 votes. The single components lose theirs (peakiness, firmware peakiness, `repPred`: 11/3 each, bar 12). The matched thresholds are Water 0.042 → 0.010 and Fire 0.470 → 0.411; the chip's maps aren't refitted (the gate is parked). The rest of this section is on the pattern dump's cycles; "T3 on the tracker's own cycles" (above) has the per-track old → new.

**Offline** (`trust_study.py`; maps fitted leaving one track out). Q is judged here for the tracker's own use: whether it predicts pattern-prediction failure.

| Q variant | T3 AUROC | T3 +/− | T3 low-q | T1 AUROC | T1 +/− | vote, abs | vote, prop |
|---|---|---|---|---|---|---|---|
| peakiness at the cycle start | 0.73 | 12/1 | 2.72 | 0.73 | 8/2 | T3 | T3 |
| firmware peakiness | 0.71 | 11/2 | 2.66 | 0.72 | 8/2 | T3 | T3 |
| S3 `repPred` (firmware) | 0.84 | 12/1 | 2.51 | 0.75 | 7/3 | T3 | T3 |
| **Q = min of the two maps** | **0.83** | **13/0** | **2.73** | 0.79 | 8/2 | **T3** | **T3** |
| product of the two maps | 0.83 | 12/1 | 2.69 | 0.80 | 9/1 | T1, T3 | T1, T3 |
| Q = min, firmware inputs | 0.82 | 12/1 | 2.57 | 0.78 | 8/2 | T3 | T3 |
| `rhythmStrength` (today's gate) | 0.82 | 8/5 | 1.77 | 0.80 | 7/3 | no | no |

- **Q still beats its components within tracks** (13/0 against 12/1), though not on pooled AUROC: `repPred` alone is 0.84. On the firmware inputs it is 12/1 since the known lag (13/0 before; "The known detection lag", above).
- **Old → new (the first table: 11 tracks):** Q_min 0.87, 9/0, 2.10 → 0.83, 13/0, 2.73. The 4 new tracks lower the pooled AUROC and raise the signs and the low-quartile ratio.
- **The test-gap fixes moved Q by at most 0.007 in AUROC.** On the same 15 reviews before them, Q_min was 0.830 and `repPred` 0.837. The firmware's `repPred` follows the chip's lock, and the parity fixes moved the lock (phase 3 above). That is a second path from #272 to `repPred` besides change 7 (silence on off-lock cycles), which the first note expected to touch nothing on the reviews.

**Not re-measured: the beat gate and the box review** (LEDs parked, owner 2026-12-03). `beatgatetrust` stays off. What was found on the box (2026-12-03, 11 reviews) still stands:
- a small gain on the nRF52840 (Water: wrong when shown 0.233 → 0.210, on-hit beats missed 0.280 → 0.276);
- a large loss on the ESP32-S3 (on-hit beats missed 0.272 → 0.501), because Q's inputs read lower on its mic (fold peakiness 0.84–0.85 against 0.88–0.91; `repPred` 0.34 against 0.52 on goa) and the maps are steep there;
- the camera couldn't see the difference on the 8x8 grids;
- the beat sits on the kick on the box (steady offsets −9 to +20 ms on the locked tracks, once the validation seek is counted).

**On the chip** (unchanged): `RhythmSignals::trust()` is the minimum of the two 16-knot maps (fold peakiness at each cycle start, `repPred`), falling at once and rising with a 2 s time constant. `control.beatTrust` = Q × rhythm presence; `control.beatGate` = `rhythmStrength` unless `beatgatetrust` is on. Stream field `tq`; harness columns `beat_trust`, `beat_gate`. If 4a returns, Q's inputs must be scale-free or fitted per platform, judged on both chips.

### The high band and S2's live high vote (fixed 2026-12-03)

**The chip's high-band events never fired before 2026-12-03.** `RhythmSignals` picked `getHighFlux()` (2–8 kHz flux per bin, peaks 0.003–0.02) at the kick delta, 0.02. Phase 2's reference had picked a different signal and was never fitted for highs, the port kept 0.02, and the mirror copied it, so L3 passed.

The fix: phase 2 picks the chip's own signal (`highflux`), with a delta fitted leave one track out against the human snares. `HIGH_DELTA` is the all-tracks fit, **0.002745**: the folds chose 0.0024–0.0031.

**Events against the snares** at the chip delta, 15 tracks:
- **Mean F 0.41** (0–0.86), the same as on the 11.
- Best on amapiano (0.86) and dnb-liquid (0.83).
- Weakest where hats share the band: goa 0.32 (precision 0.19), trance-party 0.25, techno-minimal-01 0.32. Dubstep reads 0.26.
- techno-deep gives none: its high band never reaches the delta.
- These are high-band events, not snares: hats fire them as well.

**S2 with the live high vote,** 15 tracks:

| signal | T1 AUROC | T1 +/− | T1 low-q | T3 AUROC | T3 +/− | T3 low-q |
|---|---|---|---|---|---|---|
| reference `agree`, kicks only | 0.75 | 8/2 | 2.86 | 0.76 | 9/3 | 2.04 |
| reference `agree`, live high vote | **0.79** | **9/1** | **3.05** | 0.77 | 8/4 | 2.01 |
| firmware `agree` | **0.79** | **9/1** | **3.01** | 0.77 | 8/4 | 2.02 |
| firmware `agree_lock` | 0.72 | 7/3 | 2.13 | 0.74 | 6/6 | 1.93 |

- **The high vote does what §4.6 expected:** it lifts S2's tempo flag over the kicks-only vote (8/2 → 9/1), and now clears the T1 bar.
- **The chip matches the reference.** Before the parity fixes the firmware `agree` was 0.70, 7/2, 1.95 on the 11, and 0.73, 8/2, 2.85 on the same 15 reviews. Nothing reads `agree` yet (R1).
- **What these numbers rest on:**
  - L1, C++ and Python: events at the signal's real scale.
  - L2, reference and firmware: snare recall ≥ 0.9 on A4–A6.
  - L3: the traced `highEvents()` count, and the source votes on every decision (§4.6).

**Snare stages A and B, re-run on 15 reviews** (the snare score's own record is `SNARE_DETECTION_RESEARCH_2026_12.md` §7–§8, written at 11 and 13 reviews):
- **Stage A** is unchanged by the test-gap PRs: held-out score F 0.493, AUROC 0.863.
- **Stage B** (level-invariant raw + normalised) gives 0.625 / 0.622, the mean and worst over −60/−50/−40 dB. It now chooses the global threshold; at 13 reviews it was 0.603 / 0.593, with Otsu at 0.615 / 0.609.
- **The weights are refitted on the 15 (2026-12-05, run 47467400896; snare doc §8.8).** The same procedure picks the global threshold, 0.625 / 0.622 against Otsu 0.617 / 0.611 and prior EM 0.566 / 0.561. The committed file was the 13-review model with prior EM.
  - The pick isn't stable at this much truth: leaving one track out gives Otsu twice in 15, and the folds' threshold runs from 0.10 to 0.35.
  - Stage B now has its own held-out leak test.
  - Nothing on the chip reads the score yet.

### Changed 2026-12-04: the chip's agreement needs kick events; S1's re-open reads ended cycles

Both are reported-only fields, matched to the reference as it was corrected the same day (`phase2_study.run_signals`):
- **`agree`, `agree_lock` (`agr`, `agl`) are undefined without kick events in the last 2 s**, the gate S1's decisions already use. On room noise (synthetic A9) the ACF still decides a period and its source votes clear the 0.05 floor, so the chip reported about 0.3 there; plan 4.6 expects undefined. Found by the firmware L2 test (`test_rhythm_signals_l2.py`).
- **S1's re-open reads the last two ended cycles, and both must be scored.** The chip read the last two scored cycles however far back, so a collapse from before a breakdown or an off-lock stretch could halve the window after it. It never read a cycle still running (no look-ahead).
- **Re-measured above:** the firmware `agree` now earns the T1 vote, and the chip's lock moved by at most 0.015 in T1.

### Changed 2026-12-04: the parity fixes (reported-only signals; §4.5–§4.7)

Seven disagreements between the chip and the Python references, each decided once in §4.5–§4.7 and implemented the same on both sides. Each has a known-answer test on the reference, the mirror and the chip, and a wrong variant that must fail. The parity tests carry no tie exceptions now; the source votes' float-vs-double precision ties are counted and listed (§4.6 L3).

| # | Change | Side that was wrong | What it moved in the re-measure |
|---|---|---|---|
| 1 | S2's source votes are each source's best beat lag over every lag 20–80 | **the chip** (pass 1's grid peak) | firmware `agree`, with 2 and the music gate: T1 0.73, 8/2 → 0.79, 9/1 on the same 15 reviews |
| 2 | Event votes over the newest 96 kick and 96 high-band events, on integer frames | the chip's 32/48 rings bound on 6 and 9 of 18 tracks; the study unbounded | with 1 |
| 3 | Evidence: a kick at most 125 frames back, inclusive | **the reference** (strict < 2 s, in seconds) | phase 2's S1, with 4–6 and #251's re-open: trap 0.73 → 0.89, techno-dub 0.81 → 0.88, amapiano 0.54 → 0.48 |
| 4 | A re-open halves the span read, keeps the older entries | **the reference** (dropped them) | with 3 |
| 5 | Boundaries: families inclusive and cross-multiplied, shares as integer tests, the 8 s window and the 64-frame interval on integer frames | both (each side's arithmetic decided exact ties its own way) | with 3 |
| 6 | S1 reads at most one decision per 96 ms; "full" by the run's length | both | the chip's lock: at most 0.015 in T1 |
| 7 | S3's silence clock runs on off-lock cycles | both (a design gap) | nothing visible; `repPred` moved with the lock instead (4a above) |

The study's presence gate (§4.4) now compares integer frames, as on the chip. The kick- and high-event scores are unchanged at three decimals.

### M1, M2, M3: the label-only measurements (2026-12-04)

The tools and their tests: #279 and #281 (§4.13–4.15, "As built"). Each number below was run in `tracker-study.yml` on corpus main (`cd68691`), after its test gate passed with nothing skipped (647 tests for M1's run, 634 for M2's and M3's). 15 complete reviews. Full tables: the runs' `study` artifact. The decision rules are the plan's and are proposed, not final; the owner decides each.

**What each number rests on:**
- M1: its L0 known answers (synthetic labels: steady, A11, fills, moved and extra-bar markers, PS's table, causality, both phases of an every-other-bar hit), the L0 regression (P1's repPred equals phase 0's `repetition_labels` value within 0.01 on every review), and its mutants. Its horizons are its own per bar.
- M2: its L0 known answers and mutants, and the end-to-end tests through `track_grid` with the swing check.
- M3: its L0 known answers and mutants, its L2 on the harness (A12p pad AUROC ≥ 0.9, A12 within 0.5 ± 0.1), the kick events' own tests (§4.4), and blinky_scoring's lag search.

**Re-run on the fixed human grid (2026-12-04; blinky-corpus#57, corpus main `b8aa699`; this section's "The human grid fixed" has the fix).** M1 (ceiling, run 47409869590), M2 (swing, 47409876142), phase 0 (repetition_labels, 47409881089) and D4 (pattern_loss, 47409864335), each after its test gate passed with nothing skipped. The M1 and M2 tables below are the re-run's; old → new is given where a number moved. The tempo didn't move on any review, so the studies that use only the beat (phase 1, D1–D3, phase 2, 4a) are unchanged and weren't re-run.

**Two faults were found before these numbers, both fixed with a test first:**
- M2 scored `track_grid`'s tempo at `track_grid`'s own origin while the alternatives got an origin search, so wrong tempos could win. The PR review found it on 4 reviews; the shipped version gives every tempo the same search.
- M1's first run read predicted hits at p ≥ 0.5. A kick on every other bar then flipped with the parity of the bars seen, F near 0 or near 1 by which bar came first (dubstep: P1 0.04). That run is discarded; M1 now reads at 0.4 (#281).

#### M1: the ceiling decomposition

Kick F per bar (±50 ms, the labels' own clock), mean over the scored bars:

| track | bars | P1 | P2 | P4 | PS | P2 − P1 | PS − P1 | repPred P1 / P2 |
|---|---|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 68 | 0.878 | 0.873 | 0.866 | 0.876 | −0.005 | −0.002 | 0.664 / 0.625 |
| amapiano-vibez | 69 | 0.888 | 0.838 | 0.743 | 0.886 | −0.051 | −0.002 | 0.651 / 0.597 |
| dnb-energetic-breakbeat | 62 | 0.555 | 0.900 | 0.948 | 0.911 | **+0.345** | **+0.356** | 0.528 / 0.718 |
| dnb-liquid-jungle | 52 | 0.978 | 0.978 | 0.978 | 0.978 | 0.000 | 0.000 | 0.841 / 0.725 |
| dubstep-edm-halftime | 55 | 0.484 | 0.956 | 0.950 | 0.962 | **+0.472** | **+0.478** | 0.481 / 0.745 |
| edm-trap-electro | 58 | 0.973 | 0.973 | 0.965 | 0.969 | 0.000 | −0.004 | 0.835 / 0.748 |
| reggaeton-fuego-lento | 47 | 0.823 | 0.794 | 0.773 | 0.865 | −0.028 | +0.043 | 0.717 / 0.493 |
| techno-deep-ambience | 53 | 0.932 | 0.932 | 0.932 | 0.932 | 0.000 | 0.000 | 0.871 / 0.773 |
| techno-dub-groove | 45 | 0.864 | 0.847 | 0.856 | 0.862 | −0.017 | −0.002 | 0.722 / 0.657 |
| techno-machine-drum | 51 | 0.861 | 0.869 | 0.817 | 0.879 | +0.008 | +0.018 | 0.726 / 0.682 |
| techno-minimal-01 | 56 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.909 / 0.830 |
| techno-minimal-emotion | 60 | 0.979 | 0.979 | 0.979 | 0.979 | 0.000 | 0.000 | 0.900 / 0.823 |
| trance-goa-mantra | 53 | 0.962 | 0.962 | 0.960 | 0.962 | 0.000 | 0.000 | 0.860 / 0.777 |
| trance-infected-vibes | 45 | 0.987 | 0.987 | 0.987 | 0.987 | 0.000 | 0.000 | 0.858 / 0.779 |
| trance-party | 50 | 0.931 | 0.931 | 0.931 | 0.931 | 0.000 | 0.000 | 0.830 / 0.739 |
| **mean** (grid fit ≥ 0.95) | | 0.877 | 0.930 | 0.922 | 0.937 | | | 0.763 / 0.730 |

Snares, the same way: means P1 0.901, P2 0.908, P4 0.900, PS 0.899 (0.897, 0.906, 0.897, 0.895 on the old grid). P2 beats P1 by more than 0.05 only on techno-deep-ambience (+0.13, over 20 scored bars); PS on none.

**Old grid → fixed grid (M1):** only the five tracks whose origin moved changed:
- dubstep: P1 0.506 → 0.484, P2 0.946 → 0.956, PS 0.904 → 0.962;
- reggaeton: P2 0.823 → 0.794, P4 0.823 → 0.773, PS 0.844 → 0.865 (PS − P1 +0.043, still under 0.05);
- techno-dub: P2 0.895 → 0.847 (P2 − P1 +0.023 → −0.017);
- trap and afrobeat: within 0.012 (afrobeat's snare P1 0.782 → 0.820).

The kick means move by at most 0.004, and the tracks past the two-bar rule are the same two.

**What it says:**
- **The labels predict the next bar's kicks at F 0.88 with one-bar memory.** Phase 0's 0.7 is repPred, which also counts the gaps; at ±50 ms on the hits the one-bar ceiling is higher. On 12 of 15 tracks it is above 0.85.
- **The multi-bar gain is two tracks, and large there:** dnb-energetic-breakbeat and dubstep-edm-halftime. Both have kicks that repeat every two grid bars, so P1 holds them near p = 0.5 and predicts them in every bar (F ≈ 0.5). P2 and PS reach 0.90–0.95.
- **Elsewhere a longer memory gains nothing and learns more slowly:** P2's repPred is below P1's on 13 of 15 tracks, and P2 costs 0.05 F on amapiano. P4 is never more than 0.05 above P2.
- **PS matches P2 on the mean** (0.937 against 0.930; 0.933 each on the old grid), within 0.05 of it on every track but reggaeton (+0.071).
- **Horizons:** P1 decays with the horizon only on amapiano (0.88 → 0.81 at h = 4) and techno-machine (0.86 → 0.82). Elsewhere the labelled patterns are steady enough that a four-bar-old memory predicts as well as last bar's, and P2 is flat at every horizon.
- **The phrase part is waiting:** no track has reviewed section markers yet. Nothing is scored.

**What it decides (proposed): the two-bar memory (§4.18) is built.** P2 and PS beat P1 by more than 0.05 F on dnb-energetic-breakbeat and dubstep-edm-halftime, the tracks named. Points for the owner:
- **Form (b), the pattern-sequence table, matches form (a) on the labels** (PS 0.937, P2 0.930) at 64 B against about 0.55 KB on the nRF52840 (§8). On cost, (b) is proposed. (Built: the patterns it indexes make it +764 B, not 64 B; §4.18, "As built".)
- **1× must stay the choice on most tracks** (P2's slower learning, amapiano). §4.18's per-section choice by `repPred` is therefore needed in either form.
- **The gain was measured at the human grid's bar.** On the chip the held cycle is about a beat (§4.7), so it depends on item 9 (a bar-length cycle) as §4.18 says.

#### The two-cycle memory, form (b): L5 on the reviews (2026-12-04)

Study `pattern_sequence` (tracker-study run 47424008341, staging `899d852` with #285's grid, corpus main), after its test gate passed with nothing skipped (719 tests) and after #287's hardware checks (§8). 15 complete reviews.
- **Method:** T3 at ±50 ms per 4 s window. The offset is searched once per predictor at h = 1 and kept at every horizon, and the horizons are scored on the windows all of them cover.
- **The predictors:** S3's 1× counts, the table, and the chip's choice between them. Each is read at M1's 0.4 and placed over the cycle the chip starts at each wrap.
- **Held:** the share of the chip's S3 cycles nearest ×½, 1, 2 and 4 of the human beat.

| track | held ×½ / 1 / 2 / 4 | 1× h1 / h2 / h4 | table h1 / h2 / h4 | chosen h1 / h2 / h4 | chosen share |
|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.35 / 0.50 / 0.11 / 0.03 | 0.379 / 0.361 / 0.337 | 0.356 / 0.344 / 0.329 | 0.389 / 0.361 / 0.337 | 0.05 |
| amapiano-vibez | 0.00 / 0.90 / 0.08 / 0.02 | 0.213 / 0.222 / 0.236 | 0.297 / 0.307 / 0.329 | 0.243 / 0.249 / 0.274 | 0.08 |
| dnb-energetic-breakbeat | 0.00 / 0.23 / 0.75 / 0.02 | 0.070 / 0.062 / 0.067 | 0.117 / 0.088 / 0.100 | 0.080 / 0.087 / 0.067 | 0.15 |
| dnb-liquid-jungle | 0.00 / 0.01 / 0.44 / 0.55 | 0.656 / 0.635 / 0.598 | 0.587 / 0.617 / 0.580 | 0.656 / 0.635 / 0.598 | 0.00 |
| dubstep-edm-halftime | 0.00 / 0.94 / 0.05 / 0.01 | 0.030 / 0.015 / 0.020 | 0.034 / 0.022 / 0.022 | 0.030 / 0.015 / 0.020 | 0.69 |
| edm-trap-electro | 0.00 / 0.61 / 0.28 / 0.12 | 0.131 / 0.127 / 0.119 | 0.146 / 0.177 / 0.173 | 0.131 / 0.127 / 0.119 | 0.02 |
| reggaeton-fuego-lento | 0.00 / 0.78 / 0.08 / 0.14 | 0.251 / 0.261 / 0.248 | 0.307 / 0.283 / 0.260 | 0.251 / 0.279 / 0.248 | 0.02 |
| techno-deep-ambience | 0.00 / 0.91 / 0.07 / 0.02 | 0.875 / 0.884 / 0.854 | 0.856 / 0.874 / 0.845 | 0.874 / 0.884 / 0.854 | 0.02 |
| techno-dub-groove | 0.00 / 0.92 / 0.08 / 0.00 | 0.458 / 0.521 / 0.556 | 0.312 / 0.511 / 0.543 | 0.447 / 0.521 / 0.556 | 0.04 |
| techno-machine-drum | 0.00 / 0.33 / 0.60 / 0.07 | 0.315 / 0.280 / 0.272 | 0.359 / 0.290 / 0.279 | 0.315 / 0.280 / 0.272 | 0.00 |
| techno-minimal-01 | 0.00 / 1.00 / 0.00 / 0.00 | 0.448 / 0.446 / 0.442 | 0.450 / 0.453 / 0.446 | 0.448 / 0.446 / 0.442 | 0.04 |
| techno-minimal-emotion | 0.00 / 1.00 / 0.00 / 0.00 | 0.544 / 0.545 / 0.544 | 0.613 / 0.618 / 0.613 | 0.509 / 0.515 / 0.521 | 0.27 |
| trance-goa-mantra | 0.00 / 0.98 / 0.02 / 0.00 | 0.942 / 0.936 / 0.936 | 0.902 / 0.922 / 0.928 | 0.935 / 0.934 / 0.934 | 0.21 |
| trance-infected-vibes | 0.00 / 0.98 / 0.01 / 0.01 | 0.503 / 0.502 / 0.499 | 0.433 / 0.438 / 0.436 | 0.469 / 0.468 / 0.466 | 0.41 |
| trance-party | 0.00 / 0.95 / 0.01 / 0.03 | 0.793 / 0.784 / 0.771 | 0.705 / 0.721 / 0.716 | 0.812 / 0.810 / 0.796 | 0.43 |
| **mean** | | 0.441 / 0.439 / 0.433 | 0.432 / 0.444 / 0.440 | 0.439 / 0.441 / 0.434 | |

**T3s.** The chip's memory learns kicks only, so it predicts no snares. Instead, the same model (the reference; L3 shows it equals the chip) was driven by the human snares at the chip's own cycles and lock: what the memory would predict with perfect snare evidence. h = 1, 1× / table / chosen:

- afrobeat-feelgood-groove: 0.037 / 0.156 / 0.043
- amapiano-vibez: 0.186 / 0.355 / 0.216
- dnb-energetic-breakbeat: 0.065 / 0.119 / 0.079
- dnb-liquid-jungle: 0.703 / 0.705 / 0.703
- dubstep-edm-halftime: 0.024 / 0.035 / 0.024
- edm-trap-electro: 0.106 / 0.273 / 0.106
- reggaeton-fuego-lento: 0.030 / 0.129 / 0.030
- techno-deep-ambience: 0.494 / 0.669 / 0.557
- techno-dub-groove: 0.000 / 0.344 / 0.115
- techno-machine-drum: 0.022 / 0.025 / 0.022
- techno-minimal-01: 0.489 / 0.918 / 0.894
- techno-minimal-emotion: 0.000 / 0.606 / 0.572
- trance-goa-mantra: 0.616 / 0.910 / 0.810
- trance-infected-vibes: 0.022 / 0.617 / 0.472
- trance-party: 0.277 / 0.668 / 0.598
- **mean**: 0.205 / 0.435 / 0.349

**Against M1 on the labels.** M1's kick F at the human bar beside the chip's T3 (h = 1); `test_pattern_sequence_parity.py` shows the chip's table code gives M1's PS exactly on the labels:

| track | M1 P1 | M1 P2 | M1 PS | chip 1× | chip table | chip chosen |
|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.878 | 0.873 | 0.876 | 0.379 | 0.356 | 0.389 |
| amapiano-vibez | 0.888 | 0.838 | 0.886 | 0.213 | 0.297 | 0.243 |
| dnb-energetic-breakbeat | 0.555 | 0.900 | 0.911 | 0.070 | 0.117 | 0.080 |
| dnb-liquid-jungle | 0.978 | 0.978 | 0.978 | 0.656 | 0.587 | 0.656 |
| dubstep-edm-halftime | 0.484 | 0.956 | 0.962 | 0.030 | 0.034 | 0.030 |
| edm-trap-electro | 0.973 | 0.973 | 0.969 | 0.131 | 0.146 | 0.131 |
| reggaeton-fuego-lento | 0.823 | 0.794 | 0.865 | 0.251 | 0.307 | 0.251 |
| techno-deep-ambience | 0.932 | 0.932 | 0.932 | 0.875 | 0.856 | 0.874 |
| techno-dub-groove | 0.864 | 0.847 | 0.862 | 0.458 | 0.312 | 0.447 |
| techno-machine-drum | 0.861 | 0.869 | 0.879 | 0.315 | 0.359 | 0.315 |
| techno-minimal-01 | 1.000 | 1.000 | 1.000 | 0.448 | 0.450 | 0.448 |
| techno-minimal-emotion | 0.979 | 0.979 | 0.979 | 0.544 | 0.613 | 0.509 |
| trance-goa-mantra | 0.962 | 0.962 | 0.962 | 0.942 | 0.902 | 0.935 |
| trance-infected-vibes | 0.987 | 0.987 | 0.987 | 0.503 | 0.433 | 0.469 |
| trance-party | 0.931 | 0.931 | 0.931 | 0.793 | 0.705 | 0.812 |

**Synthetic** (the study's own runs; T3 against the truth): on A11, the two-bar pattern at 124 BPM, the tracker holds **two beats** (×2 on 88% of cycles, ×1 on 8%, ×4 on 4%), and the three predictors are within 0.015 (1× 0.287, table 0.300, chosen 0.299 at h = 1). A1 scores 1.000 for all three and never chooses the table.

**What it says:**
- **The bar (T3 up on M1's tracks, no track down by more than 0.02) is not met, by the chosen prediction or by the table alone, at any horizon.**
  - Chosen against 1× at h = 1: dnb-energetic +0.010, dubstep 0.000; down by more than 0.02 on techno-minimal-emotion (−0.035) and trance-infected (−0.034). At h = 2 and h = 4 it is the same picture.
  - The table alone at h = 1: dnb-energetic +0.047, dubstep +0.004. It is up on 8 of 15 tracks (amapiano +0.084, techno-minimal-emotion +0.069, reggaeton +0.056) and down by more than 0.02 on six (techno-dub −0.146, trance-party −0.088, trance-infected −0.070, dnb-liquid −0.069, goa −0.040, afrobeat −0.023).
  - The means are flat: 1× 0.441, table 0.432, chosen 0.439.
- **Why there is no two-bar gain: the cycle.** On M1's two tracks the chip holds a beat (dubstep, ×1 on 94% of cycles) or two beats (dnb-energetic, ×2 on 75%). A two-cycle memory there spans two beats or four, not two bars. M1's gain (+0.35 and +0.47 F at the human bar) can't appear, as §4.18 expected for a beat cycle.
- **The chip is far below the labels' ceiling on those tracks:** M1's PS 0.911 and 0.962, against the chip's 0.08 and 0.03. That gap is the evidence (S3's kick events include bass notes, §4.4) and the cycle, not the memory's form.
- **The choice by summed repPred rarely picks the table, and not where it helps.** It picks the table on 0–15% of cycles on most tracks, but on 69% on dubstep and 41–43% on trance-infected and trance-party. On techno-minimal-emotion the table alone gains +0.069, yet the choice loses 0.035. The repPred sum (an IC over every bin) doesn't track T3 (F on the predicted hits) well enough to choose between them.
- **Snares are where the table helps** (perfect snare evidence at the chip's cycles): T3s 0.205 → 0.435 on the mean, up by more than 0.02 on 12 of 15 tracks (techno-minimal-01 0.49 → 0.92, trance-infected 0.02 → 0.62, techno-minimal-emotion 0.00 → 0.61, goa 0.62 → 0.91). On a beat cycle the snare alternates beat by beat (the backbeat). S3's 1× splits it near p = 0.5 and predicts almost none of it; the table holds the alternation. This is §4.18 contradiction 3 on real music, and it bears on item 6 (snares in the pattern).

**What it decides (proposed):** the table stays reported only (R1). For kicks, its gain depends on item 9, a bar-length cycle, which should come next. For snares, a snare section memory (item 6) should be a sequence table over beat cycles, not 1× counts; that is its measurement to make once snare evidence exists. The choice rule should be revisited with item 9: for example, choose by the F of each hypothesis's predicted hits, which is what T3 scores. That is a proposal, not built.

### Snares in the pattern (§7 item 6): the chip's snare events as memory evidence, L5 on the reviews (2026-12-06)

> **Re-measured 2026-12-07** after the snap fix (§10 item 7): §9, "The memories against a sub-frame shift of the cycle starts". Chosen, nRF events against the high band: 0.277 → 0.329, still 7 tracks down; the bar is still missed.

**Snare stage D is on both chips, reported only** (`SNARE_DETECTION_RESEARCH_2026_12.md` §9 D.10; #309, #312, #315). The score is the trim study's 468 B variant on both chips.

**Study `snare_memory`** (tracker-study run 47600501220, after its test gate passed): 15 complete reviews.
- **The memory forms:** the references L3 proves equal to the chip's, driven over the chip's own cycles and lock: S3's 1× counts, the pattern-sequence table, the cycle choice, and the bar (an oracle).
- **Three evidence streams:**
  - **human:** the human snares, the perfect-evidence ceiling, as §9 measured it;
  - **high:** the snare evidence the chip had before stage D, RhythmSignals' high-band events (`getHighFlux` at the fitted δ; "The high band", above);
  - **snare:** the snare score's events (p ≥ τ). The two chips' configurations are the same, so their events are identical.
- **Causality:** a snare event counts for a cycle only once it is decided, 2 frames after its candidate. The look-ahead is a must-fail mutant.
- **Scoring:** T3s at h = 1, 2 and 4, through the studies' own `t3_table`.

**The events against the human snares** (F at ±50 ms, mean of the 15):
- high-band events: **0.422** (P 0.412, R 0.624);
- the snare score's: **0.697** (P 0.678, R 0.762). This is in-sample: the weights were fitted on these reviews. The held-out figure is the trim study's 0.637.

**T3s, h = 1, mean over the 15:**

| evidence | 1× | table | chosen | bar (oracle) |
|---|---|---|---|---|
| human snares (ceiling) | 0.214 | 0.434 | 0.408 | 0.492 |
| high-band events (the chip before) | 0.187 | 0.212 | 0.231 | 0.239 |
| **snare score's events** | **0.099** | **0.249** | **0.299** | **0.358** |

- At h = 2 and h = 4, chosen on the snare events scores 0.304 and 0.308. The high-band events score 0.235 and 0.229; the ceiling 0.413 and 0.411.
- **The cycle choice is the best real form on the snare events** (73% of its ceiling).
- **1× is worse on the snare events than on the high-band events** (0.099 against 0.187). On a beat-long cycle the backbeat alternates, which S3's 1× can't hold (§9, "The two-cycle memory"). The high-band events include hats on every beat, which 1× does hold, and some of those land on snares.

**The proposed bar** (as §4.24's; the owner may change it): on the form carried (chosen), the snare events against the high-band events. The mean must go up, and no track may fall by more than 0.02.

| track | high → snare, chosen h = 1 | |
|---|---|---|
| afrobeat-feelgood-groove | 0.173 → 0.198 | up |
| amapiano-vibez | 0.339 → 0.304 | **down 0.035** |
| dnb-energetic-breakbeat | 0.093 → 0.051 | **down 0.042** |
| dnb-liquid-jungle | 0.805 → 0.757 | **down 0.048** |
| dubstep-edm-halftime | 0.012 → 0.024 | up |
| edm-trap-electro | 0.204 → 0.134 | **down 0.070** |
| reggaeton-fuego-lento | 0.121 → 0.191 | up |
| techno-deep-ambience | 0.000 → 0.371 | up (the high band never fires there) |
| techno-dub-groove | 0.251 → 0.000 | **down 0.251** |
| techno-machine-drum | 0.048 → 0.102 | up |
| techno-minimal-01 | 0.165 → 0.547 | up |
| techno-minimal-emotion | 0.447 → 0.645 | up |
| trance-goa-mantra | 0.341 → 0.641 | up |
| trance-infected-vibes | 0.096 → 0.300 | up |
| trance-party | 0.375 → 0.215 | **down 0.160** |
| **mean** | **0.231 → 0.299 (+0.067)** | |

- **The bar is missed at every horizon.** The mean rises at h = 1, 2 and 4 (+0.067, +0.069, +0.079), with 9 or 10 of 15 tracks up, but 5–6 tracks fall by more than 0.02.
- **The falls, by cause where it is known:**
  - techno-dub-groove: the memory never predicts a snare from the snare events, though they score F 0.75. **Explained (below): S3's silence gate and sparse false positives.**
  - trance-party: its snare events' recall is 0.39.
  - trap, dnb-energetic, amapiano and dnb-liquid: the high-band events (hats included) predict the snare slots better at the chip's cycles. Why is not measured.

**techno-dub-groove's zero, to a root cause** (`snare_memory_study.py --diagnose`, tracker-study run 47608609784): the memory's silence gate, met by sparse false positives in a section with no snares. It is not a bug: the reference equals the chip's S3 (L3), and both do this.
- **The track:** no snares for its first 47.6 s, then a backbeat every 0.97 s (2 beats) to the end.
- **On the human snares** the memory sees no events for 47 s.
  - S3's silence clock freezes the counts after 2 s and resets them 30 s later.
  - It meets the backbeat with empty counts: p reaches 0.50 at once, and it predicts (T3s 0.264).
- **On the snare events** the intro holds sparse false positives, 1–3 every 5 s.
  - Each one restarts the 2 s silence clock, so the memory never freezes or resets.
  - It learns about 40 s of empty cycles as "no snare". With no forgetting, its largest bin p falls from 0.75 to **0.11** by 45 s.
  - From 47.6 s a hit every other cycle can't lift p above the 0.4 prediction threshold before the track ends. Against those counts it would take about 320 cycles.
- **The high-band events** are dense (hats), so that memory learns throughout and keeps p ≈ 0.23. Its bar candidate predicts the backbeat.
- **What it means for a snare memory port** (proposed, not built):
  - S3's silence gate assumes dense events, as kicks are. A snare memory needs a section reset that doesn't depend on silence, for example forgetting with a half-life, or S4's novelty read as a rise in a new slot.
  - Either one is a design change, and is measured before any port.

**The role verdict (snare doc §9 D.1), reported only:** the share of the snare events that fall where the chosen memory predicted a snare, and the precision of those in and out of pattern.
- **In-pattern events are more often real snares than out-of-pattern ones on 11 of the 13 tracks with any:** reggaeton 0.83 vs 0.45, techno-minimal-emotion 0.92 vs 0.23, goa 1.00 vs 0.68, deep-ambience 1.00 vs 0.32. The exception is machine-drum (0.30 vs 0.37); amapiano is equal (0.91).
- So recurrence carries role evidence beside the score, as D.1 designed. It is reported only and feeds nothing back.

**What it decides (proposed, R1: reported only):**
- The snare memory, if carried, is the cycle-choice form over the snare events.
- It misses its bar against the chip's old evidence on 6 tracks, so it stays a measurement, not a chip port. techno-dub-groove's zero is explained (below); the other falls are not yet.
- Its cost is about 0.93 KB. That fits on the ESP32-S3, but not on the nRF52840 beside the kick evidence and the score under R6 (§8). The nRF trade-off is the owner's.

### The section reset on a new slot (§4.7): L5 on the reviews (2026-12-06)

> **Re-measured 2026-12-07** after the snap fix (§10 item 7): §9, "The memories against a sub-frame shift of the cycle starts". The snare verdict is unchanged. The kick rows below predate the kick gate; with it, the reset costs the kick memory about 0.02 (chosen), before and after the fix.

**Study `snare_memory`** (tracker-study run 47688633295, after its test gate passed; #329): 15 complete reviews. The memories (S3's 1×, the table, the cycle choice and the bar oracle) over the chip's own cycles and lock, today and with the reset, at T3's known lag. The "today" numbers reproduce the study above exactly (snare events 0.299, high-band 0.231, human 0.408, chosen h = 1), and the chip's kick events through the study's loops reproduce the chip's own predictions (L0).

**Means, today → with the reset (1× / table / chosen / bar):**

| evidence | h = 1 | h = 2 | h = 4 |
|---|---|---|---|
| snare events (nRF52840) | 0.099 → 0.107 / 0.249 → 0.250 / **0.299 → 0.286** / 0.358 → 0.355 | 0.109 → 0.119 / 0.238 → 0.246 / 0.304 → 0.292 / 0.365 → 0.362 | 0.113 → 0.122 / 0.205 → 0.218 / 0.308 → 0.292 / 0.369 → 0.368 |
| high-band events | 0.187 → 0.165 / 0.212 → 0.209 / 0.231 → 0.221 / 0.239 → 0.227 | 0.185 → 0.163 / 0.228 → 0.211 / 0.235 → 0.223 / 0.242 → 0.230 | 0.183 → 0.160 / 0.214 → 0.206 / 0.229 → 0.217 / 0.242 → 0.230 |
| human snares (ceiling) | unchanged: 0.214 / 0.434 / 0.408 / 0.492 | unchanged: 0.231 / 0.419 / 0.413 / 0.510 | unchanged: 0.230 / 0.383 / 0.411 / 0.508 |
| **kick events (T3 against the human kicks)** | 0.438 → 0.444 / 0.411 → 0.413 / **0.426 → 0.432** / 0.428 → 0.434 | 0.442 → 0.448 / 0.425 → 0.427 / 0.428 → 0.435 / 0.426 → 0.432 | 0.433 → 0.439 / 0.422 → 0.424 / 0.421 → 0.428 / 0.418 → 0.425 |

**Per track, chosen, h = 1:**

| track | snare events: today → reset | high-band: today / reset | human | kick: today → reset |
|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.198 → 0.198 | 0.173 / 0.173 | 0.226 | 0.378 → 0.378 |
| amapiano-vibez | 0.304 → 0.304 | 0.339 / 0.373 | 0.295 | 0.197 → **0.286** |
| dnb-energetic-breakbeat | 0.051 → 0.051 | 0.093 / 0.093 | 0.082 | 0.066 → 0.066 |
| dnb-liquid-jungle | 0.757 → 0.757 | 0.805 / 0.805 | 0.813 | 0.643 → 0.643 |
| dubstep-edm-halftime | 0.024 → 0.024 | 0.012 / 0.012 | 0.024 | 0.007 → 0.007 |
| edm-trap-electro | 0.134 → 0.134 | 0.204 / 0.204 | 0.247 | 0.207 → 0.207 |
| reggaeton-fuego-lento | 0.191 → 0.191 | 0.121 / 0.121 | 0.337 | 0.258 → 0.258 |
| techno-deep-ambience | 0.371 → 0.371 | 0.000 / 0.000 | 0.335 | 0.875 → 0.875 |
| techno-dub-groove | 0.000 → **0.046** | 0.251 / 0.251 | 0.264 | 0.388 → 0.388 |
| techno-machine-drum | 0.102 → 0.102 | 0.048 / 0.048 | 0.022 | 0.296 → 0.296 |
| techno-minimal-01 | 0.547 → 0.547 | 0.165 / 0.145 | 0.862 | 0.448 → 0.448 |
| techno-minimal-emotion | 0.645 → **0.403** | 0.447 / 0.370 | 0.510 | 0.544 → 0.544 |
| trance-goa-mantra | 0.641 → 0.641 | 0.341 / 0.262 | 0.870 | 0.942 → 0.942 |
| trance-infected-vibes | 0.300 → 0.300 | 0.096 / 0.261 | 0.715 | 0.443 → 0.443 |
| trance-party | 0.215 → 0.215 | 0.375 / 0.197 | 0.525 | 0.703 → 0.703 |
| **mean** | **0.299 → 0.286** | **0.231 / 0.221** | **0.408** | **0.426 → 0.432** |

**Where it fired (new-slot resets, s):**
- the snare events: techno-dub-groove 68.9; techno-minimal-emotion 56.7 and 100.3. Nowhere else;
- the high-band events: 9 resets on 7 tracks (amapiano, techno-minimal-01 twice, techno-minimal-emotion twice, goa, trance-infected, trance-party);
- the human snares: never;
- the kick events: amapiano twice (163.8, 177.0). Nowhere else.

**The bars (proposed, as before):**
- **Snare: missed at every horizon.** Against the high-band events as on the chip: 0.231 → 0.286 at h = 1 (+0.054), up on 8 of 15, 7 down by more than 0.02 (amapiano, dnb-energetic, dnb-liquid, trap, techno-dub-groove, techno-minimal-emotion, trance-party). Against the high-band events through the same memory: 0.221 → 0.286, 5 down. Without the reset it was 6 down; the reset adds techno-minimal-emotion and doesn't remove techno-dub-groove.
- **Kick: not hurt at any horizon.** 0.426 → 0.432 at h = 1, no track down; the one change is amapiano, +0.089 (chosen) and +0.086 (1×).

**Why techno-dub-groove isn't fixed** (the diagnosis, run 47688651314): the reset fires at 68.9 s, 21 s into the backbeat (it starts at 47.6 s); the track's backbeat ends at about 92 s.
- The design derived 16 cycles at a hit every other cycle. On the chip's cycles there are fewer: between 45 and 65 s the tracker gives 26 cycles on the lock in 20 s (a beat is 0.49 s, so about 40 were expected), and the snare events hit 12 of them.
- So the statistic needs about 30 learned cycles, not 16, and by the time it fires the tracker's cycles move to 2 and then 8 beats (70–90 s), where little is learned.
- A14 (synthetic, the same shape on a steady tracker) passes because its cycles are regular: the gap is in the chip's cycles, not in the rule.

**Why techno-minimal-emotion falls:** two resets on its snare events (56.7 s, 100.3 s). Each restarts the cycle choice at 1× and re-forms its candidates. On that track the chosen candidate was already predicting the snares (0.645), so each reset costs the 4.5 s+ the choice needs to win back. No section truth exists yet to say whether those times are section changes (§4.20).

**What it decides (proposed):**
- The reset stays a reference: it misses the snare bar, so **the snare memory still doesn't meet its pass bar, the R6 nRF cap stays at 4 KB, and nothing is ported** (owner's decision of 2026-12-06 applies only on a pass).
- Kicks: harmless (+0.006), with one real gain on amapiano. Not a reason to port on its own.
- The open loss on the snare memory is no longer techno-dub-groove alone: the five tracks where the high-band events (hats included) predict the snare slots better are unexplained (trap, dnb-energetic, amapiano, dnb-liquid, trance-party).

### The pumping score's deciding measurement (§4.19 L5), offline (2026-12-06)

**Study `pumping`** (tracker-study run 47691463291, after its test gate passed): 15 complete reviews. The chip's kick events at the known lag; `duck` is M3's frozen pad-band dip; the evidence rule and the streams as §4.19 sets them. The event classes and AUROCs reproduce M3's table: the chip's kick events are the reference's.

**Per track:**

| track | K / B scored | AUROC | pumps | precision all → dipping > 1 dB (share kept) | 1× T3 h = 1: all → ducked | chosen T3 h = 1: all → ducked |
|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 207 / 132 | 0.519 | no | 0.544 → 0.630 (0.277) | 0.373 → 0.373 | 0.378 → 0.378 |
| amapiano-vibez | 256 / 275 | 0.440 | no | 0.504 → 0.402 (0.178) | 0.215 → 0.215 | 0.197 → 0.197 |
| dnb-energetic-breakbeat | 126 / 95 | 0.835 | yes | 0.562 → 0.720 (0.668) | 0.059 → 0.060 | 0.066 → 0.091 |
| dnb-liquid-jungle | 45 / 94 | 0.425 | no | 0.382 → 0.218 (0.318) | 0.656 → 0.589 | 0.643 → 0.619 |
| dubstep-edm-halftime | 87 / 47 | 0.753 | yes | 0.616 → 0.793 (0.576) | 0.007 → 0.007 | 0.007 → 0.007 |
| edm-trap-electro | 122 / 28 | 0.891 | yes | 0.809 → 0.951 (0.656) | 0.131 → 0.106 | 0.207 → 0.182 |
| reggaeton-fuego-lento | 64 / 92 | 0.589 | yes | 0.365 → 0.433 (0.674) | 0.251 → 0.231 | 0.258 → 0.237 |
| techno-deep-ambience | 192 / 19 | 0.794 | yes | 0.910 → 0.955 (0.735) | 0.875 → 0.875 | 0.875 → 0.875 |
| techno-dub-groove | 167 / 22 | 0.494 | no | 0.864 → 0.879 (0.442) | 0.458 → 0.151 | 0.388 → 0.203 |
| techno-machine-drum | 218 / 7 | 0.670 | no | 0.970 → 1.000 (0.374) | 0.315 → 0.315 | 0.296 → 0.296 |
| techno-minimal-01 | 218 / 168 | 0.726 | yes | 0.273 → 0.768 (0.238) | 0.448 → 0.460 | 0.448 → 0.460 |
| techno-minimal-emotion | 135 / 151 | 0.777 | yes | 0.368 → 0.703 (0.350) | 0.544 → 0.466 | 0.544 → 0.500 |
| trance-goa-mantra | 183 / 75 | 0.661 | yes | 0.628 → 0.801 (0.507) | 0.942 → 0.942 | 0.942 → 0.942 |
| trance-infected-vibes | 150 / 35 | 0.678 | yes | 0.324 → 0.900 (0.192) | 0.503 → 0.503 | 0.443 → 0.443 |
| trance-party | 174 / 22 | 0.684 | yes | 0.653 → 0.916 (0.489) | 0.793 → 0.825 | 0.703 → 0.758 |

**The ranking (the first question):**
- **Across the 15:** the events dipping more than 1 dB are more often kicks than all events on 13 of 15 tracks. Mean precision 0.585 → 0.725 (any dip), 0.738 (> 1 dB), 0.763 (> 3 dB), keeping 45% of the events at 1 dB.
- **On the three moving-bass tracks:** only reggaeton gains (0.365 → 0.433, keeping 67%). amapiano (0.504 → 0.402) and dnb-liquid (0.382 → 0.218) lose: there the B events dip more, as M3 found.
- **Where it gains, the events were mostly kicks already** (trap 0.81 → 0.95, techno-deep 0.91 → 0.96, goa 0.63 → 0.80) or the duck is strong on four-on-the-floor (techno-minimal-01 0.27 → 0.77, trance-infected 0.32 → 0.90, techno-minimal-emotion 0.37 → 0.70). These are the tracks where the many B events are not bass notes.

**As evidence (the second), means, all / ducked (causal) / ducked (decided, h = 2's comparison) / human:**
- h = 1, 1× / table / chosen / bar: 0.438 / 0.408 / 0.407 / 0.521; 0.411 / 0.400 / 0.400 / 0.564; **0.426 / 0.413 / 0.409 / 0.548**; 0.428 / 0.389 / 0.384 / 0.542. The fold's own T3 is 0.489.
- h = 2: 0.442 / 0.406 / 0.405 / 0.520; 0.425 / 0.398 / 0.402 / 0.551; 0.428 / 0.412 / 0.407 / 0.547; 0.426 / 0.390 / 0.385 / 0.536.
- h = 4: 0.433 / 0.400 / 0.399 / 0.510; 0.422 / 0.395 / 0.395 / 0.533; 0.421 / 0.406 / 0.399 / 0.538; 0.418 / 0.389 / 0.382 / 0.534.
- **The rule costs T3 on every form and horizon.** Its gate comes into force on the pumping tracks (80–87% of the time on trap, reggaeton, techno-deep and trance-party) and there it drops kicks that didn't dip: recall 0.862 → 0.744 on the mean, 1.0 → 0.78 on techno-deep. Precision moves little (0.585 → 0.601), because the rule drops a non-dipping event whatever it is.
- **The worst loss is techno-dub-groove** (chosen 0.388 → 0.203; 1× 0.458 → 0.151): it doesn't pump by the K median (0.73 dB) but the gate is in force half the time, and its kick-event recall falls from 0.80 to 0.60.
- Waiting for each dip (the decided stream) doesn't help: at h = 2 it is within 0.005 of the causal stream on every form's mean.

**The rule (§4.19 L5, as written): build on the chip, no.**
- AUROC above 0.5 on 10 of 10 pumping tracks: **met**.
- S3's 1× T3 (h = 1) up on the moving-bass tracks: amapiano 0.215 → 0.215 (it doesn't pump, so the gate never acts), dnb-liquid 0.656 → 0.589, reggaeton 0.251 → 0.231. Up on 0 of 3: **missed**.
- The usual evidence bar (chosen, h = 1): mean −0.014, five tracks down by more than 0.02 (techno-dub −0.185, techno-minimal-emotion −0.044, trap −0.025, dnb-liquid −0.024, reggaeton −0.021): missed at every horizon and for both streams.

**What it means:**
- The pad-band dip is real kick evidence on tracks that pump: it ranks kicks above other events on all 10. But on those tracks the kick events are mostly kicks already, and the tracks that need better kick evidence (moving bass under the kicks) don't pump or pump after bass notes too.
- As a hard filter it loses the kicks that don't dip, as the kick evidence's filter did (§9). Weighting by the dip, or using it as one view in a label-free choice (`KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md`), is the open use. It needs its own design and test plan first.
- One lag flag: techno-minimal-emotion's searched lag disagrees with the known one by −72 ms. T3 is scored at the known lag, as everywhere since 2026-12-05.

### The hi-hat grid (§4.16, §7 item 5): the what-if on the reviews (2026-12-06)

#### Re-measured after the review's fix (2026-12-07): H2 a small, resolved T3 gain; nothing gained through the cycle choice

tracker-study runs 47806377446 (`phase_filter`) and 47806382186 (`tatum`) on branch `study/pippet-tatum-review-l5` at `07970e4`: staging `60371fa` (the measurement layer, #351, #356–#359) plus #360, #361 and the study's new measurements; same-hour staging control on `60371fa`: `confidence` 47806386563 and `snare_memory` 47806391134. τ now needs harmonic support at 2τ and 4τ (§4.16, "Review fix").
- **The control:** the hook-off T3 and T1 equal `confidence` on all 15 tracks (dnb-energetic 0.162 against 0.161: the four variants are scored on the windows all of them score).
- **How it is read** is as in the phase filter's re-measure above (§6, owner 2026-12-07).

**T3 at h = 1 against the hook off:**

| filter | T3 mean | Δ mean [95% interval] | without the top track | median | up / down | down beyond its own noise |
|---|---|---|---|---|---|---|
| H1 | 0.491 | +0.001 [−0.001, +0.003] | +0.000 | 0.000 | 3 / 2 | none |
| **H2** | 0.495 | **+0.005 [+0.001, +0.009]** (sign-flip p 0.016) | +0.003 (amapiano) | 0.000 | 6 / 0 | none |
| both | 0.495 | +0.005 [+0.001, +0.009] | +0.004 | 0.000 | 6 / 0 | none |

- **H2 at h = 4:** +0.008 [+0.002, +0.016], without the top track +0.005, up/down 6 / 0. At h = 2: +0.005 [−0.000, +0.012].
- **H2's gain is resolved but small.** It is positive on 6 tracks and zero on the other 9 (amapiano +0.026, techno-machine +0.017, dnb-liquid +0.015, afrobeat +0.013).
- **Trap is now untouched** (0.341 under every filter; −0.053 under H2 before). The harmonic support removed the τ that acted there. The first-built H2 gave +0.007 with trap −0.053.
- **T3s (nRF events), H2:** +0.005 [−0.010, +0.022], without the top track −0.001. Down beyond its own noise on dnb-liquid (−0.069), as before.

**The review's measurements:**
- **H2 with the bar-length cycle choice** (the chip's kick memory through the kick gate, against the human kicks; T3k):
  - chosen form: −0.013 [−0.067, +0.033], without the top track −0.028, up/down 3 / 2;
  - bar form: −0.006 [−0.049, +0.041];
  - 1× form: −0.026 [−0.068, +0.002].
  - The combination adds nothing on the mean:
    - techno-machine's chosen form gains +0.200 (0.317 → 0.517; its bar form 0.286 → 0.535);
    - dnb-liquid loses 0.301 (0.687 → 0.386): H2 moves its ×1.5 decisions (22.6% → 5.7%) to ×1 (0.1% → 12.1%), and the memory there had been predicting on them;
    - amapiano loses 0.120.
- **T3 on the windows whose T1 flipped** (pooled):
  - under H2, 93 windows on 5 tracks went from a wrong to a right period, and T3 rose there from 0.238 to 0.311 (+0.074);
  - 3 windows went the other way (−0.004).
  - So where the period flips to right, the fold predicts better. Such windows are few, which is why the mean moves little.
- **Trap's 3-3-2** (labels only, the human kicks):
  - 30.5% of trap's kick intervals are 1.5 beats (1.1% one beat).
  - S3's memory on the human kicks predicts the next cycle with F 0.000 on 1.5-beat cycles, 0.639 on 2 beats and 0.973 on 4 beats.
  - So ×1.5 is a frequent interval there but not a period that predicts: the bar is. H2 forbids no genuine period on trap. The tracker held ×1.5 on 0.2% of trap's decisions anyway; it holds ×1 (25%), ×2 (30%) and others, not the bar.
  - dnb-liquid is the same shape: 50% of its intervals are 1.5 beats, F 0.000 at 1.5 beats and 0.978 at 4.
- **The flags (hook off):** `agree_t` keeps its T1 vote (AUROC 0.824, 10 / 0). `tatumOk` loses it (0.846, 7 / 1, below the vote bar). Neither earns a T3 vote.
- **What it decides (proposed):** H2 (or both) is a small, resolved T3 gain (+0.005, all moved tracks up), on the reference only. Through the chip's kick memory and its cycle choice it gains nothing on the mean (−0.013, within the noise; dnb-liquid −0.30). A port would be ESP32-S3 only (about 1.7 KB) and is the owner's call. Nothing on the chip changes.

#### As first measured (2026-12-06)

Study `tatum` (tracker-study run **47718428411**, branch `study/tatum-l5` at `1ed704a` = staging `0e02702` with #339's reference and hook plus the study; corpus main `b8aa699`).
- **The test gate passed first:** 1405 tests, nothing skipped, including every layer of §4.16 that applies (L1, L2, L4, the mutants).
- **The staging control ran in the same hour,** on `0e02702`: `confidence` (run 47718430748) and `snare_memory` (run 47718433417). The what-if's hook-off columns equal them on all 15 tracks: T3, T1, and T3s (the chip's snare events and the human snares) at every horizon. So every difference below is the filter alone.
- **Method:** 15 complete reviews, device level.
  - T3 is phase 1's (the fold's prediction at the tracker's own cycles, at the onsets' known lag).
  - T3s is the chip's nRF52840 snare events on the cycle choice's chosen form, as §9's snare L5.
  - T1 is the diagnostic.
  - The evidence is the chip's high band. Nothing reads or scores hats.

**T3 and T3s at h = 1** (off / H1 / H2 / both; T1 with the hook off):

| track | T1 | T3 | T3s (nRF events, chosen) | T3s (human snares) | τ present (frames) |
|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.531 | 0.454 / 0.513 / 0.518 / 0.521 | 0.198 / 0.185 / 0.187 / 0.187 | 0.226 / 0.274 / 0.273 / 0.273 | 0.395 |
| amapiano-vibez | 0.494 | 0.293 / 0.282 / 0.315 / 0.315 | 0.304 / 0.306 / 0.411 / 0.406 | 0.295 / 0.323 / 0.471 / 0.465 | 0.800 |
| dnb-energetic-breakbeat | 0.330 | 0.161 / 0.161 / 0.161 / 0.162 | 0.051 / 0.050 / 0.062 / 0.062 | 0.082 / 0.072 / 0.064 / 0.064 | 0.239 |
| dnb-liquid-jungle | 0.710 | 0.464 / 0.464 / 0.479 / 0.479 | 0.757 / 0.757 / **0.702** / **0.702** | 0.813 / 0.813 / 0.669 / 0.669 | 0.867 |
| dubstep-edm-halftime | 0.216 | 0.176 / 0.174 / 0.174 / 0.173 | 0.024 (all) | 0.024 (all) | 0.062 |
| edm-trap-electro | 0.728 | 0.341 / **0.302** / **0.288** / **0.298** | 0.134 / 0.139 / 0.134 / 0.128 | 0.247 / 0.307 / 0.283 / 0.297 | 0.650 |
| reggaeton-fuego-lento | 0.746 | 0.217 / 0.213 / 0.222 / 0.221 | 0.191 / **0.036** / **0.121** / **0.065** | 0.337 / 0.079 / 0.150 / 0.134 | 0.186 |
| techno-deep-ambience | 0.982 | 0.824 (all) | 0.371 / 0.375 / 0.375 / 0.371 | 0.335 (all) | 0.800 |
| techno-dub-groove | 0.672 | 0.543 / 0.547 / 0.541 / 0.541 | 0.000 / 0.124 / 0.118 / 0.118 | 0.264 / 0.127 / 0.127 / 0.127 | 0.820 |
| techno-machine-drum | 0.720 | 0.343 / 0.351 / 0.388 / 0.388 | 0.102 / **0.055** / **0.052** / **0.052** | 0.022 / 0.317 / 0.156 / 0.156 | 0.579 |
| techno-minimal-01 | 1.000 | 0.556 (all) | 0.547 (all) | 0.862 (all) | 0.997 |
| techno-minimal-emotion | 1.000 | 0.685 (all) | 0.645 (all) | 0.510 (all) | 0.282 |
| trance-goa-mantra | 0.991 | 0.927 (all) | 0.641 (all) | 0.870 / 0.882 / 0.882 / 0.882 | 0.781 |
| trance-infected-vibes | 0.989 | 0.563 / 0.556 / 0.556 / 0.556 | 0.300 (all) | 0.715 (all) | 0.388 |
| trance-party | 0.951 | 0.804 / 0.804 / 0.822 / 0.804 | 0.215 (all) | 0.525 (all) | 0.531 |
| **mean** | 0.737 | **0.490 / 0.491 / 0.497 / 0.497** | **0.299 / 0.293 / 0.302 / 0.298** | 0.408 / 0.411 / 0.403 / 0.403 | |

**Means at h = 2 and 4** (off / H1 / H2 / both):
- T3: h = 2 0.481 / 0.480 / 0.489 / 0.485; h = 4 0.469 / 0.474 / 0.485 / 0.481.
- T3s (nRF events): h = 2 0.304 / 0.294 / 0.305 / 0.301; h = 4 0.308 / 0.296 / 0.311 / 0.307.

**The bar (§4.16, fixed before this run). Every filter misses at every horizon:**

| filter | h | T3 Δ mean (period-loss tracks) | T3 down > 0.02 | T3s Δ mean | T3s down > 0.02 | bar |
|---|---|---|---|---|---|---|
| H1 | 1 | +0.0005 (+0.0017) | trap | −0.0054 | reggaeton, techno-machine | missed |
| H1 | 2 | −0.0017 (−0.0020) | reggaeton, techno-dub | −0.0097 | trap, reggaeton, techno-machine | missed |
| H1 | 4 | +0.0055 (+0.0099) | reggaeton | −0.0112 | reggaeton, techno-machine | missed |
| **H2** | 1 | **+0.0070 (+0.0104)** | trap −0.053 | +0.0036 | dnb-liquid −0.055, reggaeton −0.070, techno-machine −0.050 | missed |
| H2 | 2 | +0.0078 (+0.0092) | techno-dub | +0.0014 | dnb-liquid, reggaeton, techno-machine | missed |
| H2 | 4 | +0.0161 (+0.0232) | none | +0.0031 | techno-machine | missed (T3s only) |
| both | 1 | +0.0066 (+0.0118) | trap | −0.0011 | dnb-liquid, reggaeton, techno-machine | missed |
| both | 2 | +0.0032 (+0.0061) | reggaeton, techno-dub | −0.0027 | dnb-liquid, reggaeton, techno-machine | missed |
| both | 4 | +0.0123 (+0.0212) | reggaeton | −0.0006 | reggaeton, techno-machine | missed |

The period-loss tracks (T1 < 0.9 with the hook off) are 9: afrobeat, amapiano, both dnb, dubstep, trap, reggaeton, techno-dub and techno-machine.

**What the filters did to the decisions** (H2, the share of decisions whose period changed, T1 off → H2):
- **They move T1 far more than T3:**
  - amapiano: 37% of decisions changed, T1 0.494 → 0.866, T3 +0.022;
  - dnb-liquid: 19%, 0.710 → 0.863, T3 +0.015;
  - techno-machine: 21%, 0.720 → 0.854, T3 +0.045;
  - afrobeat: 17%, 0.531 → 0.703, T3 +0.064 (H1 alone: +0.059).
  - The right family doesn't make the fold predict the human kicks much better there. The fold's evidence (bass flux) is the limit, as the cycle choice and the kick evidence found (§9).
- **Where they hurt:**
  - **trap:** 24% changed, T1 0.728 → 0.719, T3 0.341 → 0.288. τ's median is 6.8 frames, a 16th at about 137 BPM. Why the kept candidates predict worse there is not diagnosed.
  - **techno-dub:** 17% changed, T1 0.672 → 0.581. τ's median is 7.56 frames. Its T3 is flat at h = 1 and −0.048 at h = 2.
  - **reggaeton:** τ present on only 19% of frames, but where it acts it moves the cycle the snare memory learned on. The chip's T3s falls from 0.191 to 0.036 (H1) and 0.121 (H2); the human snares fall too (0.337 → 0.079 / 0.150).
  - **techno-machine's T3s:** 0.102 → 0.052 while its human-snare T3s rises from 0.022 to 0.156. The chip's snare events fit the old cycle better than the new one, which is the snare events' limit, not the cycle's.
  - **dnb-liquid's T3s:** 0.757 → 0.702 under H2. Its human-snare T3s falls as much (0.813 → 0.669), so the new cycle is worse for its snares.
- **The steady tracks are untouched:** at most 2.4% of decisions changed (trance-infected), and T3 within ±0.02 on all six (trance-party +0.018 under H2, trance-infected −0.007).
- **The filters seldom abstain** (at most 7% of decisions, dnb-energetic under both). τ is present on 6% (dubstep) to 100% (techno-minimal-01) of frames.
  - techno-deep reads τ on 80% of frames, though its high band never reached the picker's event delta (§9): the ACF finds a pulse the picker can't.
  - dubstep, the stably wrong track, reads τ on 6% of frames, so the filters can't act there. dnb-energetic reads it on 24%: its T3 moves by at most 0.001.

**The flags** (hook off; §6's vote bar; 10 tracks judgeable on T1, 13 on T3, so the bars are 9 and 11):

| signal | T1 AUROC | T1 +/− | T1 low-q | T3 AUROC | T3 +/− | T3 low-q | votes |
|---|---|---|---|---|---|---|---|
| `tatumOk` | 0.835 | 9/1 | 7.57 | 0.744 | 9/2 | 2.31 | **T1** |
| `agree_t` | 0.840 | 10/0 | 3.43 | 0.791 | 10/3 | 1.98 | **T1** |
| `agree` (the chip's votes, reference) | 0.787 | 9/1 | 3.05 | 0.764 | 8/4 | 1.91 | T1 |

- **Both new flags earn a T1 vote and miss the T3 vote.** `agree_t` raises S2's tempo flag above `agree` (AUROC 0.79 → 0.84, signs 9/1 → 10/0). `tatumOk`'s low-quartile ratio, 7.57, is the largest of any signal measured here: a period that fails the tatum is very likely wrong.
- `agree` reproduces §9's firmware `agree` (0.79, 9/1, 3.0), a check on the replay.

**What it says:**
- **The tatum knows the period's family:** it flags wrong periods (T1 votes for `tatumOk` and `agree_t`), and as a filter it lifts T1 on the period-loss tracks (H2: amapiano, dnb-liquid, techno-machine, afrobeat).
- **That isn't pattern prediction.** The mean T3 moves by at most +0.007 at h = 1 (+0.016 at h = 4). Trap loses 0.05, and the snare memory loses more than 0.02 on three tracks. Pattern, not tempo: the bar is missed.
- **D1's finding stands, in a new form:** the period decision is the bottleneck for T1, but for T3 the fold's evidence is. A right family over bass-flux evidence predicts the kicks only a little better.

**What it decides (proposed):**
- **The what-if misses the plan's bar for every filter.** No port (step 4), no phase 4 proposal. Nothing on the chip changes.
- **For the owner:**
  1. stop here and keep the reference and harness tools;
  2. or keep `agree_t` and `tatumOk` as candidate **T1** flags for item 8 (the period, judged by T3) and for the trust signals. They can't go on the nRF52840 as designed (§4.16, about 1.22 KB against about 48 B spare); the ESP32-S3 holds them.
  - Neither is proposed as an influence.

### The phase filter (§4.17, §7 item 7): the shadow phase's what-if on the reviews (2026-12-06)

#### Re-run after the cycle choice's anchored pointer (#362; 2026-12-07): the T3s loss is gone

tracker-study run **47908731087** (`phase_filter`) on staging `65405c2` (#362 at `914d985`, then two plan-only commits; no code changed after #362). Dispatched again after run 47900746321 sat queued for 45 minutes with no job. The study's own "today" columns serve as the control (the shadow is scored on the same run's windows, §6).

| h | T3 today → shadow | Δ T3 [95%] | T3s nRF today → shadow | Δ T3s [95%] | without the top track | median | up / down | T3s human |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.490 → 0.495 | +0.005 [−0.006, +0.020] | 0.374 → 0.369 | **−0.005 [−0.028, +0.018]** | −0.011 | −0.015 | 7 / 8 | 0.471 → 0.439 |
| 2 | 0.483 → 0.487 | +0.005 [−0.006, +0.019] | 0.380 → 0.376 | −0.004 [−0.029, +0.022] | −0.009 | +0.002 | 9 / 6 | 0.476 → 0.454 |
| 4 | 0.470 → 0.476 | +0.006 [−0.004, +0.019] | 0.374 → 0.357 | −0.017 [−0.041, +0.006] | −0.022 | −0.014 | 5 / 10 | 0.468 → 0.441 |

- **T3s: the loss is gone, as the pointer diagnosis predicted.** At h = 1 it was −0.089 [−0.175, −0.017] before #362 and is −0.005 [−0.028, +0.018] now, within the noise. The steady tracks recover:
  - techno-minimal-01: 0.522 → 0.054 before, now 0.632 → 0.531 (−0.101, the one track down beyond its own noise with dubstep −0.024);
  - techno-minimal-emotion: 0.645 → 0.210 before, now 0.683 → 0.666;
  - trance-goa-mantra: 0.799 → 0.554 before, now 0.799 → 0.760.
- **What is left on techno-minimal-01 is probably the anchored pointer's second limit** (a hypothesis, not yet tested): each hit is binned relative to its own jittered start, and S3's window loses or doubles a kick whose start jittered past half a bin (§4.24). Draft #375's bar clock, which placed each kick at its own bin, was closed unbuilt (2026-12-08: the fixed bar is within noise of the fold, §9 "The memories against the fold"), so the phase filter is not re-measured with it.
- **T3 unchanged:** +0.005 [−0.006, +0.020] at h = 1, −0.000 without its top track (trance-infected +0.080), 7 up / 7 down. Up, within the noise. techno-machine −0.025 is down beyond its own noise.
- **Human snares** (the snare memory's ceiling): 0.471 → 0.439 at h = 1. trance-goa-mantra 0.897 → 0.694 and techno-dub 0.293 → 0.126 lose most.
- **What it decides (proposed):** the filter is up within the noise on T3 and flat within the noise on T3s. No 4f proposal, no port.


tracker-study runs 47806377446 (`phase_filter`) and 47806382186 (`tatum`) on branch `study/pippet-tatum-review-l5` at `07970e4`: staging `60371fa` (the measurement layer, #351, #356–#359) plus #360, #361 and the study's new measurements; same-hour staging control on `60371fa`: `confidence` 47806386563 and `snare_memory` 47806391134.
- **The control:** today's T3 and T1 equal `confidence` on all 15 tracks. Today's T3s equals `snare_memory`'s on 11 of 15 (nRF events) and 12 of 15 (human snares). The rest differ because the study now scores today and the shadow on the windows both of them score (§6's shared windows), and `snare_memory` scores each stream on its own windows.
- **How it is read** (§6, owner 2026-12-07): the mean gain over the 15 reviews, with its paired bootstrap 95% interval, the mean without the track that gained most (leave-one-out minimum), the median and the counts up and down. One losing track is a loose end, not a veto.

| h | T3 today → shadow | Δ mean [95% interval] | without the top track | median | up / down | down beyond its own noise |
|---|---|---|---|---|---|---|
| 1 | 0.490 → 0.495 | **+0.005 [−0.007, +0.019]** | −0.001 (trance-infected +0.080) | +0.001 | 8 / 7 | techno-machine −0.025 |
| 2 | 0.483 → 0.487 | +0.004 [−0.006, +0.019] | −0.001 | −0.003 | 7 / 8 | none |
| 4 | 0.470 → 0.475 | +0.005 [−0.005, +0.019] | −0.000 | +0.002 | 10 / 5 | none |

- **T3: up, within the noise.** The gain rests on one track (trance-infected +0.080). The two losses the review traced to the alignment shrink: techno-minimal-01 from −0.077 to −0.023, dnb-liquid from −0.060 to −0.015. D4's timing tracks gain +0.004 (techno-dub +0.038, afrobeat +0.013; techno-machine −0.025, dubstep −0.012). The first-built filter gave −0.002. T2 on the frame clock: 0.287 → 0.296.
- **T3s (the chip's nRF52840 snare events through the snare memory): a loss,** −0.089 [−0.175, −0.017] at h = 1, without the top track −0.100, median −0.053, up/down 6 / 9. Human snares: 0.444 → 0.346.
  - The loss sits on the steady tracks, where the shadow's cycles are within a frame of today's (`pfDiffMs` median 5–7 ms): techno-minimal-01 0.522 → 0.054, techno-minimal-emotion 0.645 → 0.210, goa 0.799 → 0.554.
  - **Diagnosed on techno-minimal-01** (one local harness run, traced per cycle; 2026-12-07). It is real, not a measurement bug: the cycle choice's pointer slips on the shadow's jittered cycle starts.
    - **Not a lag, sign or reference error.**
      - The shadow's starts sit −0.17 frame (median) from today's on every 10 s stretch, except one 10 s excursion at 50–60 s, where the shadow locked 4.6 frames late.
      - Today's own cycles moved uniformly by −1 to +1 frame keep the chosen T3s at 0.52–0.60.
      - Swapping the shadow's 40–60 s for today's leaves it at 0.12. The excursion isn't the cause.
      - The report frame, the reported period and the snare events' windows aren't it either: events in no window are 31 against today's 22.
    - **The mechanism:**
      - The shadow's start-to-start span varies by −0.7 to +1.3 frames cycle to cycle. It follows the frame rounding of each kick event at a fractional period, a three-cycle pattern at 29.3 frames, and the bass-note events between kicks. Today's phase, smoothed toward the fold's accent, varies by ±0.25.
      - The cycle choice advances its bar candidates by the span rounded to S3's bins (`toNextBins`; a bin is 1.83 frames here). A span more than half a bin from the period slips the pointer by a whole bin: 26 times on the shadow's cycles, 6 on today's.
      - Each slip permanently rotates the bar candidates against the music, so the bar and chosen forms smear: chosen 0.522 → 0.054, bar 0.610 → 0.097.
      - The 1× form doesn't use the pointer, and it barely moves (0.063 → 0.028).
    - **Confirmed by removing the slips:** with every pointer step within one bin of the period taken as the period, the shadow's chosen T3s is 0.499 and bar 0.568 (today's 0.531 and 0.614).
    - **What it means:** the T3s loss is the cycle choice's pointer bug: `toNextBins` rounds each step on its own, so sub-bin jitter accumulates into whole-bin slips (§10 item 7). #362 fixes it, replacing the pointer with an anchor-based one that must tolerate about ±1 frame of jitter. The filter's starts jitter by about a frame, which T3 (±50 ms) doesn't see. **Re-measured after #362 (above): the loss is gone, −0.005 [−0.028, +0.018].**
- **The filter's state, per track:**
  - λ₀ (online) runs from 0.2 a second (techno-deep) to 5.1 (techno-minimal-01, whose kick events are bass notes) and 4.4 (trance-infected).
  - Alignments (the accent moved to another peak) run 0.6 a minute (goa) to 77 (dnb-energetic).
  - V never reaches its bound.
- `pfSd` keeps its T3 vote (AUROC 0.918, 12 of 13 tracks; T1: no vote).
- **What it decides (proposed):** the fixed filter gains within the noise on T3 and loses on T3s. The T3s loss is the cycle choice's pointer bug (§10 item 7, fixed in #362); re-measure after it lands. No 4f proposal, no port.

#### As first measured (2026-12-06)

> **Re-measured 2026-12-07** after the snap fix (§10 item 7): §9, "The memories against a sub-frame shift of the cycle starts". The T3s drop shrinks from −0.098 to −0.069 (nRF events) and from −0.077 to −0.067 (human); T3, and so the verdict, is unchanged.

Study `phase_filter` (tracker-study run **47744241634**, branch `study/phase-filter-l5` at `f7e9059` = staging `8d2784a` (#344) plus the restart fix below and the study; corpus main). An earlier run of the same code (47740796437) scored the human snares at the onsets' lag instead of the kick events'; every other number is identical to it.
- **The test gate passed first:** the whole `tests/tracker` suite with the harness on corpus main, nothing skipped, including every layer of §4.17 that applies (L1, L2, L4, the mutants), and the tracker's C++ units.
- **The staging control ran in the same hour,** on `8d2784a`: `confidence` (run 47740799615) and `snare_memory` (runs 47740802469 and, beside the final run, 47744244856); staging didn't move. **The study's today columns equal them on all 15 tracks:** T1 and T3 at h = 1, 2 and 4 (`confidence`), and T3s on the nRF events and on the human snares at every horizon (`snare_memory`). So every difference below is the shadow phase alone.
- **The first run (47737649624) stopped on the reference's own assertion** (an event probability over 1, a negative posterior variance) on dubstep and techno-machine: after a jump from a bar to a beat the tracker holds the bar's pattern until its next analysis, and the filter read its 16 peaks as fractions of a beat. A restart now drops the old period's template until the next pattern (§4.17, as built; a test and its mutant). No number from the first run is used.
- **Method:** 15 complete reviews, device level, one harness run per review. Today's T3 is phase 1's (the tracker's cycles); the shadow's is the same pattern at the same moments placed by the shadow's cycles. T3s is the chip's nRF52840 snare events through the snare memory on the chosen form, on each set of cycles; the human snares beside it. T2 on the frame clock for both phases.

**T3 and T3s at h = 1** (today / shadow; T1 unchanged; D4's timing tracks marked):

| track | T1 | T3 | T3s (nRF events) | T3s (human snares) | T2 frames | pfDiffMs median / p95 | restarts/min |
|---|---|---|---|---|---|---|---|
| afrobeat (D4 timing) | 0.531 | 0.454 / 0.455 | 0.198 / 0.127 | 0.226 / 0.159 | 0.200 / 0.225 | 9.0 / 136 | 88.6 |
| amapiano | 0.494 | 0.293 / **0.324** | 0.304 / 0.316 | 0.295 / 0.310 | 0.179 / 0.177 | 6.8 / 109 | 43.3 |
| dnb-energetic | 0.330 | 0.161 / 0.150 | 0.051 / 0.061 | 0.082 / 0.070 | 0.001 / 0.015 | 34.4 / 218 | 86.6 |
| dnb-liquid | 0.710 | 0.464 / **0.404** | 0.757 / 0.695 | 0.813 / 0.713 | 0.088 / 0.084 | 13.3 / 198 | 36.6 |
| dubstep (D4 timing) | 0.216 | 0.176 / 0.161 | 0.024 / 0.000 | 0.024 / 0.000 | 0.057 / 0.042 | 16.3 / 143 | 92.0 |
| trap | 0.728 | 0.341 / 0.325 | 0.134 / 0.183 | 0.247 / 0.276 | 0.069 / 0.069 | 6.0 / 116 | 82.4 |
| reggaeton (timing, outside the pool) | 0.746 | 0.217 / 0.227 | 0.191 / 0.192 | 0.337 / 0.300 | 0.387 / 0.334 | 6.9 / 108 | 78.2 |
| techno-deep | 0.982 | 0.824 / 0.836 | 0.371 / 0.414 | 0.335 / 0.465 | 0.524 / 0.519 | 11.3 / 96 | 21.5 |
| techno-dub (D4 timing) | 0.672 | 0.543 / **0.580** | 0.000 / 0.000 | 0.264 / 0.063 | 0.149 / 0.216 | 8.9 / 152 | 60.3 |
| techno-machine (D4 timing) | 0.720 | 0.343 / **0.371** | 0.102 / 0.085 | 0.022 / 0.124 | 0.030 / 0.011 | 7.7 / 98 | 96.2 |
| techno-minimal-01 | 1.000 | 0.556 / **0.479** | 0.547 / 0.367 | 0.862 / 0.526 | 0.531 / 0.500 | 5.9 / 90 | 1.5 |
| techno-minimal-emotion | 1.000 | 0.685 / 0.673 | 0.645 / 0.213 | 0.510 / 0.588 | 0.519 / 0.508 | 3.5 / 36 | 0.5 |
| goa | 0.991 | 0.927 / 0.928 | 0.641 / 0.125 | 0.870 / 0.564 | 0.547 / 0.541 | 4.0 / 29 | 13.8 |
| trance-infected | 0.989 | 0.563 / **0.611** | 0.300 / 0.065 | 0.715 / 0.430 | 0.528 / 0.550 | 5.8 / 116 | 18.4 |
| trance-party | 0.951 | 0.804 / 0.791 | 0.215 / 0.161 | 0.525 / 0.383 | 0.492 / 0.489 | 2.8 / 57 | 31.7 |
| **mean** | 0.737 | **0.490 / 0.488** | **0.299 / 0.200** | 0.408 / 0.331 | 0.287 / 0.285 | | |
| D4 timing tracks (4) | | 0.379 / 0.392 | | | | | |

**Means at h = 2 and 4** (today / shadow): T3 0.481 / 0.481 and 0.469 / 0.468; T3s (nRF events) 0.304 / 0.204 and 0.308 / 0.198. D4's timing tracks: +0.011 at h = 2, +0.009 at h = 4.

**The bar (§4.17, fixed before this run): missed at every horizon.**

| h | T3 Δ mean (D4 timing tracks) | up | T3 down > 0.02 | T3s Δ mean | T3s down > 0.02 | bar |
|---|---|---|---|---|---|---|
| 1 | −0.0024 (+0.0127) | 8 of 15 | dnb-liquid −0.060, techno-minimal-01 −0.077 | −0.098 | 8 tracks | missed (checks 1, 3, 4) |
| 2 | −0.0006 (+0.0105) | 8 of 15 | dnb-energetic, dnb-liquid, techno-minimal-01 | −0.100 | 8 tracks | missed |
| 4 | −0.0011 (+0.0085) | 10 of 15 | dnb-liquid, techno-minimal-01 | −0.110 | 11 tracks | missed |

**What the shadow phase does to T3:**
- **On D4's timing tracks it helps a little where the period is right:** techno-dub +0.037 (T2 0.149 → 0.216), techno-machine +0.028, reggaeton +0.010; afrobeat +0.001 and dubstep −0.015, the two whose period is wrong half the time or more (T1 0.53, 0.22). The filter changes the phase only, and the restarts (60–96 a minute on these tracks: every period jump) hand it today's phase back each time.
- **Elsewhere it gains where the fold's accent wanders and loses where the bass events mislead it:** trance-infected +0.048 and amapiano +0.031 gain; techno-minimal-01 −0.077 and dnb-liquid −0.060 lose. Those two are kick-event-precision tracks (precision 0.25 and 0.35, phase 2: the kick events are bass events), so the filter's timing evidence there is bass notes, which today's accent fold averages away over every epoch.
- **The steady tracks are untouched** (goa +0.001, techno-deep +0.012, trance-party −0.013, techno-minimal-emotion −0.012): `pfDiffMs` is within a frame there (medians 3–11 ms).
- **T2 doesn't move on the mean** (0.287 → 0.285 on the frame clock): phase 1's "phase unstable" windows are not, on these tracks, a phase the kick events could steady.

**The T3s drop is mostly the snare memory's quantization, not the phase (found here).**
- The snare memory's T3s falls hardest on the steady tracks, where the shadow's cycles are within a frame of today's: goa 0.641 → 0.125, techno-minimal-emotion 0.645 → 0.213.
- **A check on goa** (a local run, the human snares at the onsets' lag): today's own cycle starts, every one moved by the same sub-frame amount (through the same `shadow_run`), move the human-snare T3s from 0.877 to 0.816 (−1 frame), 0.877 (−0.5), 0.839 (+0.25), **0.530 (+0.5)**, 0.879 (+1.0) and 0.849 (+2.0); the 1× form swings between 0.62 and 0.02. The nRF events' T3s reads 0.80 at −0.5 frame and 0.45 at +0.25.
- **The same on the reviews:** placing the human snares at the kick events' lag (21.7 ms) instead of the onsets' (23.7 ms), 2 ms, moved today's human-snare T3s by up to 0.08 between the two runs (techno-minimal-emotion 0.591 → 0.510, dubstep at h = 4 0.081 → 0.036).
- Why (derived, not yet tested): S3's bins are 2 frames, hits are whole frames, and the memory reads a bin by its counts with a ±1-bin snap. Today's cycle starts sit less than a frame before the frame they are reported in, so each hit lands in the same bin every cycle; a start off that grid by a fraction of a frame splits a hit between two bins, its counts halve, and the 1× prediction can vanish.
- **So T3s through the snare memory cannot judge a sub-frame phase change** in either direction. Today's T3s is not wrong as a measure of today's system; but a shift that changes nothing audible moves it by up to 0.35. Listed in §10, item 7.
- **The verdict doesn't rest on it:** T3 alone misses the bar (checks 1 and 3).

**`pfSd` as a flag** (−√V, the shadow's windows, §6's bar): T3 AUROC 0.878, 12 of 14 tracks (bar 12), low-quartile ratio 2.60: **a T3 vote**. T1 0.751, 7/3: no vote. It earns the vote mostly between tracks (median √V 7 ms on the steady tracks, 25–31 ms on dubstep, dnb-energetic, techno-machine), as the other trust flags do. It is reported, not used.

**What it decides (proposed):**
- **The what-if misses §4.17's bar at h = 1, 2 and 4.** No 4f proposal, no port; nothing on the chip changes. The size, had it passed: about 36 B of state (88 B with a cached template) against `rsBytes` 4060 of 4096.
- **For the owner:**
  1. stop here and keep the reference, the hook and the tools;
  2. or keep `pfSd` as a candidate T3 trust flag (it would need its 36 B on the nRF52840, where 36 B are left: none to spare);
  3. the snare memory's sensitivity to sub-frame cycle starts is a measurement question for item 6, independent of this item.
  - Neither is proposed as an influence.

### The cycle choice (§4.24, §7 item 9): L5 on the reviews (2026-12-05)

Study `cycle_choice` (tracker-study run 47480879959, staging `25ba945` with #294 merged; corpus main), after its test gate passed with nothing skipped, after #294's L1–L4 and L6 (§8). 15 complete reviews; T3 at the kick events' known lag (21.7 ms, `harness_lag`, #296). A first run on #294's head before #298's lock rule (run 47469473582) differs only on dnb-energetic, by at most 0.02. The study already scored the tracker's own cycles (the C calls): on #303 its output is byte-identical (run 47481103984; "T3 on the tracker's own cycles", above).
- **Method:** T3 at ±50 ms per 4 s window; the offset searched once per predictor at h = 1 and kept at every horizon; the horizons on the windows every predictor covers.
- **Predictors, each the chip's prediction of the coming held cycle:**
  - **1×:** S3's counts (today's multiple: the cycle the tracker holds);
  - **bar:** the predictor nearest 4 human beats within 4% (an oracle choice, D4's fixed bar on the chip's cycles; 1× where none is, "bar avail" the share where one is);
  - **chosen:** the chip's choice;
  - **table on chosen:** the offline what-if (the pattern-sequence table's reference over the chosen candidate's bars, from the chip's kick events; the chip's own table where the choice is 1×).
- **Chosen beats:** the share of predicted cycles whose chosen cycle spans under 2, 2, 3, 4 or 8 human beats (the 1× counts under its own length).

| track | 1× h1 / h2 / h4 | bar h1 / h2 / h4 | chosen h1 / h2 / h4 | table on chosen h1 / h2 / h4 | chosen beats <2 / 2 / 3 / 4 / 8 | bar avail |
|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.379 / 0.361 / 0.337 | 0.341 / 0.315 / 0.315 | 0.384 / 0.358 / 0.345 | 0.374 / 0.344 / 0.348 | 0.584 / 0.084 / 0.000 / 0.273 / 0.000 | 0.636 |
| amapiano-vibez | 0.218 / 0.228 / 0.241 | 0.201 / 0.217 / 0.239 | 0.195 / 0.202 / 0.216 | 0.276 / 0.284 / 0.320 | 0.746 / 0.005 / 0.010 / 0.239 / 0.000 | 0.481 |
| dnb-energetic-breakbeat | 0.071 / 0.055 / 0.111 | 0.104 / 0.111 / 0.116 | 0.088 / 0.068 / 0.102 | 0.146 / 0.132 / 0.116 | 0.687 / 0.130 / 0.000 / 0.000 / 0.000 | 0.450 |
| dnb-liquid-jungle | 0.656 / 0.635 / 0.598 | 0.656 / 0.635 / 0.598 | 0.643 / 0.627 / 0.599 | 0.609 / 0.625 / 0.600 | 0.240 / 0.000 / 0.000 / 0.440 / 0.000 | 0.533 |
| dubstep-edm-halftime | 0.030 / 0.015 / 0.020 | 0.030 / 0.024 / 0.020 | 0.030 / 0.015 / 0.020 | 0.034 / 0.022 / 0.022 | 0.667 / 0.019 / 0.000 / 0.114 / 0.000 | 0.343 |
| edm-trap-electro | 0.131 / 0.127 / 0.119 | 0.332 / 0.333 / 0.314 | 0.207 / 0.201 / 0.194 | 0.195 / 0.217 / 0.211 | 0.604 / 0.198 / 0.000 / 0.198 / 0.000 | 0.846 |
| reggaeton-fuego-lento | 0.258 / 0.268 / 0.255 | 0.273 / 0.246 / 0.297 | 0.258 / 0.268 / 0.255 | 0.314 / 0.291 / 0.268 | 0.697 / 0.028 / 0.000 / 0.264 / 0.011 | 0.972 |
| techno-deep-ambience | 0.875 / 0.884 / 0.854 | 0.893 / 0.915 / 0.866 | 0.875 / 0.884 / 0.854 | 0.856 / 0.874 / 0.845 | 0.938 / 0.052 / 0.000 / 0.009 / 0.000 | 0.986 |
| techno-dub-groove | 0.458 / 0.521 / 0.556 | 0.455 / 0.429 / 0.419 | 0.394 / 0.400 / 0.427 | 0.341 / 0.415 / 0.453 | 0.504 / 0.009 / 0.000 / 0.487 / 0.000 | 0.966 |
| techno-machine-drum | 0.315 / 0.280 / 0.272 | 0.367 / 0.298 / 0.291 | 0.339 / 0.288 / 0.270 | 0.370 / 0.288 / 0.276 | 0.431 / 0.267 / 0.000 / 0.302 / 0.000 | 0.784 |
| techno-minimal-01 | 0.448 / 0.446 / 0.442 | 0.428 / 0.438 / 0.436 | 0.448 / 0.446 / 0.442 | 0.450 / 0.453 / 0.446 | 1.000 / 0.000 / 0.000 / 0.000 / 0.000 | 0.988 |
| techno-minimal-emotion | 0.544 / 0.545 / 0.544 | 0.541 / 0.539 / 0.530 | 0.544 / 0.545 / 0.544 | 0.608 / 0.614 / 0.613 | 1.000 / 0.000 / 0.000 / 0.000 / 0.000 | 0.988 |
| trance-goa-mantra | 0.942 / 0.936 / 0.936 | 0.927 / 0.914 / 0.911 | 0.942 / 0.936 / 0.936 | 0.906 / 0.920 / 0.928 | 0.591 / 0.409 / 0.000 / 0.000 / 0.000 | 0.987 |
| trance-infected-vibes | 0.503 / 0.502 / 0.499 | 0.431 / 0.430 / 0.428 | 0.443 / 0.442 / 0.440 | 0.446 / 0.449 / 0.464 | 0.352 / 0.648 / 0.000 / 0.000 / 0.000 | 0.985 |
| trance-party | 0.793 / 0.784 / 0.771 | 0.700 / 0.699 / 0.669 | 0.703 / 0.694 / 0.686 | 0.520 / 0.519 / 0.515 | 0.338 / 0.000 / 0.000 / 0.662 / 0.000 | 0.985 |
| **mean** | 0.441 / 0.439 / 0.437 | 0.445 / 0.436 / 0.430 | 0.433 / 0.425 / 0.422 | 0.430 / 0.430 / 0.428 | | |

**T3s** (the reference on the human snares at the chip's cycles and lock, choosing by its own F there), h = 1, 1× / bar / chosen:

- afrobeat-feelgood-groove: 0.039 / 0.279 / 0.249
- amapiano-vibez: 0.181 / 0.303 / 0.292
- dnb-energetic-breakbeat: 0.053 / 0.182 / 0.087
- dnb-liquid-jungle: 0.703 / 0.703 / 0.819
- dubstep-edm-halftime: 0.024 / 0.024 / 0.024
- edm-trap-electro: 0.116 / 0.440 / 0.247
- reggaeton-fuego-lento: 0.031 / 0.547 / 0.337
- techno-deep-ambience: 0.313 / 0.473 / 0.335
- techno-dub-groove: 0.076 / 0.346 / 0.323
- techno-machine-drum: 0.022 / 0.203 / 0.050
- techno-minimal-01: 0.508 / 0.948 / 0.862
- techno-minimal-emotion: 0.089 / 0.657 / 0.468
- trance-goa-mantra: 0.616 / 0.924 / 0.870
- trance-infected-vibes: 0.022 / 0.802 / 0.715
- trance-party: 0.277 / 0.584 / 0.525
- **mean**: 0.205 / 0.494 / 0.414

**Against M1 on its two-bar tracks** (M1's kick F at the human bar beside the chip's T3, h = 1):

| track | M1 P1 | M1 P2 | M1 PS | chip 1× | chip chosen | table on chosen |
|---|---|---|---|---|---|---|
| dnb-energetic-breakbeat | 0.555 | 0.900 | 0.911 | 0.071 | 0.088 | 0.146 |
| dubstep-edm-halftime | 0.484 | 0.956 | 0.962 | 0.030 | 0.030 | 0.034 |

**Synthetic** (the study's own runs, T3 against the truth, h = 1): A1 1.000 for every predictor (1× on every cycle); A11 1× 0.287, chosen 0.366, the two-bar candidate chosen on 24% of cycles; A4 1× 0.465, chosen 0.674 (the bar after the change); A5 1× 0.521, chosen 0.354 (S3 holds 1.5 beats there, so no candidate is a bar, §4.24 "As built").

**What it says:**
- **The proposed bar (mean T3 up, no track down by more than 0.02) is not met at any horizon.** Chosen against 1×: −0.009, −0.014 and −0.015 on the mean at h = 1, 2 and 4.
  - Up: trap +0.076 (0.131 → 0.207), techno-machine +0.024, dnb-energetic +0.017.
  - Down by more than 0.02: trance-party −0.090, techno-dub −0.064, trance-infected −0.060, amapiano −0.023.
- **The fixed bar, an oracle on the chip's cycles, is flat too** (+0.004 on the mean at h = 1): trap 0.131 → 0.332, techno-machine +0.052, dnb-energetic +0.033; down on trance-party (−0.093, where D4's bar also lost, −0.18), trance-infected (−0.072) and afrobeat (−0.038). On the chip's kick evidence the bar's gain is on a few tracks, not D4's 10 of 15 with the bass-flux fold.
- **Where the choice loses, it chose by its own evidence against the human kicks.** It picks a longer cycle on 66% of trance-party's cycles (4 beats), 65% of trance-infected's (2 beats) and 49% of techno-dub's (4 beats), because those candidates' F on the chip's kick events lead the 1×'s; against the human kicks they predict worse. S3's kick events include bass notes (§4.4), so a predictor that folds them better is not one that predicts the kicks better. This is the evidence limit §9 found for the table: item 10's better kick evidence comes before any kick gain from the cycle.
- **With perfect evidence the choice works** (snares, the reference on the human snares at the chip's cycles): T3s 0.205 → 0.414 on the mean (the oracle bar 0.494), up on 14 of 15 tracks, dubstep unchanged (trance-infected 0.02 → 0.72, techno-minimal-emotion 0.09 → 0.47, reggaeton 0.03 → 0.34). Choosing the cycle by realised F recovers most of the bar's gain when the evidence is right.
- **The two-bar table on the chosen cycle** gains on dnb-energetic (0.071 → 0.146) and not on dubstep (0.030 → 0.034), far below M1's 0.91 and 0.96. On dubstep the candidates formed on a beat (2, 3 and 4 beats), so a two-bar memory exists only as the table over 4-beat bars, chosen on 11% of its cycles. Over all tracks the what-if loses (mean 0.430 against 0.441; trance-party −0.273), so the chip's table should not follow the chosen cycle on today's evidence.

**What it decides (proposed):** the cycle choice stays reported only (R1). For kicks its gain waits on better kick evidence (item 10: the verifier); for snares, a snare memory (item 6) should choose its cycle this way: with the human snares the choice doubles T3s. The pattern-sequence table keeps following S3's held cycle. The owner decides any influence step.

### The kick evidence (§4.25, §7 item 10): L5 on the reviews (2026-12-05)

Study `kick_evidence` (tracker-study run **47581375439**, branch `feat/kick-evidence-l5` = staging `18da7de` with #313, plus the study; corpus main). It ran after its test gate passed with nothing skipped, after #313's L1–L4 and L6 (§8). 15 complete reviews, T3 at the kick events' known lag (21.7 ms) since #310.
- **Events:** K has a human kick within ±50 ms, B none. The AUROC is of P (each decided event's percussiveness), K against B. Precision and recall are given for all kick events and for the confirmed ones (those not rejected).
- **The what-if:** S3's, the cycle choice's and the pattern-sequence table's references, driven at the chip's own cycles and lock by three streams: all kick events, the confirmed ones, and the human kicks (the ceiling).

| track | K / B | AUROC | K confirmed | B rejected | precision all → confirmed | recall all → confirmed | T3 1× all / conf / human | T3 chosen all / conf / human |
|---|---|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 234 / 196 | 0.69 | 0.75 | 0.54 | 0.54 → 0.66 | 0.99 → 0.75 | 0.373 / 0.369 / 0.367 | 0.383 / 0.368 / 0.398 |
| amapiano-vibez | 332 / 327 | **0.47** | 0.88 | 0.06 | 0.50 → 0.49 | 0.96 → 0.85 | 0.220 / 0.201 / 0.205 | 0.197 / 0.173 / 0.202 |
| dnb-energetic-breakbeat | 132 / 103 | 0.70 | 0.61 | 0.68 | 0.56 → 0.71 | 0.77 → 0.47 | 0.058 / 0.030 / 0.042 | 0.107 / 0.065 / 0.120 |
| dnb-liquid-jungle | 66 / 107 | 0.86 | 0.65 | 0.87 | 0.38 → 0.75 | 0.59 → 0.39 | 0.656 / 0.661 / 0.671 | 0.665 / 0.661 / 0.785 |
| dubstep-edm-halftime | 93 / 58 | 0.86 | 0.43 | 0.98 | 0.62 → 0.98 | 0.65 → 0.28 | 0.007 / 0.000 / 0.000 | 0.007 / 0.000 / 0.000 |
| edm-trap-electro | 127 / 30 | 0.66 | 0.44 | 0.90 | 0.81 → 0.95 | 0.68 → 0.30 | 0.156 / 0.000 / 0.128 | 0.221 / 0.035 / 0.237 |
| reggaeton-fuego-lento | 65 / 113 | 0.74 | 1.00 | 0.11 | 0.37 → 0.39 | 0.97 → 0.97 | 0.245 / 0.256 / 0.219 | 0.245 / 0.256 / 0.397 |
| techno-deep-ambience | 192 / 19 | 0.89 | 0.53 | 0.95 | 0.91 → 0.99 | 1.00 → 0.53 | 0.875 / 0.875 / 0.875 | 0.875 / 0.875 / 0.875 |
| techno-dub-groove | 178 / 28 | 0.66 | 0.51 | 0.64 | 0.86 → 0.90 | 0.80 → 0.41 | 0.458 / 0.220 / 0.472 | 0.394 / 0.229 / 0.495 |
| techno-machine-drum | 223 / 7 | (0.77) | 0.66 | 0.71 | 0.97 → 0.99 | 0.98 → 0.65 | 0.315 / 0.168 / 0.349 | 0.296 / 0.210 / 0.319 |
| techno-minimal-01 | 218 / 580 | 0.80 | 0.84 | 0.61 | 0.27 → 0.45 | 1.00 → 0.84 | 0.448 / **0.807** / 0.908 | 0.448 / **0.682** / 0.908 |
| techno-minimal-emotion | 145 / 249 | 0.60 | 0.67 | 0.45 | 0.37 → 0.42 | 0.63 → 0.42 | 0.544 / 0.374 / 0.876 | 0.544 / 0.374 / 0.888 |
| trance-goa-mantra | 187 / 111 | 0.81 | 0.90 | 0.50 | 0.63 → 0.75 | 0.93 → 0.85 | 0.942 / 0.942 / 0.942 | 0.942 / 0.942 / 0.942 |
| trance-infected-vibes | 169 / 352 | 0.86 | 0.78 | 0.76 | 0.32 → 0.61 | 1.00 → 0.78 | 0.503 / **0.860** / 0.860 | 0.443 / **0.822** / 0.835 |
| trance-party | 175 / 93 | 0.83 | 0.64 | 0.87 | 0.65 → 0.90 | 0.98 → 0.63 | 0.793 / 0.843 / 0.825 | 0.703 / **0.843** / 0.825 |
| **mean (15)** | | | | | | | **0.440 / 0.440 / 0.516** | **0.431 / 0.436 / 0.548** |

The table's choice: 0.438 / 0.425 / 0.528. The fixed bar (an oracle): 0.430 / 0.385 / 0.542. techno-machine-drum's AUROC is in brackets: it has 7 B events, under the 10 the rule needs.

**T3s** (the human snares, unchanged by construction) are, at the known lag: 1× 0.202, chosen 0.408 on the mean (the cycle choice's study gave 0.205 and 0.414 before #310's known-lag scoring).

**What it says:**
- **The score is kick evidence on most tracks.** P ranks K above B on 13 of the 14 tracks with both classes (rule met). The exception is amapiano (0.47), whose log drum is a percussive bass, the limit §4.25 named.
  - Precision rises on every track but amapiano: trance-infected 0.32 → 0.61, dnb-liquid 0.38 → 0.75, techno-minimal-01 0.27 → 0.45, dubstep 0.62 → 0.98, trance-party 0.65 → 0.90.
- **It loses many real kicks.** Recall falls from a mean of 0.86 to 0.61. Real kicks whose attack doesn't lift five of the eight bands above 437 Hz are rejected: trap's 808s (0.68 → 0.30, as §4.25 expected), dubstep (0.65 → 0.28), techno-deep (1.00 → 0.53), techno-dub (0.80 → 0.41).
- **The bar is not met.** Confirmed against all, chosen at h = 1: **+0.004 on the mean.**
  - Up on 3 tracks: trance-infected **+0.379**, techno-minimal-01 **+0.234**, trance-party **+0.140**.
  - Down by more than 0.02 on 6: trap −0.186, techno-minimal-emotion −0.170, techno-dub −0.165, techno-machine −0.086, dnb-energetic −0.042, amapiano −0.024.
  - The 1× is flat too (0.440 → 0.440; up 3, down 5) and so is the table (−0.013). Every horizon is the same picture.
- **Where it helps and where it hurts, by the events' precision.**
  - It gains where most kick events were bass notes *and* the kicks have a broadband attack: techno-minimal-01, trance-infected and trance-party.
    - On the first two the confirmed stream reaches the perfect-evidence ceiling or near it (1×: 0.807 against 0.908; 0.860 against 0.860).
    - These are two of D4's four pattern-loss tracks.
  - It loses where the events were already mostly kicks (precision 0.81–0.97: trap, techno-dub, techno-machine). There it only drops kicks.
  - It loses on techno-minimal-emotion, the other pattern-loss track, where P barely separates (0.60). This is probably item 1 of "What the harness tests found" (bass and hats alone).
- **A label-free per-track choice is the open question.** Choosing the better stream per track, an oracle, would give chosen 0.482 against 0.431 (1× 0.492 against 0.440). The human kicks give 0.548. The chip would need to make that choice without labels, causally.
  - Weighting rather than filtering is a further proposal, not built.
  - Choosing the stream by each one's realised F against its own events is circular (§9, the cycle choice: a stream that folds its own events better needn't predict the kicks better).
  - The published literature on this choice, and three candidates with their test plans: `KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md` (2026-12-06).
- **Checks:**
  - The what-if driven by all kick events reproduces the chip's own 1× T3 window by window on 10 of 15 tracks, which include every track named above as a gain or a large loss. On amapiano, trap and reggaeton the means differ by 0.005–0.025, and dnb-energetic and dubstep differ in single windows.
  - The likely cause is the 4% period gate on the reference's float64 cycle length against the chip's float32. That affects the three streams alike, but those five tracks carry that uncertainty.
  - techno-minimal-emotion's kick-event lag search disagrees with the known lag (−72 ms), as before.

**What it decides (proposed):** the kick evidence stays **reported only** (R1), and nothing on the chip reads it. As kick evidence it works where the events are bass notes and the kicks have an attack: on those tracks it recovers most of the perfect-evidence gain. Used as a filter it costs as much elsewhere. For the owner:
1. keep it as built (reported);
2. study a label-free, causal choice between all and confirmed events per section (or weighting by P), offline first, as a new what-if;
3. return to item 5 (the hi-hat grid), the owner's previous order.
No phase 4 step is proposed.

### The label-free choice between the kick-event streams (§4.25, research §3): L5 on the reviews (2026-12-06)

Study `kick_evidence`, extended (tracker-study run **47706703801**, branch `study/kick-evidence-choice` at `1c04331`, corpus main `b8aa699`). The staging control ran in the same hour: run **47706706119**, staging `7d8303f`.
- **The baselines reproduce exactly** on both runs: streams 1 and 2, 1× 0.440 / 0.440 and chosen 0.431 / 0.436; the oracle 0.492 and 0.482. So the share of the oracle's gain uses #316's baselines.
- **Every test layer passed first,** in the test gate with nothing skipped.
- **15 complete reviews,** T3 at the known lag.
- **Common windows:** every choice stream and the lockstep's own stream 1 are scored on the windows all of them cover (71–201 per track). "All" below is that stream 1. Each bar compares a candidate with it window for window.
- **First run:** an earlier run (47703706378, with staging control 47703709086) scored each stream on its own windows. On three tracks (amapiano, reggaeton, trance-party) the window sets differed from stream 1's: a candidate that never left stream 1 read −0.005. The verdicts were the same.

T3 at h = 1, 1× / chosen. "All" is on the common windows. Confirmed and the oracle (the better of streams 1 and 2 per track) are on the study's windows, as #316 recorded them. "On 2" is candidate 1's share of cycles on stream 2.

| track | all | confirmed | oracle | candidate 1 | on 2 | candidate 2 | gated | control (P) | logistic |
|---|---|---|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.373 / 0.383 | 0.369 / 0.368 | 0.373 / 0.383 | 0.373 / 0.383 | 0 / 0 | 0.368 / 0.379 | 0.373 / 0.383 | 0.359 / 0.356 | 0.314 / 0.344 |
| amapiano-vibez | 0.225 / 0.201 | 0.201 / 0.173 | 0.220 / 0.197 | 0.225 / 0.201 | 0 / 0 | 0.181 / 0.180 | 0.225 / 0.201 | 0.195 / 0.178 | 0.132 / 0.127 |
| dnb-energetic-breakbeat | 0.058 / 0.107 | 0.030 / 0.065 | 0.058 / 0.107 | 0.058 / 0.107 | 0 / 0 | 0.051 / 0.079 | 0.058 / 0.098 | 0.030 / 0.038 | 0.039 / 0.039 |
| dnb-liquid-jungle | 0.656 / 0.665 | 0.661 / 0.661 | 0.661 / 0.665 | 0.656 / 0.668 | 0 / 0.03 | 0.657 / 0.702 | 0.657 / 0.702 | 0.586 / 0.618 | 0.184 / 0.449 |
| dubstep-edm-halftime | 0.007 / 0.007 | 0.000 / 0.000 | 0.007 / 0.007 | 0.007 / 0.007 | 0 / 0 | 0.007 / 0.007 | 0.007 / 0.007 | 0.000 / 0.000 | 0.000 / 0.000 |
| edm-trap-electro | 0.156 / 0.221 | 0.000 / 0.035 | 0.156 / 0.221 | **0.099 / 0.160** | 0.21 / 0.13 | 0.122 / 0.199 | 0.138 / 0.214 | 0.020 / 0.055 | 0.010 / 0.030 |
| reggaeton-fuego-lento | 0.255 / 0.255 | 0.256 / 0.256 | 0.256 / 0.256 | 0.255 / 0.255 | 0 / 0.10 | 0.260 / 0.260 | 0.255 / 0.255 | 0.243 / 0.255 | 0.197 / 0.236 |
| techno-deep-ambience | 0.892 / 0.892 | 0.875 / 0.875 | 0.875 / 0.875 | 0.892 / 0.892 | 0 / 0 | 0.892 / 0.892 | 0.892 / 0.892 | 0.698 / 0.700 | 0.687 / 0.687 |
| techno-dub-groove | 0.458 / 0.394 | 0.220 / 0.229 | 0.458 / 0.394 | 0.441 / **0.352** | 0.30 / 0.52 | 0.451 / 0.417 | 0.458 / 0.376 | 0.000 / 0.072 | 0.000 / 0.010 |
| techno-machine-drum | 0.315 / 0.296 | 0.168 / 0.210 | 0.315 / 0.296 | **0.204 / 0.244** | 0.47 / 0.47 | 0.316 / 0.297 | 0.315 / 0.296 | 0.180 / 0.199 | 0.160 / 0.186 |
| techno-minimal-01 | 0.448 / 0.448 | 0.807 / 0.682 | 0.807 / 0.682 | 0.559 / 0.448 | 0.21 / 0 | 0.456 / 0.457 | 0.468 / 0.468 | 0.701 / 0.585 | 0.161 / 0.224 |
| techno-minimal-emotion | 0.544 / 0.544 | 0.374 / 0.374 | 0.544 / 0.544 | 0.546 / 0.546 | 0.03 / 0.03 | 0.556 / 0.556 | 0.554 / 0.554 | 0.333 / 0.332 | 0.290 / 0.290 |
| trance-goa-mantra | 0.942 / 0.942 | 0.942 / 0.942 | 0.942 / 0.942 | 0.942 / 0.942 | 0 / 0 | 0.942 / 0.942 | 0.942 / 0.942 | 0.942 / 0.942 | 0.935 / 0.938 |
| trance-infected-vibes | 0.503 / 0.443 | 0.860 / 0.822 | 0.860 / 0.822 | 0.735 / 0.658 | 0.61 / 0.55 | 0.847 / 0.745 | **0.824 / 0.773** | 0.860 / 0.841 | 0.775 / 0.835 |
| trance-party | 0.829 / 0.736 | 0.843 / 0.843 | 0.843 / 0.843 | 0.829 / 0.829 | 0.80 / 0.80 | 0.829 / 0.783 | 0.829 / 0.818 | 0.696 / 0.706 | 0.540 / 0.534 |
| **mean (15)** | **0.444 / 0.436** | 0.440 / 0.436 | 0.492 / 0.482 | 0.455 / 0.446 | | 0.462 / 0.460 | **0.466 / 0.465** | 0.390 / 0.392 | 0.295 / 0.329 |

**The bar** (the plan's: against stream 1, the chosen cycle, h = 1: mean T3 up and no track down by more than 0.02). The share of the oracle's gain is the window-for-window gain over the oracle's (0.482 − 0.431 chosen, 0.492 − 0.440 at 1×). The difference of the means against #316's baselines is in brackets.

| stream | chosen, h = 1: Δ mean; tracks down > 0.02 | bar | oracle share | 1×, h = 1: Δ mean; tracks down > 0.02 | oracle share | chosen h = 2 / h = 4 |
|---|---|---|---|---|---|---|
| candidate 1 (choice by J) | +0.011; trap −0.061, techno-machine −0.052, techno-dub −0.042 | **missed** | 0.22 (0.29) | +0.011; techno-machine −0.111, trap −0.057 | 0.21 (0.29) | missed / missed |
| candidate 2 (slot weights) | +0.024; dnb-energetic −0.028, trap −0.022, amapiano −0.021 | **missed** | 0.47 (0.57) | +0.018; amapiano −0.044, trap −0.034 | 0.35 (0.42) | missed (reggaeton −0.031) / missed (dnb-energetic −0.041) |
| **candidate 2, gated** | **+0.030; none** (worst techno-dub −0.018, dnb-energetic −0.009) | **met** | **0.59** (0.67) | **+0.022; none** (worst trap −0.018) | **0.42** (0.50) | **met (+0.032) / met (+0.029)** |
| control: fixed soft weight from P | −0.044; 10 tracks | missed | −0.86 | −0.055; 9 tracks | −1.06 | missed / missed |
| logistic calibration of P (offline) | −0.107; 11 tracks | missed | −2.10 | −0.149; 11 tracks | −2.87 | missed / missed |

At 1×, the gated variant misses at h = 2 and 4 (trap −0.034 and −0.032).

**Candidate 1's bias check (decides whether it can be trusted):**
- **Method:** per track, J (TPR − FPR of each stream's predictions) against P's flags beside the same against the human K/B classes, both summed over the whole track.
- **The two order the streams differently** on 6 of the 14 judged tracks at 1× (amapiano, dnb-liquid, dubstep, reggaeton, techno-dub, techno-minimal-01) and on 5 of 14 for the chosen cycle (amapiano, dubstep, trap, techno-dub, techno-minimal-01). techno-machine (7 B events) is not judged.
- **They differ in both directions:**
  - on techno-dub the flags favour stream 2 (J −0.08 → +0.07) while the truth favours stream 1 (0.35 → 0.17);
  - on techno-minimal-01 the flags favour stream 1 (0.29 against 0.24) while the truth favours stream 2 (0.32 against 0.59).
- **So P's flags are not a trustworthy stand-in for the classes in this rule,** and candidate 1 can't be trusted on this music. Its losses are where the flags mislead:
  - trap (P rejects 56% of its kicks);
  - techno-machine and techno-dub (P rejects a third to half of their real kicks).
- **This is the research's named risk:** P's errors repeat at the same slot. Blum & Mitchell's selection lemma needs them independent of the hypothesis.

**What the weights did** (mean weight of the K events / the B events, gated):
- **They separate where the gain is:** trance-infected 0.97 / 0.39, trance-party 1.00 / 0.39, techno-minimal-01 1.00 / 0.71, dnb-liquid 0.94 / 0.56, techno-deep 1.00 / 0.40.
- **They stay near 1 for both** where P misleads or the events are already kicks: trap 0.99 / 0.89, techno-dub 0.99 / 0.96, techno-machine 0.99 / 1.00, amapiano 0.99 / 1.00, dubstep 0.86 / 0.91.
- **Why the gate falls back:** it removes an event only when its slot confirms under half the busiest slots' rate. Where 808s or soft kicks share slots with confirmed ones (trap, techno-dub), or nothing separates (amapiano), it keeps stream 1, which is the per-slot fallback the research hoped for.
- **The slot weights** also lower the in-between slots (w < 1 for ρ_b between ½ρ* and ρ*). That costs amapiano and trap at 1×.
- **The controls down-weight every soft kick** (trap K 0.46, techno-dub K 0.45 under the control; the logistic sits near 0.5 for everything, a = −0.33 to −0.96, b = 0.07 to 0.15 per dB). They lose almost everywhere, as research §2.5 expected. The logistic fails because its calibrated posterior on these events is near ½, and expected counts at ½ halve the evidence.

**Where the gated variant's gain comes from, and its limits:**
- **Most of the mean comes from one track:** trance-infected +0.330 (chosen) and +0.321 (1×). Next are trance-party +0.082 (chosen only), dnb-liquid +0.037 (chosen), techno-minimal-01 +0.020 and techno-minimal-emotion +0.010. Every other track is within ±0.02: seven at 0.000, and trap −0.007, dnb-energetic −0.009 and techno-dub −0.018.
- **On techno-minimal-01, the largest single gainer of the confirmed stream (+0.234 chosen), it recovers +0.020:** 71% of its B events keep weight 1, because their slots confirm above half the busiest slots' rate.
- **On synthetic 808s (A15, P confirming 17% at the beats without a bass note) it loses 0.852 → 0.772 (1×):** a track whose P confirmations fall only on some kick slots would lose kicks the same way. No review shows it (worst −0.018).

**What it decides (proposed):**
- **The gated variant of candidate 2 clears the plan's bar,** at the chosen cycle (h = 1, 2 and 4) and at the 1× (h = 1). It captures 59% of the oracle's gain window for window (0.67 by the means).
- **Candidate 1, the slot weights and both controls miss.** Candidate 1's bias check fails on a third of the tracks, so it is not trusted.
- **Superseded (2026-12-06):** the owner chose the gate in S3 itself, with no shadow, and it is built (§4.25, "The kick gate"; below, "The kick gate on the chip"). As first proposed:
- **Proposed for the owner, not built: a reported-only chip port of the gated variant,** on both chips (R1: nothing reads it, L3–L6 as §4.25).
  - **What it needs:** two counts per S3 bin, c_b and n_b, and the integer gate 2(c_b + ½)(N + 1) ≥ (n_b + 1)(C + ½) per event. The weights are 0 or 1, so the cycle-choice candidates' counts stay whole and need no new storage.
  - **The cost differs from the research's ~190 B:** α counts only the events weighted 1, so n_b is a second count.
    - As Q8 uint16, the two counts are 352 B, over the nRF52840's 224 B.
    - As whole uint8 counts they are 176 B and fit, since S3's 200 ceiling bounds them. The novelty quarter and the remap division would then floor to whole events, which this L5 (Q8) didn't measure: the port's reference must model it and L5 re-run on it before L3.
  - **The ESP32-S3 holds either form.**
- **No phase 4 step is proposed.** The influence of the gated stream on S3, the table or the cycle choice would be a later owner decision.


#### M2: swing per track

Kicks and snares together, at the nearest 16th of the human grid after the swing check:

| track | off-16th hits | off − on (ms) | the medians at the 4 16ths of the beat (ms) |
|---|---|---|---|
| afrobeat-feelgood-groove | 93 | −0.9 | 0.0 / −2.5 / 0.3 / −0.5 |
| amapiano-vibez | 156 | 0.2 | −0.1 / 0.4 / 0.1 / 0.0 |
| dnb-energetic-breakbeat | 59 | 0.4 | −0.1 / 0.5 / 0.2 / 0.0 |
| edm-trap-electro | 197 | −3.6 | −1.2 / −1.1 / 4.2 / −0.3 |
| techno-dub-groove | 68 | 2.6 | −0.1 / − / −0.6 / 2.3 |
| techno-machine-drum | 56 | 6.1 | −0.7 / 3.5 / 5.6 / 5.6 |
| techno-minimal-emotion | 2 | 17.8 | −0.0 / 30.7 / − / 4.9 |
| trance-party | 1 | −4.7 | 0.0 / − / − / −4.7 |
| reggaeton-fuego-lento | 0 | − | −0.3 / − / 13.7 / − |
| the other 6 | 0 | − | the on-16ths within ±2.7 ms |

**What it decides: swing-aware slots (§4.22) are not built.** No track's off − on is above 25 ms with at least 20 off-16th hits; the largest with enough hits is 6.1 ms (techno-machine-drum), about a third of a frame. Seven of the reviewed tracks have no off-16th kick or snare at all. The one late "and" is reggaeton's (position 2 of its grid beat, +13.7 ms): 8th-note swing inside the on-16th control, under a frame and below the bar.
- The garage track, where swing was most expected, has no complete review yet.
- No on-16th median is more than a frame off (none flagged). The decision holds either way round the parity (every |off − on| is small).
- **About `track_grid` (fixed in blinky-corpus#57; "The human grid fixed", below):**
  - On the old grid, the origin was not on the beat phase holding the most hits on 5 tracks. On the fixed grid every origin shift is 0.
  - **edm-trap-electro was the one misread.** Its beats were right all along. The "3 16ths" counted its kick-and-clap unison twice: 128 hits against 122, but 70 onsets against 122. At that phase one beat of every bar holds no kick, snare or even ADTOF hi-hat. Its off − on is now −3.6 ms over 197 off-16th hits (it was +3.6 over 184, with the classes swapped), and its late 16th is the "and" of the beat (position 2, +4.2: 8th-note swing inside the on-16th control, as reggaeton's).
  - The decision holds as before: the largest |off − on| with enough hits is 6.1 ms.
  - **The manifest's 240.7 BPM for edm-trap-electro was wrong; 139.0 is right.** The 240.7 came from the consensus beat labels of 2026-03-13. They were regenerated the next day to 139.5 (the archived copy), but the manifest wasn't. The human grid fits 139.00 with every hit within 12 ms. #57 sets the manifest to 139.0 and says where it comes from. No `pattern_gt.json` exists for the track, so no tempo score read the bad value.

#### M3: ducking after kicks against bass notes

The dip after each un-biased kick-band event, K (a human kick within ±50 ms) against B (none), within-track AUROC (above 0.5: K dips more). Events with the next one within about 130 ms aren't scored. Since 2026-12-05 the events are placed at the harness's known kick-event lag, 21.7 ms, not each track's searched lag (run 47457913806; the old table: 47391929368; old → new in "The known detection lag", above).

| track | K / B scored | pad AUROC (spread) | K / B median dip (dB) | low AUROC |
|---|---|---|---|---|
| afrobeat-feelgood-groove | 207 / 132 | 0.519 (0.032) | 0.0 / 0.0 | 0.369 |
| amapiano-vibez | 256 / 275 | **0.440** (0.025) | 0.0 / 0.0 | 0.333 |
| dnb-energetic-breakbeat | 126 / 95 | 0.835 (0.039) | 4.2 / 0.6 | 0.233 |
| dnb-liquid-jungle | 45 / 94 | **0.425** (0.053) | 0.0 / 0.4 | 0.350 |
| dubstep-edm-halftime | 87 / 47 | 0.753 (0.052) | 3.3 / 0.0 | 0.116 |
| edm-trap-electro | 122 / 28 | 0.891 (0.061) | 3.6 / 0.0 | 0.404 |
| reggaeton-fuego-lento | 64 / 92 | 0.589 (0.047) | 6.2 / 4.4 | 0.460 |
| techno-deep-ambience | 192 / 19 | 0.794 (0.070) | 2.7 / 0.8 | 0.763 |
| techno-dub-groove | 167 / 22 | **0.494** (0.066) | 0.7 / 1.0 | 0.480 |
| techno-machine-drum | 218 / 7 | 0.670 (0.111) | 0.5 / 0.0 | 0.224 |
| techno-minimal-01 | 218 / 168 | 0.726 (0.030) | 2.6 / 0.0 | 0.387 |
| techno-minimal-emotion | 135 / 151 | 0.777 (0.034) | 2.4 / 0.0 | 0.561 |
| trance-goa-mantra | 183 / 75 | 0.661 (0.040) | 3.1 / 0.1 | 0.134 |
| trance-infected-vibes | 150 / 35 | 0.678 (0.054) | 1.5 / 0.0 | 0.433 |
| trance-party | 174 / 22 | 0.684 (0.065) | 2.3 / 0.8 | 0.480 |

**What it says:**
- **Pad band:** K dips more than B on 11 of the 14 tracks with at least 10 events of each class (techno-machine-drum has 7 B). Pooled AUROC 0.637. It was 12 of 14 and 0.648 at the searched lags: techno-dub-groove went from 0.528 to 0.494, within its spread of 0.5 both times.
- **Low band:** 2 of 14, pooled 0.379 (3 of 14, 0.401 at the searched lags). The kick's own energy fills the low band after a kick, so the bass's duck can't be seen there, as §4.15 expected.
- **The strongest separations are on four-on-the-floor tracks with few B events** (trap, techno-deep, techno-minimal), where the kick events are already precise.
- **On the three moving-bass tracks M3 was for, it is mixed:** reggaeton 0.59 (K 6.2 dB against B 4.4), amapiano 0.44 and dnb-liquid 0.43 (B dips more).
- **Within the spread:** techno-dub-groove (0.49) is within one spread of 0.5.
- **M3 reads each track's lag error directly.** Its dip window starts 30 ms after each event's onset, so moving a track's events by its searched lag minus 21.7 ms (−5.7 to +10.5 ms) moved the AUROC by up to 0.06: afrobeat 0.581 → 0.519, reggaeton 0.639 → 0.589, goa 0.633 → 0.661. It is a sensitivity of the measure, not a finding about pumping.

**What it decides (proposed): the rule for the pumping index (§4.19) is met on the pad band** (11 of 14 against the two-thirds asked, 10), so §4.19 would be built, reported only, on the pad band.
- **The owner may prefer to hold it.** Its own deciding measurement (§4.19 L5: kick-event precision on reggaeton, dnb-liquid and amapiano with events ranked by `duck`) is the use that matters, and on two of those three tracks B events dip more than K. Only reggaeton looks likely to gain.
- **A caveat on reading the table:** B events are mostly bass-note onsets, which raise the level after them. On A12 (no sidechain) the measure reads 0.5 ± 0.1 (L2), but real bass lines differ, so a small AUROC above 0.5 is weak evidence of pumping.

### The kick gate on the chip (§4.25, owner-approved 2026-12-06): L5 on the reviews

> **Re-measured 2026-12-07** after the snap fix (§10 item 7): §9, "The memories against a sub-frame shift of the cycle starts". 1× +0.014 (trap −0.054, missed), chosen +0.021 (trap −0.025); the gain is positive at every shift.

Study `kick_evidence` (tracker-study run **47718911615**, branch `feat/kick-gate-s3` at `34ed35b`, corpus main; staging control **47718913938** in the same hour).
- **The study's streams 1 and 2 reproduce on both runs:** 1× 0.440 / 0.440, chosen 0.431 / 0.436.
- **Stream "chip":** every kick event through the kick gate on the chip's decisions as of each cycle call. It reproduces the chip's own 1× predictions on the same 10 of 15 tracks as the staging run does with today's S3. The other five carry the known float32 period-gate difference (§9, "The kick evidence").
- **What is compared:** the gated memory against the same memory without the gate, on the windows both cover.

| T3 | ungated → gated (mean, 15) | tracks down > 0.02 | bar | offline (Q8 counts, final flags) |
|---|---|---|---|---|
| 1×, h = 1 | 0.440 → **0.461 (+0.022)** | none | **met** | +0.022 |
| 1×, h = 2 / h = 4 | +0.020 / +0.020 | trap −0.032 | missed | |
| chosen, h = 1 | 0.431 → **0.460 (+0.029)** | **dnb-energetic −0.021** | **missed by 0.001** | +0.030 |
| chosen, h = 2 / h = 4 | +0.030 / +0.026 | trap −0.022; dnb-energetic −0.037 and trap −0.022 | missed | |

Per track, chosen at h = 1, ungated / gated:

| | afrobeat | amapiano | dnb-energetic | dnb-liquid | dubstep | trap | reggaeton | techno-deep | techno-dub | techno-machine | minimal-01 | minimal-emotion | goa | trance-infected | trance-party |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chosen | 0.383 / 0.383 | 0.197 / 0.197 | 0.107 / **0.086** | 0.665 / 0.702 | 0.007 / 0.007 | 0.221 / 0.216 | 0.245 / 0.245 | 0.875 / 0.875 | 0.394 / 0.382 | 0.296 / 0.296 | 0.448 / 0.455 | 0.544 / 0.554 | 0.942 / 0.942 | 0.443 / **0.774** | 0.703 / **0.786** |
| 1× | 0.373 / 0.373 | 0.220 / 0.220 | 0.058 / 0.058 | 0.656 / 0.657 | 0.007 / 0.007 | 0.156 / 0.140 | 0.245 / 0.245 | 0.875 / 0.875 | 0.458 / 0.458 | 0.315 / 0.315 | 0.448 / 0.455 | 0.544 / 0.554 | 0.942 / 0.942 | 0.503 / **0.827** | 0.793 / 0.793 |

**What it says:**
- **The chip's path reproduces the offline result at the 1×** (+0.022, the bar met) and nearly at the chosen cycle (+0.029 against +0.030).
- **One track crosses the line at the chosen cycle:** dnb-energetic −0.021 against −0.009 offline.
- **The two differences from the offline L5 are the chip's:**
  - whole uint8 slot counts (floors at a quarter, a remap and the ceiling) instead of Q8;
  - an event still undecided when its cycle is learned (the last 64 ms of the window) counts as confirmed, where offline every flag was final.
- **The gain is where offline put it:** trance-infected +0.331 (chosen) and +0.324 (1×), trance-party +0.083 (chosen), dnb-liquid +0.037.
- **Parity:**
  - L3 exact on all 18 corpus tracks (`rhythm_signals_corpus.py`: 18/18) and on the synthetic scenarios;
  - the gate changes S3's, the trust Q's, the table's and the cycle choice's trace lines on every corpus track (696–9215 lines);
  - with the gate off everything else is byte-identical, S1 and S2 included, on all 18 tracks.

**What it decides (proposed):** the gate stays on as built (owner-approved; S3's outputs are reported only).
- At the chosen cycle the plan's bar is missed by 0.001 on dnb-energetic. **Owner, 2026-12-06: keep the gate on** (dnb-energetic is a wrong-period track whose T3 is near zero either way; no constant was tuned to pass).
- **Owner, 2026-12-07: the gate stays on**, after the re-measure (1× +0.014 and chosen +0.021, trap the one track down; the mean up at every sub-frame shift): "we need to pay attention to the average gains. if all styles improve slightly, and only one loses, then that is an overall win. We can likely figure out what is wrong with the single track at a later time." This is §6's revised bar; trap's loss is a §10 item 7 loose end.
- The constants were not changed to make it pass.

### The review's fixes to the pattern structures and the kick gate (§4.18, §4.24, §4.25): L5 on the reviews (2026-12-07, #362)

Each branch run is set against a staging run of the same study, dispatched in the same minute. The branch is #362 rebased onto the measurement layer (#351, #354, #356, #357, #358). Intervals are the shared helper's (`verdict.py`): a paired bootstrap 95% interval over the 15 reviews, the sign-flip p, the mean without the top track, the median and the up/down counts.

**Re-measured with the anchored pointer** (§4.24, the second revision the same day): tracker-study 47871450433 (`cycle_choice`), 47871461993 (`pattern_sequence`) and 47871473012 (`kick_evidence`), against same-minute staging controls 47871456355, 47871467656 and 47871477564. These are the numbers below. The carried-remainder runs gave the same reading within 0.003 on every mean: cycle choice 47790037164, table 47790045457, gate 47799141804.

**The kick gate, measured on the chip's own dumps** (#358: every review run again with `--no-kick-gate=1`, the chip's predictions paired on the windows both cover):

| T3, h = 1 | staging gate (busiest bins) | redesigned gate (+ the other fixes) |
|---|---|---|
| chosen, gate on − off | +0.017 [−0.002, +0.039], p 0.085; without the top track +0.008; 6 up / 4 down | **+0.033 [−0.010, +0.096]**, p 0.153; without the top track +0.006; 8 up / 4 down |
| 1×, gate on − off | +0.012 [−0.006, +0.034], p 0.156; 5 up / 2 down | +0.012 [−0.014, +0.042], p 0.252; 6 up / 5 down |
| trance-infected, chosen / 1× (off → on) | 0.421 → 0.554 / 0.427 → 0.551 | 0.421 → **0.832** / 0.427 → **0.607** |
| trap (edm-trap-electro), chosen / 1× | −0.033 / −0.063 | **−0.077 / −0.098** |

- **The gate's case, on the owner's rule (the mean gain): stronger at the chosen cycle (+0.033 against +0.017), unchanged at the 1× (+0.012 both), and more concentrated.** Without trance-infected the chosen gain is +0.006, against +0.008 before. Neither interval excludes 0.
- **trance-infected:** the 1× recovers part of what #347 cost (0.551 → 0.607). The reviewer's busiest-by-confirmed-events what-if had reached 0.851; the weighted reference doesn't. At the chosen cycle it reaches 0.832.
- **trap is the one loser and loses more** (1× −0.098, chosen −0.077). Its loose end (§10 item 7: the clap sharing the kick's bin, near-threshold kicks) is what "What it can't do" in §4.25 predicts: a confirmed non-kick in a kick slot raises the reference.

**The cycle choice** (study `cycle_choice`), branch against control per review:

| T3 | staging | branch | branch − staging |
|---|---|---|---|
| chosen, h = 1 | 0.461 | **0.494** | **+0.033 [+0.001, +0.076]**, p 0.050; without the top track +0.015; 10 up / 4 down; reading: gain |
| chosen, h = 2 / h = 4 | 0.465 / 0.457 | 0.495 / 0.484 | +0.030 [+0.001, +0.071] (p 0.040) / +0.027 [−0.003, +0.068] |
| bar, h = 1 | 0.455 | 0.490 | +0.034 [−0.001, +0.077] |
| the table on the chosen cycle | 0.417 | 0.440 | +0.023 [−0.005, +0.060] |
| 1×, h = 1 | 0.469 | 0.469 | −0.000 [−0.009, +0.010] |
| T3s chosen (the human snares) | 0.425 | 0.440 | |

- **Within the branch, chosen against 1×** is +0.025 [+0.001, +0.059], p 0.039 (reading: gain): no track down beyond its own noise. On staging it is −0.008 [−0.027, +0.011].
- **The gains:** trance-infected +0.278, techno-dub +0.108, techno-machine +0.087, afrobeat +0.055. **The losses:** trap −0.047, dnb-energetic −0.023.

**The pattern-sequence table** (study `pattern_sequence`; the pointer doesn't reach it, and both runs agree):
- The table, h = 1: 0.411 → **0.442**, +0.032 [+0.000, +0.070], p 0.049, 10 up / 5 down (reading: gain). Trap −0.055 and techno-machine −0.026 are down beyond their own noise.
- At h = 2: +0.031 [−0.004, +0.079].
- Within the branch, the table against 1× is −0.025 [−0.062, +0.004], against −0.057 [−0.107, −0.015] on staging. It still trails the 1× (§4.18's bar missed). Its chosen form is +0.004 [−0.005, +0.014] against the 1×.

**M1's PS on the labels** (study `ceiling`, 47795469654 against 47795474263; labels only), mean kick F over the 15 reviews:
- 0.937 → 0.930: the founding costs a bar or two at each start (A11: one bar at 6/7).
- Snares 0.901 → 0.903.
- PS still beats P1 by more than 0.05 F on dnb-energetic and dubstep, and now on reggaeton too.

**Against a sub-frame shift of the cycle starts** (study `subframe`, 47795478449 against 47795483403; T3 at h = 1, spread = max − min over the 21 shifts of −1 to +1 frame):

| | staging, mean / max spread | branch, mean / max spread |
|---|---|---|
| table, human snares | 0.225 / 0.759 (goa 0.759) | **0.190 / 0.636 (goa 0.286)** |
| table, nRF snare events | 0.203 / 0.593 | 0.174 / 0.511 |
| table, human kicks | 0.089 / 0.290 | **0.151 / 0.319** |
| table, chip kicks | 0.109 / 0.297 | **0.162 / 0.334** |
| chosen, chip kicks (carried remainder) | 0.117 / 0.473 | 0.099 / 0.260 |
| bar, chip kicks (carried remainder) | 0.115 / 0.382 | 0.080 / 0.182 |

- The goa swing that §10 item 7 left open (the table's circular snap) is gone: 0.759 → 0.286.
- **The kicks' table grew more sensitive to the shift.** Which patterns are founded, and when, now depends on which early cycles match each other, so one shifted start can change the founding order. goa's human-kick table goes from 0.009 to 0.207. Reported; no verdict rests on the table.
- The cycle choice's bar and chosen forms are steadier: the pointer's carried remainder.
- **The kick gate's gain averaged over the shifts:** chosen +0.033 [−0.009, +0.088] (staging +0.025 [−0.001, +0.056]), 1× +0.018 (staging +0.021).

**L6 (#362's hardware gate, `json info` on the box's two test chips running its head):**
- `rsBytes` **4088 on both chips** (4060 before the fixes, 4128 before packing; R6's 4096 is a hard cap, held by a `static_assert`). Head 98c77ae, after the anchored pointer.
- nRF52840: `rsCleanUs` 135 µs own (#352's unbiased accounting), 168 µs wall; the S3, table and choice stages 0 µs own on a mean frame.
- ESP32-S3: 142 µs.
- `framesLate` 0 on both.
- The box's `rhythm_signals_cost`: 198 µs, pass (it had warned at 208 µs on the earlier head).

**What it says:**
- The fixes do what the review asked: the cycle choice and the table gain on the mean, the goa swing goes, the chip and the references agree exactly, and the L1 tests and mutants hold.
- The gate redesign doesn't restore trance-infected to the reviewer's what-if, and it deepens trap's loss. On the owner's rule (2026-12-07: the mean gain decides, one losing track is a loose end) the gate stays on, and trap stays the §10 loose end.

### The memories against a sub-frame shift of the cycle starts (§10 item 7): mechanism, fix, re-measure (2026-12-07)

#346 found that moving goa's cycle starts by half a frame took its human-snare T3s from 0.877 to 0.530. A shift that small changes nothing audible, so it shouldn't move the measure.

**The sweep** (study `subframe`, `subframe_study.py`): every one of the chip's cycle starts is moved by the same amount, from −1 to +1 frame in steps of 0.1, on all 15 complete reviews. The memories are the snare memory study's (1×, table, chosen and the bar oracle), scored by T3 at h = 1. There are five streams: the human snares and the human kicks (whole frames, at the kick events' lag), the nRF52840's snare events, and the chip's kick events with and without the kick gate.
- **Baseline:** run 47760166738, staging's code (`a102d09`) plus the study.
- **Fix:** run 47760169496, `fix/memory-subframe-robust` at `3ce2e48`.

**Three mechanisms, each traced to the cycles where two shifts diverge** (diagnostic runs 47759292982 and 47759707027):

1. **S3's snap had a floor of p > 1/2 (the chip and every reference). Fixed.**
   - Events sit on whole 16 ms frames, cycle starts are fractional, and S3's bins are about 1.6 frames wide. So a slot within half a frame of a bin edge lands on either side of it from cycle to cycle, which happens at about 60% of positions.
   - The snap joined the two halves only into a neighbour with p > 1/2. A slot hit on half the cycles or fewer (a backbeat on a beat cycle) never joined. Both halves stayed near 1/4, under the reading's 0.4, so the slot was predicted at some sub-frame positions and not at others.
   - The fix: a hit moves to the neighbour that expects it more, at any p. That is the bin `score()` already credits it to, so learning now matches scoring (§4.7).
   - It applies to RhythmSignals' S3, PatternSequence and CycleChoice, and to their references.
2. **The snare memory lost events decided after their cycle was scored (study only; the chip has no snare memory). Fixed.**
   - The snare score decides 2 frames after the candidate. A cycle's window ends less than a frame before its report.
   - An event in the window's last frames was therefore decided too late for its own cycle, and it lies before the next cycle's window, so it was never counted.
   - On-beat snares sit exactly there. A shift of +0.1 to +0.2 frame lost nearly all of them: techno-deep-ambience's nRF predictions fell from 155 to 2, and trance-infected's chosen predictions from 31 to 2.
   - The fix: the memory scores a cycle once its window is decided, that is, the latency after the report (`provider_of`). No later event enters the window.
   - The chip's kick events are timestamped at their decision, so its kick memory never had this gap.
3. **The table snaps circularly (open, proposed below).** A hit at bin 0 that its stored pattern expects at bin nb − 1 moves there, which is a whole cycle later in time.
   - That is right for S3's 1×, because every cycle predicts the same bins. It is wrong for a per-cycle pattern.
   - On goa at +0.2 frame the table's human-snare T3s falls from 0.91 to 0.15. Its stored "snare cycle" learns the snare at its own end, so it predicts the snare a cycle late.

**Found on the way, all fixed with tests:**
- **`snap_dest_from` misread the snap.** It took the first held neighbour where the snap had picked the higher one. That case is common once the floor is gone, and the first sweep raised on it.
- **phase2_study's S3 had no kick gate.** S1's re-open reads S3's repPred, and since #338 the chip's S3 is gated. On A12 the study's S1 had agreed with the chip's only by a margin of 0.015 in repPred.
- **The kick gate's L4 assumed the gate never reaches S1.** It does, by design, through that re-open (A12h). The test now requires byte identity up to the first decision whose re-open input differs. Throughout the run, the tracker's own outputs, every trace input and the dumps must still be identical.

**The sensitivity, before → after:**

| stream | form | spread per review (mean / max), before | after | the 15-review mean over the shifts, before | after |
|---|---|---|---|---|---|
| human snares | 1× | 0.199 / 0.61 | 0.123 / 0.54 | 0.089–0.240 | 0.237–0.301 |
| human snares | chosen | 0.143 / 0.36 | 0.112 / 0.25 | 0.366–0.430 | 0.403–0.439 |
| nRF snare events | chosen | 0.234 / 0.67 | **0.125 / 0.35** | 0.160–0.307 | **0.302–0.339** |
| human kicks | 1× | 0.085 / 0.25 | 0.042 / 0.16 | 0.491–0.521 | 0.537–0.547 |
| chip kick events (gated) | chosen | 0.130 / 0.40 | 0.114 / 0.47 | 0.433–0.476 | 0.448–0.475 |
| human snares | table | 0.232 / 0.77 | 0.229 / 0.76 | 0.329–0.458 | 0.329–0.454 (mechanism 3) |

- **What stays:** a single review's T3 or T3s can still move by about 0.1 (chosen, mean spread) between two sets of cycles that differ by a fraction of a frame.
- **Means over the 15 reviews are firmer.** The chosen form's mean moves by up to 0.04 (0.03 on the nRF events).
- So a per-track change under about 0.1, or a mean change under about 0.03, between different cycle sets is within this noise.
- **Known answers:** `test_subframe.py` uses perfect evidence on a steady tracker. Over every shift the 1× form's T3s stays at 2/3 (it was 0 to 2/3 before) and the cycle choice's at 1. Every sub-frame position of a backbeat is predicted (29 of 63 failed before). The mutants restore the floor and the score-at-report.

**The re-measure** (each pair run in the same hour on `3ce2e48` and on staging `a102d09`; the staging controls reproduce the numbers above to three decimals, except the section reset's kick rows, which were measured before the kick gate):

| result | runs (fix / staging) | staging (h = 1) | fix (h = 1) | verdict |
|---|---|---|---|---|
| kick gate, 1× | 47760244586 / 47760247483 | 0.440 → 0.461 (+0.022), none down: **met** | 0.456 → 0.470 (+0.014), trap −0.054: **missed** | changes (old bar); passes §6's revised bar |
| kick gate, chosen | same | 0.431 → 0.460 (+0.029), dnb-energetic −0.021: missed | 0.444 → 0.465 (+0.021), trap −0.025: missed | same (old bar); passes §6's revised bar |
| snare memory, chosen: nRF events vs high band | 47760250000 / 47760252446 | 0.231 → 0.299, 7 down | 0.277 → 0.329, 7 down | missed, same |
| snare memory, human ceiling (1× / table / chosen / bar) | same | 0.214 / 0.434 / 0.408 / 0.492 | 0.266 / 0.436 / 0.425 / 0.506 | |
| section reset, nRF events chosen | same | 0.299 → 0.286 | 0.329 → 0.327 | missed, same |
| section reset, kick memory | same | chosen 0.456 → 0.437 (gated today; down dnb-liquid, trance-infected) | 0.461 → 0.444 (down 4–5 tracks) | hurt, both |
| phase filter, T3 | 47760255430 / 47760258816 | 0.490 → 0.489 | 0.490 → 0.489 | missed, same |
| phase filter, T3s nRF / human | same | −0.098 / −0.077 (8 / 9 down) | **−0.069 / −0.067** (8 / 8 down) | |

- **The kick gate's gain has the same sign at every shift but not the same size.** Over the shifts it is +0.021 (1×) and +0.025 (chosen) on the mean, and positive at every shift in both builds.
  - Its biggest track depends on alignment: trance-infected's chosen gain runs from +0.06 to +0.47 (mean +0.19).
  - trap loses at every shift (mean −0.03 to −0.05).
- **Averaged over the shifts, the gate's 1× bar is missed in both builds,** by trap. So the "1× bar met" of the chip's L5 rested on today's alignment. The owner's decision to keep the gate on (2026-12-06) didn't rest on that bar.
- **The section reset's kick verdict is stale on staging itself.** "Kick: not hurt" (above) was measured before the kick gate. With the gate, the reset costs the kick memory about 0.02 on the chosen mean in both builds. The reset is a reference only, so nothing is ported either way.
- **The phase filter's T3s drop is a third smaller after the fix** (−0.069 against −0.098 on the nRF events), and 8 tracks are still down. Its verdict rests on T3, which the fix doesn't touch.
- **No §7 decision changes.** The kick gate stays on: the owner confirmed it on 2026-12-07 and revised the bar to the mean gain (§6). The snare memory and the section reset stay references, and the phase filter misses.

### The week's verdicts on the fixed measurement layer (2026-12-07)

The measurement review of 2026-12-07 found the layer under this week's verdicts too weak to carry them:
- **No uncertainty.** With 15 reviews the noise on a mean T3 delta is about ±0.02–0.05, and decisions rested on deltas inside it.
- **Unpaired windows.** Compared streams were scored on their own windows, which moved a track by up to 0.036.
- **The kick gate read from a replay** that mismatched the chip on 7 of 15 tracks.
- **In-sample snare evidence.**
- **Smaller scorer flaws.**

The fixes:
- #351: uncertainty in every bar (`verdict.py`).
- #356: shared windows.
- #357: the scorer fixes.
- #358: the kick gate from the chip's own dumps.
- #359: held-out snare evidence.

§6 says how a verdict is now read.

**Runs.** Every study below was re-run on the fixed layer (branch `measure/all-fixes`, the five PRs together), each beside a staging control dispatched in the same hour on the old layer. Both runs of every pair passed the test gate first.

| study | fixed layer | staging control |
|---|---|---|
| `kick_evidence` (kick evidence, the label-free choice, the kick gate) | 47780592218 | 47777659364 |
| `snare_memory` (snare memory held out, section reset) | 47782416278 | 47777666249 |
| `pumping` | 47780609732 | 47777673900 |
| `tatum` (hi-hat grid) | 47784569558 | 47784579047 |
| `phase_filter` | 47784587944 | 47784597163 |
| `cycle_choice` | 47784605714 | 47784615991 |

The staging controls reproduce this section's earlier numbers. For example, the kick gate's replay reads 0.444 → 0.465 chosen with trap −0.025, as in "The memories against a sub-frame shift" above.

**The verdicts, h = 1, chosen form unless named.**
- **Columns:**
  - mean gain across the 15 complete reviews;
  - its paired bootstrap 95% interval;
  - the exact one-sided sign-flip p;
  - the mean without the track that gained most (named);
  - the median;
  - tracks up / down;
  - the reading (`verdict.reading`).
- **"Before":** what this section said, by the old rule (mean up and no track down by more than 0.02) or by §6's revised reading where one was given.

| feature | mean | 95% interval | p | without top | median | up / down | reading | before | changed? |
|---|---|---|---|---|---|---|---|---|---|
| kick evidence, confirmed vs all events | +0.018 | −0.058, +0.104 | 0.35 | −0.006 (techno-minimal-01) | 0.000 | 5 / 7 | up, within noise | missed (4 down) | no |
| kick choice, candidate 1 (balanced agreement) | +0.035 | −0.010, +0.091 | 0.10 | +0.015 (techno-minimal-01) | 0.000 | 6 / 3 | up, within noise | missed (2 down) | no |
| kick choice, candidate 2 gated | +0.020 | +0.003, +0.042 | 0.043 | +0.012 (trance-infected) | 0.000 | 6 / 2 | **gain** | met | no |
| kick choice, candidate 2 slot / P weight / logistic | +0.012 / −0.022 / −0.090 | −0.004, +0.030 / −0.100, +0.064 / −0.160, −0.022 | 0.11 / 0.69 / 0.99 | +0.005 / −0.052 / −0.107 | 0.000 / −0.016 / −0.051 | 6/6 / 5/8 / 3/11 | within noise / down, within noise / **loss** | missed | no |
| **kick gate, the chip's own dumps** (on vs `--no-kick-gate=1`) | +0.017 | −0.002, +0.039 | 0.085 | +0.008 (trance-infected) | 0.000 | 6 / 4 | **up, within noise** | +0.021 by the replay, passes §6's revised bar (the replay now reads "gain", +0.002 to +0.044) | **yes** |
| kick gate, 1× (chip) | +0.012 | −0.006, +0.034 | 0.16 | +0.004 (trance-infected) | 0.000 | 5 / 2 | up, within noise | +0.014 (replay), passes the revised bar | yes |
| **snare memory, nRF events held out** vs the high band | +0.013 | −0.123, +0.167 | 0.44 | −0.038 (techno-deep-ambience) | −0.030 | 6 / 9 | up, within noise (rests on its top track) | 0.277 → 0.329 in-sample, missed (7 down) | verdict no; the gain shrinks |
| snare memory, nRF events in-sample (history) | +0.051 | −0.063, +0.184 | 0.23 | +0.007 | +0.012 | 8 / 7 | up, within noise | as above | — |
| section reset, snare (held-out events with the reset vs the high band as on the chip) | +0.008 | −0.121, +0.159 | 0.46 | −0.043 | −0.041 | 5 / 10 | up, within noise | missed (5–7 down) | no |
| section reset, the kick memory | −0.017 | −0.034, −0.003 | 0.98 | −0.019 | 0.000 | 1 / 5 | **loss** | hurt | no |
| pumping, ducked vs all events (chosen / 1×) | −0.015 / −0.021 | −0.034, +0.001 / −0.050, −0.001 | 0.94 / 0.96 | −0.018 / −0.024 | 0.000 | 3 / 6 | down, within noise / **loss** | missed | no |
| **hi-hat grid H2, T3** (h = 1 / 2 / 4) | +0.006 / +0.006 / +0.014 | −0.006, +0.019 / −0.008, +0.022 / +0.003, +0.029 | 0.17 / 0.22 / 0.023 | +0.002 / +0.001 / +0.009 | 0.000 | 6/3 / 4/4 / 6/2 | within noise / within noise / **gain** | passes at every horizon (§6) | **yes, at h = 1 and 2** |
| hi-hat grid H2, T3s (h = 1 / 4) | −0.006 / −0.011 | −0.032, +0.018 / −0.058, +0.023 | 0.66 / 0.60 | −0.011 / −0.018 | 0.000 | 4 / 4 | down, within noise | +0.004 mixed (h = 1), passes (h = 4) (§6) | **yes** (the staging control also gives −0.003: the +0.004 predates #347) |
| hi-hat grid H1 / both, T3 (h = 1) | +0.001 / +0.007 | −0.008, +0.012 / −0.004, +0.019 | 0.41 / 0.15 | −0.003 / +0.003 | 0.000 | 4/4 / 6/3 | within noise | missed (T3s down) | no |
| phase filter, T3 | −0.000 | −0.018, +0.017 | 0.51 | −0.005 | +0.001 | 9 / 6 | down, within noise | 0.490 → 0.489, missed | no |
| phase filter, T3s (nRF) | −0.068 | −0.129, −0.013 | 0.97 | −0.077 | −0.024 | 6 / 8 | **loss** | −0.069, 8 down | no |
| cycle choice, chosen / bar / table vs 1× | −0.008 / −0.013 / −0.052 | −0.027, +0.011 / −0.043, +0.026 / −0.105, −0.007 | 0.78 / 0.74 / 0.97 | −0.014 / −0.029 / −0.061 | 0.000 / −0.015 / −0.033 | 4/6 / 3/9 / 4/11 | within noise / within noise / **loss** | missed (mean down) | no |

**Held out, the chip's snare score is the stage D number:** event F 0.634 against 0.697 with the committed weights. The reference with the committed weights reproduces the chip's own events on every review (`heldout_check`: 0 differ). The folds' τ is 0.25–0.35.

**The replay against the chip:** the replay reproduces the chip's own 1× predictions in both runs on 8 of 15 reviews, and it misses on afrobeat, amapiano, dnb-energetic, dubstep, trap, reggaeton and techno-minimal-01. **Fixed 2026-12-08 (#386):** a look-ahead in the replay's event feed and unequal window masks in the comparison; it now reproduces the chip on 15 of 15 ("The kick-stream replay and the snare event lag fixed", below). On those 8 its gate gain is +0.035 [+0.006, +0.073]. On the chip's own dumps over all 15 it is +0.017.

**For the owner (listed, not re-decided):**
1. **The kick gate** is up on the chip's own dumps but within noise: +0.017 chosen, an interval reaching −0.002, +0.008 without trance-infected, median 0. Under the revised bar (§6) it still reads as a mean gain with one or two tracks down (trap −0.033, dubstep −0.021). The gate stays on by the owner's decision of 2026-12-07; this changes the evidence, not the decision.
2. **The hi-hat grid's H2** is a resolved T3 gain only at h = 4 (+0.014). At h = 1 and 2 it is within noise, and its T3s is now down at every horizon, within noise.
3. **The snare memory's in-sample gain mostly goes away held out:** +0.051 → +0.013, median −0.030.

**Loose ends found:** the cycle choice's pointer random walk (§10 item 7) explains the bar form's offset flag on the synthetic scenarios.

### The snare review's fixes (2026-12-07, #371, #373): tau by T3s, the L2 grid, the reset by ARL, re-measured

The review of the snare work found the threshold chosen by hit F, a capped L2 grid, a reset threshold set by a heuristic, two lone-clap kits not built, a normaliser that crossed songs, stage D searching its lag, and smaller flaws. The fixes:
- #371: the study side, offline.
- #373: the normaliser across songs, on both chips.

**Runs.** Each was dispatched in the same hour as a staging control, and every run passed its test gate first.
- On the fixed branch (`fix/snare-review-findings` at `285294a`, on staging `914d985`):
  - snare_memory: 47905971776;
  - stage D's refit: 47905966264;
  - techno-minimal-emotion's diagnosis: 47905975883.
- The staging control, snare_memory: 47905980685.

**The verdict (h = 1, chosen; the chip's held-out snare events against the high-band events, shared windows):**

| | mean gain | 95% interval | sign-flip p | without top | median | up / down |
|---|---|---|---|---|---|---|
| **fixed: held-out events, tau by T3s** | **+0.069** (0.280 -> 0.349) | −0.041, +0.205 | 0.18 | +0.016 (techno-deep-ambience) | +0.012 | 9 / 6 |
| fixed: held-out events, the fold's tau by F | +0.061 | −0.063, +0.207 | 0.22 | +0.010 | −0.038 | 7 / 8 |
| staging control: held-out events (the fold's tau, old grid and lags) | +0.061 | −0.066, +0.209 | 0.22 | +0.012 | −0.039 | 7 / 8 |
| in-sample events (history; both runs) | +0.099 / +0.100 | | | | | |

- The reading is **up, within noise** in every row.
- Tracks down beyond their own noise, fixed run: dnb-energetic −0.053, dnb-liquid −0.066, techno-dub-groove −0.281. Under the old 0.02 rule, amapiano, trap and trance-party are down too.
- At h = 2 and h = 4 the means are +0.065 and +0.061; both read within noise.

**1. tau by held-out T3s: the curve is flat, and one tau serves neither group of tracks.**
- **The sweep:** mean chosen T3s on each review's held-out p, per tau.
  - 0.05–0.45: 0.316–0.350, with no trend inside the noise. The best is 0.350 at tau 0.20.
  - Above 0.5 it falls: 0.302 at 0.50, 0.212 at 0.70, 0.054 at 0.95.
- **The choice:** leave one track out, it chose 0.20 for 14 reviews and 0.30 for trap. The folds' F choice was 0.25–0.35.
- **Against the fold's F tau, on the same run:** +0.008 [−0.031, +0.041], median +0.026, 9 up / 3 down. Up within noise.
- **Where it differs:**
  - trance-infected +0.121, dnb-energetic +0.061, reggaeton +0.052, deep-ambience +0.046;
  - techno-minimal-01 −0.146 and goa −0.165.
- **The review's reading doesn't hold as a global rule.** Precision does limit those two tracks: a lower tau adds false positives there (goa P 0.816 → 0.640). On the others, recall limits T3s. Mean event F: 0.629 at tau by T3s, 0.633 at the fold's.
- **A per-track rule on p** (Otsu, prior EM; D.1 allows any) is the open question. A global tau can't trade precision on one track for recall on another.

**2. The L2 grid: it was capped, and isn't now.**
- The folds chose λ 30 on 11 reviews and 100 on 4. None chose 1000, the grid's top.
- **The refit** (run 47905966264, the documented procedure on the known lag, with the leak test in its gate):
  - the nRF52840's folds chose λ 30 on 11 and 100 on 4, the final models λ 30 (was 10);
  - tau 0.3 (nRF, unchanged) and 0.2 (full, unchanged);
  - the feature weights correlate at 0.978 (nRF) and 0.987 (full) with the old ones, their norm 12.5 → 10.0.
- **The trim study's choice is unchanged:** the six magnitudes normalised, both rings at 31 frames, 468 B, held-out F 0.634 (0.637 before). The full variant is 0.608.
- **The kit:**
  - the refit ranks snares and clap+snares above everything else at every level (AUROC 1.000);
  - it scores the lone clap 0.034–0.046 (nRF) and 0.72–0.76 (full config, not on a chip).
- **SnareWeights.h is regenerated from it (#373):** both chips carry the nRF52840 variant, as before. L3 on the 18 corpus tracks is the PR's gate.

**3. The reset's threshold by average run lengths (cusum_arl.py).**
- **At h = 29, on the verdict's stream:**
  - the mean per-review family-wise false-alarm probability is 0.173 (amapiano 0.62, techno-minimal-01 0.42, trance-infected 0.41);
  - the tested slots' measured rates have a median of 0 and a 90th percentile of 0 to 0.17;
  - the rises (slots at or above 1/4 while tested) are left out of the null.
- **The ARL rule gives h = 38** (mean FWER 0.048):
  - ARL0 at the gate's 1/4: 169 → 429 cycles;
  - ARL1 at techno-dub's p 0.46: 19.9 → 27.7 cycles;
  - ARL1 at p 0.5: 16.2 → 21.9 cycles.
- **At h = 38 the reset never helps.**
  - On the verdict's stream it fires 3 times (techno-minimal-01 96.6 s, techno-minimal-emotion 87.6 s, trance-party 38.4 s), and each costs: −0.030, −0.061 and −0.080.
  - Over the 15 reviews: −0.011 [−0.025, +0.000], 0 up / 3 down.
  - On techno-dub-groove it no longer fires (at h = 29 it fired at 68.9 s, 21 s into the backbeat).
  - The kick memory loses with the reset at either h: −0.038 [−0.095, −0.001] at 38, −0.036 [−0.081, −0.005] in the control at 29. That is a loss reading, mostly trance-infected (−0.38) and techno-minimal-01 (7 resets).
- **The per-slot null rate, analytically.** The CUSUM's weights fitted to each slot's own rate (LLR of 1/2 against r; 14:4 at r 0.05, 11:4 at 0.1), with h matched to the fixed design's ARL0 at that rate, shortens the detection at p 0.46:
  - 19.9 → 16.2 cycles at r 0.05;
  - 19.9 → 17.8 at r 0.1;
  - 19.9 → 19.0 at r 0.15;
  - nothing near the gate (21.5 at r 0.2).
  - The false alarms come from slots near the gate, so a per-slot null doesn't change the trade-off. It would also need the memory's estimate as the in-control rate, whose estimation error the ARL doesn't account for. Not built.
- **PPM-Decay** (Harrison, Bianco, Chait & Pearce 2020) is the published forgetting alternative: a buffer, then exponential decay to an asymptote. Its authors find that decay helps prediction "for sequences whose underlying statistics change over time".
  - §4.7's analysis of forgetting stands: a half-life short enough to learn techno-dub's backbeat in time costs the kicks.
  - Not built: nothing measured supports it over the reset.
- **What it decides (proposed):**
  - sized for a 5% false-alarm rate, the new-slot reset is too slow for the case it was designed for, and every alarm it still raises costs T3s;
  - it stays a reference, not ported.
  - techno-dub-groove's zero stays open. It is a detection-precision case: false positives in a snare-free intro.

**techno-minimal-emotion's resets: false alarms.**
- The diagnosis (run 47905975883, in-sample events, h = 29) finds one alarm now, at 99.3 s. The run before the snap fix found two, at 56.7 and 100.3 s.
- The alarm is on slot 0 of 16, the cycle's first bin, on a beat cycle.
- The events in that slot are on 0.500 of the 16 learned cycles before the alarm and 0.312 after. The human snares there: 0.125 before, 0 after.
- 95–105 s holds 24 snare events against 13 human snares, so the rise is false positives on the downbeat, not a new snare slot. That is a false alarm: no section change.

**4. The lone-clap kits (D.8, L2, local run at −50 dB):**
- **Slot kit** (a lone clap on 2 and 4 of every bar, breakbeat kicks):
  - both configurations score the lone clap at a median p of 0.052 and never fire;
  - the memory on the chip's events sees no clap, so a clap backbeat with no kick under it is missed;
  - with the claps as perfect-sound evidence the memory's verdict is 1.000 in pattern after 20 s.
- **Random kit** (2 claps a bar at random 16ths off the kicks):
  - median p 0.064, and 14 of 40 claps fire;
  - every fired clap is out of pattern (0.000);
  - with perfect-sound claps, 0.050 in pattern.
- **So the role verdict separates the two kits when the sound is detected, and the trimmed models don't detect a lone clap.** That is a property of the features (D.10), not a role rule. Reported.

**5. The normaliser across songs (#373):** both chips restart it with S3's new-track reset (snare doc §9 D.12). The reviews are single tracks with kicks throughout, so the measure above doesn't exercise it; the L3 checks every run's signals.

**6. Known lag:**
- Stage D's candidates and the memory study's chip events sit at `harness_lag.CANDIDATE_S`, 16.7 ms on the frame clock. That is the median of the chip's snare-event searches.
- Before, they used a per-track search, and `ONSET_S`, the rows' clock, about 7 ms later.
- The in-sample verdict moved by 0.001: placement was never the issue.
- Still on `ONSET_S` for frame-clock snare events: the subframe, phase-filter and tatum studies. **Moved to `CANDIDATE_S` (2026-12-08, #386):** §9, "The kick-stream replay and the snare event lag fixed".

**7.** The decision frame is recorded (`dframe`; L3 checks it). The weak tests now run the study's loop with mutants. The exp2Fast comment gives the measured error.

### The kick-stream replay and the snare event lag fixed (2026-12-08, #386)

Two measurement bugs under this week's verdicts (§10 item 7). No firmware change.

**1. The kick_evidence replay missed the chip's own 1× on 7 of 15 reviews** ("The week's verdicts", above). The label-free kick-stream choice (candidates 1 and 2, the slot weights, the P weight, the logistic) is judged on that replay. There were two causes, and neither was a chip bug: the L3 cycle-choice replay (`cycle_choice_xref.replay`) is exact on every review's run.
- **Look-ahead:** every replay was fed the run's whole kick-event list. When a phase correction cuts a cycle short, its report comes before start + period − half a bin. The replay then learned the events after the report, which the chip doesn't have yet (it scores them in the next cycle). Such cycles: 0 to 28 per review (amapiano 28, afrobeat 28, techno-dub 15).
  - **The fix:** `kick_evidence_study.ChipView` gives each replay the events up to the call's frame, as the L3 replay does. onFrame runs before the cycle report within a frame, so the call's own frame is in.
  - The offline streams (confirmed, the candidates' flags and weights) also read each kick-evidence decision only once it is made: the call plus its 4-frame latency, as `snare_memory_study.provider_of` does for snare events. Until now they read the decisions as at the end of the run.
- **Unequal window masks (amapiano 103 s, reggaeton 42 s):** `reproduces()` compared stream_t3's table, which scores a window only where the 1×, the bar oracle and the chosen form are all finite, with the chip's table (1× and chosen). In a window where the bar predicts nothing and no kick falls, one side was nan and the other 0, with every prediction identical.
  - **The fix:** parity gives both sides the chip's predictors (`PARITY_PREDICTORS`) and also requires every wrap to be equal (the same cycle calls, bins and 1× prediction).
- **Now:** the replay reproduces the chip in both runs (gated and `--no-kick-gate=1`) on **15 of 15** reviews, and on every synthetic scenario. The whole-list feed, the mutant, reproduces it on 6 reviews, and on neither A12h nor A12p.
- **Tests:** an L3 harness test (A12h, A12p: causal passes, whole list fails); known answers and mutants for `ChipView` (whole list, decisions at the run's end, the call's own frame left out); and a check that both sides of the parity use the same predictors. The study prints `PARITY` per review.

**2. Snare events on the frame clock's lag.** The subframe, phase_filter and tatum studies placed the chip's frame-clock snare events at `ONSET_S` (the rows' clock, about 7 ms later). They now use `CANDIDATE_S`, as snare_memory and stage D do. `test_harness_lag.py` checks every snare-event `known()` call; ONSET_S put back in any one of the three fails.

**Runs** (each pair dispatched in the same hour; the branch at `80b1505` on staging `e448d5f`; every run passed its test gate first):

| study | fixed | staging control |
|---|---|---|
| `kick_evidence` | 47992300225 | 47992304154 |
| `tatum` | 47992307795 | 47992311479 |
| `phase_filter` | 47992314611 | 47992317824 |
| `subframe` | 47992321202 | 47992324330 |

**What moved, h = 1, against stream 1 on the common windows** (staging → fixed: mean, paired 95% interval, sign-flip p, without top, median, up / down):

| feature | staging control | fixed | reading |
|---|---|---|---|
| **candidate 2 gated, chosen** | +0.024 [+0.004, +0.048], p 0.027, +0.017, 0.000, 6 / 3 | +0.020 [−0.001, +0.044], p 0.065, +0.012, 0.000, 6 / 3 | **gain → up, within noise** |
| candidate 2 gated, 1× | +0.014 [−0.003, +0.035], p 0.090, +0.007, 0.000, 5 / 3 | +0.013 [−0.004, +0.033], p 0.121, +0.005, 0.000, 6 / 2 | up, within noise |
| candidate 1, chosen | +0.015 [−0.035, +0.076], p 0.31, −0.006, −0.003, 5 / 8 | +0.009 [−0.034, +0.058], p 0.35, −0.005, 0.000, 6 / 6 | up, within noise |
| candidate 1, 1× | +0.016 [−0.035, +0.077], p 0.31, −0.006, 0.000, 3 / 4 | +0.008 [−0.038, +0.056], p 0.38, −0.007, 0.000, 3 / 4 | the same |
| candidate 2 slot, chosen | +0.015 [−0.001, +0.034], p 0.063, +0.008, 0.000, 7 / 6 | +0.012 [−0.003, +0.031], p 0.11, +0.005, +0.001, 8 / 5 | up, within noise |
| candidate 2 slot, 1× | +0.009 [−0.008, +0.027], p 0.18, +0.004, 0.000, 4 / 7 | +0.007 [−0.010, +0.025], p 0.23, +0.002, 0.000, 5 / 6 | up, within noise |
| P weight, chosen | −0.015 [−0.086, +0.064], p 0.64, −0.043, −0.017, 6 / 9 | −0.012 [−0.083, +0.066], p 0.61, −0.040, −0.016, 6 / 9 | down, within noise |
| logistic, chosen / 1× | −0.063 / −0.120 | −0.063 / −0.120 | loss, unchanged |
| kick evidence, confirmed vs all, chosen | +0.006 [−0.078, +0.097], p 0.45, −0.021, 0.000, 7 / 7 | +0.005 [−0.077, +0.095], p 0.46, −0.020, +0.002, 8 / 7 | up, within noise |
| kick gate by the replay, chosen (all 15) | +0.038 [−0.005, +0.100], p 0.091 (where it reproduced, 7 tracks: +0.082) | +0.033 [−0.010, +0.096], p 0.15, +0.006, +0.001, 8 / 4 | equals the chip's dumps |

- **Candidate 2 gated, chosen, per track:** dnb-energetic +0.034 → −0.014 and techno-minimal-01 +0.061 → +0.046. Candidate 1's techno-minimal-01 falls from +0.316 to +0.216.
- **The kick gate on the chip's dumps is the same in both runs** (+0.033 chosen, +0.012 1×): it never read the replay. These are staging's numbers today, above the +0.017 of "The week's verdicts", which was measured before #371, #373 and #382.
- **The snare event lag moved little,** at most 0.002 on any verdict mean:
  - the hi-hat grid's T3s (staging → fixed): H1 h = 4 +0.001 → −0.000 (up → down, within noise); H2 h = 4 +0.014 [+0.002, +0.033] → +0.013 [+0.002, +0.029] (gain, both); both h = 4 +0.016 → +0.014 (gain, both); H2 h = 1 and the other rows within 0.001, readings unchanged;
  - the phase filter's T3s: h = 1 +0.007 → +0.006, h = 2 +0.010 → +0.012, h = 4 −0.001 → +0.000 (down → up, within noise);
  - subframe: the nRF snare stream's means move by at most 0.004 at any shift (chosen 0.330–0.392 → 0.329–0.393), and its spreads are the same to three decimals. T3, the kick streams and the gate gain are byte-identical.
- **What it changes for the owner (listed, not re-decided):** candidate 2's gated variant, the choice the owner built into S3 as the kick gate (§4.25), no longer reads as a resolved gain on the replay. +0.020 chosen, with an interval reaching −0.001, is up within noise. The gate's own verdict comes from the chip's dumps and doesn't move. No other reading changes. `subframe_noise.json` (the per-track noise) is left as committed: the nRF snare spreads didn't move.

### The memories after a break: the return split traced (2026-12-08, #399)

The cycle_choice study's paired comparison with the fold (tracker-study 48072710307, staging `4239cf8`) put the memories' deficit in the windows after a gap of 4 or more bars in the human kicks (`T3_return`, 9 returns on 6 tracks; chosen −0.186 [−0.322, −0.067] at h = 1), while the steady state was a tie (chosen +0.001). Every return was traced per cycle (scratch runs 48081827691, 48087233616: the cycle, the lock, the replay's verdicts, S3's counts, each predictor's bins, the chip's events and the human kicks).

- **The scoring is not the cause.** Every predictor is scored on the same cycles and segments against the same hits. The fold is restricted to the memories' compared cycles, and abstention scores as misses for all of them. The fold never abstains, because it is min-max normalised. The samples are small: 1–3 returns per track, 6–25 kicks each.
- **One bug, fixed:** S3's "same lock" was a value, and S1's lock drifts with no switch. On reggaeton's second break that drift reset the counts (§4.7, the same lock is S1's). It was the only S3 reset with no S1 switch on the 15 reviews.
- **The rest is design working on the chip's kick input:**
  - **trance-party** (1× 0 vs fold 0.48): 12 kick events in a 7 s break with no human kicks kept the freeze from engaging. Their surprise fired S3's novelty three times, taking the counts from 107 to about 1.5 per bin. At the return the 1×'s best bin sat at p 0.39–0.44, around the 0.4 reading, so it predicted nothing for about 6 s.
  - **reggaeton's first return** (chosen 0.14 vs 1× 0.62): the chosen 16-beat candidate learned the break's 16 events, and its pointer stepped through ×4 cycles 1.9% short of 4 beats (80 frames against 81.5). How much each contributed is not separated.
  - **amapiano's third return:** a real S1 switch in the break reset S3. S3 then learned 43 false events over 34 s, and two more switches came after the return.
  - **dnb-energetic and dubstep:** the memories predict nothing in the steady state either (a wrong 1.75-beat lock; a period 4% slow with p max 0.20). Their returns are not special.
  - **techno-machine:** the break is at the track's start, before the memory had formed.
- So the loss after breaks is mostly a kick-precision problem: false events in breaks defeat the freeze and fire novelty. That is the planned next priority, not a reason to redesign the memories.

**Before → after the fix** (cycle_choice, staging control 48072710307 → branch 48098691119; VS FOLD at h = 1 / 2 / 4, mean). Only reggaeton-fuego-lento changed (1× T3 0.269 → 0.323):

| split | 1× | chosen | table |
|---|---|---|---|
| overall | −0.021 / −0.021 / −0.018 → −0.018 / −0.018 / −0.016 | −0.008 / −0.015 / −0.010 → −0.004 / −0.013 / −0.009 | −0.029 / −0.026 / −0.019 → −0.030 / −0.027 / −0.021 |
| steady | −0.014 / −0.010 / −0.007 → −0.011 / −0.008 / −0.007 | +0.001 / −0.002 / +0.001 → +0.004 / −0.001 / +0.001 | −0.022 / −0.016 / −0.013 → −0.023 / −0.018 / −0.014 |
| return | −0.143 / −0.165 / −0.129 → −0.139 / −0.167 / −0.137 | −0.186 / −0.212 / −0.170 → −0.168 / −0.204 / −0.163 | −0.132 / −0.179 / −0.151 → −0.132 / −0.177 / −0.164 |

Readings are unchanged except the 1× at h = 1 on the return split, which goes from loss to down within noise ([−0.300, +0.001]). Every other overall and steady row is within noise, and every other return row is still a loss.

### The memories against the fold: verdict after the fixes (2026-12-08)

**The rule (owner, 2026-12-08):** each reported-only memory structure (S3's 1×, §4.7; the pattern-sequence table, §4.18; the cycle choice, §4.24; all learning the gated kick events, §4.25) is compared paired against the chip's PLP fold, the pattern predictor it already has, on the 15 complete reviews. Bugs are fixed first, and every loss is investigated before a structure is designated.

**Fixed before the verdict:** #380 (the listener task's stack), #384, #386, #389, #390, #391, #392, #393, #394, #385, #399.

**The final numbers** (tracker-study 48111368889, `cycle_choice`, staging `44a9278`; memory − fold, mean T3 at h = 1 / 2 / 4; "return" is the windows after a gap of 4 or more bars in the human kicks, 9 returns on 6 tracks, as in #399's entry above):

| split | 1× | chosen | table (on the chosen cycle) |
|---|---|---|---|
| overall | −0.018 / −0.018 / −0.016 | −0.004 / −0.013 / −0.009 | −0.030 / −0.027 / −0.021 |
| steady | −0.011 / −0.008 / −0.007 | +0.004 / −0.001 / +0.001 | −0.023 / −0.018 / −0.014 |
| return | −0.139 / −0.167 / −0.137 | −0.168 / −0.204 / −0.163 | −0.132 / −0.177 / −0.164 |

- Overall and steady: every row is within noise.
- Return: every row is a loss except the 1× at h = 1, down within noise (interval to +0.001).

**The input, not the structure** (study `memory_loss`, #395; tracker-study 48015093113, branch `meas/memory-loss-diagnosis` on staging `d12a4e0`; T3 at h = 1). The same memories run at the chip's own cycles and lock, fed each input in turn, against the chip's fold:

| input | chosen − fold | table − fold |
|---|---|---|
| the human kicks | +0.076 [+0.009, +0.146] (gain) | +0.086 [+0.019, +0.155] (gain) |
| the chip's correct kick events only | +0.060 [−0.005, +0.129] | +0.060 [+0.001, +0.123] |
| the chip's events through the kick gate (the chip) | +0.002 [−0.051, +0.059] | −0.053 [−0.101, −0.003] |

- With the human kicks, the memories only match the fold's own rule run on the same human kicks: chosen +0.009 [−0.033, +0.051], table +0.018 [−0.018, +0.055], within noise. That fold is itself +0.067 [+0.003, +0.139] over the chip's.
- So the gain over the chip's fold is the input, not the structure. Given the same input, the memories add nothing measurable over a fold.

**The designation:**
- No structure beats the fold on the chip's kick events, and none is a structural loss: the steady state is a tie.
- Each is limited by kick-event precision (#399's trace, above):
  - false kick events in breaks defeat the 2–30 s freeze and fire S3's novelty, or are learned (trance-party; reggaeton's first return; amapiano's third);
  - wrong locks or periods: dnb-energetic-breakbeat (a 1.75-beat lock) and dubstep-edm-halftime (a period 4% slow).
- Open: how reggaeton's first-return loss splits between the learned false events and the pointer's 1.9% period error.
- They stay reported only (nothing on the chip consumes them) and are re-judged after the kick-event precision work. If they still don't beat the fold then, they are dropped, the pattern-sequence table first: it is the weakest, and dropping it frees RAM (`rsBytes` 4088 of R6's 4096).

**Cost:** the hardware test's `rhythm_signals_cost` sits at about 200 µs per call on testbox_esp32 (198–202 µs on #385 and #399, a warning past 200 on half of those runs). On the nRF52840 it spikes: 264 µs on #399, 347 µs on #385.

**The fitted bar clock (draft #375, §4.24) is closed, not merged.** On this run the fixed bar (the oracle) against the fold is −0.007 / −0.013 / −0.011, within noise, so a better bar placement isn't pursued. The carried-remainder pointer (#391) stays.

**The input study re-run on the same staging** (`memory_loss`, tracker-study 48119568632, staging `44a9278`; T3 at h = 1, against `sfold`, the fold's own rule on the same events):

| input | chosen − sfold | table − sfold |
|---|---|---|
| the human kicks | −0.005 [−0.047, +0.036] | +0.017 [−0.018, +0.053] |
| the chip's kick events, no gate | −0.021 [−0.071, +0.031] | −0.046 [−0.088, −0.001] (loss) |
| the chip's events through the kick gate (the chip) | +0.009 [−0.044, +0.065] | −0.018 [−0.069, +0.036] |

- Neither memory beats the fold's rule on any input; the table loses to it on the ungated events.
- The gain over the chip's fold is the input: the fold's rule on the chip's true-positive kick events is +0.059 [+0.003, +0.126] over the chip's fold.

**Removed (owner, 2026-12-08):** the pattern-sequence table (§4.18) and the cycle choice (§4.24), with their stream fields, harness outputs, references, tests and studies. S3, the kick evidence and its gate, the fold and the snare score are unchanged. The fold comparison stays as study `memory_fold` (S3's 1× against the fold) and `memory_loss` (1×, `sfold`, the fold).
- **Result (#402):** `rsBytes` 4088 → 2340 B (−1748), the stage profiler 509 → 413 B; flash −14.9 KB (nRF52840) and −6.5 KB (ESP32-S3). The two stages' share of `rhythm_signals_cost` was about 7 µs per frame (4 + 3 on testbox_esp32, 42d3960's hardware run). The totals move within run-to-run noise: testbox_esp32 198 → 195 µs; testbox_grid's own time 145 µs (132–156 before). The listener's worst-case stack is 2836 → 2716 B of 4096, and `scoreCycle` is no longer on its deepest path.

### The pattern lock on the 18 reviews (provisional: before the owner's minor flags) (2026-12-09)

The first run of §4.26's rows ("First use"). **This entry reports numbers only, with no verdicts or proposals.** The owner hasn't flagged any minor hits yet (0 flags on the 18 reviews), so every labelled hit counts as truth here. The deciding run is the one after the flags are pinned. No section is marked either (0 of 18), so the label breaks stand in as boundaries: 9 breaks on 6 tracks.

- **Parity first** (R9; the gate passed first: 1973 passed, 1 xfailed). Cycles were taken in report order (§4.26, "Cycles in report order"). The mirror equals the reference on all 18 reviews, 252 comparisons (14 per track):
  - tracker-study 48473806460, staging `962068c`;
  - and on the fix's branch before it merged: tracker-study 48467254050.

  The chip reports no cycle out of order on any of them (`CYCLE ORDER` 0 / 0) since #431.
- **Measurement:** tracker-study 48470392011, `pattern_lock`, artifact `study`. It ran on #431's head `dc0eb33` after it was updated with staging. Its tree is identical to staging `962068c`, the commit #431 merged as.
  - Truth: blinky-corpus main `91fcacb`, 18 complete reviews.
  - The study's test gate passed first.
- **Reading the numbers:** a delta is a predictor's PL at the chip's cycles minus the chip's fold's, on the windows both score. PL is F − F0 under rot-16ths, with F summed over a track's windows.
  - **PL_f** counts drumless predictions as false; **PL_u** leaves them unscored.
  - Means are over tracks, with a 95% bootstrap interval. p is the two-sided sign-flip p.
  - Holm runs over the 4 candidates per reading. That is the pre-registered deciding family.
  - The BH q beside it is exploratory only.
- **The grids:** two tracks' grids fit POOR (share of the hits within 12 ms of the 16ths under 0.9): garage-uk-2step 0.859 and reggaeton-fuego-lento 0.858. They are scored, and flagged.

**Deciding rows: PL at h = 1, minus the fold's**

| candidate | PL_f mean [95%] | p | Holm | BH (expl.) | PL_u mean [95%] | p | Holm | BH (expl.) | PL_f, PL_u same sign |
|---|---|---|---|---|---|---|---|---|---|
| S3's 1× | +0.021 [−0.014, +0.059] | 0.292 | 0.741 | 0.389 | +0.012 [−0.019, +0.045] | 0.493 | 0.985 | 0.657 | 17 of 18 |
| sfold, kick events | +0.056 [+0.022, +0.095] | 0.0038 | 0.015 | 0.015 | +0.046 [+0.014, +0.085] | 0.0109 | 0.044 | 0.044 | 18 of 18 |
| sfold, all onsets | −0.058 [−0.149, +0.029] | 0.247 | 0.741 | 0.389 | −0.066 [−0.157, +0.021] | 0.186 | 0.559 | 0.373 | 18 of 18 |
| sfold, snare D | +0.018 [−0.055, +0.092] | 0.630 | 0.741 | 0.630 | +0.006 [−0.069, +0.081] | 0.868 | 0.985 | 0.868 | 18 of 18 |

PL_f and PL_u agree in sign on every track and candidate but one: S3's 1× on trance-goa-mantra (+0.002 / −0.004). Means over the 11 reviews that aren't four-on-the-floor, PL_f / PL_u:
- 1×: +0.023 / +0.012;
- sfold on kicks: +0.050 / +0.038;
- sfold on onsets: +0.040 / +0.031;
- sfold on snare D: +0.039 / +0.026.

**Per track: PL_f / PL_u at h = 1, minus the fold's** (the fold's own PL_f at h = 1 beside it; 4/4 marks a four-on-the-floor review)

| track | fold PL_f | 1× | sfold, kicks | sfold, onsets | sfold, snare D |
|---|---|---|---|---|---|
| afrobeat-feelgood-groove (4/4) | +0.088 | +0.051 / +0.050 | +0.023 / +0.023 | −0.008 / −0.008 | −0.006 / −0.006 |
| amapiano-vibez | +0.131 | +0.043 / +0.042 | +0.042 / +0.041 | −0.001 / −0.002 | +0.040 / +0.039 |
| breakbeat-background | +0.074 | +0.061 / +0.060 | +0.029 / +0.027 | +0.122 / +0.124 | +0.157 / +0.155 |
| breakbeat-drive | +0.109 | −0.065 / −0.065 | +0.058 / +0.058 | +0.108 / +0.108 | +0.103 / +0.103 |
| dnb-energetic-breakbeat | +0.045 | −0.050 / −0.056 | −0.007 / −0.013 | +0.065 / +0.062 | +0.033 / +0.029 |
| dnb-liquid-jungle | +0.151 | +0.204 / +0.171 | +0.116 / +0.084 | +0.352 / +0.335 | +0.345 / +0.319 |
| dubstep-edm-halftime | +0.024 | −0.046 / −0.055 | +0.019 / +0.010 | +0.062 / +0.054 | −0.010 / −0.019 |
| edm-trap-electro | +0.086 | −0.031 / −0.031 | +0.067 / +0.067 | −0.047 / −0.047 | −0.069 / −0.069 |
| garage-uk-2step | +0.063 | −0.055 / −0.056 | +0.037 / +0.036 | +0.053 / +0.053 | +0.052 / +0.052 |
| reggaeton-fuego-lento | +0.173 | +0.156 / +0.106 | +0.199 / +0.141 | −0.066 / −0.117 | −0.044 / −0.127 |
| techno-deep-ambience (4/4) | +0.633 | +0.026 / +0.014 | −0.027 / −0.045 | −0.125 / −0.147 | −0.249 / −0.283 |
| techno-dub-groove | +0.302 | −0.075 / −0.081 | −0.064 / −0.068 | −0.279 / −0.286 | −0.279 / −0.285 |
| techno-machine-drum | +0.163 | +0.113 / +0.099 | +0.056 / +0.037 | +0.067 / +0.061 | +0.100 / +0.085 |
| techno-minimal-01 (4/4) | +0.237 | +0.021 / +0.021 | +0.112 / +0.112 | −0.171 / −0.171 | −0.004 / −0.004 |
| techno-minimal-emotion (4/4) | +0.345 | −0.082 / −0.082 | +0.009 / +0.009 | −0.165 / −0.165 | +0.156 / +0.156 |
| trance-goa-mantra (4/4) | +0.712 | +0.002 / −0.004 | −0.002 / −0.005 | −0.566 / −0.577 | −0.088 / −0.094 |
| trance-infected-vibes (4/4) | +0.288 | +0.080 / +0.068 | +0.294 / +0.292 | −0.227 / −0.242 | +0.258 / +0.254 |
| trance-party (4/4) | +0.634 | +0.025 / +0.014 | +0.040 / +0.031 | −0.218 / −0.226 | −0.163 / −0.186 |

**Secondary rows** (pre-registered; mean delta against the fold, BH q over all of them; never gain or loss). The oracle, the fold's rule on the human anchors, is the input ceiling and isn't a candidate. τ and H_E are per boundary, n 9.

| row | 1× | sfold, kicks | sfold, onsets | sfold, snare D | oracle |
|---|---|---|---|---|---|
| PL_f h = 2 | +0.021 (q 0.355) | +0.061 (q 0.003) | −0.060 (q 0.380) | +0.029 (q 0.570) | +0.132 (q 0.005) |
| PL_u h = 2 | +0.013 (q 0.513) | +0.054 (q 0.006) | −0.066 (q 0.355) | +0.018 (q 0.697) | +0.125 (q 0.007) |
| PL_f h = 4 | +0.017 (q 0.454) | +0.052 (q 0.015) | −0.070 (q 0.310) | +0.021 (q 0.669) | +0.120 (q 0.014) |
| PL_u h = 4 | +0.010 (q 0.601) | +0.046 (q 0.020) | −0.075 (q 0.289) | +0.013 (q 0.770) | +0.115 (q 0.015) |
| entry-weighted wE, f | +0.020 (q 0.454) | +0.055 (q 0.015) | −0.058 (q 0.409) | +0.018 (q 0.697) | +0.139 (q 0.003) |
| entry-weighted wE, u | +0.011 (q 0.624) | +0.046 (q 0.034) | −0.066 (q 0.355) | +0.006 (q 0.890) | +0.130 (q 0.003) |
| entry-weighted w8, f | +0.019 (q 0.464) | +0.055 (q 0.015) | −0.057 (q 0.409) | +0.018 (q 0.697) | +0.138 (q 0.003) |
| entry-weighted w8, u | +0.011 (q 0.643) | +0.046 (q 0.035) | −0.065 (q 0.355) | +0.006 (q 0.890) | +0.130 (q 0.003) |
| T3 | −0.064 (q 0.098) | −0.002 (q 0.923) | −0.094 (q 0.007) | −0.163 (q 0.003) | +0.045 (q 0.355) |
| T3s | −0.053 (q 0.034) | +0.007 (q 0.736) | +0.040 (q 0.454) | +0.109 (q 0.034) | +0.111 (q 0.003) |
| lock share | +0.029 (q 0.513) | +0.040 (q 0.355) | −0.062 (q 0.570) | −0.034 (q 0.669) | +0.173 (q 0.015) |
| τ (s) | +6.15 (q 0.338) | +2.73 (q 0.513) | +1.75 (q 0.620) | +4.29 (q 0.454) | +3.48 (q 0.570) |
| H_E | −0.444 (q 0.289) | −0.333 (q 0.409) | −0.222 (q 0.697) | −0.444 (q 0.289) | −0.444 (q 0.289) |

The oracle's PL at h = 1 against the fold: PL_f +0.139, PL_u +0.131 (q 0.003 each).

**Diagnostics** (never deciding):
- **Each predictor's own micro PL_f, mean over tracks, by null:**

  | predictor | rot-16ths | rot-bins | continuous | margin |
  |---|---|---|---|---|
  | fold | +0.236 | +0.252 | +0.258 | +0.021 |
  | 1× | +0.257 | +0.274 | +0.270 | +0.013 |
  | sfold, kicks | +0.292 | +0.307 | +0.314 | +0.022 |
  | sfold, onsets | +0.178 | +0.204 | +0.208 | +0.029 |
  | sfold, snare D | +0.255 | +0.269 | +0.271 | +0.016 |
  | oracle | +0.376 | +0.387 | +0.395 | +0.019 |

  rot-16ths decides. rot-bins rotates by the predictor's own bins, continuous by any phase. The margin is continuous minus rot-16ths: the credit for grid and timing alignment.
- **Against the fold under the diagnostic nulls** (mean delta, rot-bins f / continuous f / steady f):
  - 1×: +0.022 / +0.012 / +0.024;
  - sfold on kicks: +0.055 / +0.057 / +0.056;
  - sfold on onsets: −0.048 / −0.050 / −0.056;
  - sfold on snare D: +0.017 / +0.013 / +0.020;
  - the oracle: +0.135 / +0.137 / +0.142.
- **Re-lock at the 9 label breaks** (mean τ in seconds; the fold's 11.51 s and H_E 0.56):

  | predictor | τ (s) | locked share | H_E |
  |---|---|---|---|
  | 1× | 17.66 | 0.67 | 0.11 |
  | sfold, kicks | 14.25 | 0.78 | 0.22 |
  | sfold, onsets | 13.27 | 0.78 | 0.33 |
  | sfold, snare D | 15.80 | 0.67 | 0.11 |
  | oracle | 14.99 | 0.78 | 0.11 |
- **Matched share of the anchors** (kick only / snare only / both, mean over tracks):

  | predictor | kick only | snare only | both |
  |---|---|---|---|
  | fold | 0.682 | 0.362 | 0.612 |
  | 1× | 0.515 | 0.150 | 0.524 |
  | sfold, kicks | 0.548 | 0.237 | 0.538 |
  | sfold, onsets | 0.648 | 0.550 | 0.700 |
  | sfold, snare D | 0.315 | 0.427 | 0.543 |
  | oracle | 0.636 | 0.483 | 0.677 |
- **PL above the fold's and T3 below it** (h = 1):
  - 1×: afrobeat, amapiano, techno-minimal-01, trance-goa-mantra, trance-party;
  - sfold on kicks: dubstep, edm-trap, garage, techno-minimal-emotion;
  - sfold on onsets: breakbeat-background, dnb-energetic, dnb-liquid, dubstep;
  - sfold on snare D: breakbeat-drive, dnb-energetic, dnb-liquid, garage, techno-minimal-emotion.
- **Predictions on minor hits:** none, as there are no minor hits yet.
- **Wrap remainder** |P − nq| of the chip's cycles: the median is 0.0–1.7 ms on 14 tracks and 4.2–14.1 ms on breakbeat-drive, dnb-energetic, dubstep and garage; the max is 11.6–66.3 ms.
- **The full per-track tables** (each predictor's PL beside the fold's, steady-state PL per track, τ by K, every row's per-track deltas) are in the run's artifact.

### The trust maps refit on the 18 reviews, judged by the pattern lock (2026-12-09)

§4.11's refit (pre-registered there, "The refit on the 18 reviews, judged by PL") on the 18 complete reviews. It is a candidate only: nothing on the chip changed.
- **Screening only (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that."):** every number here comes from the host harness. Before any refit is proposed, it needs confirmation on the box's real chips, with Q and its inputs streamed (`tq`, `fpk`, `rp`) beside the period and phase (`per`, `ph`) the windows are scored on.
- **Run:** tracker-study 48484645633, `trust`, branch `trust-refit-pl` at `e71c2ec` (staging `e98f0b8` plus the study; tag `measured-trust-refit-2026-12-09`; merged in #438 as `d019dd4`). Truth: blinky-corpus main `91fcacb`. The study's test gate passed first. An earlier run (48481923230) failed at the gate, on an existing test whose stand-in for `add_q` lacked the new target argument; the fix was in the test only.
- **What is compared:** within each track, how well a Q orders the windows by whether the fold kept its lock (PL_w > 0, at h = 1), as AUROC:
  - **Q_compiled:** the maps the chip compiles, read from `RhythmSignals.h`;
  - **refit_T3:** the 12-03 method refit leave-one-track-out with the PAV fix (#422), label T3 ≥ 0.5;
  - **refit_PL:** the same method, label PL_f,w > 0.
- **Readings:** PL_u scores 14 tracks; the other 4 lose no window under it.

**Primary rows: per-track AUROC, refit minus compiled; Holm over the 2 refits per reading**

| refit | PL_f mean [95%] | p | Holm | PL_u mean [95%] | p | Holm | reading |
|---|---|---|---|---|---|---|---|
| refit_T3 | −0.015 [−0.032, +0.001] | 0.109 | 0.218 | −0.010 [−0.022, +0.003] | 0.162 | 0.324 | within noise (down, down) |
| refit_PL | +0.009 [−0.021, +0.048] | 0.720 | 0.720 | +0.015 [−0.012, +0.046] | 0.377 | 0.377 | within noise (up, up) |

**Per track** (within-track AUROC, PL_f / PL_u; "lost" is the share of windows where the fold lost its lock):

| track | Q_compiled | refit_T3 | refit_PL | lost |
|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.747 / 0.756 | 0.708 / 0.726 | 0.758 / 0.770 | 0.229 |
| amapiano-vibez | 0.477 / 0.473 | 0.486 / 0.481 | 0.480 / 0.478 | 0.192 |
| breakbeat-background | 0.558 / 0.505 | 0.586 / 0.531 | 0.517 / 0.452 | 0.270 |
| breakbeat-drive | 0.571 / 0.565 | 0.605 / 0.593 | 0.609 / 0.599 | 0.146 |
| dnb-energetic-breakbeat | 0.611 / 0.600 | 0.589 / 0.581 | 0.571 / 0.614 | 0.333 |
| dnb-liquid-jungle | 0.805 / 0.814 | 0.862 / 0.829 | 0.878 / 0.865 | 0.230 |
| dubstep-edm-halftime | 0.518 / 0.518 | 0.500 / 0.500 | 0.794 / 0.684 | 0.476 |
| edm-trap-electro | 0.662 / 0.662 | 0.610 / 0.610 | 0.674 / 0.674 | 0.196 |
| garage-uk-2step | 0.670 / 0.666 | 0.657 / 0.652 | 0.698 / 0.698 | 0.253 |
| reggaeton-fuego-lento | 0.906 / 0.920 | 0.865 / 0.902 | 0.842 / 0.875 | 0.375 |
| techno-deep-ambience | 0.962 / − | 0.957 / − | 0.968 / − | 0.101 |
| techno-dub-groove | 0.497 / − | 0.509 / − | 0.509 / − | 0.045 |
| techno-machine-drum | 0.652 / 0.742 | 0.588 / 0.694 | 0.565 / 0.672 | 0.280 |
| techno-minimal-01 | 0.966 / 0.966 | 0.961 / 0.961 | 0.977 / 0.977 | 0.064 |
| techno-minimal-emotion | 0.396 / 0.396 | 0.400 / 0.400 | 0.446 / 0.446 | 0.084 |
| trance-goa-mantra | 0.716 / − | 0.659 / − | 0.680 / − | 0.033 |
| trance-infected-vibes | 0.881 / − | 0.786 / − | 0.815 / − | 0.064 |
| trance-party | 0.830 / 0.971 | 0.825 / 0.957 | 0.815 / 0.960 | 0.084 |

- **Where each helps (owner, 2026-12-09):**
  - refit_PL raises PL_f AUROC on 11 of 18 tracks. Its large gain is dubstep-edm-halftime, 0.518 → 0.794: the track where the fold loses its lock most (48% of windows) and the compiled Q is at chance. It also gains on dnb-liquid-jungle (+0.07) and techno-minimal-emotion (+0.05).
  - Its losses are on techno-machine-drum, trance-infected-vibes, reggaeton-fuego-lento, breakbeat-background, dnb-energetic-breakbeat and trance-goa-mantra (−0.036 to −0.087).
  - Without dubstep its mean is −0.006: the row's direction rests on that one track.
  - refit_T3 gains on 6 tracks (dnb-liquid-jungle +0.057, breakbeat-drive +0.034) and loses on 12.
- **Secondary (pooled over tracks, never deciding):**
  - **Pooled AUROC for the lock kept, PL_f:** compiled 0.714, refit_T3 0.692, refit_PL 0.684.
  - **The components:** peak_wrap 0.709 and rep 0.654 (compiled); peak_wrap_pl 0.702 and rep_pl 0.645. `rhythmStrength` scores 0.697 (10 tracks up, 8 down).
  - **The low-quartile failure ratio:** compiled 2.85, refit_T3 3.43, refit_PL 2.73.
  - **Against T3,** the 12-03 label: compiled 0.827, refit_T3 0.796, refit_PL 0.786. The compiled maps are partly in-sample here (fitted on 11 of these 18 tracks), as §4.11 noted beforehand.
- **What the trust feeds** (the beat gate, 4a: parked, `beatgatetrust` off). At each generator's open share under `rhythmStrength`, the share of open windows whose fold had lost its lock:

  | generator | open share | rhythmStrength | Q_compiled | refit_T3 | refit_PL |
  |---|---|---|---|---|---|
  | Water | 0.679 | 0.157 | 0.124 | 0.115 | 0.121 |
  | Fire | 0.371 | 0.099 | 0.097 | 0.121 | 0.125 |

  The compiled Q is as good as or better than either refit at Fire's threshold. refit_T3 is slightly better at Water's.
- **Decision (mine, within the task's rule):** keep the compiled maps; nothing on the chip changes. A refit of fitted constants changes `tq`, `beatTrust` and the gate when `beatgatetrust` is on, so it is a behaviour change, not a correctness fix, and neither refit cleared its row. The refit_PL maps (printed in the run's report and kept in `study.json`) stay as a candidate for 4a or 4d. dubstep's case says Q needs an input that sees a stably wrong period, not new knots.

### Item 8: the period judged by the pattern lock (2026-12-09)

§4.5's what-if ("The period by PL", pre-registered there): the tracker's period candidates are kept in the family of S1's lock (S1), at S1's own multiple (S1_exact), or in the family of S2's kick+snare vote (vote). The fold and its cycles follow that period, and each run's fold at its own cycles is scored against today's fold at today's cycles. Harness only: nothing on the chip changed.
- **Screening only (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that."):** every number here comes from the host harness. A 4c proposal would need confirmation on the box's real chips, with S1's lock (`lp`, `lsup`) streamed beside the period and phase in force (`per`, `ph`). That needs the switch built in the firmware (reported only), so the chip folds on the lock.
- **Run:** tracker-study 48482854818, `period_lock`, branch `period-by-pl` at `aa14ff0` (staging `e98f0b8` plus the what-if; tag `measured-item8-period-2026-12-09`). Truth: blinky-corpus main `91fcacb`, 18 complete reviews.
  - Reproduced after rebasing onto staging `34efcdc` (#436's `predictors` argument): tracker-study 48492463648 at `747d1d8`, with the primary, stability and re-lock sections identical.
  - The study's test gate passed first: L1, L2 and L4 with their mutants.
  - On every review, the variant outputs equal the reference's (`pattern_lock_study.parity`, 180 comparisons).
- **The minor flags:** none is pinned yet, so this reads like §9's provisional pattern-lock run: every labelled hit counts.

**Primary rows: PL at h = 1, the variant's fold minus today's; Holm over the 3 variants per reading**

| variant | PL_f mean [95%] | p | Holm | PL_u mean [95%] | p | Holm | reading |
|---|---|---|---|---|---|---|---|
| S1 | +0.011 [−0.001, +0.024] | 0.145 | 0.435 | +0.009 [−0.004, +0.024] | 0.280 | 0.841 | within noise (up, up) |
| S1_exact | +0.003 [−0.016, +0.021] | 0.809 | 1.000 | +0.008 [−0.005, +0.024] | 0.341 | 0.841 | within noise (up, up) |
| vote | −0.001 [−0.026, +0.030] | 0.947 | 1.000 | −0.002 [−0.028, +0.030] | 0.905 | 0.905 | within noise (down, down) |

**Per group, PL_f mean** (groups fixed in §4.5 beforehand):

| variant | stably wrong (2) | flipping (10) | steady (6) | not four-on-the-floor (11) |
|---|---|---|---|---|
| S1 | +0.002 | +0.015 | +0.006 | +0.011 |
| S1_exact | −0.003 | +0.019 | −0.023 | +0.013 |
| vote | −0.000 | +0.012 | −0.024 | −0.008 |

**Stability: family flips and period jumps per minute, and the share of decisions in the beat's family (means)**

| group | today | S1 | S1_exact | vote |
|---|---|---|---|---|
| stably wrong (2) | 64.9 / 77.7, 0.289 | 37.4 / 69.1, 0.312 | 36.8 / 46.0, 0.290 | 73.6 / 95.3, 0.363 |
| flipping (10) | 61.2 / 76.5, 0.594 | 21.6 / 52.0, 0.651 | 20.7 / 29.0, 0.651 | 45.4 / 64.8, 0.748 |
| steady (6) | 6.4 / 11.2, 0.979 | 0.5 / 6.0, 1.000 | 0.2 / 1.1, 1.000 | 11.8 / 15.7, 0.945 |
| all (18) | 43.3 / 54.9, 0.689 | 16.3 / 38.5, 0.730 | 15.6 / 21.6, 0.727 | 37.3 / 51.8, 0.771 |

**Per track** (PL_f / PL_u minus today's fold's; family flips per minute: today, S1, S1_exact, vote):

| track | group | S1 | S1_exact | vote | flips/min |
|---|---|---|---|---|---|
| afrobeat-feelgood-groove | flipping | +0.028 / +0.029 | +0.035 / +0.036 | +0.211 / +0.211 | 57, 9, 8, 6 |
| amapiano-vibez | flipping | −0.006 / −0.007 | −0.005 / −0.005 | +0.028 / +0.028 | 37, 3, 2, 11 |
| breakbeat-background | flipping | −0.023 / −0.023 | −0.018 / −0.018 | −0.020 / −0.021 | 73, 18, 17, 44 |
| breakbeat-drive | flipping | −0.001 / −0.001 | −0.008 / −0.008 | −0.005 / −0.005 | 76, 38, 32, 75 |
| dnb-energetic-breakbeat | stably wrong | +0.003 / +0.002 | −0.005 / −0.006 | −0.001 / −0.001 | 83, 60, 59, 90 |
| dnb-liquid-jungle | flipping | −0.024 / −0.038 | −0.021 / −0.038 | −0.052 / −0.070 | 36, 24, 24, 44 |
| dubstep-edm-halftime | stably wrong | +0.000 / +0.000 | −0.002 / −0.002 | +0.000 / +0.000 | 47, 14, 15, 57 |
| edm-trap-electro | flipping | +0.079 / +0.079 | +0.079 / +0.079 | +0.002 / +0.002 | 66, 18, 18, 64 |
| garage-uk-2step | flipping | +0.000 / +0.000 | +0.004 / +0.004 | +0.007 / +0.007 | 131, 51, 49, 78 |
| reggaeton-fuego-lento | flipping | +0.040 / +0.035 | +0.067 / +0.035 | +0.005 / +0.001 | 39, 13, 14, 33 |
| techno-deep-ambience | steady | +0.003 / +0.000 | −0.089 / +0.010 | +0.000 / +0.000 | 9, 0, 0, 9 |
| techno-dub-groove | flipping | −0.016 / −0.020 | −0.016 / −0.019 | −0.091 / −0.093 | 35, 18, 18, 47 |
| techno-machine-drum | flipping | +0.072 / +0.085 | +0.070 / +0.085 | +0.038 / +0.045 | 63, 26, 25, 51 |
| techno-minimal-01 | steady | +0.000 / +0.000 | +0.003 / +0.003 | −0.009 / −0.009 | 0, 0, 0, 8 |
| techno-minimal-emotion | steady | +0.000 / +0.000 | +0.000 / +0.000 | −0.086 / −0.086 | 0, 0, 0, 23 |
| trance-goa-mantra | steady | +0.003 / −0.000 | +0.007 / +0.007 | +0.000 / +0.000 | 8, 0, 0, 7 |
| trance-infected-vibes | steady | +0.014 / +0.009 | +0.005 / +0.006 | +0.000 / +0.000 | 4, 0, 0, 4 |
| trance-party | steady | +0.016 / +0.006 | −0.062 / −0.029 | −0.048 / −0.050 | 17, 3, 1, 19 |

- **Secondary** (BH q over 39 rows; none under 0.05):
  - S1 is up on every horizon and weighting: PL h = 2 +0.012, h = 4 +0.013, T3 +0.008, T3s +0.006, lock share +0.012.
  - S1_exact's lock share is +0.016 (q 0.086).
  - At the 9 label breaks (6 tracks), the re-lock τ: S1 13.98 s, S1_exact 11.85 s, vote 9.49 s, against today's fold 11.51 s. Entry hit: 0.44, 0.56 and 0.33 against 0.56. The vote re-locks faster but enters worse.
- **Reading, per track and group (owner, 2026-12-09):**
  - **S1 is the steadiest period.** It cuts family flips by 62% and period jumps by 30% (S1_exact cuts jumps by 61%). It costs PL on four flipping tracks (breakbeat-background, dnb-liquid-jungle, techno-dub-groove, amapiano-vibez, −0.006 to −0.024) and gains on six (edm-trap-electro +0.079, techno-machine-drum +0.072, reggaeton-fuego-lento +0.040, afrobeat-feelgood-groove +0.028, trance-party, trance-infected-vibes).
  - A steadier period doesn't by itself make the fold lock in better. Where the lock is wrong it stays wrong: the two stably wrong tracks move by +0.002 under S1 and their beat share barely changes (0.29 → 0.31).
  - **S1_exact** holds the multiple too. It gains most on the flipping tracks (+0.019) and loses on the steady ones (−0.023, from techno-deep-ambience and trance-party): holding a multiple the music leaves costs there.
  - **The vote** puts the most decisions in the beat's family (0.77) but flips almost as often as today. Its large gain on afrobeat-feelgood-groove (+0.211) and its losses on the minimal and dub techno tracks (−0.086 to −0.091) cancel.
- **Decision (mine):** no variant cleared its row, so 4c is not proposed. S1 and the vote stay available as rows for the combination study (§4.28: `period_whatif.variant_masks`, names `S1`, `S1_exact`, `vote`), where a steadier period may count through other parts. For the stably wrong tracks, the period's family has to come from evidence other than today's decisions; S1's lock follows them.
- **One implementation (owner, 2026-12-09):** S1's series and both filters run over the C++ (the signals trace's outputs and the harness's `--family` switch). The vote's series is read through the Python mirror (`period_whatif.vote_series`); it is marked for retirement, and any reuse of the vote variant takes RhythmSignals' own vote from a harness dump instead.

### 4b, slot-cache seeding: the offline what-if (2026-12-09)

**Retired 2026-12-09, after its measurement (owner: one implementation of chip logic, the C++, with no Python reference or mirror copies).** The Python what-if below (a slot cache in the mirror `rhythm_signals_ref`, its reference `slot_seed_ref.py`, `slot_seed_whatif.py`, `slot_seed_study.py` and their tests) was not merged. It is kept for provenance at tag `whatif-4b-slot-seed-2026-12-09` (`a3886ea`, the measured commit). If 4b returns, it is built in RhythmSignals' C++ behind a harness switch, with host-built C++ known answers (`tests/unit/`), harness invariants, mutants, L4, L6 and `Hardware test (PR)`.

The phase 4 section's what-if ("4b, slot-cache seeding: the offline what-if", pre-registered there): the chip's signals trace is replayed through the mirror with 4b's slot cache beside S3 (no confidence boost, save gate Q ≥ 0.462, a reset on S1's switch, recall writing the slot's saved posterior into S3 at 2 cycles per bin). The seeded 1x is set against today's 1x. Harness only: nothing on the chip changed.
- **Screening only (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that."):** every number here comes from the host harness, read through the Python mirror. A 4b proposal (none is made) would need the cache built in RhythmSignals' C++ behind a switch, then confirmed on the box's real chips. That needs S3's evidence streamed (`rp`, `rn`, today's fields) plus a new field for the cache's actions and seeds, beside the period and phase (`per`, `ph`).
- **Run:** tracker-study 48488757107, `slot_seed`, branch `slot-seed-whatif` at `a3886ea` (staging `e98f0b8` plus the what-if). Truth: blinky-corpus main `91fcacb`, 18 complete reviews.
  - The study's test gate passed first (2005 passed, 1 xfailed): L0, L1 with its reference mutants, L2 and L4.
  - With the cache off, the replay equals the chip's `--s3-dump` bin for bin at all 4159 cycle calls.
  - A first run (48484509165) passed the gate but failed in the report: a per-track key shadowed the track's name. It was fixed, and the report gained a test.
- **No minor flags are pinned yet:** every labelled hit counts, as in the provisional pattern-lock run.

**Primary rows (the unit is the label break; Holm over the 2 variants per row)**

| variant | PL15_f mean [95%] | Holm | PL15_u mean [95%] | Holm | τ mean [95%] s | Holm | reading |
|---|---|---|---|---|---|---|---|
| 1x_seed (replace) | −0.000 [−0.000, +0.000] | 1.00 | −0.000 [−0.000, +0.000] | 1.00 | +0.000 [+0.000, +0.000] | 1.00 | within noise; τ not decided |
| 1x_seed_add | +0.011 [+0.000, +0.033] | 1.00 | +0.011 [+0.000, +0.033] | 1.00 | −0.147 [−0.441, +0.000] | 1.00 | within noise; τ not decided |

- **Per break** (9 breaks on 6 tracks): every row is 0 except trance-party at 56.5 s under add, PL15 +0.099 and τ −1.32 s.
  - No seed lands in the 15 s after any break. trance-party's change comes from an add seed before the break whose extra counts carried through it.
  - As the pre-registration expected: S3 freezes rather than forgets through a gap of up to 32 s, so after a break the active slot matches and S3 still holds its counts. There is nothing to recall.
- **Where the cache acts at all:** 1034 checks on the 18 tracks.
  - It opens 24 slots: Q reaches 0.462 at a check on 12 tracks only, and never on 6.
  - S1's switches clear the slots 55 times. garage-uk-2step alone clears 11 times; afrobeat-feelgood-groove and amapiano-vibez 8 to 9 times each.
  - It seeds 18 times (replace) or 15 times (add), on 7 tracks.

  | track | seeds (replace) | PL_f 15 s after its seeds, replace / add | whole-track PL_f, replace / add |
  |---|---|---|---|
  | techno-minimal-emotion | 6 | −0.055 / −0.035 | −0.029 / −0.020 |
  | techno-dub-groove | 3 | −0.074 / +0.003 | −0.030 / −0.003 |
  | trance-party | 2 | −0.030 / +0.145 | −0.009 / +0.011 |
  | trance-infected-vibes | 2 | −0.001 / +0.015 | +0.012 / +0.009 |
  | afrobeat-feelgood-groove | 2 | −0.012 / +0.000 | −0.004 / +0.000 |
  | amapiano-vibez | 2 | +0.010 / +0.000 | +0.000 / +0.000 |
  | techno-deep-ambience | 1 | +0.000 / +0.000 | +0.000 / +0.000 |

- **Secondary** (BH q, none under 0.05):
  - Whole-track PL_f at h = 1: replace −0.003, add −0.000.
  - PL_f in the 15 s after each seed: replace −0.023 (7 tracks), add +0.018.
  - Lock share +0.002 for both; entry hit 0 for both.
- **Reading per track:** replacing S3's counts with a recalled section's at 2 cycles hurts where it fires most (the two minimal and dub techno tracks): the recalled posterior is weaker than what S3 was holding. Adding them is neutral to positive (trance-party +0.145 after its seeds). Neither decides, and neither acts at the breaks the row measures.
- **Decision (mine):** 4b doesn't clear its bar, so there is no port to the chips and no phase 4 proposal. The Python what-if is retired, not merged (see the note above). Findings for the plan:
  - At these breaks, section memory between sections isn't S3's bottleneck: S3 already survives them.
  - The Q save gate rarely opens (12 of 18 tracks ever) and S1's switches clear the cache often. Both limit any slot design on these reviews.
  - If 4b returns, add is the variant to carry: it never lost PL15, and its largest whole-track loss is −0.020 (techno-minimal-emotion).

### The pattern lock signal (§4.27): the host study, and the port (2026-12-09)

§4.27's pre-registered rows on the 18 complete reviews. **The host harness is screening** (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that"). The deciding measurement is on the box's chips (§7 item 7).

- **Run:** tracker-study 48493982244, `pattern_signal`, artifact `study`, branch `plan/pattern-signal-results` (`8f37349`).
  - Truth: blinky-corpus main, 18 complete reviews.
  - The test gate passed first, and the mirror equals the reference on every track: 504 comparisons, 0 mask bins at exact ties.
  - Each review ran 5 times: shifts of 0, 64, 128 and 192 samples, and a second jitter seed.
- **K's primary row repeats §4.26's provisional fold-rule measurement on the same data.** It confirms that result; it is not a fresh test.
- **The numbers come from the Python candidates.** The C++ port (#443) computes the same rules, except for the lock's stream matching (§4.27, Port). That matching changes the lock rows (flips, validity, lock_agree), not the predicted hits.

**Primary, PL at h = 1 minus the chip's fold's.** Holm over the 4 candidates per reading; p is the sign-flip p before Holm.

| candidate | PL_f mean [95%] | p | PL_u mean [95%] | p | up/down | reads |
|---|---|---|---|---|---|---|
| K | +0.056 [+0.022, +0.095] | 0.002 | +0.046 [+0.014, +0.085] | 0.005 | 14/4 | gain |
| K_freeze | +0.050 [+0.019, +0.088] | 0.002 | +0.048 [+0.016, +0.086] | 0.005 | 13/5 | gain |
| K_hold | +0.038 [+0.001, +0.077] | 0.036 | +0.029 [−0.006, +0.067] | 0.074 | 12/6 | within noise |
| K_snare | +0.080 [+0.030, +0.135] | 0.003 | +0.070 [+0.022, +0.124] | 0.006 | 15/3 | gain |

**Secondary rows** (BH q; they never read gain or loss):
- **PL at h = 2 and 4:** up for every candidate, by +0.030 to +0.078, q ≤ 0.18.
- **T3:** flat for every candidate.
- **T3s:** K_snare +0.103 (q 0.010); the others flat.
- **Lock share:** K_snare +0.085 (q 0.096).
- **flips:** down for all, −0.10 to −0.53 per minute.
- **flicker:** down for all; K_hold −0.43 (q < 0.001).
- **spread:** up for all, +0.019 to +0.023 (q ≤ 0.04).
- **agree:** K +0.020, K_snare +0.052, K_hold −0.052.
- **lock_agree:** −0.008 to −0.027.

Each predictor's own value, as a mean over tracks:

| | fold | K | K_freeze | K_hold | K_snare | oracle |
|---|---|---|---|---|---|---|
| flips/min | 1.92 | 1.44 | 1.51 | 1.40 | 1.82 | 1.47 |
| flicker | 0.48 | 0.29 | 0.37 | 0.05 | 0.38 | 0.37 |
| spread | 0.034 | 0.053 | 0.053 | 0.056 | 0.053 | 0.052 |
| agree (25 ms) | 0.625 | 0.645 | 0.643 | 0.573 | 0.677 | 0.737 |
| lock_agree | 0.880 | 0.865 | 0.863 | 0.872 | 0.853 | 0.852 |
| validity | 0.180 | 0.161 | 0.196 | 0.185 | 0.159 | 0.175 |

**Re-lock per boundary** (n 9; the fold's τ is 11.5 s and its H_E 0.56):

| | K | K_freeze | K_hold | K_snare |
|---|---|---|---|---|
| τ (s) | 14.3 | 11.8 | 16.6 | 11.0 |
| H_E | 0.22 | 0.44 | 0.33 | 0.22 |

**Where each wins** (the owner's viability rule: the contribution to the whole):
- **K_snare** lifts the breakbeat and dnb tracks most: breakbeat-background +0.151, dnb-liquid-jungle +0.347, breakbeat-drive +0.122, techno-minimal-01 +0.181. It is the only candidate up on dnb-energetic-breakbeat (+0.049) and techno-minimal-emotion (+0.078). It loses edm-trap-electro (−0.031, where K is +0.067) and techno-dub-groove (−0.111).
- **K_freeze** buys the re-lock (τ 11.8 against K's 14.3, H_E 0.44 against 0.22). It costs 0.005 of PL_f against K.
- **K_hold** takes flicker from 0.29 to 0.05 but loses agreement. It is down beyond its noise on breakbeat-background (−0.057).
- **By condition:** every candidate does about as well on four-on-the-floor tracks as on the others (K +0.064 against +0.050; K_snare +0.083 against +0.078). K_hold is the exception (+0.062 against +0.023).
- **techno-dub-groove** is down for every candidate (K −0.064), but the oracle is up (+0.076). That is a single-track investigation, not a veto.

**Decision rules, applied:**
- **The bar:** K, K_freeze and K_snare clear it.
- **The guards:** every candidate fails the spread guard. The mean spread is 0.053–0.056, against the fold's 0.034 + 0.01.
  - The oracle, the fold's rule on the human anchors, shows 0.052. So the spread is a property of discrete predictions at the tracker's shifted cycles, not of K's input. The fold's continuous min-max pattern moves less under a sub-frame shift.
  - Every candidate passes the agree and flips guards.
- **Selection:** none qualifies, because all fail the guard. By the rule the default stays K.
- **The lock as a gate:** on its own predictions the lock's validity is positive on most tracks for every candidate: K 9 of 10 (sign-flip p 0.002), K_snare 12 of 12 (p < 0.001), K_freeze 11 of 11. So a phase 4 proposal may use the lock as a gate.

**Deviation (decided 2026-12-09, recorded here):** the rule says a candidate that fails a guard is reported, not ported. It is ported anyway, reported only, with all four variants switchable on the chip (`plvariant`), and nothing reads it.
- **Why:** the owner's principle of the same day makes the chip measurement the deciding one. Only a port makes that measurement possible. The guard exists to keep an unrepeatable signal off the LEDs, and a reported-only signal doesn't reach them.
- **What stays:** the spread guard is measured again on the chips, run to run.

**The port on the chips (L6, `Hardware test (PR)` on #443 at `f417181`, build `b211-dev-f4171819`): passed on testbox_grid (nRF52840) and testbox_esp32.**
- **Fields:** all four streamed on 100% of lines and in range. `pln` has a value on 100% of the groove's late lines on both chips.
- **Health:** `frames_late` 0, no audio overruns, no reboot.
- **Cost** (the stage's mean per spectral frame, json info `rsStageUs[7]`, in the worst 5 s window):
  - **nRF52840:** 65 µs. It's the largest RhythmSignals stage there, and every sample of it was preempted (no clean reading).
  - **ESP32-S3:** 19 µs, clean.
- **The warning:** RhythmSignals' total is 278 µs on the nRF52840 and 218 µs on the S3, so `rhythm_signals_cost` warns (limit 200 µs; on #431 it was 192 µs). It is a warning, not a block.
- **Open:** where the nRF52840's time goes isn't traced yet. Whether to trim it there waits on the chip measurement of the signal's value (every feature goes on both chips, and the nRF52840 is trimmed by measured impact).

**Phase 4 proposal (pending the chip measurement; not taken):**
- **The step:** the LEDs read the lock signal. `plk` gates pattern-synced scenes, and `pln` places each anticipated hit.
- **The variant:** whichever `plvariant` the box's chips score best on PL h = 1 against the fold, on the 18 reviews, under §4.27's rules.
  - K_snare if its chip lead over K holds (+0.024 on the host, not significant).
  - Otherwise K.
- **Before it goes to the owner, the chip measurement must show:**
  1. the gain over the fold on both readings;
  2. the spread across repeated runs of a track no worse than the fold's + 0.01, measured on the chip;
  3. flips no more than the fold's + 1 per minute;
  4. `frames_late` 0 and the stage's time within the budget, on both chips.

### The pattern lock signal on the box's chips (2026-12-10; §4.27, §7 Next item 7)

> **Corrected 2026-12-13:** both mics were clipping in this data, and the gap between the chips was mostly the ESP32-S3's distortion, not the nRF52840's front end ("The box played too loud", below).

The deciding measurement §4.27 asked for (owner, 2026-12-09: "only the real chip does that"). Numbers and readings below; the phase 4 proposal above is still not taken, because the fold row it needs can't be read from this run (below).

- **Run:** box job `0411d2d3e88d` (blinky_time `POST /api/test/pattern-lock`, #611, #613), firmware `b211-dev-e3cdf426` (staging `e3cdf42`, #443's signal, #444's scorer), corpus 91fcacb, the 18 complete reviews. Each review was played twice per `plvariant` (4 variants), both chips at once: 144 units, all played and published (prerelease `chip-pl-0411d2d3e88d`). The box rebooted at unit 131; the durable job resumed and finished (#325). Scored by `chip-pattern-lock.yml` run 48702107220 (`tests/tracker/chip_pattern_lock.py`, its 394 tests passed first).
- **The first attempt stopped at unit 35:** a chip that restarted came back on the default variant, and the unit failed. #613 sends the variant again before a unit fails.
- **What the chip's stream supports** (`chip_pattern_lock.py`'s docstring): PL at h = 1 from `pln`'s predicted hits, the lock (`plk`) rows and repeatability. **Not** h = 2 or 4, and **not the fold**: neither the signal's whole mask nor the fold's predicted bins are streamed. So the primary row is PL above chance (rot-16ths), and each variant minus K is a diagnostic.

**PL at h = 1 above chance** (mean over tracks [95% bootstrap]; Holm over the 4 variants per reading; every row reads above chance on both readings):

| chip | K | K_freeze | K_hold | K_snare |
|---|---|---|---|---|
| nRF52840, PL_f | +0.244 [+0.153, +0.339] | +0.253 [+0.157, +0.352] | +0.234 [+0.145, +0.331] | +0.267 [+0.176, +0.361] |
| ESP32-S3, PL_f | +0.178 [+0.120, +0.235] | +0.163 [+0.096, +0.221] | +0.150 [+0.082, +0.215] | +0.235 [+0.159, +0.313] |

PL_u is within 0.007 of PL_f in every cell. K is up on 17 of 18 tracks on the nRF52840 and 16 on the S3; dubstep-edm-halftime is the one track below chance for K_snare on both chips.

**Each variant minus K** (paired by track; diagnostic, Holm over 3):
- **K_snare:** S3 +0.057 [+0.017, +0.105] (Holm 0.034 / 0.030 on PL_f / PL_u), up 13 / down 5, still +0.042 without its top track (trance-party +0.32, trance-infected +0.28); down beyond 0.02 on garage-uk-2step (−0.053) and dubstep (−0.029). nRF52840 +0.024 [−0.001, +0.053] (Holm 0.32 / 0.25), up 11 / down 7; down on dnb-energetic (−0.048), trance-infected (−0.042) and trance-goa (−0.037).
- **K_freeze:** S3 −0.016 (Holm 0.12), nRF52840 +0.009 (Holm 1.0).
- **K_hold:** S3 −0.029 (Holm 0.075), nRF52840 −0.010 (Holm 1.0).

**Stability and repeatability** (two runs per track, so `spread` is |run 1 − run 2|; the host's was max − min over 5 runs and isn't comparable):

| chip | variant | lock share | flips/min | re-lock, plk median s (share locked) | spread | agree (25 ms) | lock agree |
|---|---|---|---|---|---|---|---|
| nRF52840 | K | 0.387 | 1.99 | 6.4 (0.71) | 0.035 | 0.481 | 0.822 |
| nRF52840 | K_snare | 0.448 | 2.17 | 2.4 (0.71) | 0.036 | 0.533 | 0.806 |
| ESP32-S3 | K | 0.551 | 2.80 | 0.0 (0.93) | 0.055 | 0.488 | 0.738 |
| ESP32-S3 | K_snare | 0.602 | 2.47 | 9.4 (0.86) | 0.038 | 0.528 | 0.758 |

K_freeze and K_hold are in the scorer's summary (artifact `chip-pattern-lock`). The measured lag is right: the ±100 ms search's best offset has a median within 12 ms of 0 on every row.

**Readings:**
- **The signal locks to the music's repetition on real hardware, on both chips, for every variant.** This is the first chip evidence; the host's numbers were screening.
- **K_snare is the best variant on both chips:** a gain over K on the S3 that both readings decide, and the same sign on the nRF52840 within its noise. The host found the same order (+0.024 over K, not significant).
- **The phase 4 proposal's conditions 1–3 can't be read from this run.** They are against the fold (gain on both readings, spread within the fold's + 0.01, flips within the fold's + 1/min), and the fold's predicted bins aren't streamed. Condition 4 (`frames_late` 0, the stage's time) was last measured by #443's L6 (above).

**Next (§7 Next item 7):** stream a cycle record on change, carrying the signal's whole mask and the fold's predicted bins, so the chip run gives the fold row and h = 2 and 4 exactly (the gap `chip_pattern_lock.py` names). Then run the box measurement again, and read the phase 4 proposal's four conditions on the chips with K_snare as the candidate.

### The pattern lock signal against the chip's fold, on the box's chips (2026-12-11; §4.27, §7 Next item 7)

> **Corrected 2026-12-13:** both mics were clipping in this data, and the gap between the chips was mostly the ESP32-S3's distortion, not the nRF52840's front end ("The box played too loud", below).

This is the run the phase 4 proposal's conditions are read on. With the cycle record, the chip run now gives the fold row and h = 2 and 4. The verdicts below are the pre-registered rules' only; the phase 4 step is not taken.

- **What changed:** each cycle report now streams a record (`plr`, blinky-firmware#454, staging `2b3620f1`). It carries the signal's whole mask, the chip's fold bins (the peak rule on the pattern the tracker held at the report), the cycle's start and period, and both locks. Every line also carries the chip's frame counter (`sf`).
  - **The scorer** (`chip_pattern_lock.py`) maps the frames to the track clock (the lines' lower envelope, fitted per run). It then scores the signal and the fold on the same cycles, with the same rot-16ths draws, at h = 1, 2 and 4.
  - **The box's hardware check** covers both fields (blinky_time#615).
  - **Reported only:** the host harness output is byte-identical to staging before the change.
- **Run:** box job `758ea1d5a889` (blinky_time `POST /api/test/pattern-lock`), firmware `b211-dev-2b3620f1`, the 18 complete reviews, each played twice per `plvariant` (4 variants), both chips at once. All 144 units were played and published (prerelease `chip-pl-758ea1d5a889`).
  - **Scored by** `chip-pattern-lock.yml` run 48802276818; its 402 tests passed first.
  - **A first attempt stopped at unit 26** (job `ae3ab7068e88`). The box read the chip's variant back sooner than the firmware applies it (at the next cycle report). blinky_time#621 waits up to 8 s for it. 44 of the 144 units needed a set sent again, and every one took. Every record after the switch carries its unit's variant on both chips.
- **Records:** about 25,100 per chip. None were lost on the nRF52840; on the S3, 19 were lost in the scored runs and 6 more in the four runs below (lines its serial link dropped).
  - **Runs dropped:** four S3 runs lost 1–2 of their 91–152 records, over the scorer's per-run limit of 1%, so they are out of the record rows: K_freeze on edm-trap-electro and garage-uk-2step, K_hold and K_snare on garage-uk-2step. Each of those tracks keeps its other run but is left out of that variant's spread.
  - **Frame clock:** its fit strays at most 2.5 ms from the lines' envelope.
  - **Hit agreement:** the record's h = 1 hits agree with `pln`'s at 0.85–0.89 (F within 25 ms; they differ only where a report moved a cycle's later bins).

**The fold row (primary):** PL at h = 1, each variant minus the chip's fold on the same runs, paired by track (mean over tracks [95% bootstrap]), Holm over the 4 variants per reading. A cell reads Holm f / Holm u.

| chip | variant | PL_f − fold | PL_u − fold | Holm f / u | up / down | reading |
|---|---|---|---|---|---|---|
| ESP32-S3 | K | −0.045 [−0.110, +0.012] | −0.050 [−0.115, +0.007] | 0.48 / 0.40 | 7 / 11 | within noise |
| ESP32-S3 | K_freeze | −0.051 [−0.119, +0.008] | −0.055 [−0.123, +0.005] | 0.48 / 0.40 | 7 / 11 | within noise |
| ESP32-S3 | K_hold | −0.056 [−0.110, −0.011] | −0.064 [−0.115, −0.021] | 0.14 / 0.030 | 4 / 14 | decided by drumless stretches |
| ESP32-S3 | K_snare | +0.036 [−0.013, +0.095] | +0.033 [−0.015, +0.092] | 0.48 / 0.40 | 12 / 6 | within noise |
| nRF52840 | K | +0.006 [−0.073, +0.099] | −0.005 [−0.084, +0.090] | 1.0 / 1.0 | 8 / 10 | within noise |
| nRF52840 | K_freeze | +0.002 [−0.081, +0.102] | −0.005 [−0.088, +0.096] | 1.0 / 1.0 | 9 / 9 | within noise |
| nRF52840 | K_hold | −0.022 [−0.085, +0.048] | −0.029 [−0.092, +0.040] | 1.0 / 1.0 | 7 / 11 | within noise |
| nRF52840 | K_snare | +0.027 [−0.046, +0.118] | +0.020 [−0.054, +0.112] | 1.0 / 1.0 | 8 / 10 | within noise |

- **Spread across tracks:** the fold row swings widely by track. For K_snare it is down beyond 0.02 on 5 tracks on the S3 and 8 on the nRF52840 (worst: trance-goa-mantra −0.156 and techno-minimal-01 −0.107 on the S3; techno-dub-groove −0.222 on the nRF52840). Others are well up.
- **Without its top track:** K_snare's fold row is +0.014 on the S3 (without trance-infected) and −0.007 on the nRF52840 (without techno-minimal-01).
- **Secondary, h = 2 and 4** (BH over the chip's 16 rows): every row repeats h = 1's direction, and its size within 0.015; no q is below 0.11.

**Own PL above chance** (PL_f at h = 1 / 2 / 4, from the records):
- **K_snare:** +0.227 / +0.216 / +0.212 on the S3 and +0.257 / +0.254 / +0.253 on the nRF52840.
- **The fold, on the same runs:** +0.191 / +0.185 / +0.180 and +0.230 / +0.218 / +0.221.
- **The other variants:** on the S3, K, K_freeze and K_hold are below the fold (K +0.145). On the nRF52840, K and K_freeze are within 0.01 of it (K +0.237) and K_hold is below.
- **The pln rebuild** (the earlier run's method) gives every variant above chance on both chips again, with K_snare highest: S3 +0.246, nRF52840 +0.288.

**K_snare against K** (diagnostic, paired by track, Holm over 3):
- **S3:** +0.079 [+0.030, +0.138] (Holm 0.010 / 0.008).
- **nRF52840:** +0.016 [−0.000, +0.036] (Holm 0.20 / 0.14).

So the lead holds as in job `0411d2d3e88d`: decided on the S3, the same sign within noise on the nRF52840. K_snare is the phase 4 candidate.

**The phase 4 proposal's conditions, K_snare on the chips** (each by its rule; S3 / nRF52840):

| condition | rule | ESP32-S3 | nRF52840 |
|---|---|---|---|
| 1. gain over the fold | the fold row reads "gain" on both readings | **not met:** within noise, +0.036 / +0.033 (Holm 0.48 / 0.40) | **not met:** within noise, +0.027 / +0.020 (Holm 1.0) |
| 2. spread | mean \|run 1 − run 2\| of own PL_f ≤ the fold's + 0.01 | met: 0.024 against 0.022 + 0.01 | **not met:** 0.0340 against 0.0237 + 0.01 = 0.0337 |
| 3. flips | ≤ the fold's + 1 per minute | met: 2.49 against 2.81 | met: 2.29 against 1.99 |
| 4. frame time | `frames_late` 0 and `overrun_growth` 0, with the spectral frame's mean time (json info `frameUs`, the worst 5 s window) ≤ 12 ms, 75% of the 16 ms period (the load governor's raise line) | met: `frames_late` 0, overruns 0, worst `frameUs` 4.4 ms (median 3.6 ms) | met: `frames_late` 0, overruns 0, worst `frameUs` 8.2 ms (median 6.2 ms) |

- **How condition 4 was read:** from the box's Prometheus series `blinky_device_audio_frame_us`, `blinky_device_frames_late` and `blinky_device_audio_overruns`, over the job's whole span (09:36–14:27 UTC, both chips on `b211-dev-2b3620f1`, 144 runs). The S3's `frames_late` read 62 before the job's flash, on the earlier firmware, and 0 throughout the job.
- **Context only:** the rhythm code's own time is no longer part of condition 4.

**Readings (by the pre-registered rules):**
- **The proposal doesn't go to the owner.** Condition 1 fails on both chips: no variant is a gain over the chip's fold on either chip. Condition 2 also fails on the nRF52840, by 0.0003. Conditions 3 and 4 hold on both.
- **The host's gain over the fold doesn't reproduce on the chips.**
  - **On the host** (§9, "The pattern lock signal (§4.27): the host study"), K, K_freeze and K_snare were a gain over the fold.
  - **On the chips,** K_snare is ahead of the fold on both, but inside the noise. K and K_freeze are level with it on the nRF52840 and below it on the S3. K_hold is below it on both, and its loss on the S3 is decided on PL_u only.
  - **The chip's fold is the stronger reference:** +0.19 (S3) and +0.23 (nRF52840) above chance.
- **The fold is as steady as the signal.** Its spread (0.017–0.030 across the variants' runs) and flips (1.9–2.8 per minute) are in the signal's own range. So conditions 2 and 3 are close races, not slack.
- **K_snare stays the best variant on both chips.** The ranking is K_snare, then K and K_freeze, then K_hold, the same as the host and as job `0411d2d3e88d`.

**Open:**
- **Per track:** the per-track fold rows (artifact `chip-pattern-lock`, `chips.<chip>.K_snare.record.minus_fold_h1_f.per_track`) say where the signal loses to the fold: techno-dub-groove, techno-minimal-01 and techno-minimal-emotion, trance-goa-mantra, afrobeat-feelgood-groove. They are the next investigation, not a veto (owner, 2026-12-07).
- **Record-loss limit:** the scorer's 1% limit drops a whole S3 run for one or two records lost to serial drops. The box's hardware check allows 5%. Whether the scorer should skip only the lost cycles is a scorer change for a later run, not this one's verdict.

### Where the signal loses to the fold, track by track (2026-12-11; §4.27, §7 Next item 7)

> **Corrected 2026-12-13:** both mics were clipping in this data, and the gap between the chips was mostly the ESP32-S3's distortion, not the nRF52840's front end ("The box played too loud", below).

§7 item 7's next step after job `758ea1d5a889`. Diagnostics only: nothing here decides, and no device behaviour changed.

- **The tool:** the chip scorer's per-track diagnostics (blinky-firmware#463). Per run and predictor at h = 1, from the cycle records, it reports:
  - P and R against the anchors;
  - predictions and anchors per cycle;
  - `near_dup`, the share of cycles with two predictions within 50 ms;
  - where the false predictions fall on the beat (16ths of the review's grid);
  - the lock's share and §4.27's pre-registered `validity` row;
  - per chip, what it heard: transients per second, and the box scorer's kick and snare recall.

  It has known-answer tests, an end-to-end record test and three must-fail mutants.
- **Run:** the same job, re-scored by `chip-pattern-lock.yml` run 48826524811 (408 tests first). Every earlier row is unchanged against run 48802276818, to the digit.

**The signal's shape: fewer predictions, more of them right.** K_snare minus the fold, mean over tracks [95% bootstrap]:

| | ESP32-S3 | nRF52840 |
|---|---|---|
| P | +0.092 [+0.034, +0.155] | +0.113 [+0.024, +0.209] |
| R | −0.043 [−0.091, +0.001] | −0.140 [−0.208, −0.077] |
| predictions per cycle | −0.82 [−1.27, −0.40] | −0.99 [−1.53, −0.51] |

K, K_freeze and K_hold have the same shape on both chips: R −0.11 to −0.21, predictions −0.70 to −1.10 per cycle. The signal's wins are precision. On trance-infected-vibes its P is 0.75 against the fold's 0.28 (S3), and on techno-minimal-01 0.82 against 0.19 (nRF52840). The fold over-predicts: 24% of its S3 cycles and 11% of its nRF52840 cycles hold two predictions within 50 ms, against 8% and 2% for the signal.

**Where it loses (K_snare, the fold row per track), by cause:**
1. **Missed anchors where the chip's events are thin: most of the nRF52840's losses.**
   - dubstep-edm-halftime: 0.3 transients/s, kick recall 0.16. The signal predicts 0.01 hits per cycle, so R is 0.00 against the fold's 0.49.
   - dnb-energetic-breakbeat: R 0.11 against 0.51 (kick recall 0.60).
   - trance-party: R 0.61 against 0.92 (2.9 transients/s).
   - techno-minimal-emotion: R 0.38 against 0.63 (kick recall 0.69).
   - edm-trap-electro: R 0.26 against 0.39 (kick recall 0.33).
   - techno-dub-groove: P and R both about 0.2 below the fold (kick recall 0.65). The signal's own lock is on 17% of the time, against the fold's 82%.

   The fold reads the bass flux, a continuous input, so thin events cost it less.
2. **Two peaks in one match window:** trance-goa-mantra on the S3, the S3's worst track (−0.156). 50% of its cycles hold two predictions within 50 ms (the fold: 3%), and 80% of its false predictions sit on the beat. So P is 0.56 against 0.75 with R level (0.97 against 0.96). On the nRF52840 the same track has none, and is level with the fold. No other track has more than 17%.
3. **A repeating hit that isn't an anchor:** afrobeat-feelgood-groove on the nRF52840 (−0.120). The signal predicts 1.33 hits per cycle against the fold's 1.02, with 63% of its false predictions on the 8th off-beat. PL charges a repeating off-beat. Whether an LED should flash on it is the north star's question (owner, 2026-12-08: a mislabelled hit that repeats is a win), not this measure's.
4. **Hats in the events on the S3:** techno-minimal-01 on the S3 (−0.107). The S3 hears 9.7 transients/s there. The signal predicts 3.0 hits per cycle, its false predictions spread over the 16ths between beats, with R 0.47 against 0.74. On the nRF52840 (5.5 transients/s) the same track predicts 0.89 per cycle at P 0.82, and is the nRF52840's best track (+0.592).

**The chips hear the music differently.** This explains why the same firmware's per-track rows swing between the chips.
- **Transients:** the nRF52840 hears fewer on 18 of 18 tracks; the S3 hears 1.41× as many (median).
- **Kick recall, nRF52840 against S3:**

  | track | nRF52840 | S3 |
  |---|---|---|
  | dubstep-edm-halftime | 0.16 | 0.97 |
  | edm-trap-electro | 0.33 | 0.77 |
  | dnb-energetic-breakbeat | 0.60 | 0.84 |
  | techno-dub-groove | 0.65 | 0.96 |
  | techno-minimal-emotion | 0.69 | 0.93 |

**Exploratory readings:** from my analysis scripts, not the CI tool; each is a lead, not a result.
- **The synthetic stimulus:** both chips detect every kick and every snare (the 180 → 55 Hz sweep and the 3 kHz snare), in the box's last four hardware-check response captures (12-10). The nRF52840's kick raw level is 0.12–0.13 against the S3's 0.14 (about 1 dB), and its kick flux about 15% lower.
- **The music:** on job `758ea1d5a889`'s captures, the nRF52840's raw flux at the human kicks is 0.87 of the S3's (median over tracks), and between hits 0.52. So the S3 has the noisier floor, not the louder kick. On dubstep the nRF52840 still gets 0.89 of the S3's flux at the kicks, yet detects 16% of them against 97%.
- **The code:** onset detection is shared by both chips. Only the FFT library (float rounding) and the snare score's weights differ by platform, and the load governor never sheds onset detection's cheap path.

- **The shared code on clean audio sits between the chips.** Kick recall from the host harness, the corpus gate at 60 fps (pr-validation run 48738380985), measured over the whole track rather than the box's 90 s window, so it is a rough comparison:

  | track | host | nRF52840 | S3 |
  |---|---|---|---|
  | dubstep-edm-halftime | 0.58 | 0.16 | 0.97 |
  | edm-trap-electro | 0.50 | 0.33 | 0.77 |
  | dnb-energetic-breakbeat | 0.97 | 0.60 | 0.84 |
  | techno-dub-groove | 0.78 | 0.65 | 0.96 |
  | techno-minimal-emotion | 0.85 | 0.69 | 0.93 |
  | techno-minimal-01 | 0.99 | 0.96 | 0.78 |

So the nRF52840 loses kicks in its detection decision, on audio that reaches it about as strongly as the S3's. Neither chip matches the shared code on clean audio, and they miss it in opposite directions: the S3's front end adds detections (it also has the noisier floor), and the nRF52840's removes them.

**The lock's validity** (§4.27's pre-registered row: per track, window F with the lock on for at least half the window minus with it less; mean over tracks [95% bootstrap], sign-flip p, up/down):

| | ESP32-S3 | nRF52840 |
|---|---|---|
| K | +0.079 [+0.023, +0.137], p 0.018, 12/5 | +0.098 [+0.047, +0.152], p 0.004, 12/2 |
| K_freeze | +0.074 [+0.033, +0.116], p 0.004, 13/4 | +0.064 [−0.013, +0.150], p 0.17, 10/4 |
| K_hold | +0.028 [−0.014, +0.070], p 0.22, 9/7 | +0.164 [+0.075, +0.287], p < 0.001, 14/1 |
| K_snare | +0.115 [+0.036, +0.197], p 0.010, 16/2 | +0.065 [+0.019, +0.110], p 0.018, 11/4 |
| the fold's lock (on K_snare's runs) | +0.134 [+0.052, +0.229], p 0.005, 14/3 | +0.092 [+0.033, +0.161], p 0.010, 12/3 |

- **K_snare's lock meets the rule on both chips** (positive on most tracks, p ≤ 0.05). By §4.27 that only decides that a phase 4 proposal may gate on it. No proposal goes (condition 1, above).
- **What it means:** within a track, the windows the lock calls good are better.

**A label-free switch, screened and not pursued** (exploratory: the rule was chosen after seeing these rows, so it decides nothing; a test would need a fresh run).
- **The rules:**
  - swA: the signal's bins when its lock is on, else the fold's;
  - swB: the fold's when only the fold is locked.
- **On K_snare's runs, minus the fold (PL_f, h = 1):**
  - swA: −0.000 (nRF52840) and +0.004 (S3);
  - swB: +0.037 and +0.017;
  - the signal alone: +0.027 and +0.036.
- **Why it fails:** the lock is valid within a track, but the signal's biggest wins are where its lock is mostly off. On techno-minimal-01 its lock is on 0% of the time on the nRF52840, at +0.592. Where the lock is off, the fold is no better.

**Readings:**
- The signal loses to the fold mainly through missed anchors where its chip's events are thin, which is most of the nRF52840's losses.
- After that come two narrower causes: two peaks in one match window (trance-goa on the S3), and repeating hits that aren't anchors.
- The largest single difference is between the chips, not the variants: the nRF52840 decides fewer onsets on music.

### The picker's margin at the kicks (2026-12-11; §7 Next item 7a)

> **Corrected 2026-12-13:** both mics were clipping in this data, and the gap between the chips was mostly the ESP32-S3's distortion, not the nRF52840's front end ("The box played too loud", below).

**Data:** pattern-lock job 6079eb96cec0 (K_snare, one run, all 18 complete reviews, both chips) on staging 3a5a18d8 (b211-dev-3a5a18d8), which streams `pkf` (blinky-firmware#466). Scored by `chip_pattern_lock.py` (#468) in CI run 48882931995: 412 tests passed and no run failed. The reading was fixed before the data (§7 item 7a). It is diagnostic only, with no verdict on any variant or the fold.

**The fixed test holds.**
- **(i):** on all 7 split tracks, the chip with the lower kick recall has more near misses (0.5 ≤ r < 1). The test needed 5. This includes techno-minimal-01, where the S3 is the lower chip.
- **(ii):** the nRF52840's median odf at the kicks is below the S3's on all 18 tracks. The test needed 14.

**The table** (per track, the median over the kicks):

| | nRF52840 | ESP32-S3 |
|---|---|---|
| odf at the kicks (median over tracks) | about 0.46 of the S3's (0.21–0.90) | — |
| odf between the hits | about 2 | about 2 (nRF52840/S3 1.00; range 0.42–1.05) |
| mean at the kicks | 3.8 | 7.8 |
| r = (odf − mean) / 8 | 1.88 | 4.02 |
| odf / mean at the kicks (per-track medians' ratio, rough) | 5.0 | 5.8 |

- **The worst tracks:** dubstep's kicks have r 0.62 on the nRF52840 (61% near misses, 11% clear) against 3.61 on the S3. Trap has 0.76 against 3.45, and techno-dub has 1.24 against 4.38.
- **The "detected" column** follows the shares that clear the delta. It agrees with the box scorer's kickR50 to within a few points on every track, so the reading lines up with the chips' own decisions.

**What this means:**
1. **The kicks sit at the absolute delta on the nRF52840.** On the S3 they are far above it. The delta of 8 was chosen on the host at the device's level (#340), and on the nRF52840 it cuts into the kicks.
2. **It isn't a uniform gain.** The odf between the hits is the same on both chips (about 2), and SuperFlux is `log10(λ·sum + 1)` per band, so a pure gain cancels out of the flux wherever the bands are in the log regime. The nRF52840's kicks rise less above the same floor. A quieter input sitting nearer the `+1` knee, the MEMS noise subtraction, or the mic's low end could each cause that. This reading doesn't separate them.
3. **The rough relative margin, odf over the mean, is much closer:** 5.0 against 5.8. So a picker whose threshold is relative to its own context would close most of the gap. On dubstep and trap the nRF52840's kicks are also weaker relative to its own mean (3.3 against 6.5, 3.5 against 6.1), so it wouldn't close all of it.

**Next** (§7 item 7a): a scale-free peak picker, researched first from the published pickers, with its test fixed before measuring. Meanwhile, the front end's share (level, noise subtraction, the mic's low end) is the question behind point 2.

### The picker's delta from the ODF's recent peaks (2026-12-12; §7 Next item 7a)

> **Corrected 2026-12-13:** both mics were clipping in this data, and the gap between the chips was mostly the ESP32-S3's distortion, not the nRF52840's front end ("The box played too loud", below).

**Data:** two pattern-lock jobs back to back (K_snare, two runs, all 18 complete reviews, both chips; 36 runs each, none failed): the old picker on staging 62847d99 (job cc3b0cf8367d), the new one on blinky-firmware#473's build 1b446118 (job dbfb7afcc7c9). Scored by `chip_pattern_lock.py --baseline` in CI run 48928850236 (415 tests first), by the rule fixed in §7 item 7a before either job ran.

**The rule: adopt.** New minus old, mean over the 18 tracks [95% bootstrap]:

| | nRF52840 | ESP32-S3 | guard |
|---|---|---|---|
| kickR50 | 0.801 → 0.899, **+0.098 [+0.044, +0.162]**, p < 0.001 | 0.942 → 0.925, −0.017 [−0.034, −0.001] | −0.05 |
| snareR50 | 0.809 → 0.903, +0.093 [+0.044, +0.148] | 0.845 → 0.814, −0.031 [−0.061, −0.004] | −0.05 |
| drum F | 0.609 → 0.621, +0.012 [−0.030, +0.066] | 0.560 → 0.581, +0.021 [−0.000, +0.038] | −0.02 |
| the fold's PL | +0.007 [−0.001, +0.015] | +0.009 [−0.001, +0.022] | −0.02 |
| K_snare's PL | +0.013 [+0.001, +0.027] | −0.001 [−0.019, +0.018] | −0.02 |

**Beside the rule** (descriptive, the box scorer's own fields):

| | nRF52840 | ESP32-S3 |
|---|---|---|
| on-drum share | 0.554 → 0.506 [−0.088, −0.013] | 0.473 → 0.492 [−0.012, +0.045] |
| lone hats that trigger | 0.333 → 0.416 [+0.036, +0.128] | 0.468 → 0.384 [−0.132, −0.039] |
| detections per second | 3.8 → 4.5 | 5.5 → 4.9 |

**What this means:**
- **The chips now decide alike.** Their kick recall was 0.14 apart and is 0.03 apart; their hat rate 0.13 apart, now 0.03. The nRF52840 gains where it was deaf (kickR50 on dubstep +0.44, dnb-energetic +0.32, trap +0.29, techno-dub +0.21). The S3 stops firing on quiet sounds.
- **The costs are real:**
  - The nRF52840's drum F gain is dubstep's: without it the mean is −0.010. trance-party (−0.13) and techno-deep-ambience (−0.10) lose to more off-drum triggers.
  - The S3's quiet snares under loud kicks drop: techno-dub −0.21, techno-machine −0.14, techno-minimal-01 −0.10 snareR50. This is what a peak-relative threshold does.
- **The pattern lock hardly moves.** Better kick input on the nRF52840 adds +0.013 to K_snare's PL and +0.007 to the fold's, so missed kicks weren't most of what limits either one. K_snare against the fold stays within noise (nRF52840 +0.027, S3 +0.039): §4.27's condition 1 is still not met, and no proposal goes.
- **Host A/B** (tracker-ab 48912135654): kick recall 0.913 → 0.954, drum F 0.638 → 0.637, on-drum 0.526 → 0.499, `repS` 0.714 → 0.705.

**Where the on-drum share went** (2026-12-12, after the data; the owner's rule: trace a loss before lowering a floor). The host gate's mean fell 0.526 → 0.499.
- **Not noise:** the mean differs by about 0.002 between the three loop rates.
- **Which tracks:** techno-deep-ambience −0.20, dnb-energetic −0.14, techno-machine −0.13, trance-party −0.10, dubstep −0.08, dnb-liquid −0.07. amapiano (+0.09), garage, breakbeat-drive and trance-goa gain.
- **Which sounds** (the nRF52840's captures, triggers per second, old → new): hats 1.03 → 1.34, other labelled onsets 0.36 → 0.40, 50–100 ms from a drum 0.30 → 0.34, nothing labelled 0.30 → 0.38; on a kick or snare 1.84 → 2.08. Two thirds of the extra misplaced triggers are hats.
- **The mechanism:** on those tracks the nRF52840's ODF peaks are low, so the delta sits at or near its 4.5 floor (62–95% of the time at it on four of the six) where the old one was 8. Dubstep needs that for its kicks (0.58 → 0.85). The others had nearly all their kicks already, gain only a few snares and pay in hats.
- **A trade, not a worse picker.** The old picker with a lower fixed delta, at the new one's recall (kicks and snares, host, 60 fps), reaches on-drum 0.457 against 0.498 and drum F 0.598 against 0.637 (tracker-ab 49013526048 … 49013601320):

| host, 60 fps | kickR50 | snareR50 | on-drum | drum F |
|---|---|---|---|---|
| fixed delta 8 (old) | 0.911 | 0.906 | 0.526 | 0.638 |
| fixed 6 | 0.948 | 0.945 | 0.474 | 0.610 |
| fixed 5.25 | 0.958 | 0.959 | 0.453 | 0.595 |
| **weight 0.215 (new)** | 0.955 | 0.958 | 0.498 | 0.637 |
| weight 0.26 | 0.937 | 0.949 | 0.533 | 0.662 |
| weight 0.30 | 0.922 | 0.942 | 0.565 | 0.684 |

- **Why not a higher weight, which would clear the old floor on the host?** The S3 pays for it in snares under loud kicks. Screened on the chips' captured ODF (it reproduces the measured changes at 0.215 to within 0.02), its snareR50 changes by −0.030 at 0.215, −0.044 at 0.23, −0.054 at 0.24 and −0.074 at 0.26, against the −0.05 guard fixed beforehand. Choosing a new weight now would also be tuning on the tracks that judge it.
- **Floors:** on-drum 0.51 → 0.48, kickR50 0.89 → 0.93. Winning the on-drum share back is the nRF52840 front end's kick contrast (point 2 of "The picker's margin at the kicks"): higher kick peaks lift the delta off its floor.

**7b's first measurement** (one prediction per match window; the old picker's job against 758ea1d5a889, separate runs, so a description only): trance-goa on the S3, its one large case, goes from −0.156 to +0.062 against the fold. The means barely move: S3 +0.036 → +0.048, nRF52840 +0.027 → +0.022.

### The box played too loud (2026-12-13; §7 Next item 7a): the gap between the chips was the rig

**The question:** why the nRF52840's kicks rise less above the same floor than the ESP32-S3's ("The picker's margin at the kicks", point 2). That section suspected the nRF52840's front end.

**What the mel bands show** (`stream nn`, both chips on the same playback, 7 tracks): on five of them every band of the S3, up to 8 kHz, reads at its ceiling at the kicks; the nRF52840's bands above 1 kHz rise 0–11 dB. A kick has no such energy up there. It is overload.

**Both mics were clipping.** At the box's level, 1.4% of dubstep's samples were at full scale on the nRF52840 and 2.1% on the S3. 12 dB lower, none were, on any of the 18 tracks on either chip. The same tracks give the same raw flux in every job since 2026-11-25, so **every chip result from then until 2026-12-13 was measured like this.** The nRF52840 clips flat. The S3 also splatters, and its raw mean moves from +1240 to −2036 counts, because its PDM converter flips overloaded peaks to the other rail ("The ESP32-S3's overload repair" below).

**The deciding run**, fixed before its data: the level chosen by clipping alone, never by a score; then the same build, variant (K_snare), two runs and 18 tracks, with only the level changed (job dbfb7afcc7c9 against 33034e89bbdb; scored in run 49155074385, 415 tests first). Quiet minus loud, mean over tracks [95% bootstrap]:

| | nRF52840 | ESP32-S3 |
|---|---|---|
| kickR50 | 0.899 → 0.891, −0.008 [−0.028, +0.009] | 0.925 → 0.898, −0.027 [−0.108, +0.047] |
| snareR50 | 0.903 → 0.902, −0.000 [−0.007, +0.005] | 0.814 → 0.917, **+0.103 [+0.027, +0.187]** |
| drum F | 0.621 → 0.619, −0.002 [−0.012, +0.007] | 0.581 → 0.637, **+0.056 [+0.004, +0.108]** |
| the fold's PL | 0.237 → 0.249, +0.011 [−0.003, +0.029] | 0.190 → 0.245, **+0.055 [+0.015, +0.101]** |
| K_snare's PL | 0.261 → 0.267, +0.005 [−0.011, +0.024] | 0.227 → 0.258, +0.032 [−0.030, +0.125] |

**The chips now hear alike.** The odf at the kicks was about half the S3's on the nRF52840, lower on all 18 tracks; now it is lower on 5 of 18 and within 11% on every track. K_snare against the fold stays within noise on both (S3 +0.018 [−0.052, +0.098], nRF52840 +0.023 [−0.046, +0.105]).

**What it overturns:**
1. **The nRF52840 has no front-end fault.** Its kicks were right and the S3's were inflated. The work on its "kick contrast" ends here.
2. **Lone hats aren't the nRF52840's problem.** They trigger 1.33 times a second on it and 1.40 on the S3 (1.10 when loud, where the splatter hid them). They are the shared detector's, and the host's.
3. **The picker's weight was capped by distortion.** Above 0.23 the S3 seemed to lose too many snares under loud kicks. On clean captures it doesn't (the change from 0.215, per line of the capture, so approximate):

| weight | nRF52840 kick / snare / drum F / on-drum | ESP32-S3 |
|---|---|---|
| 0.24 | −0.015 / −0.009 / +0.007 / +0.013 | −0.008 / −0.004 / +0.010 / +0.015 |
| 0.26 | −0.029 / −0.017 / +0.011 / +0.023 | −0.015 / −0.007 / +0.018 / +0.029 |
| 0.30 | −0.060 / −0.038 / +0.017 / +0.041 | −0.037 / −0.016 / +0.031 / +0.054 |

   What is left is a plain trade of recall for precision on both chips. 0.215 stays: this is tuning on the tracks that judge it, and nothing here says the pattern lock would gain.

**What still stands:** the peak-relative picker. On clean captures it beats the fixed delta on kicks and snares on both chips (+0.08 and +0.07 on the nRF52840, +0.09 and +0.08 on the S3) at the same drum F (within about 0.01). The nRF52840's results hardly move, so its rows in the sections above hold. The S3's don't: read them as "at overload".

**What remains hard on both chips:** dubstep (kickR50 0.47 and 0.49) and trap (0.52 and 0.61), whose kicks sit at the picker's floor.

**Next:** the S3 at overload. Dance floors run at 97–106 dB(A), more with the bass counted, so a device near the subwoofers can hear what the box was playing. There the S3 loses 0.10 of its snares and 0.055 of the fold's PL, and the nRF52840 nothing. **Tried and not adopted 2026-12-13, next section.**

### The ESP32-S3's overload repair (2026-12-13): not adopted

**The fault, from raw samples dumped on the box's chip:** at overload the mic's output goes flat at about +28,000 counts. Pushed further, the S3's PDM-to-PCM converter reads about −31,000 until the sound eases. Each flip is a full-scale step, smeared over 2–4 samples, so one loud kick fills every band to 8 kHz. Negative peaks are right. It is not a modular wrap: undoing one sample by sample (Itoh's phase unwrapping) lost track at the smeared edges, and clipping rose to five times as much.

**The repair** (blinky-firmware#489, closed unmerged; code and recorded samples are there): hold the mic's limit from the flip until the samples are back near the top. Clipped samples on dubstep fell from 10,492 to 5,788 (nRF52840: 7,160).

**The deciding run**, its rule fixed before the data: at the old loud level, two runs, 18 tracks, the same firmware with and without it (job 840430529767 against dbfb7afcc7c9; run 49169058517). ESP32-S3, mean over tracks [95% bootstrap]:

| | change | rule |
|---|---|---|
| kickR50 | **−0.107** [−0.181, −0.042] | no worse than −0.05: fails |
| snareR50 | +0.013 [−0.052, +0.078] | this or drum F above zero: neither |
| drum F | **−0.044** [−0.069, −0.021] | |
| the fold's PL | +0.036 [+0.010, +0.068] | no worse than −0.02: passes |

The nRF52840, the control, didn't move. The speaker was turned down for 24 s of one play by mistake (techno-deep-ambience, run 2); the verdict is the same without that track.

**Why it loses:** the splatter was also what made an overloaded kick stand out. Don't retry a waveform repair alone.

### The picker's floor and the kicks of dubstep and trap (2026-12-13; host-harness screening): 4.5 stays

**Why they are missed** (the quiet job 33034e89bbdb, per 16 ms line, so approximate): on dubstep 48% (nRF52840) and 56% (S3) of the kicks, and on trap 32% and 42%, peak under the fixed floor of 4.5, at a median of about 3 over the mean. The level of earlier peaks blocks only 1–7% of them, and nearly every missed kick has a peak.

**A lower floor is a trade:** at 3.0, recall rises on those two tracks (kicks +0.10 to +0.25), and drum F falls by about 0.01 on average on both chips (sparse techno and trance lose most). It also fires 1–3 times a minute on steady noise at 3.5, which is what the floor is there to stop (`test_steady_noise_fires_nothing`).

**It doesn't reach the pattern lock** (`contribution`, floors 3.5 and 3.0 against 4.5, 18 tracks): the fold and K are unchanged to the last digit, because the fold reads the bass flux and K the kick events, never the picker. K_snare: −0.001 [−0.004, +0.002] and −0.001 [−0.005, +0.002]. The rule set beforehand (a mean gain for the fold or K_snare) isn't met, so nothing goes to the chips.

**So the picker's recall isn't a lever on the pattern lock.** It matters only to what reacts to single hits.

### Where the chips' pattern lock falls short of the host's (2026-12-13): the open question

K_snare beats the fold by +0.086 on the host and by about +0.02 on the chips. The host scores whole tracks and the box plays a part of some, so the host's windows were cut to the box's seconds (the host still heard what came before). Mean PL_f over 18 tracks:

| | host, whole | host, the box's seconds | nRF52840 | ESP32-S3 |
|---|---|---|---|---|
| fold | 0.236 | 0.240 | 0.242 | 0.239 |
| K_snare | 0.322 | **0.332** | **0.265** | **0.257** |

**The span isn't the reason, and the fold isn't hurt.** On the 7 tracks the box plays from within 4 s of the start, K_snare is 0.371 on the host and 0.304 and 0.297 on the chips. Both chips lose on the same tracks: techno-minimal-emotion (0.36 against 0.03 and 0.10), dnb-liquid-jungle (0.55 against 0.34 and 0.27), techno-deep-ambience (0.64 against 0.47 and 0.43), trance-party (0.65 against 0.49 and 0.44), reggaeton (0.31 against 0.15 and 0.13).

So what differs is in K_snare's own inputs, the kick and snare events, after the speaker, the room and the mic.

### The events behind the gap, and a kick delta that follows the peaks (2026-12-13): not adopted

**The events, host against chips** (the box's seconds of the 18 tracks, human labels ±50 ms, one delay per stream; host decoded at −20 dB, near the level the chips hear):

| | host | nRF52840 | ESP32-S3 |
|---|---|---|---|
| kick events a second | 6.7 (2.7 at the usual −50 dB) | 6.6 | 6.3 |
| their precision / recall | 0.25 / 0.98 | 0.24 / 0.93 | 0.24 / 0.91 |
| real kicks the kick evidence confirms | 0.68 | 0.36 | 0.37 |
| snare D recall | 0.82 | 0.26 | 0.27 |
| snare D score, AUC | 0.95 | 0.84 | 0.86 |

**One cause was level, and the host shows it too:** the kick picker's delta was a fixed 0.02, fitted at −50 dB. The bass flux grows with the level, so bass notes fire. It costs K_snare 0.042 [−0.085, −0.001] on the host between −50 and −20 dB.

**The change tried** (blinky-firmware#492, closed unmerged): the delta is 0.4 of the bass flux's own recent peak (`OnsetPeakLevel`), at least 0.02. Host: K_snare 0.280 → 0.340 at −20 dB, +0.060 [+0.023, +0.113], 16 tracks up and 2 down; +0.003 at −50 dB.

**On the chips** (K_snare, two runs, 18 tracks: job 4308134a95e7 against 33034e89bbdb; scoring run 49195278622). Rule fixed before the data: K_snare's PL up on both chips, by 0.01 on average, with neither drum F nor the fold down by more than 0.02.

| | nRF52840 | ESP32-S3 |
|---|---|---|
| K_snare PL | +0.002 [−0.028, +0.032] | −0.004 [−0.042, +0.031] |
| fold PL (control) | −0.005 | −0.003 |
| drum F | −0.001 | +0.001 |
| kick events, precision | 0.24 → 0.58 | 0.24 → 0.61 |
| kick events, recall | 0.93 → 0.78 | 0.91 → 0.78 |

**The rule isn't met: not adopted.** The events became what the host promised and the pattern lock didn't move (averaged over the chips −0.001 [−0.034, +0.030], 8 up, 10 down). Trap and reggaeton gained about 0.08; techno-minimal-emotion and trance-goa lost 0.12 to 0.18.

**A lead, not a proven cause: the kick evidence.** Its score (how much the bands above the kick jump, §4.25) was fitted on clean audio. With the new events, a real kick scores a median 8.1 dB on the host and 4.7 dB on the chips, and kicks against the rest separate with AUC 0.75 on the host and 0.62 on the chips. So 6.02 dB confirms 0.60 of the real kicks on the host and about 0.29 on the chips. What that costs the pattern lock isn't known: the kick gate compares slots with each other, so an even loss across slots doesn't by itself drop kicks.

**The snare score is off in the same way.** A cut-off of 0.05 instead of 0.30, chosen with each track held out, lifts snare F from 0.33 to 0.52 on the nRF52840 and from 0.34 to 0.56 on the S3 (17 of 18 tracks up on each). The same cut-off lowers the host's from 0.73 to 0.57, so one fixed number fits one way of listening. Its effect on the pattern lock isn't measured.

**The lesson for screening:** matching the host's level isn't enough. A +0.060 gain there was worth nothing on the chips, so the host needs the chips' sound before its gains on kick and snare events predict anything.

### The host on the chips' own mics, and the snare score's cut-off (2026-12-13): adopted

**The gap between the host and the chips is mostly the sound.** `stream pcm` (#495, #497) and the box's `capture-pcm` job (TEST_BOX.md, "What the chips hear") record each chip's mic while a track plays. The host harness ran on those recordings (18 tracks, both chips, no audio lost on the nRF52840; on the S3 at most 0.1 s on any track, after two tracks with holes were recorded again).

| K_snare PL | chip (job 33034e89bbdb) | host on its recordings | host on clean audio, −20 dB | per-track correlation with the chip: recordings / clean |
|---|---|---|---|---|
| nRF52840 | 0.265 | 0.247 | 0.286 | 0.96 / 0.78 |
| ESP32-S3 | 0.257 | 0.259 | 0.286 | 0.97 / 0.75 |

- **The rule, fixed before any recording:** the recordings stand in for a chip when the mean is within 0.03 of it, and the mean per-track difference is at most 1.5 times the chip's run-to-run difference and smaller than clean audio's. The S3 meets it (0.034 against 0.045 run to run). The nRF52840 misses the second part narrowly (0.046 against 0.029, where 0.044 would pass).
- **They also read changes.** #492's kick delta is 0.000 and −0.020 on the recordings and was +0.002 and −0.004 on the chips (per-track correlation 0.86 and 0.89). Clean audio says +0.055.
- **So kick and snare changes are screened on the recordings,** and the chips still decide. The recordings are of a room, so they are never published or committed.

**The snare score's cut-off goes from 0.30 to 0.05** (#499; the weights stay). 0.30 was fitted on clean audio and found about a quarter of the real snares on the chips. 0.05 was chosen on snare F on the chips' scores, with each track held out, not on the pattern lock.

| K_snare PL, 0.05 minus 0.30 | nRF52840 | ESP32-S3 |
|---|---|---|
| host on the recordings | +0.042 [+0.015, +0.074] | +0.044 [+0.018, +0.076] |
| **the chip** | **+0.028 [−0.003, +0.065]** | **+0.034 [+0.012, +0.060]** |
| the chip, tracks up/down | 11/7 | 13/5 |
| the chip's fold (control) | +0.000 | −0.003 |
| the chip's drum F | −0.000 | +0.000 |

- **On the chips:** job 95a313db8fe0 against 33034e89bbdb, two runs, 18 tracks, scoring run 49231130127. Rule fixed before the data: K_snare's PL up on both chips, by 0.01 on average, with neither drum F nor the fold down by more than 0.02. **Met: adopted.** Averaged over the chips +0.031 [+0.006, +0.061]; +0.021 without its best track.
- **What gains:** techno-minimal-emotion (+0.25, +0.15) and techno-deep-ambience (+0.09, +0.15), both among the tracks that lost most between host and chips; then trap and dnb-liquid. trance-goa (−0.06, −0.02) and dnb-energetic (−0.05, −0.01) lose a little.
- **The trade:** on clean audio K_snare falls 0.024 [−0.055, +0.001]. One fixed number fits one way of listening, and the devices listen through a mic.
- **Against the fold** K_snare is now at +0.054 [−0.020, +0.140] on the S3, still within noise (Holm p 0.23).

### The kick events leave the lock signal (2026-12-14): adopted

**Retuning the kick check doesn't help.** `KickEvidence`'s 6.02 dB was fitted on clean audio. On the chips' own scores (job 33034e89bbdb, human kicks, each track held out) both chips choose 3.5 dB, which confirms about 0.60 of the real kicks and 0.36 of the other events, against 0.33 and 0.17. On the mic recordings K_snare then loses (nRF52840 −0.015, ESP32-S3 −0.031), so it isn't adopted. The check is weak through a mic whatever the cut-off: AUC 0.63 and 0.65.

**The kick events were the problem.** `PatternLockSignal::reject()` drops each rejected kick outright. (The relative per-slot gate is S3's memory, not this signal's.) On the recordings, with the snare cut-off at 0.05:

| kick events in K_snare | nRF52840 | ESP32-S3 |
|---|---|---|
| all | 0.213 | 0.211 |
| confirmed at 6.02 dB (as it was) | 0.289 | 0.303 |
| none | 0.318 | 0.320 |

**Why the snare score is enough:** at 0.05 it fires on drum hits, not only snares. On the chips (job 95a313db8fe0) 82% of its events land on a labelled kick or snare (24% by chance). It finds 0.67 and 0.69 of the snares and 0.38 and 0.32 of the kicks that have no snare with them.

**A better hit detector didn't help either.** The same score refitted on the recordings for "a kick or a snare", each track held out, finds hits far better (F 0.725 against 0.608), but its K_snare is 0.300 and 0.296: +0.010 and −0.007 against the signal as it was, and below the plain snare score. techno-minimal-01 alone loses about 0.28 (why: the next section). So hit F doesn't predict the pattern lock, and only the pattern lock decides.

**The change:** K_snare's train is the snare score's events alone. On the chips (job 6a506621a3c3 against 95a313db8fe0, two runs, 18 tracks, scoring run 49253924539; rule fixed before the data: K_snare up on both chips, by 0.01 on average, with neither drum F nor the fold down by more than 0.02):

| | nRF52840 | ESP32-S3 |
|---|---|---|
| K_snare PL | +0.024 [−0.007, +0.069], 12/6 | +0.035 [+0.006, +0.077], 13/5 |
| fold PL (control) | −0.014 | −0.002 |
| drum F | −0.000 | +0.001 |
| K_snare minus the fold, now | +0.087 [−0.004, +0.193] | +0.092 [+0.007, +0.189] |

- **Met: adopted.** Averaged over the chips +0.030 [+0.001, +0.073]. techno-minimal-emotion gives most of it (+0.33 on both); without it +0.012.
- **Against the fold** it isn't a decided gain yet (PL_f, Holm p 0.125 on the nRF52840 and 0.077 on the S3).
- The fold doesn't read what changed, so its −0.014 is the difference between two jobs.

**The lock's check.** The trial build checked the lock against the snare score's events only, and it was on for 0.2 of the time instead of 0.5. Three checks on the recordings, per 4 s window: the lock on, against the window's own F ≥ 0.5 (rule fixed first: the highest balanced accuracy, the old check unless beaten by 0.02):

| the predictions are checked against | lock on | F locked / not | balanced accuracy |
|---|---|---|---|
| the gated kicks (as it was) | 0.40 | 0.67 / 0.40 | 0.705 |
| the snare score's events (the trial) | 0.15 | 0.73 / 0.47 | 0.582 |
| **both, a kick within 3 frames of a snare event counted once** | **0.43** | **0.69 / 0.37** | **0.727** |

The check stops 5 frames before the cycle report: stage D decides an event 2 frames after its frame, so a check up to the report missed events there or counted one hit twice (found in #501's review; that first form read 0.731 with the lock on for 0.50).

The fold's lock stays on the gated kicks. **On the chips** (the merged build, job 77711ca8dfd2, scoring run 49280457304): the lock is on 0.46 and 0.45 of the time (nRF52840, S3), and its validity is +0.157 and +0.120, against +0.051 and +0.075 before. The predictions repeat the trial's (+0.006 and −0.001), so the gain held in a second job. This job is the baseline for the next change.

### What limits K_snare now (2026-12-14): the cycle's length, not the hits

> **Read with the next section.** The pattern lock isn't comparable across cycle lengths: the same predictions score higher on longer cycles. The rows below that compare cycles of different lengths (the human grid, the true 2-beat cycle, the cycle multiples, the period filters) lean toward the longer ones. The next section re-scores the main ones on common windows; the conclusions there replace these where they differ.

Everything here is the host on the chips' mic recordings, 18 tracks, the mean of both chips: a screen and a diagnosis, nothing adopted. Today's K_snare reads 0.322 there and the fold 0.226.

**A better hit detector isn't the way.** The refit for "a kick or a snare" lost because its cut-off, chosen by hit F, floods steady tracks: on techno-minimal-01 4.7 events a second instead of 1.0, precision 0.43 instead of 0.80. With each track's cut-off chosen by the pattern lock of the other 17 (0.6 to 0.8), it gains +0.012 on the nRF52840 and +0.003 on the S3, under the rule's +0.02: not adopted. The same choice for today's snare score finds nothing better than 0.05.

**Perfect hits would score 0.405.** That is K's rule on the human kicks and snares, at the tracker's own cycles. So better events can add at most about 0.08.

**Longer cycles aren't the way either.** The same rule over 1, 2, 3 and 4 of the tracker's cycles: 0.322, 0.291, 0.266, 0.244 on the snare score's events. The best multiple per track in hindsight is 0.342. This agrees with the cycle choice's removal (#402), now with better events.

**The tracker's cycle is often not a whole number of beats.** The same rule on the human beat grid, cycles of 1, 2 and 4 beats:

| events | the tracker's cycles | 1 beat | 2 beats | 4 beats |
|---|---|---|---|---|
| the snare score's | 0.322 | 0.368 | 0.379 | 0.371 |
| human hits | 0.405 | 0.444 | 0.489 | 0.566 |

On 5 tracks at least half of the tracker's cycles are none of ½, 1, 2 or 4 beats (within 4%). A pattern can't repeat on them. Counted over the scored stretch, from 10 s after the music starts; "beat known" is the fourth row of the next table:

| track | cycles off | K_snare now | the tracker, beat known | on the true 2-beat cycle |
|---|---|---|---|---|
| dnb-energetic-breakbeat | 0.98 | −0.01 | 0.19 | 0.43 |
| breakbeat-background | 0.90 | 0.18 | 0.34 | 0.41 |
| edm-trap-electro | 0.70 | 0.20 | 0.34 | 0.28 |
| amapiano-vibez | 0.54 | 0.16 | 0.22 | 0.24 |
| garage-uk-2step | 0.51 | 0.19 | 0.27 | 0.35 |
| mean of the 5 | | 0.14 | 0.27 | 0.34 |

dnb-liquid-jungle (0.45), breakbeat-drive (0.37), techno-machine-drum (0.32) and dubstep-edm-halftime (0.23) follow; the other 9 are at 0.12 or less. Over the 18 tracks the share off and K_snare's pattern lock correlate at −0.65.

- **What it could give:** about +0.055 over all 18 tracks if those five had the true 2-beat cycle. That is an upper limit: the grid is the labels'.
- **The steady tracks don't want it:** techno-minimal-01, techno-minimal-emotion, trance-goa and trance-infected score higher on the tracker's one-beat cycle than on the true 2-beat one.
- **This isn't about octaves.** A pattern folds the same at any multiple of its period. 1.5 beats (most of breakbeat-background's cycles) and 1.78 beats (dnb-energetic's) aren't multiples.

**The period lock doesn't fix it.** The harness's period filter (§4.5, `period_whatif.py`) with K_snare read on each re-run's own cycles. The rule, set before the numbers: at least +0.02 averaged over the chips, and neither chip down.

| the tracker's candidates kept to | nRF52840 | S3 | both, 95% interval |
|---|---|---|---|
| S1's lock's family | +0.003 | −0.000 | +0.002 [−0.006, +0.009] |
| S1's lock's own multiple | +0.004 | +0.006 | +0.005 [−0.006, +0.016] |
| S2's kick+snare vote's family | −0.022 | −0.022 | −0.022 [−0.046, −0.004] |
| the true beat's family (from the labels, a ceiling) | +0.035 | +0.042 | +0.039 [+0.011, +0.071] |

- None of the three meets the rule: not adopted.
- **S1 locks onto the wrong family where it matters:** on breakbeat-background and dnb-energetic 0.90 and 0.99 of the cycles are still off with it. It settles on what the tracker decides most often, and there that is the wrong period.
- **The right period is usually among the tracker's candidates:** with the filter told the beat, the share off falls to 0.09 or less on all tracks but dnb-liquid (0.25) and dnb-energetic (0.43). So the choice among them is what fails, and choosing better is worth at most about 0.04.

**The events' own repetition doesn't choose better either.** A what-if, same rule (+0.02, neither chip down). At each decision every candidate period is scored by the snare score's events of the last 792 frames: the share with an event one period earlier (±3 frames), against chance. The filter then keeps the best candidate's family.

| the filter is given | nRF52840 | S3 | both, 95% interval |
|---|---|---|---|
| the best-repeating candidate | −0.012 | −0.003 | −0.008 [−0.045, +0.030] |
| the same, gated kicks added to the events | −0.043 | −0.048 | −0.045 [−0.096, +0.002] |
| the best-repeating, only where it beats the tracker's pick by a margin (0.3 or 0.4, chosen per track on the other 17) | −0.003 | +0.010 | +0.003 [−0.019, +0.024] |

- **It helps where the pick is wrong:** edm-trap +0.14, garage +0.09, dnb-energetic +0.09, breakbeat-background +0.08, amapiano +0.04 (the first row, mean of both chips).
- **It costs as much where the pick is right:** trance-goa and techno-minimal-01 −0.15, trance-infected −0.14.
- **No margin separates the two.** Where the pick is right, another candidate still repeats better by 0.34 (techno-minimal-01) to 0.53 (techno-dub-groove) at the median, as much as on many of the wrong picks (0.35 to 0.59 on the five tracks above).
- The margin rule was thought of after seeing the first row, so on these same tracks. It failed anyway.

Five ways to choose the period have now missed the rule. It isn't tried further without new evidence about the period.

### Recall and a bar-long memory, together (2026-12-14, a second capture)

A new capture on the merged build (job 36b085584f82, both chips, no loss) reproduces the first: K_snare 0.312 and 0.314, the fold 0.231 and 0.225, every grid and human row within 0.015. Host on the recordings, mean of both chips, a diagnosis: nothing is adopted.

**The score favours longer cycles.** The chance level (rot-16ths, §4.26) rotates each cycle's predictions by k of its n 16ths, k from 0 to n − 1, so it holds the real prediction 1 time in n: in 4 on a beat-long cycle, in 16 on a bar. A predictor given the coming cycle's own hits scores 0.670 on 1-beat cycles, 0.699 on 2, 0.711 on 4 and 0.703 on 8. The same predictions (the human hits folded over 4 beats) score 0.441 read a beat at a time and 0.565 read a bar at a time. **Comparisons on the same cycles are unaffected:** every chip measurement, #499, #501, and every pairing against the fold. *(Corrected 2026-12-21, §9 "The chance level's bias against bar knowledge": this is wrong. On the same beat-long cycles the per-cycle null also charges a predictor that knows the bar.)* **Comparisons across cycle lengths need common windows.** Below, every predictor's predicted times are regrouped into the human bars (16 16ths each) and scored there, whatever cycle they were made on.

**Missed hits are the loss, and only on a bar.** The chip's events are right 83% of the time but find 41% of the hits (timing spread 6.6 ms). Each kind of error repaired from the labels, on the true 4-beat cycle: no false events 0.378, right times 0.372, no missed hits 0.552 (perfect hits 0.565), against 0.366 as they are. A longer memory (the fold's reach doubled or quadrupled) adds nothing.

On common windows (the human bars):

| events | today's K_snare | true timing, a beat-long memory | true timing, a bar-long memory |
|---|---|---|---|
| the snare score's (today) | 0.327 | 0.373 | 0.366 |
| the hit score refitted on the recordings, cut-off 0.3 (held out; precision 0.72, recall 0.69) | | 0.315 | 0.431 |
| every hit | | 0.450 | 0.565 |

- **More recall pays only with a bar-long memory, and a bar-long memory pays only with more recall.** The refitted hit score alone loses on the beat (0.315); it gains 0.10 over today's K_snare on the bar. That is why it lost when screened alone on the tracker's cycles (the section above).
- **The steady tracks are the exception:** on techno-minimal-01, -emotion, trance-goa and trance-infected today's sparse events on the beat (0.63–0.71) beat any bar (0.35–0.48).
- **Read the bar from the tracker's own cycles:** the bar-long fold at the multiple of the tracker's cycle that is 1.5–3 s long, read for each of its cycles. With the refitted score: 0.345 label-free, 0.384 when the tracker is told the beat's family, against 0.431 on the true bar.
- **The tracker's period is precise enough for a bar:** fractional, with a median error of 0.0001–0.0005 in the beat's family (at most 0.06 frames over a bar). ~~Reading a bar-long fold one cycle at a time costs only where a hit a few ms early wraps to the fold's end: read as times, with 50 ms of margin, every hit scores 0.572 per beat against 0.565 per bar.~~ Withdrawn: that reading leaked (next section).

So the open part was the cycle's family again (0.345 → 0.384), now with events that pay for a bar. The next section tries it.

### The hit score's soft fold (2026-12-14)

Host on the second capture's recordings (job 36b085584f82), mean of both chips, scored on common windows (the human bars) unless stated. Every rule below was set before its numbers.

**A beat-or-bar chooser misses.** At each tracker cycle, both A (K_snare's beat fold of today's snare events, 0.327) and B (a bar-long fold of the refitted hit score's events at cut-off 0.3) predicted the coming cycle. Each was checked when its cycle ended against the hit events in it (label-free), and the choice switched on a lead of 0.05 held for 4.5 s (the cycle choice's settings, §4.24). Rule: +0.03 over A on both chips' mean. Result **0.333, +0.006: not met.** In hindsight a per-track choice is worth 0.400. The check was against B's own events, so it favoured B: on trance-infected it chose B for 90% of the time, where A scores 0.71 and B 0.35.

**No choice is needed: fold the hit score itself.** Instead of events at a cut-off, every candidate the snare score decides and scores adds its hit-score p at its frame. Nothing else in the fold changes: the fold's rule, reach, reliability blend, min-max and peak rule. The fold runs over the multiple of the tracker's cycle that is 1.5–3 s long and is read over each tracker cycle. Each track uses its held-out hit weights.

| | nRF52840 | ESP32-S3 | both, against A |
|---|---|---|---|
| A: K_snare (beat fold, today's events) | 0.328 | 0.326 | |
| **soft fold over the bar** (the candidate) | 0.369 | 0.370 | **+0.043** [−0.008, +0.090], 14 tracks up, 4 down; +0.035 without its best |
| soft fold over the beat | 0.349 | 0.345 | +0.020 |

- **The rule (+0.03 on both chips' mean, neither chip down) is met:** nRF52840 +0.041, ESP32-S3 +0.044.
- **The weights carry it.** Today's snare score folded the same way over the bar scores 0.271 (first screen): low p everywhere on the kicks it was trained to reject. The hit score over the beat gains half as much.
- **The steady tracks still lose,** on a bar as before: trance-goa −0.19, trance-infected −0.15, techno-minimal-emotion −0.10 (both chips' mean).

**A leak, found before the port.** The first screen read each cycle's predictions from 50 ms before its start, to catch hits a few ms early. But the fold's newest epoch ends at the cycle's start, so a hit in those 50 ms was in the data that predicted it. Rescored three ways under the same rule:

- with the leak (the first screen): +0.041;
- leak-free, the same window (the fold starts 50 ms earlier): +0.043, the rule's row above;
- with no margin at all: +0.045.

The leak cost nothing here, and the margin buys nothing, so the chip reads the plain cycle. **Withdrawn:** the previous section's "read as times, with 50 ms of margin, every hit scores 0.572 per beat against 0.565 per bar". That reading had the same leak. The chooser's B used it too, and the chooser missed anyway.

**Ported to C++ and gated: the rule is missed.** blinky-firmware#507 built it as the lock signal's `K_soft` (`plvariant` 4).
- **What it held:** the hit score as a second weight set on the snare score's columns, and a store of 160 candidates in 0.48 KB, with the same fold code as K_snare.
- **Tests:** unit known answers and mutants 23–27, and L3 parity of the hit p. The full CI and the hardware test passed.
- **The gate (rules set before any C++ number):** the C++ harness on the same recordings, each track built with its held-out hit weights, scored per tracker cycle as the chips are.

| per tracker cycle | nRF52840 | ESP32-S3 | both, against K_snare |
|---|---|---|---|
| K_snare | 0.312 | 0.314 | |
| K_soft (C++) | 0.341 | 0.337 | **+0.026** [−0.024, +0.073], 11 tracks up, 7 down; +0.018 without its best |
| the screen's Python soft fold on the same build's hit p | 0.340 | 0.337 | +0.026 |

- **The rule was +0.03 on both chips' mean, so there is no chip job and #507 was closed unmerged.** Its code stays on GitHub if the idea comes back.
- **The port is faithful:** the Python fold on the build's own hit p scores the same on every track, within 0.01. The gain shrinks from the screen to the gate because of the scoring windows: the human bars against the tracker's own cycles. The chips are scored on the tracker's cycles, which is why the gate uses them.
- **Who wins and who loses is unchanged.** The two breakbeats, dnb-liquid, garage and techno-machine gain 0.11–0.17. The steady tracks lose 0.05–0.20 (techno-minimal-01, techno-minimal-emotion, trance-goa, trance-infected). The best of the two per track, in hindsight, is 0.371 against K_snare's 0.313.

**Open (closed in the next section):** a label-free choice per track between K_snare and K_soft is worth up to +0.058 in hindsight. The chooser above failed because its check read one side's own events. Both variants' locks are checked against the same events (the gated kicks and stage D's), but those are K_snare's own train, so that check favours K_snare as the hit events favoured B. A check that favours neither is the open question; nothing is built until there is one.

### A check that favours neither (2026-12-15)

The open question above: a label-free choice per track between K_snare and K_soft, with a check that favours neither. Host on the same recordings and builds as the K_soft gate (#507's harness, held-out hit weights per track), scored per tracker cycle. The rule was set before any number.

**The check is symmetric: each variant is judged against the evidence it folds itself.**
- K_snare's predictions for a cycle are matched against the stage D events in it. K_soft's are matched against every scored candidate, weighted by its hit p.
- Each is matched one to one within 50 ms and chance-corrected by the same rot-16ths null as PL (the 15 rotations by 1/16 of the cycle).
- It is causal: a cycle is checked at the first call after it ends, with only the candidates decided by then. The sums are leaky (τ 16 s).
- The choice uses the cycle choice's settings (§4.24), as the beat-or-bar chooser did: start on K_snare, switch on a lead of 0.05 held for 4.5 s. Nothing was tuned.
- **Rule:** +0.03 over K_snare on both chips' mean, neither chip down.

| per tracker cycle | nRF52840 | ESP32-S3 | both, against K_snare |
|---|---|---|---|
| K_snare | 0.312 | 0.314 | |
| K_soft alone (the gate's row, reproduced) | 0.341 | 0.337 | +0.026 [−0.024, +0.073], 11 up, 7 down |
| **the choice, each checked on its own evidence** (the candidate) | 0.344 | 0.335 | **+0.027** [+0.001, +0.054], 9 up, 8 down; +0.020 without its best |
| diagnostic: the chip's own lock flags as the check | 0.336 | 0.326 | +0.018 |
| diagnostic: every scored candidate, weight 1, for both | 0.343 | 0.327 | +0.022 |
| the better of the two per track and chip, in hindsight | | | 0.370 |

- **The rule is missed** (+0.027 against +0.03), so nothing goes to the chip, and **K_snare stays the lock signal.**
- **The check points the right way.** On the 25 track-chip pairs where the two variants differ by at least 0.03, it spends most of the time on the better one on 18 (0.85 weighted by the gap). It keeps the steady tracks on K_snare (trance-infected, trance-goa, techno-minimal-emotion) and the breakbeats on K_soft. Switching itself costs nothing: 0.002 against a mix of the two at the shares chosen, with a median of 0.5 switches a minute.
- **Why it still misses:** its gain over K_snare is the same as K_soft's alone. On some tracks it splits its time between the two (amapiano, garage, techno-dub) and earns about their average. On a few it holds the worse one: dnb-liquid on the ESP32-S3 (−0.11), and techno-minimal-01 on both chips.

**The K_snare/K_soft choice is closed: K_snare stays.** The capture's mic recordings (36b085584f82), kept for this question, are deleted.

### The pattern lock signal against the chip's fold, again (2026-12-15; §4.27): within noise, the proposal stays

§4.27's deciding run, repeated. The 2026-12-11 run (above) was made while both mics clipped (§9, "The box played too loud"), and K_snare has changed since: the snare cut-off went to 0.05 (#499), and its kick events came out (#501). The rules are §4.27's pre-registered rows, unchanged, and were noted before the job.
- **Run:** box job `cf06099820de`, staging df534c48 (the last firmware change; staging differs since only in docs and the scorer), the 18 complete reviews, each played twice per `plvariant` (4 variants), both chips: 144 runs, all played and published.
- **Scored by** `chip-pattern-lock.yml` run 49652388432 (staging 9e012344; its 417 tests passed first), with #512's scorer: the S3 lost 2 cycle records, their spans were skipped, and no run was dropped. The nRF52840 lost none.
- **This is a second look at the same 18 tracks.** Both of K_snare's changes since 12-11 were adopted on chip jobs on these tracks. The captures are fresh, but the music isn't.

**The fold row (primary):** PL at h = 1, K_snare minus the chip's fold on the same runs, paired by track, Holm over the 4 variants per reading.

| chip | PL_f − fold | PL_u − fold | Holm f / u | up / down | without its top track | reading |
|---|---|---|---|---|---|---|
| nRF52840 | +0.082 [−0.011, +0.191] | +0.074 [−0.020, +0.185] | 0.65 / 0.73 | 12 / 6 | +0.050 | within noise |
| ESP32-S3 | +0.091 [−0.004, +0.200] | +0.085 [−0.012, +0.195] | 0.46 / 0.59 | 11 / 7 | +0.062 | within noise |

- **K, K_freeze and K_hold** are within noise of the fold on both chips (−0.038 to +0.001), all below K_snare.
- **The top track on both chips is techno-minimal-01** (+0.62 and +0.60). The worst are techno-deep-ambience, techno-dub-groove and afrobeat (−0.10 to −0.21).
- **Own PL above chance at h = 1:** K_snare +0.319 (nRF52840) and +0.328 (S3), the fold +0.236 and +0.237. Against 12-11, K_snare's own PL rose by about 0.06–0.10 and the fold's by up to 0.05, with the level fixed (§9, "The box played too loud").
- **Secondary, h = 2 and 4:** K_snare +0.093 to +0.099 over the fold on both chips; no q below 0.41.
- **Validity of K_snare's lock:** +0.109 on the nRF52840 (p 0.11) and +0.133 on the S3 (p 0.001).

**The phase 4 proposal's conditions, for K_snare:**
- 1, the fold row reads gain: **not met on either chip** (within noise).
- 2, spread within the fold's + 0.01: met on the nRF52840 (0.031 against 0.024 + 0.01), not on the S3 (0.032 against 0.020 + 0.01).
- 3, flips within the fold's + 1 per minute: met on both.
- 4, not read: condition 1 already fails.

**The proposal doesn't go to the owner, and the LEDs don't read the signal.** K_snare stays the best variant on both chips, about +0.08 to +0.09 over the fold on the mean. With 18 tracks and Holm over 4 variants, a lead of that size, carried most by one track, isn't decided. More varied reviewed tracks (§10 item 8, the owner's) would test it more fairly than another run on these 18.

### Where in time the lock is lost (2026-12-15; owner: "investigate and test system interactions")

Every row so far was a whole-track mean. This one asks which system states the loss sits in. Data: the cycle records of job `cf06099820de` (K_snare and the chip's fold on the same runs, both chips, 18 tracks), the merged scorer's 4 s windows at h = 1, micro PL_f. The states and the rule were set before any number. A state is worth a design when removing its windows adds at least +0.03 on both chips' mean and the gain shows on at least 10 of 18 tracks.

| windows | share | K_snare PL (nRF52840 / ESP32-S3) | removing them adds (K_snare / fold) |
|---|---|---|---|
| all | 1 | 0.319 / 0.328 | |
| a cycle off the beat's family (not ½, 1, 2 or 4 beats within 4%) | 0.38 | 0.146 / 0.146 | +0.056 / +0.064 |
| within 4 s of a period switch (> 4% between cycles) | 0.50 | 0.191 / 0.219 | +0.028 / +0.052 |
| the signal unlocked | 0.55 | 0.228 / 0.246 | +0.018 / +0.044 |
| 15 s after a label break or the warm-up | 0.23 | 0.318 / 0.312 | +0.002 / 0.000 |
| none of the four (steady) | 0.25 | 0.431 / 0.453 | |

- **No learning or re-lock loss.** After breaks, and by age (0–20, 20–40 and 40+ s), the PL is the same.
- **The loss is in the tracker's period, and it costs the fold as much:** a tracker-side interaction, not the signal's. Neither state meets the rule alone ("off" is up on 9 and 10 of 17 tracks per chip).
- **The period flaps on half the tracks.** `AudioTracker::acfDecide` takes each decision's best candidate with no hold, and snaps the phase on a jump of more than 10%. Switches per minute, whole run, both chips and both runs: the 8 steady tracks (afrobeat, the three trance, techno-deep, -dub, -minimal-01, -minimal-emotion) 0–7 (one run 11.7); the 10 broken-beat tracks 13.5–40 (amapiano, both breakbeats, both dnb, dubstep, trap, garage, reggaeton, techno-machine). On these the tracker moves between candidates such as 0.75, 1, 1.5 and 4 beats, about equally often within the family, into it and out of it.
- **The switch rate separates the two groups on which every earlier choice split.** K_soft and the repetition chooser win on the broken tracks and lose on the steady ones, and no margin on their own evidence told the two apart (§9, "What limits K_snare now", "A check that favours neither"). The rate is the tracker's own state, so it favours neither variant.

### The switch rate as the choice between K_snare and K_soft (2026-12-15)

**The rule (set before any number of it):**
- r = a leaky count of cycle reports whose period differs from the previous cycle's by more than 4%, decay 30 s, per minute. It is causal and the same for every variant.
- K_soft's mask while r ≥ 10 a minute, else K_snare's. The threshold is the gap in the rates above, fixed before the screen; nothing else was tuned.
- **Screen:** PR #507's C++ harness on a fresh capture of both chips' mics (`1f0aa6668b06`, no loss, kept private and deleted when this is decided), each track with hit weights refitted on it and held out (AUROC 0.88), scored per tracker cycle as the chips are.
- **Rule:** at least +0.03 over K_snare on both chips' mean, neither chip down. Then a chip form, every test layer, and a chip job with the same rule.
- **Control:** K_snare and K_soft within 0.02 of the last capture's.

| per tracker cycle | nRF52840 | ESP32-S3 | both, against K_snare |
|---|---|---|---|
| K_snare | 0.313 | 0.316 | |
| K_soft alone | 0.346 | 0.345 | +0.031 [−0.018, +0.075], 12 up, 6 down |
| **the gate at 10 a minute** (the candidate) | 0.357 | 0.355 | **+0.041 [+0.019, +0.067], 10 up, 1 down; +0.035 without its best** |
| diagnostic: the gate at 8 / 12 a minute | | | +0.045 / +0.037 |
| diagnostic: K_soft on every track whose whole-run rate is ≥ 10 (hindsight) | | | +0.049 |

- **The control is met** (last capture: K_snare 0.312/0.314, K_soft 0.341/0.337), and **the rule is met** on both chips (+0.044, +0.039).
- **The steady tracks never leave K_snare** (on K_soft 0% of the time on all 8, but 16% on trance-party's ESP32-S3 recording, −0.02 there: the one loss). The broken tracks spend 54–100% of the time on K_soft.
- Where the gate trails the hindsight row (dnb-liquid on the nRF52840 0.49 against 0.60, dnb-energetic 0.03–0.06 against 0.07–0.08), the rate starts at 0 and takes some cycles to rise.
- It doesn't depend on the threshold's value: 8 and 12 a minute give +0.045 and +0.037.

**Built for the chip as `K_gate` (`plvariant` 5, reported only; blinky_time#632 lets the box's job run it):** the rate in `PatternLockSignal::onCycle`, then K_SOFT's or K_SNARE's prediction, the lock checked as K_SNARE's; 8 B. Unit known answers (the rate, its decay, the choice report for report against both variants on the same input) and mutants 28–30. The harness's C++ K_gate on the same recordings and weights equals the screen's gate on every track and chip (largest difference 0.0000). The chip job decides with the same rule, K_gate against K_snare.

### K_gate on the chips (2026-12-15): the default

**The rule (set before the job):** job `95a4b6cd30e0` (staging df745467, both chips, every complete review, 2 runs, variants K_snare and K_gate), `chip_pattern_lock.py`'s record rows, PL_f per tracker cycle at h = 1, each track the mean of its runs. K_gate − K_snare at least +0.03 on both chips' mean, neither chip down → K_gate becomes the chips' default. One job decides.

| per tracker cycle | nRF52840 | ESP32-S3 | both |
|---|---|---|---|
| K_snare | 0.323 | 0.326 | |
| K_gate | 0.375 | 0.381 | |
| K_gate − K_snare | +0.052 (11 up, 5 down) | +0.055 (11 up, 4 down) | **+0.053 [+0.024, +0.083], 13 up, 4 down, +0.047 without its best, sign-flip p 0.004** |
| K_gate − the fold | +0.141, Holm 0.025, gain | +0.141, Holm 0.018, gain | |

- **The rule is met; K_gate is the default** (`DEFAULT_VARIANT`; the hardware checks take variant 5 since blinky_time#632). It is larger on the chips than on the host screen (+0.041).
- **The gate does what the screen said:** on the 10 broken-beat tracks it runs K_soft 67–93% of the cycles; on the 8 steady ones 0–11%. Their differences (−0.06 to +0.07) are between separate runs of what is nearly K_snare on both sides.
- **For the phase 4 proposal (§7), diagnostic only:** K_gate's row against the fold reads gain on both chips (condition 1, which K_snare missed). Conditions 2 and 3 hold on the nRF52840; on the ESP32-S3 the spread between runs is 0.038 against the fold's 0.021 (condition 2 is 0.031). That run lost 5 records against K_snare's 1. The proposal doesn't go, and the LEDs don't read the signal.
- **Next:** the spread on the ESP32-S3. Two runs per track can't separate the gate's choice flipping between runs (a rate near 10 a minute) from the records lost. **Done 2026-12-16** (below, "The ESP32-S3's spread under K_gate"): neither; it is noise the guard can't resolve.

### Holding the period under K_gate (2026-12-16; owner: "continue with the period flapping fix in the tracker")

Item 8 held the tracker's period to S1's lock and judged the fold (within noise). Since then the chips' default signal is K_gate, which reads the period's switch rate, so the hold was screened again against it. **The rule (set before any number):** item 8's hook (`--family` from the hook-off run's S1 series; filter 1 = S1's family, 2 = S1's own multiple), staging `bad48976`, on a fresh capture of both chips' mics (`b6d11a11ba31`, no loss, kept private and deleted when decided), K_gate's PL per tracker cycle at its own cycles, held minus today's. A row passes at +0.03 on both chips' mean with neither chip down; a pass would have built the hold on the chip behind a setting, for a chip job to decide. The screen's own tests passed first (the hook at mode 0 gives today's numbers exactly; mode 1 cuts garage-uk-2step's flips from 117 to 36 a minute).

| period | fold | K_snare | K_gate (nRF52840 / ESP32-S3) | K_gate − today, both | family flips / period jumps per min | K_gate on K_soft |
|---|---|---|---|---|---|---|
| today | 0.224 / 0.236 | 0.319 / 0.330 | 0.368 / 0.374 | | 35 / 46 | 36% |
| S1's family | 0.225 / 0.233 | 0.319 / 0.326 | 0.356 / 0.368 | −0.009 [−0.024, +0.004], 8 up, 7 down, Holm 0.28 | 13 / 35 | 30% |
| S1's multiple | 0.216 / 0.228 | 0.313 / 0.329 | 0.320 / 0.341 | **−0.040 [−0.064, −0.019], 2 up, 15 down, Holm 0.001** | 12 / 17 | 13% |

- **Neither row passes; holding at S1's multiple loses.** The hold isn't built.
- **A steadier period doesn't make anything lock in better:** the fold and K_snare are flat under both holds, as in item 8. The flapping marks the tracks that are hard to fold; it doesn't make them hard. The low PL in the windows after a switch ("Where in time the lock is lost") is the same tracks, not the switches' cost.
- **The hold takes K_gate's cue away:** with fewer switches the gate reads K_soft less (36% → 30% → 13%), and K_soft is what carried the broken-beat tracks.
- Where the period sits off the beat's family (38% of the windows, PL 0.15) is the larger loss, and a hold keeps whatever family it has: the family has to come from evidence other than today's decisions (item 8's reading too).

### The ESP32-S3's spread under K_gate (2026-12-16; exploratory, read after the job's numbers, decides nothing)

**The question:** K_gate's ESP32-S3 spread between runs (0.038) failed §7's condition 2 (the fold's 0.021 + 0.01) in job `95a4b6cd30e0`. Was it the gate's choice flipping between runs, the 5 records lost, or noise? The job's records were rescored on the build host at staging 53a46ebb (the scorer's own numbers), and the gate's state was rebuilt per run from the records' periods with the chip's rule.

| spread between runs (mean over tracks of \|run 1 − run 2\|, PL_f at h = 1) | nRF52840 | ESP32-S3 |
|---|---|---|
| the fold in the K_snare runs / in the K_gate runs (the same code) | 0.014 / 0.032 | 0.024 / 0.021 |
| the same fold, one set of runs minus the other | −0.017 [−0.031, −0.006] | +0.004 [−0.008, +0.018] |
| K_snare: spread; condition 2 against its runs' fold | 0.028, **not met** | 0.030, met |
| K_gate: spread; condition 2 against its runs' fold | 0.036, met | 0.038, **not met** |
| K_gate on the 8 steady tracks (K_snare's rule 85–100% of cycles) / K_snare there | 0.029 / 0.029 | **0.045 / 0.017** |
| K_gate on the 10 broken-beat tracks (K_soft 52–96%) / K_snare there | 0.041 / 0.026 | 0.033 / 0.041 |
| minus the fold pooled over all 4 runs (mean pairwise): K_snare / K_gate | +0.006 / +0.014 [+0.004, +0.024] | +0.008 / +0.016 [−0.000, +0.034] |

- **Condition 2 can't be read at its tolerance with two runs a track.** Its reference, the fold's spread in the same runs, moves 0.017 between two sets of runs of identical code, more than the guard's 0.01. In this job K_snare fails it on the nRF52840 and K_gate on the ESP32-S3.
- **The ESP32-S3's excess is on the steady tracks, where K_gate runs K_snare's rule:** 0.045 against K_snare's 0.017 on the same code (trance-goa-mantra 0.066 at 0% K_soft in both runs). Where the gate's own choice is in force, its spread is below K_snare's. The nRF52840 is the other way round. Over both chips on the broken-beat tracks it is 0.037 against 0.034.
- **Not the gate flipping, not the records lost:** the K_soft share differs by more than 0.1 between runs on 2 tracks on the ESP32-S3 and 6 on the nRF52840, not where the spread is. The lost records cover under 1 s each.
- **The rest of the repeatability holds:** the predicted hits agree between runs as often as K_snare's or more (0.646 / 0.655 against 0.629 / 0.649, ESP32-S3 / nRF52840). The lock flag agrees less (0.744 / 0.732 against 0.795 / 0.778), but K_gate is locked more of the time (0.51 against 0.42). Its validity holds on both chips (+0.193 / +0.114, sign-flip p ≤ 0.003).
- **Nothing to build:** nothing shows the gate making the signal less repeatable. K_gate may add about 0.01 over the pooled fold on both chips, which two runs can't settle. **Before the next chip job that reads condition 2,** set a reading the data can resolve (more runs a track, or the pooled fold with an interval), before its numbers.

### Sub-bass kicks under the picker (2026-12-16; exploratory, decides nothing): bounded out, not designed

**The question:** dubstep-edm-halftime and edm-trap-electro have the lowest pattern lock on both chips (K_gate 0.00 / −0.02 and 0.24 / 0.27, ESP32-S3 / nRF52840), and the chips pick only 0.45–0.63 of their kicks (job `95a4b6cd30e0`). Is it the input, and is it worth a design?

**Why the kicks are missed** (host harness on clean audio, staging 14e99aee, `--frame-features`; each human kick after 10 s, per band the flux at the kick over that band's own level between the hits):

| track | picked (±50 ms) | SuperFlux at the kick / between | 62–312 Hz | 875 Hz and up |
|---|---|---|---|---|
| dubstep-edm-halftime | 0.85 | 7.4 / 1.75 | 22–31× | 3–7× |
| edm-trap-electro | 0.72 | 8.1 / 1.95 | 45–50× | 3–6× |
| dnb-energetic-breakbeat | 0.99 | 14.9 / 1.74 | 26–38× | 4–17× |
| trance-goa-mantra | 1.00 | 35.3 / 1.57 | 48–55× | 14–42× |

- **The kicks are strong but narrow:** sub-bass with no click. SuperFlux sums all 50 mel bands, so they reach about a fifth of a broadband kick's value and sit near the picker's floor (`OnsetPeakLevel::DELTA_MIN` 4.5 above a mean of about 2). Through the box's speaker and the mics the low end is weaker still.
- **The bound rules it out:** perfect human hits at the tracker's own cycles score 0.08 on dubstep (the snare score 0.01) and 0.38 on trap (0.20), from "What limits K_snare now". Both tracks with perfect hits add at most +0.014 to the 18-track mean, under the +0.03 every recent rule asked for, before any loss elsewhere. On the true 2-beat cycle dubstep reaches 0.31: its limit is the tracker's cycle, not the hits.
- **A narrow-band kick ODF would also bring back the bass-note problem** (the kick events' precision 0.24; #492, #501). Not designed.
- **What is left for the pattern lock is the tracker's cycle:** perfect hits score 0.405 at its cycles and 0.566 on a true 4-beat bar. Five period choosers and the hold have missed; it stays closed without new evidence about the period.

### Trap, the period decision against the literature, and the lag-20 edge (2026-12-21; host screens, the chips' recordings)

Owner, 2026-12-21: "keep investigating trap. marking the hits correctly is less important than consistancy ... The north star is pattern lock, NOT onset type. continue improving, testing, and fixing the pattern detection. be sure to carefully review all imlementations and compare our implementations to the literature and research to find flaws."

**Trap's period.**
- On clean audio, 27% of edm-trap-electro's decisions fall outside the beat family. The winner is always source 2's (mic level) ×1 candidate at 34 frames, 1.26 beats.
- On the chips (job `95a4b6cd30e0`), trap's cycles sit mostly at 20–21 frames, 0.75 beat (the dotted eighth). 0.37–0.76 of each run is outside the family.
- Trap's snares repeat at 1.5 / 1.25 / 1.25 beats, so a 1.25-beat lag is a real repetition of the hits, not noise.
- Pass 2's decomposition: the off-family winners beat the in-family 54 frames on the tempo prior (+0.475 in log score), while the fold contrast favours 54 (−0.44).

**A comb-filtered beat peak (Davies & Plumbley 2007).** A beat lag scored on the sum of its multiples.
- It fixes trap's period: off-family 27% → 1%. Source 2's in-family best lag rises 0.09 → 0.97.
- It lost K_gate 0.03–0.04 on the 18 tracks (both forms), because the steady period turns off K_gate's K_soft half.
  - Trap: K_snare 0.056 → 0.075 and the fold 0.086 → 0.139, but K_gate 0.168 → 0.076.
  - dnb-liquid-jungle collapses (the comb picks 29 frames).
- The period and K_gate's switch cue are entangled; a better period is not a drop-in. Not built.

**A review of the period decision against the literature** (Ellis 2007, Davies & Plumbley 2007, Percival & Tzanetakis 2014, Böck et al. 2015). The findings:
- The derived family is handicapped against its ×1 parent.
- The 120 BPM prior is applied to period/multiplier, which favours 1.5- and 1.75-beat lags on fast tracks.
- The sources' scales differ about 20×, so the dedupe depends on slot order and source.
- Sources 1 and 2 are level envelopes, not onset strength.
- **The peak detector at lag 20 starts from zeros** (verified): the falling flank of any peak below 20 enters the top 5 as a beat peak at 20. That happened about 3,000 times on techno-machine-drum's decisions, 1,119 on amapiano and 834 on afrobeat.

Each finding was screened as a toggle on clean audio (host, −20 dB, bar null, rules set first: mean ≥ +0.02 with at most 3 tracks down by more than 0.05):

| toggle | K_gate_bar | K_snare_bar |
|---|---|---|
| lag-20 seed (r(16), r(18)) | +0.004 | +0.004 |
| no tempo prior | +0.011 | +0.014 |
| prior width 1.4 | +0.007 | +0.009 |
| sources scaled to unit variance | +0.004 | +0.015 |
| no √m penalty on derived | +0.000 | +0.003 |
| all four ("P") | +0.024 | +0.025 |
| P + no reliability blend in the fold ("PB") | +0.029 | +0.020 |

**On the chips' own recordings** (capture `437f7bee0641`, both chips, 18 tracks; screened on the host, then deleted). The control was met: base K_gate 0.360 / 0.360 against the chip job's 0.381 / 0.375. Rules required ≥ +0.03, the mean of both chips, neither chip down:
- P: K_gate_bar +0.009. Missed.
- PB: +0.021 (S3 +0.014, nRF +0.028). Missed.
- K_soft as the default instead of K_gate: K_soft_bar − K_gate_bar +0.015. Missed.

None is adopted.

**What is adopted.** The lag-20 seed, as a bug fix that costs nothing (its rule): the detector starts from r(16) and r(18). On the recordings it read K_gate_bar −0.002 (S3 −0.003, nRF −0.001) and K_snare_bar +0.002, with no track down by more than 0.05.
- `acf_reference.h` has the same fix, plus a named wrong variant.
- `test_acf_peak_lag` case 6: an 18.4-frame smeared train has no beat peak at 19–21. The from-zeros variant reports one at 20 (0.45).
- A3's breakdown (§4.6's note on S3's remap): the break's last decision was this flank, source 1's lag 20 × 3 = 60 (2.05 beats). It is now the true 3-beat cycle, 87 frames. K_freeze's entry tests had passed on the artifact: its 60-frame cycle put three predictions in the entry's beat, one 32 ms from it. With 87 frames against 87.9, the frozen fold drifts over the 15 s gap and predicts the return 192 ms early. The memory holds (K predicts nothing there) and the grid doesn't. The two tests now ask for the entry's beat, not 50 ms. The lock's asserts are unchanged and pass.

**Where the lock fails on the chips (job `95a4b6cd30e0`, bar null).** Trap is now mid-pack (K_gate 0.24 / 0.28 against the fold's 0.11 / 0.16). The lowest two on both chips:
- dubstep-edm-halftime: K_gate ≈ 0.
- dnb-energetic-breakbeat: 0.08–0.09.

On dubstep (180 BPM grid, beat 20.83 frames), 65% of decisions sit at 22 frames. That is source 2's broad level hump (r(22) 0.306, r(41) < 0), not the beat. It takes pass 1's slot from source 0's true 21 (r 0.308, whose strength comes from the step-2 grid's parabola, about 0.24). The screens below were exploratory, on clean audio, against K_gate_bar:

| change | K_gate_bar | dubstep off-family |
|---|---|---|
| a peak's strength = r at its exact lag | +0.006 | 0.65 → 0.70 |
| the 10% merge within a source only | +0.012 (fold −0.046) | 0.76 |
| both | +0.014 | 0.79 |
| pass 1 without source 2 (mic level) | −0.101 | 0.56 |
| pass 1 without sources 1 and 2 | −0.061 | 0.55 |

The level source carries the period on most tracks. Without it, dubstep (+0.13) and dnb-energetic (+0.10) gain, but the mean falls far. Every principled change to the period decision screened on 2026-12-21 traded tracks against each other, and none moved the mean by +0.02. The decision looks near a local optimum for this candidate set.

**Checked and not built.**
- The switch rate's zero start: real only at boot. The count is reset only there, and in a set it carries the previous track's 30 s.
- The trim's tie rule, which drops the newest tied epoch first: K_gate_bar −0.002.
- The scorer's look-back: a cycle starts about 1 frame before its report, and the fold's epochs are whole periods before it (mutant 8). There is no peek.

**The lock's sub-frame spread.** Each variant was run at frame shifts 0, ±0.25 and ±0.5 on clean audio. The range of PL_f across the shifts on a track:
- the fold: 0.033;
- K_snare: 0.052;
- K_gate: 0.054 (max 0.133).

Replaying stage D's shift-0 events into the shifted runs widens it rather than narrowing it (K_gate 0.079). The spread is the whole system's sensitivity to small timing changes, not stage D's flips. Per-track differences under about 0.05 from one run are inside it; means over 18 tracks are not.

**Also measured, not yet built.**
- Stage D's event flips with the frame phase (sample shifts 0 / 64 / 128 / 192, clean audio): a candidate is present at 0.94 of the human kicks and snares and flips at 0.03, but the event flips at 0.19 (up to 0.33).
  - Its features read the hop = window 16 ms Hamming frame, not the overlapped onset STFT (512 points, hop 128) that already exists.
  - A held-out refit on the overlapped frames would steady the events. Shelved as a consistency fix by the spread result above.

### Where the lock's run-to-run spread comes from, and the review's remaining findings (2026-12-22; host screens)

Owner, 2026-12-21: "The north star is pattern lock, NOT onset type." Consistency first: the same audio moved by a fraction of a frame moves a track's PL_f by about 0.05 (§9 "The lock's sub-frame spread"). Each test below had its rule set before its numbers. All are on clean −20 dB audio, the 18 reviews, frame shifts 0, ±0.25 and ±0.5, the bar null, and the dump's own cycles.

**Freezing the lock's inputs.** The shift-0 run recorded the pattern lock's inputs: its cycle calls (frame, back, period), the kick events and the gate's rejections, and stage D's candidates and events. Each condition replayed some of them into every shifted run at the same music time. Cycles were replayed exactly; events were rounded to the nearest frame. At shift 0 every replay equals the native run exactly. The mean range over shifts:

| replayed | K_gate | K_snare | K_soft | fold |
|---|---|---|---|---|
| nothing | 0.054 | 0.052 | 0.046 | 0.033 |
| the cycles | 0.060 | 0.051 | 0.070 | 0.033 |
| the kicks | 0.054 | 0.052 | 0.046 | 0.033 |
| kicks and stage D | 0.079 | 0.079 | 0.056 | 0.033 |
| all of them | 0.086 | 0.077 | 0.071 | 0.033 |

- The kicks change nothing. They reach only the label-free lock check, never K_snare's or K_soft's predictions.
- Freezing raises the spread. With everything frozen, the only perturbation left is each event's offset of up to half a frame against the exact cycle grid, and that alone moves techno-minimal-01 by 0.24.

**The fold's kernel.** `foldBins` reads each event by linear interpolation over one-frame bins, about 7 bins per 16th note at 128 BPM. Pattern models in the literature use coarser cells, for example 64 per bar in Krebs et al. 2013. A triangular kernel of half-width 2 or 3 frames lowers the frozen spread (0.086 → 0.072 / 0.067), but not the native one (0.054 → 0.059 / 0.060). The level at shift 0 rose slightly (K_gate 0.255 → 0.266), below the +0.03 any candidate needs. Not built.

**The chance level's own noise** (scorer review #9). Rescoring the same runs under 8 seeds of the null's draws gives a per-track SD of PL_f of about 0.006, and an SD of 0.002 for the 18-track mean. A cycle more or less re-aligns every draw after it, so across shifts this is about 7% of the spread's variance. Removed by the exact chance level, below.

**Cycles not restated** (fold/lock review #2). The tracker's partial phase corrections (gain 0.3) and its period changes between wraps restate nothing. The next cycle's start misses the previous start plus its period by more than 1/16 of a cycle at 34% of transitions, and by more than a quarter at 16%. Per track this ranges from 1% (trance-goa-mantra) to 71% (garage-uk-2step, median 11.5 frames). The scorer places every cycle's bins over its whole period, while the chip's lock check cuts them at the next start. Scoring the chip's way ("cut only") moves K_gate's lead over the fold from +0.013 to +0.008 on the bar null, and the spread not at all. Real but immaterial; the scorer is unchanged.

**Where that leaves consistency.** No single input, not the fold's frame resolution, not the null's draws and not the scorer's placement makes the spread. The prediction is a hard cut (local maxima ≥ 0.5 of a 12-epoch fold), so a bin near the cut flips under any perturbation and stays flipped for cycles. Per-track differences under about 0.05 from one run are noise; 18-track means (SD about 0.005) carry the decisions.

**K_soft's two predictions in one match window** (fold/lock review #8). K_soft ran the one-per-window rule on the bar's circle, then clamped the bar's next downbeat (a fraction of a frame before the period) onto the cycle's last bin, one frame from bin 0 across the wrap. This happened in 236 of 2,499 cycles (9.4%), every one across the wrap. Fixed here: the rule runs again on the cycle's circle, with mutant 31 and `testSoftWrap`. The level effect is K_gate −0.001: the scorer and the lock check already cut each cycle's bins at the next start.

**The period decision: a veto for no repetition.** A pass-1 peak at L whose source has no positive correlation at 2L (max of r(2L−1..2L+1) ≤ 0) was skipped. K_gate_bar −0.023: dnb-liquid-jungle's true beat was vetoed (0.557 → 0.114), dnb-energetic gained 0.07, and dubstep was unchanged, because source 2's 22-frame peak repeats at 43–45 at most decisions. Not built. Add it to the period screens of 2026-12-21: none moved the mean by +0.02.

**Checked, nothing to change.**
- The lock check reads kicks before the gate decides (fold/lock review #7): only without stage D's events (`LATE` 0). That is the fold reference and K, K_freeze and K_hold, and only their label-free lock flag. K_snare, K_soft and K_gate wait `LATE` (5) frames, more than the gate's 4.
- The picker fires on the first step above the threshold that is at least every recent step (front-end review #5). That is Böck et al. 2012's online setting (madmom's `online=True`: no post-max). The comment "this step is the peak" overstates it.
- The minimum gap is `> W5` steps, which is 40 ms at two steps a frame, not the 32 ms the comment gives (front-end review #7; Böck's online value is 30 ms). It matters only for hits closer than 40 ms.

### The bar candidates' own evidence (2026-12-22; a tempo-ACF fix, host gates passed, three scenario failures open)

Three re-reads came before it, each with its rule set before its numbers (host harness, clean audio, the 18 reviews, exact chance levels, micro PL_f from 10 s).

**The cycle is still the limit, on the bar null.** "The cycle is the limit" had compared cycle lengths under rot-16ths, which charges bar knowledge (the section below). Re-read with K_snare's fold on the bar null:

| K_snare PL_f | tracker cycles | true 1 beat | 2 beats | 4 beats |
|---|---|---|---|---|
| native stage D events | 0.234 | 0.293 | 0.304 | 0.335 |
| the human kicks and snares | 0.390 | 0.456 | 0.488 | 0.569 |

- Human hits at 4 beats minus at the tracker's cycles: +0.179, against a pre-set +0.05. The verdict stands.
- Today's events on the labels' true cycles gain +0.06 to +0.10. This is an upper bound on what a right period gives, since the grid is the labels'. The gain is on the off-period tracks (dnb-energetic, dubstep, breakbeat-bg, garage); no one cycle length is best everywhere.

**The hi-hat tatum filter (§4.16) on the pattern lock: a miss, and why.** The harness's `--tatum-filter` what-if was judged on T3 only. On K_gate (bar null), H2 gains +0.011 [+0.003, +0.019], with none down. That is below +0.03.
- It helps where the tatum is present (techno-machine +0.049, amapiano +0.048, dnb-liquid +0.042).
- It is absent on the off-period tracks (trap and breakbeat-bg 0.00 of frames, dubstep and techno-dub 0.02).
- Two causes:
  - Trap and techno-dub have a strong 16th pulse but always fail harmonic support. Their 2τ or 4τ falls between integer lags, the peak splits across the two (trap at 13.48: 0.20 and 0.22), and the max-of-three read sees half of it. On a synthetic 16th pulse at 120–180 BPM, presence runs from 0.00 to 0.93 on the multiples' sub-frame fraction alone. That is a flaw in `tatum_ref.supported` and the C++ what-if, both test-only; nothing is built.
  - Dubstep, breakbeat-bg and reggaeton have no high-band pulse to read.

**The flaw in the tempo ACF.** The same question asked of the tempo ACF found a defect on a known answer.
- A clean synthetic breakbeat: kicks on 16ths 0, 6 and 10, snares on 4 and 12, 8th hats, 120–180 BPM.
- Staging's decision is in the beat's family (×1, ×2 or ×4 within 4%, after 15 s) on 15.5% of decisions. It holds 1.5 beats, where the pattern never repeats. Four-on-the-floor scores 100%.
- The candidate dump at 127 BPM showed two rules behind it:
  - **An ordinary ×m candidate carried its parent beat peak's strength** (0.502 at the nominal 4 × 30 = 120), never the ACF at its own lag. The bar's own peak is 0.90 at 118.
  - **A same-source ordinary candidate within 10% always suppressed a syncopation-derived bar** (#166 kept this "deliberately" for phase lock, the visual target before the pattern lock). The derived bar is the one that uses its own lag's ACF.
- The bar's nominal lag is quantized (an integer beat lag × m, or a derived beat rounded before the bar multiplier), so it misses a fractional bar by up to 2 frames.

**The change** (`AudioTracker::acfSnapshot`, mirrored in `tests/tracker/acf_reference.h`). It replaces both rules:
- Every multiplied (m > 1) and derived candidate sits at its source's largest unbiased normalized ACF within 2 frames of its nominal lag, and that value is its strength. The 2 frames are the quantization bound, not a fitted constant. Each metrical level's period comes from its own periodicity (Klapuri, Eronen & Astola 2006).
- One dedupe rule for same-source candidates within 10%, ordinary or derived: the higher own-lag ACF stays. The derived-versus-derived rule of plan 11 is the same rule. At the same lag it is the same candidate, and the first stays.
- Candidates are generated from the beat peaks strongest first. The top-5 array's slot order was whichever slot held the weakest peak when a new one arrived, and the dedupe keeps the first candidate it meets. A rounding-level difference reordered it on trap and changed the decision (54 × 2 = 108 against 34 × 3 = 102).
- Cost: at most 5 table reads per bar-level candidate, from the incremental ACF tables.

**Gate 1** (synthetic, label-free; 120–180 BPM by 1, two seeds; in-family share). Pre-set: breakbeat and backbeat each +0.20, four-on-the-floor ≥ 0.99, half-time down ≤ 0.05.

| variant | breakbeat | backbeat | four | half-time | verdict |
|---|---|---|---|---|---|
| staging | 0.155 | 0.462 | 1.000 | 0.957 | |
| own-lag strength only | 0.203 | 0.637 | 1.000 | 0.957 | miss |
| one dedupe rule only | 0.404 | 0.654 | 1.000 | 0.967 | miss (backbeat +0.192) |
| both | 0.404 | 0.654 | 1.000 | 0.946 | miss |
| own peak (the scratch toggle) | 0.584 | 0.873 | 1.000 | 0.995 | pass |
| **own peak, final (peaks strongest first)** | **0.569** | **0.868** | **1.000** | **1.000** | **pass** |

The first three missed because the bar sat on its quantized lag: bars near an integer lag held the family at 0.65, others 0.16–0.41.

**Gate 2** (18 reviews, the exact bar null, from 10 s). Pre-set: K_gate ≥ +0.02 with at most 3 tracks down by more than 0.05.
- The final build: K_gate +0.023 [+0.005, +0.045], 5 tracks up by more than 0.05, none down by more: **pass**. (The scratch toggle: +0.023 [+0.006, +0.043].)
- K_snare +0.040 [+0.014, +0.069]; the fold +0.027 [+0.002, +0.055]. Rot-16ths gives the same picture.
- K_gate gains: techno-dub +0.144, garage +0.083, dnb-energetic +0.061, dubstep +0.059, trap +0.059 (its bar cycles 0.05 → 0.51 of decisions; K_snare +0.178), techno-machine +0.038.
- Losses: breakbeat-bg −0.046, reggaeton −0.030.

**Tests.**
- `test_acf_peak_lag.cpp` case 7: the breakbeat at 127 BPM. The bar candidate sits at 117–119 with its own ACF ≥ 0.85, and the decision is the bar. The wrong variant (`barOwnPeak = false`) has no candidate there and decides 1.5 beats, so it must fail.
- The sweep over 120–180 BPM is printed, not asserted: 6 of 16 tempos in the family against 4 before. Two causes remain. Pass 2 still scores the 1.5-beat peak as a beat, and a derived hypothesis can now displace the true bar (172 BPM: 2/5 of the 3.5-beat peak gives 5.5 beats at ACF 0.857, against the bar's 0.843).
- The earlier wrong variants (the rounded vertex, the first derived bar stays) are read with `barOwnPeak = false`, as they were written. The own peak alone recovers the rounded vertex's beat (a ×2 candidate finds 58.6 from a beat rounded to 30), so each variant isolates its own mechanism.
- The batch reference equals the firmware on every edm/ snapshot (`acf_equivalence.py`: 23,581 of 23,581 decisions, periodF within 1.9e-5 frames). The reference now sums lags in double: the firmware's tables are exact, and a float sum's rounding flipped a near-tie in the long-lag refinement on garage (0.3 frame).

**What CI found, and two more fixes.** The full tracker suite failed 11 scenario tests on the own-peak build. Two causes:
- *Per-level strength.* Each level carried its own ACF value, so a family's levels were ranked by how close each lag fell to a whole frame: on a 128 BPM impulse train ×3 (87.9 ≈ 88) beat the beat (29.3, split between 29 and 30). Every member of a beat's family now carries the family's best value.
- *Integer folds in pass 2.* Pass 2 folded each candidate at its integer period, so a fractional beat smeared while a near-integer multiple stayed sharp: the same bias, in the variance. Pass 2 now folds every candidate at its fractional period (`acfRefinePeriod`, the decision's refinement factored out; epoch folding at a trial period, Leahy et al. 1983, as 4g's accent fold already did).

With both: Gate 1 in-family break 0.901, backbeat 0.952, four-on-the-floor 1.000 (×3 never), half 1.000. Gate 2 K_gate +0.025 [+0.014, +0.038], 3 tracks up by more than 0.05, none down by more (worst reggaeton −0.013); K_snare +0.036 [+0.016, +0.056]. Unit cases 8 (impulse train, ×3 on the wrong variant) and 9 (isochronous sweep, ×1 at 25 of 31; integer folds 19) guard them. Two tests rested on the removed defect and were rewritten (A13h's T3 rise; the supervisor's must-fail case moved from A4 to A11).

**Three failures left, one root.** The clap kit's role verdict, A16's stream choice before its change, and A5's novelty. With fair folds, pass 2's √m penalty picks the beat where the music repeats every two beats or every bar:
- Clap kit: staging held the bar (its beat at 31 frames smeared, the bar at 125 was exact). Now it holds the beat, whose start re-anchors three times a bar because this kit's beats differ; the snare memory splits the claps across two bins at p ≈ 0.25 and predicts none.
- A15/A16: the mix repeats every two beats (bass notes on 16ths 3 and 11). Staging moved to two-beat cycles; now the bass-note bin fills every other cycle and the kick-evidence choice leaves stream 1 at 30 s.
- A5: the true 174 BPM beat and the 1.5-beat 117 BPM peak score within 2%, and the decision flaps.

√m compares a bar's extra structure with the beat's own contrast, not with noise: var(fold at mP) = var(P fold tiled) + R, and √m asks R ≥ (m − 1) var(P fold). The stronger the beat, the more a real bar is refused.

### The fractional-period fallback (2026-12-23; a tempo-ACF fix on PR #537: host re-judge passed, chip job missed on the nRF52840 by 0.003)

Step 4 of the order. #537's ordinary ×m bars fell back to the integer period on 17% of dubstep's decisions.

- **The cause** (host, an instrumented build): `ownPeak` took the largest ACF value within ±2 frames of a candidate's nominal lag, whatever it was. On dubstep 40% of those searches ended on the window's edge with the ACF still rising beyond it (breakbeat-drive 30%, dnb-energetic 21%, trap 9%): the candidate sat on the flank of another lag's peak. 193 of dubstep's 201 fallback winners were such flanks.
- **The fix:**
  - A largest value on the window's edge, as searched, with a higher value just beyond is no candidate. The window stays ±2 frames, the nominal's own precision (m times an integer beat peak; a derived bar from a rounded beat). A wider window let a derived bar reach another multiple's strong peak (a 21.4-frame train's 5 beats) and win with it.
  - Every bar-level candidate is refined at its own lag, as derived ones were. That removes the rescale from period / m, and with it the fallback.
  - Tests: `test_acf_peak_lag.cpp` cases 10 and 11. Four bar patterns at 120–180 BPM give 522 bar-level candidates: 0 on a flank and 0 fallbacks. The named wrong variants leave 13 and 9.
- **Re-judged under the new scorer** (host; the 18 reviews, exact bar null, unlabelled repeats don't-care, five sub-frame shifts; the rule set before the run): K_gate +0.022 (95% [+0.011, +0.035]), 13 of 18 tracks up, none down by more than 0.05. **It passes.**

| | staging | #537 | change (95%) |
|---|---|---|---|
| K_gate (the chips' default) | 0.270 | 0.292 | +0.022 [+0.011, +0.035] |
| K_soft | 0.315 | 0.337 | +0.023 [+0.011, +0.035] |
| K_snare | 0.251 | 0.289 | +0.037 [+0.018, +0.060] |
| fold | 0.251 | 0.273 | +0.021 [+0.006, +0.038] |
| period switches a minute, within / across families | 4.8 / 12.7 | 4.9 / 9.8 | |

- The largest gains are trap (+0.074), breakbeat-drive (+0.063), amapiano (+0.046) and garage (+0.043). Dubstep is unchanged at −0.040, though its cross-family switches rose from 14.3 to 24.4 a minute.
- **The chip job (2026-12-23): missed on the nRF52840 by 0.003.** The rule, set before the jobs: K_gate's micro PL_f against the bar null, new minus old per track, at least +0.03 on both chips. Two jobs back to back (K_gate, two runs, the 18 reviews, both chips): staging 6ce71126 (job 652baaf2c6f0, scored in run 51298268382), then this PR's 954916cd (job ccca3108e015, run 51312919982). 417 scorer tests passed before each.

| chip | staging | #537 | change (95%) | up | down by more than 0.05 |
|---|---|---|---|---|---|
| ESP32-S3 | 0.391 | 0.426 | +0.034 [+0.013, +0.058] | 13/18 | 0 |
| nRF52840 | 0.403 | 0.430 | +0.027 [+0.001, +0.056] | 12/18 | 1 |

  - The gains are where the host put them: breakbeat-drive (+0.18 nRF, +0.14 S3), breakbeat-background (+0.13, +0.08), techno-dub (+0.10, +0.13), trap (+0.04, +0.11).
  - The nRF's one loser is techno-deep-ambience, −0.101 in both runs (0.59 to 0.49). On the S3 the same track gains +0.032, and the host is flat on it. Its period decisions are the same in both builds: 84% at the 30-frame beat, with the same ×2 and ×4 stretches at the same times. Yet the nRF's own drum F there fell by 0.045 (the other tracks' changes: sd 0.015; the S3's: −0.002), and onset picking reads no tempo. A techno-deep-only pair on the chips (3 runs each, jobs ba5a8f242db6 and 50b80ae1ca66) gave the nRF 0.532 on staging and 0.531 on #537: the first job's loss was capture variance (staging's own three runs span 0.48–0.58), not #537. The miss stands by its rule: its one loser was noise, and the rule's margin (0.003) is under the two-run noise.
- **Still open:**
  - The same three scenario failures, from √m at the ×1/×2 boundary (A16, A5's novelty, the clap kit): nothing new, nothing fixed.
  - The beat counter the LEDs burst on ticks per cycle, so where the cycle is a bar the bursts move from beats to bars (trap, on half the decisions); never measured visually.

### The candidates' strength: one estimator (2026-12-23; PR #537 against the literature, a correctness fix)

The chip job missed its rule by 0.003 on the nRF52840, inside the measurement's own noise. So the owner asked for a judgement from the mechanism itself, against the literature, instead of shelving it.

**The measurement can't decide 0.003.** A track's score varies by 0.021 (nRF52840) and 0.026 (ESP32-S3) from run to run. That puts ±0.005 of noise on the 18-track mean change; a re-run moves it by about ±0.007. The mean's uncertainty is ±0.012–0.015, mostly the effect differing between tracks, which more runs don't remove. Whole jobs shift too: techno-deep-ambience on the nRF scored 0.59/0.60 in one staging job and 0.58/0.54/0.48 in another.

**#537 against the literature** (a research pass over papers and reference code, then checked here):
- **Correct:**
  - each level at its own periodicity (Klapuri, Eronen & Astola 2006);
  - folding at the trial fractional period (Leahy et al. 1983);
  - a candidate needs a local maximum within its precision (the flank rule);
  - strongest-first ordering;
  - the log-Gaussian beat prior (Ellis 2007).
- **One defect, fixed here: two ACF estimators in one comparison.**
  - Pass 1's beat strength is the biased normalised ACF (the sum over the zero lag). The bar-level own peaks were the unbiased one (divided by the overlap): 1/(1 − L/N) higher at the same periodicity, 1.18 at a 120-frame bar and 1.43 at 240.
  - No reference mixes them: Ellis 2007, librosa and madmom use the biased estimator throughout, and BTrack (Davies & Plumbley 2007) the unbiased. The unbiased estimator's noise doubles at N/2 (Bartlett 1946).
  - Within a family the strength is shared, so the mixture only tilted comparisons between families, toward derived bars.
  - **Now:** a peak is still located on the unbiased ACF, which doesn't pull peaks short. Its strength is the biased value, pass 1's estimator, and the derived-bar dedupe compares on it.
- **Small, left as is: the fractional fold's interpolation.** The newest epoch starts on a whole sample and the older ones are linearly interpolated, a fractional-delay low-pass (Laakso et al. 1996). Against an integer period that loses 2–7% of contrast for onsets 0.7–2 frames wide.
- **Pre-existing, the next question: the level rule (√m) has no noise model.**
  - Leahy's statistic judges a fold's contrast against its noise, σ²/N_eff (χ² with bins − 1 degrees of freedom; Z²ₙ and the H-test, Bachetti et al. 2021). √m equals the noise-floor ratio of an unweighted fold: reduced χ², not significance.
  - Measured on clean trains, within one family: ×2/×1 = 0.71–0.79 and ×4/×1 = 0.50–0.62 for plain beats, downbeats up to 4× louder, and kick-snare alternation. Only a downbeat alone reaches about 1. So with fair folds the bar essentially never beats its own beat.
  - Staging's bars won through unfair (integer) beat folds and inflated derived bars; #537 made the folds fair.
  - The references don't let levels compete in one argmax. Ellis 2007's TPS2/TPS3 and Davies & Plumbley's comb filter let the bar lags add to the beat's score.

**Fix 1's results:**
- Unit case 12 (with its wrong variant). Case 7's strength bound is now on the biased estimator. Case 8's wrong variant is the first build as it was, unbiased per-level strengths: with biased per-level strengths the impulse train no longer takes ×3. The breakbeat sweep lands in the beat's family at 9 of 16 tempos (6 before).
- **Host re-judge, the same rule as step 4:** K_gate +0.022 [+0.009, +0.036] against staging, 13 of 18 up, none down by more than 0.05: **pass**. K_soft +0.022, K_snare +0.035, fold +0.022, and no predictor drops a track by more than 0.05. It is as good as 954916cd, so the fix costs nothing.
- **The tracker suite:** 2,259 passed, 2 failed. A16's stream choice and A5's novelty now pass. The clap kit still fails.
  - **New: `s1_switch_mid_cycle` was caught on no scenario.** Its only catches (A12, A16) were switches to a 176-frame cycle: six beats, a derived bar 4 × 44 from the 1.5-beat peak, over music that repeats every four beats. Fix 1 removes exactly that decision.
  - The corpus parity check catches the mutant on 10 of 18 tracks (`rhythm_signals_corpus.py`, exit 0), so it joins `s3_lock_rule_before` as corpus-only, with the reason in the test.
- **Fix 1 on the chips** (the same rule, fixed before the jobs: +0.03 on both chips, now against the mean of two staging jobs to absorb the job-to-job shift). Jobs: staging A 652baaf2c6f0, fix 1 42467de88390 (52be931f), staging B 1cf3b12bb849, scored in runs 51298268382, 51422780719 and 51437246845.

| chip | staging A | staging B | fix 1 | fix 1 − mean(A, B) (95%) | up | down by more than 0.05 |
|---|---|---|---|---|---|---|
| nRF52840 | 0.403 | 0.392 | 0.429 | +0.032 [+0.010, +0.057] | 13/18 | 0 |
| ESP32-S3 | 0.391 | 0.386 | 0.418 | +0.0296 [+0.005, +0.057] | 10/18 | 0 |

  - **By the rule, a miss again:** the ESP32-S3 is short by 0.0004. The first job missed on the nRF52840 by 0.003.
  - The same staging build moved by −0.011 (nRF) and −0.006 (S3) between its two jobs, the size of both shortfalls. Over four chip comparisons on two builds, #537 gives +0.027 and +0.032 on the nRF52840, +0.034 and +0.030 on the S3, and every 95% interval is above 0.
- **The owner's decision (2026-12-23): adopted on the evidence.** Both chips gain about +0.03, every interval is above 0, the mechanism is audited, and the +0.03 line sits inside the measurement's noise. It merges once the clap-kit test passes.
- **Left: the clap kit fails on phase, not cycle length.** The kit's kicks fall on beat 0 and beat 1.5 of each bar, so only the bar repeats.
  - Staging held the 125-frame bar, with every cycle starting on the downbeat (15 of 16 after 10 s).
  - #537 holds the 31-frame beat, and its cycle starts land at beats 1.0, 1.75, 2.5 and 3.5 of every bar, unevenly. Not one perfect-sound clap after 20 s is in pattern (share 0.0, the rule is ≥ 0.5).
  - **The cause:** the phase is the peak of a recency-weighted bass-flux fold at the decided period, read at every decision with gain 0.3 (`acfDecide`, `correctPlpPhase`). At the beat this kit's fold has two equal kick peaks, at phase 0 and ½ (one kick a bar each), and the recency weighting makes the latest kick win, so the target flips every beat.
  - This is a beat-phase defect on off-beat kicks (2-step, trap), not a test premise; staging hid it by holding the bar. The literature picks beat phase with a continuity term or a comb over the beat positions, not a fresh argmax per analysis (Ellis 2007, Davies & Plumbley 2007). Being researched before any design.

### The beat phase on off-beat kicks (2026-12-23; the accent's continuity prior, PR #537)

The clap kit's failure (above) is the beat phase.
- **The cause:** the accent is the largest value of a recency-weighted bass-flux fold at the decided period, read at every decision. Where the kicks fall on beat 0 and beat 1.5, the beat-length fold has two equal peaks (one kick a bar each, at phases 0 and ½). The newest kick is the largest, so the accent flipped every beat.
- **What the literature does** (a research pass over papers and reference code):
  - Every published tracker breaks such a tie by continuity: Davies & Plumbley 2007's context-dependent state (a Gaussian on the predicted beat), BTrack's W2, Ellis 2007's transition cost, madmom's state space.
  - On bass flux alone no evidence can break it, since both phases get one kick a bar. A comb over metrical positions gives a tie, and PLP (Grosche & Müller 2011) cancels to zero at the beat rate here.
- **The rule** (`AudioTracker::plpPhasePrior`, mirrored in `acf_reference.h`):
  - Of the fold's local maxima the accent is the one with the largest height above the mean, times a Gaussian of 0.25 periods in its distance from the bin the running phase predicts. The research's model gave the same results from 0.15 to 0.4.
  - It picks a peak and never moves one: the refinement reads the raw fold.
  - It is off on a period jump, where the phase snaps.
  - There is no threshold and no hold. A real imbalance larger than the prior's ratio wins, and a moved accent wins once the old peak decays.
  - It replaces the plain largest value (harness `--no-phase-prior=1` is the wrong variant).
- **Tests:** `test_phase_prior_harness.py`:
  - the clap kit's cycle starts on one grid, within 0.006 beat (the wrong variant is on none);
  - a quarter-beat move of the kit at 30 s is followed once the old content has left the ACF's buffer (12.6 s; the period itself is upset until then, prior or not).
- **Suite changes:**
  - The clap kit passes.
  - A17's strict xfail now passes: the chip's fold above sfold on the kicks, 0.541 against 0.467, where it was 0.195 against 0.264. The marker is removed.
  - A4's no-reset variant now recovers too (0.62 against 0.65), because a steady phase lets S3 relearn either way. Its must-fail is now the reset's real effect, speed: bars 1–4 after the change, 0.54 against 0.46.
  - The Python fold reference takes the largest value, so its tests run without the prior. The prior's parity is `acf_equivalence.py` against `acf_reference.h`, which passes on every corpus decision.
  - `rhythm_signals_corpus.py` passes.
- **Host, the rule set before the run** (K_gate against fix 1: mean ≥ −0.005, 95% lower bound > −0.02, no track down by more than 0.05):
  - K_gate −0.004 [−0.010, +0.001], no track down by more than 0.05 (lowest trance-infected −0.046): **pass**.
  - Against staging: K_gate +0.018 [+0.003, +0.034].
  - **The chip's fold gains +0.021 [+0.010, +0.034] over fix 1 (14 of 18 up);** K_soft unchanged; K_snare −0.004.
- **Chips** (rule fixed before the jobs: K_gate against the mean of three staging jobs, +0.03 on both chips): fix 2's job `f715f32e5b54` against staging `652baaf2c6f0`, `1cf3b12bb849` and `e6a4825429d3`.

  | chip | staging (three jobs) | fix 2 | fix 2 − staging [95% CI] | up | down > 0.05 | fix 2 − fix 1 |
  |---|---|---|---|---|---|---|
  | nRF52840 | 0.403 / 0.392 / 0.385 | 0.432 | +0.039 [+0.017, +0.063] | 13/18 | 0 | +0.002 |
  | ESP32-S3 | 0.391 / 0.386 / 0.398 | 0.429 | +0.037 [+0.019, +0.058] | 16/18 | 0 | +0.011 |

  **Pass on both chips.** The chip's fold gains +0.043 (nRF) and +0.044 (S3) over staging.
- The third staging job's scoring run never finished: on a run of switches the exact chance level's sweep reached 10^7 joint rotations. The scorer now bounds the sweep and estimates the same expectation from seeded draws past it, naming the rows (#544). That job's deciding rows were all still exact.

### The √m level rule and the decision between levels (2026-12-24; research, no code)

Pass 2 decides between a beat and its bars in one argmax. Within a family every level shares one strength (the family's best, #537) and one tempo prior (on the beat lag), so the choice is fold contrast alone: `√var / √m`.

**√m is the wrong noise floor for this fold.** √m is the noise-floor ratio of an unweighted fold, whose bar epochs are 1/m as many. Pass 2 weights epochs by e^(−0.2k) per epoch, so a bar fold reaches m times further back. Measured on pass 2's own fold (N = 792, a 124 BPM beat, Kish's effective n):

| level | epochs | effective epochs | noise ratio (√, Kish) | noise ratio (simulated, white / AR(1) 0.6) | √m |
|---|---|---|---|---|---|
| ×1 | 26 | 9.9 | 1.00 | 1.00 | 1.00 |
| ×2 | 13 | 8.7 | 1.07 | 1.12 / 1.14 | 1.41 |
| ×4 | 6 | 5.4 | 1.36 | 1.56 / 1.53 | 2.00 |

**Fixing the floor doesn't fix the decision.** On patterns the bar's contrast is only a little above its beat's, because the shared beat structure dominates the variance (√var, ×2/×1 and ×4/×1, with noise):
- beat-periodic: 1.01 and 1.08;
- kick-snare accents 1, .6, 1, .6: 1.02 and 1.11;
- downbeat only, 1, .3, .3, .3: 1.09 and 1.40.

Against a correct floor (1.07–1.14 at ×2) the levels sit within a few percent of each other. That is the boundary where the nested-period test flapped, so a better noise model would bring the flapping back.

**What the references do: none decides between nested levels in one argmax.**
- **BTrack** (Stark's implementation of Davies & Plumbley 2007, read in its source) decides only the beat period. Higher levels support it: comb teeth at τ, 2τ, 3τ, 4τ, each averaged over its 2a − 1 lags, Rayleigh-weighted, and an observation of comb(τ) + comb(2τ). Continuity is a Gaussian transition between tempo bins.
- **Davies & Plumbley 2006** (EUSIPCO, read in full) decides the beats per bar separately, once per piece, from the ACF at the beat period: duple if r(2τ) + r(4τ) > r(3τ) + r(6τ), else triple. The downbeat then comes from a second, separate step.
- **Ellis 2007's** TPS2/TPS3 (from the 12-23 audit) adds the double and triple lags into the beat's score: levels support the beat, they don't compete with it.
- **Klapuri, Eronen & Astola 2006** estimate the tatum, tactus and measure as three levels, each with its own prior on its ratio to the tactus. The bar-pointer models (Whiteley 2006; Krebs, Böck & Widmer 2013) hold the bar as its own state variable. (Klapuri's full text was not reachable today; this is from the abstract and the papers that cite it.)

**What answers §10 item 10.** Make no decision between two right levels:
1. The tracker decides the beat family, with its bar levels as support (TPS / comb), never as rivals.
2. The cycle the pattern is held on is a separate estimate: the beats per bar from the ACF at beat multiples (Davies & Plumbley 2006, duple or triple), so it is detected, not assumed. The power of two puts the cycle in 1.5–3 s (K_soft's `barMultiple`, already on the chips).
3. Within-family switches (up to 11.3 a minute on reggaeton, 9.5 on techno-dub; "Unlabelled repeats are don't-care", above) then can't happen. The ×2 verdict flapping between sources that repeat every one and every two beats has nothing to decide. No hold, no threshold verdict, no HMM: the boundary is removed, not held.

What it doesn't touch: cross-family competition (×3 against ×4, derived 2L/3), which is most of the flapping on the off-period tracks. The duple/triple choice is still an argmax, but between two ACF sums that differ widely on duple music, not within a few percent.

**Earlier evidence to re-read, not to trust.** Item 9's fixed-bar oracle (2026-12-05, #294) was flat (+0.004 T3), but it was measured before the bar null (#529). The per-cycle null used then charged bar knowledge against a predictor.

**Next (a diagnostic before any design):** host what-ifs on the 18 tracks and the scenarios:
- (a) pass 2 restricted to the beat level, with the pattern consumers (K_snare and the chip's fold) folding at `barMultiple` of the beat;
- (b) the same with the duple/triple test choosing ×3.

Read beside (a) and (b): in-family switches a minute, K_gate on the bar null, and the clap kit, A16 and A5. If (a) holds K_gate and removes the in-family switches, design it (rule and gate set first). If K_gate drops, find which tracks lose and why before anything else.

**The what-if, run (2026-12-24; branch `exp/beat-level-whatif`, harness switches `--beat-level`, `--snare-at-bar`; host, the 18 reviews, bar null, 5 shifts; rule set before the run):**
- **(a) drops.** K_gate −0.053 [−0.119, +0.003], 7 tracks down by more than 0.05. Within-family switches 4.9 → 1.9 a minute; cross-family 10.3 → 14.2. (b) is the same (−0.053).
- **The level restriction alone** (K_soft, which doesn't read the snare switch): −0.043, nearly all on dnb-liquid (0.546 → 0.103), trap (0.254 → 0.086) and garage (0.249 → 0.142).
- **K_snare at the bar alone** (s): neutral on the mean (+0.003 ± 0.041) but a trade. It helps the broken beats (amapiano +0.105, dnb-energetic +0.051, trap +0.048) and costs the steady four-on-the-floor tracks (techno-deep −0.216, trance-party −0.150), where the bar fold's fewer epochs cost what the beat fold had.
- **Why:** on those three tracks staging decides the true beat's ×4 bar (1.40, 1.73, 1.85 s; 44–74% of decisions). Their kicks (16ths 0, 6, 10) aren't periodic at the beat, so the beat's own fold has no contrast. Without its bar the true beat can't win, and a 3:2 or other-family period does (0.53, 0.54, 0.69 s). **The bar is the evidence that picks the family, not only its rival.** Removing rivals is not the same as making levels support the beat.
- **Next candidate** (a diagnostic, rule first): keep every level as evidence (today's argmax) and make the cycle level-invariant: the decided family's beat × `barMultiple`. A within-family level change then can't move the cycle, and no level is removed.

**The level-invariant cycle, run (2026-12-24; same branch, harness switch `--level-cycle`; rule set before the run): neutral, no design.** The tempo decision is unchanged. The pattern lock's cycle is the decided family's bar, B × `barMultiple(B)`, with B the decided period over its multiplier. Tracker reports at a power-of-two subdivision start a bar only once the running one ends, so the bar's phase is kept; ×3, derived and longer levels pass through as today.
- **K_gate +0.002 [−0.037, +0.040]**, 10/18 up, 3 tracks down by more than 0.05. Within-family switches 4.9 → 0.4 a minute (the adapter works); cross-family 10.3 → 7.4.
- **The moves are (s)'s trade again.** On steady tracks the gate stays on K_snare, which now folds at the bar: techno-deep 0.573 → 0.351, trance-goa 0.436 → 0.353, trance-party 0.443 → 0.369. Sparse and broken tracks gain: techno-minimal-01 0.084 → 0.288, reggaeton 0.179 → 0.285, amapiano 0.260 → 0.319.
- **The bar's kept phase adds little over (s):** K_snare +0.012 [−0.000, +0.026], K_gate +0.011 [−0.007, +0.031].
- **K_soft** +0.014 [−0.004, +0.036], none down. Its gain sits on tracks where the gate reads K_snare (trance-party +0.123, techno-minimal-01 +0.116). On the 11 tracks switching ≥ 10 a minute, where the gate reads K_soft, it is +0.003, so K_soft alone on the level-invariant bar would gain about nothing.
- **Conclusion: the cycle's level is not where the lock is lost.** Within-family flapping costs the gate little once K_soft folds at the bar, which it already does. Folding K_snare at the bar is a trade between steady and broken tracks, not a gain. Don't retry either as a level fix.

### The nested-period test (2026-12-22; designed, gate set, built: failed step 0, shelved)

**Research.**
- Sethares & Staley 1999 (periodicity transforms, small-to-large): keep the shortest period that explains the signal; a longer one only for the power it removes beyond it. Their threshold is a free fraction of power; not adopted.
- Schwarzenberg-Czerny 1989 (the AoV periodogram) and Davies 1990: phase-binned one-way ANOVA with a known F distribution. Its nested form, the P-periodic model inside the mP-periodic one, is the F test of the extra between-bin variance that √m approximated.
- The half-period problem of eclipsing binaries: period searches return P/2 when the two minima look alike, and 2P is accepted only when odd and even epochs differ beyond their errors (Kepler's odd/even depth test; about 3σ in light-curve work). The same question as "do the beats differ?".
- Gouyon & Herrera 2003: the meter is the period at which beat segments recur.
- Effective samples: Bartlett's AR(1) correction τ = (1 + ρ₁)/(1 − ρ₁) for correlated frames; Kish's effective n for the recency-weighted epochs.

**A flaw in the textbook test here.** The sampled ODF is not exactly beat-periodic below a frame. Where mP is near a whole number of frames, each beat position keeps the same sub-frame offset every bar, so beat peaks differ by alignment ripple, deterministically. With little noise (isochronous trains) a pure noise test would accept ×3 at 29.3 frames: the integer bias again. The test therefore compares beat positions by area within the scorer's own tolerance: a box sum over ±3 frames (±50 ms, the pattern-lock hit window). Area under a peak barely depends on its alignment, and two beats whose events agree within the window predict the same hits.

**Design (replaces √m; no new penalty).**
1. Every candidate with multiplier M > 1, ordinary or derived, is tested against its sub-period P/d (d = 2 for even M: ×2 against the beat, ×4 against the half-bar; d = 3 for ×3). In pass 2's own epoch loop each bar epoch's d sub-segments are read at start + kP/d, box-summed, and accumulated per class (sum, sum of squares, the lag-1 residual product), with the epoch's recency weight.
2. Z = between-class mean square / within-class mean square, with ν₁ = (d − 1)·L/τ and ν₂ = (n_eff − 1)·d·L/τ. The candidate is accepted when Z > 1 + 3·√(2/ν₁ + 2/ν₂) (3σ of F's normal approximation); a rejected candidate is not scored.
3. Score = strength × √max(0, var − noise) × prior × derived scale, with noise the fold's mean per-bin variance of the weighted mean. No √m.

**Gate (set before any number).**
- Step 0, tests: unit cases for beats that differ (a bar level at ≥ 90% of 120–180 BPM; √m restored ≤ 50%) and the isochronous sweep (×3 never, ×1 ≥ 24 of 31). Mutants: no box sum must fail the sweep, or the box sum goes; accept-always must fail it. Firmware equals the reference on every edm/ decision. The full suite passes with no test rewritten for this change, the three above included.
- Gate 1, against the current PR head: each in-family share at most 0.02 below it; four-on-the-floor ×3 = 0.
- Gate 2 (K_gate, bar null): against staging, the PR's gate (≥ +0.02, CI above 0, at most 3 tracks down by more than 0.05); against the current head, the CI's lower bound ≥ −0.01.
- On a miss: one mechanism fix, then it goes; 3σ and ±3 frames are not tuned. A Gate 2 loss against the head is adopted only as an explained trade. Then the chip job (both chips, +0.03, bar null deciding).

**Built, and what building found (2026-12-22; no track number was read, Gates 1 and 2 never ran).** Unit cases first, then the full tracker suite at each step.
- **The envelope.** The ±3 box alone let ×3 through on case 9 (z 7.5 at 146 BPM): onsets land on whole frames, so each beat keeps its own quantization offset. Each class is now read at whole frames and compared with every other class within a ±2-bin LB_Keogh envelope (Keogh & Ratanamahatana 2005; the onset's floor < 1 frame plus the read's rounding ≤ 0.5).
- **The tempo prior** (case 10 at 27 of 31): a true bar generated as ×2 of the 2-beat peak was weighed as a 64 BPM beat. The prior now reads the best beat among every pass-1 peak the candidate is a whole number of (Klapuri, Eronen & Astola 2006's joint levels), and those ratios give the divisors tested. Sound on its own, independent of the test.
- **Five statistical flaws, each fixed by its published method:**
  - the between-class term on the pairwise scale, 2q/(q − 1) too large;
  - the AR(1) τ, Bartlett's factor for a mean, where a mean square needs the Greenhouse–Geisser ε (1959; Box 1954) on heteroscedastic, correlated bins;
  - F's linear normal approximation, 3.8 where the 3σ point is about 6.6 at ν₁ ≈ 2 (now Paulson's transform);
  - recency weights in the test, where the AoV weighs every cycle alike;
  - an explained candidate dropped rather than scored at its sub-period (Sethares & Staley's smallest explaining period).
- **A minimum of 5 epochs**, derived from a null simulation (impulse trains with hits dropped at random): at 2 to 3 epochs the F null accepted 0.8–3.7 % against 0.13 %. No test can claim 3σ from two repetitions: a distribution-free one over 2 epochs × 3 classes has 15 partitions, p ≥ 0.067. Unit case 12 held it.
- **The suite never passed:** 12 → 9 → 5 → 12 failures. A16 and the clap kit passed at times; A5's novelty came back. Each fix traded one scenario set for another.
- **The root none of them reaches.** Where the music repeats every two beats on one source and every beat on another (A14's backbeat over four-on-the-floor kicks, A11, A16), the ×2 verdict sits at its threshold and flips every few hundred ms. ×1 and ×2 score alike, so the decision flaps. Reading every verdict on every source made it worse (A3's breakdown took ×3/×4); an upward step (a period a multiple shows more than becomes the multiple) changed nothing. √m had decided that boundary for ×1, for good. Holding the verdict needs hysteresis, i.e. a period hold, which the owner ruled out.
- **By the gate's rule it goes.** This PR stays at its own-peak form with its three scenario failures. The work is kept off the repo (a local branch and patches). Not to be rebuilt without an answer for the boundary (§10 item 10). What stands: √m measures a bar's extra structure against the beat's contrast, not noise; the prior should read the best-explaining beat.

### Unlabelled repeats are don't-care (2026-12-22; a scorer change, host re-score, report only)

Owner, 2026-12-22: "I suspect we are too focused on onset identification ... onsets should simply be given a sonic signature based on how much they stand out in the mix and their frequency band/content. when similar onsets are more repetitive and predictable they should be tracked by the pattern with more importance. we dont care if it is a kick, snare, or hat ... any repeated signal should influence the pattern lock. the labels only name the most important kick and snare events, other unlabeled repeated onsets should not be considered "misses" if they help improve the pattern lock."

**The change** (§4.26, "Unlabelled repeats are don't-care too"; rule set before any number): a prediction on an onset of the offline consensus that no label names, and that repeats at 1, 2 or 4 human beats, is neither a hit nor false. 143–812 such events per track.

**The re-score** (host harness on staging's C++, clean audio, the 18 reviews, the exact bar null, micro PL_f from 10 s; old don't-care = the minor hits, none yet):

| | fold | sfold_kicks | sfold_onsets | sfold_snareD | 1x | K | K_snare | K_soft | K_gate | oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| old | 0.246 | 0.305 | 0.169 | 0.232 | 0.261 | 0.306 | 0.234 | 0.319 | 0.259 | 0.387 |
| new | 0.254 | 0.309 | 0.197 | 0.253 | 0.268 | 0.310 | 0.255 | 0.317 | 0.269 | 0.391 |

- **It forgives 30–41% of the false predictions, and the chance level rises nearly as much.** The bar null's rotated predictions land on the same dense, repeating sound. So a predictor gains only for being on repeating sound at the right moments, more than a rotated copy would. Example: `sfold_onsets` on techno-deep-ambience, F 0.65 → 0.83 and chance 0.31 → 0.41.
- **The ranking barely moves** (K_gate and 1x swap; K_snare passes the fold). The old scorer's charge on unlabelled events was not what held the class-free predictors back.
- **The class-free fold is still last.** `sfold_onsets` (every un-biased onset, folded unweighted) gains the most (+0.028) and stays at 0.197. The best is K_soft (0.317), whose events are weighted by how well they repeat. The gap is the weighting by repetition, not the class: the owner's model (similar onsets grouped, each weighted by its own predictability) is the next design (§7, "Where it stands", step 2).
- **K_soft over K_gate on clean audio:** +0.048, one track down by more than 0.05. On the chips' recordings it was +0.015 (2026-12-21), under the rule. Not re-decided here.

**The cycle's stability (report only, no rule yet).** The tracker's cycles classed as ½, 1, 2 or 4 human beats within 4%, else off:
- Off on 40–75% of cycles on 8 tracks: breakbeat-bg 0.70, garage 0.75, dubstep 0.72, dnb-energetic 0.69, dnb-liquid 0.59, amapiano 0.47, trap 0.42, techno-machine 0.40.
- Changes to or from off: up to 23.5 a minute (trap, techno-machine), about one every 2.5 s. Within the family up to 11.3 a minute (reggaeton), 9.5 (techno-dub).
- The steady tracks (techno-minimal, trance) change under 2 a minute. These are the counts the LEDs would see as jumps; PL can't see them.

### K_sig: groups weighted by their own record (2026-12-22; host only, failed the gate, removed)

Step 2 of the order. Design, gate and what was learned: `SIGNATURE_MEMORY_DESIGN_2026_12.md`. K_soft's candidates, grouped by the 11 band attack dBs (leader clustering, 6 dB RMS, 8 groups), each group weighted by its prequential chance-corrected F gain (α 0.97, floored at 0) in place of `pHit`, times salience.

| | fold | sfold_onsets | K_snare | K_soft | K_gate | K_sig |
|---|---|---|---|---|---|---|
| mean PL_f (18, bar null, repeats don't-care, 5 shifts) | 0.251 | 0.199 | 0.251 | 0.315 | 0.270 | **0.087** |

- K_sig − K_soft −0.227, 97.5% CI [−0.334, −0.142], 17 of 18 tracks down by more than 0.05: a miss. The code was removed; its last version is PR #541's commit 83dd69e3.
- Two build defects came before that number, both lessons for any future record: a record must score a cycle whose candidates are all stored (they arrive 2 frames late, so the cycle that just ended charged every end-of-cycle sound a miss: the kicks' group was floored on techno-deep), and groups that predict different hits must add in one fold (a mean of each group's normalised fold put every peak under the peak rule's level).
- Not measured: uniform group weights on the same candidates, so whether the records choose worse than no choice.

### The exact chance level (2026-12-22; a scorer fix, no draws)

The chance level was the mean of 20 draws of the null: each cycle (rot-16ths) or bar (the bar null) rotated by a uniform whole number of its 16ths, independently. `confidence_study.expected_lock_windows` now computes that expectation exactly, with no seed. `contribution_study` and `chip_pattern_lock` pass `exact_q` (the 16th) to `pattern_lock`, and the null's one row is the expected counts. `pattern_lock_study` keeps its draws, because its re-lock null reads each draw's matches.

**How.** `lock_match` decides each cluster on its own. A cluster is a run of anchors, predictions and don't-care events, each within 50 ms of the next. So one sweep in time carries the distribution over the live groups' rotations, each state with its open cluster. When the next item is more than 50 ms past, the cluster is closed and `lock_match` itself decides it, with the outcome cached. Identical states merge, so the cost is the live groups' rotations, not their product over the track: 0.04–0.3 s per call.

**Checks.**
- The sweep equals brute-force enumeration of every joint rotation on synthetic tracks, including overlapping cycles, gaps, don't-care events, the bar null and h = 2. With one rotation per group it equals the real score (`test_pattern_lock_exact_null.py`).
- Must-fail mutant: scoring each group alone counts an anchor that two overlapping cycles can reach twice, and it misses the enumeration.
- On the 18 reviews (shift 0; fold, K_snare, K_soft and K_gate; both nulls; micro PL_f from 10 s), the gap to a 2,000-draw Monte Carlo averages 0.0004–0.0006, with a maximum of 0.0012–0.0018. That is the Monte Carlo's own standard error (about 0.0005). The pre-set rule allowed a mean of 0.002 and a maximum of 0.006.
- It removes the 20 draws' per-track SD of 0.004–0.007 on every row.
- What it computes exactly is the null's expected counts. F⁰ is F of those counts, where the draws gave the mean of each draw's F: a ratio of expectations against an expectation of ratios. The two agree within the figures above per track. Per window (the combination's correlations and hindsight oracle read per-window PL), on dubstep, garage, techno-minimal-01 and trance-party, the mean |difference| is 0.001–0.005 (95th percentile ≤ 0.012), with no signed bias beyond ±0.002. That is about the 2,000-draw Monte Carlo's own error there, and an order of magnitude below the 20 draws' per-window noise.

### The chance level's bias against bar knowledge, and the bar null (2026-12-21; a scorer fix, reported beside rot-16ths)

Found by a literature review of the scorer (owner, 2026-12-21: "carefully review all implementations and compare our implementations to the literature and research to find flaws"), checked by hand and on the scorer.

**The bias.** rot-16ths rotates each tracker cycle's predictions within that cycle, so it keeps each cycle's prediction count. Its expected matches are E[M0] = Σ_c A_c P_c / n_c, where A_c and P_c are the anchors and predictions in cycle c and n_c its 16ths. On a beat-long cycle (n = 4), the count in each beat already says where in the bar the hits are, and the null scores that as chance. This holds even when two predictors are scored on the same cycles, contrary to the 2026-12-14 note above.

**Worked case** (`test_pattern_lock_bar_null.py`; anchors on 16ths 0, 2, 4, 8, 12 of each bar, 1-beat cycles):
- X predicts the beats (0, 4, 8, 12) and Y the bar's own pattern (0, 2, 4, 8).
- Both match 4 of 5 anchors with 4 predictions, so F is 8/9 for both.
- Under rot-16ths, X's PL is 0.611 and Y's 0.556. Y is charged 0.056 for knowing the bar.
- On bar-long cycles both score 0.611.

So rot-16ths under-credits bar-aware predictors, K_soft and K_gate's soft path, on the tracker's mostly beat-long cycles. K_soft's +0.026 miss against +0.03 (§9 "The hit score's soft fold") was read on it.

**The bar null** (`confidence_study.bar_cycles`, `pattern_lock(..., null_cycles=)`):
- Each prediction is rotated by a whole number of 16ths within its own music bar (`track_grid`'s origin and beat), whatever cycle it was made on.
- E[M0] = Σ_b A_b P_b / 16 over the bars: one chance level for every predictor and every cycle length (constrained surrogates, Theiler et al. 1992; the resampling window defines what the null keeps, Amarasingham et al. 2012).
- The real score is unchanged.
- Tests: the worked case, cycle-length invariance (Y on 1-, 2- and 4-beat cycles scores alike), the derived bias of rot-16ths, and a must-fail mutant (the per-cycle null fails both invariance checks).
- `contribution_study` reports `PL_bar` beside `PL`; `chip_pattern_lock` reports a bar-null table beside the record's fold rows.

**The last chip job re-read on it** (job `95a4b6cd30e0`, K_snare and K_gate, two runs, 18 tracks; reported only):

| PL_f − the fold | nRF52840 | ESP32-S3 |
|---|---|---|
| K_gate, rot-16ths (as decided, §9 "K_gate on the chips") | +0.141 | +0.141 |
| K_gate, bar null | +0.158 [+0.068, +0.254] | +0.158 [+0.062, +0.258] |
| K_snare, bar null | +0.098 [+0.010, +0.197] | +0.101 [+0.009, +0.208] |

- K_gate's lead over the fold grows on the bar null, as the bias predicts for its bar-long half.

**What changes next:**
- Rows comparing predictors that differ in bar knowledge or in cycle length are read on the bar null from now on, with rot-16ths beside it. Each rule names the null before its numbers.
- The earlier verdicts read across cycle lengths or bar knowledge (K_soft's miss, the period hold's rows, "Where in time the lock is lost") are open to a re-read on the next capture.

### The feature contribution study on the 18 reviews (2026-12-10; host-harness screening)

§4.28's study on the 18 complete reviews: every predictor scored window by window with PL at h = 1, against the fold and against each other. It is a map for the combination stage (§7 Next item 8), not a verdict, and **no combination is decided here.**
- **Host-harness screening (owner, 2026-12-09: "the local test doesn't measure the true success of the algorithm. only the real chip does that."):** every number below comes from the host harness. A combination chosen from it must be confirmed on the box's chips. The study scores through `score_masks`, so chip-recorded masks from box runs can replace the harness as the data source, with the same scorer.
- **Run:** tracker-study 48525792310, `contribution`, branch `contribution-study` at `aa1fafa` (staging `7f5c9f5` plus the study; merged as #437, `baed5f6`). Truth: blinky-corpus main `91fcacb`. The study's test gate (L0, L2 with the restored build) passed first. Shifts: 0, ±1/4 and ±1/2 frame.
- **No minor flags are pinned yet:** every labelled hit counts, as in the provisional pattern-lock run.
- **The restored structures' checks passed.**
  - The restored build equals today's harness in every other output, byte for byte, on all 31 runs (5500 cycle calls), the pattern lock dump included.
  - Its cycle choice and table fields equal the pre-#402 firmware's (e58f70e^) on all 2696 cycle calls compared. Each comparison stops at the first call where the structures' inputs differ: S1's lock period (12 runs), the call itself (7), the kick events or evidence (3 each), S3's repPred (1), or the end of the run (14).
  - The late mutant was caught on 31 of 31 runs.
- **The lock-signal rows are the chip's C++** (#443, `--pl-variant`, `--pl-dump`). The Python copy of the rule is no longer used. They match the earlier Python rows to the third decimal. Only two win-map cells moved, both K_snare's and both by 0.001: period wrong (+0.035 against +0.034) and steady (+0.074 against +0.073).

**Own PL and against the fold** (per-track deltas, `verdict.summarize`; up/down out of 18)

| feature | own PL_f | own PL_u | vs the fold, PL_f: mean [95%] | up/down | sign-flip p |
|---|---|---|---|---|---|
| fold | +0.236 | +0.251 | – | – | – |
| sfold_kicks | +0.292 | +0.298 | +0.056 [+0.022, +0.095] | 14/4 | 0.002 |
| sfold_kicks_ng | +0.260 | +0.265 | +0.023 [−0.010, +0.055] | 14/4 | 0.099 |
| sfold_onsets | +0.178 | +0.185 | −0.058 [−0.149, +0.029] | 7/11 | 0.877 |
| sfold_snareD | +0.255 | +0.258 | +0.018 [−0.055, +0.092] | 9/9 | 0.315 |
| sfold_pump | +0.236 | +0.241 | −0.001 [−0.040, +0.036] | 10/8 | 0.516 |
| 1x | +0.257 | +0.263 | +0.021 [−0.014, +0.059] | 11/7 | 0.146 |
| 1x_ng | +0.235 | +0.241 | −0.001 [−0.040, +0.038] | 8/10 | 0.523 |
| 1x_slot | +0.253 | +0.259 | +0.016 [−0.017, +0.054] | 10/8 | 0.203 |
| 1x_pump | +0.228 | +0.234 | −0.008 [−0.044, +0.029] | 8/10 | 0.655 |
| fold_pf | +0.249 | +0.266 | +0.013 [+0.002, +0.025] | 12/6 | 0.017 |
| fold_H2 | +0.242 | +0.258 | +0.006 [+0.001, +0.011] | 10/4 | 0.024 |
| 1x_H2 | +0.256 | +0.262 | +0.020 [−0.010, +0.050] | 11/7 | 0.113 |
| fold_int | +0.210 | +0.222 | −0.026 [−0.064, +0.021] | 3/15 | 0.860 |
| K | +0.292 | +0.298 | +0.056 [+0.022, +0.095] | 14/4 | 0.002 |
| K_freeze | +0.287 | +0.299 | +0.050 [+0.019, +0.088] | 13/5 | 0.002 |
| K_hold | +0.275 | +0.280 | +0.038 [+0.001, +0.077] | 12/6 | 0.035 |
| K_snare | +0.316 | +0.322 | +0.080 [+0.030, +0.135] | 15/3 | 0.003 |
| fold_S1 | +0.247 | +0.260 | +0.011 [−0.001, +0.024] | 11/5 | 0.072 |
| fold_S1_exact | +0.239 | +0.259 | +0.003 [−0.016, +0.021] | 8/9 | 0.403 |
| fold_vote | +0.235 | +0.249 | −0.001 [−0.026, +0.030] | 6/9 | 0.527 |
| cc_chosen | +0.249 | +0.263 | +0.013 [−0.013, +0.042] | 9/9 | 0.208 |
| ps_table | +0.226 | +0.241 | −0.010 [−0.042, +0.021] | 6/12 | 0.729 |
| ps_chosen | +0.240 | +0.256 | +0.003 [−0.024, +0.033] | 9/9 | 0.414 |
| oracle | +0.376 | +0.382 | +0.139 [+0.074, +0.212] | 16/2 | 0.000 |

`K` equals `sfold_kicks` window for window, as it should: they apply the same rule to the same gated kicks.

**Win map, PL_f.** Each cell is the feature minus the fold, as a mean over the tracks with at least 8 windows in that condition; the number of tracks is in the header. **Bold** marks cells whose 95% block-bootstrap interval excludes 0. That interval resamples windows within each track and holds the 18 tracks fixed, so it is narrower than the verdict's interval over tracks.
- **Conditions:**
  - Period right/wrong: T1.
  - Phase stable/unstable: T2.
  - S1 lock: S1's locked flag on at least half the window's calls.
  - Kicks clean/bass-heavy: kick-event precision of at least 0.5, or below.
  - Density: anchors per beat.
  - Re-lock: time since a label break's entry.
  - 4otf: four-on-the-floor.
- **Thin conditions:** "no lock" holds only 2 tracks (S1 is locked almost all the time), and "dense" only 2 (afrobeat-feelgood-groove and amapiano-vibez).

| feature | all (18) | period right (18) | period wrong (12) | phase stable (13) | phase unstable (11) | S1 lock (18) | no lock (2) | kicks clean (16) | bass-heavy (13) |
|---|---|---|---|---|---|---|---|---|---|
| sfold_kicks | **+0.056** | **+0.051** | +0.013 | **+0.051** | **+0.025** | **+0.054** | +0.024 | **+0.026** | **+0.058** |
| sfold_kicks_ng | **+0.023** | **+0.021** | **+0.046** | −0.005 | **+0.036** | **+0.022** | +0.051 | **+0.035** | −0.003 |
| sfold_onsets | **−0.058** | **−0.054** | **+0.030** | **−0.160** | **+0.053** | **−0.060** | **+0.129** | **−0.065** | **−0.049** |
| sfold_snareD | +0.019 | **+0.036** | +0.020 | **−0.058** | **+0.048** | +0.017 | **+0.086** | **−0.051** | **+0.100** |
| sfold_pump | −0.001 | −0.005 | **+0.027** | **−0.038** | **+0.027** | −0.002 | +0.051 | **+0.019** | **−0.042** |
| 1x | **+0.021** | +0.002 | −0.012 | +0.006 | +0.006 | **+0.019** | −0.016 | +0.014 | −0.000 |
| 1x_ng | −0.001 | **−0.022** | −0.009 | **−0.023** | +0.005 | −0.003 | −0.016 | +0.009 | **−0.026** |
| 1x_slot | +0.016 | −0.004 | −0.011 | −0.001 | +0.008 | +0.015 | −0.016 | +0.016 | −0.006 |
| 1x_pump | **−0.008** | **−0.030** | −0.010 | **−0.035** | +0.003 | **−0.009** | −0.016 | −0.002 | **−0.031** |
| fold_pf | **+0.013** | **+0.011** | **+0.021** | **+0.009** | **+0.023** | **+0.013** | −0.004 | **+0.014** | **+0.011** |
| fold_H2 | **+0.006** | **+0.004** | **+0.009** | +0.000 | **+0.013** | **+0.006** | +0.019 | **+0.005** | +0.003 |
| 1x_H2 | **+0.020** | +0.001 | −0.013 | +0.009 | +0.003 | +0.018 | −0.005 | +0.013 | +0.002 |
| fold_int | **−0.026** | **−0.036** | −0.013 | **−0.049** | **−0.022** | **−0.028** | +0.039 | **−0.047** | −0.017 |
| K | **+0.056** | **+0.051** | +0.013 | **+0.051** | **+0.025** | **+0.054** | +0.024 | **+0.026** | **+0.058** |
| K_freeze | **+0.050** | **+0.050** | +0.016 | **+0.054** | **+0.030** | **+0.049** | +0.013 | **+0.028** | **+0.055** |
| K_hold | **+0.038** | **+0.025** | −0.012 | **+0.038** | −0.000 | **+0.036** | +0.032 | +0.011 | **+0.048** |
| K_snare | **+0.080** | **+0.103** | **+0.035** | **+0.050** | **+0.064** | **+0.078** | **+0.071** | **+0.044** | **+0.095** |
| fold_S1 | **+0.011** | +0.000 | **+0.025** | +0.006 | **+0.014** | **+0.012** | **−0.018** | **+0.009** | +0.006 |
| fold_S1_exact | +0.003 | −0.008 | **+0.031** | +0.006 | **+0.012** | +0.003 | +0.002 | +0.005 | +0.007 |
| fold_vote | −0.001 | **−0.018** | **+0.029** | −0.016 | **+0.023** | −0.001 | −0.002 | +0.004 | +0.012 |
| cc_chosen | +0.013 | +0.003 | −0.011 | −0.012 | **+0.029** | +0.009 | +0.083 | +0.017 | −0.003 |
| ps_table | **−0.010** | **−0.020** | −0.025 | **−0.023** | −0.006 | **−0.014** | +0.083 | −0.009 | **−0.019** |
| ps_chosen | +0.003 | −0.010 | −0.019 | +0.001 | +0.003 | −0.000 | +0.083 | +0.009 | −0.005 |
| oracle | **+0.139** | **+0.161** | **+0.063** | **+0.126** | **+0.100** | **+0.137** | **+0.141** | **+0.077** | **+0.171** |

| feature | sparse (17) | medium (14) | dense (2) | relock 0-8 s (6) | relock 8-30 s (6) | steady (18) | 4otf (7) | not 4otf (11) |
|---|---|---|---|---|---|---|---|---|
| sfold_kicks | **+0.050** | **+0.044** | +0.002 | **+0.050** | **+0.037** | **+0.045** | **+0.064** | **+0.050** |
| sfold_kicks_ng | +0.023 | +0.002 | +0.000 | **+0.048** | **+0.043** | **+0.014** | **−0.031** | **+0.058** |
| sfold_onsets | **−0.062** | **−0.068** | −0.007 | +0.017 | −0.053 | **−0.064** | **−0.211** | **+0.040** |
| sfold_snareD | +0.010 | **+0.030** | +0.026 | −0.040 | **−0.037** | +0.006 | −0.014 | **+0.039** |
| sfold_pump | +0.000 | **−0.025** | +0.000 | **+0.040** | **+0.042** | **−0.012** | **−0.076** | **+0.047** |
| 1x | +0.028 | +0.010 | **+0.071** | **−0.076** | +0.019 | +0.013 | +0.018 | **+0.023** |
| 1x_ng | +0.012 | **−0.014** | **+0.071** | −0.051 | +0.024 | **−0.013** | **−0.039** | **+0.023** |
| 1x_slot | +0.029 | +0.004 | **+0.071** | −0.051 | +0.024 | +0.008 | +0.002 | **+0.025** |
| 1x_pump | +0.004 | **−0.018** | **+0.071** | **−0.076** | −0.002 | **−0.015** | **−0.040** | +0.013 |
| fold_pf | +0.006 | **+0.022** | **+0.027** | +0.019 | **+0.025** | **+0.012** | +0.007 | **+0.017** |
| fold_H2 | +0.003 | **+0.008** | +0.014 | +0.006 | +0.009 | **+0.007** | +0.000 | **+0.009** |
| 1x_H2 | +0.024 | +0.005 | **+0.076** | **−0.065** | +0.018 | +0.010 | +0.021 | +0.019 |
| fold_int | **−0.022** | **−0.022** | **−0.031** | −0.025 | **−0.059** | **−0.028** | **−0.027** | **−0.025** |
| K | **+0.050** | **+0.044** | +0.002 | **+0.050** | **+0.037** | **+0.045** | **+0.064** | **+0.050** |
| K_freeze | **+0.051** | **+0.045** | +0.010 | +0.041 | **+0.042** | **+0.047** | **+0.057** | **+0.046** |
| K_hold | **+0.043** | **+0.019** | **+0.034** | −0.009 | +0.019 | **+0.029** | **+0.062** | **+0.023** |
| K_snare | **+0.082** | **+0.078** | +0.021 | **+0.077** | −0.001 | **+0.074** | **+0.083** | **+0.078** |
| fold_S1 | +0.008 | **+0.011** | −0.003 | +0.046 | +0.009 | **+0.009** | **+0.009** | **+0.011** |
| fold_S1_exact | −0.008 | **+0.012** | −0.000 | +0.042 | −0.004 | **+0.009** | −0.014 | **+0.013** |
| fold_vote | −0.010 | +0.001 | **+0.105** | −0.015 | **+0.023** | −0.003 | +0.010 | −0.008 |
| cc_chosen | −0.000 | **+0.019** | **+0.067** | **−0.128** | +0.012 | +0.016 | +0.002 | +0.019 |
| ps_table | −0.011 | **−0.013** | +0.031 | −0.033 | −0.018 | **−0.009** | −0.012 | −0.009 |
| ps_chosen | +0.010 | +0.001 | **+0.055** | −0.071 | −0.003 | +0.005 | +0.005 | +0.002 |
| oracle | **+0.140** | **+0.144** | **+0.026** | **+0.055** | **+0.052** | **+0.131** | **+0.170** | **+0.120** |

**The trust Q as conditions (§4.11).** Low or high, split at 0.5. `Q_compiled` is the chip's own trust Q, from its trace. `Q_min` and `Q_min_pl` are `trust_study`'s leave-one-track-out refits (#438). Only 2 tracks have 8 or more windows with `Q_min_pl` low.

| feature | Q_compiled low (18) | Q_compiled high (8) | Q_min low (18) | Q_min high (14) | Q_min_pl low (2) | Q_min_pl high (18) |
|---|---|---|---|---|---|---|
| sfold_kicks | **+0.065** | +0.018 | **+0.073** | +0.025 | −0.022 | **+0.054** |
| sfold_kicks_ng | **+0.031** | **+0.040** | **+0.031** | +0.014 | −0.003 | **+0.021** |
| sfold_onsets | **−0.036** | **−0.143** | **−0.028** | **−0.140** | +0.025 | **−0.059** |
| sfold_snareD | **+0.055** | **−0.187** | **+0.051** | **−0.067** | −0.028 | +0.018 |
| sfold_pump | +0.004 | +0.027 | +0.007 | −0.009 | +0.043 | −0.004 |
| 1x | **+0.024** | −0.000 | +0.005 | +0.022 | −0.004 | **+0.018** |
| 1x_ng | +0.005 | −0.014 | −0.005 | −0.027 | +0.002 | −0.005 |
| 1x_slot | **+0.020** | −0.001 | +0.005 | +0.015 | +0.001 | +0.013 |
| 1x_pump | −0.002 | −0.023 | −0.009 | **−0.039** | −0.003 | **−0.011** |
| fold_pf | **+0.014** | +0.018 | **+0.014** | +0.001 | −0.004 | **+0.014** |
| fold_H2 | **+0.005** | **−0.011** | **+0.006** | +0.004 | +0.001 | **+0.005** |
| 1x_H2 | +0.022 | −0.009 | +0.009 | +0.024 | −0.002 | +0.017 |
| fold_int | **−0.023** | **−0.037** | **−0.017** | **−0.058** | −0.002 | **−0.028** |
| K | **+0.065** | +0.018 | **+0.073** | **+0.025** | −0.022 | **+0.054** |
| K_freeze | **+0.055** | +0.016 | **+0.062** | +0.019 | −0.025 | **+0.049** |
| K_hold | **+0.046** | +0.022 | **+0.048** | **+0.030** | +0.001 | **+0.036** |
| K_snare | **+0.088** | +0.047 | **+0.086** | **+0.064** | −0.006 | **+0.080** |
| fold_S1 | **+0.013** | +0.013 | **+0.012** | −0.000 | +0.015 | **+0.010** |
| fold_S1_exact | −0.002 | +0.011 | +0.004 | −0.007 | +0.015 | +0.001 |
| fold_vote | −0.001 | −0.014 | +0.001 | −0.018 | +0.004 | −0.002 |
| cc_chosen | +0.013 | +0.008 | +0.004 | +0.014 | +0.052 | +0.009 |
| ps_table | **−0.011** | −0.014 | **−0.017** | −0.014 | +0.047 | **−0.014** |
| ps_chosen | +0.003 | −0.007 | −0.008 | +0.008 | +0.045 | −0.000 |
| oracle | **+0.156** | **+0.050** | **+0.155** | **+0.097** | **+0.058** | **+0.139** |

**Error correlation** (per-window PL_f, Pearson, mean over tracks by Fisher's z):
- **Near-duplicates:** the S3 family (`1x`, `1x_ng`, `1x_slot`, `1x_pump`, `1x_H2`) correlates 0.97–1.00 within itself. The fold family (`fold`, `fold_H2`, `fold_S1`, `fold_vote`) correlates 0.93–1.00. `K`, `K_freeze` and `sfold_kicks` correlate 0.99–1.00. `sfold_kicks_ng` and `sfold_pump` correlate 0.98.
- **The restored structures are in the S3 family:** `cc_chosen` correlates 0.95 with `1x`, `ps_chosen` 0.98 and `ps_table` 0.86. All three correlate about 0.7 with the fold.
- **The most independent errors are snare stage D's:** `sfold_snareD` correlates 0.40 with the fold, 0.16–0.21 with the S3 family, and 0.73 with `K_snare`. `sfold_onsets` is next (0.53 with the fold, 0.29–0.35 with the S3 family).
- **`K_snare` sits between the families:** 0.74 with the fold, 0.54 with `1x`, 0.86 with `K`.

**Ceilings** (the windows every candidate counts; the oracle row excluded):

| | PL_f | PL_u |
|---|---|---|
| the fold | +0.236 | +0.251 |
| best fixed feature (K_snare) | +0.316 | +0.322 |
| best single feature per track (hindsight) | +0.361 | +0.369 |
| hindsight oracle, best feature per window (micro PL of its choice) | +0.417 | +0.452 |
| causal rule, best micro PL over the windows ended in the last 8 / 16 / 32 s / all | +0.328 / +0.330 / +0.325 / +0.327 | +0.343 / +0.339 / +0.334 / +0.335 |
| the human-anchor input ceiling (`oracle` row, for scale) | +0.376 | +0.382 |

- **The causal rule** reads past labels, so it is a stand-in for a label-free choice, not one.
  - At 16 s it gains +0.014 PL_f over K_snare alone. The hindsight oracle gains another +0.087 above it.
  - Most of the per-window room above the best single feature is not reachable by choosing on past windows.
- **Shares picked by the causal rule at 16 s:** sfold_snareD 0.13, K_snare 0.11, sfold_onsets 0.08, 1x 0.07, fold_pf 0.07, fold_S1_exact 0.07, fold_S1 0.06, cc_chosen 0.05, fold_vote 0.05, fold 0.05. Each other feature is 0.05 or less.

**Marginal contributions** (the ceiling with every candidate minus the ceiling without one, PL_f). The hindsight column is taken on the oracle's own objective, the mean per-window PL, so it is never negative. The causal column is at 16 s.
- **Ranked by causal marginal:**

  | feature | hindsight | causal 16 s |
  |---|---|---|
  | fold_vote | +0.005 | +0.008 |
  | sfold_snareD | +0.011 | +0.007 |
  | K_snare | +0.004 | +0.005 |
  | cc_chosen | +0.002 | +0.000 |
  | sfold_onsets | +0.004 | +0.001 |

  Every other feature is within ±0.002 on both columns.
- **Why they are small:** removing one of a near-duplicate pair costs nothing, because its twin covers it. The fold's hindsight marginal is 0, since `fold_H2` and `fold_S1` cover it. Leave-one-out marginals therefore understate a family's value. The combination stage should drop whole families (§4.28's groups) as well as single features.
- PL_u gives the same order (sfold_snareD +0.011 / +0.007, fold_vote +0.005 / +0.008, K_snare +0.004 / +0.004).

**Stability and repeatability** (shift 0).
- **Lock (label-based):** a flip means an anchor's lock changes. The unlocked stretch runs from lock lost to lock regained. τ is the time to re-lock after each of the 9 label breaks.
- **The chip's own lock:** reported for the K rows only, from `--pl-dump`.
- **Flicker:** the share of consecutive same-period cycles whose mask changes.
- **Spread:** each track's PL_f max − min over the 5 shifts, as a mean over tracks.

| feature | lock flips/min | unlocked stretch s | τ at breaks s (not locked, of 9) | lock share | chip lock (K rows): locked / flips/min | flicker | PL_f spread over shifts |
|---|---|---|---|---|---|---|---|
| fold | 4.64 | 9.6 | 11.5 (1) | 0.22 | – / – | 0.55 | 0.030 |
| sfold_kicks | 6.33 | 5.4 | 14.2 (2) | 0.26 | – / – | 0.36 | 0.054 |
| sfold_kicks_ng | 5.57 | 6.3 | 11.4 (1) | 0.22 | – / – | 0.42 | 0.056 |
| sfold_onsets | 7.70 | 6.0 | 13.3 (2) | 0.16 | – / – | 0.64 | 0.041 |
| sfold_snareD | 7.71 | 4.7 | 15.8 (3) | 0.19 | – / – | 0.44 | 0.056 |
| sfold_pump | 5.62 | 5.7 | 12.2 (1) | 0.21 | – / – | 0.43 | 0.061 |
| 1x | 5.23 | 4.0 | 17.7 (3) | 0.25 | – / – | 0.09 | 0.078 |
| 1x_ng | 4.68 | 4.3 | 17.5 (3) | 0.21 | – / – | 0.11 | 0.066 |
| 1x_slot | 4.80 | 4.2 | 17.5 (3) | 0.24 | – / – | 0.08 | 0.059 |
| 1x_pump | 4.27 | 4.7 | 18.9 (4) | 0.20 | – / – | 0.11 | 0.069 |
| fold_pf | 5.22 | 8.8 | 15.7 (2) | 0.24 | – / – | 0.56 | 0.045 |
| fold_H2 | 4.57 | 9.3 | 15.3 (3) | 0.22 | – / – | 0.55 | 0.032 |
| 1x_H2 | 4.74 | 4.1 | 19.3 (4) | 0.24 | – / – | 0.09 | 0.079 |
| fold_int | 6.36 | 7.0 | 16.8 (3) | 0.21 | – / – | 0.63 | 0.037 |
| K | 6.33 | 5.4 | 14.2 (2) | 0.26 | 0.43 / 1.53 | 0.36 | 0.054 |
| K_freeze | 6.66 | 6.2 | 11.8 (1) | 0.27 | 0.46 / 1.72 | 0.46 | 0.052 |
| K_hold | 5.80 | 5.9 | 16.6 (1) | 0.26 | 0.42 / 1.59 | 0.12 | 0.059 |
| K_snare | 9.82 | 4.4 | 11.0 (1) | 0.31 | 0.43 / 1.81 | 0.46 | 0.049 |
| fold_S1 | 5.26 | 8.9 | 14.0 (3) | 0.23 | – / – | 0.54 | 0.035 |
| fold_S1_exact | 5.44 | 8.7 | 11.8 (2) | 0.24 | – / – | 0.55 | 0.043 |
| fold_vote | 4.91 | 8.1 | 9.5 (1) | 0.22 | – / – | 0.55 | 0.039 |
| cc_chosen | 6.30 | 4.5 | 18.7 (3) | 0.26 | – / – | 0.28 | 0.088 |
| ps_table | 5.38 | 5.5 | 17.2 (3) | 0.24 | – / – | 0.27 | 0.075 |
| ps_chosen | 5.74 | 4.2 | 16.3 (3) | 0.26 | – / – | 0.11 | 0.083 |
| oracle | 10.94 | 4.4 | 15.0 (2) | 0.39 | – / – | 0.46 | 0.049 |

**Where the restored structures beat the current architecture** (cells whose 95% interval is above 0).
- **`cc_chosen` (the cycle choice):**
  - **Against the fold:** above it on phase-unstable windows (+0.029), medium density (+0.019) and dense windows (+0.067). The tracks whose own interval is above 0 are amapiano-vibez (+0.048), dnb-liquid-jungle (+0.174) and techno-machine-drum (+0.127). trance-infected-vibes is also up (+0.062).
  - **Against K_snare:** above it only on dense windows (+0.046). That cell is 2 tracks and rests on amapiano-vibez (+0.157 against the fold there; afrobeat-feelgood-groove −0.023). It is below K_snare on every other condition. Per track it beats K_snare only on trance-goa-mantra.
  - **Against S3's 1x, which it extends:** −0.008 on the mean, 7 tracks up and 7 down. Up: edm-trap-electro +0.054, garage-uk-2step +0.048, breakbeat-drive +0.040, dubstep-edm-halftime +0.027, techno-minimal-emotion +0.026. Down: reggaeton-fuego-lento −0.183, trance-party −0.067, dnb-liquid-jungle −0.030.
  - **Its weak spot:** the first 8 s after a label break, at −0.128 against the fold. That is on 6 tracks: dnb-energetic-breakbeat −0.18, reggaeton-fuego-lento −0.19, techno-machine-drum −0.17 and trance-party −0.12. τ at the breaks is 18.7 s, against the fold's 11.5 s. Its PL_f spread over shifts (0.088) is the widest of any feature.
- **`ps_table` (the pattern-sequence table):** above neither the fold nor K_snare on any condition. Against 1x it is −0.031, 5 tracks up and 12 down. Its wins against the fold are trance-infected-vibes (+0.126) and dnb-liquid-jungle (+0.111). It loses techno-minimal-emotion (−0.172) and techno-dub-groove (−0.115).
- **`ps_chosen` (the table where its own choice picks it):** above the fold and K_snare on dense windows only (+0.055 against the fold; amapiano-vibez again). Against 1x it is −0.018, 3 tracks up and 11 down.
- **Reading:** the two removed structures add little that S3's 1x doesn't already give. Their errors are the S3 family's, and they do worst at re-entry, the weakness the current architecture covers with `K_snare` and the fold. Their largest single-track gains (dnb-liquid-jungle, techno-machine-drum, trance-infected-vibes, amapiano-vibez) are tracks where 1x also gains against the fold. In the causal choice, `cc_chosen` is picked on 5% of windows.

**What each feature covers, for the combination stage** (descriptive; no decision):
- **`K_snare`:**
  - The best fixed feature (+0.080 over the fold, 15 of 18 tracks up).
  - Its interval excludes 0 on every condition except dense (2 tracks), re-lock 8–30 s (−0.001), Q_compiled high (+0.047) and Q_min_pl low (2 tracks).
  - Its largest cells are period right (+0.103) and bass-heavy kicks (+0.095).
  - It has the most label-lock flips of any predictor (9.8 a minute) and a short τ at the breaks (11.0 s; only `fold_vote` is shorter, at 9.5 s).
- **`sfold_snareD`:**
  - The most independent errors, and the largest hindsight marginal.
  - It wins where the kicks are bass-heavy (+0.100), the phase is unstable (+0.048) or the track isn't 4otf (+0.039).
  - It loses on clean kicks (−0.051), stable phase (−0.058) and the strongest Q_compiled windows (−0.187).
  - It complements kick-driven predictors rather than replacing them.
- **`sfold_onsets`:**
  - It loses overall (−0.058) but wins where the others are weakest: period wrong (+0.030), phase unstable (+0.053), no S1 lock (+0.129, 2 tracks) and not 4otf (+0.040).
  - It is worst on 4otf tracks (−0.211).
- **`fold_vote`:**
  - Neutral on the mean (−0.001), but the largest causal marginal (+0.008).
  - It wins period-wrong (+0.029), phase-unstable (+0.023) and dense windows (+0.105).
  - afrobeat-feelgood-groove alone gains +0.21; techno-dub-groove loses −0.09.
  - Its family series came from `period_whatif`'s mirror replay of S2's vote in this run. Since 2026-12-11 it comes from the C++ (`--vote-dump`), and the row is unchanged to the third decimal (next section).
- **`fold_S1` / `fold_S1_exact`:**
  - Small gains (+0.011, +0.003), concentrated where the period is wrong (+0.025, +0.031).
  - They are the fold's errors otherwise (0.98 and 0.93 correlation with it).
- **`fold_pf` and `fold_H2`:**
  - Small but consistent: +0.013 and +0.006, with no track down beyond its noise.
  - `fold_pf` is positive on every condition except no lock and Q_min_pl low (2 tracks each), from +0.001 to +0.027.
- **S3's 1x and its inputs:**
  - The kick gate helps 1x: `1x` +0.021 against `1x_ng` −0.001.
  - The slot weights and the pumping score do not help: `1x_slot` +0.016, `1x_pump` −0.008.
  - The family's strength is dense windows (+0.071, 2 tracks). Its flicker is low (0.08–0.11). It is weakest just after a break (−0.05 to −0.08 at 0–8 s).
- **The kick gate for the fold's rule:** `sfold_kicks` +0.056 against `sfold_kicks_ng` +0.023. The ungated events win where the period is wrong or the track isn't 4otf, and lose on 4otf (−0.031).
- **`fold_int`** (4g off) is below the fold on almost every condition (−0.026 overall, 3 of 18 tracks up).
- **The trust Q:** most feature gains over the fold are larger where Q_compiled is low (for example K_snare +0.088 low against +0.047 high, sfold_kicks +0.065 against +0.018). Where the chip trusts the fold, there is less left to add.
- **Repeatability:** the fold family has the tightest spread over sub-frame shifts (0.030–0.045). The S3 family and the restored structures have the widest (0.059–0.088). The K rows sit between (0.049–0.059).

**Pending rows** (updated 2026-12-11):
- **4b slot seeding:** retired before it merged (#441), so there is no row. It returns only as a C++ harness switch.
- ~~**`fold_vote`'s series**~~ **done 2026-12-11:** from the C++ (`--vote-dump`, #455); the row is unchanged (next section).
- **The chip as the data source:** box runs of the chip-recorded masks through `score_masks`, with the run's seek offset in the lag, are designed but not run.
- ~~**Group marginals**~~ **done 2026-12-11:** next section.
- **`1x_ng`, `1x_slot`, `1x_pump`** still replay S3 in Python (`s3_xref`, `kick_choice_whatif`). `1x_ng` could now come from the C++: a `--no-kick-gate=1` run with the couplings replayed (`--s3-couple-from`). The two weighted forms have no C++.

### The snare memory by PL and the group marginals (2026-12-11; host-harness screening)

§7 Next item 5 (the snare memory re-judged by PL) and item 8's first step (group marginals), on the 18 complete reviews. The rows were pre-registered in §4.28 before this run. Like the section above, this is a screen for the combination stage. **No combination is decided and nothing on the chip changes.**
- **Run:** tracker-study 48719646237, `contribution`, branch `snare-pl-groups` at `054ac733` (staging `7543426b` plus #455). Truth: blinky-corpus main `91fcacb`. The test gate passed first: L0, L2 with the restored build, the C++ units and the four host-switch mutants. Shifts: 0, ±1/4 and ±1/2 frame. No minor flags are pinned.
- **Checks passed:**
  - The restored build equals today's harness in every other output on all 31 runs.
  - Its removed fields equal the pre-#402 firmware's on all 2696 calls compared.
  - **The 180 snare-memory runs (18 tracks × 5 shifts × snare and high) moved nothing but S3.** Frame dump, ACF trace, pattern dump, snare, phase and pattern-lock dumps were byte for byte; so were every signals-trace input, S1's outputs, the event totals and the kick evidence.
- **Every earlier row is unchanged** to the third decimal, `fold_vote` included. Its series now comes from the chip's own vote (`RhythmSignals::kickHighVote`), so the mirror's replay of S2's vote matched the C++.

**The pre-registered rows** (B minus A per track, the windows both count; primary rows: Holm within each reading, both readings must decide; secondary rows: BH)

| row | PL_f: mean [95%], up/down of 18 | PL_u: mean | adjusted p (f / u) | reading |
|---|---|---|---|---|
| **P1** `cc_snareD − cc_high` (the old bar by PL) | +0.005 [−0.072, +0.079], 11/7 | −0.000 | Holm 0.91 / 1.00 | within noise (PL_f up, PL_u down) |
| **P2** `(1x ∪ cc_snareD) − 1x` (beside the kick memory) | −0.012 [−0.037, +0.010], 10/8 | −0.006 | Holm 0.77 / 1.00 | within noise (both down) |
| S1 `1x_snareD − 1x_high` | −0.046 [−0.168, +0.074], 6/12 | −0.048 | BH 0.57 / 0.56 | down |
| S2 `ps_table_snareD − ps_table_high` | +0.017 [−0.048, +0.090], 9/9 | +0.012 | BH 0.68 / 0.77 | up |
| S3 `(1x ∪ 1x_snareD) − 1x` | +0.007 [−0.004, +0.022], 7/6 | +0.007 | BH 0.57 / 0.56 | up |
| S4 `(K ∪ cc_snareD) − K_snare` | −0.051 [−0.083, −0.016], 5/13 | −0.044 | BH 0.055 / 0.046 | down |
| S5 `1x_snareD − fold` | −0.111 [−0.201, −0.026], 3/15 | −0.123 | BH 0.055 / 0.046 | down |
| S6 `ps_table_snareD − fold` | −0.102 [−0.174, −0.029], 4/14 | −0.111 | BH 0.055 / 0.046 | down |
| S7 `cc_snareD − fold` | −0.067 [−0.149, +0.008], 6/12 | −0.075 | BH 0.22 / 0.19 | down |

- **Neither primary row passes.** The memory forms on snare D lock in no better than on the chip's old high-band events (P1). United with S3's kick 1x, the snare cycle choice doesn't add to it (P2).
  - **The old T3s gain disappears under PL.** On T3s the snare events were +0.067 over the high band, in the chosen form (§7 item 6). PL scores kicks and snares together as anchors, above chance, so a memory that predicts only snares predicts half the anchors at best.
  - **P1's tracks down** (a later investigation, not a veto): breakbeat-drive, dnb-liquid-jungle, dubstep-edm-halftime, reggaeton-fuego-lento, techno-minimal-emotion, trance-infected-vibes, trance-party (−0.43).
  - **The non-four-on-the-floor mean:** P1 +0.019, P2 −0.000.
- **The chip's existing way of adding snares wins.** `K_snare` (the fold's rule on the gated kicks and the snare events) is ahead of the lock signal united with the snare memory by 0.051 (S4; BH 0.055 on PL_f, 0.046 on PL_u), with 13 of 18 tracks down. Putting the snare events into the fold's rule beside the kicks beats predicting them from a separate memory.
- **Alone, each snare form is far below the fold** (S5–S7, −0.07 to −0.11), as expected of a snare-only predictor scored on kicks and snares.

**The snare forms by condition** (PL_f, each minus the fold; **bold**: the block-bootstrap interval excludes 0; tracks counted as in the section above)

| condition | `1x_snareD` | `ps_table_snareD` | `cc_snareD` | `cc_high` | `1x ∪ cc_snareD` | `1x ∪ 1x_snareD` | `K ∪ cc_snareD` |
|---|---|---|---|---|---|---|---|
| all (18) | **−0.111** | **−0.102** | **−0.067** | **−0.072** | +0.009 | **+0.028** | **+0.029** |
| phase unstable (11) | **−0.014** | −0.007 | −0.004 | **−0.038** | **+0.022** | **+0.022** | **+0.042** |
| bass-heavy kicks (13) | **−0.077** | **−0.047** | +0.016 | +0.011 | +0.006 | +0.012 | **+0.038** |
| dense (2) | **+0.038** | **+0.048** | **+0.056** | **+0.050** | **+0.064** | **+0.068** | **+0.032** |
| relock 0–8 s (6) | **−0.178** | **−0.087** | **−0.157** | **−0.087** | **−0.063** | −0.068 | +0.026 |
| not 4otf (11) | **−0.026** | **−0.026** | **−0.027** | **−0.046** | **+0.023** | **+0.040** | **+0.044** |
| 4otf (7) | **−0.243** | **−0.222** | **−0.130** | **−0.113** | −0.012 | +0.009 | +0.006 |
| Q_compiled high (8) | **−0.280** | **−0.273** | **−0.242** | **−0.259** | −0.021 | −0.002 | −0.019 |

- **The unions help where the kicks are weak:** phase unstable, not 4otf, bass-heavy kicks. These are the same conditions where `sfold_snareD` and `K_snare` win. They lose little where the fold is strong (4otf and Q_compiled high: −0.021 to +0.009). Against the kick 1x alone, though, the difference is within noise (P2, S3).
- **Re-entry is the snare memory's weak spot:**
  - τ at the 9 label breaks is 24–28 s for the three snare forms, which are not locked by 30 s at 6, 7 and 9 of the 9 breaks. The fold takes 11.5 s and `K_snare` 11.0 s.
  - S3 freezes through a break, then resets after 30 s of silence. On sparse snare events the silence clock, which reads S3's own events, runs out more often than on kicks. Its lock share is 0.05–0.10, against the kick 1x's 0.25.
- **Repeatability is the widest of any row:** the spread over shifts is 0.095–0.099, against the kick 1x's 0.078.
- **Error correlation:** the snare forms correlate 0.64–0.68 with each other, 0.35–0.46 with `sfold_snareD`, and 0.22–0.37 with every kick-driven row. These are the most independent errors yet. But in the ceilings they are picked on only 1–3% of windows (hindsight and causal), and their leave-one-out marginals are 0.001–0.003.

**The ceilings with the snare forms in the pool:**
- **Hindsight oracle:** +0.424 PL_f, against +0.417 without them.
- **Causal at 16 s:** +0.329, against +0.330 without them.
- **Best fixed feature:** `K_snare`, +0.316, as before.
- The three new pool features raise the hindsight ceiling slightly and leave the causal one where it was.

**Group marginals** (PL_f; each track on one window mask: the windows every pool feature counts; means over tracks; PL_u gives the same order). Hindsight is the oracle's own objective, the mean per-window PL; micro is the micro PL of the oracle's choice; causal is at 16 s.

| family (features) | removed: hindsight / micro / causal | alone: hindsight / micro / causal |
|---|---|---|
| every family | – | +0.429 / +0.424 / +0.329 |
| **snare** (`sfold_snareD`, `K_snare`, `1x_snareD`, `ps_table_snareD`, `cc_snareD`) | **+0.024 / +0.027 / +0.014** | **+0.353 / +0.384 / +0.311** |
| period (`fold_S1`, `fold_S1_exact`, `fold_vote`) | +0.011 / +0.010 / +0.008 | +0.294 / +0.287 / +0.255 |
| kick events and K (`sfold_kicks`, `sfold_kicks_ng`, `sfold_pump`, `K`, `K_freeze`, `K_hold`) | +0.009 / +0.010 / +0.004 | +0.326 / +0.345 / +0.295 |
| fold (`fold`, `fold_pf`, `fold_H2`, `fold_int`) | +0.004 / −0.002 / −0.000 | +0.304 / +0.294 / +0.256 |
| onsets (`sfold_onsets`) | +0.004 / +0.004 / +0.002 | +0.178 / +0.178 / +0.178 |
| restored (`cc_chosen`, `ps_table`, `ps_chosen`) | +0.004 / +0.005 / −0.001 | +0.267 / +0.275 / +0.254 |
| S3 kick memory (`1x`, `1x_ng`, `1x_slot`, `1x_pump`, `1x_H2`) | +0.003 / +0.002 / +0.001 | +0.255 / +0.278 / +0.262 |

- **The snare family carries the most:**
  - Removing it costs the most by every measure (+0.024 hindsight, +0.014 causal).
  - Alone it is the best family: its causal ceiling of +0.311 is within 0.018 of every family's +0.329.
  - The value is in `sfold_snareD` and `K_snare`, not in the memory forms. Leave-one-out, the memory forms add 0.001–0.003, and `sfold_snareD` +0.008 (hindsight).
  - `K_snare` carries the kicks as well, so "snare alone" is really kicks and snares through the fold's rule.
- **The period family is second on removal** (+0.011 hindsight, +0.008 causal), almost all of it `fold_vote`'s (its leave-one-out causal marginal is +0.008). Its windows are the ones where the fold's period is wrong.
- **The kick events and K come next** (+0.009 / +0.004). `K_snare` covers most of what they bring.
- **Covered by the others (removal ≤ 0.004, causal ≤ 0.002): the fold, the onsets, the restored cycle choice and table, and S3's kick memory.**
  - The fold family's causal marginal is 0: the period family's variants are the fold at other periods.
  - S3's kick memory, the family the chip's `repPred` and the restored structures build on, is the least needed by removal (+0.003 / +0.001).

**Complementarity** (PL_f, hindsight: the ceiling of two families together less the better alone; ≥ 0):
- **Highest:** S3 kick memory with onsets (+0.028), then each of fold, period, onsets and kick events with the restored family (+0.025 to +0.026), and period or fold with kick events (+0.024).
- **Lowest:** fold with period (+0.014) and snare with onsets (+0.012), which are near-duplicates in error.
- **Snare with any family but the onsets is +0.017 to +0.021** (with the onsets +0.012, above). It is lower than the top pairs partly because the snare family alone already reaches the highest single-family ceiling.
- **Reading:** the families that miss in different windows are the memory-like ones (S3, restored) against the event-driven ones (onsets, kick events, the fold). As a choice on past windows, though, the causal ceiling moves only from the best family alone (+0.311) to every family (+0.329).

**What a chip confirmation of each candidate needs** (the box measures the chips' own masks, §4.27, #452; the fold row is now in the stream, #454):
- **`K_snare`** (best fixed, and the core of the best family): on both chips already (#443) and measured on the box (job `0411d2d3e88d`). Nothing new is needed.
- **`sfold_snareD`** (the fold's rule on snare D alone; the largest single leave-one-out hindsight marginal): a `PatternLockSignal` variant on the snare events only. That is one more `--pl-variant`/`plvariant` value beside `K_snare`, at no extra state. The box then captures it like the other variants.
- **`fold_vote`** (the period family's value): the period what-if is a harness-only filter (`--family`). On the chip it needs the vote's family as a filter in the decision path, behind a setting. That is §4.5's 4c-adjacent change, and it is not reported only.
- **The snare memory forms:** not candidates on these results (P1 and P2 within noise, S4 a loss). A chip confirmation would need `s3Events` as a chip setting, plus the cycle choice back on the chip (removed in #402; 352–916 B on the nRF52840).
- **A causal choice among the families:** this rule reads past labels, so it has no chip form yet. A label-free choice would come first: for example the chip's own lock flag per variant (`plk`), as §4.27 reads it.

**For the combination stage** (no decision):
- The snare family through the fold's rule (`K_snare`, `sfold_snareD`) is what the whole most depends on.
- The period vote's family adds where the period is wrong.
- The kick memory, the restored structures and the fold variants are covered by the rest.
- The snare memory is not a candidate on PL.

### The evidence vote (2026-12-12; §4.29, §7 Next item 8; host-harness screening): not adopted

**Verdict by the registered screen rule:** a candidate goes to the box only if its mean PL_f and PL_u are both above `K_snare`'s. Neither is, so the box wasn't used and **`K_snare` alone is the answer**.

Run 49022516468 (`contribution`) on `368130dd`, corpus main, 18 reviews; the test gate passed first. PL at h = 1, means over tracks:

| | own PL_f | own PL_u | against `K_snare`, PL_f | PL_u | tracks up/down (PL_f) | Holm p (PL_f, two-sided) |
|---|---|---|---|---|---|---|
| fold | +0.236 | +0.251 | | | | |
| `K` | +0.293 | +0.298 | | | | |
| `K_snare` | **+0.322** | **+0.328** | | | | |
| P1 `V_eq` | +0.289 | +0.296 | −0.034 [−0.068, −0.004] | −0.032 [−0.066, −0.003] | 7/11 | 0.116 |
| P2 `V_share` | +0.307 | +0.314 | −0.015 [−0.045, +0.008] | −0.014 [−0.043, +0.009] | 8/10 | 0.326 |

- **Neither loss is decided** (both rows read "within noise"), but the question was whether a vote gains, and neither mean does.
- **Both beat the fold** (secondary): `V_eq` +0.052 (BH q 0.046), `V_share` +0.070 (q 0.012). That is why the reference had to be `K_snare`: against the fold alone, both would have read as gains.
- **The adaptation helps the vote, not enough** (secondary): `V_share` − `V_eq` +0.018 in PL_f (q 0.042; PL_u q 0.052), 13 tracks up, 5 down. Its weights stay near equal: per-track means from 0.17 to 0.37.
- **The losses concentrate.** For `V_share`: techno-minimal-01 −0.205, trance-infected-vibes −0.080, techno-deep-ambience −0.073. Its largest gains are techno-dub-groove +0.055 and edm-trap-electro +0.053. Without techno-minimal-01 its mean is −0.004 (computed afterwards, descriptive only), still not a gain.
- **The vote doesn't lock better:** the chip's lock is on for 0.455 of the cycles with `K_snare`, 0.443 with `V_eq` and 0.453 with `V_share`.

**What this does and doesn't say.**
- It closes this vote, with these sources and constants. They aren't tuned on these tracks now that the numbers are known.
- It doesn't isolate the cause. The vote differs from `K_snare` in two ways: it adds the onsets and the fold, and it folds the kicks and snares apart instead of together.
- With §4.28's causal choice (+0.014 over `K_snare`, reading past labels), two ways of combining today's predictors have now found little or nothing above `K_snare`. Better kick and snare events look like the larger lever; that is a reading of the two results, not a measurement.
- The vote's time on the chips was never measured: the hardware test runs the default variant.

### The human grid fixed (2026-12-04, blinky-corpus#57)

M1 and M2 found two faults in `track_grid`, the grid fitted to the human kicks and snares. D4's bar columns, M1, M2, phase 0, §6's human-bar numbers and the section seeds all count bars on it. Both faults are fixed in the corpus, from what the labels can decide, with L0 known answers and must-fail mutants (`tests/test_track_grid.py` there).

- **The beats.** `bar_phase` tried only the four beats from `fit_grid`'s `t0`, which is a point of the 16th grid, not a beat. The beats are now the 16th phase whose positions hold an onset most often (Povel & Essens' clock):
  - a kick and a snare together are one onset;
  - only onsets on the straight grid (12 ms) count, so swing can't move the beats.
- **Bar 1.** It is the beat with the most kicks on 1, plus snares on 2 and 4 where they are a backbeat: on both, in at least half the bars with a snare on either.
  - A lone clap a bar gets no beat. There is no beat-3 rule.
  - Ties go to the kicks' entries: the first kick, and the first after 2 bars without one.
  - **The limit:** a half-bar-symmetric pattern whose kicks come in on beat 3 reads half a bar off.
- **The 3/2 tempo.** #279 called the heavy-triplet case undecidable, and from the beats it is. The bar decides it: the pattern repeats every 4 true beats, which is 6 at 3/2 the tempo. `three_halves` keeps 3/2 or 2/3 of the fit where the hits repeat at that tempo's bar (or two bars) by 0.2 more.
  - The human labels never locked to 3/2: the BPM is unchanged on all 15 reviews.
  - It undoes ADTOF's 192 BPM on techno-minimal-emotion (below) and all 6 clip-level locks of the corpus's 30 s clip check (68 of 68 clips now fit).

**Per review, old → new** (the BPM and the 16th fit are unchanged on all 15):

| track | origin moved | why |
|---|---|---|
| afrobeat-feelgood-groove | +2 16ths | Its four-on-the-floor kicks were on the old grid's "and"s. Bar 1 is the beat with the most kicks (70 vs 61/59/58). |
| dubstep-edm-halftime | +2 16ths | The old beats put the clap on an "and". The kicks tie on three beats and the one clap a bar is no backbeat, so the kicks' entries (3 of 3) decide: kick on 1, clap on 3. |
| edm-trap-electro | one beat | The beats were right; M2's "3 16ths" was the double-counted unison (M2, above). Bar 1 moves to the kick: the old score took the lone clap as a snare on 2. Now: kick on 1, clap on 3. |
| reggaeton-fuego-lento | an 8th and a beat | The beats are on the kicks (onsets 117 vs 30). Bar 1 is the beat with the most kicks (47 vs 33). |
| techno-dub-groove | a 16th and a beat | Its four-on-the-floor kicks were on the old off-16ths (167 vs 68 onsets). Bar 1 by kicks: 49 vs 48/36/33. |
| the other 10 | 0 | |

A cross-check, not truth: the archived consensus beat labels' downbeats agree with the new bar 1 on every review but techno-minimal-01, where the consensus itself splits 62/54.

**The reviewer's three notes** (the drawn grid's bar 1 a beat off on afrobeat-feelgood-groove and techno-machine-drum; techno-minimal-emotion drawn at 192 BPM against labels at 128). The drawn grid is not this grid: the reviewer draws the suspect map's (`edm/drums_suspect/`), fitted to ADTOF's hits. The section seeds use the human grid.
- **techno-minimal-emotion:** ADTOF's kicks and snares fit 192, a 3/2 lock. The human labels fit 128, and the fixed code gives 128 on ADTOF's hits too (a corpus test).
- **techno-machine-drum:** ADTOF puts false snares on beats 1 and 3, which read as a backbeat a beat early. The fixed code still puts ADTOF's bar 1 there. On the human labels, old and new, bar 1 is the beat with the kicks (52 vs 49), where the consensus downbeats are too.
- **afrobeat-feelgood-groove:** the drawn bar line sits 6 16ths before the new human bar 1, off the beats.
- **What changes what the owner sees:** the fix changes the drawn grid only when the suspect maps are regenerated (that needs the Spark features), or if the reviewer draws the seed file's human grid on reviewed tracks. Neither is done here.
- **The section seeds** were regenerated on the new grid (#57). No owner markers existed to move.

**What the re-runs changed** (M1, M2, phase 0 and D4 above; old → new in each):
- **No conclusion and no §7 decision changes:**
  - D4's split is the same (timing 4, pattern 4, neither 6), and so is the bar-against-multiple count (10 better, 4 worse).
  - M1's two-bar rule is met on the same two tracks (dubstep's P2 − P1 is now +0.47).
  - M2's largest |off − on| with enough hits is still 6.1 ms, so no swing-aware slots.
  - Phase 0's means move by at most 0.01.
- **Also re-run,** because they read the origin:
  - **`drum_errors` (47411991951):** only the place in the beat of the off-pattern false detections moved, which now reads on the true beats: on the beat 326 → 186, 8th 1026 → 1051, 16th 1013 → 1128. Every count, rate and miss kind is identical.
  - **`snare_stage_a` (47411987313):** its detection tables (F, AUROC, the fold weights) are identical. Its pattern table moved on the 5 tracks:
    - the score's top slot matches the human one on 6 of 15 (was 7): trap's three near-equal snare slots now rank differently;
    - the band events' top slot matches on 9 of 15 (was 8);
    - the S3 and 32-slot table repPred means move by at most 0.007 (human S3 no forgetting 0.711 → 0.718).

    The snare research's numbers (its 11-track tables) aren't affected.
- **Not re-run, and why:**
  - Phase 1 (`confidence`), D1–D3 (`oracle`, `bias_tracks`, `offset`, `fold`), `phase2` and 4a (`trust`) read only the grid's beat, and no tempo moved.
  - `snare_stage_b`'s score path never touches the grid (`test_snare_stage_b` checks it), so its weights and detections can't move. Only its pattern report reads the origin, and it would move as stage A's did.
- **M3** doesn't use the grid.

## 10. Open questions

1. **Snares. Answered (2026-12-13/14):** stage D's snare score runs on both chips (§7 item 6), and its events are the lock signal's evidence: K_snare folds them alone (cut-off 0.05, #499; no kick events, #501). The research behind it is `SNARE_DETECTION_RESEARCH_2026_12.md`.
2. **The ×3 family.** Are 3-beat cycles ever right on the reviewed material, or is every ×3 lock an error? S1's L5 run answers it.
3. **Q's final shape.** Decided by which signals earn a vote, not chosen in advance.
4. **D1 answered it:** the period decision is the bottleneck, not the kick signal (§9). Phase 2 leads with S1 and S2, and S2 gains a kick-plus-snare-band vote.
5. **`repS` after phase 3.** It stays an offline label-free consistency metric. `repPred` is the on-chip predictability of un-biased kick events. They share no inputs and are never tuned against each other.
6. **Signals beyond kicks, snares and bass energy** (`PATTERN_RECOGNITION_RESEARCH_2026_12.md`, researched 2026-12-03). Its four owner questions are **answered** (2026-12-04, its §7):
   - a teacher for an S3 rhythm network: **answered**, no new model training for now (§4.23);
   - phrase-level prediction in scope: **answered**, useful, low priority, after section truth (§4.21);
   - section boundaries on the reviewed tracks: **answered**, the owner's markers in the drum reviewer, with seeds to correct (§4.20);
   - hats as period evidence: **answered**, yes, reported only, judged on the full system (§4.16).

   Still open:
   - ~~**Can S3's held cycle be a bar**~~ **No longer decides anything (2026-12-15):** the two-bar memory missed its bar (§4.18) and went out with the pattern-sequence table and the cycle choice (#402). A bar-long memory came back on the lock signal's side, as a multiple of the tracker's cycle (§9, "Recall and a bar-long memory, together"; K_soft, not adopted).
   - **Can M1 decide the phrase items** with so few phrase events per track (research §5)? If it can't, phrase position and the crash stay unbuilt rather than being built on thin evidence. Waits on section truth (§7 item 11, the owner's corrections).
   - **Which features stay on the nRF52840**, once each is measured (§8). The owner's rule: as many as possible, trimmed by measured impact.
   - ~~**The phase filter on the chip.**~~ **Closed (2026-12-15):** it missed its bar at every horizon (§4.17), so there is nothing to port.
   - **When to look at NN assistance again** (owner answer 1: after programmatic detection). If a rhythm network returns, its targets must respect CLAUDE.md's rule against beat-tracker output (§4.23).

7. **Loose ends (2026-12-04). Each is closed unless marked open** (reviewed 2026-12-15); the details are in §9 and the PRs.
   - **trance-infected-vibes under 4g:** explained 2026-12-05, no fix. 4g is right, and the integer fold was right by accident: its drift smeared two bass notes per beat below the peak threshold (§9, "4g on the reviews").
   - **reggaeton-fuego-lento from 86 s:** fixed (#298). The study's S1 wasn't the chip's: it locked at another member of the family and ran on the pattern dump's wraps. Now one lock rule runs on every side (`phase2_study.cycle_lock_of`), the studies read the tracker's cycle reports, and an L3 check (`rhythm_xref.cross_reference`) compares the study's S1 with the chip's at every decision. Every study's T3 then moved to the tracker's own cycles (#303) and to the known lag (#310).
     - **Open, minor:** D4's emulated fold searches to +13 to +32 ms on the right-period tracks, probably the bass-flux delay left in the emulation. It is inside ±50 ms, and no decision rests on it.
     - **Proposed, not built (S1 is reported only):** a canonical S1 lock, the family member in the beat range, so that two locks of one family can't disagree about a ×8. S1 as the lock signal's cycle added only +0.002 (§9, "What limits K_snare now").
   - **The studies' detection lag:** resolved (#296). `harness_lag.py` holds the rig's calibrated lags; the search is a cross-check.
   - **Stale snare weights:** refitted (#304). Stage B's choice of threshold rule is unstable across truth sets, so it is stated rather than chosen.
   - **The nRF52840's late frame** (`frames_late` 1 in some hardware runs from 2026-12-03): `frames_late` now blocks in the hardware test (blinky_time's strict rules), and the hardware tests pass with it at 0 (most recently #507's, 2026-12-14).
   - **The memories against a sub-frame shift of the cycle starts:** two causes fixed (S3's snap floor; the snare memory study's late events). The table's circular snap was fixed, then the table was removed (#402). What remains is noise: a change under about 0.1 per review, or 0.03 in the mean, between cycle sets a fraction of a frame apart.
   - **Open (the owner's, for later): trap under the kick gate.** The gate costs trap 0.054 at 1×. A clap shares the kick's slot on two-beat cycles, and its kicks score just under β. It isn't 808s (`trap_diag.py`). The lock signal no longer reads kick events (#501); the fold's lock still does.
   - **The cycle choice's pointer random walk:** fixed (#362), then removed with the cycle choice (#402).
   - **The snare memory's one global tau:** superseded. The snare memory isn't on the chip, and the lock signal's snare cut-off was chosen on the chips' own mic recordings (0.05, #499).
   - **Open: the render-activity check** on the nRF52840 sat at its bar after 4g (0.050–0.056 against 0.051). blinky_time#576 then moved its reference to just before the next hit, not inside Fire's burst. Whether the check is now too lenient is unverified.

8. **Open actions from the 2026-12-07 review** (five independent reviewers covering every change from 2026-12-04 to 12-07, checked against the cited papers and reference code). The fixes are in git and §9: #347, #349–#352, #355–#363, #365, #369, #371, #373, #386, and blinky_time #581, #588.
   - **Closed since (reviewed 2026-12-15):**
     - CycleChoice's pointer: the cycle choice was removed (#402), and the phase filter's re-measure with it.
     - Every snare item: τ by held-out T3s, the L2 grid (now λ 30), the reset by average run length (h = 38), the lone-clap kits, the normaliser across songs, the known lag, the weak causality tests, and the held-out re-measure (§9, "The snare review's fixes" and "The kick-stream replay and the snare event lag fixed"; #371, #373, #386).
     - A debugger attach leaving DWT on: the firmware turns it off at boot (#355).
     - The owner's: b276 promoted to stable; `serial_dropped` blocking (blinky_time #590); `rsProfBytes` outside R6.
   - **Still open:**
     - the render-activity check's leniency since blinky_time#576 (item 7);
     - HueRotationEffect after a test pattern (low; it predates this work): its clock is `millis()`, and nothing restarts it when a pattern ends (the generator's clocks restart, `RenderPipeline::render`), so its hue jumps once by the paused span.
   - **To watch:**
     - The ESP32-S3 once stopped sending its stream for 28 s while its link read as connected. This may be an HWCDC transmit stall that #350 doesn't cover.
     - Own time (`rsCleanUs`) is often unknown for stages that run rarely, so the box then judges wall time.
   - **The owner's:**
     - More varied reviewed tracks (breakbeat, half-time, dancehall, live drums) would test features more fairly. The 18 reviews are mostly four-on-the-floor, and a variant chosen on them carries a winner's-curse risk.
     - The section-marker corrections (§7 item 11).

9. **The pattern lock score's open questions (§4.26, 2026-12-08): settled when it was built** (#407–#417), as §4.26 recommends: label breaks and owner markers side by side as boundaries; predictions in drumless stretches read both ways (false and unscored), with a verdict needing both; no entry weight in PL (the entry hit rate reported on its own); PL at h = 1 the one primary row per candidate (a Holm family of 4); the impact marker later; section markers at the nearest bar line. The options and sources are in §4.26.
10. **The decision between metrical levels (open, 2026-12-22).** Where the music repeats every two beats on one source and every beat on another (a backbeat over four-on-the-floor kicks, bass notes every two beats), both levels are right and they score alike. √m settles it for the lower level for good, and refuses real bars where the beats differ (PR #537's three scenario failures). A threshold test of "the bar is more than its beats" settles it by its verdict, which flips at the boundary (the nested-period test, shelved 2026-12-22). A period hold is ruled out (owner), and an HMM phase tracker is on the Don't-retry list (removed v64). The open question: what decides between two right levels, consistently, without either. Octave itself doesn't matter (patterns fold the same at any multiple); the flapping does. **Researched 2026-12-24** (§9, "The √m level rule and the decision between levels"): no reference decides between nested levels in one argmax. They decide the beat with its levels as support, and the beats per bar separately (Davies & Plumbley 2006). The answer is to make no level decision; a diagnostic what-if comes first.

## 11. Housekeeping found by the map (separate small PRs, no behaviour change)

- ~~`AudioControl.h:75, 81-82` documents a confidence fallback and a `max()` that don't exist.~~ Fixed 2026-12-03.
- `plpVarianceSens` is persisted and settable but never read. Removing it needs a settings-version bump; left for a settings PR.
- ~~Stale comments~~ (fixed 2026-12-03):
  - ~~`AT.cpp:1134-1136`: the PLP fold is bass flux, not broadband flux.~~
  - ~~`AT.h:87`: "NN-gated flux".~~
  - ~~The `beatStability_` stream comment.~~ `beatStability_` retired.
- ~~`AUDIO_ARCHITECTURE.md:189`: the slot check runs "every 4 beats"; it is every 4 cycles.~~ Fixed 2026-12-03.
- ~~`AT.h:278-279` and fw#26 attribute the same 0.60 → 0.67 to different changes.~~ The note was on the wrong line; it belongs to `tempoPriorWidth`, as fw#26 says. Moved 2026-12-03.
- ~~Source 2 writes the same mic level into every frame of a multi-frame update (`AT.cpp:134, 340`).~~ Fixed 2026-12-08 (#385): each frame's own 256 samples through the mic's normalizer (`AdaptiveMic::normalizeLevel` on `getFrameMeanAbs()`); the mic's own level is unchanged. Its five scenario failures were defects it exposed, not the level: A4 and the repetition check were the beat-peak lag (fixed by #389). **A11** was the kick stream: it carries A11's snares (76 of 167 events, identical on staging; the kick gate keeps them) on the beats without kicks. The per-frame level only moves the held cycle: source 2's beat ACF (0.43) now ties source 0's for pass 1's cross-source dedupe, so the decision alternates between 30/s2×1 and 60/s2×2 derived (scores 0.09 and 0.087), 41% beat cycles against 8%. On a beat cycle the truth's alternation is worth +0.19 to the table, and the snare events hide it (replayed: the chip's events −0.013, without the snares +0.192, the truth plus the snares −0.013). The L2 test now compares against the stream the chip gets, and the gain is asserted on A11 without snares (§4.18). **A7** was the offline new-slot reset counting the next kick a bin early beside the cycle's own, on 3 of 6 loop-jitter seeds either way (staging passed at CI's seed 1 by luck); fixed in the reference (§4.7). Measured (tracker-study 48043349780, 15 reviews, against staging d1a5f44+): drum F +0.000 [−0.001, +0.001], T3 +0.001 [−0.005, +0.005], T3 on all cycles −0.000 [−0.005, +0.004], T1 +0.002 [−0.009, +0.013], tempo error −0.05 pp [0.00, −0.13] (better); all within noise. Down beyond 0.02 at seed 1: edm-trap-electro T3 −0.024 and T1 −0.041, amapiano-vibez T1 −0.027. Over loop-jitter seeds 1–5 (diagnosis run 48053047806) edm-trap-electro averages T3 −0.009 and T1 −0.015 (+0.034 and +0.018 at seed 2) against staging's own seed spread of 0.084 and 0.094; amapiano-vibez's T1 is down on all five (mean −0.017, spread 0.028) with T3 +0.003 and tempo error unchanged. The means over the five seeds: T3 +0.003, T1 +0.004, drum F −0.000. Two checks it moved after #392: the S3 replay (rhythm_xref) now uses the chip's Q8 storage (`Q8Repetition`, as the table's replay since 12-07), because a remap to ×2 and back on techno-dub-groove summed the float reference's halves back onto the Q8 grid with other values than the chip's and failed at 1e-4 with the firmware right; and the table's PEAK_MIN mutant is 0.2 (0.6 changed no A1–A13 scenario with the per-frame level, and only A12 on staging). Follow-up (not built): pass 1's beat peaks are deduped across sources but pass 2 scores each on its own source's raw scale (source 0 about 1/20 of source 2), an implicit source weighting that a tie in normalized ACF flips (A11 above; A4 under the rounded lag).
- **The tempo ACF's beat-peak lag (found 2026-12-07 under #385; built, not merged, #389).** Pass 1 placed a peak at the rounded vertex of a parabola through three step-2 samples, which on a narrow peak rounds toward the middle sample (A4's 29.3-frame beat: 30 on a sharp source, so the integer fold drifted 0.7 frame a beat). Fix: the exact ACF at the grid lag and its odd neighbours. Scenarios: A4 holds the beat; A13 now finds the bar (the syncopation-derived bar from the 1.5-beat peak is 88 frames at the exact 33, not 84 at the rounded 32); A11's two-bar choice comes at its derived cycle (15, phase 3); A3 exposed an S3 defect, fixed with it (§4.7, remap against the lock). On the 15 reviews (run 48013008265, against staging) it is flat in the mean: T3 +0.001 [−0.022, +0.019], T3 on all cycles −0.000 [−0.023, +0.017], T1 −0.001 [−0.041, +0.033], drum F −0.000, tempo error +0.15 pp [−4.4, +4.9]; amapiano-vibez's tempo error 24.9% → 0.06% and techno-dub-groove's T3 +0.07, but dnb-liquid-jungle loses beyond its noise (T3 0.464 → 0.328, T1 0.710 → 0.485, tempo error 0.03% → 22%). dnb-liquid-jungle (171 BPM, beat 21.9 frames) exposed a second defect. Its 1.5-beat peak on source 2 reads 34 exactly (ACF 0.210 / 0.222 / 0.077 at 33 / 34 / 35; the rounded vertex said 33), and the syncopation-derived bar from 34 is 4 × round(68 / 3) = 92 (ACF 0.20). The 2.5-beat peak (55) derives the true bar 4 × 22 = 88 (ACF 0.54), but the derived candidates were deduped first-come within 10%, so 92 hid 88 and the 1.5-beat candidate won from 45 s to 70 s (score 0.019 against 0.010 for 92; with 88, 0.051). Fix: of two same-source derived bars within 10%, the one with the higher ACF stays; an ordinary candidate still suppresses a derived one (`AudioTracker` pass 1, `acf_reference.h` `strongerDerivedBar`, `test_acf_peak_lag.cpp` case 5 with the first-stays rule as its must-fail variant). The track then holds the bar from 30 s to 90 s, as the rounded lag did. Re-measured with it, on staging with #390 and #393 (run 48023810939): every mean is up, all within noise. T3 is +0.009 [−0.001, +0.020] (9 up, 2 down), T3 on all cycles +0.007, T1 +0.014 [−0.006, +0.036] and tempo error −1.6 pp (amapiano 24.9% → 0.06%); drum F is unchanged. techno-dub-groove gains T3 +0.07 and T1 +0.12. dnb-liquid-jungle's tempo error is 0.03% again, with T3 at 0.434 (from 0.464, −0.03, beyond its noise) and T1 at 0.690 (from 0.710). The rest of the gap is a few decisions at 56–61 s where source 2's 1.5-beat ACF is flat across 32 and 33 (0.235 / 0.234 at 56.8 s; 0.203 / 0.170 at 60.4 s; true 32.9). The exact peak is 32, whose ordinary 3× candidate, 96, suppresses the derived bar 88 inside the 10% dedupe window, though the two are 9% apart and different hypotheses; the 1.5-beat candidate then wins. Follow-up: dedupe within the family tolerance, not 10%, measured against #166's phase-lock trade-off. dnb-energetic-breakbeat's T1 is down 0.053 beyond its noise (tempo error 10.5% → 11.1%), not investigated.
- ~~The BPM-jump slot reset can't fire on a tempo decrease.~~ Fixed 2026-12-07 (#384): a decision past the same factor (×2 at the default smoothing) resets in either direction (`BpmJump.h`). On the 15 reviews drum F, T3, T1 and tempo error are unchanged (each mean Δ +0.000 [+0.000, +0.000]); A3's T3 in the 15 s after the drums return is 0.928 before and after, though the fix now resets the slots 6 times in the breakdown (tracker-study 47986084171). 4b's lock-change reset is still the redesign.
