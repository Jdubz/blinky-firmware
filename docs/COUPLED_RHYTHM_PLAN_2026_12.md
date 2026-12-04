# Coupled rhythm estimators: the plan (2026-12-02, revised 2026-12-03)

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
- It predicts the next cycle's kicks and snares well on most of the reviewed tracks, not only the steady four-on-the-floor ones (today 3 of 11 above T3 0.6).

Phases 0–3 change no device behaviour. Phase 4 changes it one owner-approved step at a time.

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
| R6 | **Budgets:** under 1 KB new RAM on the nRF52840 (every 71 B costs one LED of the ~420 ceiling), well under 0.2 ms per frame on average, nothing new in the render path, `frames_late` 0, the same code on both chips. | HARDWARE.md; LED 60 fps rule |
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
| **Confidences** | `periodicityStrength_`, `plpConfidence_`, `plpMeanReliability_`, `plpNNAgreement_` (`beatStability_` retired 2026-12-03) | Measured (§9): fold peakiness now earns a T3 vote; `plpNNAgreement_` carries nothing but feeds `plpConfidence_` | `plpNNAgreement_` goes with 4a/4d, since removing it changes the bias gate |
| **LED gates** | `rhythmStrength` = ACF height × onset recency | Tells tracks apart, not moments (within-track T3 signs 4/5) | Phase 4a: gate on **Q** |
| **Onset verifier** | Designed, shadow only | — | One more reported signal |

## 3. How every feature is tested

The owner asked for test plans that guarantee the implementation is right. "Right" has three parts, and each needs its own tests:

1. **The code does what the design says.** Synthetic inputs with known answers.
2. **The firmware matches the reference.** The Python reference and the C++ produce the same numbers on the same input.
3. **The measurement is valid.** The scorer gives known answers on known cases before its numbers on real tracks are believed.

### 3.1 Test layers

Each feature in §4 says which layers apply and what each must show.

| Layer | What | Where it runs | Passes when |
|---|---|---|---|
| **L0 scorer validation** | The measurement tool on synthetic truth: a perfect tracker, a phase-shifted one, a wrong-period one, a random one, each with its expected score | `pytest`, PR validation | Every case gives its expected value within a stated tolerance |
| **L1 unit, known answer** | The Python reference on synthetic event/decision/pattern sequences built to have one right answer, including the failure cases the design names | `pytest`, PR validation | All pass, **and** at least one test fails on a known-wrong variant (the mutation check, §3.3) |
| **L2 audio scenarios** | The full host harness on synthesized audio (§3.2) with known tempo, pattern and events | `pytest` with the harness, PR validation | The feature's stated expectation per scenario |
| **L3 parity** | The C++ (host harness build) against the Python reference on the same input: synthetic scenarios and the 11 reviewed tracks | CI job | Integer outputs (events, locks, bins) identical; floats within stated tolerance |
| **L4 no influence** | With the feature compiled in, every pre-existing harness column on the full corpus is byte-identical to the build without it | CI job (phase 3) | `cmp` equal on every track |
| **L5 measurement** | The feature's signal against T1–T4 on the reviews, with the §6 bar | `tracker-study.yml` | Reported. Earns a vote only by clearing the bar |
| **L6 on device** | Fields present and in range on both test chips; RAM and per-stage cost; `frames_late` 0 | Hardware gate | Ranges hold, cost within budget, no late frames |
| **L7 influence A/B** (phase 4 only) | Setting off vs on, on the reviews and the corpus gate | `tracker-study.yml` + PR validation | The step's target improves and no gate regresses |

### 3.2 Shared fixture: synthetic audio (`tests/tracker/synth.py`)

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
  | A7 | Kicks displaced +40 ms from the grid for 16 bars | S5 must report the offset; T2 must see it |
  | A8 | Hats only, no kicks | The kick-event detector must stay silent |
  | A9 | Room noise only (pink noise at −50 dB) | All signals at their floor; no locks claimed |
  | A10 | A1 with kicks randomly dropped at 20% | Robustness of S3, S5 and the kick-period vote |
  | A11 | A 2-bar pattern at 124 BPM: bar 2 moves a kick (step 10 → 3) and adds a snare pickup | S3 on a bar-cycle vs a 2-bar pattern; T3 when one bar doesn't predict the next |
  | A12 | A1 plus a moving bass line: notes on steps 0, 3, 6, 10, 13 of each bar, one pitch per bar (55, 65.4, 73.4, 49 Hz) | The main real failure of the kick events: bass notes in the kick band (reggaeton, amapiano, dnb-liquid). The picker finds the kicks but fires on the notes too (precision under 0.9) |
  | A13 | Sparse breakbeat kicks alone (steps 0, 6, 10) at 172 BPM | A stably wrong period: the kick train's autocorrelation peaks at 1.5× or 2.5× the beat, not at it (D1). Today the decision sits off the beat's family and S1 holds it (`test_synth_scenarios_harness.py`); kick evidence alone can't fix it |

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

Phase 1's numbers came from a scorer that has no tests yet. Until it does, they are provisional.

**Design:** unchanged (§6). The metric functions get factored so they can be called on synthetic data:
- T1–T4 per window;
- AUROC, Spearman and the low-quartile ratio;
- the T3 offset search.

**Test plan:**
- **L0, the scorer on synthetic tracker output** (a CSV and pattern dump written by the test, no harness):
  - a perfect tracker (period = beat, phase at the true kicks, pattern peaks at the kick slots): T1 = 1, T3 = 1, and T2 = 1 minus the random-time null. With about 8 kicks in a 4 s window that null is about 0.4, so **T2's ceiling is about 0.6, not 1**: the best phase 1 tracks (0.51–0.54) are near it. The test computes the null's expected value and checks T2 against it;
  - the same with the phase shifted by a constant half beat: **T2 unchanged** (it measures how concentrated the kicks are in phase, so it is blind to a constant offset), while T3 without the offset search drops to about 0. This documents that T2 is phase *stability* and T3's offset search hides constant *alignment* errors, which D3 must explain;
  - a phase that drifts through a full cycle in each window: T2 near 0;
  - the same with a constant 40 ms shift: T3 = 1 after the offset search, with offset 40 ± 4 ms. With the search disabled T3 stays 1, since 40 ms is inside the ±50 ms match; an 80 ms shift is the case that gives T3 = 0 without the search;
  - a wrong period (×1.5): T1 = 0, and T3 low;
  - a random phase over 20 seeds: the mean over the seeds within ±0.03 of 0, and the spread equal to the null's, which the test computes independently. Per window, the standard deviation is within 20% of the null's and the 5th, 50th and 95th percentiles within 0.05. Across seeds the standard deviation is 0.01–0.05. Windows overlap, so a single seed's mean varies by about 0.03–0.04, and "each seed within ±0.05" is not a valid bar;
  - T4 matches the detections once over the track and counts each pair in its human hit's window, as T3 does. A pair straddling a window edge is one hit (fixed 2026-12-04; per-window matching counted it as a miss plus a false hit).
- **L0, the statistics:**
  - AUROC equals the closed form on a hand case and a brute-force count over all success/failure pairs on 1000 random cases (no new dependency);
  - ties give 0.5;
  - Spearman agrees with an independent implementation written in the test (tie-averaged ranks, then Pearson; scipy isn't a dependency) on 300 random cases with ties and nans, and with a hand case. This found a bug, fixed 2026-12-04: tied values got arbitrary distinct ranks;
  - the low-quartile ratio is right on a hand case;
  - `evaluate()`: the per-track signs (a tie or a track with one class counts neither way), and the vote rule at each bar on hand-built tracks: pooled AUROC ≥ 0.7, the same sign on ≥ 9 tracks, low-quartile ratio ≥ 2, each inclusive. One case passes every bar but the pooled AUROC, which is 0.608 by hand and by brute force.
- **L0, clock alignment:** a synthetic detection lag of 30 ms is recovered by the existing lag search (blinky_scoring's, through `confidence_study.score_track`), and rows, detections and cycles shift together. A signal step lands in its label-clock window, T4 precision is 1 and T3's offset is 0. The same test at 80 ms, beyond the match tolerance, catches a stage left on the harness clock.
- **Mutation** (mutated copies of the scorer's own code, `test_confidence_study.py`): cycles without the lag shift; the pattern indexed from bin 1; rows without the lag shift; detections without it; T2 without its null; the null drawn at the kicks; and in `evaluate()`, ties counted as positive, each bar made exclusive, the pooled AUROC from one track. Each fails a test.
- **Then:** re-run phase 1 and confirm §9's tables. If any number changes, §9 is corrected and the change explained.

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
- Within `L`'s family, `L` tracks `g` at ratio 1 and holds at ×2 and ×4.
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
- **Mutation:** a supervisor that treats ×2 as a different family must fail the alternating test; one that switches mid-cycle must fail the boundary test; one that holds instead of tracking at ratio 1 must fail the tempo-step test; one whose re-open doesn't halve the window must fail the timing test; one without the evidence gate must fail the breakdown test. Since 2026-12-04:
  - an exclusive evidence boundary fails the 125-frame test;
  - the ratio form of the family test, or an exclusive boundary, fails the 4% test;
  - a strict or single-precision share fails the 60% test;
  - the old "full" fails the cadence test at 15 frames;
  - a window without the 6-frame rule doesn't reach back `T_switch` at 3 frames;
  - a re-open that drops the older entries switches at 7.6 s, not 8.8 s.

### 4.6 S2: agreement between hypotheses (Zapata; Holzapfel)

**Design:**
- Votes: each ACF source's own best beat lag; the kick-event period (the mode of the inter-event histogram over 8 s, 32 bins of 16 ms); and, since D1 found kicks alone mislead on breakbeats while kicks with snares mislead on trap (§9), a kick-plus-snare-band event period from an un-biased high-band picker beside the kick one. Their agreement or disagreement arbitrates between them.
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
  - Intervals in [100 ms, 1.024 s): one of exactly 64 frames is out.
  - The modal 16 ms bin; ties go to the shorter bin.
  - All on integer frames on both sides (`rhythm_ref.ioi_period_frames`). In seconds the 8 s and 1.024 s edges were decided by rounding.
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
  - kick histogram mode is right for a straight four-on-the-floor train, for a breakbeat (mode at the beat or half-beat, both in family), and for 20% drops;
  - swing at 60%: four-on-the-floor plus a swung kick on the "and" of 4 keeps the beat as its mode. Swung 8ths alone have no beat-long interval: the mode is one of the two swing intervals (0.6 or 0.4 beat), out of the beat's family, so the vote counts as a disagreement.
- **L2:**
  - A1: `agree` = 1 after lock;
  - A9: `agree` undefined, reported as such (not 0, not 1). Like S1's decisions, agreement needs music: with no kick events in the last 2 s it is nan. On room noise the ACF sources still clear the 0.05 floor and the decision stays valid, so the reference read 0–0.7 on A9 until this test (fixed 2026-12-04 in `phase2_study.run_signals`). The chip's `agree` needs the same gate (a port step, not done).
- **L1 (2026-12-04):**
  - `best_beat_lag` on odd, even and edge-of-range cases; the old grid rule fails them;
  - the vote's boundaries: an event exactly 500 frames old is out, 499 in; an interval of exactly 64 frames is out, 63 in;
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
  - a silence longer than 30 s (likely a new track): reset;
  - a novelty event (S4): partial reset ×0.25.
- **Silences of 2–30 s freeze the counts.**
- **The silence clock runs on every cycle, on or off the lock** (decided 2026-12-04; a design gap, fixed on both sides).
  - **The gap:** a cycle outside the lock's family is skipped (nothing scored, learned or remapped), and until 2026-12-04 it skipped the silence clock too.
  - In silence S1 holds the lock (no evidence) while the ACF decides ×2 and ×3 periods, so the tracker's cycles wander off the lock exactly when the clock should run. A new track arriving after more than 30 s of silence then kept the old track's counts.
  - **The intent:** "a silence longer than 30 s (likely a new track): reset" is about time without kicks, not about the lock.
  - **The rule now:** every cycle that ends while S3 is active advances the clock. An off-lock cycle counts as hit if a kick lies in its own bins' window (from half a bin before its start to half a bin before its end, at its own bin count), and as silent otherwise. 30 s more after the 2 s freeze resets the counts, as on the lock.
  - Unchanged: before S3's first cycle, or while it is off because the cycles are too long for its bins, there are no counts to reset and the clock waits (`Repetition.silence`, `RhythmSignals::silenceStep`).
- **One-bin jitter snaps to the established bin** (added with 4g): kick events sit on 16 ms frame times while cycle starts are fractional, so a kick near a bin edge alternates between neighbours and would split into two bins at about 50% each. A hit moves to a neighbour that isn't hit, expects a hit (p > 0.5) and expects it more. This is the scoring's ±1-bin tolerance applied to learning. A pattern that moves two or more bins still migrates.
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
- **L1 regression:** phase 0 re-run on the labels with the revised design (the count ceiling) reproduces the no-forgetting run without the ceiling within 0.01 per class, the cross-check that "build up" ≈ "no forgetting" on this music. It needs corpus main. At one count per bar the ceiling is reached only after 200 bars, so on the reviews the two are nearly identical, while a ceiling of 20 (the must-fail case) is not (kick 0.711 vs 0.758). §9's phase 0 column itself predates the cycle-edge fix and is provisional.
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
    - **On the reviews** (D4, `pattern_loss`, 15 complete reviews; share of tracker cycles nearest each multiple of the human beat, by log ratio, no tolerance; provisional like §9):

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

### 4.8 S5: phase synchrony (new; Large & Jones 1999, B-Keeper)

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
- **Scoring:** T3 with the validated scorer (`confidence_study.t3_windows`, factored out of `score_windows` with no change): ±50 ms one-to-one, the per-track offset search. Every variant is averaged over the same windows: those inside the tracker's span that hold at least one human kick (for snares, a snare). A window without kicks only counts false predictions, and which variants predict in a breakdown differs, so a variant-dependent set would compare them on different music. So D4's today is phase 1's T3 without the kickless windows, and higher where the tracker predicts through breakdowns. `analyze()` refuses to report if its today differs from `confidence_study`'s T3 on the same run.
- **Snares (T3s):** O-pattern and both with the human snares. Today's tracker predicts no snares, so there is no today or O-timing for them.
- **Pooled numbers** (means, dominance counts) leave out tracks whose human grid fits below 0.95 (`track_grid`'s share of hits within 12 ms of its 16th grid, §6). All tracks stay in the per-track tables, with an all-tracks mean beside the pooled one.
- **Which loss dominates, per track:** the oracle that recovers more T3 from today (gain timing = O-timing − today, gain pattern = O-pattern − today), by more than 0.05. It is "neither" unless the better oracle itself recovers more than 0.05 (an oracle that does worse than today doesn't make the other dominate), and "mixed" when the two are within 0.05. The ceiling view (both − O-pattern, both − O-timing) is reported beside it.
- **What D4's numbers rest on:** `t3_windows` (§4.0 L0: perfect, shifted and wrong-period trackers, the offset search; plus D4's own cases below), S3's repetition counts (`repetition.py`, S3's L1; D4's own causal loop over them), `track_grid` (D4's L0 below), and `confidence_study.detection_lag` (§4.0 L0). Not `evaluate()` or the vote rule. The run's lag only moves the tracker's cycles to the label clock, and the offset search absorbs a constant error in it: a test shows D4's T3 unchanged with the lag 60 ms wrong.

**Decision rule:**
- Timing dominates on most tracks: phase stability (4f) and the period (item 5) come before snares in the pattern (§7, "Next, pattern first").
- Pattern content dominates: better evidence (the verifier, kick events) comes first.
- O-timing near both: today's evidence is enough once the timing is right.

**Test plan** (`tests/tracker/test_pattern_loss_study.py`):
- **L0, the oracles on known answers** (synthetic cycles, bass-flux frames and hits, no harness):
  - a perfect click track: every variant > 0.97, dominant "neither", offsets within 6 ms (the fold variants within one frame late);
  - a breakbeat at 174 BPM (a fractional 86.2-frame bar): every variant > 0.95;
  - cycles 60 ms late with the right pattern: absorbed by the offset search (today > 0.97, offset 60 ± 6 ms); without the search, today < 0.03 while O-timing and both > 0.97;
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
- **Mutation (§3.3), kept as parametrized must-fail cases:** the cycles left on the harness clock (latency dropped); a pattern oracle that predicts each cycle from its own hits (peeking); an off-by-one slot index; the offset search disabled under a 60 ms lag error; the first run's absolute reading of the human pattern (it fails the same-content check); learning overlapping cycles (it fails the causality check); training only on the scored hits (it misses the first scored bar).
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

### 4.16 The hi-hat grid (tatum) as period evidence (owner answer 4)

**Why:** D1 found the period decision to be the bottleneck. Given perfect kicks, it still picks wrong periods on syncopated material. Kicks with snares fix the drum & bass periods but break trap and amapiano (§9). The tatum, the fastest regular pulse (usually hats on 8ths or 16ths), stays regular when the kick is syncopated, and a beat is a small whole number of tatums (research §2.1):
- Seppänen 2006 chose beat and tatum jointly, with priors favouring beat/tatum ratios 2, 4, 6, 8, causal and in fixed point on phones. It never scored the tatum itself.
- Dittmar 2015: grid timing from an autocorrelation of the hat signal correlates about 0.9 with truth, from picked onsets 0.66.
- Ours: S2's high-band vote already raises its tempo flag (firmware T1 AUROC 0.66 → 0.70, §9).

**Owner (2026-12-04):** test whether it helps the full system, reported only. Hats stay non-targets: nothing scores against hats. **It is judged by T3 and T3s**, with T1 as the diagnostic.

**Not a "Don't retry" item.** The band-specific epoch fold that regressed 8–10 of 18 tracks (`AUDIO_ARCHITECTURE.md`) replaced the fold's source. Here the high band only marks and votes on period candidates. The fold stays on bass flux.

**Design** (the Python reference first, then the chip if it earns it):
- **Tatum ACF:** an autocorrelation of the chip's existing 2–8 kHz flux (`getHighFlux()`, the high-band picker's signal, §9) over 2–4 s, at lags of one 16th to one 8th (about 4–20 frames at 62.5 fps), with parabolic interpolation as the tempo ACF has.
- **Outputs (reported):**
  - `tatum`: its period τ in frames; null when the peak is under an evidence floor, set on A9 (noise) so that noise reads absent;
  - `tatumOk`: whether the period in force, reduced by powers of 2 into the beat-lag range (20–80 frames, so a held bar or 2-beat cycle counts as its beat's family, R5), is k·τ for k in {2, 3, 4, 6, 8} (research candidate 2), within ±4% (T1's tolerance);
  - a **tatum vote**, τ lifted by powers of 2 into the ACF's beat-lag range (20–80 frames), so it sits in its beat's family by construction. It is reported as `agree_t`, agreement with the tatum vote included, beside the unchanged `agree`.
- **What each catches** (derived): a ×1.5 period is 6 sixteenths or 3 eighths, an allowed ratio, so `tatumOk` can't reject it; the vote can, since ×1.5 is outside the tatum's ×2/×4 family. A ×2.5 period (10 sixteenths, 5 eighths) fails `tatumOk`. A13's kick train peaks at 1.5× or 2.5× the beat (§3.2), so both are needed.
- **The what-if for L5:** a harness-only hook (`BLINKY_HOST_HARNESS`, like D1's oracle) with two filters, each switchable on its own, applied to the period candidates before the decision. Device builds are untouched, and both filters are off by default.
  - **H1, narrow:** drops candidates that fail `tatumOk`. It catches ×2.5-type errors (10 sixteenths), not ×1.5 (6 sixteenths pass), and it keeps the beat under a triplet tatum (3τ passes).
  - **H2, broad:** keeps only candidates in the tatum vote's ×2/×4 family. It catches everything outside that family: ×1.5 and ×2.5 (which reduces to 1.25 of the beat) alike.
  - **H2's risk** (derived): a triplet tatum (shuffle, 12/8) lifted by powers of 2 lands at 2/3 or 4/3 of the beat, outside the beat's family, so H2 would drop the right beat there. That is why the two are measured separately.
- **Cost:** about 17 multiply-adds per frame and 0.3–0.6 KB with an int16 history (research §2.1, derived). Both chips.
- **Risks:** no hats (techno-deep's high band never reaches the event delta, §9), shuffled hats, syncopated hat patterns. On those the tatum must read absent, not wrong.

**Test plan:**
- **L1** (the reference on synthetic high-flux sequences):
  - impulses every 7.3 frames (16ths at 128 BPM): τ = 7.3 ± 0.1 frames;
  - every 14.6 frames (8ths): τ = 14.6 ± 0.1;
  - 16ths with every fourth accented (open hats): τ stays 7.3;
  - 16ths with 20% dropped: τ unchanged;
  - pink noise, and a constant: absent;
  - a triplet tatum (τ = beat/3): H1 keeps the beat (3τ passes); H2 drops it, the documented limit, which the L5 "no loss" bar must catch on swung tracks;
  - swung 16ths (60%): τ at the 8th, derived in the test (swing breaks the 16th regularity);
  - `tatumOk`: P = 4τ and 6τ pass; 5τ fails; 4.2τ (5% off) fails; 4.1τ (2.5% off) passes; a bar, 16τ at 128 BPM, passes after the reduction (to 8τ);
  - the vote: τ = 7.3 → 29.3 frames; τ = 5.4 → 21.6; τ = 14.6 → 29.2. Each is in the beat's family and not in 1.5× the beat's.
- **L2** (the harness on synthetic audio):
  - A1 (hats on 8ths): τ at the 8th within 2% after 4 s; `tatumOk` true on the locked beat; `agree_t` = 1;
  - **A13h, new:** A13 with closed hats on every 16th. Generator tests as §3.2: truth within 2 ms when rendered alone; byte-identical by seed. Expectations: τ at the 16th; on every decision outside the beat's family, `tatumOk` is false or the tatum vote disagrees; the test records the multiple of the beat at which each decision sits. With H1 on, every ×2.5-type decision moves into the beat's family and ×1.5-type decisions stay; with H2 on, every decision outside the family moves into it, and T3 rises;
  - A1, A5 and A6 with H1, H2 and both on: the decision sequence is identical to the hook off (no loss where the period is right);
  - A8 (hats only): τ present, and agreement still nan (no kick events, §4.6);
  - A9: τ absent; through A3's breakdown, τ absent and `tatumOk` null.
- **L3:** the C++ τ within 1e-3 frames and `tatumOk` identical to the reference, on A1–A13, A13h and the reviews.
- **L4:** every existing harness column byte-identical with it compiled in and the hook off.
- **L5, the deciding measurement:**
  - the what-if on the reviews: T3 and T3s per track for H1, H2 and both, each against the hook off, T1 beside them. Each filter is judged on its own. The bar: T3 up on the flipping and stably-wrong tracks; no track's T3 down by more than 0.02 (S1's acceptance rule); no loss on the steady techno and trance tracks;
  - `tatumOk` and `agree_t` as failure flags against T1 and T3 (§6 bar).
  - A pass makes "candidates filtered by the tatum" a phase 4 proposal, the owner's call.
- **L6:** fields present and in range on both chips; the per-frame cost within R6.
- **Mutation:** τ searched over the beat range (20–80 frames) fails the 16ths case; `tatumOk` without the reduction fails the bar case; `tatumOk` without the ±4% tolerance fails the 4.1τ case; a vote not lifted by powers of 2 fails the family case; either filter on by default fails L4; H1 standing in for H2 fails A13h's ×1.5 case; a tatum read from the picked onsets fails the R3 test of §4.4 (the ghost-hat scenario).

### 4.17 A pattern-template phase filter (PIPPET), beside today's phase

**Why:** phase is the largest loss: T3 0.74 with the period right and the phase stable, 0.41 with it unstable. After a 40 ms kick displacement, today's correction overshoots and runs 20–62 ms early for about 10 s (A7, §9). Today a hit that doesn't arrive carries no information. PIPPET (Cannon 2021; research §2.8, literature §4.3) is a causal Bayesian phase filter whose expectation template is a bar pattern:
- an expected hit that doesn't arrive moves the estimate;
- its gain falls as its variance falls (as it becomes certain);
- it is the published form of 4f (research §6).
It was shown in simulations only, with no fit to data. It is unimodal, its template isn't learned, and strong syncopation after silence breaks it.

**This sits in a "Don't retry" family.** `AUDIO_ARCHITECTURE.md` lists a forward filter, a particle filter and an HMM phase tracker (removed v64), and the PLL (phase consistency about 0.04; replaced by PLP in v6). The new reason is measured: the phase loss in T3 and the A7 overshoot (§9), found with tools those removals didn't have (T2, T3, A7). So it runs **beside today's phase, reported only**, and replaces nothing until it wins on its own L7 as 4f (§7, phase 4).

**Design** (`rhythm_ref.py`-style reference first):
- **State:** phase mean μ and variance V, 2 numbers. The tempo comes from the period in force, not from the filter (PATIPPET's 5-number form is not used).
- **Template:** λ(φ) = λ₀ + Σᵢ λᵢ·N(φ; φᵢ, vᵢ), from today's fold: φᵢ at the fold's peaks ≥ 0.5 (S5's predicted positions), λᵢ from the peak height, vᵢ from its width. At most 16 terms.
- **Update:** between events, μ and V follow the expected-event rate (the hazard Λ); at an event, a jump toward the slot that most likely caused it, mixed with the background λ₀ (Cannon's equations, literature §4.3).
- **Observations:** the un-biased kick events (§4.4). A variant adds the high-band events as a second stream with its own template on the same phase (mPIPPET).
- **Constants** (σ², λ₀, the variance floor): Cannon gives no fitted values, so they are set on the synthetic scenarios (A1's settling, A7's step) and then fixed. Never fitted on the reviews.
- **R3 and the loop:** the fold is bass flux, not picks, so the template is un-biased. While reported only, the fold still folds at today's phase, so the filter never shapes its own template. The loop closes only in 4f (L8, §5.4).
- **Reported:** `pfPhase`, `pfVar` (phase confidence), `pfDiffMs` (the filter's phase less today's, in ms).
- **Cost:** about 0.1 KB; at most 16 Gaussian terms per frame, about 12 µs on the nRF52840 (research, derived). Both chips.
- The discrete alternative (a forward-filtered 16–64-state bar-position model, research candidate 1) is the fallback only if the Gaussian form fails its L1 stability tests.

**Test plan:**
- **L1** (the reference on synthetic event sequences at a known period):
  - events exactly on the template's slots: μ within one frame of the true phase; V falls and settles;
  - **a missing strong hit** (the beat-1 kick dropped once): μ differs from the run with the hit present, with the sign Cannon's equations give (derived in the test), and V rises;
  - **a +40 ms step** in the events: μ follows within 4 cycles and overshoots by at most one frame (16 ms). This is 4f's stability rule (§7);
  - uniformly random events: V grows to its bound, no lock claimed;
  - an event beyond 3√vᵢ from every slot moves μ by under 0.1 frame (it is attributed to the background);
  - a 10 s gap: V grows through it; after the events return on the grid, μ is within one frame in 2 cycles;
  - two streams (kicks on 1 and 3, highs on 2 and 4): μ stays on the truth, and V falls faster than with kicks alone.
- **L2** (the harness on synthetic audio):
  - A1: `pfDiffMs` within one frame of 0 after lock (it agrees with today's phase where today's is right);
  - **A7, the headline case:** `pfPhase` follows the 40 ms displacement within 4 cycles, with overshoot of at most one frame. Today's phase runs 20–62 ms early for about 10 s (§9);
  - A3: holds through the breakdown and is back within one frame within 2 bars of the return;
  - A10 (20% drops): within one frame (random absences don't drag it);
  - A5: no jump beyond one frame at fills;
  - A12: within one frame (the template includes the bass slots, as the fold does);
  - A9: no lock claimed (`pfVar` at its bound).
- **L3:** within 1e-5 of the reference on A1–A13 and the reviews.
- **L4:** existing columns byte-identical with it compiled in.
- **L5, the deciding measurement:** T2, T3 and T3s on the reviews with `pfPhase` in place of today's phase, per-track signs; `pfVar` against T3 (AUROC, low-quartile ratio, §6 bar). The bar for proposing 4f: T3 up on most tracks, no track down by more than 0.02. Porting it to the chip, even reported, is an owner checkpoint, since it is in the "Don't retry" family.
- **L7 (4f, if approved):** the filter's phase drives the fold and the predictions behind a setting. T2 and T3 on the reviews, no gate regresses, and the A7 step settles within 4 cycles with the loop closed.
- **Mutation:** a filter that ignores absences (as Large & Jones do) fails the missing-hit case; a fixed gain (no variance) fails the "V falls" case; no background term fails the far-event case; a template from the picked onsets fails the R3 test of §4.4.

### 4.18 Two-bar pattern memory (conditional on M1)

**Question:** phase 0 says two-bar patterns folded on one bar are part of why perfect labels stop near 0.7 (§9). Can section memory hold a pattern longer than the cycle it follows? Built only if M1 (§4.13) shows P2 or PS beating P1.

**Which cycle S3 follows is open.** S3 follows the tracker's held cycle. The claim that this cycle is always a beat is being checked in §4.7 (A4) and is not settled here. A "2×" hypothesis is two bars only where the held cycle is a bar (§10).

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

### 4.20 Section truth (owner answer 3; prerequisite for the structure items)

**Why:** phrase and structure signals have no truth today: novelty fired twice in 11 labelled tracks (§9). The owner's order (2026-12-04):
1. Section markers in the drum reviewer, in blinky_time's labels-service: per-track section start markers, with optional types (intro, build, drop, breakdown, outro, other) and a `sections_reviewed` flag. Being built now.
2. Automatic seed markers from the kick and snare labels and from harmonic changes. Seeds, never truth.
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
| **L8** phase-filter template (§4.17, 4f) | fold → template → filter phase → (in 4f) fold epochs → fold | Open while reported (the fold still folds at today's phase); **closed** in 4f | The template is bass flux, not picks; the variance floor bounds the gain; nothing reads `pfPhase` until L7 | §4.17 A7 step (settles within 4 cycles, overshoot ≤ 1 frame); L4; 4f's L7 |
| **L9** tatum → period (§4.16) | high-band flux → tatum → mark and vote → period | Open | The tatum reads raw high-band flux, which depends on neither the period nor the picks | §4.16 L4; the R3 mutation |
| **L10** bar vote → phase (§4.21b, in §4.17) | onsets placed by the phase → per-slot sums → bar-phase vote → phase | **Closed**, as L7 | Leaky sums over minutes; a bounded observation weight; reported only | §4.21b independence test; L7 |
| **L11** phrase position → S3 resets (§4.21a) | breakdown/drop events → phrase counter → no S3 reset on a phrase-final fill | Open | The events come from kick presence, not from S3; at most one bar per phrase is spared | §4.21a L1; A5 |
| **L12** pumping → S3 evidence (§4.19) | band levels after kick events → `duck` → S3 weights | Open | The band levels depend on neither S3 nor the picks | §4.19 L4; the R3 mutation |

Forbidden edges, collected: picked onsets into any estimator (R3); stored evidence into any confidence (L3); `repS` as a tuning target (R7); agreement used as truth (R7); hats as a target (R2), also when their grid serves as period evidence (§4.16); section seeds or any teacher's output as truth (R2, §4.20, §4.23); the verifier into picking until the owner approves (R1).

## 6. How correctness is measured (on all complete reviews)

Truth is the human kicks and snares only.
- **Grid:** `track_grid` on the human hits; tracks with a poor fit are reported but kept out of pooled numbers.
- **Windows:** 4 s with a 1 s hop, after warm-up.

| Target | Definition | Scores |
|---|---|---|
| **T1 period (diagnostic)** | The tracker's period within ±4% of the human beat × {½, 1, 2, 4}, per window (fails < 0.5). Explains T3 failures; never a target | Tempo, S1 |
| **T2 phase stability** | Phase-lock of human kicks at the tracker phase in the window (max over m = 1, 2, 4), minus a random-time null. Blind to a constant offset; its ceiling with about 8 kicks per window is about 0.6 | Phase stability, S5 `sync` |
| **T3 next-cycle kick prediction (headline)** | At each wrap, predicted kick positions for the coming cycle against the human kicks, ±50 ms, F (fails < 0.5). The offset search stays until D3 explains the offset | Pattern tracking: tempo + phase + pattern jointly |
| **T3s next-cycle snare prediction (headline)** | The same for snares, once the tracker predicts snare positions (the snare score, `SNARE_DETECTION_RESEARCH_2026_12.md`) | Pattern tracking, snares |
| **T4 detection** | Windowed precision of the picked onsets, and kick recall | The bias (D2, 4d) |

**How a signal earns a vote (proposed bar; the owner may change it):**
- **Within tracks first:** the same sign of AUROC (higher means right) on at least 9 of the tracks that have both right and wrong windows.
- **Low-quartile failure ratio ≥ 2** (Holzapfel's asymmetry).
- **Pooled AUROC ≥ 0.7.** It is reported, but phase 1 showed that it mostly measures differences between tracks.
- No fitting beyond monotone maps and thresholds, checked leave one track out.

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
  - a period 4% long, offset search off: the score falls with the horizon as the drift passes ±50 ms (the values derived in the test from 4% of the cycle per cycle).
- **±30 ms:**
  - a constant 40 ms shift, offset search off: 1 at ±50 ms, 0 at ±30 ms;
  - uniform jitter of ±40 ms: 1 at ±50 ms, 0.75 ± 0.03 at ±30 ms (the share within 30 ms).
- **Brier:**
  - a certain, correct predictor: 0;
  - the base rate r everywhere: r(1 − r);
  - 0.5 everywhere: 0.25;
  - a confident, wrong predictor: 1;
  - a bin hit 3 cycles in 4: p = 0.75 scores 0.1875, better than p = 1 (0.25).
- **Mutation:** horizons that read the wrap of cycle k + h (look-ahead) fail the 4%-period case, since later wraps undo the drift; ±30 using ±50 fails the jitter case; Brier with the bins offset by one fails the certain-predictor case.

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

Ranked by what each adds to pattern prediction (T3, T3s), from §9's findings, revised 2026-12-04 with the pattern-recognition research and the owner's answers. All reported only or offline until a phase 4 step is approved. Every item is built and tested at every layer that applies before anything is measured with it (R9).

1. **Close the test gaps** (new, 2026-12-04). §9's tables carry "provisional: re-measure after the test gaps close" notes. Those gaps (the RhythmSignals units, firmware L2 and L3 against the independent references, and the scorer faults found on 2026-12-04) close first. It comes first because a measurement made with an untested tool is not a result (R9).
2. **Re-run every study on all complete reviews** (was 1; 15 on 2026-12-03: trance-infected-vibes, afrobeat-feelgood-groove, techno-minimal-01 and techno-minimal-emotion joined; the studies take whatever is complete at run time), T3 as the headline.
3. **D4: where pattern prediction is lost** (was 2). Oracle substitution, as D1: give the tracker the human period and phase (from `track_grid`) and score T3 (the pattern-content ceiling with today's evidence); give it the human pattern at its own period and phase (the timing loss). Phase 1 says timing dominates (T3 0.74 with the phase stable, 0.41 without); D4 measures it per track and says where to invest. First run 2026-12-04 (§9, provisional until the re-run): neither loss dominates overall, and it splits per track (timing on 4, pattern on 4, neither on 6). So its decision rule leaves items 6–8 in their order.
4. **M1, M2 and M3: the label-only measurements** (new; §4.13–4.15). The first new measurements, each with its L0 tests first. M1 sits beside D4: D4 splits timing from content, and M1 splits the content ceiling into multi-bar and phrase parts. M1's phrase part waits for item 10. The §6 extensions (horizons, ±30 ms, Brier) get their L0 tests here, since M1 uses the horizons.
5. **The hi-hat grid as period evidence** (new; §4.16; owner answer 4). Judged by T3 and T3s through the harness-only what-if, with T1 as the diagnostic.
6. **Snares in the pattern** (was 3). The snare score (snare stage D, reported only) gives the tracker snare evidence; then a snare section memory beside S3's kicks and T3s. Phase 0: snares repeat as much as kicks.
7. **Phase stability (4f)** (was 4). The overshoot after a kick displacement (A7) and the unstable-phase windows are pattern-prediction loss directly. Its design candidate is the pattern-template phase filter (§4.17), built as a shadow phase beside today's and scored on T2 and T3 before 4f is proposed.
8. **The period, judged by T3** (was 5). S1 and the kick + snare vote are kept or dropped by what they do to T3, not T1. On dubstep and dnb-energetic the question is whether the held period folds a predictable pattern. Item 5's result feeds this one.
9. **Section memory that predicts** (was 6; S3's bins lose to the fold on 9 of 11 tracks because their evidence is bass events): better kick evidence (the verifier, `ONSET_VERIFIER_DESIGN_2026_12.md`) and 4b's slot-cache seeding. Two new parts, each only if its measurement says so:
   - the pumping score as kick evidence (§4.19), if M3 separates kicks from bass notes;
   - the two-bar memory (§4.18), if M1 shows multi-bar gains. It depends on which cycle S3 follows (§4.7, §10).
10. **Section truth** (new; §4.20; owner answer 3). Markers in the drum reviewer (blinky_time, being built now), then seed markers, then the owner's corrections on the 18 test tracks. It runs in parallel in blinky_time, and is a prerequisite for item 11 and for M1's phrase part.
11. **Phrase position, multi-cue bar voting, breakdown and drop events** (new; §4.21; owner answer 2: low priority, after item 10).
12. **Swing-aware slots** (new; §4.22), only if M2 finds a track above about 25 ms.

Items 6–9 (were 3–6) keep their order among themselves. They move down only because new items go above them: the test gaps and the re-run as the owner's "test before measuring", and M1–M3 and the hat grid as the owner's ordering (2026-12-04).

**Deferred, not planned** (§4.23): the S3 rhythm network and the offline teachers (owner answer 1), the chord-change score and the crash at phrase starts.

### Phase 4: influence, one owner-approved step at a time

Each step sits behind a setting. It must pass L7 on its own target, with no regression on the tempo gate, phase excess, drum F on the reviews, `repS`, `frames_late` or cost.

| Step | Change | Target | Notes |
|---|---|---|---|
| **4a** | Generators gate beat-synced effects on **Q** instead of `rhythmStrength` | Beat effects only where T1/T3 pass | **Parked (owner, 2026-12-03: LEDs wait).** Built behind `beatgatetrust` (off). On the chips: small gain on the nRF, a loss on the S3 (Q depends on the mic) |
| **4b** | Slot cache: no confidence boost on recall; recall seeds S3 at `n₀ = 2`; reset on a lock change; save gate on Q | T3 after breakdowns; no self-reinforcement | Fixes the decrease bug |
| **4c** | S1 controls the period | Flips per minute, T1, T2, T3 | Needs phase 2's flipping and stably-wrong results |
| **4d** | Pattern bias gated or scaled by Q (and, later, shaped by `p_b`), bounded, a strong onset overrides | T4 precision without recall loss | Moves earlier if D2 shows harm on low-T3 tracks |
| **4e** | The verifier as a vote | Its design doc's gates | Only if its shadow numbers earn it |
| **4f** | Phase correction weighted by S5 (a B-Keeper-style accuracy gate), with a bounded gain | T2, T3 | Closed loop L7: needs a stability test (a step displacement on A7 must settle without oscillation within 4 cycles). Design candidate: the phase filter (§4.17), run beside today's phase first (loop L8) |
| **4g** | Fold the accent at the fractional period (`plpPeriodF_`), not the integer one | The accent residual on synthetic tempos (§9, D3 follow-up) falls to within one frame at every tempo; T2, T3 on the reviews | A correctness bug in a proven path, confirmed at correlation 0.95: the cheapest real improvement phase 2 found |

## 8. Costs (nRF52840, the tighter chip)

| Item | RAM | CPU |
|---|---|---|
| Kick-event picker (§4.4) | ~32 B | O(1) per frame |
| S1 supervisor | ~24 B | O(1) per decision |
| S2 agreement | ~70 B | O(1) per event, O(3) per decision |
| S3 section memory | ~550 B | O(≤ 132) per cycle, < 0.5 ms |
| S5 synchrony | ~16 B | O(1) per event |
| S4 novelty | ~8 B | O(1) per cycle |
| Fold peakiness | 4 B | O(len) per analysis |
| **Total** | **≈ 0.7 KB** (about 10 LEDs of the ~420 ceiling) | well under 0.1 ms per frame on average |

The diagnostics (D1–D3) and the synthetic fixture are host-only and cost nothing on devices.

**Measured on the chips (L6, 2026-12-04), over budget:**
- The ported `RhythmSignals` holds **1412 B** of state (`rsBytes` in `json info`). That is over R6's 1 KB, and twice the 0.7 KB estimated above. It was about 1.38 KB at phase 3, before the high band. At 71 B per LED it costs about 20 LEDs of the nRF52840's ~420.
- Its time per spectral frame (`rsUs`, the mean of the worst 5 s window) is 84–118 µs: the box's hardware checks, both chips, idle and with the response stimulus.
  - The estimate above was "well under 0.1 ms"; R6's budget is "well under 0.2 ms".
  - The ESP32-S3's worst single frame (`rsMaxUs`) read 282 µs while idle.
- No action yet (coordinator, 2026-12-04). The nRF52840's worst frame under music is recorded by blinky_time's hardware checks since blinky_time#566.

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
| Hi-hat (tatum) grid (§4.16) | 0.3–0.6 KB (int16 history) | ≈ 17 multiply-adds per frame |
| Phase filter (§4.17) | ≈ 0.1 KB | ≤ 16 Gaussian terms per frame, ≈ 12 µs |
| Two-bar memory (§4.18) | +0.55 KB (S3's bins doubled), or 64 B (a 4 × 4 table) | as S3, per cycle |
| Pumping score (§4.19) | ≈ 0.1 KB | O(1) per frame and per event |
| Phrase position (§4.21a) | ≈ 16 B | O(1) per bar |
| Multi-cue bar vote (§4.21b) | ≈ 0.2 KB | O(1) per frame |
| Breakdown and drop events (§4.21c) | ≈ 16 B | O(1) per frame |
| Swing offset (§4.22) | ≈ 16 B | O(1) per event |
| Deferred (§4.23): chord-change score, crash | ≈ 0.2 KB, ≈ 16 B | — |

**The nRF52840 budget:**
- All ten candidates come to about 1.5–2 KB by the research's estimate. The rows above sum to about 1.0–1.8 KB, depending on the hat history and the two-bar form. Either way, building all of them goes over R6's 1 KB, and 1–2 KB is about 14–28 LEDs of the ~420 ceiling (71 B each).
- The table's ≈ 0.7 KB is the design estimate for the signals above. The built `RhythmSignals` measures about 1.38 KB of state on the host (§7, phase 3).
- **The owner's rule:** implement as many features as possible on both chips, and trim the nRF by measured impact. Each feature's measured gain (L5) against its measured cost on the nRF (L6) decides whether it stays there. Nothing is dropped from the nRF in advance, and trimming applies to the nRF only.

## 9. Results

Filled in as phases complete. Full tables: the `tracker-study.yml` runs `repetition_labels` and `confidence` (artifact `study`).

### Phase 0: the labelled music itself (2026-12-03, 11 complete reviews)

**Provisional: re-measure after the test gaps close (2026-12-04).** These tables predate the S3 cycle-edge fix: a kick just before the next cycle start was credited to the wrong cycle. Only the later line under "Phase 3" (kick 0.58 / 0.73) was re-run.

Repetition tracker on the human kicks and snares, separately, at the human bar (bins of 32 ms).

**Mean `repPred` over tracks, by half-life:**

| class | 1 s | 2 s | 4 s | 8 s | 16 s | 32 s | no forgetting |
|---|---|---|---|---|---|---|---|
| kick | −0.09 | 0.15 | 0.37 | 0.54 | 0.62 | 0.66 | 0.69 |
| snare | −0.32 | 0.00 | 0.30 | 0.50 | 0.61 | 0.67 | 0.71 |

**Per track at 8 s, kick and snare:**

| track | kick | snare |
|---|---|---|
| amapiano | 0.56 | 0.51 |
| dnb-energetic | 0.38 | 0.63 |
| dnb-liquid | 0.50 | 0.73 |
| dubstep | 0.33 | 0.46 |
| trap | 0.62 | 0.63 |
| reggaeton | 0.54 | 0.52 |
| techno-deep | 0.56 | 0.47 |
| techno-dub | 0.57 | 0.35 |
| techno-machine | 0.57 | 0.34 |
| goa | 0.65 | 0.56 |
| trance-party | 0.62 | 0.33 |

**What it says:**
- **The music rewards long memory.** Every track and both classes predict best with no forgetting. Even 8 s gives up about 0.15 against 32 s. The plan's 8 s starting `T_half` is too short: start at 32 s and let novelty handle section changes.
- **Kicks are not more repetitive than snares overall.** Kicks are more predictable on 7 of 11 tracks, but by a small margin (0.54 vs 0.50 at 8 s; 0.69 vs 0.71 with no forgetting). It depends on the genre: in techno and trance the kick is the steady part, in drum & bass the snare is. So the owner's finding that only kicks are reliable is about *detection*, not about the music repeating. A snare repetition tracker would have as much to learn from as a kick one, if snares could be detected without bias.
- **Even perfect labels top out near 0.7.** Bars vary (fills, two-bar patterns folded on one bar), so `repPred` is not a "has it locked" flag near 1. Thresholds must be set relative to this ceiling.
- **Novelty almost never fired** on the labels (two events in 11 tracks). The labelled patterns rarely change abruptly, so phase 0 gives no truth to tune S4 against. S4 stays in the plan as a guard, unjudged.

### Phase 1: do the existing confidences predict being right? (2026-12-03; re-run with the validated scorer)

The first run's scorer had three flaws that §4.0's tests found:
- the T3 offset search reported the edge of a flat region of equal scores;
- per-cycle matching dropped kicks that sat on cycle boundaries;
- matched pairs that straddled a window edge counted as a miss plus a false hit.

The tables below are from the corrected scorer. T1, T2 and T4 are unchanged; T3 moved by up to 0.04; the offsets changed substantially.

**Provisional: re-measure after the test gaps close (2026-12-04).** Two more scorer faults were found and fixed after these tables were made (§4.0). Spearman gave tied values arbitrary ranks, which affects the ρ columns, most for tied signals such as slot active. T4 matched within each window, so a pair straddling an edge counted as a miss plus a false hit. The T1, T3, AUROC and track-sign columns don't use either.

**How often the tracker is right:** 11 tracks, 1278 windows of 4 s, device level.

| track | T1 period ok | T2 phase stability | T3 next-cycle kick F | T4 precision | T4 kick recall | T3 offset ms |
|---|---|---|---|---|---|---|
| amapiano | 0.49 | 0.16 | 0.31 | 0.69 | 0.98 | −1 |
| dnb-energetic | 0.33 | −0.02 | 0.16 | 0.71 | 0.95 | 43 |
| dnb-liquid | 0.71 | 0.06 | 0.34 | 0.79 | 0.97 | 27 |
| dubstep | 0.22 | 0.01 | 0.19 | 0.91 | 0.57 | 48 |
| trap | 0.73 | 0.06 | 0.34 | 0.46 | 0.50 | 4 |
| reggaeton | 0.75 | 0.29 | 0.18 | 0.27 | 1.00 | 16 |
| techno-deep | 0.98 | 0.51 | 0.83 | 0.76 | 0.98 | 11 |
| techno-dub | 0.67 | 0.15 | 0.46 | 0.43 | 0.77 | 22 |
| techno-machine | 0.72 | −0.07 | 0.33 | 0.80 | 0.98 | 16 |
| goa | 0.99 | 0.54 | 0.79 | 0.32 | 1.00 | 7 |
| trance-party | 0.95 | 0.48 | 0.67 | 0.57 | 0.98 | 17 |

- **The owner's suspicion holds:** the tracker's model of tempo, phase and pattern predicts the next cycle's kicks well (T3 > 0.6) on only 3 of 11 tracks, the steady techno and trance. On the other 8 it is 0.16–0.46.
- **The period is right about two-thirds of the time:** under half on amapiano, dnb-energetic and dubstep.
- **T2's ceiling is about 0.6** (§4.0), so the steady tracks (0.48–0.54) are near it.

**Each signal against correctness:**

| signal | T1 AUROC | T1 tracks +/− | T1 low-q ratio | T3 AUROC | T3 tracks +/− | T3 low-q ratio | ρ T2 | ρ T3 |
|---|---|---|---|---|---|---|---|---|
| `plpConfidence_` | 0.72 | 7/2 | 2.07 | 0.76 | 8/2 | 1.48 | 0.61 | 0.45 |
| `rhythmStrength` (LEDs) | 0.72 | 6/3 | 1.45 | 0.77 | 6/4 | 1.34 | 0.64 | 0.47 |
| `periodicityStrength_` | 0.72 | 7/2 | 1.32 | 0.74 | 5/5 | 1.19 | 0.64 | 0.36 |
| ACF peak | 0.72 | 7/2 | 1.28 | 0.74 | 5/5 | 1.19 | 0.64 | 0.36 |
| `plpMeanReliability_` | 0.47 | 3/6 | 0.46 | 0.76 | 7/3 | 1.35 | 0.23 | 0.55 |
| `beatStability_` | 0.46 | 5/4 | 0.51 | 0.43 | 6/4 | 0.76 | −0.08 | −0.12 |
| `plpNNAgreement_` | 0.54 | 6/3 | 1.46 | 0.51 | 8/2 | 1.22 | −0.14 | 0.03 |
| **fold peakiness** | 0.66 | 4/5 | 2.81 | **0.79** | **10/0** | 1.88 | 0.30 | 0.53 |
| slot active | 0.58 | 7/2 | 1.51 | 0.62 | 7/2 | 1.28 | 0.45 | 0.31 |

Tracks +/− count only tracks with both right and wrong windows. Presence (onset recency) is 1 almost always and carries no information.

**What it says:**
- **No existing signal earns a vote** under the §6 bar.
- **Fold peakiness is the closest:** within every judgeable track it points the right way on T3 (10/0), with AUROC 0.79; its bottom quartile fails 1.88× as often (the bar is 2). It is the closest analogue to Grosche's PLP amplitude, the one confidence the literature validated moment to moment.
- **The LED gate's signals tell tracks apart, not moments.** `rhythmStrength`, `periodicityStrength_` and the ACF peak have pooled AUROC 0.72–0.77, but within tracks they split 5/5 to 6/4 on T3.
- **`plpConfidence_` (the bias's gate) is the best existing gate signal** (7/2 on T1, 8/2 on T3), still short of the per-track bar.
- **`beatStability_` and `plpNNAgreement_` carry no information.** Candidates for retirement.

### D3: where the T3 offset comes from (2026-12-03)

The harness and the labels share the audio clock. "Detection lag" is the onset detector's latency, which the scorer removes from predictions. A first version of this diagnostic subtracted that latency twice and reported a spurious 27 ms. The table is from the corrected run.

All values in ms; "residual" = T3 offset − (bass-flux delay − detection lag).

| track | detection lag | kick → bass-flux peak | T3 offset | residual | phase 0 after the kick |
|---|---|---|---|---|---|
| amapiano | 21 | 19 | −1 | 2 | 20 |
| dnb-energetic | 28 | 32 | 43 | 39 | 71 |
| dnb-liquid | 29 | 27 | 27 | 29 | 56 |
| dubstep | 29 | 37 | 48 | 41 | 77 |
| trap | 27 | 20 | 4 | 11 | 31 |
| reggaeton | 22 | 28 | 16 | 10 | 37 |
| techno-deep | 24 | 31 | 11 | 5 | 35 |
| techno-dub | 27 | 22 | 22 | 28 | 50 |
| techno-machine | 23 | 18 | 16 | 22 | 40 |
| goa | 20 | 26 | 7 | 1 | 27 |
| trance-party | 23 | 20 | 17 | 19 | 39 |

**What it says:**
- **The output phase is not the cause:** the output and internal phases give the same offset on every track in the harness.
- **The accent is designed to sit on the bass-flux peak, and on synthetic A1 it does** (within one frame; `test_rhythm_harness.py`).
- **On real tracks it often doesn't.** On 5 tracks the residual is under 11 ms: amapiano, goa, techno-deep, reggaeton, trap. On trance-party, techno-machine, techno-dub and dnb-liquid it is 19–29 ms (1.2–1.8 frames late). On the two mostly-wrong-period tracks it is 39–41 ms, where an offset means little.
- **Phase 0 lands 20–50 ms after the kick on the tracks with a stable period** (median 37 ms). That is the bass-flux peak delay (18–31 ms) plus the residual. Beat-synced LED effects therefore trail the kick by that much.
- **A candidate cause, from reading the code, untested:** the accent fold (`AT.cpp`, "Accent position from the TRANSIENT source") folds epochs at the *integer* period `bestPeriod` while the phase runs at the fractional `plpPeriodF_`. Each older epoch then lands Δ = periodF − bestPeriod frames off. With the recency weights exp(−0.2·k), the fold peak shifts by about 4.5·Δ frames, which is up to about 2 frames, and it varies by track with the fractional part of the period. That matches the spread above.
- **Next (phase 2, before S5):**
  - Test the cause with synthetic tempos whose beat lengths have different fractional parts (e.g. 120, 123, 126.7 BPM), as an L2 scenario. The residual should follow Δ if this is the cause.
  - If it is, the fix (folding at the fractional period) is a phase 4 behaviour change, with its own L7.
  - A fixed lead equal to the bass-flux delay, aligning phase 0 with the kick itself, is a separate owner decision about LED timing.

### D1: the tracker on the human kicks: input or decisions? (2026-12-03)

**Provisional: re-measure after the test gaps close (2026-12-04).** The harness placed oracle pulses with ceil, so about half of them landed a frame late (§4.1, fixed). The oracle runs below carry that jitter.

The rhythm sources were replaced by pulses at the human kicks, each placed at its own track's kick → bass-flux delay.
- O1: source 0 only.
- O2: all three sources.
- O3: kicks and snares into all three.

| | T1 period | T2 stability | T3 kick prediction |
|---|---|---|---|
| real input | 0.686 | 0.198 | 0.416 |
| O1 | 0.666 | 0.241 | 0.492 |
| O2 | 0.609 | 0.256 | 0.550 |
| O3 | 0.596 | 0.260 | 0.453 |

Per track:
- **Perfect kick input improves the pattern on some tracks:** T3 0.34 → 0.82 on trap and 0.18 → 0.55 on reggaeton with O2.
- **It does not improve the period on average:** T1 0.69 → 0.61, and with O2 dnb-energetic falls to 0.00, amapiano to 0.31, dubstep to 0.17.
- **Adding snares (O3) fixes the drum & bass periods but breaks trap and amapiano:** dnb-energetic 0.60, dnb-liquid 0.87, trap 0.26, amapiano 0.15.

**What it says:**
- **The period decision is the bottleneck, not the kick signal.** Given perfect kicks, the ACF candidate scoring still chooses wrong periods on syncopated material. A sparse kick train (breakbeat kicks on 1, the "and" of 2, and 3) has its strongest periodicity off the beat.
- **Which evidence finds the beat depends on the genre:** kicks for four-on-the-floor, kicks with snares for breakbeats. This is Goto's finding (snare backbeat gates the drum knowledge) and fw#26 (wrong multiple on DnB and garage).
- **Consequences:**
  - Phase 2 leads with the decisions: S1 and S2.
  - S2 gets a kick-plus-snare-band period vote beside the kick vote, so agreement between them can arbitrate.
  - The kick-event input (§4.4) stays, since it also helps T3.

### D2: the pattern bias on vs off, per reviewed track (2026-12-03)

**Provisional: re-measure after the test gaps close (2026-12-04).** The split by T3 window class matched within each class, so pairs across a window edge counted as a miss plus a false hit (§4.2, fixed). The "about the same in right and wrong windows" conclusion rests on that split. The whole-track columns are unchanged.

| track | drum F on / off | precision on / off | kick R on / off |
|---|---|---|---|
| techno-deep | 0.791 / 0.736 | 0.690 / 0.610 | 0.984 / 0.984 |
| trance-party | 0.665 / 0.625 | 0.509 / 0.461 | 0.983 / 0.989 |
| dnb-liquid | 0.854 / 0.829 | 0.755 / 0.712 | 0.964 / 0.982 |
| goa | 0.478 / 0.466 | 0.314 / 0.303 | 1.000 / 1.000 |
| amapiano, dnb-energetic, reggaeton, techno-dub, techno-machine | within ±0.004 | | |
| dubstep | 0.675 / 0.686 | 0.883 / 0.885 | 0.573 / 0.594 |
| trap | 0.542 / 0.557 | 0.457 / 0.464 | 0.508 / 0.540 |

**What it says:**
- **The bias helps:** mean drum F +0.011, up to +0.055 on techno-deep, all through precision.
- **It costs a little on dubstep and trap** (−0.011, −0.015), through kick recall.
- **Its effect is about the same in windows where the pattern was right and where it was wrong** (dnb-liquid +0.027 / +0.023). So the hypothesis that it hurts where the pattern is wrong is not supported, and gating it by trust can recover at most the ~1.5 points on dubstep and trap.
- **This supersedes the earlier "neutral" measurement** (pre-#178, older labels).
- **Consequence:** 4d stays where it is in the order. The bias is net positive on the reviews, and its improvement is a refinement, not a fix.

### Phase 2: the reference signals on the reviewed tracks (2026-12-03)

**Provisional: re-measure after the test gaps close (2026-12-04).**
- S3 "bins predict worse than the fold on 9 of 11" and `repPred` 0.83, 8/2 predate the snap fix (#225) and the cycle-edge and family fixes (#226). The bins-vs-fold comparison was never re-run, and §7 cites it.
- The S1 re-open in `run_signals` read the `repPred` of the cycle still in progress, up to one cycle of look-ahead, and from the raw-period S3 rather than the lock-following one (both fixed 2026-12-04, §4.5). The supervised T1 and switch counts below carry both.
- S2's `agree` had no music gate: it was defined on silence and noise (fixed 2026-12-04, §4.6). The S2 rows below carry it.

All L1 and L2 tests pass: 38 known-answer tests and 26 synthetic-audio scenario tests. The L2 tests found four design faults before any result was trusted, fixed as follows:
- **S1 holds through breakdowns** only with **evidence gating**: decisions without kick events in the last 2 s are ignored. In silence the ACF decided ×2 and ×3 periods.
- **S3 follows S1's lock:** on the raw period it reset twice in a breakdown.
- **Kick events need a music-present gate:** un-biased SuperFlux onsets within 2 s. At the fitted δ the bass-flux picker fired about 50 times a minute on pink noise.
- **The synthetic generator listed hits after the audio's end.**

**S1 period supervisor**, revised. Every 100 ms, today's decision flips family 8–89 times a minute on the reviews, so Davies' streak rule (written for 1.5 s decisions) never survived T_switch, and a wrong first lock stayed stuck. The revised rule:
- lock when a family holds 60% of a full 4.5 s window;
- switch when another family holds 60% and the lock's family is below 20%;
- apply the switch at the next cycle boundary.

The vote takeover is removed: it ping-ponged against the decisions, and fixed reggaeton but broke trap.

| track | flips/min, today | switches/min, S1 | T1 today | T1 S1 |
|---|---|---|---|---|
| amapiano | 39.7 | 2.3 | 0.49 | 0.54 |
| dnb-energetic | 88.9 | 2.6 | 0.33 | **0.21** |
| dnb-liquid | 33.6 | 0.6 | 0.71 | 0.82 |
| dubstep | 69.2 | 1.0 | 0.22 | **0.14** |
| trap | 68.4 | 2.1 | 0.73 | 0.90 |
| reggaeton | 44.1 | 4.7 | 0.75 | 0.89 |
| techno-deep | 7.9 | 0 | 0.98 | 1.00 |
| techno-dub | 49.3 | 1.8 | 0.67 | 0.76 |
| techno-machine | 88.2 | 0.9 | 0.72 | 0.84 |
| goa | 8.8 | 0 | 0.99 | 1.00 |
| trance-party | 23.1 | 0 | 0.95 | 1.00 |

- **Fewer flips:** S1 cuts flips from 8–89 a minute to 0–4.7.
- **Better on 9 tracks:** it raises T1 on 9 tracks (mean 0.69 → 0.74), by up to +0.17.
- **Worse on the two stably-wrong tracks**, dnb-energetic and dubstep. There it locks the dominant wrong family and holds it, where today's flipping was at least sometimes right. This is the risk §4.5 named.
- **It fails its acceptance rule** (no track down by more than 0.02), so it is not ready to take control.
- D1 already showed that the fix for those two tracks is in the decision itself, not the supervisor. Given the human kicks, the decision still picked wrong periods; with kicks and snares it found the drum & bass ones.

**Kick events**, un-biased bass-flux picker, δ 0.02 leave one track out:
- recall 0.60–1.00, precision 0.31–0.97;
- excellent on four-on-the-floor (techno-machine F 0.98, techno-deep 0.90);
- poor where bass lines move under the kicks: reggaeton precision 0.31, dnb-liquid 0.35, amapiano 0.49.

So the "kick-band" events are bass events.

**S3 section memory:**
- **It is a good confidence signal:** `repPred` has T3 AUROC 0.83, 8/2 within tracks, low-quartile ratio 1.93.
- **It is a poor predictor of where the kicks land.** Its bins predict next-cycle kicks worse than the PLP fold on 9 of 11 tracks; it is better only on goa (0.92 vs 0.79). Its evidence is the bass events above, so its pattern includes bass notes.
- The fold, built from the same bass flux but at the tracker's period and phase, predicts better.

**S5 synchrony:**
- a weak confidence signal (T3 AUROC 0.67, 6/4);
- its `dPhaseMs` agrees in sign with D3's residual: −15 to −17 ms on techno-deep, techno-dub and trance-party, where the predictions are late.

The L2 scenario A7 showed a finding about the tracker itself:
- **After a 40 ms kick displacement, the tracker's phase overshoots** and runs 20–62 ms early for about 10 s before settling. It does the same when the displacement ends.
- **This is a large phase error that phase correction itself creates.** Phase is the largest loss in T3.
- It is a phase 4 candidate (4f), with the stability test the plan already names.

**D3 follow-up, the integer-period accent fold: confirmed on synthetic tempos.**

| BPM | period − integer (frames) | predicted shift ms | residual ms |
|---|---|---|---|
| 120 | 0.25 | −13 | −1 |
| 122 | −0.26 | 14 | 18 |
| 123 | 0.50 | −26 | −8 |
| 125 | 0.00 | 0 | 7 |
| 126.7 | −0.41 | 22 | 19 |
| 128 | 0.30 | −16 | −3 |
| 131.3 | 0.57 | −30 | −26 |
| 135 | −0.23 | 12 | 14 |

- **Correlation 0.95:** the accent fold uses the integer period while the phase runs at the fractional one, so the accent shifts by up to about 26 ms depending on the tempo.
- **This is a correctness bug in a proven path.** The fix is to fold at the fractional period, as a phase 4 step with its own L7 (4g, below).

**Each signal against correctness** (as phase 1; none clears the §6 bar):

| signal | T1 AUROC | T1 tracks +/− | T1 low-q | T3 AUROC | T3 tracks +/− | T3 low-q |
|---|---|---|---|---|---|---|
| S2 `agree` | 0.73 | 8/1 | 1.93 | 0.78 | 6/4 | 1.41 |
| S2 `agree_lock` (against S1's lock) | 0.70 | 8/1 | 1.67 | 0.76 | 8/2 | 1.43 |
| S1 `lock_support` | 0.68 | 6/3 | 1.74 | 0.76 | 7/2 | 1.53 |
| S3 `repPred` | 0.69 | 7/2 | 1.84 | **0.83** | 8/2 | 1.93 |
| S3 `repN` | 0.63 | 7/2 | 1.75 | 0.70 | 5/5 | 1.61 |
| S5 `sync` | 0.61 | 6/3 | 1.41 | 0.67 | 6/4 | 1.36 |
| fold peakiness | 0.66 | 4/5 | 2.84 | 0.79 | **10/0** | 1.88 |
| `plpConfidence_` (today) | 0.72 | 7/2 | 2.07 | 0.76 | 8/2 | 1.48 |

**What phase 2 says:**
1. **For tempo,** S2's agreement with the period in force is the best flag of a wrong period: 8/1 within tracks, low-quartile ratio 1.93 against today's decision, just short of the bar. Against S1's lock it is 8/1 and 1.67.
2. **For pattern and phase,** `repPred` and fold peakiness are the best flags. Peakiness is the more consistent of the two (10/0).
3. **S1 is not ready to take control:** it locks the wrong family on the stably-wrong tracks.
4. **The cheapest real improvement found is a bug fix:** folding the accent at the fractional period.
5. **The kick-band events are bass events.** Anything built on them inherits bass-line noise on the reggaeton, amapiano and dnb-liquid kind of track.

### 4g: the accent fold at the fractional period (L7, 2026-12-03)

Before and after, from PR #225 (the reviews, with `--plp-fold-integer=1` as "before"):

| | integer fold (before) | fractional fold (4g) |
|---|---|---|
| synthetic accent residual, 8 tempos | −26 … +19 ms | 6–8 ms at every tempo |
| reviews, T3 next-cycle kick prediction (mean) | 0.416 | **0.463** |
| reviews, T2 phase stability (mean) | 0.198 | **0.220** |
| reviews, T1 period | 0.686 | 0.686 |
| reviews, drum F | 0.667 | 0.667 |
| reviews, median accent residual | 19.1 ms | **8.3 ms** |

**Not in #225:** the `repS` / phase-excess / tempo-gate comparison that phase 4 asks of every step (§7) was not done there beyond the CI floors. It needed no new tooling, so it was run afterwards with `tracker-ab.yml` (staging, `opts=--plp-fold-integer=1`). This is the pinned corpus's 18 tracks at 35/60/90 fps, scored against the ADTOF labels as the corpus gate is:

| | integer fold | fractional fold (4g) |
|---|---|---|
| phase excess (mean) | 0.078 | 0.081 |
| lock / worst 20 s | 0.170 / 0.156 | 0.174 / 0.160 |
| tempo gate | 0.688 | 0.688 |
| `repS` | 0.714 | 0.713 |
| kick recall ±50 ms / drum F | 0.890 / 0.620 | 0.889 / 0.620 |

No gate regresses. Phase excess and lock rise slightly, and `repS` and kick recall move by 0.001.

**Tests (R9):**
- L2 (independent): the residual is within a frame at four tempos far from an integer period, and larger with the old fold (`test_rhythm_harness.py`).
- L3: the ACF equivalence gate compares with `acf_reference.h`, which #225 changed to fold like the firmware, so it can't catch a mistake the two share. Since 2026-12-04 `fold_reference.py` folds from the definition instead (numpy, epochs at the fractional period). `test_fold_reference.py` checks that reference on pulse trains, then checks the firmware's accent against it on six tempos (the harness's `--acf-snapshots`). The integer fold must fail both checks.
- Mutation: done.

### Phase 3 and the post-review re-run (2026-12-03)

**Provisional: the firmware `agree`, `lockSupport` and lock (T1) rows predate the 2026-12-04 parity fixes (below, "Changed 2026-12-04: the parity fixes"). Re-measure before using them.**

After 4g merged and two code reviews were fixed, every study was re-run. The S3 fixes were the cycle edges (a kick just before the next start was credited to the wrong cycle) and the period families (a centroid, so ×2 steps don't chain and tempo jitter doesn't split).

**Phase 0, corrected binning:** kick `repPred` is 0.58 against 0.50 for snares at 8 s, and 0.73 against 0.71 with no forgetting. Kicks are ahead on 7 of 11 tracks. The conclusion holds: kicks repeat slightly more, by genre.

**The firmware's own signals on the reviews** (`RhythmSignals`, read from the harness columns):

| signal | T1 AUROC | T1 tracks +/− | T3 AUROC | T3 tracks +/− | T3 low-q ratio |
|---|---|---|---|---|---|
| fold peakiness (pattern dump at wrap) | 0.78 | 6/3 | **0.85** | **9/0** | **2.12** (earns a T3 vote) |
| firmware `repPred` | 0.72 | 7/2 | 0.86 | 7/1 | 2.14 |
| firmware fold peakiness (at analysis) | 0.77 | 6/3 | 0.82 | 8/1 | 2.13 |
| firmware `lockSupport` | 0.71 | 5/4 | 0.79 | 4/4 | 1.77 |
| firmware `agree` | 0.66 | 7/2 | 0.75 | 7/2 | 1.36 |
| `plpConfidence_` (today) | 0.71 | 7/2 | 0.75 | 7/2 | 1.49 |

- In the Python reference, S3's `repPred` now also earns a T3 vote: 0.84, 9/0, 2.10.
- The firmware's lock (S1, reported only) raises T1 on 8 tracks: reggaeton 0.75 → 1.00, trap 0.73 → 0.89, techno-dub 0.67 → 0.88, techno-machine 0.72 → 0.87, dnb-liquid 0.71 → 0.79. It is worse on the two stably-wrong tracks: dnb-energetic 0.33 → 0.29, dubstep 0.22 → 0.14.
- **What it says:** the chip now carries the two best "is the pattern about to be wrong?" flags, peakiness and `repPred`, both at or near the bar. They are candidates for 4a, the LED gate on Q. S1 is still not ready to take the period.

### 4a: the trust Q and the beat gate (2026-12-03)

**Provisional: re-measure with the rest (2026-12-04).** The Q maps read firmware `repPred` and peakiness. The parity fixes change `repPred` only after 30 s of silence with the cycles off the lock (none expected on the reviews), but the full re-measure replaces these numbers.

**Offline** (`trust_study.py`; maps fitted leaving one track out):

| Q variant | T3 AUROC | T3 tracks +/− | T3 low-q ratio |
|---|---|---|---|
| peakiness at the cycle start | 0.82 | 9/0 | 2.13 |
| S3 `repPred` (firmware) | 0.82 | 8/1 | 1.99 |
| **Q = min of the two maps** | **0.87** | **9/0** | **2.10** |
| product of the two maps | 0.87 | 8/1 | 2.08 |
| `rhythmStrength` (today's gate) | 0.77 | 5/4 | 1.37 |

- **Q beats its best component** (0.82) within tracks, as the plan requires for combining.
- **Peakiness works better taken at the cycle start than at each analysis** (0.85 against 0.82 for the firmware-only combination), so the firmware now takes it there.

**The gate**, with Q and `rhythmStrength` open on the same share of windows:

| generator (threshold) | open share | wrong when open: `rhythmStrength` / Q | right windows missed: `rhythmStrength` / Q |
|---|---|---|---|
| PlasmaGlobe (0.2) | 0.89 | 0.55 / 0.60 | 0.00 / 0.00 |
| Water (0.3) | 0.70 | **0.54 / 0.44** | **0.19 / 0.03** |
| Fire (0.5) | 0.36 | 0.28 / 0.25 | 0.35 / 0.33 |

- **Where it helps:** at Water's share, Q cuts the beat effects that fire while the next cycle's kicks aren't predicted from 54% to 44% of open windows, and cuts the missed good windows from 19% to 3%. At Fire's share, the gain is small.
- **Where it doesn't:** at PlasmaGlobe's share (open 89% of the time) Q doesn't help, so PlasmaGlobe stays on `rhythmStrength`.

**On the chip:**
- `RhythmSignals::trust()`: fold peakiness at each cycle start and `repPred` through the two 16-knot maps (fitted on all reviewed tracks); the minimum of the available ones; it falls at once and rises with a 2 s time constant.
- `control.beatTrust` = Q × rhythm presence.
- `control.beatGate` = `rhythmStrength` by default. With `beatgatetrust` on, it is Q mapped piecewise-linearly so that Water's 0.3 opens at Q 0.051 and Fire's 0.5 at Q 0.462, the same shares as today.
- Fire's locked beat and Water's beat waves gate on `beatGate`.
- Stream field `tq`; harness columns `beat_trust`, `beat_gate`; harness `--beat-gate-trust=1`.
- **Off by default: no behaviour change until the owner turns it on.**
- **Tests:** parity of Q (L3), the L4 byte-identity with the signals off, a C++ check that Q falls at once and rises slowly, and the gate comparison on the firmware's own Q (in-sample).

**The firmware's own Q** (the harness's `beat_trust`, with the chip's dynamics; its maps were fitted on all tracks, so these numbers are in-sample):
- **Water:** wrong when open 0.54 → **0.44**; missed good windows 0.19 → **0.02**.
- **Fire:** 0.28 → 0.27.
- **PlasmaGlobe:** unchanged.

This agrees with the leave-one-track-out design (0.44 and 0.03 at Water's share). The gain is real for Water and negligible for Fire.

**On the box (2026-12-03): a small gain on the nRF, a large loss on the ESP32-S3; `beatgatetrust` stays off.** blinky_time `scripts/testbox/camera/beat_gate_review.py` (bt#559, corrected in bt#560): each of the 11 reviewed tracks, 90 s from the track's validation seek, Water, once with each setting, both chips (nRF52840 `b211-dev-a4178eb3`, ESP32-S3 the same tree), the box camera on both grids, and the chips' stream (phase, rhythm strength, Q) tapped. Beats are the phase wraps. A beat is "on a hit" within 70 ms of a human kick or snare, after the run's measured lag and seek and relative to the run's steady beat offset (as T3's offset search), inside drum sections only. Both rules are scored on every run, since the tracker doesn't depend on the setting.

| chip | rule (Water 0.3) | beats shown | wrong when shown | on-hit beats missed |
|---|---|---|---|---|
| nRF52840 | `rhythmStrength` | 1535 / 2391 | 0.233 | 0.280 |
| nRF52840 | Q | 1502 / 2391 | **0.210** | **0.276** |
| ESP32-S3 | `rhythmStrength` | 1582 / 2466 | 0.282 | **0.272** |
| ESP32-S3 | Q | 1062 / 2466 | 0.267 | 0.501 |

Fire (0.5): Q opens on 228 (nRF) and 141 (S3) of about 2,400 beats, against about 825 for `rhythmStrength`, at a similar share wrong. So it misses 88–93% of the on-hit beats.

- **On the nRF the gain is real but small:** 2 points fewer wrong, the same missed. The offline study predicted 10 and 16 points; this per-beat measure isn't T3's per-window one, but it is much smaller. Single tracks move a lot: techno-machine shows 6 of 109 beats on rhythm strength and 78 on Q, at 0.26 wrong.
- **Q doesn't carry across mics.** Same firmware, same tracks: the S3's Q is far lower on trance-goa (median 0.02 against the nRF's 0.22), trance-party (0.02 / 0.15) and techno-deep (0.03 / 0.38), while rhythm strength matches. Its inputs read lower on the S3: fold peakiness 0.84–0.85 against 0.88–0.91, and `repPred` 0.34 against 0.52 on goa. The maps are steep in that range and were fitted on the harness's clean audio. Any Q map needs scale-free inputs, or fitting per platform, before it can gate anything.
- **The camera can't see the difference on the 8x8 grids.** The rise after beats where only the live rule opened is no larger than after beats where only the other one did (nRF 4472 against 4873; S3 4376 against 4782). The grid's response follows the music's intensity: highest when both open, lowest when both are closed. Water's beat wave, three cells on one edge plus some drops, is lost in its per-hit ripples at this size.
- **The beat sits on the kick on the box.** Steady offsets from the human hits are −9 to +20 ms on the tracks the tracker locks; only dubstep and dnb-energetic, the wrong-period tracks, read further off. An earlier version of this section reported 16th-note offsets (techno-deep −115 ms); that was the review leaving out the validation seek (3 s on techno-deep, 3 s mod the 480 ms beat ≈ 120 ms). It was confirmed by timing the nRF directly: its mel stream and phase against the player's DAC start, played from 0 s, put the beat on the kick (+0 ms with the calibrated 55 ms path, R 1.00).
- **An incident during the run:** the ESP32-S3's USB serial stopped sending for 110 s after a brief host-side read gap (both chips skipped 2–4 stream lines at once). Its firmware kept running (no reset, `streamDropped` 600), and the server's reconnect brought it back. It was the first such alert in the box's log. Follow-up: the S3's USB serial output should recover by itself after a short host stall.

**4a next:** parked with the LEDs (owner, 2026-12-03); `beatgatetrust` stays off. If it returns: Q's inputs must be scale-free (peakiness against the track's own range, as the verifier normalizes) or fitted per platform, judged on both chips.

### Fixed 2026-12-03: the high-band picker

**Provisional: the `agree` tables below predate the 2026-12-04 parity fixes (source votes, event rings, boundaries). The event F numbers move a little too: the study's presence gate now counts an event exactly 2 s after an onset (it dropped about 1 in 100 of those). Re-measure.**

**The chip's high-band events never fired.** `RhythmSignals` picked `getHighFlux()` (2–8 kHz flux per bin, peaks 0.003–0.02 on the reviews) at the kick delta, 0.02. So S2's kick + high-band vote (4.6) was kicks only on the chip, and the firmware `agree` above was measured without it.

- **Root cause:** phase 2's reference picked a different signal, the sum of the frame dump's 1.25–8 kHz band fluxes, and was never fitted for highs (it reused the kick delta). The port kept 0.02 on the chip's smaller signal. The mirror copied it, so L3 parity passed.
- **Fix:** phase 2 now picks the chip's own signal (`highflux`). Its delta is fitted leave one track out against the human snares, like the kick one, and `HIGH_DELTA` is the all-tracks fit, **0.002745**. The folds chose 0.0024–0.0031, and mean F peaks broadly at 0.0022–0.0031. The old band-sum reference stays as `high_events_preport`, snare stage A's baseline.
- **Events against the snares** at the chip delta: mean F **0.40** (0 before the fix), range 0–0.86. Best on amapiano (0.86) and dnb-liquid (0.83). Weakest where hats share the band (goa 0.32, precision 0.19) and on dubstep (0.26). techno-deep gives none: its high band never reaches the delta (99.9th percentile 0.003). Leave-one-track-out F is 0.40 too. These are high-band events, not snares: hats fire them as well.
- **S2 with a live high vote:**

| signal | T1 AUROC | T1 tracks +/− | T1 low-q | T3 AUROC | T3 tracks +/− | T3 low-q |
|---|---|---|---|---|---|---|
| reference `agree`, kicks only (the chip before) | 0.70 | 7/2 | 1.81 | 0.74 | 7/2 | 1.40 |
| reference `agree`, live high vote | 0.73 | 8/1 | 1.92 | 0.75 | 7/2 | 1.39 |
| firmware `agree`, before | 0.66 | 7/2 | 1.74 | 0.75 | 7/2 | 1.36 |
| firmware `agree`, after | 0.70 | 7/2 | 1.95 | 0.76 | 7/2 | 1.36 |
| firmware `agree_lock`, before → after | 0.63 → 0.65 | 7/2 | 1.44 → 1.60 | 0.71 → 0.72 | 4/5 → 6/3 | 1.35 → 1.31 |

- **What it says:** the high vote does what §4.6 expected, a little. It raises S2's tempo flag (firmware T1 AUROC 0.66 → 0.70, low-quartile ratio 1.74 → 1.95), which now matches the phase 2 reference. It still misses the §6 bar (7/2 tracks). Nothing reads `agree` yet (R1).
- **Tests that catch it now** (R9):
  - L1 C++ and Python: events at the signal's real scale.
  - L2, reference and firmware: snare recall ≥ 0.9 on A4–A6.
  - L3: the traced `highEvents()` count.

### D4: where pattern prediction is lost (2026-12-04; provisional)

**Provisional until the test-gap PRs land and the full re-measure confirms these numbers.**

`tracker-study.yml` study `pattern_loss`, run 47282425065 (staging 52e440f plus this PR, corpus main 61c43d4: 15 complete reviews). Design and tests: §4.12. The run passed the test gate first: 408 tests on corpus main, no skips, the C++ units included. Its table is identical to the run before staging's test-gap PRs were merged in (47276073866).

**What these numbers rest on:**
- D4's own L0, L2, mutation and leakage tests (§4.12).
- `confidence_study.t3_windows`: the T3 match and offset search, tested in §4.0's L0 and in D4's cases.
- The lag: `confidence_study.detection_lag`, whose search §4.0 now tests (a synthetic 30 and 80 ms lag recovered). D4 doesn't depend on its accuracy anyway: its T3 is unchanged with the lag 60 ms wrong (tested).
- Not `evaluate()` or the vote rule.

**Four earlier runs were wrong, each caught before this one and now covered by a test:**
- The human pattern was read with an absolute threshold. It abstains where the tracker's reading always predicts, and put "both" at 0 on dubstep and dnb-energetic.
- The windows depended on the variants (79 of 250 dropped on amapiano).
- The human pattern learned tracker cycles that overlap the next one, so later hits reached a prediction.
- It didn't learn the warm-up.

T3 (next-cycle kick F) per track, over the 4 s windows that hold a human kick. Timing = the cycles; pattern = where in the cycle the kicks are expected. O-timing and both use the human grid at the tracker's multiple of the beat; the bar columns use 4 beats.

| track | grid fit | T1 | today | refold | O-timing | O-pattern | both | O-timing bar | both bar | dominant |
|---|---|---|---|---|---|---|---|---|---|---|
| afrobeat | 0.97 | 0.53 | 0.44 | 0.45 | 0.83 | 0.48 | 0.75 | 0.88 | 0.90 | timing |
| amapiano | 1.00 | 0.49 | 0.49 | 0.54 | 0.54 | 0.53 | 0.57 | 0.58 | 0.84 | neither |
| dnb-energetic | 0.99 | 0.33 | 0.25 | 0.27 | 0.27 | 0.23 | 0.30 | 0.38 | 0.53 | neither |
| dnb-liquid | 0.99 | 0.71 | 0.54 | 0.56 | 0.65 | 0.76 | 0.85 | 0.70 | 0.96 | pattern |
| dubstep | 0.98 | 0.22 | 0.23 | 0.26 | 0.40 | 0.21 | 0.43 | 0.45 | 0.58 | timing |
| trap | 1.00 | 0.73 | 0.31 | 0.32 | 0.36 | 0.28 | 0.44 | 0.67 | 0.98 | neither |
| reggaeton (out of the pool) | 0.90 | 0.75 | 0.34 | 0.40 | 0.54 | 0.42 | 0.45 | 0.60 | 0.72 | timing |
| techno-deep | 1.00 | 0.98 | 0.92 | 0.93 | 0.95 | 0.93 | 0.95 | 0.95 | 0.95 | neither |
| techno-dub | 1.00 | 0.67 | 0.58 | 0.64 | 0.73 | 0.52 | 0.76 | 0.61 | 0.85 | timing |
| techno-machine | 1.00 | 0.72 | 0.42 | 0.43 | 0.52 | 0.27 | 0.48 | 0.80 | 0.81 | timing |
| techno-minimal-01 | 1.00 | 1.00 | 0.59 | 0.57 | 0.62 | 0.94 | 0.97 | 0.66 | 0.97 | pattern |
| techno-minimal-emotion | 1.00 | 1.00 | 0.69 | 0.68 | 0.65 | 0.88 | 0.99 | 0.62 | 0.99 | pattern |
| goa | 1.00 | 0.99 | 0.95 | 0.96 | 0.96 | 0.95 | 0.97 | 0.92 | 0.97 | neither |
| trance-infected | 1.00 | 0.99 | 0.63 | 0.60 | 0.63 | 0.93 | 0.98 | 0.68 | 0.98 | pattern |
| trance-party | 1.00 | 0.95 | 0.88 | 0.86 | 0.86 | 0.87 | 0.92 | 0.68 | 0.92 | neither |
| **mean (14 tracks)** | | 0.74 | **0.56** | 0.58 | **0.64** | **0.63** | **0.74** | 0.68 | 0.87 | |

The pooled mean and the counts below leave out reggaeton: its grid fits at 0.90, below §6's 0.95. With it, the means are within 0.02.

"Dominant" means the oracle that recovers more T3 from today does so by more than 0.05, and itself recovers more than 0.05.

**Snares (T3s), the human snare pattern, 14 tracks:**
- at the tracker's cycles: 0.45 mean (0.13–0.82);
- at the human grid, at the tracker's multiple: 0.61 (0.38–0.94);
- at the human bar: **0.87** (0.62–0.99).

Today's tracker predicts no snares, so there is no today or O-timing for them.

**What it says:**
- **Neither loss dominates overall.** Fixing the timing gains 0.08 on average (0.06 against the emulated fold, `refold`). Fixing the pattern gains 0.06.
- **Per track it splits:**
  - timing on 4 (afrobeat +0.39, dubstep +0.18, techno-dub +0.15, techno-machine +0.10; reggaeton, outside the pool, +0.20);
  - pattern content on 4 (techno-minimal-01 +0.35, trance-infected +0.31, dnb-liquid +0.22, techno-minimal-emotion +0.19);
  - neither on 6.
  - Phase 1's "timing dominates" holds on some tracks, not overall.
- **Where the pattern is the loss, the timing is already right.**
  - On techno-minimal-01, techno-minimal-emotion and trance-infected, T1 is 0.99–1.00.
  - At the tracker's own cycles, the human pattern predicts at 0.88–0.94 and the bass-flux fold at 0.59–0.69.
  - Phase 2 found that the kick-band events are bass events where bass lines move. D1's check of this on these tracks waits for the re-measure.
  - On these tracks the evidence is the loss.
- **The cycle length is a third loss.**
  - On trap the tracker's cycle is one beat 72% of the time. There the bass-flux fold predicts at 0.36 and the human pattern at 0.44. At the bar they reach 0.67 and 0.98.
  - techno-machine goes from 0.52 to 0.80 the same way.
  - A pattern that spans the bar can't be predicted on a beat-long cycle, whatever the phase.
  - The bar isn't free for the fold: trance-party loses 0.18 there, since fewer bar-long epochs fit the 792-frame buffer.
- **The ceiling with today's evidence is 0.68 at the bar, against 0.87 for the human pattern.** At the bar, the evidence leaves at least 0.1 on 10 of the 14 tracks.
- **dnb-energetic is hard even for the oracles:** 0.30 at the human grid on the tracker's multiple, 0.53 at the bar. Its kicks vary (phase 0 kick `repPred` 0.38).
- **Snares are as predictable as kicks at the bar** (0.87 each). At the tracker's cycles they reach only 0.45, mostly because a backbeat needs at least two beats.
- **Checks:**
  - The emulated fold is within 0.07 of the tracker's own on every track, so O-timing measures today's evidence.
  - On dnb-energetic and dubstep, O-timing's offset is about −130 ms: there the fold's peak isn't the kick.
- **For §7 (order unchanged):** D4 puts the evidence (items 3 and 6) and the cycle length (item 5, judged by T3) beside phase stability (item 4). Phase stability is not ahead of them.

### Changed 2026-12-04: the chip's agreement needs kick events; S1's re-open reads ended cycles

Both are reported-only fields, matched to the reference as it was corrected the same day (`phase2_study.run_signals`):
- **`agree`, `agree_lock` (`agr`, `agl`) are undefined without kick events in the last 2 s**, the gate S1's decisions already use. On room noise (synthetic A9) the ACF still decides a period and its source votes clear the 0.05 floor, so the chip reported about 0.3 there; plan 4.6 expects undefined. Found by the firmware L2 test (`test_rhythm_signals_l2.py`).
- **S1's re-open reads the last two ended cycles, and both must be scored.** The chip read the last two scored cycles however far back, so a collapse from before a breakdown or an off-lock stretch could halve the window after it. It never read a cycle still running (no look-ahead).
- **The firmware `agree` / `agree_lock` / `lockSupport` numbers above predate both changes.** On the 8 corpus tracks checked offline, the gate changes `agree` on 1–31% of decisions. The re-open rule changes the lock on amapiano, breakbeat-drive, dnb-energetic, dubstep and garage. Re-measure before using them.

### Changed 2026-12-04: the parity fixes (reported-only signals; §4.5–§4.7)

Seven disagreements between the chip and the Python references, each decided once in §4.5–§4.7 and implemented the same on both sides. Each has a known-answer test on the reference, the mirror and the chip, and a wrong variant that must fail. The parity tests carry no tie exceptions now; the source votes' float-vs-double precision ties are counted and listed (§4.6 L3).

| # | Change | Side that was wrong | Earlier numbers it affects (all provisional until the re-measure) |
|---|---|---|---|
| 1 | S2's source votes are each source's best beat lag over every lag 20–80 | **the chip** (pass 1's grid peak) | every firmware `agree` / `agree_lock` (phase 3 table; the high-band fix's firmware rows; the 8-track check above) |
| 2 | Event votes over the newest 96 kick and 96 high-band events, on integer frames | the chip's 32/48 rings bound on 6 and 9 of 18 tracks; the study unbounded | firmware `agree` on techno-minimal-01, trance-infected, techno-minimal-emotion, amapiano, trance-goa, dnb-energetic and the rest the rings bound; the study's S2 rows only where 8 s held over 96 events |
| 3 | Evidence: a kick at most 125 frames back, inclusive | **the reference** (strict < 2 s, in seconds) | phase 2's S1 table (T1 S1, switches) and S2 rows: decisions exactly 2 s after a kick |
| 4 | A re-open halves the span read, keeps the older entries | **the reference** (dropped them) | phase 2's S1 table, where a re-open ended before a switch |
| 5 | Boundaries: families inclusive and cross-multiplied, shares as integer tests, the 8 s window and the 64-frame interval on integer frames | both (each side's arithmetic decided exact ties its own way) | S1 on both sides where an exact 4% or 60% occurred; S2 where a vote sat on a boundary (the xref listed 0–2 per track) |
| 6 | S1 reads at most one decision per 96 ms; "full" by the run's length | both (the chip's 48 entries at ≤ 88 ms; both sides' "full" at spacings of 15, 18, 19, 22, 24 frames) | nothing at the default 100 ms except where evidence gaps sat at the window's start: S1 rows on both sides (firmware lock T1, `lockSupport`; phase 2's S1 table) |
| 7 | S3's silence clock runs on off-lock cycles | both (a design gap) | `repPred` after over 30 s of silence with the cycles off the lock (not expected on the reviews); the 4a Q maps read `repPred` |

Also the study's presence gate (§4.4) now compares integer frames. An event exactly 125 frames after an onset counts, as on the chip; in seconds the gate dropped it for about 1 in 100 onset frames. This touches phase 2's kick- and high-event scores, the δ fits, and snare stage A's baseline by at most a few events per track.

## 10. Open questions

1. **Snares.** Phase 0 shows they repeat as much as kicks, and the literature's rhythm priors helped snares most. Detection is what limits them. Should the chip ever track snare repetition, once a snare signal can be detected without bias (the verifier, a high band)? This is the owner's call.
   - **Researched 2026-12-03** (`SNARE_DETECTION_RESEARCH_2026_12.md`; the owner wants snare detection improved: the band is full of other percussion). Recommendation: a reported-only snare-role score on the un-biased candidates (track-relative timbre features, weights fixed offline on the reviews); snare repetition only after an offline reference reproduces the human snare pattern on the reviews. Its §6 lists the owner's questions.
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
   - **Can S3's held cycle be a bar** on the tracks with bar-long patterns? The claim in §4.7 is being checked there. It decides what the two-bar memory's "2×" means (§4.18) and whether phrase position can count bars (§4.21a).
   - **Can M1 decide the phrase items** with so few phrase events per track (research §5)? If it can't, phrase position and the crash stay unbuilt rather than being built on thin evidence.
   - **Which features stay on the nRF52840**, once each is measured (§8). The owner's rule: as many as possible, trimmed by measured impact.
   - **The phase filter on the chip.** It is in the "Don't retry" family (§4.17), so porting it, even reported only, is an owner checkpoint after its offline L5.
   - **When to look at NN assistance again** (owner answer 1: after programmatic detection). If a rhythm network returns, its targets must respect CLAUDE.md's rule against beat-tracker output (§4.23).

## 11. Housekeeping found by the map (separate small PRs, no behaviour change)

- ~~`AudioControl.h:75, 81-82` documents a confidence fallback and a `max()` that don't exist.~~ Fixed 2026-12-03.
- `plpVarianceSens` is persisted and settable but never read. Removing it needs a settings-version bump; left for a settings PR.
- ~~Stale comments~~ (fixed 2026-12-03):
  - ~~`AT.cpp:1134-1136`: the PLP fold is bass flux, not broadband flux.~~
  - ~~`AT.h:87`: "NN-gated flux".~~
  - ~~The `beatStability_` stream comment.~~ `beatStability_` retired.
- ~~`AUDIO_ARCHITECTURE.md:189`: the slot check runs "every 4 beats"; it is every 4 cycles.~~ Fixed 2026-12-03.
- ~~`AT.h:278-279` and fw#26 attribute the same 0.60 → 0.67 to different changes.~~ The note was on the wrong line; it belongs to `tempoPriorWidth`, as fw#26 says. Moved 2026-12-03.
- Source 2 writes the same mic level into every frame of a multi-frame update (`AT.cpp:134, 340`). This is a behaviour item: measure it, then fix it in its own PR.
- The BPM-jump slot reset can't fire on a tempo decrease. This is a behaviour item, fixed by 4b's lock-change reset.
