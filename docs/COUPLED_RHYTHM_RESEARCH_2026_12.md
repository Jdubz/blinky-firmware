# Coupling the rhythm estimators: research against our pipeline (2026-12-02)

Research, not a plan. The owner (2026-12-02): we over-trust the tempo, phase and pattern estimates; every estimator should assist and correct the others, none independent; and the chip should track reliability and repetition itself ("the more times a pattern has repeated recently, the more likely it is to happen again"). This note maps what our firmware does today, what published systems did, and what transfers to a Cortex-M4 and an ESP32-S3. New signals start as reported-only, beside the proven mechanisms, until measured reliable (owner, the same day).

Companions: the full verified evidence is in `COUPLED_RHYTHM_LITERATURE_2026_12.md`, the estimator-by-estimator map in `RHYTHM_ESTIMATOR_MAP_2026_12.md`, and the plan built on both in `COUPLED_RHYTHM_PLAN_2026_12.md`.

## 1. What we have: tempo, phase and pattern are open-loop and trusted

Read from staging (`blinky-things/audio/AudioTracker.cpp`, `AT` below; line numbers as of 2026-12-02):

- **Two separate paths.** Onsets come from SuperFlux and the online picker. Tempo, phase and pattern come from three rhythm sources: bass flux, whitened bass mel and mic level, then the sliding ACF, PLP and the slot cache (`AT.cpp:305-343`). Picked onsets never reach tempo, phase or the pattern. The only return path is onset recency (`rhythmPresence`, a 2 s hold), which gates outputs, not estimators.
- **The period decision is trusted blindly** (`AT.cpp:1046-1047`). It is applied every 100 ms whenever any candidate exists. There is no strength floor beyond pass 1's 0.05, no margin over the runner-up (`acfBestScore_` is only checked for < 0), no agreement test between the three sources, and no hysteresis toward the current lock. Everything rhythmic hangs off it: phase advance, `beatCount`, pattern length, the bias, the slots, `bpm_`, AudioBus `periodFrames`.
- **Phase correction is unconditional** (gain 0.3, or a 1.0 snap on a > 10% period change, `AT.cpp:1062-1066`). The accent is accepted if the fold peak beats its mean by 1e-6.
- **The LEDs see one confidence, the bias another.** Generators gate `beatCount` and `plpPulse` on `rhythmStrength` = ACF beat-peak height × onset recency (`AT.cpp:1751`); Fire 0.5, Water 0.3, PlasmaGlobe 0.2. The bias uses `plpConfidence_`, which no generator sees. `AudioControl.h:75, 81-82` documents a confidence fallback and a `max()` that don't exist in the code.
- **What the confidences are made of:**
  - `plpConfidence_` = ACF strength (the same input as periodicity) × loudness × agreement with a loudness fold (`AT.cpp:1319-1323`). None of that measures whether the pattern repeats bar to bar, predicts onsets, or keeps phase.
  - Without the rhythm fade, `rhythmStrength` read 0.45–0.77 in room noise (`AT.cpp:1722-1724`): direct evidence that ACF height is not reliability.
- **Repetition signals exist and are unused:**
  - `plpMeanReliability_` (per-bin consistency of the fold across epochs) goes to telemetry only.
  - `slot.totalBars`, the one repetition count, only opens the template-seeding window.
  - `beatStability_` is computed and unused.
- **One self-reinforcing loop.** Slot recall raises `plpConfidence_` from a stored value (`AT.cpp:1586-1589`). The raised value then clears the bias (0.3) and save (0.25) gates. Seeding writes fixed templates into slots permanently. The BPM-jump reset can't fire on a tempo decrease (`bpm_` is an EMA at 0.85, so the > 15% jump needs a raw BPM above twice the smoothed one).
- **Never measured: whether any confidence predicts correctness.** The harness writes `plp_conf` and `rhythm` to its CSV (`tests/tracker/tracker_harness.cpp:340-347`); no script scores them. Tempo is scored only folded over ×0.5/1/2/4, and the only comparison of the PLP pattern with ground truth is a diagnostic: `tests/tracker/pattern_bias_study.py` (2026-11-04) reads the pattern value and confidence at labelled kicks and suppressed hits against all frames. No script calibrates a confidence against correctness. The bias was measured neutral on drum F and `repS` (0.662 on and off, 2026-11-03, before the #178 onset STFT).

Onsets themselves, on the owner's 11 complete reviews (`drum_errors` study, #208): recall 0.902, precision 0.536. Kicks only: recall 0.891, but 36% of detections land on a kick.

## 2. What published systems did

Each item gives the mechanism, then what was measured. Full citations are in section 6.

- **Joint models put the bar pattern in the likelihood, not the threshold.**
  - Mechanism: the bar pointer (Whiteley, Cemgil & Godsill 2006) holds tempo, meter, pattern and bar position in one state. A pattern gives the expected onset rate at each bar position, so a bar of triplets reads as a rhythm change, not a tempo change.
  - Krebs, Böck & Widmer 2013, patterns as observations: Ballroom beat CMLt 70.1 → 83.0 with 8 patterns; downbeat CMLt 40.1 (Klapuri) → 71.5. Beat AMLt was unchanged: patterns fix the metrical level, not the phase.
  - Krebs et al. 2015, efficient state space: tempo may change only at beat positions. It improved 32 of 33 test cases, and the authors credit that one rule.
  - Running forward-only costs 2–5 points: Klapuri causal 68 vs 73; madmom online; real-time PLP (Meier, Chiu & Müller 2024) GTZAN F1 74.7 vs 79.1 offline. PLP on ground-truth activation reaches 91.9, so the onset function is the bottleneck, not the PLP stage.
- **Couplings that held up were one-way and gated.**
  - Goto 2001: kick and snare onsets matched to 8 bar templates were used **only to label which beat is which** ("the detected drums include many mistakes … used only to label a beat time with its beat type"). They never placed beats, and only when snare autocorrelation showed a backbeat. No ablation was published.
  - Davies & Plumbley 2007: a locked "context" tracker (tight Gaussian around the locked period) sits under a memoryless "general" estimator that keeps running as a supervisor. Switching needs the new period outside the Gaussian and consistent for 3 frames; aubio adopted it.
- **Rhythm priors help drum detection a little, mostly snares, and fail in known ways.**
  - Degara et al. 2011: a tempo-derived prior over onset candidates gave F 76.5 → 83.5, offline, flat across prior weights 0.2–0.8. This is the closest published analogue to our pattern bias.
  - Ueda 2019: snare +3.1, kick unchanged.
  - Gillet & Richard 2007: +1–2 F with a model learned from the system's own first pass (oracle: snare to 67.0). A prior can only fix marginal peaks.
  - Failures: fills flattened (Ishizuka 2020); patterns outside the learned set collapse (Thompson 2014: hard rock F 3.7); beat-to-drum gains vanish when beat F is about 47 (Vogl 2017).
- **Agreement between cheap estimators is a good failure flag, a weak success flag.**
  - Zapata et al. 2012/2014: committee agreement (mean mutual agreement) as confidence. AMLt 89.9 above 1.5 bits vs 58.8 below.
  - Holzapfel 2012: low agreement reliably predicts failure; high agreement is weaker evidence of success.
  - Degara 2012: reliability is output only, never fed back.
- **PLP's own amplitude is a measured confidence.** Grosche & Müller 2011, frames with PLP peak ≥ 0.95: Beatles 89.0% → 98.5% correct, at 59% of the time retained. It is blind to metrical level and drops at tempo changes. Meier 2024 defines the same per-peak "beat stability" (no threshold or measured effect of using it given).
- **Repetition and expectation, the owner's idea, is published only in pieces:**
  - Large & Jones 1999, dynamic attending: an attentional focus κ from a running synchrony value, updated at each event (s ← s − η(s − cos 2πφ)), capped at 0.95 so certainty is never reached. On-time events sharpen it; off-time events widen it. Fitted to 144 Bach performances (Large & Palmer 2002). Gap: an expected hit that never arrives doesn't lower it.
  - IDyOM (Pearce 2005/2006): a long-term model plus a **short-term model built online for each piece** (a cache model). The two are combined with entropy weights, so as the piece repeats the short-term model becomes more certain and takes over. Measured on melody: 2.479 bits per event combined vs 2.878 / 3.147 for either model alone. Not drums.
  - Self-similarity (Foote 1999/2001): repeated bars are diagonals of a similarity matrix; restricted to lags of 1…K bars, that is "how similar is this bar to the last K bars".
  - **No published onset, drum or beat detector lets "this pattern repeated N times recently" raise its prior at run time.** The nearest are training-time skip-bigrams (Ishizuka 2020) and offline structure-informed downbeats (Fuentes 2019). This would be new work, tuned against the owner's labels.
- **Guards against coupled systems reinforcing their own errors:**
  - Update a pattern from un-biased evidence. Our pattern is built from bass flux, not from the picks it biases, so it is not self-confirming today; the per-class folds proposed in `ADAPTIVE_DETECTION_RESEARCH_2026_11.md` §2 would make it so.
  - Cap confidence below certainty: Large & Jones b = 0.95, IDyOM's escape probability.
  - Keep a memoryless supervisor (Davies) and competing hypotheses (BeatRoot agents, particle "investigators").
  - Reset partially on novelty.
- **Budgets.** No peer-reviewed beat tracker reports Cortex-M or ESP32 figures. BTrack is about 33 KB as written (10–15 KB in float32 at our hop, derived). A comb-filter matrix is about 3.5 KB. An exact forward filter on a 55-state 1D space (Heydari et al.) needs under 4 KB.

## 3. What transfers here

Five couplings, ordered by how cheaply they can be tried and how little they risk the proven path:

1. **Measure the confidences we already have** (no firmware change).
   - Score `plp_conf`, `rhythm`, `plpMeanReliability_`, `beatStability_` and PLP peak amplitude against correctness: does phase lock (at kicks) and drum F rise with each? The study tooling (#208) and the owner's 11 reviews are enough.
   - Grosche's PLP-amplitude result says this can work. Our current mix (ACF height × loudness × loudness-fold agreement) may not.
   - This decides which signals deserve a vote before anything is coupled.
2. **An on-chip repetition tracker, reported only.**
   - Per bar slot of the existing 16-slot grid, leaky hit/miss counts: α ← λα + hit, β ← λβ + miss, updated once per cycle.
   - The effective count α + β is "how much evidence, recently". α / (α + β) is "how reliably this slot fires".
   - A bar-to-bar similarity (the current pattern against the last 1…K cycles, Foote's beat spectrum restricted to bar lags) gives "is this repeating".
   - Fed from **un-biased** evidence: bass-flux peaks per slot, as the pattern fold already is, not from the picks the bias shapes.
   - Confidence capped below 1, decayed with a half-life of a few bars (ln 0.5 / ln λ). On a drop in similarity, reset partially instead of trusting stored slots.
   - Cost about 256 B and a few operations per cycle. It replaces the slot cache's unused `totalBars`, and makes `plpMeanReliability_` a signal or retires it.
   - Report it in the stream. The owner's question "are kicks more repeatable than snares?" can be answered by running the same counts per class offline.
3. **A supervisor on the period decision** (Davies & Plumbley).
   - Keep today's ACF decision as the memoryless general estimator. Let the locked period change only when the general estimate leaves a band around it and stays consistent for N decisions.
   - Let tempo change only at cycle boundaries (Krebs 2015's one rule).
   - This targets blind-trust point 1. It changes the proven path, so it must be measured first, offline in the harness.
4. **Agreement as a failure flag.**
   - Compare the hypotheses we already compute separately: the three ACF sources' best periods and the kick-onset grid (inter-onset histogram, a proposed estimator). The PLP fold's period is not a separate vote: it inherits the ACF winner's (`plpBestPeriod_ = acfBestPeriod_`, `AT.cpp:1049,1214`), so counting it would count one decision twice.
   - Disagreement lowers a single exported rhythm confidence, the one the LEDs should use in place of today's ACF height × onset recency. Agreement only lets it rise slowly (Holzapfel's asymmetry).
   - Reported first.
5. **The pattern prior, then, bounded and confidence-scaled** (Degara, Krebs 2013).
   - The bias already raises δ off-pattern. Once 1–4 give it a measured confidence (repetition counts and agreement in place of `plpConfidence_`), scale it by that, keep it bounded, and let strong onsets override it.
   - Fix the slot cache's self-reinforcement: recall must not raise confidence from stored evidence alone.

The onset verifier (`ONSET_VERIFIER_DESIGN_2026_12.md`) joins the same scheme as one more reported signal. Its score at each onset, and its consistency across repeats, are measured beside the rest before it may influence anything.

## 4. Open questions

- **Which existing confidence, if any, predicts correctness?** (§3 item 1 answers it.)
- **Kicks vs snares:** with per-class repetition counts on the reviewed tracks, are kicks measurably more repeatable than snares (owner's hypothesis)? If so, the pattern prior and the verifier should weigh kicks more.
- **Section changes:** how fast should the counts and the lock forget after a breakdown, and is a drop in bar-to-bar similarity a reliable trigger on the reviewed tracks?
- **What `repS` should mean once the chip tracks repetition.** `repS` is offline, label-free, and rewards consistency, not correctness: a detector firing on every hat every bar scores near 1, so it is read with drum metrics. An on-chip repetition measure must not be tuned to raise `repS`, or the two would validate each other.

## 5. Not in scope

Kick vs snare classification (the task is drum hits); octave/metrical-level choice (patterns fold the same at any multiple); learned beat trackers (BeatNet-class networks don't fit the nRF52840).

## 6. References

Verified from the papers unless marked: [pre] author preprint or thesis; [abstract] abstract only.

**Joint models**
- Whiteley, Cemgil & Godsill, ISMIR 2006, pp. 29–34.
- Krebs, Böck & Widmer, ISMIR 2013, pp. 227–232.
- Krebs, Böck & Widmer, ISMIR 2015, pp. 72–78.
- Böck, Krebs & Widmer, ISMIR 2016, pp. 255–261.
- Krebs, Holzapfel, Cemgil & Widmer, IEEE/ACM TASLP 23(5), 2015 [pre].
- Heydari, Cwitkowitz & Duan, ISMIR 2021 (BeatNet).
- Heydari & Duan, ICASSP 2021.
- Heydari et al., arXiv:2111.00704.
- Klapuri, Eronen & Astola, IEEE TASLP 14(1), 2006 [pre].
- Meier, Chiu & Müller, TISMIR 7(1), 2024 [pre].

**Drums and beats**
- Goto, JNMR 30(2), 2001; Goto & Muraoka, ICMC 1995.
- Vogl et al., ISMIR 2017.
- Paulus & Klapuri, EURASIP JASMP 2009 and ICME 2003.
- Gillet & Richard, ISMIR 2007.
- Thompson, Mauch & Dixon, ISMIR 2014.
- Ueda et al., ICASSP 2019.
- Ishizuka et al., APSIPA 2020 and Signals 2021.
- Degara, Davies, Pena & Plumbley, IEEE JSTSP 5(6), 2011.
- Robertson & Plumbley, NIME 2007 and CMJ 37(2), 2013.
- Wu et al., IEEE/ACM TASLP 26(9), 2018.

**Reliability**
- Zapata, Davies & Gómez, IEEE/ACM TASLP 22(4), 2014.
- Zapata et al., ISMIR 2012.
- Holzapfel et al., IEEE TASLP 20(9), 2012.
- Degara et al., IEEE TASLP 20(1), 2012.
- Davies & Plumbley, IEEE TASLP 15(3), 2007.
- Dixon, JNMR 36(1), 2007.
- Grosche & Müller, IEEE TASLP 19(6), 2011 [pre, via Grosche's 2012 thesis].
- Böck, Krebs & Widmer, ISMIR 2014.

**Repetition and expectation**
- Foote, ACM MM 1999; Foote & Uchihashi, ICME 2001 [abstract].
- Large & Jones, Psychological Review 106(1), 1999.
- Large & Palmer, Cognitive Science 26, 2002.
- Pearce, PhD thesis 2005; Pearce & Wiggins, Music Perception 23(5), 2006; Pearce, Annals NYAS 1423, 2018.
- van der Weij, Pearce & Honing, Frontiers in Psychology 8, 2017.
- Fuentes et al., ICASSP 2019 [abstract].

**Real-time**
- Stark, Davies & Plumbley, DAFx 2009 (BTrack).
- Oliveira et al., ISMIR 2010 (IBT).
- Robertson, Stark & Plumbley, ICMC 2011.
- Brossier, Bello & Plumbley, ICMC 2004.
- Böck & Widmer, DAFx 2013.
- Böck, Krebs & Schedl, ISMIR 2012.
