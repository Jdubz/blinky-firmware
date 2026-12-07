# Choosing between kick-event streams without labels: research (2026-12-06)

This is research, not a plan, and it changes nothing on the chip. The owner asked on 2026-12-06: "research the issue. are there any published studies about this?" The offline study it recommended has run: section 7.

**The issue** (`COUPLED_RHYTHM_PLAN_2026_12.md` §4.25, and §9, "The kick evidence"):
- The un-biased kick-band events (§4.4) include bass-note onsets on many EDM tracks.
- The kick evidence P is each event's percussiveness: the lower median of the margins by which the 8 bands above 437 Hz rise over their own 9-frame median, with β = 6.02 dB. It ranks kick events above bass events on 13 of 14 tracks.
- Used as a hard filter, P raises precision on every track but amapiano. Recall falls from 0.86 to 0.61: 808s and soft-attack kicks are lost.
- Next-cycle kick prediction (T3, the cycle choice's chosen cycle, h = 1) gains where the events were mostly bass notes: trance-infected +0.38, techno-minimal-01 +0.23, trance-party +0.14. It loses where they were already clean: trap −0.19, techno-dub −0.17, techno-minimal-emotion −0.17. The mean is flat (+0.004).
- An oracle that picks the better stream per track gives 0.482 against 0.431 (perfect kicks: 0.548).

**The question:** how can the chip make that choice, or weight events by P, causally and without labels, given that choosing by each stream's own realised fold F is circular (§4.24, §9)?

**Constraints:** causal; R1 (reported only until the owner approves influence); R3 (un-biased events); R6 (the nRF52840's `rsBytes` is 3872 B of its 4 KB, so **224 B** are left there); tens of µs per frame; no NN training (owner, 2026-12-04).

**How sources were read:**
- **[V]** read in full or in the relevant section, this session or in an earlier research doc, which is then named. Numbers are as printed.
- **[A]** abstract or a secondary source only.
- **[U]** not re-read; cited from standard knowledge, so check before quoting.

**Not repeated here:** the literature in `COUPLED_RHYTHM_LITERATURE_2026_12.md` (agreement, reliability, Davies & Plumbley's supervisor, Gillet's periodic N-grams, Degara's onset decoding), `PATTERN_RECOGNITION_LITERATURE_2026_12.md` (pumping, structure), `ONSET_DETECTION_LITERATURE_2026_05_02.md` (the picker, SuperFlux, ADTOF) and `ADAPTIVE_DETECTION_RESEARCH_2026_11.md` (anchored adaptation, self-training's failure). Where those sources bear on this question, this note cites them and adds only what is new.

---

## 0. The answer in brief

- **No published study addresses this question directly.** I found no music-information-retrieval (MIR) paper that chooses, label-free and causally, between two onset streams or two detector operating points per track. Nor did I find a causal kick detector evaluated on polyphonic EDM, or any study of the 808 against bass notes. The closest published material is in three places:
  1. machine learning on label-free accuracy estimation and co-training;
  2. multi-agent beat trackers, which score competing hypotheses against one shared input;
  3. drum transcription, which names kick/bass confusion as a known error but doesn't solve it.
- **The literature says why the realised-F choice fails, and what any fix needs.**
  - Prequential comparison (Dawid 1984) is defined only for forecasters of the same outcome sequence. Two streams that each score their own events are forecasting different sequences.
  - P alone can't tell "mostly 808 kicks that P rejects" from "mostly bass notes that P rejects". Blum & Mitchell (1998) state this ambiguity for any single noisy label, and the plan's own table shows it: trap and trance-infected confirm about the same share of their events (0.38 and 0.42) and need opposite choices.
  - So a label-free choice needs **a second view of "kick" that is roughly independent of P given the true class**. Committee methods need three such views (Dawid & Skene 1979; Parisi et al. 2014; Jaffe et al. 2015).
- **The chip already has a cheap second view: where in the cycle an event falls.** Kicks fall in the section's kick slots and bass-only notes fall elsewhere, and P is a statement about sound, not position. The literature gives two ways to use it:
  1. **Choose the stream by balanced agreement with P on a common target** (Blum & Mitchell's noisy-label selection lemma, scored prequentially). Both streams predict the same coming events, and each is scored by how much more of the confirmed events than of the unconfirmed ones it predicted (TPR − FPR, not F).
  2. **Weight each event by how often its slot's events are confirmed** (rhythm-informed smoothing of P: each slot's confirmation rate pools P's flags over its events). The weights go into one memory as fractional counts. (Corrected 2026-12-07: this was described as co-training and the E-step of EM; §3.2 says why neither holds.)
- **Weighting by P alone is not enough.** Soft evidence is the norm in beat tracking (BeatRoot, IBT, PLP), and the literature supports it over gating when the score is calibrated. But a fixed weight w(P) can't know that a low-P event is an 808 on trap and a bass note on trance-infected. It would land between the two streams.
- **Recommendation:** measure candidates 1 and 2 offline, in one extension of the existing `kick_evidence` what-if (no firmware), with the plan's bar.
  - Candidate 2 fits the nRF52840's 224 B. Candidate 1 needs a second S3 memory (about 0.55 KB), so it fits the ESP32-S3 only unless the nRF is trimmed.
  - If neither captures a real share of the oracle's +0.051 without a track falling more than 0.02, the honest reading is that no published or principled label-free method makes this choice on this chip. Then return to item 5 (the hi-hat grid), as the owner ordered before.
  - The main risk is exactly the assumption the theory needs: P's errors must not repeat at the same slot. A hat on a bass note at a fixed slot breaks it.

---

## 1. What the chip would need to know

The numbers in this section use the labels. They only describe the target a label-free method must reach; none of them is a rule. All come from §9's kick-evidence table, and the thresholds in rows 4–6 were scanned on the same 15 tracks, so they are in-sample upper bounds.

| Choice rule (chosen cycle, h = 1, 15 reviews) | Mean T3 |
|---|---|
| all events (stream 1) | 0.431 |
| confirmed events (stream 2) | 0.436 |
| per-track oracle | 0.482 |
| confirmed where the events' event-level F (with labels) is higher | 0.472 |
| confirmed where the kick share among all events is under 0.4 to 0.5 | 0.461 |
| confirmed where the confirmed share (`kcf`, label-free) is under a threshold, scanned 0.40–0.55 | 0.418–0.455 |

**What the table says:**
- **The latent quantity that matters is the kick share among the events** π (stream 1's precision), together with P's per-track sensitivity. If the chip knew both, a choice by event-level F would capture 80% of the oracle's gain.
- **The label-free proxy the chip already reports (`kcf`) does not identify π.**
  - trap confirms 38% of its events with π = 0.81, because P rejects 56% of its kicks.
  - trance-infected confirms 42% with π = 0.32, because P rejects 76% of its bass notes.
  - techno-minimal-01 (π = 0.27, gains +0.23) and techno-dub (π = 0.86, loses −0.17) confirm almost the same share, 0.51 and 0.49.
  - The confirmed share mixes the prior and P's per-track accuracy, and one number can't separate two.
- **P's own per-track quality varies too much to be assumed.** Its Youden J at β (kicks confirmed − bass confirmed) runs from −0.06 (amapiano) to +0.54 (trance-infected). Kick confirmation alone runs from 0.43 (dubstep) to 1.00 (reggaeton).

---

## 2. What the literature shows

### 2.1 Why choosing by each stream's own F is circular, stated formally

- **Dawid (1984), the prequential principle** [U; the plan's §4.24 already cites it]: a forecasting system is judged only by the forecasts it issued and the outcomes that followed.
  - The principle compares forecasters **of one outcome sequence**. The cycle choice satisfies it: every cycle candidate predicts the same kick events.
  - Comparing the two streams by their own F does not satisfy it. The all-events predictor is scored on all events, the confirmed predictor on the confirmed ones. Those are two different sequences, so the scores answer two different questions, and neither is "which predicts the kicks".
- **Minimum description length (MDL)** has the same precondition (Grünwald 2007, *The Minimum Description Length Principle* [U]): code lengths are compared for one data set.
  - "The more compressible (more repetitive) stream is the kick stream" is not an MDL argument. A rolling bass line repeats as well as a kick does, and the confirmed stream is shorter by construction.
- **Blum & Mitchell (COLT 1998, §5)** [V]: when hypotheses are selected against noisy labels, minimising plain empirical error "is not guaranteed to succeed". Their example: with one-sided noise of 2/3, the all-negative hypothesis has half the empirical error of the true concept.
  - F against a stream's own events is that kind of score: the stream's noise defines the target.
  - Their fix is the balanced error (section 2.4).
- **A published example of the same bias between hypotheses:** IBT (Oliveira et al., ISMIR 2010) [V] multiplies each agent's score by P_i/P_max, "to deflate faster tempi hypotheses, which would otherwise tend to get higher scores due to a higher number of beat predictions". Hypotheses with different event densities need a correction before their scores can be compared.

### 2.2 Multi-agent trackers choose by a score on one shared input

- **BeatRoot** (Dixon, JNMR 2001; JNMR 2007 [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`]; agent scoring from Dixon & Cambouropoulos, ECAI 2000, and the BeatRoot code's description [A]):
  - an agent's score rewards regular spacing, fewer gaps and **the salience of the onsets it accepts**, each weighted by how close it falls to the prediction;
  - every agent reads the same onset list.
- **IBT** (Oliveira, Gouyon, Martins & Reis, ISMIR 2010, 291–296) [V]:
  - Each prediction is scored against the local maximum of the spectral flux SF(m) in a ±46.4 ms inner window: s = (1 − |error|/T_out)·(P_i/P_max)·SF(m). Outer-window matches score negatively.
  - Up to 30 agents. An agent is killed when its score trails the best by more than 80%, or after 8 consecutive misses.
  - The causal version runs at about 11% of real time on a desktop.
  - So the flux magnitude is the soft evidence, every agent is scored on one flux curve, and the referee picks the best cumulative score.
- **Goto's BTS** (Goto & Muraoka, ICMC 1995; IJCAI-95 CASA workshop; ICMAS 1996; Goto, JNMR 2001) [A; the AIST copies would not load this session and the 1996 PDF is a scan]:
  - Fourteen onset-time finders, each with "different sets of frequency-analysis parameters", each send their onsets to one agent pair.
  - Agents "adjust frequency-analysis parameters dynamically" through interaction between the finders and the agents, and the system outputs the most reliable hypothesis.
  - This is the one published tracker whose agents read **different onset streams**. How it makes their reliabilities comparable I could not verify, so it is not used as evidence here.
- **Zapata, Davies & Gómez (TASLP 2014); Holzapfel et al. (TASLP 2012)** [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`]:
  - A committee picks the member that agrees most with the others (MaxMA).
  - Low agreement reliably predicts failure; high agreement is weaker evidence of success.
  - With two members, "the most agreeing member" is undefined: two streams that disagree can't say which of them is right.

**What transfers:** score every hypothesis on one shared outcome, weight evidence by its strength, and correct biases between hypotheses that differ in event density. None of these systems chooses between detector operating points.

### 2.3 Label-free accuracy estimation: what is identifiable, and from what

- **Dawid & Skene (JRSS C 28(1):20–28, 1979)** [A, via Parisi]: EM estimates each annotator's error rates and the true labels jointly from several noisy annotators, with no ground truth.
- **Parisi, Strino, Nadler & Kluger (PNAS 111(4):1253–1258, 2014)** [V]:
  - Assume the classifiers' errors are conditionally independent given the class. Then the off-diagonal entries of the classifiers' covariance matrix form a rank-one matrix, and its leading eigenvector is proportional to each classifier's balanced accuracy.
  - So the classifiers can be ranked and combined (the spectral meta-learner) without labels.
  - The authors call this "the first computationally efficient and asymptotically consistent solution" to Dawid & Skene's problem.
- **Jaffe, Nadler & Kluger (AISTATS 2015; arXiv:1407.7644)** [V]:
  - Under the same independence assumption, the first three moments (means, covariance, the 3-way tensor) "are sufficient to determine both the class imbalance and the sensitivities and specificities of all m classifiers".
  - It needs "at least three classifiers [with] different balanced accuracies, which are all different from 1/2". Errors shrink as O(1/√n).
- **Platanios, Blum & Mitchell (UAI 2014)** [A]: accuracies are estimated from the agreement rates of classifiers with independent errors, "within a few percent of the true accuracy" on two real data sets. Relaxed assumptions cover some dependence.
- **Saerens, Latinne & Decaestecker (Neural Computation 14(1):21–41, 2002)** [A]: EM re-estimates the class priors of a new data set from a fixed classifier's posteriors and re-adjusts them. The adjusted classifier "always performs better" in accuracy when the priors differ.
  - This is the textbook per-track prior adaptation, and it assumes the class-conditional score distributions are the same in the new data (label shift; Lipton, Wang & Smola, ICML 2018 [U]).
  - Here that assumption fails by construction: f(P | kick) on trap (808s, 44% confirmed) is not f(P | kick) on trance-infected (78%).
- **Elkan & Noto (KDD 2008)** [A]: positive-unlabelled learning. If the labelled positives are a random sample of all positives ("selected completely at random"), the scores differ from true posteriors by one constant, the label frequency.
  - The confirmed events are not such a sample: P drops the 808s systematically, not at random.
- **Partial monitoring** (Bartók, Foster, Pál, Rakhlin & Szepesvári, Math. of Operations Research, 2014) [A]: finite sequential games fall into four classes, trivial, easy (regret Θ(√n)), hard (Θ(n^{2/3})) and hopeless (Ω(n)).
  - The general lesson: if the feedback can't distinguish the outcomes under which one choice is better from those under which the other is, no strategy beats a fixed choice.
  - With P as the only feedback, "808 track" and "bass track" are such a pair (section 1).
  - Applying the classification formally to this setting is my reading, not theirs.

**What transfers:** with one noisy view (P), the prior is not identifiable. With two views, selection is possible under conditional independence (section 2.4). With three, the prior and every view's accuracy are identifiable from cheap moment statistics. Every one of these results rests on conditional independence of the views' errors given the class.

### 2.4 Co-training: two views, and selecting against the other view's labels

- **Blum & Mitchell, "Combining Labeled and Unlabeled Data with Co-Training" (COLT 1998, 92–100)** [V]:
  - **The idea:** each example has two views, each sufficient to classify it, conditionally independent given the class. Each view's classifier labels examples for the other.
  - **Their result on web pages:** 12 labelled pages and about 1000 unlabelled; error rates in percent (Table 2):

    | | page-based | hyperlink-based | combined |
    |---|---|---|---|
    | supervised (12 labelled) | 12.9 | 12.4 | 11.1 |
    | co-training | 6.2 | 11.6 | 5.0 |

  - **The selection lemma (§5), which is what candidate 1 uses:** suppose labels carry (α, β) noise with α + β < 1, independent of the example given the class. Then the balanced error E(h) = Pr[h = 1 | ℓ = 0] + Pr[h = 0 | ℓ = 1], measured against the noisy labels ℓ, "is linearly related to … the true error". Selecting the hypothesis that minimises it selects the truly best hypothesis, with a sample size polynomial in 1/(1 − α − β).
  - **The ambiguity remark (§5), which is section 1's problem:** "it is impossible to distinguish the case that f(x) is always positive and α = 0.7 from the case that f(x) is always negative and α = 0.3".
- **The musical analogues of a second view are pattern priors** [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`]:
  - **Gillet & Richard (ISMIR 2007):** a model learned from the system's own first pass gains 1–2 F, and "a prior can only fix marginal peaks".
  - **Degara et al. (JSTSP 2011):** onset F 83.5 against 76.5, from a rhythmic prior over onset candidates.
  - **Paulus & Klapuri (EURASIP 2009):** acoustic and musicological models combined in one HMM.
  - All of them use position to rescore detection, not to choose a detector. All gain a few points, mostly on marginal cases.
- **The failure mode** [V in `ADAPTIVE_DETECTION_RESEARCH_2026_11.md`]:
  - self-training fits its own mistakes unless trusted anchors hold it (Arazo et al. 2019);
  - fully adaptive templates were worse than fixed ones (Dittmar & Gärtner, DAFx 2014).
  - Co-training's guard is the independence of the views. Here the anchor is the published, unfitted β.

### 2.5 Soft evidence or gating in beat and meter tracking

- **Weighting by evidence strength is the norm, gating the exception.**
  - BeatRoot sums the salience of accepted onsets and IBT weights by SF(m) (section 2.2).
  - PLP (Grosche & Müller 2011), Ellis's dynamic programming (2007) and the bar-pointer HMMs (Krebs et al. 2013; Böck et al. 2016) use the onset or activation curve directly as an observation likelihood [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`].
  - Degara's reliability is reported and never fed back.
- **The statistical form, for a memory of counts:** with a calibrated posterior w = Pr(kick | evidence), adding w to the hit count and 1 − w to the miss count gives the expected sufficient statistics. That is EM's E-step (Dempster, Laird & Rubin 1977 [U]), and it beats thresholding when w is calibrated.
- **What this does not solve here:** calibration needs the per-track prior, Saerens's problem (section 2.3).
  - A fixed w(P) is calibrated on average over the reviews, not per track.
  - On trap it down-weights the 808s just as on trance-infected it down-weights the bass. It interpolates between streams 1 and 2; it doesn't choose.
  - This is my derivation, not a published result. It is cheap to confirm offline as a control (section 3).

### 2.6 Adaptive thresholds in onset detection

- **Bello et al., "A Tutorial on Onset Detection in Music Signals" (IEEE TSAP 13(5), 2005)** [U here; read for the earlier docs]: an adaptive threshold δ + λ·median of the detection function over a window, which tracks the function's local level.
- **Böck, Krebs & Schedl (ISMIR 2012)** [V in `ONSET_DETECTION_LITERATURE_2026_05_02.md`]: the online picker the chip runs (a moving mean plus δ). Whole-signal normalisation can't be done online.
- Both adapt a threshold **to the level** of one detection function. Neither adapts to **the class mix** of what fires it.
- Our own measurement agrees: a label-free running-median strength threshold gained nothing on drum F (0.664 against 0.667), while a per-track threshold chosen with labels would have gained 0.075. The right threshold ran from 0.30 to 0.85 (`ONSET_VERIFIER_DESIGN_2026_12.md` §1).
- No source found adapts an onset detector's precision-recall operating point per track without labels (section 2.9).

### 2.7 Kick against bass in drum transcription, and the 808

- **Wu et al., "A Review of Automatic Drum Transcription" (TASLP 26(9), 2018)** [V in the plan, §4.25]: "the KD may overlap with bass guitar". A kick's activation "may also contain the interference from a bass guitar". A 55 Hz kick decays over several hundred milliseconds.
- **Weyers, Uhle, Müller & Lang, "Understanding Performance Limitations in Automatic Drum Transcription" (ISMIR 2025)** [V]:
  - **Melodic instruments are the main limit.** On STAR Drums the same models score 0.78 global F with melodic instruments present and 0.91 on the drum stems alone (CRNN, trained on 20 kits). The authors name "interference from melodic instruments and singing" as "the primary limiting factor".
  - **Bass notes read as kicks:** "accentuated bass guitar notes are sometimes labeled as bass drum hits", and weak kicks are missed.
  - This is the same pair of errors as ours, in state-of-the-art offline networks.
- **What has worked is removing the harmonic part first:**
  - Yoshii, Goto & Okuno (TASLP 2007) suppress harmonic structure before template matching;
  - Gillet & Richard (TASLP 2008) project out the band-wise harmonic part;
  - median-filter harmonic/percussive separation (FitzGerald, DAFx 2010; Driedger et al., ISMIR 2014) is the cheap form, and P is its per-event, per-band version.
  - All are [V] in §4.25.
- **The 808: Deruty, "Harmonic and transposition constraints arising from the use of the Roland TR-808 bass drum" (arXiv:2502.07524, 2025; the page lists Proc. ISMIR 2024)** [V]:
  - **Pitch:** the median fundamental is about 49.5 Hz (G1), and "the median range for the initial frequency sweep is close to one half-tone".
  - **Sound:** after the attack, "long" 808 samples are "based on a single low-frequency sine wave". Harmonics fade out, and Werner et al. describe a "multi-second-long decaying pseudo-sinusoid".
  - **Role:** "an 808 kick, particularly when it has a long decay, effectively functions as a bass instrument", and producers tune it to the key.
  - On the chip's 62.5 Hz band spacing a half-tone sweep at 50 Hz (about 3 Hz) is invisible. **An 808 without a layered click is, to any 11-band spectral cue, a bass note.** Only its position (and a sidechain, if the track has one) can say otherwise.
  - Deruty notes one track whose 808 is layered with "a noisier kick drum". Layered 808s keep an attack above 437 Hz, which is consistent with P confirming 44% of trap's kicks.
- **A causal kick detector evaluated on polyphonic EDM: none found** (also `ONSET_DETECTION_LITERATURE_2026_05_02.md`; `SNARE_DETECTION_RESEARCH_2026_12.md` §1.5). The real-time drum transcribers found work on drum-only input (Dittmar & Gärtner 2014; Miron et al. 2013 [U]).

### 2.8 Sidechain pumping

- **Published:** only qualitative descriptions (Brøvig-Hanssen, Sandvik & Aareskjold-Drecker, Music Theory Online 26(2), 2020 [V in `PATTERN_RECOGNITION_LITERATURE_2026_12.md`]). No detector, and no ms, dB or time constants. A search this session found nothing newer.
- **Our own measurement** (M3, §9):
  - the pad-band dip separates kick events from bass events on 11 of 14 tracks, pooled AUROC 0.637;
  - on the three moving-bass tracks: reggaeton 0.59, amapiano 0.44, dnb-liquid 0.43.
- **As a view, that is weak.** For two equal-variance classes, AUROC 0.64 means d′ ≈ 0.51 and a best Youden J ≈ 0.20 (derived).
  - Estimates built on a view scale in variance as about 1/J², so a dip-based view needs about 25 times the events a perfect view would (derived).
  - A section has a few hundred events, so the dip can be a third view in a latent-class model (candidate 3). It can't be a stand-alone judge.

### 2.9 What I could not find

- A label-free, causal choice between onset streams or detector thresholds, in MIR or audio event detection.
- An unsupervised per-track precision-recall adaptation of an onset or drum detector. A search found only generic anomaly-detection thresholding (Otsu, k-sigma), which presumes the score separates the classes on every track, the assumption section 1 rules out.
- Any study separating 808 kicks from bass notes.
- Goto's 2001 paper's own text on how agents fed by different finders are compared.

---

## 3. Candidates, ranked by evidence and fit

All three are offline first: new streams or a choice rule in the existing `kick_evidence` what-if (`cycle_choice_xref.Replay`, `pattern_sequence_xref.Replay`, driven at the chip's own cycles and lock). They need no firmware change. Every test layer that applies comes before the measurement (R9). The bar is the plan's: **against stream 1, chosen cycle, h = 1, mean T3 up and no track down by more than 0.02**. Each result also reports the share of the oracle's gain captured, (T3 − 0.431)/(0.482 − 0.431), and the same at 1× (oracle 0.492 against 0.440).

### 3.1 Candidate 1: choose the stream by balanced agreement with P, scored prequentially on one target

**What:**
- The what-if already runs both streams' predictors (S3's 1×, the cycle choice, the table) at the chip's cycles.
- At each scored cycle, before anything learns it, each stream's prediction of that cycle is matched against **the same events, all of them, each carrying its P flag**:
  - TPR_s: the share of confirmed events that stream s predicted (within ±1 bin, the cycle choice's one-to-one matching);
  - FPR_s: the share of unconfirmed events it predicted;
  - J_s = TPR_s − FPR_s, from leaky sums with τ = 16 s, as the cycle choice uses.
- **The choice:** the incumbent is stream 1 (today's evidence). Stream 2 takes over after leading by more than 0.05 for 4.5 s, the cycle choice's hysteresis. Stream 1 wins it back the same way. At a section restart (S3's resets) the choice returns to stream 1.
- **Abstain:** while either class has no event in the window, J is undefined and the choice holds.

**Why it is not the circular rule:**
- Both streams forecast one outcome sequence (the events and their flags), so Dawid's precondition holds.
- The score is the balanced error that Blum & Mitchell's lemma ranks correctly, not F.
- A stream is credited for predicting confirmed events and charged for predicting unconfirmed ones. Predicting more events overall doesn't help, which removes the density bias IBT had to correct.

**How it should behave (reasoning from §9's table, not measured):**
- **trance-infected and trance-party:** stream 1 predicts the bass slots as well as the kick slots, so J₁ ≈ 0. Stream 2 predicts the kick slots, with FPR near the share of unconfirmed kicks, so J₂ ≈ 0.45. It switches to stream 2, which is right.
- **trap:** stream 2 predicts almost nothing (its 1× T3 was 0.000), so J₂ ≈ 0. Stream 1 predicts the kick slots, which hold nearly every confirmed event, so J₁ ≈ 0.2. It stays on stream 1, which is right.
- **techno-dub, techno-machine, techno-minimal-emotion:** P keeps half or more of the events in every predicted slot, so the two predictions nearly coincide, J₁ ≈ J₂, and the incumbent stays. That is right.
- **amapiano:** P is uninformative (AUROC 0.47), J ≈ 0 for both, and it stays. That is right.

**What is established, and what is speculative:**
- **Established:** the selection lemma and the prequential principle.
- **Speculative, and the main risk:** the lemma needs P's errors to be independent of the hypothesis given the class.
  - That holds for stream 1's predictor, which never sees P.
  - For stream 2's, it holds only if P's errors don't repeat at the same slot. A hat or clap on a bass note at a fixed slot (§4.25's known limits: "What the harness tests found", item 1) gets confirmed every bar. Stream 2 then learns that slot, and future confirmations there credit it. The bias always favours stream 2. The margin, and the L5 check below, must show it is small.

**Cost:**
- Offline: nothing new on the chip.
- On a chip, later: a second S3 fed by the confirmed events (about 0.55 KB, Q8 counts as S3's), 8 leaky sums and the choice, so about 0.6 KB at 1×. Running the choice for the cycle choice's chosen cycle as well needs a second cycle choice too (another ~0.93 KB).
- That fits the ESP32-S3. On the nRF52840 it exceeds the 224 B left: the owner's trim rule, or R6, would decide.
- CPU: one matching per scored cycle per stream, tens of µs per cycle, under 2 µs per frame on average.

**Test plan:**
- **L1, the reference** (`tests/tracker/stream_choice_ref.py`, written from this section; `test_stream_choice.py`). Known answers on synthetic event, flag and prediction sequences:
  - **bass slots unconfirmed, kick slots confirmed,** stream 1 predicting both: J₁ = 0 and J₂ = 1, and stream 2 is chosen at the cycle derived from the leaky sums, the margin and 4.5 s;
  - **808 case** (kicks unconfirmed, no bass): stream 2's predictor never forms a peak, J₂ = 0, and the choice stays stream 1;
  - **uninformative P** (flags at random, 50%): no switch within a bound derived from the sums' spread;
  - **the bias case** (a confirmed bass note at one fixed slot): the test asserts the derived J₂ − J₁. It documents the limit, it doesn't hide it;
  - **edges:** the margin of exactly 0.05 never switches; a tie keeps the incumbent; no confirmed (or no unconfirmed) events gives no decision;
  - **causality:** changing the events or flags from cycle k on changes nothing before cycle k;
  - **sections:** S3's reset and novelty restart the choice at stream 1.
- **Mutation (§3.3), kept as must-fail cases:**
  - scoring each stream by F against its own events (the circular rule) fails the 808 case;
  - plain accuracy against the flags instead of the balanced J fails a constructed class-imbalance case (Blum & Mitchell's footnote);
  - scoring after learning fails causality;
  - no hysteresis fails a fill case (one bar of hat-on-bass in eight).
- **L0, the study** (`test_kick_evidence_study.py`, extended): the choice driven by the truth (K as confirmed, B as unconfirmed) picks the better stream on synthetic runs, and a look-ahead mutant fails.
- **L2, the harness on synthetic audio** (the what-if replaying the harness trace):
  - **A12h and A12p** (percussive kicks over a moving bass): stream 2 is chosen;
  - **A14, new:** an 808-style kick, a sine at 49.5 Hz with a one-half-tone initial sweep, no click and a long decay (the constants from Deruty 2025, not from the reviews), over a sparse bass line. P rejects the kicks, and the choice stays stream 1;
  - **A15, new:** A14 for 40 s, then A12h. The choice moves to stream 2 within the derived bound after the change;
  - **A1:** no switch;
  - generator tests as §3.2 (byte-identical by seed, truth files, and A12h unchanged).
- **L5, on the 15 reviews** (`tracker-study.yml`, study `kick_evidence`, test gate on):
  - T3 at h = 1, 2 and 4 for the chosen stream, for the 1× and the chosen cycle, against streams 1 and 2 and the oracle;
  - the share of cycles on stream 2 per track;
  - **the bias check:** per track, J₁ and J₂ against the P flags beside the same against the human K/B classes. The rule is trustworthy only where the two give the same order on most tracks.
  - The plan's bar, plus the share of the oracle's gain captured.
- **L3, L4, L6** only if the owner later puts it on a chip: as §4.24 (parity with the reference, existing outputs byte-identical with it off, `rsBytes`, `rsUs` and `frames_late` 0 on both chips).

### 3.2 Candidate 2: slot-confirmed evidence, as fractional counts in one memory

**What:**
- **Counts:** per S3 bin, one more Q8 count, c_b: the confirmed events landing in bin b, with S3's ±1-bin snap. Beside it sits the hit count S3 already keeps per bin.
  - Under S3's section rules (reset, novelty ×0.25, 2–30 s freeze, remap, the 200 ceiling).
  - Read **before** the current event is counted, so an event never votes for itself.
- **Each event's weight:** w = min(1, ρ_b / ρ*), where:
  - ρ_b = (c_b + ½)/(n_b + 1) is its bin's confirmation rate (n_b counts all events in the bin);
  - ρ* is the section's high reference: the confirmation rate of the bins that hold the most events, so not a single lucky bin.
- **Learning:** S3 (and the cycle choice) add α += w and β += 1 − w for that bin and cycle, the expected counts.
- **The effect:** an unconfirmed event in a slot where this section's events are usually confirmed counts nearly in full (a soft-attack kick, or an 808 among layered kicks). An event in a slot that is rarely confirmed counts little (a bass note).
- **A gated variant** (w ∈ {0, 1} at ρ_b ≥ ½ρ*) is measured beside it. The rule and its constants are set on synthetic scenarios, never on the reviews.

**Why:**
- It is rhythm-informed smoothing of P: each slot's Jeffreys-smoothed confirmation rate replaces a single event's flag by its slot's, as rhythmic rescoring does (Gillet & Richard 2007; Degara et al. 2011).
- **Corrected 2026-12-07:** it was described here as co-training with position as the second view, and its updates as EM's expected counts. Neither holds. Co-training needs two views each sufficient alone and conditionally independent given the class; a slot's rate is made of P's own flags, so the slot view isn't independent of P. The gated weights are a hard classification, not expected counts, and ρ_b/ρ* isn't a posterior (it would be one only with a calibrated likelihood per class, which section 2.5 says the chip lacks).
- It decides per slot, not per track, so it could beat the per-track oracle where a track mixes good and bad slots.
- It is one-way: P and position set the weights, the weights shape S3's counts, and nothing S3 outputs reaches c_b or n_b (R3 holds; the events stay un-biased).

**What is established, and what is speculative:**
- **Established:** rhythmic rescoring helps marginal detections (Gillet & Richard; Degara et al.). Co-training's conditions don't hold here (above).
- **Speculative:**
  - **Whether 808s share slots with confirmed kicks on trap.** If trap's 808s sit in slots where no kick is ever confirmed, their weight falls as a bass note's would, and trap loses as with stream 2. The L5 diagnostic below measures exactly this.
  - **On techno-dub,** kick slots confirm 51% and its few bass notes 36%. The weights barely separate them, so the result should stay near stream 1. That is acceptable there.
  - **The persistent hat-on-bass slot** is the same risk as candidate 1's.

**Cost:**
- One Q8 count per S3 bin (88 × 2 B = 176 B) plus a few totals: about 190 B. That fits the nRF52840's 224 B, only just.
- CPU: one increment per event and one division per learned bin, a few µs per cycle.

**Test plan:**
- **L1, the reference** (S3's reference, `repetition`, with fractional counts and the new count; `test_slot_confirmation.py`):
  - **with every w = 1, it reproduces S3 exactly,** count for count (the link to stream 1);
  - a bin whose events are all confirmed gives w = 1, and a bin never confirmed while others are gives w = (½)/(n_b + 1)/ρ*, derived;
  - the snap and the section rules as S3's tests (reset, freeze, remap, the ceiling over 10,000 cycles);
  - **causality:** the event's own flag doesn't affect its weight;
  - **the mixed slot:** a slot holding confirmed and unconfirmed kicks keeps both, while a bass slot in the same section is down-weighted.
- **Mutation:**
  - one rate per track instead of per bin (the `kcf` proxy) fails the mixed-slot case;
  - counting the event before reading its weight fails causality;
  - events from the picked onsets fail §4.4's R3 test;
  - weights written into S3's counts as hits only (α += w with β unchanged) fail the expected-count case.
- **L0:** the study's stream 4 with every weight 1 reproduces stream 1's T3 window by window.
- **L2:**
  - A12h and A12p: bass-note bins weighted under 0.3, kick bins 1;
  - A14: the 808 kicks keep weight 1 if any of them is confirmed, which A14 is built to test both ways (with and without a layered click on one kick in four);
  - A1: every weight 1.
- **L5:**
  - **stream 4 (weighted) and stream 4g (gated)** beside streams 1–3: T3 at h = 1, 2 and 4 for the 1×, the chosen cycle and the table, with the bar and the share of the oracle's gain;
  - **the diagnostic:** per track, the mean weight of K events against B events (the co-location question), above all on trap, dubstep and techno-dub.
- **L3, L4, L6** only if the owner later puts it on a chip, as §4.25. With the counts integer on both sides, L3 is exact.

### 3.3 Candidate 3: a three-view latent-class estimate (Dawid & Skene; Jaffe et al.)

**What:**
- **Votes:** per event, three binary votes:
  - P ≥ β;
  - the pad-band dip (§4.15's function) above a fixed level;
  - the event's slot confirmed more than the section's median slot (candidate 2's ρ_b).
- **Statistics:** per section, leaky counts of the 8 vote patterns.
- **The estimate:** from the counts' means, covariances and 3-way moment, Jaffe et al.'s closed form gives the kick share π and each vote's sensitivity and specificity. A few EM iterations over the 8 cells would serve as well.
- **The choice:** stream 2 when its estimated event-level F exceeds stream 1's (section 1: with true values this rule gets 0.472 of the oracle's 0.482). Or weight each event by its pattern's posterior.

**Why:** it is the only route in the literature that estimates the per-track prior without labels, and that prior is exactly what section 1 says the choice needs.

**What is established, and what is speculative:**
- **Established:** identifiability with three conditionally independent views better than chance.
- **Speculative:**
  - the dip is a weak view (J ≈ 0.2, section 2.8) and is below chance on two of the three moving-bass tracks;
  - P and the slot vote share the hat-on-bass failure, so their errors are correlated;
  - the estimate's spread on a few hundred events per section is unknown.
- **It depends on §4.19's pumping score,** which M3 met the rule for and which the owner may hold.

**Cost:** 8 leaky counts and a closed form per cycle, under 0.1 KB, plus the pumping score (about 0.1 KB, §4.19) and candidate 2's counts (190 B). That is over the nRF52840's headroom together; the ESP32-S3 can hold it.

**Test plan:**
- **L1** (`latent_class_ref.py`):
  - three synthetic views with known π, sensitivities and specificities: the estimates within the O(1/√n) bound the test derives;
  - two views identical (dependence): the documented bias;
  - one view at chance: identifiability lost and reported, never a confident answer.
- **Mutation:** two views only (a must-fail identifiability case); an inverted view not detected.
- **L5:** per track, π̂ against the true kick share and P's estimated sensitivity against the true one (|error| under 0.1 on most tracks is the precondition); then T3 for the choice it makes, with the plan's bar.
- It runs only after candidate 2's counts and the dip exist in the study, so it is third by construction.

### 3.4 Control, not a candidate: a fixed soft weight from P

- **Stream 5:** w = clip((P − β)/β + ½, 0, 1), unfitted, so an event at β weighs ½.
- It is cheap to add to the same run. It shows how much of any gain is per-track adaptation and how much is softening alone.
- **Expected:** between streams 1 and 2 on the mean, with no per-track choice (section 2.5).
- A logistic calibration of P fitted leave-one-track-out on the reviews would be "fitted weights", which §4.25 excluded. It is an owner question (section 6).

---

## 4. What the literature says not to do

- **Choose a stream by its own realised F, fold peakiness or compressibility.** Each stream is scored on a different outcome sequence (Dawid; MDL). §9 found the failure on the reviews.
- **Set a per-track threshold on P from its distribution** (Otsu, a two-Gaussian split, Saerens's EM).
  - None of these can tell 808 kicks from bass notes when both are low-P (Blum & Mitchell's ambiguity).
  - Saerens's method assumes f(P | class) is the same across tracks, which the reviews contradict.
- **Use the confirmed share, or agreement between the two streams, as the switch.**
  - `kcf` doesn't identify the kick share (section 1).
  - Two-member agreement can flag that something is wrong, but not which stream is right (Holzapfel et al.).
- **Fit a switch threshold on the 15 reviews** (`kcf`, or events per second).
  - On these tracks events per second do separate the two big gainers (techno-minimal-01 and trance-infected fire about 6 kick events a second, trap about 1.4). That is a one-feature threshold with 15 points and no literature behind it.
  - "Thresholds chosen with all tracks visible" is the verifier's known overfitting risk (`ONSET_VERIFIER_DESIGN_2026_12.md` §3).
- **Self-train the confirmation itself** (raising or lowering β per track from the chip's own predictions). Arazo et al.'s confirmation bias applies. β stays at Driedger et al.'s published value: β = 2 on magnitudes, 6.02 dB. (FMP's `hrps` defaults to β = 2 on squared magnitudes, 3.01 dB; the plan cited it for 6.02 dB until 2026-12-07.)
- **Expect pumping to rescue the moving-bass tracks.** The dip reads below chance on amapiano and dnb-liquid (M3).

---

## 5. Recommendation

1. **The direct answer to "are there published studies":**
   - Not on this problem.
   - Published, and applicable: why the current choice is circular (Dawid; Blum & Mitchell's footnote); that P alone can't decide (Blum & Mitchell's ambiguity; label shift); and what can decide: a second view, scored by balanced error on one target (Blum & Mitchell §5), or three views for the prior (Dawid & Skene; Parisi et al.; Jaffe et al.).
   - The drum-transcription literature confirms the confusion (Wu et al. 2018; Weyers et al. 2025) and offers no real-time fix. The 808 literature (Deruty 2025) says an 808 without a click is spectrally a bass note at this resolution.
2. **Measure candidates 1 and 2, with the control, offline in one PR** that extends the `kick_evidence` study:
   - streams 4, 4g and 5, and candidate 1's choice;
   - the new scenarios A14 and A15;
   - every L0–L2 test first;
   - no firmware.
   - Both candidates read data the what-if already has (the events, their flags, the chip's cycles), so one tracker-study run decides both.
3. **Adopt as a chip feature (reported only, R1) only one that clears the plan's bar.**
   - On the nRF52840 only candidate 2 fits without trimming. Candidate 1 is S3-first.
   - Candidate 3 waits on the pumping score and on candidate 2's counts.
4. **If neither clears the bar,** record that the literature's best label-free route didn't work on this music, keep the kick evidence reported only, and return to item 5 (the hi-hat grid), the owner's previous order. I would not keep searching for a rule: that would be build-measure-toss on 15 tracks.

---

## 6. Open questions for the owner

1. **Run the offline study for candidates 1 and 2 now, or move on?**
   - (a) Both, in one PR (my recommendation).
   - (b) Candidate 2 only, since it is the one that fits the nRF52840.
   - (c) Neither: go straight to item 5 (the hi-hat grid).
2. **Candidate 1 scores both streams against P's own flags, accepting a known bias toward the confirmed stream where a hat or clap rides a bass note at a fixed slot. Is that acceptable?**
   - (a) Yes, guarded by the 0.05 margin, with L5's bias check (J against the flags beside J against the human classes) deciding whether to trust it.
   - (b) Only if L5 shows the two give the same order on every track with both classes.
   - (c) No: candidate 2 only.
3. **If candidate 1 wins, where may its second S3 memory (about 0.55 KB at 1×) live?**
   - (a) The ESP32-S3 only.
   - (b) Both chips, trimming something on the nRF52840 by measured impact.
   - (c) Raise R6 above 4 KB.
4. **Build §4.19's pumping score now (it met M3's rule), which candidate 3 needs, or keep holding it?**
   - (a) Hold it. Candidate 3 waits, and is dropped if candidates 1–2 settle the question.
   - (b) Build it, reported only, so candidate 3 can be measured.
5. **May a two-parameter calibration of P (logistic, fitted leave-one-track-out on the reviews) be used for soft weights?** §4.25 kept the kick evidence free of fitted weights.
   - (a) No: unfitted weights only (the control as written).
   - (b) Yes, offline, as one more control stream.
   - (c) Yes, and on the chip if it wins.
6. **Which bar decides?**
   - (a) The plan's: mean T3 up against stream 1, no track down by more than 0.02.
   - (b) That, plus at least half of the oracle's gain captured (mean T3 at least 0.457).
   - (c) Something else you name.


**Answered 2026-12-06:**
1. (a), both in one PR.
2. (a), with the bias check deciding.
3. Open (candidate 1 didn't clear the bar).
4. The pumping score was measured separately (plan §4.19 L5: build on the chip, no).
5. (b), offline as one more control.
6. (a), the plan's bar, with the share of the oracle's gain reported.

---

## 7. Result of the offline study (2026-12-06; plan §4.25 and §9, "The label-free choice")

> **2026-12-07:** the chip's gate now takes its reference rate from each slot's rate weighted by its confirmed events, not from the busiest slots (plan §4.25, "Redesigned"): "busiest by event count" assumed the kicks were the densest events, which a bass line as dense as the kicks breaks. The gated variant measured below is the rule as it was.

Built as recommended in section 5: candidates 1 and 2, candidate 2's gated variant, the control and a leave-one-track-out logistic calibration, in one extension of the `kick_evidence` study, with A15, A15c and A16 (A14 was taken). No firmware. Every L0–L2 test passed before the measurement. Tracker-study run 47706703801, with the staging control 47706706119 in the same hour. The baselines reproduce exactly.

| stream | chosen T3, h = 1: Δ against stream 1 (common windows) | tracks down > 0.02 | bar | oracle share | 1×: Δ, oracle share |
|---|---|---|---|---|---|
| candidate 1 (choice by J) | +0.011 | trap −0.061, techno-machine −0.052, techno-dub −0.042 | missed | 0.22 | +0.011, 0.21 |
| candidate 2 (slot weights) | +0.024 | dnb-energetic −0.028, trap −0.022, amapiano −0.021 | missed | 0.47 | +0.018, 0.35 |
| **candidate 2, gated** | **+0.030** | **none** (worst −0.018) | **met** | **0.59** | **+0.022, 0.42** |
| control (fixed soft weight from P) | −0.044 | 10 | missed | — | −0.055 |
| logistic calibration of P | −0.107 | 11 | missed | — | −0.149 |

**What this says about section 3's expectations:**
- **Candidate 1 behaved as section 3.1 feared, not as it hoped.**
  - Its bias check fails: J against P's flags and against the human classes order the streams differently on 5–6 of the 14 judged tracks.
  - It loses on trap, techno-machine and techno-dub, where P rejects many real kicks: the selection lemma's independence assumption fails on this music.
  - On synthetic audio it follows slot-dependent confirmations too: A15's 808s, where P confirms 17% at the beats without a bass note; and A15c's layered beat-1 click.
- **Candidate 2's gate is the per-slot fallback section 3.2 hoped for.**
  - It drops events only in slots that confirm under half the busiest slots' rate (trance-infected's B events weigh 0.39, its kicks 0.97).
  - It keeps nearly everything where the slots don't separate (trap 0.99 / 0.89, amapiano 0.99 / 1.00).
  - The continuous slot weights also lower in-between slots, which costs amapiano and trap.
- **Weighting by P alone loses, as section 2.5 derived.** A fixed weight down-weights every soft kick (trap, techno-dub). The calibrated logistic sits near ½ for every event, which halves the evidence everywhere.
- **The co-location risk is real but not seen on the reviews.** On synthetic 808s the gated variant still loses 0.852 → 0.772 (A15, 1×).
- **The gain is concentrated:** trance-infected +0.33, trance-party +0.08, dnb-liquid +0.04; every other track within ±0.02.

**Next (proposed, the owner's decision):**
- **A reported-only chip port of the gated variant.** It needs two counts per S3 bin (n_b is no longer S3's α once weights apply). As whole uint8 counts that is about 176 B, within the nRF52840's 224 B; as Q8 uint16 it is 352 B, which doesn't fit.
- **The uint8 form floors at the novelty quarter and the remap,** which this study's Q8 reference didn't model. Its reference and L5 come first.
- **Otherwise,** item 5 (the hi-hat grid) as ordered before.

---

## References

Read this session [V] unless marked. [A]: abstract or secondary source. [U]: not re-read.

**Selection, prediction and identifiability**
1. Dawid, A. P. "Present Position and Potential Developments: Some Personal Views. Statistical Theory: The Prequential Approach." JRSS A 147(2):278–292, 1984. [U]
2. Grünwald, P. *The Minimum Description Length Principle.* MIT Press, 2007. [U]
3. Blum, A., Mitchell, T. "Combining Labeled and Unlabeled Data with Co-Training." COLT 1998, 92–100. https://ttic.edu/blum/Papers/cotrain.pdf
4. Dawid, A. P., Skene, A. M. "Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm." JRSS C 28(1):20–28, 1979. [A]
5. Parisi, F., Strino, F., Nadler, B., Kluger, Y. "Ranking and Combining Multiple Predictors without Labeled Data." PNAS 111(4):1253–1258, 2014. https://arxiv.org/abs/1303.3257
6. Jaffe, A., Nadler, B., Kluger, Y. "Estimating the Accuracies of Multiple Classifiers without Labeled Data." AISTATS 2015. https://arxiv.org/abs/1407.7644
7. Platanios, E. A., Blum, A., Mitchell, T. "Estimating Accuracy from Unlabeled Data." UAI 2014. [A]
8. Saerens, M., Latinne, P., Decaestecker, C. "Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure." Neural Computation 14(1):21–41, 2002. [A]
9. Lipton, Z., Wang, Y.-X., Smola, A. "Detecting and Correcting for Label Shift with Black Box Predictors." ICML 2018. [U]
10. Elkan, C., Noto, K. "Learning Classifiers from Only Positive and Unlabeled Data." KDD 2008. [A]
11. Bartók, G., Foster, D. P., Pál, D., Rakhlin, A., Szepesvári, C. "Partial Monitoring: Classification, Regret Bounds, and Algorithms." Mathematics of Operations Research 39(4), 2014. https://arxiv.org/abs/1102.2041 [A]
12. Dempster, A. P., Laird, N. M., Rubin, D. B. "Maximum Likelihood from Incomplete Data via the EM Algorithm." JRSS B 39(1):1–38, 1977. [U]
13. Arazo, E., et al. "Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised Learning." 2019. https://arxiv.org/abs/1908.02983 [V in `ADAPTIVE_DETECTION_RESEARCH_2026_11.md`]

**Beat trackers that choose among hypotheses**
14. Oliveira, J. L., Gouyon, F., Martins, L. G., Reis, L. P. "IBT: A Real-Time Tempo and Beat Tracking System." ISMIR 2010, 291–296. https://ismir2010.ismir.net/proceedings/ismir2010-50.pdf
15. Dixon, S. "Automatic Extraction of Tempo and Beat from Expressive Performances." JNMR 30(1):39–58, 2001; "Evaluation of the Audio Beat Tracking System BeatRoot." JNMR 36(1):39–50, 2007. [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`]; Dixon & Cambouropoulos, "Beat Tracking with Musical Knowledge", ECAI 2000. [A]
16. Goto, M., Muraoka, Y. "A Real-time Beat Tracking System for Audio Signals." ICMC 1995; IJCAI-95 Workshop on Computational Auditory Scene Analysis, 1995; "Beat Tracking based on Multiple-agent Architecture." ICMAS 1996, 103–110. Goto, M. "An Audio-based Real-time Beat Tracking System for Music With or Without Drum-sounds." JNMR 30(2):159–171, 2001. [A]
17. Zapata, J. R., Davies, M. E. P., Gómez, E. "Multi-Feature Beat Tracking." IEEE/ACM TASLP 22(4):816–825, 2014; Holzapfel, A., et al. "Selective Sampling for Beat Tracking Evaluation." IEEE TASLP 20(9):2539–2548, 2012. [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`]

**Rhythm priors in detection** [V in `COUPLED_RHYTHM_LITERATURE_2026_12.md`]
18. Gillet, O., Richard, G. "Supervised and Unsupervised Sequence Modelling for Drum Transcription." ISMIR 2007.
19. Degara, N., Davies, M. E. P., Pena, A., Plumbley, M. D. "Onset Event Decoding Exploiting the Rhythmic Structure of Polyphonic Music." IEEE JSTSP 5(6):1228–1239, 2011.
20. Paulus, J., Klapuri, A. "Drum Sound Detection in Polyphonic Music with Hidden Markov Models." EURASIP JASMP 2009, 497292.

**Onset detection and thresholds**
21. Bello, J. P., Daudet, L., Abdallah, S., Duxbury, C., Davies, M., Sandler, M. "A Tutorial on Onset Detection in Music Signals." IEEE TSAP 13(5):1035–1047, 2005. [U]
22. Böck, S., Krebs, F., Schedl, M. "Evaluating the Online Capabilities of Onset Detection Methods." ISMIR 2012. [V in `ONSET_DETECTION_LITERATURE_2026_05_02.md`]

**Kick, bass and the 808**
23. Wu, C.-W., et al. "A Review of Automatic Drum Transcription." IEEE/ACM TASLP 26(9):1457–1483, 2018. [V in the plan, §4.25]
24. Weyers, P., Uhle, C., Müller, M., Lang, M. "Understanding Performance Limitations in Automatic Drum Transcription." ISMIR 2025. https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2025_WeyersUML_LimitationsADT_ISMIR_ePrint.pdf
25. Yoshii, K., Goto, M., Okuno, H. G. "Drum Sound Recognition for Polyphonic Audio Signals by Adaptation and Matching of Spectrogram Templates with Harmonic Structure Suppression." IEEE TASLP 15(1), 2007. [V in the plan, §4.25]
26. Gillet, O., Richard, G. "Transcription and Separation of Drum Signals from Polyphonic Music." IEEE TASLP 16(3), 2008. [V in the plan, §4.25]
27. FitzGerald, D. "Harmonic/Percussive Separation Using Median Filtering." DAFx 2010; Driedger, J., Müller, M., Disch, S. "Extending Harmonic-Percussive Separation of Audio Signals." ISMIR 2014. [V in the plan, §4.25]
28. Deruty, E. "Harmonic and Transposition Constraints Arising from the Use of the Roland TR-808 Bass Drum." arXiv:2502.07524, 2025 (the page lists Proc. ISMIR 2024). https://arxiv.org/abs/2502.07524
29. Zehren, M., Alunno, M., Bientinesi, P. "In-depth Performance Analysis of the ADTOF-based Algorithm for Automatic Drum Transcription." ISMIR 2024. [A: its errors are about cymbals, not kick and bass]
30. Dittmar, C., Gärtner, D. "Real-Time Transcription and Separation of Drum Recordings Based on NMF Decomposition." DAFx 2014. [V in `ADAPTIVE_DETECTION_RESEARCH_2026_11.md`]; Miron, M., Davies, M. E. P., Gouyon, F. "An Open-Source Drum Transcription System for Pure Data and Max MSP." ICASSP 2013. [U]

**Pumping**
31. Brøvig-Hanssen, R., Sandvik, B. E., Aareskjold-Drecker, J. M. "Dynamic Range Processing and Its Influence on Perceived Timing in Electronic Dance Music." Music Theory Online 26(2), 2020. [V in `PATTERN_RECOGNITION_LITERATURE_2026_12.md`]
