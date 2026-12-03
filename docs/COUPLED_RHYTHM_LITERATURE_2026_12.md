# Coupled rhythm estimation: the literature record (2026-12-02)

The verified evidence behind `COUPLED_RHYTHM_RESEARCH_2026_12.md` (the summary) and `COUPLED_RHYTHM_PLAN_2026_12.md` (the plan). It is kept so later design work can cite mechanisms and numbers without re-reading the papers. About 60 primary sources were read for the owner's question (2026-12-02): how have published systems made onset/drum detection, tempo, beat phase, bar position, rhythm patterns and repetition assist and correct each other?

**How each source was read:**
- **[V]** read in the paper itself.
- **[V-pre]** read in an author preprint, thesis or HTML version.
- **[via X]** a number taken from another paper's table.
- **[U]** abstract or secondary summary only; treat as unverified.
- *derived*: our own arithmetic from published parameters, not a published number.

**The headline:** no published onset, drum or beat detector lets "this pattern repeated N times recently" raise its prior at run time. Each piece of that idea is published and tested on its own (§4), but the combination is new and must be tuned against the owner's reviews.

Octave and metrical-level errors are covered heavily in the literature. They are a non-issue for our pattern work (patterns fold the same at any period multiple), so they appear here only where they show how a system guards against a bad lock.

---

## 1. Joint models of tempo, beat, bar and pattern

**Whiteley, Cemgil & Godsill, ISMIR 2006: the bar pointer.** [V]
- One hidden state holds tempo, meter, rhythm pattern and bar position: 1000 bar positions × 20 tempo states. Tempo moves ±1 step with p = 0.01. Meter and pattern may switch only when the pointer crosses the bar line.
- Each pattern gives an expected onset rate at each bar position, so a bar of triplets is explained as a rhythm change, not a tempo change, and bars without eighths don't halve the tempo.
- Measured: two qualitative demos, no accuracy numbers. Exact forward-backward on a large sparse matrix; "can potentially be carried out in real time", but the figures are smoothed (offline).
- ICASSP 2007 follow-up [V]: a particle filter with Metropolis-Hastings moves keeps competing hypotheses, including "multiples of the true tempo", alive. Forward-only with 200 particles on a polyrhythm demo; 600 particles plus backward smoothing on "Michelle", where smoothing "corrects otherwise apparent deviations in tempo".

**Krebs, Böck & Widmer, ISMIR 2015: efficient state space.** [V]
- One position state per frame (slow tempi get more positions); log-spaced tempo states; **tempo may change only at beat positions**, with probability exp(−λ·|ratio − 1|).
- States: 11,520 → 5,617 (or 3,369 with 55 tempi); transitions 33,280 → 8,343. Runtime on the Turkish set 45.8 → 4.2 min.
- Accuracy: better in 32 of 33 test cases; Ballroom F 0.910 → 0.919; Greek CMLt 0.778 → 0.935. The authors credit the beats-only tempo rule, and later systems adopted it.

**Böck, Krebs & Widmer, ISMIR 2016: madmom joint beat and downbeat.** [V]
- A 3 × 25-unit BLSTM outputs beat/downbeat/non-beat activations; a DBN on the 2015 state space decodes them (60 tempo states, one space per meter).
- DBN beats plain peak picking by "about 15%" F. GTZAN beat/downbeat F 0.856/0.640; Ballroom 0.938/0.863. Bar lengths must be right: Carnatic downbeat F 0.365 with {3,4} vs 0.593 with {3,5,7,8}.
- madmom online mode (source checked): `DBNBeatTrackingProcessor(online=True)` runs the forward algorithm per frame, takes the argmax, and suppresses beats closer than 60/max_bpm; the source notes the forward path "often reports multiple beats close together". No online downbeats. Forward-only GTZAN F 74.18 [via BeatNet].

**Krebs, Böck & Widmer, ISMIR 2013: rhythm patterns as the observation model.** [V]
- A GMM per pattern per 16th position, over a two-band onset feature split at 250 Hz.
- Ballroom (697 pieces): beat CMLt 83.0 with 8 patterns vs 70.1 with 2 vs 67.7 for the Böck baseline. Beat AMLt unchanged (91.6 vs 94.4): **patterns fix the metrical level, not the phase.** Downbeat CMLt 71.5 vs 40.1 (Klapuri). Two bands vs one, downbeat CMLt 65.8 → 71.5.
- Fixed priors learned offline; they do not adapt within a piece. Offline Viterbi.

**Krebs, Holzapfel, Cemgil & Widmer, IEEE/ACM TASLP 2015: particle filters.** [V-pre]
- Ballroom test set (106.4 min): AMPF with 8 patterns, beat F 89.3 in 44.9 min; the large HMM 90.5 in 337.3 min; plain SISR 66.0.
- Key failure: SISR and APF "concentrate their particles on a few modes of the posterior after only five seconds".

**Srinivasamurthy, Holzapfel, Cemgil & Serra, ISMIR 2015.** [V] Summing patterns into one mixture likelihood removes pattern from the state: 5× faster (HMM), 2.5× (PF), similar accuracy (Ballroom downbeat 0.806 vs 0.793). More patterns per meter gave no significant gain.

**Online systems.**
- **BeatNet** (Heydari, Cwitkowitz & Duan, ISMIR 2021) [V]: causal CRNN → two cascaded particle filters (1500 beat + 250 meter particles). An "information gate" skips resampling when activation < 0.4. GTZAN beat F 75.44 online vs 80.64 offline. 8.87 s per 30 s clip (Ryzen 9). Stated failure: beat errors propagate into downbeat and meter.
- **"Don't Look Back"** (Heydari & Duan, ICASSP 2021) [V]: ×2/÷2 tempo jumps in the transition model "caused the model to diverge"; instead double- and half-tempo "investigator" particles are injected at resampling. N = 300 "almost as well" as 1000; GTZAN F 73.77 vs offline DBN 77.75.
- **1D state space** (Heydari et al., arXiv 2111.00704) [V]: tempo replaced by learned "jump-back" probabilities with a forgetting factor, then exact forward filtering. 55 states vs 1,449; GTZAN beat F 76.48 at 0.29 s per 30 s clip (> 30× faster than BeatNet). Downbeat F 42.57, below BeatNet.

**Klapuri, Eronen & Astola, IEEE TASLP 2006.** [V-pre]
- HMM over tatum, tactus and measure periods, priors favouring ×2/×3 relations and slow change; beam of 5 per level (125 states); separate phase HMMs; measure phase matched to two hand-made bass/snare patterns.
- 474 pieces (double/half accepted): tactus causal 68 vs non-causal 73; measure 48 vs 54.
- **Coupling ablation** (non-causal): without the cross-level links tactus 73 → 68; without the temporal links 73 → 54.
- Known error: half-bar measure phase when a drum pattern repeats twice per bar.

**Meier, Chiu & Müller, TISMIR 2024: real-time PLP.** [V-pre]
- Causal PLP with a 6 s kernel: the left half builds the pulse from the past, the right half extrapolates it. A per-peak **beat stability** value = PLP amplitude at the peak, in [0, 1]; no threshold or measured effect of using it is given.
- GTZAN F1 74.72 online vs 79.07 offline. **PLP on ground-truth activation reaches 91.93**, so the onset activation is the bottleneck, not the PLP stage. No CPU figures ("lightweight").

**Takeaway.** Running forward-only costs 2–5 points (Klapuri, madmom, Meier). On a small budget exact forward filtering on a compact grid beats particle filters. Restricting tempo changes to beats is the single most credited stabiliser.

## 2. Drums and beats modelled together

**Goto, JNMR 30(2), 2001; Goto & Muraoka, ICMC 1995.** [V]
- Kick (BD: peaks at a learned low frequency) and snare (SD: broadband noise 1.4–7.5 kHz) onsets are quantised to a 16th grid between provisional beats and matched to 8 stored half-bar/one-bar BD/SD patterns. Template weights O 1.0, o 0.5, . 0, x −0.5, X −1.0, each multiplied by the onset's reliability.
- A good match marks the half-note position and raises that hypothesis's reliability. The measure level comes only from chord changes. **Drum knowledge is used only when snare-onset autocorrelation is high enough** (a backbeat is present).
- 28 agents in 14 pairs fed by 14 onset finders. Each finds the inter-beat interval by autocorrelation and phase by cross-correlation; reliability rises when the predicted next beat matches the extrapolated one. A manager groups hypotheses and outputs the best one in the most reliable group.
- **Key quote (ICMC 1995):** "BTS cannot simply use the detected drums to track beats, because the results of this detection include many mistakes. The detected drums are used only to label a beat time with its beat type."
- JNMR, 85 songs (45 with drums, 40 without), 4/4, roughly constant tempo:

  | Level | Without drums | With drums |
  |---|---|---|
  | Measure | 32/34 (94.1%) | 34/39 (87.2%) |
  | Half-note | 34/35 (97.1%) | 39/39 (100%) |
  | Quarter-note | 35/40 (87.5%) | 39/45 (86.7%) |

  Mean time to lock the measure level: 22.00 s with drums, 18.47 s without. ICMC 1995: 42 of 44 songs tracked in real time; failures were a half-tempo error and a song with "SD sounded on every quarter note". **No ablation** with vs without the drum templates, so the coupling's isolated gain is unpublished.
- Ran on a parallel computer (Fujitsu AP1000, 1995). The template matching itself is cheap: 22.05 kHz, 1024 FFT, hop 256.

**Vogl, Dorfer, Widmer & Knees, ISMIR 2017.** [V] Kick/snare/hat transcription with beats as oracle input (BF) or joint training (MT). RBMA13 only; F totals over three drums, 20 ms tolerance, no per-class figures:

| Model | Drums only | Oracle beats in | Joint training |
|---|---|---|---|
| BGRU-a | 59.8 | 63.6 | 64.6 |
| BGRU-b | 61.8 | 64.5 | 64.3 |
| CNN-a | 66.2 | 66.7 | 63.3 |
| CNN-b | 66.8 | 65.2 | 64.8 |
| CBGRU-a | 65.2 | 66.1 | 66.9 |
| CBGRU-b | 67.3 | 68.4 | 67.2 |

The networks' own beat F was 44.9–48.8 (reference BLSTM 85.6): "certainly a limiting factor". Beat context helps detectors that use temporal context and **can hurt context-free ones**.

**Paulus & Klapuri.**
- EURASIP JASMP 2009 [V]: connected HMMs; the only language model is a Witten-Bell-smoothed bigram between models, no metrical conditioning, no ablation. ENST F: BD 80.9, SD 53.2, HH 81.6, total 73.5. Modelling drum combinations was much worse (56.1).
- **ICME 2003, periodic N-grams** [V] (each tatum conditioned on the same position one measure earlier; tatum and measure given by hand; synthetic MIDI): symbol error 76.1% (acoustic only) → **49.5% from per-class priors alone** → 45.7–47.2% with N-grams (4.7–7.6% relative). Periodic was not consistently better than conventional N-grams. Viterbi "had no major effect" over greedy decoding.

**Gillet & Richard, ISMIR 2007.** [V] N-grams over lags of 1, 4 and 16 tatums (previous tatum, beat, bar). ENST with accompaniment: baseline BD 79.4, SD 59.6, HH 76.7; oracle model trained on the test sequence up to BD 82.6, SD 67.0, HH 82.9; **realistic "local model" trained on the system's own first pass BD 80.8–81.6, SD 60.1–61.2**; style models fell below baseline (BD 75.4). "Gains remain modest" because most errors had posteriors "far from the decision boundary": **a prior can only fix marginal peaks.**

**Other measured couplings:**

| Work | What the rhythm prior does | Measured | Cost |
|---|---|---|---|
| Ueda et al., ICASSP 2019 [V] | VAE prior over one-bar 16-tatum scores, Gibbs sampling | RWC: SD 63.4 → 66.5, HH 69.0 → 69.8, BD 81.2 → 81.2 | Offline |
| Ishizuka, Nishikimi & Yoshii, Signals 2021 [V] | Tatum-synchronous self-attention | Positional encoding SD 72.0 → 76.4; adding the language-model regulariser **lowered** SD 76.4 → 74.9 | Offline |
| Ishizuka et al., APSIPA 2020 [V] | "Repetition-aware" skip bigram p(Y_k,m \| Y_k,m−16): same tatum one bar earlier | Total F 78.9 → 81.4 (R 73.1 → 79.1, P 86.3 → 84.7); "oversimplif[ies] … fill-ins" | Training-time regulariser only |
| Thompson, Mauch & Dixon, ISMIR 2014 [V] | Whole-bar classification into 50 MIDI-mined patterns | ENST F 56.3; **hard rock F 3.7 / 7.4** (out of dictionary) | Offline |
| Degara, Davies, Pena & Plumbley, IEEE JSTSP 2011 [V] | Tempo-derived inter-onset prior over onset peak candidates (HMM) | F 83.5 vs 76.5 adaptive threshold (13 excerpts, 551 onsets); flat ≈ 83 across prior weights 0.2–0.8 | Offline ("noncausal … larger computational load") |
| Yoshii et al., IPSJ 2005 [U] | Drum-pattern periodicity corrects BD/SD | 77.4% → 80.7%, 50 songs (abstract) | — |

Degara 2011 is the closest published analogue to our pattern-biased threshold.

**Robertson & Plumbley, B-Keeper** (NIME 2007; CMJ 37(2), 2013). [V] Kick-mic onsets update tempo only when timing accuracy passes a threshold; phase correction is weighted by a per-bar-position kick prior; windows self-adjust. Median error 10–20 ms; handles tempo drift of 7 ms per quarter (≈ 1.4%) and phase jitter of 20 ms per eighth. Fills cause trouble "unless its synchronisation is already accurate". It has a manual "nudge" because it sometimes locks a beat or half-beat out.

**Review.** Wu et al., IEEE/ACM TASLP 26(9), 2018 [V]: language models in drum transcription are "not commonly used … usually limited to basic methods", "under-explored", and detection errors "may propagate through".

**Takeaway.** Bar-position priors help mainly snares, by a few points, only when the beat estimate is good, and fail on fills and unfamiliar patterns. Per-class base rates matter more than sequence context.

## 3. Reliability and agreement as confidence

**Zapata, Davies & Gómez, IEEE/ACM TASLP 22(4), 2014: multi-feature beat tracking.** [V]
- A 6-member committee of onset functions, each into the Degara tracker. Pairwise agreement in Information Gain bits; output = the member with maximum mean agreement (MaxMA); **mean mutual agreement (MMA) is the confidence**, trusted above 1.5 bits.
- 1360 excerpts, AMLt: best single 77.6; committee 80.8–81.0; oracle 90.5; random 73.3. 82.9% of excerpts are above 1.5 bits, with AMLt > 86%; below it about 51–53%.
- 1.3 s per minute of audio for one tracker vs 8.1 s for the committee (desktop).
- Named failure: a high-MMA output can still be wrong when every member is wrong the same way.

**Holzapfel et al., IEEE TASLP 20(9), 2012; Zapata et al., ISMIR 2012.** [V]
- Correlation of MMA with true accuracy "is particularly strong for low values": **low agreement reliably predicts failure; high agreement is weaker evidence of success.** No coefficient in the text.
- ISMIR 2012, AMLt above vs below 1.5 bits: MaxMA 89.9 vs 58.8; best single 86.3 vs 54; oracle 95.4 vs 70.9. A listening test (25 participants, 48 songs) set the threshold. MaxMA "adds negligible additional complexity".
- Hard material: "a change in time signature was the most important factor that led to low tapping agreement".

**Degara et al., IEEE TASLP 20(1), 2012: reliability-informed beat tracking.** [V]
- Three features of the tempo salience (peak-to-RMS ratio, maximum, minimum kurtosis) → k-NN regression to expected accuracy. **Reliability is an output only; it is never fed back.**
- Discarding the least reliable files keeps the mean within 5% of an oracle up to 40% discarded. AMLt 77.7 on 1360 files [via Zapata 2014].

**Davies & Plumbley, IEEE TASLP 15(3), 2007: context-dependent beat tracking.** [V]
- A memoryless **General State** (ACF → comb filterbank → Rayleigh prior at 120 BPM) and a **Context-Dependent State** (tight Gaussian around the locked period, 2/4 vs 3/4 classification, off-beat attenuation). 6 s frames, 1.5 s hop.
- Lock on after 3 consecutive consistent periods. The General State keeps running "in a supervisor role". **Switch away only if the new period is outside the Gaussian and itself consistent for 3 frames** (≈ 4.5 s at their hop, *derived*). After a switch the General State re-anchors phase for one frame. The Gaussian "prevents the possibility of switching between metrical levels".
- Equivalent to Klapuri's tracker "at significantly reduced computational cost"; AMLt 75.9 on 1360 files [via Zapata 2014]. aubio adopted it.

**Dixon, BeatRoot** (JNMR 2001 [body unreadable]; JNMR 36(1), 2007 [V]). Agents are (tempo, phase) hypotheses; an onset in the outer window forks an agent; of two agreeing agents the weaker is killed; agents that find no events die. MIREX 2006 P-score 0.575, first of four not significantly different. On 1360 files, 45% at the annotated metrical level, 39% at double; the scoring "favour[s] lower (faster) metrical levels".

**Grosche & Müller, IEEE TASLP 19(6), 2011: PLP.** [V-pre, via Grosche's 2012 thesis]
- The PLP curve lies in [0, 1] independent of novelty amplitude; "locally consistent tempo estimations result in amplitude values for the peaks close to one". An interval is reliable if all its PLP peaks exceed κ.

  | Dataset | All frames | Peak amplitude ≥ 0.95 (time retained) |
  |---|---|---|
  | Beatles | 89.0% | 98.5% (59.4%) |
  | RWC-Classic | 67.6% | 89.4% (31.4%) |
  | Mazurka | 42.0% | 74.1% (6.4%) |

- "Correct" accepts any integer multiple k = 1…6, so it measures periodicity consistency, not metrical level. Framewise argmax gives "random switches between tempo octaves". Sudden tempo changes show as low confidence.

**Others.** Böck, Krebs & Widmer, ISMIR 2014 [V]: pick, among style-specialised networks, the one closest to a generalist; Ballroom F 0.887 → 0.910, "up to 27%" relative overall. Font & Serra, ISMIR 2016 [V]: loop-length consistency confidence, assumes a steady clip tempo (not streaming). Tzanetakis & Percival, ICASSP 2013 [V]: "double if ≤ 68 BPM". Tempogram entropy as confidence: no published source found.

## 4. Repetition and expectation

**Self-similarity.**
- Foote, ACM MM 1999 [V]: repeated motifs show as diagonal stripes in the frame similarity matrix, at the repetition lag. Visual demos only; O(N²) offline.
- Foote, ICME 2000 (novelty) [U]: a checkerboard kernel along the diagonal; peaks mark section boundaries; O(N·L) with L/2 frames of lag. The natural reset signal for a repetition counter.
- Foote & Uchihashi, ICME 2001 (beat spectrum) [U]: B(lag) = sum of similarity along a diagonal. Restricted to lags of 1…K bars it is "how similar this bar is to the last K bars", about K × 16 operations per bar *derived*.
- No published incremental self-similarity tracker for music structure on a stream was found. Online REPET-SIM (Rafii & Pardo, ICASSP 2013) is speech enhancement [U].

**Dynamic attending: Large & Jones, Psychological Review 106(1), 1999.** [V, scanned pages incl. Appendices A–C]
- Phase and period: φₙ₊₁ = φₙ + (tₙ₊₁ − tₙ)/pₙ − (η_φ/2π)·sin 2πφₙ; pₙ₊₁ = pₙ(1 + (η_p/2π)·sin 2πφₙ).
- Expectancy is a von Mises pulse with focus κ. Running synchrony **sₙ₊₁ = sₙ − η_s(sₙ − cos 2πφₙ)**; κ = A⁻¹(s) with A(κ) = I₁(κ)/I₀(κ) by table lookup; **s is capped at b = 0.95 so certainty is never reached.** On-time events sharpen κ; off-time events widen it.
- Large & Palmer, Cognitive Science 26, 2002 [V]: initial κ = 3, phase coupling 1.0, period coupling 0.4, focus rate 0.2; 144 Bach performances, model tracking deviation .0801 vs performance .0830.
- Gap: s updates only on events, so an expected hit that never arrives does not lower it.
- Large & Kolen 1994 [V, pp. 190–191]: the receptive-field width γ is fixed; adaptive focus arrives in 1999.

**IDyOM: Pearce 2005 thesis; Pearce & Wiggins, Music Perception 23(5), 2006; Pearce, Annals NYAS 1423, 2018.** [V; some thesis tables image-only]
- A long-term model (LTM, corpus) plus a **short-term model (STM) built online for each piece and discarded after it**, explicitly a cache model after Kuhn & De Mori, "to take advantage of recently occurring n-grams whose structure and statistics may be specific to the individual composition". PPM smoothing with escape methods.
- Combined by entropy weighting: a weighted geometric mean with **w_m = (H(p_m)/log|X|)^(−b)**, so a model with more certain predictions gets more weight [via Langhabel 2017]. Early in a piece the STM's entropy is high for lack of context; as the piece repeats it takes control.
- Melodic pitch, 8 datasets, bits per event: LTM 2.878, STM 3.147, LTM with online updates 2.614 [all via Langhabel 2017]; **LTM+ with STM 2.479** (thesis Table 6.7). Best b: 2 (ch. 6); 6–16 when combining with the STM (ch. 7).
- Fits listener expectation: R² adj .72/.83/.63 in three experiments (2006); "up to 83% of the variance" (2018).
- **Not drums.** van der Weij, Pearce & Honing, Frontiers in Psychology 8, 2017 [V], applied it to meter with **only** the long-term model.

**Priors that strengthen with repetition elsewhere.** Kuhn & De Mori, IEEE PAMI 1990 [U]: recency cache interpolated with an n-gram. Temperley & Bartlette, Music Perception 2002 [U]: repetition steers metrical period in a symbolic model. Cannon, PLoS Comp. Biol. 2021 (PIPPET) [U]: Bayesian phase-and-variance filtering, a probabilistic relative of κ.

**Repetition inside a detector or tracker: none at run time.** Nearest: Ishizuka 2020's skip bigram (training only); Fuentes et al., ICASSP 2019 [U] (skip-chain CRF links between repeated sections make downbeats "more consistent", offline, oracle structure in the first test); Marchini & Purwins 2011 [U] (online variable-length Markov chain for generation, not detection).

## 5. Real-time, embedded and low-resource systems

| System | Architecture | Accuracy | CPU / memory | Latency |
|---|---|---|---|---|
| BTrack (Stark, Davies & Plumbley, DAFx 2009) [V] | Causal cumulative score; tempo re-estimated each beat from 6 s ACF + comb bank; Gaussian transition; 80–160 BPM clamp | Hainsworth AMLt 73.6 vs 78.9 non-causal | None published; repo ≈ 33 KB (41×41 doubles + 512-sample buffer); float32 at a 16 ms hop ≈ 10–15 KB *derived* | Predictive |
| IBT (Oliveira et al., ISMIR 2010) [V] | ≤ 30 agents; fork/kill; period-normalised scores | P-score 57 on 1360 (causal) | ≈ 10% real time, Core2Duo 2.8 GHz | 5 s start-up |
| Comb-filter matrix (Robertson, Stark & Plumbley, ICMC 2011) [V] | Leaky tempo × phase matrix; hysteresis before switching | Hainsworth 60.5 | ≈ 3.5 KB at 16 ms *derived* | — |
| aubio (Brossier, ICMC 2004 + thesis) [V] | Median threshold, 1 frame look-ahead; Davies–Plumbley tempo | — | 10% of a 700 MHz Athlon | < 30 ms |
| SuperFlux (Böck & Widmer, DAFx 2013) [V] | Online peak picking, post-windows 0 | Online F 0.820 | 30× real time (Python) | 0 look-ahead |
| Online onset evaluation (Böck, Krebs & Schedl, ISMIR 2012) [V] | Online vs offline peak picking | Within 0.25% F | — | — |
| Real-time PLP (Meier, Chiu & Müller, TISMIR 2024) [V-pre] | K = 6 s buffers | GTZAN F1 74.72 | No figure | 0 with 1-frame look-ahead |
| 1D state space (Heydari et al.) [V] | 55 states, exact forward filter | GTZAN F 76.48 | 0.29 s / 30 s clip (desktop); < 4 KB *derived* | Causal |
| tnibler/beattracker (GitHub) [U] | 18k-parameter CNN + particle filter | — | README: ESP32-S3 "27ms of 16ms budget"; STM32F411 18.5 ms | — |

No peer-reviewed beat tracker reports Cortex-M or ESP32 measurements. The evidence favours the classic pipeline we already have: flux onsets, online peak picking, ACF/comb or PLP tempo, and a Gaussian transition toward the previous estimate.

## 6. Failure modes of coupled systems and the published guards

- **Self-reinforcement** (a prior confirmed by detections it biased): never measured in any paper. Goto never uses drums to place beats; Degara and Zapata never feed confidence back. Gillet's model learned from its own first pass gained only 1–2 F. The guards are design rules, not results: update a pattern from un-biased evidence, and cap the prior below certainty (Large & Jones b = 0.95; IDyOM's escape probability).
- **Wrong lock, slow recovery:** Davies' supervisor plus 3-frame consistency; Robertson's hysteresis; IBT's state recovery; B-Keeper's manual nudge. Böck 2014: the old peak picker "can easily get distracted by a few misaligned beats and needs some time to recover".
- **Hypothesis collapse:** particle filters collapse within 5 s (Krebs 2015); guards are clustered resampling, weight compression, MH moves, investigator particles.
- **Cascades:** beat errors propagate into downbeat and meter (BeatNet); beat-informed drum gains vanish at beat F ≈ 47 (Vogl).
- **Over-regularisation:** fills flattened (Ishizuka); out-of-dictionary collapse (Thompson F 3.7); style models below baseline (Gillet BD 75.4); atypical but regular patterns (Goto: snare on every quarter); fills break sync unless locked (B-Keeper). Mitigations the papers point to: bound the bias, decay it when matching is poor, let strong onsets override (Degara's flat region).
- **Phase:** half-bar measure phase when a pattern repeats twice per bar (Klapuri); slot-indexed patterns smear when phase is wrong.

## 7. Five coupling patterns that transfer to a small real-time system

1. **Gated, one-way coupling under a supervisor that keeps running** (Goto; Davies & Plumbley). Drums say where the beat sits in the bar and how reliable it is, never place beats. Switching needs a large change plus consistency over time. Cost: a few comparisons per decision.
2. **The bar pattern as a bounded threshold or likelihood prior, scaled by tracker confidence, learned from un-biased evidence** (Krebs 2013; Degara 2011; Ueda; Gillet). Expect a few F points, mostly snare; bound it, let strong onsets override, decay it when matching is poor. Cost: a 16-slot table.
3. **Repetition confidence as leaky per-slot counts, combined with the longer-term pattern by entropy weighting** (IDyOM), with a capped focus (Large & Jones). α ← λα + hit, β ← λβ + miss; n = α + β is "how much recent evidence"; half-life ln 0.5 / ln λ. **Unpublished as a detector mechanism.** Risks: wrong-pattern lock (cap it), slow recovery after a section change (partial reset on a similarity drop), phase slips (gate on beat confidence). About 256 B *derived*.
4. **Compact forward filtering, tempo changes only at beats, PLP amplitude as confidence** (Krebs 2015; Heydari; Grosche). Under 4 KB *derived*; PLP amplitude ignores metrical level and drops at tempo changes.
5. **Agreement between cheap independent hypotheses, mainly as a failure flag** (Zapata; Holzapfel). Asymmetric; shared errors defeat it; Information Gain needs seconds of history, and a simpler period/phase-difference statistic is an untested substitute.

## References

**Joint models**
1. Whiteley, Cemgil, Godsill. "Bayesian Modelling of Temporal Structure in Musical Audio." ISMIR 2006, 29–34. https://archives.ismir.net/ismir2006/paper/000044.pdf
2. Whiteley, Cemgil, Godsill. "Sequential Inference of Rhythmic Structure in Musical Audio." ICASSP 2007, IV-1321–1324.
3. Krebs, Böck, Widmer. "An Efficient State-Space Model for Joint Tempo and Meter Tracking." ISMIR 2015, 72–78. https://archives.ismir.net/ismir2015/paper/000239.pdf
4. Böck, Krebs, Widmer. "Joint Beat and Downbeat Tracking with Recurrent Neural Networks." ISMIR 2016, 255–261. https://archives.ismir.net/ismir2016/paper/000186.pdf
5. Böck, Korzeniowski, Schlüter, Krebs, Widmer. "madmom." ACM MM 2016, 1174–1178. https://arxiv.org/abs/1605.07008
6. Krebs, Böck, Widmer. "Rhythmic Pattern Modeling for Beat and Downbeat Tracking in Musical Audio." ISMIR 2013, 227–232. https://archives.ismir.net/ismir2013/paper/000051.pdf
7. Krebs, Holzapfel, Cemgil, Widmer. "Inferring Metrical Structure in Music Using Particle Filters." IEEE/ACM TASLP 23(5):817–827, 2015.
8. Srinivasamurthy, Holzapfel, Cemgil, Serra. "Particle Filters for Efficient Meter Tracking with Dynamic Bayesian Networks." ISMIR 2015, 197–203.
9. Heydari, Cwitkowitz, Duan. "BeatNet." ISMIR 2021. https://arxiv.org/abs/2108.03576
10. Heydari, Duan. "Don't Look Back." ICASSP 2021. https://arxiv.org/abs/2011.02619
11. Heydari, McCallum, Ehmann, Duan. "A Novel 1D State Space for Efficient Music Rhythmic Analysis." arXiv:2111.00704.
12. Klapuri, Eronen, Astola. "Analysis of the Meter of Acoustic Musical Signals." IEEE TASLP 14(1):342–355, 2006.
13. Meier, Chiu, Müller. "A Real-Time Beat Tracking System with Zero Latency and Enhanced Controllability." TISMIR 7(1):213–227, 2024.

**Drums and beats**
14. Goto. "An Audio-based Real-time Beat Tracking System for Music With or Without Drum-sounds." JNMR 30(2):159–171, 2001.
15. Goto, Muraoka. "A Real-time Beat Tracking System for Audio Signals." ICMC 1995, 172–174.
16. Vogl, Dorfer, Widmer, Knees. "Drum Transcription via Joint Beat and Drum Modeling Using CRNNs." ISMIR 2017, 150–157. https://archives.ismir.net/ismir2017/paper/000123.pdf
17. Paulus, Klapuri. "Drum Sound Detection in Polyphonic Music with Hidden Markov Models." EURASIP JASMP 2009, 497292.
18. Paulus, Klapuri. "Conventional and Periodic N-grams in the Transcription of Drum Sequences." ICME 2003, 737–740.
19. Gillet, Richard. "Supervised and Unsupervised Sequence Modelling for Drum Transcription." ISMIR 2007. https://archives.ismir.net/ismir2007/paper/000219.pdf
20. Thompson, Mauch, Dixon. "Drum Transcription via Classification of Bar-Level Rhythmic Patterns." ISMIR 2014, 187–192.
21. Ueda, Shibata, Wada, Nishikimi, Nakamura, Yoshii. "Bayesian Drum Transcription Based on NMFD with a Deep Score Prior." ICASSP 2019, 456–460.
22. Ishizuka, Nishikimi, Yoshii. "Global Structure-Aware Drum Transcription Based on Self-Attention Mechanisms." Signals 2(3):508–526, 2021.
23. Ishizuka, Nishikimi, Nakamura, Yoshii. "Tatum-Level Drum Transcription Based on a CRNN with Language Model-Based Regularized Training." APSIPA 2020, 359–364.
24. Robertson, Plumbley. "B-Keeper: A Beat-Tracker for Live Performance." NIME 2007, 234–237.
25. Robertson, Plumbley. "Synchronizing Sequencing Software to a Live Drummer." CMJ 37(2):46–60, 2013.
26. Degara, Davies, Pena, Plumbley. "Onset Event Decoding Exploiting the Rhythmic Structure of Polyphonic Music." IEEE JSTSP 5(6):1228–1239, 2011.
27. Yoshii, Goto, Komatani, Ogata, Okuno. IPSJ technical report, 2005. [U]
28. Wu et al. "A Review of Automatic Drum Transcription." IEEE/ACM TASLP 26(9):1457–1483, 2018.

**Reliability and confidence**
29. Zapata, Davies, Gómez. "Multi-Feature Beat Tracking." IEEE/ACM TASLP 22(4):816–825, 2014.
30. Holzapfel, Davies, Zapata, Oliveira, Gouyon. "Selective Sampling for Beat Tracking Evaluation." IEEE TASLP 20(9):2539–2548, 2012.
31. Zapata, Holzapfel, Davies, Oliveira, Gouyon. "Assigning a Confidence Threshold on Automatic Beat Annotation in Large Datasets." ISMIR 2012, 157–162.
32. Degara, Argones Rúa, Pena, Torres-Guijarro, Davies, Plumbley. "Reliability-Informed Beat Tracking of Musical Signals." IEEE TASLP 20(1):290–301, 2012.
33. Davies, Plumbley. "Context-Dependent Beat Tracking of Musical Audio." IEEE TASLP 15(3):1009–1020, 2007.
34. Dixon. "Automatic Extraction of Tempo and Beat from Expressive Performances." JNMR 30(1):39–58, 2001.
35. Dixon. "Evaluation of the Audio Beat Tracking System BeatRoot." JNMR 36(1):39–50, 2007.
36. Grosche, Müller. "Extracting Predominant Local Pulse Information from Music Recordings." IEEE TASLP 19(6):1688–1701, 2011.
37. Font, Serra. "Tempo Estimation for Music Loops and a Simple Confidence Measure." ISMIR 2016, 269–275.
38. Böck, Krebs, Widmer. "A Multi-Model Approach to Beat Tracking Considering Heterogeneous Music Styles." ISMIR 2014, 603–608.
39. Tzanetakis, Percival. ICASSP 2013 tempo estimation.

**Repetition and expectation**
40. Foote. "Visualizing Music and Audio Using Self-Similarity." ACM MM 1999, 77–80.
41. Foote. "Automatic Audio Segmentation Using a Measure of Audio Novelty." ICME 2000, 452–455. [U]
42. Foote, Uchihashi. "The Beat Spectrum." ICME 2001, 881–884. [U]
43. Rafii, Pardo. REPET, IEEE TASLP 21(1), 2013; Online REPET-SIM, ICASSP 2013, 848–852. [U]
44. Large, Jones. "The Dynamics of Attending." Psychological Review 106(1):119–159, 1999.
45. Large, Kolen. "Resonance and the Perception of Musical Meter." Connection Science 6(2–3):177–208, 1994.
46. Large, Palmer. "Perceiving Temporal Regularity in Music." Cognitive Science 26:1–37, 2002.
47. Pearce. PhD thesis, City University London, 2005. https://openaccess.city.ac.uk/id/eprint/8459/
48. Pearce, Wiggins. "Expectation in Melody." Music Perception 23(5):377–405, 2006.
49. Pearce. "Statistical Learning and Probabilistic Prediction in Music Cognition." Annals NYAS 1423(1):378–395, 2018.
50. van der Weij, Pearce, Honing. "A Probabilistic Model of Meter Perception." Frontiers in Psychology 8:824, 2017.
51. Langhabel et al. arXiv:1709.08842, 2017 (restates IDyOM weights and benchmarks).
52. Kuhn, De Mori. "A Cache-Based Natural Language Model for Speech Recognition." IEEE PAMI 12(6):570–583, 1990. [U]
53. Temperley, Bartlette. "Parallelism as a Factor in Metrical Analysis." Music Perception, 2002. [U]
54. Cannon. "Expectancy-Based Rhythmic Entrainment as Continuous Bayesian Inference." PLoS Comp. Biol. 17(6), 2021. [U]
55. Fuentes, McFee, Crayencour, Essid, Bello. "A Music Structure Informed Downbeat Tracking System Using Skip-Chain CRFs and Deep Learning." ICASSP 2019, 481–485. [U]
56. Marchini, Purwins. "Unsupervised Analysis and Generation of Audio Percussion Sequences." LNCS 6684, 2011. [U]

**Real-time**
57. Stark, Davies, Plumbley. "Real-Time Beat-Synchronous Analysis of Musical Audio." DAFx 2009. https://github.com/adamstark/BTrack
58. Oliveira, Gouyon, Martins, Reis. "IBT: A Real-Time Tempo and Beat Tracking System." ISMIR 2010, 291–296.
59. Oliveira, Davies, Gouyon, Reis. "Beat Tracking for Multiple Applications: A Multi-Agent System Architecture With State Recovery." IEEE TASLP 20(10), 2012. [U]
60. Robertson, Stark, Plumbley. "Real-time Visual Beat Tracking using a Comb Filter Matrix." ICMC 2011, 617–620.
61. Brossier, Bello, Plumbley. "Real-time Temporal Segmentation of Note Objects in Music Signals." ICMC 2004, 458–461.
62. Böck, Widmer. "Maximum Filter Vibrato Suppression for Onset Detection." DAFx 2013.
63. Böck, Krebs, Schedl. "Evaluating the Online Capabilities of Onset Detection Methods." ISMIR 2012, 49–54.
64. tnibler/beattracker, GitHub README. [U, not peer-reviewed]
