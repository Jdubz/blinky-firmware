# Pattern recognition beyond kicks and snares: the literature record (2026-12-03)

The verified evidence behind `PATTERN_RECOGNITION_RESEARCH_2026_12.md` (the summary). It extends `COUPLED_RHYTHM_LITERATURE_2026_12.md`, which covered joint tempo/beat/pattern models, drums with beats, agreement and reliability, repetition and expectation, and embedded trackers. Those sources are not repeated; where a new source changes how one of them reads, that is said. The owner's question (2026-12-03): beyond kicks, snares and bass energy, what can a real-time listener use to identify, track and predict musical patterns, and what is the state of the art? About 90 sources were read for it, in six areas (sections 1–6); section 7 lists what could not be read.

**How each source was read** (the record's convention):
- **[V]** read in the paper itself.
- **[V-pre]** read in an author preprint, arXiv HTML, thesis or companion page.
- **[V-site]** read on an official project or documentation page.
- **[U]** abstract or secondary summary only; treat as unverified.
- *derived*: our own arithmetic from published parameters, not a published number.

Numbers are copied as printed. Where a number is only in a figure, that is said. Several PDFs were read through a plain-text extraction; where a table's row labels were lost, the entry says so.

**The headline:**
- **Pattern evidence on EDM comes mostly from the low band and from repetition.** The best published downbeat cue on breakbeat EDM is a low-band onset function (Hockman 2012: 72.8% alone, 83.4% with priors, tuning set). Chroma and bass pitch add downbeat information on pop (Durand 2017), not shown on loop-based EDM.
- **No published detector of sidechain pumping exists**, and no published real-time music-structure (novelty, recurrence) tracker was found. Both would be our own measurements.
- **Causal neural tracking jumped in November 2026.** Beat This! Live (ISMIR 2026) reaches GTZAN beat F 86.7 and downbeat F 74.1 at 23 ms latency, against BeatNet+ 80.6 / 56.5 and offline Beat This! 89.1 / 78.3. It is a desktop-class transformer: a teacher for us. A 30 k-parameter TCN is S3-sized; nothing neural fits the nRF52840's budget.
- **Prediction-of-continuation evaluation exists in MIR** (MIREX Patterns for Prediction, 2019), and its findings support T3 as defined: pattern-repetition models are the natural baseline, and accuracy falls with distance into the future.

---

## 1. Rhythmic evidence beyond kicks and snares

### 1.1 Tatum and band-wise accent

**Seppänen, Eronen & Hiipakka, "Joint Beat & Tatum Tracking from Music Signals", ISMIR 2006.** [V]
- Four-band accent filterbank (0–190, 190–750, 750–3000 Hz, 3–12 kHz). Per band: power, 10 Hz low-pass, decimation to **125 Hz**, log, a half-wave-rectified difference mixed 0.8/0.2 with power. Per-band ACF over 512 samples (4.1 s), a DCT periodicity summary, beat and tatum periods chosen jointly with priors favouring beat/tatum ratios 2, 4, 6, 8.
- Causal, fixed-point, ran on S60 phones: 2.3 Mcycles/s on a 1.86 GHz Pentium M (Klapuri 420), 13% of a 220 MHz ARM9.
- 192 songs (11% electronic/dance): beat "correct" 60% (continuity) / 64% (individual), against Klapuri 66/72.
- **Tatum accuracy was never evaluated**, despite the title.
- Closest published analogue to our front end (band accents at 125 Hz).

**Durand, Bello, David & Richard, "Robust downbeat tracking using an ensemble of convolutional networks", IEEE/ACM TASLP 25(1), 2017.** [V-pre, arXiv 1605.08396] (also in §2)
- Includes a 3-band onset feature (0–150, 150–500, 500–11025 Hz). Mean downbeat F over 1511 tracks in 9 sets: onset-function network 57.0; chroma 61.1; onset + chroma 69.9; + bass 71.5; all four 72.6. Offline.

**Hockman, Davies & Fujinaga, "One in the Jungle: Downbeat Detection in Hardcore, Jungle, and Drum and Bass", ISMIR 2012, 169–174.** [V]
- Low-frequency onset function: complex spectral difference over the lowest 5 of 40 ERB bands, 11.6 ms. Plus beat-time emphasis (×1.3) and an SVR "likely downbeat" curve trained on 29 classic breakbeats; dynamic-programming decoding (offline).
- Tuning set (30 excerpts), downbeat accuracy: low-band onset function alone **72.8%**; + beat emphasis 79.3%; + SVR 79.9%; all three **83.4%**.
- Test set (206 excerpts): **74.7%** against about 51.3 and 29.3 for the two general-purpose baselines (row labels lost in extraction; assigned by the paper's listed order).
- Tolerance 1/16 note. Stated failures: downbeats on beat 3 (breakbeat phrases restart on 1 and 3); beats 2 and 4 chosen because snares are loud. Likely weaker outside breakbeat music.

### 1.2 Bar patterns and their descriptors

**Dixon, Gouyon & Widmer, "Towards Characterisation of Music via Rhythmic Patterns", ISMIR 2004.** [V]
- **Our epoch fold plus slot cache, published.** RMS envelope at 72 samples per bar (48–144 equally good). Each next bar start found within ±5% by correlation against the sum of all previous bars. k-means (k = 4) over a piece's bars; the largest cluster's centroid is "the" pattern.
- Ballroom (698 clips, 8 classes): the pattern alone up to 50% (chance 16%); with derived features and tempo 96% (95.1% without the pattern).
- Derived per-bar features: a syncopation factor (off-beat 8ths against on-beat 8ths) and a swing factor from the two highest peaks of a quarter-note comb correlation.
- Limits: first bar corrected by hand; percussion-poor patterns (waltz) showed no regularity; many patterns trivial (one peak per quarter).

**Pohle, Schnitzer, Schedl, Knees & Widmer, "On Rhythm and General Music Similarity", ISMIR 2009, 525–530.** [V]
- Onset Patterns: 85 cent-scale bands, 15.5 ms frames, subtract the mean of the last 0.25 s and half-wave rectify (causal), log, 38 bands, FFT over 2.63 s segments into 25 log-periodicity bins.
- Ballroom 1-NN: OP 86.7% against Fluctuation Patterns 75.0%.
- **The best variant averaged over bands** (kept only the 0th DCT coefficient across frequency): more bands did not help similarity.

**Holzapfel, Flexer & Widmer, SMC 2011** [V] and **Holzapfel & Stylianou, ICASSP 2009** [V]
- Scale-transform rhythm descriptors (ACF of onset strength over 8 s, Mellin transform) are tempo-invariant: Cretan dances 77.4% against 55.0%. Tempo-sensitive descriptors win where within-class tempo varies little (Ballroom OP 88.4 vs STM 84.1), as in EDM. Our tempo-folded slots already give the invariance.

**Peeters, "Rhythm Classification Using Spectral Rhythm Patterns", ISMIR 2005, 644–647.** [V] DFT/ACF of an onset function normalised by ground-truth tempo at 18 ratios: 90.4% with tempo, 81% without. The 7 most informative ratios: 1/3, 2/3, 1, 2, 3, 3.75, 4.

**Witek, Clarke, Wallentin, Kringelbach & Vuust, "Syncopation, Body-Movement and Pleasure in Groove Music", PLoS ONE 9(4):e94446, 2014.** [V] 50 two-bar breaks at 120 BPM, a weighted Longuet-Higgins & Lee syncopation index (0–81): inverted-U relation with wanting to move (quadratic R² .347) and pleasure (.427). A per-bar descriptor of feel; no evidence for tracking.

### 1.3 Microtiming and swing

| Source | Material | What was measured | Magnitude | Read |
|---|---|---|---|---|
| Dittmar, Pfleiderer & Müller, ISMIR 2015, 271–277 | jazz ride cymbal, 42 excerpts | swing ratio from picked onsets vs from a log-lag ACF matched to prototypes | onsets: correlation with truth **0.66**; log-lag ACF **≈ 0.9**. Swing ratio 2.5 at 150 BPM → 1.5 at 250 BPM | [V] |
| Fuentes et al., ISMIR 2019, 251–258 | Afro-Latin (candombe) | CRF over beat position, beat length and a 16th microtiming vector | search ranges up to 0.04–0.08 of the beat (≈ 18–40 ms); beat F1 95.7%; best microtiming change probability 0.001 (profiles change very slowly); offline (BiGRU) | [V] |
| Senn, Kilchenmann, von Georgi & Bullerjahn, Front. Psychol. 7:1487, 2016 | expert funk and swing drumming | timing deviation; groove ratings | 0.026 beats (≈ 15.6 ms) funk at 100 BPM, 0.068 (≈ 27.2 ms) swing at 150 BPM; quantized and performed versions rated the same (N = 159) | [V] |
| Danielsen et al., Popular Music 42(1):20–41, 2023 | producer interviews, five groove genres | swing settings | a duo's Ableton swing 22–40% (≈ 9–16 ms of off-16th delay at 124 BPM, *derived*, assuming a linear map to the 16th-triplet); techno producers describe strict grids | [V], interviews |
| Davies, Madison, Silva & Gouyon, Music Perception 2013; Frühauf, Kopiez & Platz, Musicae Scientiae 2013 | short rhythms | groove ratings vs microtiming | microtiming lowers or does not raise groove | [U] (via Senn) |

- **No peer-reviewed swing measurement exists for garage, amapiano or afrobeat** that the search found. Producer guides put garage swing near 40 ms (not peer-reviewed).
- **What transfers:** estimate swing in the periodicity domain (Dittmar), as a per-track constant (Fuentes' slow change). Typical swing (≈ 9–40 ms) is 1–2.5 frames at 62.5 fps and stays inside a 16th slot at 133 BPM (≈ 113 ms, *derived*); triplet swing moves the off-16th a third of a slot.

### 1.4 Sidechain pumping

- **No peer-reviewed detector of sidechain compression or kick-keyed ducking was found.**
- **Brøvig-Hanssen, Sandvik & Aareskjold-Drecker, "Dynamic Range Processing and Its Influence on Perceived Timing in Electronic Dance Music", Music Theory Online 26(2), 2020.** [V] Qualitative: kick-keyed pumping in named tracks; bass and pad choked on each downbeat by kick and snare triggers; sidechaining pushes perceived onsets "some number of milliseconds" late. No ms, dB or time constants.
- **Xu, Dai, Goudet & Wang, "Acoustic Overspecification in EDM Taxonomy", arXiv 2509.11474 (2026 v2).** [V-pre, not peer-reviewed] Defines a "sidechain pumping proxy" in the text (negative correlation of kick-band and synth envelopes); the released code computes something else (full-band RMS autocorrelation at the beat lag). No evaluation of the feature alone.
- **So the low-band envelope as kick or bar evidence is unvalidated.** We have kick truth to measure it.

## 2. Non-percussive evidence for bar and phrase position

### 2.1 Harmonic rhythm (chord change)

**Goto & Muraoka, "Real-time beat tracking for drumless audio signals: Chord change detection for musical decisions", Speech Communication 27:311–335, 1999.** [V]
- **Causal, and no chord names.** Per beat or 8th strip of an FFT (1024 points at 11.025 kHz, 10.77 Hz bins), the strip's spectrum is summed into a histogram; peaks between 10 Hz and 1 kHz are kept, normalised against a decaying recent maximum, and held through silences. The chord-change score is the positive peak difference between adjacent strips (0–1).
- Bar phase from **leaky per-position integrators**: tendH(n) = 0.99·tendH(n−2) + 0.2·CQ(n) (half bar), tendM(n) = 0.99·tendM(n−4) + 0.2·CQ(n) (bar); a jump above 0.3 / 0.2 sets the phase.
- Synthetic: score 0.73 ± 0.22 at chord changes, 0.01 ± 0.02 without.
- 40 drumless pop songs: beat 35/40, half bar 34/35, bar 32/34; mean time to lock the bar 20.7 s (3.4–42.6 s).
- **Ablation:** without the chord-change score the bar level was right in 0 of 40 songs; with it alone 18; with both cues 32.
- Fails on songs whose chords change every beat or every other beat. Drumless pop, 61–120 BPM; not tested on EDM.

**Papadopoulos & Peeters, "Joint Estimation of Chords and Downbeats From an Audio Signal", IEEE TASLP 19(1):138–152, 2011.** [V-pre]
- HMM over chord × bar position on beat-synchronous chroma; offline Viterbi; 162 Beatles songs.
- Downbeat F 0.89 (true beats) / 0.76–0.79 (estimated beats), against 0.72 for an earlier method. **Scores zero on songs with many half-bar chord changes: the downbeat lands on beat 3.**

**Peeters & Papadopoulos, "Simultaneous Beat and Downbeat-Tracking Using a Probabilistic Framework", IEEE TASLP 19(6):1754–1769, 2011.** [V-pre]
- Chroma variation plus spectral balance (high/low energy split at 150 Hz). The high/low ratio was larger on beats 2 and 4 than on 1 and 3 in 135 of 156 pop/rock titles (the kick/snare assumption).
- Downbeat F, chroma only → with spectral balance: PopRock 0.68 → 0.74, RWC-Pop 0.76 → 0.8, Jazz 0.46 → 0.47, Classical 0.35 → 0.34. Spectral balance alone "did not lead to good results". Offline.

**Durand, Bello, David & Richard, IEEE/ACM TASLP 25(1):72–85, 2017.** [V-pre]
- Features on a subdivision grid: chroma (36 bins/octave, 743 ms window), a **bass feature that is a raw spectrogram below 150 Hz (not pitch)**, a melodic CQT (392–3520 Hz) and a 3-band onset function.
- Mean downbeat F over 9 sets: onset 57.0; harmonic 61.0; both 69.9; + bass 71.5 (significant); all four 72.6. Removing the 80-state HMM costs 15.4 points (14 states come close).
- **A chroma-only heuristic is 8 points worse on Ballroom**, where "the harmonic-change assumption" fails; the authors say hardcore, jungle and dnb need adapted training. 12.5 s of compute per minute of audio.

**Mauch & Dixon, IEEE TASLP 18(6):1280–1289, 2010.** [V, tables lost in extraction] A DBN over bar position, key, chord and bass pitch class: chord changes most likely on beat 1, then beat 3. Modelling bar position, then bass, each improves chord segmentation significantly. Offline.

**Resolution on our front end** (*derived*): a semitone is 0.0595·f wide, so 62.5 Hz bins can't separate pitch classes below ≈ 1050 Hz and the onset STFT's 31.25 Hz bins not below ≈ 525 Hz. Chroma and bass-note pitch need a longer window. Goto's score needs only "did the dominant peaks move", not pitch. No paper on low-resolution chroma was found.

### 2.2 Bass-line pitch

- **Durand 2017** is the only quantified bar-position use of bass found: +1.6 F over harmonic + onset, from low-frequency energy patterns, not pitch.
- Ryynänen & Klapuri, CMJ 32(3):72–86, 2008 [U]: bass transcription F ≈ 51% (thesis abstract snippet); not tied to bar position.
- **No paper uses bass-note changes (pitch) for bar position on audio.**

### 2.3 Repetition, melody, timbre and crashes

- **Jiang et al. 2022** (§3.2): melody alone is weak even one level above the bar (F1 0.74 vs 0.98 with all parts).
  - **Crash cymbals** (their Table 4, pop MIDI): at all downbeats the top hypermetric level is 7.02%; at downbeats with a crash it is 22.38%, **about 3× the base rate**. No audio or EDM measurement was found.
- **Rocha, Bogaards & Honingh, "Segmentation and Timbre Similarity in Electronic Dance Music", SMC 2013, 754–761.** [V]
  - Beat-synchronous cepstral self-similarity and a ≈ 30 s novelty kernel, then rules that snap boundaries to downbeats with a pull toward bar 8 and 16.
  - 35 EDM tracks, boundary F at 0.5 s / 3 s: with the rules 51.67 / 69.38; without 41.63 / 73.80.
  - Fills come just before boundaries and fool timbre novelty; the boundary is the next downbeat. **Producers increasingly add one extra bar at the end of some segments.**

### 2.4 EDM events: drop, build-up, breakdown

**Yadati, Larson, Liem & Hanjalic, "Detecting Drops in Electronic Dance Music", ISMIR 2014, 143–148.** [V]
- Chroma-based segmentation; boundaries classified by an SVM on MFCC, spectral and rhythm features. 100 tracks (dubstep, electro, house), 190 drops.
- Segmentation alone: mean distance to the drop 2.5 s; < 8% of drops missed. Drop F1 0.61 at 3 s, 0.71 at 15 s. Offline.

**Yadati et al., "Detecting Socially Significant Music Events Using Temporally Noisy Labels", IEEE TMM 20(9):2526–2540, 2018.** [V]
- 500 tracks; 640 drops, 760 build-ups, 550 breaks. A break is "usually marked by the removal of the bass drum"; a drop is where the "full bassline is re-introduced".
- **80% of drops sit exactly on a structure boundary** (build-ups 56%, breaks 60%).
- Detector F+: drop 73.7, break 74.4, build-up 70.2; absolute error 2.8–3.4 s; a random-boundary baseline 5.9. Build-ups are the hardest to place, even for people.

**Vande Veire & De Bie, EURASIP JASMP 2018:13.** [V] (full text read by a second reader; §3.4 has the abstract-level summary)
- Assumes 160–190 BPM, strict 4/4, phrases a multiple of 8 bars.
- **Downbeats: per-beat logistic regression 75.4% right; summed over the whole song 95.3% (43 songs) and 98.1% (220 hold-out).** madmom's bar tracker 87.5%.
- Structure: two self-similarity matrices (13 MFCCs; RMS) on half-beat frames, 4-bar checkerboard kernels, geometric mean; peaks snapped to downbeats and to a subset 8 bars apart; peaks 1–2 bars before a stronger one (fills) suppressed. 95.3% structurally correct, 94.3% hold-out.
- **Phrase regularity:** of 160 dnb songs, 4 broke "all boundaries at multiples of 8 bars", and 3 had the wrong 8-bar offset. A low-to-high RMS segment change matched the drop in 82.4% of songs.

**Zehren, Alunno & Bientinesi, "Automatic Detection of Cue Points for DJ Mixing", arXiv 2007.08411 (CMJ 46(3), 2022, not read).** [V-pre]
- 134 EDM tracks. Novelty on a 4-bar grid over kick/snare/hat, loudness and pitch-class features synced to beats 1 and 3. **They could not use downbeats because downbeats are hard to tell from beat 3 in EDM.**
- Precision 86%, recall 49% at 0.5 s. Misses of an "every period" rule: 45% wrong period, **36% tracks without a strict 4-bar period**, 18% annotation errors.

### 2.5 How regular EDM phrasing is

| Source | Data | Finding | Read |
|---|---|---|---|
| Vande Veire & De Bie 2018 | 160 dnb songs | 156 had every boundary at a multiple of 8 bars | [V] |
| Argüello, Lanzendörfer & Wattenhofer, ISMIR 2024 (EDM-CUE) | 4,710 tracks, 21,461 DJ cue points | "a majority" follow 16-bar phrasing, then 8; other lengths "irregular", and DJs often cue at their start. Figure only. A 2026 student preprint says the set is ≈ 90.5% dnb/jungle (unverified) | [V] |
| Kim, Choi, Sacks, Yang & Nam, ISMIR 2020 | 1,557 DJ mixes, 20,765 transitions, mostly house and trance | transition lengths peak every 32 beats (figure); DJs agree on a track's cue point within 1 bar 40.4%, within 8 bars 73.6% | [V-pre] |
| Nieto et al., "The Harmonix Set", ISMIR 2019 | 912 tracks, pop/EDM-heavy | 81.1% of segments start on a downbeat, 10% on beat 4 (count-ins); the segment-length peak ≈ 15 s = 8 bars at 128 BPM (figure) | [V] |
| Rocha et al. 2013; Zehren et al. 2020 | EDM | extra bars at segment ends; 36% of an every-4-bars rule's misses are tracks with no strict 4-bar period | [V], [V-pre] |
| Butler, *Unlocking the Groove*, 2006 | book | hypermeter and multi-bar patterns (pp. 184–201); no statistics | [U] (via a review) |

**So:** 8- and 16-bar grids hold on most EDM, very strictly on dnb, with real exceptions (extra bars, irregular sections). A bar counter mod 8/16, re-phased by a texture or energy novelty within a bar of a downbeat, is supported in spirit (Vande Veire, Rocha), but no causal version is published.

**Beat 1 vs beat 3 is the recurring failure** in every dance-music bar finder read: Papadopoulos 2011, Hockman 2012, Zehren 2020. For pattern prediction it is mostly benign: a pattern folded at the tracker's own phase predicts the same events whichever beat it calls 1 (patterns fold the same at any period multiple, owner 2026-11-30). It matters only where a prior names bar positions, such as the owner's guidance that important snares fall on beat 3.

## 3. Structure, repetition and downbeats

### 3.1 Downbeat tracking, online and offline

| System | Causal? | Downbeat F (GTZAN unless said) | Size / cost | Read |
|---|---|---|---|---|
| **Beat This! Live** (Juhász, Widmer & Schlüter, ISMIR 2026, arXiv 2611.34277, 25 Nov 2026) | yes: causal conv and attention, sliding window 256–512 frames at 50 fps; labels shifted 1 frame earlier | **72.8–74.1** (beat 86.1–86.7) at 23 ms latency; a "Zero" variant 72.2 at −17 ms | RTF 0.05–0.08 on one desktop thread; parameter counts not stated (offline small ≈ 2 M, large ≈ 20 M) | [V-pre] (abstract checked separately) |
| BeatNet+ (2024) | yes | 56.5 | — | via the table above |
| BEAST (2024) | 46 ms | 46.8 | 7.5 M | [V-pre] |
| Beat This! (2024) | no | 78.3 (small 77.2); HJDB 96.6, Ballroom 95.3 | 20 M / 2 M | [V-pre] |
| Böck & Davies, ISMIR 2020, 574–582 (multi-task TCN) | no (≈ 40 s two-sided context) | 0.672; Ballroom 0.916 | 116,302 parameters | [V] |
| Zhao, Xia & Wang, "Beat Transformer", ISMIR 2022 | no | 0.714 (0.686 without demixing) | 9.29 M | [V-pre] |
| Krebs, Böck, Dorfer & Widmer, ISMIR 2016, 129–135 | no (bidirectional GRU, once per beat) | mean over 7 sets 77.3 with detected beats, 90.4 with annotated beats | ≈ 44 k (rhythm net) + 19 k (harmonic net) | [V] |
| Fuentes, McFee, Crayencour, Essid & Bello, ISMIR 2018, 106–112 | no (BiGRU) | mean 82.4–82.8 (leave one dataset out) | — | [V] |
| Kim & Nam, "All-in-one", WASPAA 2023 | no (demixing, ≈ 41–82 s fields) | Harmonix .915 (46 k-parameter small model .901) | 300 k | [V-pre] |

**What these papers found, in the authors' numbers:**
- **Beat This! Live** (the first causal tracker near offline quality):
  - Making Beat This! small causal costs beat 88.8 → 87.9 and downbeat 77.2 → 73.4 (offline post-processing); causal attention is what hurts.
  - Online, downbeat F after 10 s / 20 s / 30 s of warm-up: 75.4 / 77.2 / 77.1 (validation). **A 5.1 s window does as well as 10 s.**
  - Label shift: 1 frame best (76.5), 5 frames worse than none (73.8). Predicting far ahead hurts.
  - Per genre (downbeat, Live vs BeatNet+): disco 90.5 vs 80.9, pop 89.0 vs 70.9, reggae 59.9 vs 36.6. GTZAN has no EDM class.
  - Not yet a real-time implementation; the centred STFT adds ≈ 23 ms of hidden lookahead; downbeat CMLt 65.2 vs 71.4 offline.
- **Krebs et al. 2016:** most downbeat errors are inherited from the beat tracker (double-tempo taps) and wrong meter; "phase errors are relatively rare". A bar DBN adds 3.6–5.4 over a threshold.
- **Fuentes et al. 2018:** the bar DBN adds 2.7–6.6; **16 tatum slots per bar** work as well as beats for a CRNN; encoding bar position as an explicit class has "no impact".
- **Böck & Davies 2020:** more than ≈ 40 s of context, larger kernels or more layers did not help. Chroma-based systems do better on pop, where bars follow chords, and **worse where bars are defined by rhythm**.
- **Demixing helps downbeats more than beats** (Beat Transformer; All-in-one).

### 3.2 Structure analysis

**Nieto, Mysore, Wang, Smith, Schlüter, Grill & McFee, "Audio-Based Music Structure Analysis: Current Trends, Open Challenges, and Applications", TISMIR 3(1):246–263, 2020.** [V, first part]
- Best MIREX boundary F at 0.5 s / 3 s: MIREX 2009 56.42 / 70.35; SALAMI subset 54.09 / 68.94. Human agreement ≈ 90%.
- **Causal structure analysis is an open problem:** "It remains to be seen how similarly identified segments could be labeled in real-time, causal ... scenarios."

**Hao et al., "SongFormer", arXiv 2510.02797, 2025.** [V-pre, preprint] Harmonix: HR.5F 0.703, HR3F 0.784 (All-in-one re-evaluated 0.596 / 0.730). Offline, 30–420 s windows of foundation-model embeddings.

**Sajeer, Patel, Chung & Bae, "EDMFormer", arXiv 2603.08759, 2026.** [V-pre, student preprint, not peer-reviewed] EDM-98 (98 tracks; intro/build-up/drop/breakdown/outro): HR@0.5 0.616, HR@3 0.635. Generic models mislabel EDM sections and miss drops. Offline.

**Jiang, Chin, Zhang & Xia, "Learning Hierarchical Metrical Structure Beyond Measures", ISMIR 2022.** [V-pre] Symbolic, non-causal TCN + CRF with a two-bar hypermeter prior. RWC-POP F1 by level above the bar: 0.985 / 0.956 / 0.888 / 0.685 (L1–L4); rule-based 0.923 / 0.843 / 0.749 / 0.519. Out of distribution L4 0.493. **A regularity prior on phrase grouping beats rules, and accuracy falls with each level up.**

### 3.3 Streaming self-similarity and loops

- **No peer-reviewed causal audio method for structure segmentation or novelty was found** (Nieto 2020 lists it as open). This confirms the earlier record's finding.
- **Rafii & Pardo, "Online REPET-SIM for Real-Time Speech Enhancement", ICASSP 2013, 848–852.** [V] The only streaming self-similarity algorithm found: per frame, cosine similarity against a buffer of past frames, the median of the k = 20 most similar frames as the "repeating" model. Buffer 2 s; speech only. A 2 s buffer barely holds one bar at 128 BPM; bar-level use needs bar vectors over many bars (our inference).
- **Rafii & Pardo, REPET, IEEE TASLP 21(1):71–82, 2013.** [U, project page] Repeating period from the beat spectrum; assumes a stable periodic background.
- **Smith, Kawasaki & Goto, "Unmixer", ISMIR 2019, 824–831.** [V] Bars cut at downbeats, stacked into a frequency × within-bar time × bar tensor, non-negative Tucker decomposition into sound templates, within-bar rhythm templates and a loop layout across bars. That is a slot cache with timbre, offline (5–10 min per song), 7 synthetic test pieces. The 2018 version produced redundant loops (A and A+B).
- **López-Serrano, Dittmar & Müller, CMMR 2017 (drum breaks).** [U, companion page] Failure: bass locked to the kick keeps the score high after a break ends, the same confusion as our bass events.

### 3.4 Downbeats and phrases in EDM

- **Hockman et al. 2012** (§1.1): style-specific downbeats on jungle/dnb 74.7% against 29–51% for general trackers and commercial software; the authors conclude downbeat detection should be style-specific.
- **Vande Veire & De Bie 2018** (full entry in §2.4, [V]): on 220 dnb songs, beats 98.2%, downbeats 98.1% (per-beat evidence summed over the song), structure 94.3%. The downbeat classifier is "significantly worse on other EDM sub-genres" (author's summary [U]). Offline.
- Kihlborg, Holzapfel & Schlüter, "Explore This!", ISMIR 2026, arXiv 2610.14817. [U] A learned tatum grid with differentiable bar-pointer-like grouping; numbers and causality not seen.

## 4. Pattern and expectation models

### 4.1 Patterns inside bar-pointer trackers

**Holzapfel, Krebs & Srinivasamurthy, "Tracking the 'odd': meter inference in a culturally diverse music corpus", ISMIR 2014, 425–430, with the authors' errata.** [V]
- Bar-pointer HMM over bar position, tempo and pattern; pattern switches only at bar lines; a two-band onset feature (below and above 250 Hz); per-pattern GMMs at 64th resolution, patterns from k-means on z-normalised bars. Offline Viterbi. 270 pieces, 8 rhythm classes.
- **The errata reverse the paper:** with the transition-matrix bug fixed, **one pattern per class is as good as or better than two or three** (Aksak beat/downbeat F: R = 1 89.8 / 88.3; R = 2 87.8 / 81.6). One joint model over all classes loses downbeat F (Aksak 64.8), because a wrong class means a wrong bar length.

**Krebs, Korzeniowski, Grachten & Widmer, "Unsupervised Learning and Refinement of Rhythmic Patterns for Beat and Downbeat Tracking", EUSIPCO 2014, 611–615.** [V]
- Patterns learned by k-means on 64 bins × 2 bands, then Viterbi refinement. Needs beat and downbeat annotations, not style labels.
- Ballroom CMLt / AMLt / downbeat F: 8 style patterns 78.8 / 89.1 / 70.0; 8 k-means patterns refined 78.4 / 88.5 / 70.8, **unsupervised matches supervised**.
- Hainsworth (mixed genres): 3 patterns (one per meter) 49.3 / 72.9 / 34.4; 8 k-means patterns 67.4 / 81.8 / 43.0.
- With S1: **extra patterns pay only when they cover genuinely different rhythm families.** The number of patterns was "arbitrarily chosen".

Srinivasamurthy et al., ICASSP 2016 (section pointer for very long cycles). [U]

### 4.2 Rhythm similarity measures against human judgments

| Source | Measure | Correlation with listeners | Data | Read |
|---|---|---|---|---|
| Toussaint, Campbell & Brown, AAWM 1(2), 2011 | edit distance; swap distance | edit r = 0.766 (p = 0.017); **swap r = 0.34, not significant**; 8-pulse set edit 0.594 | 16 musicians, 6 and 9 rhythms | [V] |
| Beltran, Liu, Mohanchandra & Toussaint, ICPRAM 2013 | Mallows (earth mover's) on IOI histograms; statistical features; nPVI | Mallows 0.70; features −0.07; nPVI 0.24 (n.s.) | same sets | [V] |
| Gómez-Marín, Jordà & Herrera, ISMIR 2015, 666–672 | PAD / SAD (beat-position-weighted coincidence and syncopation distances) | Spearman 0.76 / 0.81 (plain coincidence 0.54); **beat 1 weighted ≈ 5× the other beats** (fitted in-sample); audio-loop pilot 0.80 / 0.75 | 21 subjects, 36 pairs | [V] |
| Toussaint, ISMIR 2004 | Hamming, swap, chronotonic, … | phylogenetic fit only, **"not the measurement of psychological similarity"** | 6 + 10 patterns | [V] |
| Post & Toussaint, Empirical Musicology Review 6(3), 2011 | edit distance | r = 0.87 / 0.76 | — | [U] |

All rest on tiny stimulus sets (6–9 rhythms).

### 4.3 Expectation and predictive models

**Cannon, "Expectancy-based rhythmic entrainment as continuous Bayesian inference" (PIPPET), PLoS Comp. Biol. 17(6):e1009025, 2021.** [V] (the earlier record had it at [U])
- Phase drifts, dφ = dt + σ dW; events are a point process with rate λ(φ) = λ₀ + Σᵢ λᵢ·N(φ; φᵢ, vᵢ). **The expectation template is a bar pattern**: per-slot strength λᵢ and timing precision 1/vᵢ.
- Causal Gaussian filter: between events μ̇ = 1 − Λ(μ̂ − μ), V̇ = σ² − Λ(V̂ − V), with Λ the expected event rate (the hazard); at an event, a jump to the posterior mixed over "which expected slot caused it, or background".
- **The absence of an expected event moves the estimate:** a missing strong hit is evidence. This fills the gap the earlier record found in Large & Jones (only events update their κ).
- State: 2 numbers (5 with tempo, PATIPPET). Cost linear in template peaks. mPIPPET: several streams (kick, snare, hats) over one phase.
- Simulations only; no fit to data. Unimodal (one hypothesis); template not learned; strong syncopation after silence breaks it.

**Vuust & Witek, Front. Psychol. 5:1111, 2014** [V] and **Vuust, Heggli, Friston & Kringelbach, Nat. Rev. Neurosci. 23:287–305, 2022** [V-pre]: conceptual. Meter is the prior and rhythm-meter mismatch the prediction error; repeated rhythm-section patterns build piece-specific ("veridical") expectations beside the general template. No algorithm, no numbers.

Sauvé & Pearce, Music Perception 2019 [U] (IDyOM with onset viewpoints as rhythm predictability). Deosdad-Díez & Marco-Pallarés, npj Sci. Learn. 10:59, 2025 [U] (IDyOM onset information content predicts tapping asynchrony).

### 4.4 Oscillator (resonance) models

- **Large, Herrera & Velasco, Front. Syst. Neurosci. 9:159, 2015.** [V] Coupled oscillator networks; behavioural: people tap the pulse even when the rhythm has no energy at it (syncopation level 4: 55% of trials synchronised vs 97% at level 0). No audio, no cost.
- **Tal et al., J. Neurosci. 37(26):6331–6341, 2017.** [V] MEG shows a 2 Hz response to syncopated patterns with no 2 Hz envelope energy ("missing pulse"); the authors note a time-delay model fits equally well.
- **Lambert, Weyde & Armstrong, ISMIR 2016, 60–66.** [V] Adaptive-frequency oscillators (16 instead of 192); synthetic stimuli only; box plots; no real-audio evaluation.
- **Lambert, Weyde & Armstrong, SMC 2015.** [V] Oscillator bank → LSTM predicting the onset function ahead: onset-prediction F 0.71–0.77 against detector onsets, horizon not recovered.
- **Large et al., Front. Comput. Neurosci. 17, 2023 (review).** [V, first part] No model's beat-tracking accuracy on real audio is given; cost not discussed.

**Oscillator models have no published beat-tracking accuracy on real music audio** (Lambert 2015's onset-prediction F is a different task). They add cost without evidence.

### 4.5 Learned drum-sequence models and pattern continuation

| Source | What it predicts | How evaluated | Next-bar accuracy reported? | Read |
|---|---|---|---|---|
| Gillick et al., GrooVAE, ICML 2019 | timing and velocity of a drum score (humanisation), infilling | timing MAE 18.47 ms vs 22.6 baseline; listening tests | no | [V-pre] |
| Makris et al., Neural Comput. & Appl. ~2019 | drums conditioned on bass, guitar, meter | per-bar feature distances | no | [V-pre] |
| Hutchings, DLM @ IJCNN 2017 | full kit from a kick line | perplexity 1.15; ratings | no | [V-pre] |
| Nuttall, Haki & Jordà, NIME 2021 | continuation (Transformer-XL, Groove MIDI) | listening tests | not seen | [U] |
| **Marxer & Purwins, IEEE/ACM TASLP 24(5):863–874, 2016** | **the next event and its timing, online from audio, from nothing** | adjusted Rand index (ARI) | **ENST drums: full chain ARI 39.2%** (expectation stage alone 43.2%; transcription 76.3%) | [V-pre] |

- **Marxer & Purwins:** onset detection → MFCCs → incremental clustering → a hierarchical n-gram (N ≤ 5) predicting the next symbol and inter-onset interval. On clean repetitive sequences it predicts perfectly after two repetitions; **skipped events (p ≥ 0.5) drop it to chance**. The authors: "lack of metrical analysis, making it especially sensitive to missed onsets". This is the published case for predicting in metrical slots (what the fold and S3 do), not event-to-event.
- **"Predict the next bar of drums" is not a standard benchmark:** none of the generative drum models reports it.

## 5. The bleeding edge (2020–2026): neural trackers, self-supervision, tiny models

### 5.1 Causal and streaming trackers

| System | Architecture | Causal? | GTZAN beat F / downbeat F | Size, cost | Read |
|---|---|---|---|---|---|
| BeatNet+ (Heydari & Duan, TISMIR 7(1):274–287, 2024) | CRNN (4 × LSTM-150) + two-level particle filter; an auxiliary loss makes it invariant to how much percussion is present | yes, 20 ms latency | **80.62 / 56.51** (BeatNet 75.44 / 46.69; 1D state space 76.47 / 42.57) | parameters not given; RTF 0.08 (desktop); ≈ 0.7 M MACs per 20 ms frame for the LSTMs *derived* | [V] |
| BEAST (Chang & Su, ICASSP 2024) | 9-layer streaming transformer, ≈ 7.5 M parameters, madmom forward decoding | 46–743 ms lookahead | 46 ms: 80.04 / 46.78; 743 ms: 83.65 / 52.54 | RTF 0.41 at 46 ms (i9) | [V-pre] |
| Beat This! (Foscarin, Schlüter & Widmer, ISMIR 2024) | frequency/time partial transformers + 6 transformer blocks; no DBN | no | **89.1 / 78.3**; small (2 M) 88.8 / 77.2; HJDB (breakbeat) 98.2 / 96.6 | 20 M; a 10× smaller model loses 0.3 beat F | [V-pre] |
| Böck, Davies & Knees, ISMIR 2019, 486–493 (TCN) | conv front end + 11-layer dilated TCN, 16 filters | no (two-sided dilations) | unseen GTZAN 0.843–0.847; HJDB 0.842 → 0.882 with in-domain tempo labels | **29,901 parameters**; ≈ 17 k MACs/frame TCN + ≈ 0.1 M front end *derived* | [V] |
| Beat This! Live (Juhász, Widmer & Schlüter, ISMIR 2026) | causal Beat This!, 5–10 s sliding attention | yes, 23 ms | **86.7 / 74.1** | RTF 0.05–0.08 on one desktop thread (§3.1) | [V-pre] |
| tnibler/beattracker (GitHub) | ≈ 18 k-parameter CNN + particle filter, trained on ≈ 90 h mostly EDM/pop | yes | qualitative only | ≈ 61 KB fp32; ESP32-S3 27 ms per 16 ms unoptimised (FFT 7 ms, no ESP-NN); STM32H523 10.8 ms | README, not peer-reviewed |

- **BeatNet+ cites BEAST's 46 ms downbeat F as 52.23; BEAST's own table says 46.78.** Baselines disagree between papers.
- **Before November 2026 online beat F sat near 80** (BeatNet+, BEAST; 700 ms of lookahead added 3.6). Beat This! Live (§3.1) closed most of the gap causally (86.7) with causal attention, a 5 s window and labels shifted one frame earlier, so the offline lead came mostly from model quality, not from lookahead.
- **Size matters little for beats:** 20 M vs 2 M is 89.1 vs 88.8; a 30 k TCN reaches 0.843.
- Reggae and jazz showed the largest beat-vs-downbeat gaps in BeatNet+ (attributed to syncopation and swing); no EDM split.

**Drum transcription and separation, real time or not:**
- Weber, Uhle, Müller & Lang, "Real-Time Automatic Drum Transcription Using Dynamic Few-Shot Learning", IEEE IS2 2024. [U] Ten classes; new classes learned from a few examples at test time. A 60 ms maximum delay is unverified.
- Mezza et al., "Toward Deep Drum Source Separation" (LarsNet), Pattern Recognition Letters 2024. [V-pre] Five U-Nets on a drum-only mix (not full music): kick nSDR 27.19 dB, snare 21.77 dB; RTF 0.15 on a Xeon. Teacher only.
- Martelloni, McPherson & Barthet, ISMIR 2023. [V-pre] Onset trigger then a tiny CNN on an 11.6 ms window; kick F falls to 0% on equipment it wasn't trained on. The architecture pattern (detect, then classify) is ours already.

### 5.2 Self-supervised and foundation representations

| Source | What | Rhythm result | Size | Read |
|---|---|---|---|---|
| Li et al., MERT, ICLR 2024 | self-supervised music encoder, frozen + MLP probe + DBN | GTZAN beat F1 88.3 (95 M), at a **20 ms** tolerance, not comparable with the usual 70 ms | 95 M / 330 M | [V-pre] |
| Gagneré, Essid & Peeters, ISMIR 2024 | contrastive pre-training with PLP peaks as free tatum anchors, 8,000 h | GTZAN F1 0.876 vs supervised 0.885–0.887; few-shot generalisation above ZeroNS | 19.1 M | [V] |
| Desblancs, Lostanlen & Hennequin, "Zero-Note Samba", IEEE/ACM TASLP 2023 | self-supervised synchrony of percussive and non-percussive stems | 1–10 songs of fine-tuning match a network supervised on 96 | needs a source separator | [U] |
| Quinton, ISMIR 2022 | equivariant (time-stretch) self-supervised tempo, 33 k-parameter TCN | **weakest on EDM**: GiantSteps Acc1 0.470 vs 0.730–0.836 supervised | 33 k | [V] |
| Buisson, McFee, Essid & Crayencour, ISMIR 2022 | beat-synchronous self-supervised embeddings for hierarchical structure | SALAMI upper level boundary F3 0.597, pairwise F 0.714 | small CNN; 5.9 s patches centred on each beat (non-causal) | [V] |
| Castellon, Donahue & Liang, ISMIR 2021 | Jukebox features for MIR | no beat or structure task | 5 B | [U] |
| Riou et al., PESTO, TISMIR 8(1), 2025 | equivariant self-supervised pitch | streaming, < 10 ms latency | ≈ 130 k | [U] |

All are teacher-only on our hardware except as architecture ideas (PESTO shows a self-supervised model can be tiny and streaming; it is pitch, not rhythm).

### 5.3 Tiny models on our class of chip

- **Banbury et al., "MicroNets", MLSys 2021.** [V] Latency is linear in operation count (0.95 < r² < 0.99). KWS on a Cortex-M4 at 180 MHz: DSCNN-S 7.1 Mops in 0.131 s; MicroNet-KWS-S 16.4 Mops, 53.2 KB SRAM, 0.250 s (≈ 54–66 Mops/s). Channel counts not divisible by 4 nearly double conv latency.
  - Scaled to the nRF52840 at 64 MHz: ≈ 19–23 Mops/s, so the plan's 0.2 ms per frame is ≈ 4–5 k operations *derived*. **No meaningful network fits the nRF52840's budget.**
- **Banbury et al., "MLPerf Tiny Benchmark", arXiv 2106.07597, 2021.** [V-pre] KWS reference DS-CNN 38.6 k parameters, 52.5 KB; latency in figures only.
- **Espressif ESP-NN README.** [V-site] ESP32-S3 int8 speed-ups over plain C: 1×1 conv 17.9–38.3×, depthwise 3×3 13.2×, fully connected 11×. Person detection 54 ms (2300 ms without ESP-NN).
- **Espressif ESP-SR benchmark (ESP32-S3).** [V-site] WakeNet9: 16 KB RAM + 324 KB PSRAM, **3.0 ms per 32 ms frame**; WakeNet10: 7.1 ms (22.6% of a core). An always-on audio network fits beside a pipeline on this chip.

### 5.4 Distillation

- **Schmid et al., DCASE 2024 low-complexity task (arXiv 2405.10018).** [V-pre] Limits 128 kB of parameters and 30 M MACs per second of audio, "modeled after Cortex-M4 devices". **All six top teams distilled** (mostly from PaSST); distillation matters most when labels are scarce.
- **Schmid, Koutini & Widmer, ICASSP 2023.** [V-pre] Transformer-to-CNN: MobileNetV3 AudioSet mAP 0.401 → 0.458 with distillation; keep some label loss.
- **Daud, "Compact Neural Networks for Beat and Downbeat Tracking via Knowledge Distillation", MSc thesis, JKU Linz, 2026.** [V-pre] Teacher Beat This!; 3.1–3.7 M non-causal students gain on beats but none beats Beat This! small; downbeat gains limited.

### 5.5 Test-time adaptation

- **Shao et al., arXiv 2507.15523, 2025.** [V-pre] TENT made SpeechCommands error **worse** under noise (57.53% → 79.20%); CoNMix helped but needs the whole test set (not streaming).
- **No test-time adaptation for beat, onset or drum detection was found.** The nearest is Weber 2024's few-shot prototypes, a non-gradient, per-track adaptation, which is what our anchored normalisation already is (`SNARE_DETECTION_RESEARCH_2026_12.md` §8).

## 6. How others evaluate prediction, not only detection

**Janssen, Collins & Ren, "Algorithmic Ability to Predict the Musical Future: Datasets and Evaluation", ISMIR 2019, 208–215 (MIREX Patterns for Prediction).** [V]
- Task: given a prime of about 35 s (symbolic or audio, from MIDI), predict the next 10 quarter-note beats. Two forms: **explicit** (generate the continuation, scored against the true one) and **implicit** (pick the true continuation from a true/foil pair).
- Explicit score: notes as (onset, pitch) points; the largest match achievable under one translation vector, recall = (cp − 1)/(|P| − 1), precision = (cp − 1)/(|Q| − 1), F1, scored in steps of an 8th note from 2.0 beats on. **Translation-invariant**, so a continuation shifted in time still counts (the authors list this as a flaw).
- Results (figures only for the explicit task): about a third of a monophonic continuation and about half of a polyphonic one correctly predicted; **accuracy falls with distance into the continuation**. Implicit task: BachProb 0.85 (monophonic), 0.90 (polyphonic); 0.54 is above chance.
- Background they review: dynamic (in-piece) expectation is modelled by Markov models updated incrementally or by **pattern discovery: repeated patterns earlier in the piece predict later partial occurrences**. That is S3's section memory.
- What transfers to T3: (1) score predictions against the truth that follows, not detections; (2) report accuracy against how far ahead (1 cycle, 2, 4); (3) an implicit "which continuation is real" test needs a foil and was too easy with a Markov foil; (4) avoid translation invariance: T3's offset search is the same weakness, kept until D3 explained the offset.

**Davies & Böck, "Evaluating the Evaluation Measures for Beat Tracking", ISMIR 2014.** [V]
- 48 excerpts of 15 s, 22 listeners' ratings against each objective score.
- Measures that accept other metrical levels correlate better with listeners. With the default parameters, F-measure correlates 0.77 and Information Gain 0.85 (figure labels); the maximum, **0.89, is Continuity-T at a 9% tolerance** instead of the default 17.5%.
- Correlation peaks at **smaller tolerances than the defaults**: "true beat tracking performance is currently being over-estimated". The quoted 80% ceiling "may in fact be closer to 75%".
- Information Gain is the most robust to its parameter (histogram bins).

**mir_eval (Raffel et al., ISMIR 2014) documentation.** [V-site]
- Beats: F-measure window ±70 ms; Cemgil σ 40 ms; P-score 0.2; continuity 17.5% phase and period; Information Gain 41 bins; beats before 5 s trimmed by convention.
- Structure boundaries: hit rate within **0.5 s and 3 s** (Turnbull et al.), with the first and last boundary trimmed; median deviation; pairwise frame-clustering F (Levy & Sandler); normalised conditional entropy (Lukashevich).

**What the field does not have:** no standard metric for "predict the next bar's drum events from audio" was found. Pattern prediction is evaluated in symbolic generation (§4) and in MIREX P4P. T3 (next-cycle kick F at ±50 ms, at the tracker's own period and phase) is our own, and closest to P4P's explicit task.

## 7. What could not be read

Fetches failed or only abstracts were reachable for: Fuentes et al. ICASSP 2019 (structure-informed downbeats; still abstract only); Krebs' 2016 PhD thesis; Srinivasamurthy ICASSP 2016 and thesis; Post & Toussaint 2011; Gómez-Marín et al. JNMR 2020; Nuttall et al. NIME 2021; Haki et al. AIMC 2022 (real-time drum accompaniment); Sauvé & Pearce 2019; Ryynänen & Klapuri 2008; Rafii & Pardo TASLP 2013; Smith & Goto ICASSP 2018; Grill & Schlüter 2015; Serrà et al. 2014; McFee & Ellis 2014; Paulus, Müller & Klapuri 2010; Holzapfel & Stylianou TASLP 2011; Peeters TASLP 2011; Esparza et al. 2015; Davies et al. 2013 and Frühauf et al. 2013 (microtiming and groove); Dittmar et al. JNMR 2018; Seppänen WASPAA 2001; Zero-Note Samba (full text); Weber et al. 2024 (full text); Buisson et al. TASLP 2024; MCUNet; Schwarz & Fourer 2018; Butler 2006. Their numbers appear here only as [U] evidence (Ryynänen & Klapuri's 51% in §2.2, Post & Toussaint's r in §4.2), never as a basis for a recommendation.

## References

**Rhythmic evidence (§1)**
1. Seppänen, Eronen, Hiipakka. "Joint Beat & Tatum Tracking from Music Signals." ISMIR 2006. https://archives.ismir.net/ismir2006/paper/000083.pdf
2. Durand, Bello, David, Richard. "Robust Downbeat Tracking Using an Ensemble of Convolutional Networks." IEEE/ACM TASLP 25(1):72–85, 2017. https://arxiv.org/abs/1605.08396
3. Hockman, Davies, Fujinaga. "One in the Jungle: Downbeat Detection in Hardcore, Jungle, and Drum and Bass." ISMIR 2012, 169–174. https://archives.ismir.net/ismir2012/paper/000169.pdf
4. Dixon, Gouyon, Widmer. "Towards Characterisation of Music via Rhythmic Patterns." ISMIR 2004.
5. Pohle, Schnitzer, Schedl, Knees, Widmer. "On Rhythm and General Music Similarity." ISMIR 2009, 525–530.
6. Holzapfel, Flexer, Widmer. "Improving Tempo-Sensitive and Tempo-Robust Descriptors for Rhythmic Similarity." SMC 2011.
7. Holzapfel, Stylianou. "A Scale Transform Based Method for Rhythmic Similarity of Music." ICASSP 2009.
8. Peeters. "Rhythm Classification Using Spectral Rhythm Patterns." ISMIR 2005, 644–647.
9. Witek, Clarke, Wallentin, Kringelbach, Vuust. "Syncopation, Body-Movement and Pleasure in Groove Music." PLoS ONE 9(4):e94446, 2014.
10. Dittmar, Pfleiderer, Müller. "Automated Estimation of Ride Cymbal Swing Ratios in Jazz Recordings." ISMIR 2015, 271–277.
11. Fuentes, Maia, Rocamora, Biscainho, Crayencour, Essid, Bello. "Tracking Beats and Microtiming in Afro-Latin American Music Using Conditional Random Fields and Deep Learning." ISMIR 2019, 251–258.
12. Senn, Kilchenmann, von Georgi, Bullerjahn. "The Effect of Expert Performance Microtiming on Listeners' Experience of Groove in Swing or Funk Music." Front. Psychol. 7:1487, 2016.
13. Danielsen et al. "Shaping Rhythm: Timing and Sound in Five Groove-Based Genres." Popular Music 42(1):20–41, 2023.
14. Brøvig-Hanssen, Sandvik, Aareskjold-Drecker. "Dynamic Range Processing and Its Influence on Perceived Timing in Electronic Dance Music." Music Theory Online 26(2), 2020.
15. Xu, Dai, Goudet, Wang. "Acoustic Overspecification in EDM Taxonomy." arXiv 2509.11474 (preprint).

**Non-percussive evidence (§2)**
16. Goto, Muraoka. "Real-Time Beat Tracking for Drumless Audio Signals: Chord Change Detection for Musical Decisions." Speech Communication 27:311–335, 1999.
17. Papadopoulos, Peeters. "Joint Estimation of Chords and Downbeats From an Audio Signal." IEEE TASLP 19(1):138–152, 2011.
18. Peeters, Papadopoulos. "Simultaneous Beat and Downbeat-Tracking Using a Probabilistic Framework." IEEE TASLP 19(6):1754–1769, 2011.
19. Mauch, Dixon. "Simultaneous Estimation of Chords and Musical Context From Audio." IEEE TASLP 18(6):1280–1289, 2010.
20. Ryynänen, Klapuri. "Automatic Transcription of Melody, Bass Line, and Chords in Polyphonic Music." CMJ 32(3):72–86, 2008. [U]
21. Rocha, Bogaards, Honingh. "Segmentation and Timbre Similarity in Electronic Dance Music." SMC 2013, 754–761.
22. Yadati, Larson, Liem, Hanjalic. "Detecting Drops in Electronic Dance Music: Content Based Approaches to a Socially Significant Music Event." ISMIR 2014, 143–148.
23. Yadati, Larson, Liem, Hanjalic. "Detecting Socially Significant Music Events Using Temporally Noisy Labels." IEEE TMM 20(9):2526–2540, 2018.
24. Vande Veire, De Bie. "From Raw Audio to a Seamless Mix: Creating an Automated DJ System for Drum and Bass." EURASIP JASMP 2018:13.
25. Zehren, Alunno, Bientinesi. "Automatic Detection of Cue Points for DJ Mixing." arXiv 2007.08411, 2020.
26. Argüello, Lanzendörfer, Wattenhofer. "Cue Point Estimation Using Object Detection." ISMIR 2024.
27. Kim, Choi, Sacks, Yang, Nam. "A Computational Analysis of Real-World DJ Mixes Using Mix-to-Track Subsequence Alignment." ISMIR 2020, 764–770.
28. Nieto et al. "The Harmonix Set: Beats, Downbeats, and Functional Segment Annotations of Western Popular Music." ISMIR 2019.
29. Butler. *Unlocking the Groove.* Indiana University Press, 2006. [U]

**Structure, repetition, downbeats (§3)**
30. Juhász, Widmer, Schlüter. "Beat This! Live – Online Beat and Downbeat Tracking by Predicting the Future." ISMIR 2026. https://arxiv.org/abs/2611.34277
31. Chang, Su. "BEAST: Online Joint Beat and Downbeat Tracking Based on Streaming Transformer." ICASSP 2024, 396–400. https://arxiv.org/abs/2312.17156
32. Foscarin, Schlüter, Widmer. "Beat This! Accurate Beat Tracking Without DBN Postprocessing." ISMIR 2024. https://arxiv.org/abs/2407.21658
33. Böck, Davies. "Deconstruct, Analyse, Reconstruct: How to Improve Tempo, Beat, and Downbeat Estimation." ISMIR 2020, 574–582.
34. Zhao, Xia, Wang. "Beat Transformer: Demixed Beat and Downbeat Tracking with Dilated Self-Attention." ISMIR 2022. https://arxiv.org/abs/2209.07140
35. Krebs, Böck, Dorfer, Widmer. "Downbeat Tracking Using Beat-Synchronous Features and Recurrent Neural Networks." ISMIR 2016, 129–135.
36. Fuentes, McFee, Crayencour, Essid, Bello. "Analysis of Common Design Choices in Deep Learning Systems for Downbeat Tracking." ISMIR 2018, 106–112.
37. Kim, Nam. "All-in-One Metrical and Functional Structure Analysis with Neighborhood Attentions on Demixed Audio." WASPAA 2023. https://arxiv.org/abs/2307.16425
38. Nieto, Mysore, Wang, Smith, Schlüter, Grill, McFee. "Audio-Based Music Structure Analysis: Current Trends, Open Challenges, and Applications." TISMIR 3(1):246–263, 2020.
39. Hao et al. "SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision." arXiv 2510.02797 (preprint).
40. Sajeer, Patel, Chung, Bae. "EDMFormer: Genre-Specific Self-Supervised Learning for Music Structure Segmentation." arXiv 2603.08759 (preprint).
41. Jiang, Chin, Zhang, Xia. "Learning Hierarchical Metrical Structure Beyond Measures." ISMIR 2022. https://arxiv.org/abs/2209.10259
42. Rafii, Pardo. "Online REPET-SIM for Real-Time Speech Enhancement." ICASSP 2013, 848–852.
43. Rafii, Pardo. "REpeating Pattern Extraction Technique (REPET)." IEEE TASLP 21(1):71–82, 2013. [U]
44. Smith, Kawasaki, Goto. "Unmixer: An Interface for Extracting and Remixing Loops." ISMIR 2019, 824–831.
45. López-Serrano, Dittmar, Müller. "Finding Drum Breaks in Digital Music Recordings." CMMR 2017. [U]
46. Kihlborg, Holzapfel, Schlüter. "Explore This! Beat and Downbeat Tracking From a Learned Tatum Grid." ISMIR 2026. https://arxiv.org/abs/2610.14817 [U]

**Pattern and expectation models (§4)**
47. Holzapfel, Krebs, Srinivasamurthy. "Tracking the 'Odd': Meter Inference in a Culturally Diverse Music Corpus." ISMIR 2014, 425–430; errata at the first author's page.
48. Krebs, Korzeniowski, Grachten, Widmer. "Unsupervised Learning and Refinement of Rhythmic Patterns for Beat and Downbeat Tracking." EUSIPCO 2014, 611–615.
49. Srinivasamurthy, Holzapfel, Cemgil, Serra. "A Generalized Bayesian Model for Tracking Long Metrical Cycles in Acoustic Music Signals." ICASSP 2016, 76–80. [U]
50. Toussaint. "A Comparison of Rhythmic Similarity Measures." ISMIR 2004.
51. Toussaint, Campbell, Brown. "Computational Models of Symbolic Rhythm Similarity: Correlation with Human Judgments." Analytical Approaches to World Music 1(2), 2011.
52. Beltran, Liu, Mohanchandra, Toussaint. "Measuring Musical Rhythm Similarity: Statistical Features Versus Transformation Methods." ICPRAM 2013, 595–598.
53. Post, Toussaint. "The Edit Distance as a Measure of Perceived Rhythmic Similarity." Empirical Musicology Review 6(3):164–179, 2011. [U]
54. Gómez-Marín, Jordà, Herrera. "PAD and SAD: Two Awareness-Weighted Rhythmic Similarity Distances." ISMIR 2015, 666–672.
55. Cannon. "Expectancy-Based Rhythmic Entrainment as Continuous Bayesian Inference." PLoS Comp. Biol. 17(6):e1009025, 2021. https://github.com/joncannon/pippet
56. Vuust, Witek. "Rhythmic Complexity and Predictive Coding." Front. Psychol. 5:1111, 2014.
57. Vuust, Heggli, Friston, Kringelbach. "Music in the Brain." Nat. Rev. Neurosci. 23:287–305, 2022.
58. Sauvé, Pearce. "Information-Theoretic Modeling of Perceived Musical Complexity." Music Perception, 2019. [U]
59. Large, Herrera, Velasco. "Neural Networks for Beat Perception in Musical Rhythm." Front. Syst. Neurosci. 9:159, 2015.
60. Tal et al. "Neural Entrainment to the Beat: The 'Missing-Pulse' Phenomenon." J. Neurosci. 37(26):6331–6341, 2017.
61. Lambert, Weyde, Armstrong. "Adaptive Frequency Neural Networks for Dynamic Pulse and Metre Perception." ISMIR 2016, 60–66.
62. Lambert, Weyde, Armstrong. "Perceiving and Predicting Expressive Rhythm with Recurrent Neural Networks." SMC 2015.
63. Large et al. "Dynamic Models for Musical Rhythm Perception and Coordination." Front. Comput. Neurosci. 17, 2023.
64. Gillick, Roberts, Engel, Eck, Bamman. "Learning to Groove with Inverse Sequence Transformations." ICML 2019, PMLR 97:2269–2279.
65. Makris, Kaliakatsos-Papakostas, Karydis, Kermanidis. "Conditional Neural Sequence Learners for Generating Drums' Rhythms." Neural Computing & Applications, ~2019.
66. Hutchings. "Talking Drums: Generating Drum Grooves with Neural Networks." DLM workshop, 2017. https://arxiv.org/abs/1706.09558
67. Nuttall, Haki, Jordà. "Transformer Neural Networks for Automated Rhythm Generation." NIME 2021. [U]
68. Marxer, Purwins. "Unsupervised Incremental Online Learning and Prediction of Musical Audio Signals." IEEE/ACM TASLP 24(5):863–874, 2016. https://arxiv.org/abs/1502.00524

**The bleeding edge (§5)**
69. Heydari, Duan. "BeatNet+: Real-Time Rhythm Analysis for Diverse Music Audio." TISMIR 7(1):274–287, 2024.
70. Böck, Davies, Knees. "Multi-Task Learning of Tempo and Beat: Learning One to Improve the Other." ISMIR 2019, 486–493.
71. tnibler/beattracker, GitHub README. [not peer-reviewed]
72. Weber, Uhle, Müller, Lang. "Real-Time Automatic Drum Transcription Using Dynamic Few-Shot Learning." IEEE IS2 2024. [U]
73. Mezza, Giampiccolo, Bernardini, Sarti. "Toward Deep Drum Source Separation." Pattern Recognition Letters, 2024. https://arxiv.org/abs/2312.09663
74. Martelloni, McPherson, Barthet. "Real-Time Percussive Technique Recognition and Embedding Learning for the Acoustic Guitar." ISMIR 2023.
75. Li et al. "MERT: Acoustic Music Understanding Model with Large-Scale Self-Supervised Training." ICLR 2024. https://arxiv.org/abs/2306.00107
76. Gagneré, Essid, Peeters. "A Contrastive Self-Supervised Learning Scheme for Beat Tracking Amenable to Few-Shot Learning." ISMIR 2024.
77. Desblancs, Lostanlen, Hennequin. "Zero-Note Samba: Self-Supervised Beat Tracking." IEEE/ACM TASLP, 2023. [U]
78. Quinton. "Equivariant Self-Supervision for Musical Tempo Estimation." ISMIR 2022.
79. Buisson, McFee, Essid, Crayencour. "Learning Multi-Level Representations for Hierarchical Music Structure Analysis." ISMIR 2022.
80. Castellon, Donahue, Liang. "Codified Audio Language Modeling Learns Useful Representations for Music Information Retrieval." ISMIR 2021. [U]
81. Riou et al. "PESTO: Real-Time Pitch Estimation with Self-Supervised Transposition-Equivariant Objective." TISMIR 8(1):334–352, 2025. [U]
82. Banbury et al. "MicroNets: Neural Network Architectures for Deploying TinyML Applications on Commodity Microcontrollers." MLSys 2021.
83. Banbury et al. "MLPerf Tiny Benchmark." arXiv 2106.07597, 2021.
84. Espressif. ESP-NN README; ESP-SR benchmark (ESP32-S3). Official pages.
85. Schmid et al. "Data-Efficient Low-Complexity Acoustic Scene Classification in the DCASE 2024 Challenge." arXiv 2405.10018.
86. Schmid, Koutini, Widmer. "Efficient Large-Scale Audio Tagging via Transformer-to-CNN Knowledge Distillation." ICASSP 2023.
87. Daud. "Compact Neural Networks for Beat and Downbeat Tracking via Knowledge Distillation." MSc thesis, JKU Linz, 2026.
88. Shao, Liao, Maul, Chandesa. "An Investigation of Test-Time Adaptation for Audio Classification under Background Noise." arXiv 2507.15523 (preprint).

**Evaluation (§6)**
89. Janssen, Collins, Ren. "Algorithmic Ability to Predict the Musical Future: Datasets and Evaluation." ISMIR 2019, 208–215. https://doi.org/10.5281/zenodo.3527780
90. Davies, Böck. "Evaluating the Evaluation Measures for Beat Tracking." ISMIR 2014. https://archives.ismir.net/ismir2014/paper/000238.pdf
91. Raffel et al. "mir_eval: A Transparent Implementation of Common MIR Metrics." ISMIR 2014; documentation at https://mir-eval.readthedocs.io [V-site]
