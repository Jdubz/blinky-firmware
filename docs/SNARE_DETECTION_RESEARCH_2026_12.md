# Snare detection and snare-pattern tracking: research (2026-12-03)

Research, not a plan. It answers the snare question in `COUPLED_RHYTHM_PLAN_2026_12.md` §10 Q1: should the chip ever detect snares on their own and track their repetition? It builds on `COUPLED_RHYTHM_LITERATURE_2026_12.md` (rhythm priors, Goto, Gillet 2007, Paulus 2009), `ONSET_VERIFIER_DESIGN_2026_12.md` (per-candidate classifier, no kick/snare split), `ADAPTIVE_DETECTION_RESEARCH_2026_11.md` (anchored adaptation) and blinky-corpus `docs/DRUM_LABEL_FINDINGS.md` (what the owner's reviews change). Those documents are not repeated here.

**How each source was read** (the literature record's convention):
- **[V]** read in the paper itself.
- **[V-pre]** read in an author preprint, thesis or HTML version.
- **[V-site]** read in the authors' companion results files.
- **[U]** abstract or secondary source only; treat as unverified.
- *derived*: our own arithmetic or estimate, not a published number.

Numbers are copied as printed. Where a paper shows per-class results only in a figure, that is said.

**Ground rules that apply** (`COUPLED_RHYTHM_PLAN_2026_12.md` §1): new signals are reported only (R1); truth is the 11 complete human reviews, snares are measured on their own, hats are never a target (R2); no estimator learns from evidence its own output shaped (R3); under 1 KB of new RAM (since 2026-12-04: total rhythm state under 4 KB) and well under 0.2 ms per frame on the nRF52840 (R6).

---

## 0. The answer in brief

- **Yes, detect snares separately, as a reported-only signal, and track snare repetition from those events too, built offline first and measured against the human snare pattern on the reviews** (no pass mark: the owner, §6).
- **Detect, then classify, on an un-biased candidate stream.** The candidates come from the un-biased SuperFlux picker the chip already runs (`RhythmSignals`, the music-present gate, plan §4.4). Each one gets a "snare-role" score from about 10 cheap timbre features, normalised against the track, with weights fixed offline on the reviews. The pattern never enters the score. Slot occupancy is counted from those timbre-only events, and the pattern-break flag is applied downstream of the counts and never feeds them. That keeps R3.
- **What the literature says works best for snares in electronic music:** anchored per-track adaptation and per-track context, not a better fixed model. Snares are the weakest of the three main drums everywhere (§1). The large published gains came from per-track examples: Yoshii 2004 snare F 0.74 → 0.88; Sandvold 2004 snare accuracy 70.9% → 93.1%; Wang 2020 few-shot on RBMA13 0.47 → 0.56. Each was anchored by a seed or by human-checked examples. Unanchored self-adaptation lost (Gillet & Richard 2005: 84.0% → 74.3%).
- **Judge it on the pattern as well as on the hits.** Per-hit snare F on the chip will very likely sit below ADTOF's (mean 0.716 on the 11 reviews), which is itself a large offline network. Pattern tracking needs the snare *slots*, not every hit. On ADTOF's imperfect snares (precision about 0.75), 13 of 18 tracks pass the corpus's label-free gate for the pattern-break rule (one dominant snare slot: the top slot in ≥ 60% of bars, ≤ 30% of snares flagged). That is coverage, not accuracy: whether the pattern is right there still needs the human-map comparison of stage A.
- **A layered clap and snare is one snare hit, and a clap playing the snare's role is a snare.** That is the owner's reviews (trance-party's and techno-machine-drum's claps were kept as snares) and the usual ADT class folding (E-GMD maps clap into SD).
- **Cost:** about 0.3–0.5 KB and under 0.02 ms per frame on average for the reported score (*derived*, §6). A snare repetition tracker would add 0.13–0.55 KB, depending on its bin count.

---

## 1. What the literature reports for snares

### 1.1 Snares are the hardest of the three main drums, and hardest on electronic music

| Source | Set (material) | Snare F | Kick F | Hat F | Tol. | Read |
|---|---|---|---|---|---|---|
| Wu et al., IEEE/ACM TASLP 2018 (review), 10 systems | D-DTM: ENST + accompaniment, Eval Random | .520 (NMFD) – .720 (GRUts) | .763 – .877 | .725 – .873 | 50 ms | [V] + [V-site] |
| same | D-DTM, Eval Subset | .453 – .588 (AM2 best) | — | — | 50 ms | [V-site] |
| Zehren, Alunno & Bientinesi, ISMIR 2021 (ADTOF) | **RBMA13 (EDM)**, 3 training setups | **.38 / .46 / .57** | .73 / .81 / .79 | .51 / .58 / .56 | 50 ms | [V], values from figure labels |
| same | ENST / MDB, best setup | .65 / .68 | .71 / .80 | .83 / .78 | 50 ms | [V], figure |
| Zehren et al., Signals 2023 | overall only: RBMA .65, ENST .78, MDB .81 | — | — | — | 50 ms | [V] |
| Riley & Dixon, ISMIR 2024 LBD | overall only: RBMA 5-class .63 vs MDB .89, ENST .85 | — | — | — | 50 ms | [V] |
| Jacques & Röbel, DAFx 2018 (CNN) | ENST minus-one | 62.1 (P 57.9, R 67.0) | 76.2 | 79.3 | not stated | [V] |
| Jacques & Röbel, EUSIPCO 2019 | MIREX 2018 sets (incl. RBMA) | 59.0 – 59.8 | 80.2 – 82.1 | 68.4 – 70.2 | 50 ms | [V] |
| Cartwright & Bello, DAFx 2018 (14 classes) | ENST + MDB | .61 → .74 with synthetic data | .68 → .73 | .62 → .74 | 50 ms | [V] |
| Paulus & Klapuri, EURASIP 2009 (HMM) | ENST + accompaniment | 53.2 | 80.9 | 81.6 | 30 ms | [V] |
| Gillet & Richard, ISMIR 2007 | ENST + accompaniment | 59.6 | 79.4 | 76.7 | — | [V] (literature record) |
| Wu & Lerch, ISMIR 2017 (student-teacher) | ENST | .45 – .50 | — | — | 50 ms | [V] |
| **ADTOF on our 11 reviews** (corpus doc) | edm/ (EDM, mic-free mixes) | **mean .716** (.477 – .972) | ≥ .95 | not a target | 50 ms | measured |

- **Why snares fail, in the authors' words:**
  - Wu et al. 2018: "all systems have difficulties with SD, this can be explained by the large spectral overlap between SD and the melodic instruments."
  - Vogl, Widmer & Knees, DAFx 2018 [V]: "instruments with energy over a wide frequency range mask more delicate instruments as well as similar sounds (HT/BD, CLP/SD)."
  - Zehren et al., ISMIR 2024 [V]: snares are missed about 30% of the time when played alone (quiet notes), and "TT and SD are both missed ≈30% of the time when they appear with BD" (masking).
  - Weyers et al., ISMIR 2025 [V]: "false positive hi-hat detections can occur when only snare drum is active … confusions … between low-pitched snares and toms."
  - Riley & Dixon 2024 on RBMA13: weak "due to the electronic drum sounds used in this dataset which are outside of the domain of acoustic drums."
- **Claps, rims and toms as their own classes mostly fail.** Cartwright & Bello 2018: the 14-class model "still completely fails" on snare (rim), congas, hand claps, bells and claves on real data (class rarity). Vogl 2018's 8- and 18-class models print per-class numbers only in figures; RBMA13 18-class sum-F is 0.39 against 0.64 for three classes [V]. ADTOF's toms on RBMA13: F .07–.28 [V].
- **What this means here:** no published system separates snare from clap from rim reliably on real music, and electronic music is the weakest material for every published model. The useful target is the **snare role** (the backbeat hit that cuts through), with claps playing that role folded in, as the E-GMD mapping does (Callender, Hawthorne & Engel 2020 [V]: snare, rim, cross-stick and clap all map to SD).

### 1.2 Per-track adaptation: the biggest gains, and the anchor they need

| Source | What adapts, from what | Anchor | Snare result | Read |
|---|---|---|---|---|
| Yoshii, Goto & Okuno, ISMIR 2004 | One template per drum, iteratively re-estimated as the median of the song's best-matching segments, offline over the whole song | the seed template; the median | RWC-P (10 songs, 1 min): F 0.74 → **0.88** (R 65.2 → 83.4%, P 84.6 → 92.7%) | [V] |
| Yoshii, Goto & Okuno, IEEE TASLP 2007 | same, plus harmonic-structure suppression | same | 70 songs, 25 ms: SD F 58.3% overall; top 20 songs 65.3 → 87.6%; worst group **drifted** ("the seed template was erroneously adapted to harmonic components") | [V] |
| Sandvold, Gouyon & Herrera, ISMIR 2004 | general models, then a per-recording ("localized") model retrained on that recording's hits | **seed instances corrected by hand** (the automatic ranking didn't work) | 17 excerpts: snare accuracy 70.9% → **93.1%**; 73.3% at 10% of the instances, 83.0% at 30% (a knee at about 17–25 examples) | [V] |
| Gillet & Richard, ISMIR 2005 | the same localized model, retrained **automatically** on the 40% most confident hits | none | F 84.0% → **74.3%**: the confident hits were "mostly loud or solo strokes" | [V] |
| Paulus & Klapuri, EURASIP 2009 | unsupervised MLLR adaptation, 3 passes | none | ENST SD 53.2 → 53.9 (n.s., p ≈ .64) | [V] |
| Wu & Lerch, ISMIR 2015 (PFNMF, AM1/AM2) | drum dictionary partly fixed, harmonic part free; dictionary adapted between runs | median ENST templates; partial fixing | ENST + accompaniment SD F .552 → .564 / .567 (P up, R flat); "a single snare drum template cannot cover all the possibilities even with template adaptation" | [V] |
| Dittmar & Gärtner, DAFx 2014 | NMF bases fixed, semi-adaptive (blended back toward the prior each frame, α = (1 − k/K)^β) or fully adaptive | the prior bases | drums only: fully adaptive "slightly worse … more pronounced cross-talk"; semi-adaptive "does not yield improvements"; real time, ~6 ms delay | [V] |
| Wang, Salamon, Cartwright, Bryan & Bello, ISMIR 2020 | prototypical network; **5 example hits from the target track** per class | the 5 examples (given, not self-picked) | micro F, 20 ms: **RBMA13 0.47 → 0.56** (0.54 excluding the 5); ENST 0.67 → 0.55; MDB 0.60 → 0.58. Overlapped examples hurt (ENST 0.239 vs 0.537). Per-class snare only in a figure | [V] |
| Battenberg, Huang & Wessel, AES 2012 | several templates per drum, clustered from 50–100 sound-check hits (model order by description length), plus decay "tail" templates | fixed after training | drums only, live: overall F ~0.83–0.90 (figure), errors −42% with tails; no per-class snare | [V-pre] (thesis) |
| Arazo et al., 2019/2020 | pseudo-labelling generally | a minimum of k labelled samples per batch, plus mixup | confirmation bias: CIFAR-10, 500 labels, error 52.44 → 13.68 with both remedies | [V] |

- **The pattern across all of them:**
  - Per-track context is worth more for snares than a better fixed model. The largest gain on an electronic set in this whole table is few-shot on RBMA13 (+0.09). On the acoustic sets few-shot lost to the supervised model. The owner's "every track's snare sounds different" is the published situation for EDM.
  - **Every gain was anchored by something the system did not choose for itself:** a seed template (Yoshii), hand-corrected seeds (Sandvold) or given examples (Wang). Self-chosen seeds lost or did nothing (Gillet 2005, Paulus 2009), and free templates cross-talk (Dittmar). Blending back toward a fixed prior bought +1–3 points (Wu & Lerch).
  - **One template per snare is not enough.** Wu & Lerch 2015 and Yoshii 2007 both name it, Battenberg fits several, and the reviews agree (techno-machine-drum: "a hard clap and a soft snare", both real).
- **The corpus already showed the same trap on our data:** a "confident snare" reference seeded from the detector's own hits (no hat co-fire, attack ≥ 2 dB) picked the wrong class on dnb-energetic-breakbeat, whose real snares co-fire with hats. Track-relative crack came out inverted there (DRUM_LABEL_FINDINGS, "Validation on two more complete reviews").

### 1.3 Rhythm position

Covered in `COUPLED_RHYTHM_LITERATURE_2026_12.md` §2: bar-position priors help snares most, by a few points, only when the beat estimate is good (Gillet 2007: local model from the system's own first pass +0.5–1.6 SD F; oracle up to 67.0; Ueda 2019 SD +3.1). Goto used snare onsets only to label beats, and only when snare autocorrelation showed a backbeat. Two additions from this research:
- **Paulus & Klapuri, DAFx 2003** [V]: clusters a signal's onsets without labels (fuzzy K-means on temporal centroid, crest, energy, spectral kurtosis and MFCCs 1–6, normalised within the signal), then names the clusters by which assignment best fits bar-position probabilities learned from MIDI. Errors: clustering 14.0%, labelling 27.9%, whole system 33.9%. Labelling by position caused most of the errors, and fixed role-to-position maps broke in jazz, Latin and world music. Position names a timbre cluster; it doesn't find one.
- **Gillet & Richard, ISMIR 2005** [V]: fusing a bar-period model did not help (82.6% against 84.0%).

The corpus's label-free rule is stronger on EDM than any of these: a snare in a 16th slot the track's snares use in under 35% of bars is suspect. On ADTOF's output it took trap 0.848 → 0.971 and reggaeton 0.872 → 0.978, behind a gate (top slot ≥ 60% of bars). V2, a per-slot threshold, took the 11-review mean 0.716 → 0.765. It failed where the "snares" in a common slot are not snares: techno-machine-drum's kick doubles, dnb-liquid-jungle's recurring non-drum sound (DRUM_LABEL_FINDINGS). **Its structure is what R3 asks for:** occupancy counted from a timbre-only stream (ADTOF does not look at slots), the rule applied downstream, nothing fed back.

### 1.4 Separation front ends

- **Harmonic/percussive separation:**
  - FitzGerald, DAFx 2010 [V]: median filters of length 17 across time (harmonic) and frequency (percussive), at FFT 4096 / hop 1024.
  - The time filter spans about 0.4 s centred, so a causal version needs about 8 hops of look-ahead. On our 62.5 fps frames that is ~17 × 128 floats ≈ 8.7 KB of history (*derived*).
  - **No paper found measures median-filter HPSS as a snare front end.** The measured relatives are Yoshii 2007's harmonic suppression (it helped most songs, but could not save a template already adapted to harmonics) and Gillet & Richard's noise-subspace enhancement (TASLP 2008: 64.5–80.3% across instruments [U, abstract]; the per-class split is not verified).
  - SuperFlux's maximum filter across frequency already suppresses tonal ripple (Böck & Widmer 2013).
  - **Not affordable on the nRF52840.** Possible on the ESP32-S3, but unmeasured for this task.
- **NMF/NMFD with partly fixed templates** (Wu & Lerch 2015; Dittmar & Gärtner 2014; Röbel et al., ICASSP 2015 [V]: ENST SD .57–.74 depending on the detection criterion, on 100 s of audio): per-frame decomposition onto drum templates.
  - About 15 iterations × templates × 128 bins per frame. Plausible on the S3, too slow and too large for the nRF's budget (*derived*).
  - The published snare gains over plain templates are 1–3 points.

### 1.5 Small real-time percussion classifiers

**No peer-reviewed percussion classifier on a microcontroller was found.** The nearest systems:

| Source | Platform | Window after onset | Classes | Accuracy | Generalisation | Read |
|---|---|---|---|---|---|---|
| Stowell & Plumbley, JNMR 2010 | real time (beatbox) | 0–81 ms swept | kick / snare / hat | **peak 75.0% at 23 ms** single frame; 77.6% stacking 5 frames; zero delay "poor" | the recommendation: decide "roughly 10–20 ms after onset" | [V-pre] (thesis ch. 4) |
| Hazan, DAFx 2005 (BillaBoop) | real time | first frame (23 ms frames, 11 ms hop) | bass drum / snare / cymbal | 77.9–81.7% | — | [V] |
| Tindale et al., ISMIR 2004 | offline | ~14 ms "attack" window | 7 snare strokes | 94.9% (kNN); a 11.6 ms window as good as long ones | — | [V] |
| Turchet, McPherson & Barthet, Frontiers ICT 2018 | Bela, 128-sample blocks | 23 ms, reported ~20 ms after onset | cajón gestures | 96.2% same player | **collapses across players** (F as low as 0.04) | [V] |
| Martelloni, McPherson & Barthet, ISMIR 2023 | laptop, Bela probe | 11.6 ms | guitar body percussion | 2-class F 99.4%, 4-class 92.9% | poor on a second dataset | [V] |
| Miron, Davies & Gouyon, ICASSP 2013 | Pure Data / Max | 56 ms ("fast") or 136 ms | kick / snare / hat | not read | KNN or online k-means, retrained on user sounds | [U] (README only) |

- **Two things transfer.** A decision 1–2 frames after the onset (16–32 ms) is where published classifiers peak. And small classifiers trained on one set fall apart on another, which argues for track-relative features and per-track context over a fixed model.
- **The decision delay costs the LEDs nothing.** Today's flash comes from the picker at once. A snare label that arrives 16–32 ms later only feeds reported fields and pattern counts, where that delay is irrelevant.

---

## 2. Which features carry snare identity, and what they cost here

The front ends, from `SharedSpectralAnalysis`:
- **Spectral frames:** 256-point FFT at 16 kHz (62.5 Hz bins, 62.5 fps). Centroid, crest, 85% rolloff, HFC and flatness are already computed every frame on the pre-compressor magnitudes (`computeShapeFeaturesRaw`). There is also 2–8 kHz half-wave flux (`getHighFlux`) and bass flux (bins 1–6).
- **Onset STFT:** 512 / hop 128 at 125 fps, 101 log bands. Its per-band rectified differences are computed and then discarded.
- **The harness** dumps 11 log-band energies and fluxes per frame (`--frame-features`). Band edges in FFT bins: 1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128. In Hz: 62.5, 187.5, 312.5, 437.5, 625, 875, 1250, 1750, 2500, 3500, 5000, 8000.

| Feature | Evidence it carries snare identity | Caveat on our data | Cost on the M4 per candidate |
|---|---|---|---|
| **Attack** (rise in dB over 1–2 frames, broadband and per band) | Corpus: separates real from false snares on every reviewed track where it was measured (trap +3.5 vs +1.9 dB, reggaeton +7.2 vs +0.2, goa +2.6 vs +0.8, dnb-liquid +1.5 vs −0.6). Owner: "harder attack than hats". Stowell: flux among the best | none found yet | the onset strength and SuperFlux already exist; per-band, 11 subtractions |
| **Noise body: energy share in about 1.25–5 kHz** ("crack") | Goto 2001: SD = broadband noise 1.4–7.5 kHz [V]. Herrera 2002: "relative energy in specific bands" among the most relevant [V]. SOS "Synth Secrets" Pt 36: snare wires as band-limited noise [V] | **only relative to the track:** trap 22% vs 5%; reggaeton's real snares 3.6%; inverted on dnb-energetic when the reference came from the detector's own picks | 6 band sums already in the 11-band split, ~100 adds |
| **Body tone: energy rise in about 180–330 Hz** | SOS Pt 36: (0,1)-mode partials "approximately 180Hz and 330Hz", decaying "far more quickly" than the noise [V]. Skrodzka et al. 2006: batter-head (0,1) at 224 Hz, heavily damped [V] | shares the band with bass, toms and kick harmonics; on its own it means nothing | dump bands 1–2 (187–437 Hz), ~4 adds |
| **Body and noise together** (co-occurrence: both bands rise in the same frame) | snare = shell tone + wire noise (SOS; Skrodzka). A hat has noise without body; a tom or bass note has body without broadband noise. Verifier: low-band energy `e1` within-track AUC 0.76 (drum vs not) | a snare layered on a kick also co-occurs; the reviews say a snare on a kick is normal (goa 77 of 80), so coincidence with a kick can't veto it (V6 failed) | a product or min of two normalised rises, O(1) |
| **Spectral shape: centroid, 25/50% percentiles, rolloff, kurtosis** | Stowell 2010: 25%/50% percentiles best, then centroid and flux [V-pre]. Herrera 2002: centroid, kurtosis, skewness, ZCR, low MFCCs [V]. Verifier: centroid in its top 8 | absolute values shift per track and with the mic; use track-relative | centroid and rolloff exist; percentiles are a 127-add cumulative sum |
| **HFC** | Bello et al. 2005: "sharp peaks during attack transients" [V]. Verifier: the best single drum-vs-false feature, within-track AUC 0.78 | rewards hats too; useful only beside the body band | exists every frame |
| **Flatness (noise vs tone)** | Herrera 2002 (decay-segment flatness selected) [V]. Stowell's feature set [V-pre] | full band mixes the noise with the tonal music | exists every frame (full band, ~127 logf); a band-limited one would cost ~50 logf per candidate, about 0.05 ms only on candidate frames (*derived*) |
| **Decay** (energy 2–4 frames after the peak, against the peak, in the noise and body bands) | Herrera 2002 selected decay-segment features [V]. SOS: body decays faster than noise | needs a 32–64 ms delayed decision, acceptable for reported and pattern use only (§1.5) | 11 floats held per pending candidate |
| **Prominence** (level against the surrounding seconds) | corpus: separates on trap only; on reggaeton a 60 ms window is bass-dominated | weak | one running mean, exists in spirit as the verifier's normalisation |
| **Clap micro-structure** (several noise bursts ~10 ms apart) | TR-808 service manual: noise through a band-pass to two VCAs, one with a repeating envelope, one with a long "reverberation" decay [V via OCR]; burst spacing **unverified**. A real hand clap: ~5 ms, one resonance below 2 kHz (Jylhä & Erkut, DAFx 2008 [V]) | invisible in a 32 ms window at an 8 ms hop; would need a time-domain envelope; and claps in the snare role count as snares anyway | **not recommended** |
| **ZCR, MFCCs** | Herrera 2002; Paulus & Klapuri 2003 | MFCCs need a DCT over mel bands; ZCR needs the time-domain ring | ZCR ~512 compares per candidate; MFCC ~13×26 MACs; both possible, unproven here |
| Stereo | — | mono mic | n/a |

- **Above 8 kHz** (Herrera's 7–10 kHz snare rule) is past our Nyquist. Everything useful has to come from 60 Hz–8 kHz.
- **Recommendation for the offline study:** start with attack (broadband and noise band), noise-band share, body-band rise, their co-occurrence, centroid, 50% percentile, HFC, band-limited flatness and a 2-frame decay ratio. That is about 10 features, all track-relative, the verifier's normalisation (running anchor mean and mean absolute deviation, α = 1/32).

---

## 3. Per-track adaptation without fitting its own mistakes, and where rhythm comes in

**The structure R3 allows, and the literature supports:**

```
un-biased SuperFlux candidates (no pattern bias; RhythmSignals' presence picker)
   │  features at the candidate frame, +1 and +2 frames (decision 16–32 ms late)
   ▼
snare-role score s = σ(w·z)        z = track-relative features (running anchor mean / MAD)
   │  w fixed offline on the reviews (leave one track out); no pattern input
   ├──────────────► reported: s per candidate                          (R1)
   ▼
snare events (s ≥ τ, timbre only) ──► slot occupancy per 16th of the locked cycle
                                         (or S3-style counts), from these events only
                                         │
                                         ▼
                                  reported: occupancy map, pattern-break flag
                                  (the 35%-of-bars idea), snare repPred
```

- **R3 holds** as long as nothing downstream of the occupancy reaches the score, the threshold or the candidates.
  - The pattern-break flag is a reported *verdict*, as the corpus suspect map is: it never deletes an event from the counts.
  - The un-biased candidates are the same R3 guarantee as the kick events (plan §4.4). On the chip, candidates from a picker the bias never reaches keep that test (events byte-identical with the pattern bias at 0 and at 0.3). Offline, stage A ran the main picker with the bias off (§7).
- **Anchoring the per-track part, in order of safety:**
  1. **Track-relative normalisation only** (as the verifier). The weights are the anchor; nothing per-track is learned beyond scale and offset. This is the first build.
  2. **Then, if 1 leaves a measured gap:** up to two snare prototypes per track (two, because of the "hard clap and soft snare" track), updated only from candidates the *fixed* score already rates confident. Each update is blended back toward the offline mean prototype, Dittmar & Gärtner's semi-adaptive form and Wu & Lerch's partial fixing, and bounded.
     - The literature's warning applies in full: self-chosen seeds lost 10 points for Gillet & Richard 2005.
     - The corpus's dnb-energetic case shows a confident reference can pick the wrong class.
     - So step 2 is compared with step 1 on held-out tracks, per track and as a mean. The mean gain across styles chooses; a track that loses is reported and looked at later, not a veto (owner, 2026-12-07).
  3. **Never seed prototypes from slots.** Choosing the track's snares by where they sit, then teaching the timbre model from them, is the loop R3 forbids: occupancy → seeds → score → occupancy. Position may label a timbre cluster (Goto, Paulus & Klapuri 2003); it may not create one.
- **Where the rhythm position comes in:**
  - only after the counts, as a reported verdict ("this snare breaks a pattern held in ≥ 60% of bars");
  - later, if the owner wants influence, as a bounded prior on the snare decision (Gillet, Ueda: a few points; it fixes marginal peaks only).
  - The backbeat (2 and 4) is not assumed. Occupancy is measured per track, so half-time dubstep (snare on 3), DnB and reggaeton's dembow need no special case, at whatever period is locked (R5).

---

## 4. The snare question: recommendation

**Should the chip detect snares separately?** Yes, as a reported-only snare-role score per un-biased candidate. Three reasons:
- **Snares repeat about as much as kicks** (phase 0: kick `repPred` 0.58 vs snare 0.50 at 8 s, 0.73 vs 0.71 without forgetting). In drum & bass the snare is the steady part.
- **Snares are what found the DnB periods** (D1: human kicks and snares fix dnb-energetic and dnb-liquid).
- **The literature's rhythm priors help snares most** (§1.3).

Detection is the only thing missing, and the chip already has the un-biased candidates and most of the features.

**Should it track snare repetition?** Yes, reported only, after the offline reference: how well its timbre-only snare events reproduce the human snare *pattern* on the reviews is measured and reported (§5), not used as a gate (owner, §6). Influence on anything stays the owner's call (R1).

**The un-biased stream:** candidates from the un-biased SuperFlux picker, the timbre score with fixed weights, a fixed threshold, no pattern input (§3).

**How to judge it** (truth: the 11 complete reviews only; within-track first):
- **Hits:** snare precision, recall and F at ±50 ms, matched one-to-one, per track and mean over tracks.
  - A layered clap+snare is one snare hit.
  - A candidate on a kick+snare hit counts as a snare true positive; on a kick alone, a false positive.
  - Reference points, not gates: ADTOF stock 0.716 and the full-track V2/teacher experiment 0.809 (pre-registered, not adopted; the adopted training-label method scores 0.789 against stock 0.724 on 30 s clips) (offline, large models); the existing un-biased high-band events of `RhythmSignals` (2–8 kHz flux) as the chip baseline, to be measured.
- **Pattern** (what repetition needs):
  - per track, the snare slot-occupancy map from the chip's events against the map from the human snares: top slot the same within one 16th, and the L1 distance between maps;
  - the pattern-break flag's precision against the owner's removals, where the comparison applies.
- **Repetition:** `repPred` on the chip's snare events against the human-snare ceiling (0.50 at 8 s; 0.71 without forgetting).
- **Shadow only:** byte-identical existing outputs (plan L4). The R3 byte-identity test. Both detectors, device level, 35/60/90 fps.

**Cost** (nRF52840, *derived*; the S3 has room):

| Item | RAM | CPU |
|---|---|---|
| 11-band energies of the current and previous frame (from existing magnitudes) | 88 B | ~130 adds per frame, a few µs |
| Pending candidate (peak and +1/+2 frame band values) | ~100 B | O(11) per frame while pending |
| Track-relative stats, ~10 features × (anchor mean, MAD) + a quantile | ~84 B | O(10) per candidate |
| Weights and offline prototype | 0 (flash) | — |
| Score (dot product + sigmoid) | — | ~40 flops per candidate (candidates are ≥ 2 frames apart: up to 31 a second) |
| Optional band-limited flatness | — | ~50 logf per candidate, ~0.05 ms on those frames only |
| **Reported score total** | **≈ 0.3 KB** (~4 LEDs) | **< 0.02 ms per frame on average** |
| Optional: 2 per-track prototypes × 11 bands (stage C) | +88 B | O(22) per confident candidate |
| Snare occupancy per 16th of the locked cycle (32 slots × 2 × uint16) | +128 B | O(1) per event, O(32) per cycle |
| Or a second S3 instance (88 bins, Beta counts, as built for kicks) | +~550 B | < 0.5 ms per cycle (as S3) |

Everything except the second S3 instance fits under 1 KB together with the verifier's ~100 B. A second S3 instance plus the score is about 0.85 KB: inside R6, but most of a budget other signals also need (as R6 stood then; since 2026-12-04 it is 4 KB of total rhythm state, which leaves room for both). The 32-slot table is the cheaper first form.

**Risks:**
- **Fills.** Fills break patterns on purpose. The pattern-break flag stays a verdict, never a deletion, and occupancy counts are long-memory (≥ 32 s) so a fill bar barely moves them (phase 0: no forgetting predicts best).
- **Trap hats and rolls.**
  - Hats are noise without body and with less attack. The corpus: 58 of 61 false trap snares co-fired with a hat and lacked the crack relative to the track.
  - But trap's real hats are as loud as its hits (the verifier's failure mode). Expect trap to be the weakest track, and do not tune for it alone.
- **Claps layered on snares.** Count them as one snare, the owner's reviews and E-GMD's mapping. A layered hit is *easier* (more noise, same slot).
  - **Unresolved:** a clap or rim that does *not* play the snare role, e.g. a percussion loop's clap on off-beats. The reviews call off-pattern hits false; the score cannot know role without position. So these will be false positives in the hit metric, and the pattern verdict is what catches them. Owner question.
- **Kick doubles and snares on kicks.** A snare on a kick is normal (goa 77 of 80, trance-party 46 of 51). Coincidence with a kick cannot be a veto (V6 failed: it deleted 46 of trance-party's 51 real snares). The body/noise co-occurrence must be judged relative to the track's lone kicks, which the timbre score sees only through normalisation. Measure it on techno-machine-drum and trance-party specifically.
- **A recurring non-drum sound that keeps a pattern** (dnb-liquid slots 7 and 9). It has no attack (−0.6 dB), so attack must be a strong feature. Occupancy alone would defend it.
- **Two snare sounds in one track** (techno-machine-drum). One prototype misses one of them: two prototypes, or no prototypes (normalisation only).
- **Half-time and broken grids** (dubstep, techno-dub-groove: the gate refused them). Occupancy at a wrong or flipping period smears. S1's lock (or the kick events) must hold. Report occupancy only while S1 holds a lock.
- **Device level and mic.** The corpus plays at about −50 dB re the mastered files. Features must be log or relative (as SuperFlux is), or they shift with the venue.
- **Small truth.** 11 tracks, 8+ failure modes, and every new review has broken a fixed rule. Nest every choice (features, τ, α) inside leave-one-track-out, as the verifier's adoption rule requires.

---

## 5. A staged plan, with the measurement that decides each step

Offline work runs in CI or on the Spark, never on the test box, and is C++ (CLAUDE.md, "C++ Only for Audio Logic and Studies"; the Python stages below are the record of work done before that rule, their code deleted 2026-12-25).

**Stage A: offline reference, timbre only** (Python on the harness's `--frame-features` dump plus un-biased candidate times; no firmware change). **Done 2026-12-03; results in §7.**
1. **Coverage ceiling:** the share of human snares with an un-biased candidate within ±50 ms, per track. If it is low on a track, no classifier fixes it; that is a detection problem (as trap's and dubstep's kicks are).
2. **Single features:** within-track AUROC of each §2 feature, real snares against every other candidate (kicks, hats, other), and the sign per track. Report each feature's sign consistency across tracks. The score uses every feature, its weights fitted leave one track out (owner: as many features as possible; none is a gate).
3. **The score:** logistic, leave one track out, features and τ chosen inside each fold. Report per-track snare P/R/F, the high-band events' P/R/F beside it, and ADTOF's for context.
4. **The pattern:** occupancy maps from the score's events against the human maps (top slot, L1) per track, on the human grid and then on S1's lock.
5. **Decides:**
   - **No pass mark** (owner, §6): the occupancy match (top slot, L1) and snare F against the high-band events, per track, choose the features and the next step. The use is the pattern, and phase 0 says even perfect labels top out near 0.7 `repPred`.

**Stage B: tests for the reference, the decision rule, the levels** (the plan's §3 layers). **Done 2026-12-03; results in §8.**
- **L1 known-answer:** a step in each feature on synthetic spectra; normalisation converges; τ crossing.
- **L2 synthetic audio,** extending the plan's §3.2 fixture:
  - a snare (band-passed noise + 180/330 Hz body), a hat (high-passed short noise), a tom (decaying tone, no noise), a clap (noise bursts, no body), a layered clap+snare, a bass note;
  - pass when snares and clap+snares score above τ and hats, toms and bass notes below, at −60/−50/−40 dB.
- **R3 test:** the candidates come from a run with the pattern bias off (`--onset-pattern-bias=0`; the bias does change which onsets are picked, so the picks at 0 and 0.3 are not expected to match). Stage A's tests hold every harness call in the study to that (`test_snare_stage_a.py`).
- **Before choosing the normalisation** (§7): the score with and without the track-relative normalisation at −60/−50/−40 dB on the reviews, since the raw-feature score won at the one level stage A ran.
- **Mutation:** a variant that reads picked (biased) onsets, or feeds occupancy into the score, must fail.

**Stage C: per-track prototypes** (only if A leaves a gap on named tracks).
- Two prototypes, seeded and updated from fixed-score-confident candidates, blended back toward the offline prototype.
- **Reports:** per track and the mean against stage A on held-out tracks; the mean gain chooses, a losing track is looked at, not a veto (§6, owner 2026-12-07). The literature predicts +1–3 points at best and a real risk of loss.

**Stage D: on the chip, reported only.**
- Port the score (and C if adopted), with stream fields for score, event and occupancy map, and harness columns.
- **Gates:**
  - L3 C++/Python parity on the 11 tracks;
  - L4 byte-identical existing outputs;
  - L6 on both chips;
  - heap and `frames_late` 0 in the hardware test.
- On the box, the owner's reviews played through the test rig must reproduce the offline numbers within noise.

**Stage E: snare repetition, reported only.**
- The 32-slot occupancy, or a second S3 instance, from the snare events, following S1's lock.
- **Reports:** chip snare `repPred` against the human-snare ceiling per track; whether snare `repPred` earns a T3 vote beside the kick one (the plan's §6 bar decides the vote, not whether the work goes on).

**Stage F: influence, owner's call, one step at a time (R8).** Candidates:
- snare events replace the high-band events in S2's kick-plus-snare period vote (D1's DnB finding; note the same vote broke trap and amapiano with human snares, so it needs agreement arbitration, not trust);
- a per-class pattern bias (`ADAPTIVE_DETECTION_RESEARCH_2026_11.md` §2) fed from snare occupancy, bounded, with a strong onset overriding.

---

## 6. The owner's answers (2026-12-03)

1. **Role, not sound.** A clap or rim that doesn't play the snare's role is not a snare. Guidance, not a rule to codify: in dance music the important snare almost always falls on beat 3, and some genres add snare hits for syncopation. Occupancy is still measured per track, never assumed.
2. **No bar.** No stage has a pass mark: do the best we can, without getting stuck on any one feature. The measurements in §5 choose what to keep and what to try next; they don't decide whether to go on.
3. **The occupancy form:** whichever performs best, if it fits. Both are measured offline on the reviews: the 32-slot table against a second S3 instance.
4. **Both chips, as many features as possible.** Every feature goes on both chips. Only if the nRF52840 really can't fit them, measure each feature's impact and decide which ones the nRF keeps.

## 7. Stage A results (2026-12-03)

Tracker-study CI run 47205365857 (`tracker-study.yml`, study `snare_stage_a`; `tests/tracker/snare_stage_a_study.py`, tested by `tests/tracker/test_snare_stage_a.py`). The 11 complete reviews from blinky-corpus main, 1,485 human snares, scored after the 10 s warm-up inside the reviewed ranges. Device level (−50 dB), 60 fps. Candidates: the SuperFlux picker with the pattern bias off, 5,245 of them. Each candidate's time is put on the label clock with blinky_scoring's lag search, then re-centred on the matched offsets: the search alone put trance-goa-mantra at −20 ms with every match 34 ms off centre (the first run). After re-centring, the matched offsets' medians are within ±2.3 ms of 0 on every track. Everything is measured and reported. None of it is a pass mark (owner, §6).

### 7.1 Per track

Snare F at ±50 ms, matched one-to-one. *Score*: the logistic score on all 38 normalised features, leave one track out, with the L2 weight and τ chosen by an inner leave-one-track-out. *Bands*: phase 2's un-biased high-band events (1.25–8 kHz band flux, δ 0.02). *Floor*: every candidate called a snare. *Top*: whether the score's 16th-slot occupancy has the same top slot as the human snares, within one 16th (human grid from `track_grid`). *At top*: the share of bars in which the score puts a snare in the human top slot.

| track | snares | coverage | score P / R / F | bands F | floor F | ADTOF stock F | top | at top | L1 |
|---|---|---|---|---|---|---|---|---|---|
| amapiano-vibez | 573 | 1.000 | 0.92 / 0.60 / **0.722** | 0.906 | 0.692 | 0.972 | yes | 0.81 | 1.85 |
| dnb-energetic-breakbeat | 155 | 0.968 | 0.80 / 0.64 / **0.710** | 0.462 | 0.494 | 0.785 | yes | 0.62 | 1.00 |
| dnb-liquid-jungle | 157 | 1.000 | 0.89 / 0.36 / **0.509** | 0.759 | 0.684 | 0.794 | yes | 0.53 | 1.94 |
| dubstep-edm-halftime | 66 | **0.500** | 0.18 / 0.11 / **0.135** | 0.231 | 0.335 | 0.504 | no | 0.12 | 1.27 |
| edm-trap-electro | 178 | **0.725** | 0.57 / 0.55 / **0.562** | 0.404 | 0.404 | 0.848 | no | 0.77 | 2.39 |
| reggaeton-fuego-lento | 54 | 1.000 | 0.23 / 0.83 / **0.360** | 0.384 | 0.167 | 0.872 | yes | 0.77 | 1.98 |
| techno-deep-ambience | 60 | 0.783 | 0.43 / 0.73 / **0.540** | 0 (no events) | 0.251 | 0.658 | yes | 0.50 | 0.94 |
| techno-dub-groove | 56 | 0.911 | 0.28 / 0.91 / **0.425** | 0.462 | 0.180 | 0.537 | no | 0.73 | 2.84 |
| techno-machine-drum | 49 | 0.939 | 0.31 / 0.90 / **0.456** | 0.444 | 0.234 | 0.536 | no | 0.51 | 1.45 |
| trance-goa-mantra | 80 | 1.000 | 0.36 / 1.00 / **0.530** | 0.324 | 0.217 | 0.894 | yes | 0.89 | 2.67 |
| trance-party | 57 | 0.947 | 0.21 / 0.68 / **0.322** | 0.283 | 0.240 | 0.477 | no | 0.62 | 2.54 |
| **mean** | | **0.888** | 0.47 / 0.66 / **0.479** | **0.424** | **0.354** | 0.716 | 6/11 | 0.62 | 1.90 |

ADTOF's F is context only (DRUM_LABEL_FINDINGS, stock picks): a large offline network, not a chip baseline.

### 7.2 What the numbers say

- **Coverage is the ceiling on three tracks.** Mean 0.888. The un-biased candidates cover every human snare on 4 tracks and miss half of dubstep's (0.500), a quarter of trap's (0.725) and a fifth of deep-ambience's (0.783). Kick coverage is low on the same two (dubstep 0.594, trap 0.540): the known picker misses (`ONSET_VERIFIER_DESIGN_2026_12.md` §7), not a classifier problem. RhythmSignals' presence picker covers less (mean 0.740), so on the chip the candidates should come from the main picker's settings with the bias left out, not from the presence picker.
- **The noise band carries the snare; the body band barely does.** Within-track AUROC, real snares against every other candidate, normalised (raw is within 0.03 for every feature). The sign count is the tracks with AUROC above 0.5.

  | feature | AUROC | sign | vs kick-only | vs non-drum |
  |---|---|---|---|---|
  | noise share (1.25–5 kHz of the frame) | 0.725 | 10/11 | 0.733 | 0.662 |
  | high flux (`getHighFlux`) | 0.724 | 9/11 | 0.704 | 0.696 |
  | noise attack, 1–2 frames | 0.703 | 10/11 (raw 11/11) | 0.674 | 0.689 |
  | 25% spectral percentile (11-band) | 0.702 | 10/11 | 0.688 | 0.709 |
  | HFC | 0.702 | 10/11 | 0.589 | 0.777 |
  | noise decay over 2 frames (snares sustain) | 0.697 | 10/11 | 0.755 | 0.641 |
  | flatness | 0.685 | 10/11 | 0.764 | 0.611 |
  | attack in 1.25–1.75 kHz | 0.660 | 11/11 | 0.610 | 0.691 |
  | centroid | 0.615 | 9/11 | 0.742 | 0.493 |
  | body × noise (both rise) | 0.588 | 9/11 | 0.523 | 0.620 |
  | body rise (187–437 Hz) | 0.513 | 5/11 | 0.372 | 0.619 |
  | crest (inverted) | 0.354 | 2/11 | 0.415 | 0.291 |
  | low-band share (inverted) | 0.358 | 2/11 | 0.389 | 0.321 |

  - Every noise-band feature, HFC, flatness, rolloff and the 25% percentile have the same sign on 10 or 11 of 11 tracks (the 50% percentile on 8).
  - The shell tone doesn't separate in these mixes. Bass, kick harmonics and toms share its band, as §2 warned.
  - Spectral shape (centroid, flatness, the 50% percentile) tells snares from kicks. HFC and onset strength tell them from non-drum candidates. A score needs both kinds.
  - The 50% percentile is coarse: the dump has 11 bands, not the spectrum, so it is interpolated within a band.
- **The score ranks well within a track; one threshold doesn't fit every track.** Mean within-track AUROC 0.854 (0.711–0.975, except dubstep at 0.461). Mean F 0.479. It is above the floor on 9 of 11 tracks and above the band events on 6 of 11.
  - The best threshold for each track alone would give 0.636 (an upper bound that uses the labels).
  - The snare share of the candidates runs from 0.09 (reggaeton) to 0.53 (amapiano). So a fixed τ is too strict on amapiano and dnb-liquid (recall 0.60 and 0.36), and too loose on the five tracks where snares are at most 14% of the candidates (precision 0.21–0.36).
  - On dubstep, normalising against detections that are mostly real inverts the score, the verifier's failure mode (`ONSET_VERIFIER_DESIGN_2026_12.md` §5).
- **The track-relative normalisation cost more than it gave here.** The same score on raw features, standardised inside each fold: mean F 0.552, AUROC 0.904, better than the normalised score on 10 of 11 tracks. It collapsed on deep-ambience (0.132), the quietest track (high flux at most 0.0032). Every track here plays at one level, so this doesn't test what the normalisation is for: level and mic changes. Stage B measures both at −60/−50/−40 dB before the chip gets either.
- **The pattern is mostly found where coverage allows.** The score's top occupancy slot matches the human one on 6 of 11 tracks. It puts a snare in the human top slot in 62% of bars on average, and the occupancy L1 is 1.90 (band events: 6 of 11, L1 2.38).
  - Two misses are near ties in the score's map: trance-party (0.70 in its top slot, 0.62 in the human one) and techno-dub-groove (0.77 against 0.73). Techno-machine-drum's human map has no clear top (0.36).
  - Trap's top slot is 4 where the human one is 9 (at top 0.77): its hats fill slot 4.
  - Dubstep has no pattern to find at coverage 0.5.
- **Repetition: S3 is the better form on detected snares.** Mean snare repPred:

  | events | S3 (one bar, 32 ms bins), no forgetting | 32-slot 16th table (two bars), no forgetting | S3, T½ 8 s | table, T½ 8 s |
  |---|---|---|---|---|
  | human snares | 0.713 | 0.683 | 0.503 | 0.548 |
  | the score's events | **0.416** | 0.247 | — | — |
  | band events | 0.460 | 0.299 | — | — |

  - On the score's events, S3 is ahead on all 11 tracks. On the human snares the two forms are close: S3 leads on 7 of 11 without forgetting, and the table leads at 8 s.
  - At the 16th table's coarse bins, a false event in an empty slot costs more against the base rate.
  - The human-snare S3 numbers reproduce phase 0 (0.50 at 8 s, 0.71 without forgetting), an independent check of the code path.
  - By the owner's rule (whichever performs best, if it fits): S3, about 550 B against 128 B.
- **The chip's own high-band events never fire.** `RhythmSignals` picks `getHighFlux()` with δ 0.02. On the reviews that flux peaks at 0.003–0.020 per track, and the picker needs about 0.023, so there are 0 events on every track.
  - Phase 2 fitted δ 0.02 on the sum of the dump's 1.25–8 kHz band fluxes, a larger signal; the port changed the input and kept δ.
  - So on the chip, S2's "kick + high-band" vote is kicks only.
  - The band-sum events (phase 2's) stand in as the baseline above. The port needs its own fix and measurement (plan §4.4, phase 3).

### 7.3 Next, by measurement

1. **Stage B** (done, §8):
   - a track-relative decision rule in place of the fixed τ (for example, a running quantile of the score over the candidates; it uses no pattern, so R3 holds), measured leave one track out against the 0.479 and the 0.636 bound;
   - and the normalisation question above, at three levels.
   Keep every feature in the score (owner, §6). By sign consistency and AUROC, the noise band (share, attack, sustain), HFC, the low percentile, flatness, rolloff and centroid carry it. The body-band features are the first candidates to drop if the nRF needs room.
2. **Coverage on dubstep and trap** is the picker's miss problem (shared with kicks), not this score's.
3. **Stage C prototypes wait.** The measured gap is the threshold and the normalisation, not a missing per-track timbre model. Prototypes are revisited only if a gap remains after stage B, on named tracks.
4. **Stage E uses the S3 form** for snare repetition.
5. **Fix the chip's high-band events** before stage F's S2 vote, or any snare baseline on the chip, relies on them. *Done 2026-12-03: δ fitted to 0.002745, mean snare F 0.40 (coupled-rhythm plan §9).*

## 8. Stage B results (2026-12-03)

**Two runs, two truth sets.**
- Tracker-study CI run **47231284802** (`tracker-study.yml`, study `snare_stage_b`) is the headline. Two new complete reviews landed on blinky-corpus main during this work (afrobeat-feelgood-groove, trance-infected-vibes), so it scores **13 complete reviews, 1,896 snares**.
- Run **47224858759**, the same code an hour earlier, scored the 11 reviews of §7.
- Where they disagree it is said, because that disagreement is the measure of how stable a choice is on this little truth.

The study is `tests/tracker/snare_stage_b_study.py`, which imports stage A's code, tested by `tests/tracker/test_snare_stage_b.py`. It keeps §7's candidates (pattern bias 0), lag handling and leave-one-track-out logistic score. Every track was played at **−60, −50 and −40 dB** re the mastered file (`decode`'s level; −50 dB is the device level); 5,986 / 6,595 / 6,752 candidates on the 13 tracks. Everything is reported, none of it is a pass mark (owner, §6).

**Pipeline check:** stage A's 38 features with the global threshold reproduce stage A's run exactly on the 11 reviews (normalised 0.479, raw 0.552, run 47224858759). On the 13 they give 0.480 and 0.566.

### 8.1 The decision rule

Each rule sets a per-track threshold from the held-out track's **own score sequence**, causally and without labels, pattern or position (R3). It sees only each score's logit and the fold's global τ, which it uses for the first 16 candidates. Hyper-parameters are chosen inside each fold by an inner leave-one-track-out.
- *global*: stage A's one threshold.
- *quantile*: a running quantile of the scores (stage A's `RunningQuantile`).
- *median+MAD*: running median plus k running mean absolute deviations (the adaptive-threshold form of onset picking, Bello et al. 2005).
- *Otsu*: Otsu (1979) on an exponentially forgotten 32-bin histogram of the score's logit (the online two-cluster split), plus a bias in logit units.
- *KI*: Kittler & Illingworth's (1986) minimum-error split of the same histogram.
- *prior EM*: Saerens, Latinne & Decaestecker (2002): the track's snare prior re-estimated from the scores by EM (online, one step per candidate, Cappé & Moulines 2009) and the posteriors re-weighted.

Mean held-out snare F at −50 dB, fitted and tested at −50 dB. 13 reviews, with the 11 in brackets. Oracle τ is the best single threshold per track, an upper bound that uses the labels.

| features | global | quantile | median+MAD | Otsu | KI | prior EM | oracle τ | AUROC |
|---|---|---|---|---|---|---|---|---|
| normalised (stage A's form) | 0.529 (0.532) | 0.516 | 0.525 | **0.582 (0.589)** | 0.445 | 0.525 (0.492) | 0.676 | 0.889 |
| raw | **0.647 (0.633)** | 0.535 | 0.565 | 0.618 (0.623) | 0.488 | 0.626 (0.563) | 0.738 | 0.936 |
| raw + normalised | 0.628 (0.598) | 0.535 | 0.549 | 0.616 (0.597) | 0.433 | 0.621 (0.552) | 0.729 | 0.928 |
| level-invariant raw | 0.609 (0.549) | 0.538 | 0.557 | 0.588 (0.613) | 0.498 | 0.579 (0.552) | 0.703 | 0.927 |
| level-invariant raw + normalised | 0.610 (0.598) | 0.554 | 0.556 | 0.609 (0.631) | 0.486 | 0.621 (0.551) | 0.724 | 0.928 |

- **Otsu is the one rule that reliably beats the global threshold, and only on the normalised scores:** 0.529 → 0.582 on the 13 reviews and 0.532 → 0.589 on the 11. That closes 36–45% of the gap to the oracle.
- **On the better features no rule is reliably ahead.** On level-invariant raw + normalised, Otsu gains +0.033 on the 11 reviews and −0.001 on the 13. Prior EM goes from −0.047 to +0.011. Read together, the threshold gap (about 0.11 to the oracle) is **not closed** by any of the six rules once the features are good.
- **Prior EM collapses on single tracks:** trance-party 0.154 (13) and 0.000 (11), deep-ambience 0.031 (11). It assumes the class-conditional score distributions are the same on every track (Saerens' premise), and across tracks they are not.
- **The other rules lose everywhere.** A fixed quantile or median+MAD fixes the share of candidates called snares, which runs from 0.09 to 0.53. KI fits two Gaussians to a distribution that isn't two.
- **Otsu is cheap:** a 32-bin histogram (128 B) and O(32) per candidate.

### 8.2 Raw vs track-normalised, across levels

The chip's case is fixed weights meeting a changed level: the fold's −50 dB model and rule applied to the held-out track at −60 and −40 dB. The table gives the mean over the three levels / the worst level, 13 reviews (the 11 in brackets, Otsu only):

| features | global | Otsu | prior EM |
|---|---|---|---|
| normalised | 0.522 / 0.515 | 0.580 / 0.574 (0.581 / 0.569) | 0.516 / 0.503 |
| raw | 0.549 / 0.494 | 0.590 / 0.552 (0.590 / 0.535) | 0.486 / 0.372 |
| raw + normalised | 0.560 / 0.499 | 0.601 / 0.558 (0.535 / 0.419) | 0.526 / 0.468 |
| level-invariant raw | 0.615 / 0.609 | 0.594 / 0.588 (0.621 / 0.613) | 0.579 / 0.574 |
| **level-invariant raw + normalised** | 0.603 / 0.593 | **0.615 / 0.609 (0.636 / 0.631)** | 0.616 / 0.607 |

- **Raw is best at one level and breaks at another.** The raw score has the best single −50 dB number (0.647), but with −50 dB weights it falls to 0.494 at −40 dB.
  - Why: six features are absolute magnitudes. A 20 dB level change moves HFC by 11.1 within-track spreads, raw flux 2.4, noise-band flux 1.9, high flux 1.8, flux 1.7 and bass flux about 1.0. Every other feature moves by 0.04–0.31, including onset strength, the detector activation and SuperFlux (`level_shift`, both runs).
  - The first run's raw model scored the synthetic hats at 1.0 at −40 dB (run 47215475386).
- **Normalising everything is robust but weak** (0.580 / 0.574 with Otsu), and it still inverts on dubstep (normalised Otsu 0.216 on the 11 reviews), where most candidates are drums.
- **Leave the six magnitudes out of the raw half.** "Level-invariant raw" is the raw score without them: dB rises, shares, ratios, frequencies, decays. It holds at every level.
  - Adding every normalised feature (the six magnitudes come back track-relative) gives the best mean and worst level on both truth sets with Otsu: 0.615 / 0.609 (13) and 0.636 / 0.631 (11).
  - On the 13 reviews, level-invariant raw alone with the global threshold ties it (0.615 / 0.609); on the 11 it is behind (0.552 / 0.547 with the measured split of the six).

### 8.3 Per track (level-invariant raw + normalised, −50 dB, held out, 13 reviews)

| track | snare share | AUROC | global | Otsu | prior EM | oracle τ | bands (pre-port) | chip (fitted δ) |
|---|---|---|---|---|---|---|---|---|
| afrobeat-feelgood-groove | 0.43 | 0.933 | 0.758 | 0.756 | 0.790 | 0.813 | 0.588 | 0.581 |
| amapiano-vibez | 0.53 | 0.974 | 0.925 | 0.934 | 0.892 | 0.942 | 0.906 | 0.876 |
| dnb-energetic-breakbeat | 0.33 | 0.981 | 0.702 | 0.833 | 0.789 | 0.902 | 0.462 | 0.343 |
| dnb-liquid-jungle | 0.52 | 0.984 | 0.917 | 0.908 | 0.925 | 0.945 | 0.759 | 0.849 |
| dubstep-edm-halftime | 0.26 | 0.687 | 0.319 | 0.163 | 0.361 | 0.385 | 0.231 | 0.255 |
| edm-trap-electro | 0.28 | 0.957 | 0.695 | 0.710 | 0.643 | 0.721 | 0.404 | 0.424 |
| reggaeton-fuego-lento | 0.09 | 0.981 | 0.614 | 0.545 | 0.676 | 0.777 | 0.384 | 0.520 |
| techno-deep-ambience | 0.15 | 0.946 | 0.667 | 0.628 | 0.685 | 0.689 | 0 | 0 |
| techno-dub-groove | 0.10 | 0.970 | 0.638 | 0.540 | 0.599 | 0.680 | 0.462 | 0.316 |
| techno-machine-drum | 0.13 | 0.931 | 0.388 | 0.500 | 0.369 | 0.661 | 0.444 | 0.417 |
| trance-goa-mantra | 0.12 | 0.998 | 0.648 | 0.613 | 0.758 | 0.951 | 0.324 | 0.333 |
| trance-infected-vibes | 0.10 | 0.888 | 0.384 | 0.365 | 0.426 | 0.506 | 0.466 | 0.459 |
| trance-party | 0.14 | 0.831 | 0.279 | 0.424 | 0.154 | 0.446 | 0.283 | 0.258 |
| **mean** | | **0.928** | 0.610 | 0.609 | 0.621 | 0.724 | 0.439 | 0.433 |

- **Stage A's 0.479 is about 0.61–0.63 now**, whichever rule. The gain is the features (§8.2, §8.4), not the threshold. On the 11 reviews, the chosen score with Otsu was above stage A's and the pre-port band events on every track (mean 0.631, 0.264–0.937).
- **What is left, by track:**
  - **The threshold, where the ranking is near perfect.** Trance-goa (AUROC 0.998: F 0.61–0.76 against 0.951 at its own best threshold), machine-drum (0.37–0.50 vs 0.661), reggaeton (0.55–0.68 vs 0.777), dub-groove (0.54–0.64 vs 0.680). These are tracks where snares are 9–13% of the candidates.
  - **The timbre, on three tracks:** dubstep (AUROC 0.687, coverage 0.50, §7.2), trance-party (0.831) and the new trance-infected-vibes (0.888, oracle only 0.506).
- **Baselines** (mean F at −60 / −50 / −40 dB):
  - The pre-port band events (1.25–8 kHz band-flux sum, δ 0.02, `phase2_study.high_events_preport`): 0.150 / 0.439 / 0.422.
  - **The chip's own `getHighFlux` events at the fitted δ 0.002745** (#242, merged before this run): 0.136 / 0.433 / 0.384, level as a fixed δ on an absolute flux would make them.
  - Before #242 the chip's events fired only at −40 dB (0.160; run 47224858759).

### 8.4 Features

Stage A's 38 features plus 12 cheap ones from the frame dump: raw flux, 5–8 kHz share, noise band against the 5–8 kHz band (dB), 11-band and noise-band flatness, spectral spread, 75% percentile, 1-frame noise decay, 2-frame 5–8 kHz decay, noise-band flux, and the frame's and the noise band's prominence over the second before (dB).
- **The new ones carry weight.** Single-feature within-track AUROC (raw, 13 reviews): noise-band flux 0.785, noise prominence 0.766, prominence 0.720, 5–8 kHz decay 0.679 (hats die fast). Each has the same sign on 11–12 of 13 tracks.
- **Drop-one** (held out, fixed choices, 13 reviews): the noise prominence is the one feature the model clearly leans on (ΔF −0.032, ΔAUROC −0.008). Every other change is small (|ΔF| ≤ 0.011). Next come attack2 (−0.011), the 1-frame noise decay and the noise flatness (−0.009 each), HFC and the 5–8 kHz decay (−0.008 each). On the 11 reviews, the noise and body decays led (−0.017, −0.011).
- **Keep all 50** (owner: as many features as possible). 37 of 50 lower held-out AUROC or F when removed (41 of 50 on the 11 reviews), and none is clearly harmful: the largest gain from removing one is +0.007 F. A model on the 37 reaches 0.632 (0.651 on the 11), but they were chosen on the same held-out tracks, so that is optimistic.
- **Sign consistency:** every noise-band feature, flatness, HFC, rolloff, the 25% percentile and the new decays and prominences have the same sign on 11–13 of 13 tracks. The body-band rises and noise-outlasts-body (8–9 of 13) are the first to drop if the nRF52840 needs room.
- **Cost on the chip** (*derived*): 94 weights in flash. The normalisation's state for 50 features (anchor mean and MAD, 400 B) and the Otsu histogram (128 B) take about 0.55 KB of RAM: inside R6's 1 KB, but most of it (since 2026-12-04 R6 is 4 KB of total rhythm state).

### 8.5 Synthetic snare-role kit (L2)

`synth.kit_track` plays a snare (1–5 kHz noise plus 180/330 Hz body), a hat, a tom (a decaying tone, no noise), a clap (three band-passed noise bursts and a tail, no body), a layered clap+snare, a bass note and a kick. Two alternating bars at 120 BPM for 40 s, at −60/−50/−40 dB, through the harness with the bias off. The final model scores it: fitted on every review at −50 dB, `tests/tracker/snare_stage_b_weights.json`. That was the 13-review run's model until 2026-12-05 and is the 15-review refit since (§8.8).
- **At every level, in both runs:** median score snare 0.995–0.998, clap+snare 0.992–0.997; hat, tom, bass and kick 0.000–0.001. AUROC 1.000. Each run's rule fires on exactly the snares and the clap+snares (19 + 9).
- The raw model failed this at −40 dB (hats at 1.0, AUROC 0.617; run 47215475386).
- **A lone clap scores 0.08–0.15 (0.000 on the 11-review model; 0.66–0.85 on the 15-review refit, §8.8).** A clap without a snare body isn't a snare to this score. The owner counts a clap playing the snare's role as a snare (§6), and the score can't see role, so a lone clap in that role will be missed. The reviewed tracks' claps are layered on snares.
- PR validation's L2 test (`test_snare_stage_b.py -k synthetic_kit`) holds the committed weights to this ranking at all three levels.

### 8.6 Pattern and repetition from the improved events (−50 dB)

| events | truth | top slot match | at human top | occupancy L1 | S3 repPred (no forgetting) | 32-slot table |
|---|---|---|---|---|---|---|
| human snares | 11 / 13 | — | — | — | 0.713 / 0.705 | 0.683 / 0.678 |
| stage A score (§7) | 11 | 6/11 | 0.62 | 1.90 | 0.416 | 0.247 |
| stage B, global threshold | 11 | 9/11 | 0.67 | 1.31 | 0.485 | 0.353 |
| stage B, Otsu | 11 | 7/11 | 0.67 | 1.10 | 0.471 | 0.325 |
| stage B, global threshold | 13 | 10/13 | 0.66 | 1.40 | 0.471 | 0.316 |
| stage B, prior EM | 13 | 10/13 | 0.67 | 1.30 | 0.477 | 0.328 |

- **The better events find the pattern more often.** Occupancy L1 falls from 1.90 to 1.1–1.4, the top slot matches on 9 of 11 and 10 of 13 (stage A: 6 of 11), and S3 `repPred` rises from 0.416 to 0.47–0.49. The human ceiling is 0.71.
- **The rule barely matters here.** The misses that remain are machine-drum (its human map has no clear top), deep-ambience, trance-party and, with Otsu on the 11 reviews, trap (its hats' slot 4).
- **S3 still beats the 16th table on every event stream**, as in §7.

### 8.7 What to keep, and next

- **Keep:**
  - the level-invariant raw features plus every normalised feature, all 50 (best mean and best worst level on both truth sets);
  - **Otsu on the running logit histogram as the decision rule.** It is the only rule at or above the global threshold on both truth sets with these features (worst level 0.609 vs 0.593 on 13; 0.631 vs 0.568 on 11), and it never collapses as prior EM does. The 13-review run's automatic pick was prior EM, by 0.001 in mean over levels. The score's weights don't depend on the rule. **On 15 reviews (§8.8) the procedure picks the global threshold, 0.008 ahead of Otsu**, so this recommendation rests on 11 and 13 reviews only; §8.8 gives the numbers.
  - S3 for snare repetition.
- **Drop:**
  - the six absolute magnitudes as *raw* inputs (they stay as normalised inputs);
  - plain raw + normalised;
  - the quantile, median+MAD, KI and prior-EM rules.
- **Stage C (per-track prototypes) is not indicated.** The gap that remains on named tracks is the threshold, on tracks whose ranking is already 0.93–0.998: trance-goa, machine-drum, reggaeton and dub-groove. A timbre prototype does not move a threshold. The timbre gaps are dubstep, whose ceiling is coverage (the picker's misses, shared with kicks), trance-party and trance-infected-vibes. Stage C would have to gain on those without a larger loss elsewhere, and the literature predicts +1–3 points at best (§1.2).
- **Recommended next step: stage D, reported only** (approved by the owner 2026-12-05; design and test plan in §9). Port the score (94 weights, the anchored normalisation, the Otsu histogram) to both chips as stream and harness fields, behind §5's stage D gates: L3 parity on the reviews, L4 byte-identical outputs, L6 on both chips, heap and `frames_late` 0.
- **An open question, research first:** a threshold that lands right on sparse-snare tracks. On the four tracks above every rule tried sits well below the oracle. Any fix must stay label-free and pattern-free.

### 8.8 The refit on 15 reviews (2026-12-05)

The committed weights were the 13-review run's, with that run's pick, prior EM. They are refitted on all 15 complete reviews by the same procedure (`snare_stage_b_study.py`, unchanged): the same 50 features, every choice inside the fold, the chosen (variant, rule) the best mean over −60/−50/−40 dB of the from-−50 held-out F, and the final model chosen the same way on every review at −50 dB.
- **Run:** tracker-study **47467400896**, after its test gate passed. The gate now includes stage B's own held-out leak test: `test_held_out_scores_show_no_leak` runs the study's fold path on private tracks, and a variant trained on the held-out track must fail it.
- **Reproduces:** run 47318443054 (15 reviews, 2026-12-04) to the last digit, except the pattern table, which reads the corrected human grid (blinky-corpus#57).
- **Truth:** 15 reviews, 2,077 snares at −50 dB; 7,367 / 8,013 / 8,173 candidates at −60 / −50 / −40 dB.

**Held-out F, level-invariant raw + normalised, from −50 dB (mean over the three levels / worst level):**

| rule | 13 reviews (old weights' run) | 15 reviews (refit) |
|---|---|---|
| global | 0.603 / 0.593 | **0.625 / 0.622** |
| Otsu | 0.615 / 0.609 | 0.617 / 0.611 |
| prior EM | **0.616 / 0.607** | 0.566 / 0.561 |

Matched at −50 dB the refit's means are global 0.629, Otsu 0.612, prior EM 0.569 (oracle τ 0.722, AUROC 0.933). The pre-port band events score 0.436 and the chip's own `getHighFlux` events 0.422.

**The procedure's choice is not stable at this much truth:**
- **Across truth sets** it went from prior EM (13 reviews, by 0.001) to global (15, by 0.008). Prior EM fell 0.050. Its worst tracks at −50 dB are trance-infected-vibes 0.179 (global 0.636), trance-party 0.203 (0.435) and the new techno-minimal-01 0.389 (0.496): the collapse on single tracks that §8.1 named.
- **Leaving one track out of the 15** keeps global on 13 and gives Otsu on 2 (without dubstep, by 0.003; without trance-infected-vibes, by 0.003). Where global stays, it leads by 0.0005 (without goa) to 0.021.
- **The global threshold itself moves.** The outer folds chose τ from 0.10 to 0.35 (0.15 and 0.20 five times each). The final model's τ is 0.15, against 0.35 in the 13-review model.

So the documented procedure gives global on 15 reviews, and that is what the file records. Global and Otsu are within 0.01 and trade places with one track. Prior EM is clearly behind. No pick is made here beyond the procedure's.

**Old → new weights** (`snare_stage_b_weights.json`):
- variant inv_both (unchanged); rule prior EM → global;
- λ 10 (unchanged); τ 0.35 → 0.15; π 0.265 → 0.240;
- the bias −16.30 → −12.57;
- the 94 feature weights correlate at 0.95, with a largest change of 3.7 and a sign change on 20, all small.

**On the synthetic kit (L2), the refit:**
- ranks snares and clap+snares above hats, toms, bass and kicks at every level, AUROC 1.000 (median score 0.985–0.998 against at most 0.002);
- **scores a lone clap 0.66–0.85**, where the 13-review model scored it 0.08–0.15, and its global τ of 0.15 fires on all 10 claps. The owner counts a clap in the snare's role as a snare (§6). The score still can't see role, so it would now also take a lone clap that isn't one.

**Pattern from the refit's events (−50 dB):**
- top slot on 10 of 15;
- mean at the human top 0.69;
- occupancy L1 1.32;
- S3 `repPred` 0.493 and the 32-slot table 0.342, against 0.718 and 0.688 for the human snares.

## 9. Stage D: the score on both chips, reported only. Design and test plan (2026-12-05)

**Owner, 2026-12-05: stage D is approved.** Port the score to both chips as reported-only stream and harness fields, behind §5's gates. Then the coupled-rhythm plan's §7 item 6: the score gives the tracker snare evidence, and a snare section memory beside S3's kicks is scored by T3s. This section is the design and the full test plan, written before anything is built or measured (coupled-rhythm plan R9). No real-track number from stage D is reported until every layer below that applies passes, its mutants included.

**Reported only (R1).** Nothing reads the score, its events or the memory: no LED, picker, period, phase, bias or pattern decision changes. Every pre-existing output is byte-identical with stage D on or off (L4). The same code runs on both chips. Only the weight table and the feature set differ, and the nRF52840's is trimmed by measured impact (D.6).

### D.1 Sound, not role: how stage D handles the lone clap

The 15-review refit (§8.8) scores a lone clap 0.66–0.85, and its τ of 0.15 fires on every lone clap in the kit. **The score reads sound, not role.** That is not a fault stage D can fix inside the score. Role is where a hit sits in the track's own pattern, and the score is timbre-only by construction: R3, `assert_timbre_only`, the leak test. A position input would be the loop R3 forbids: occupancy, then the score, then occupancy again. So stage D keeps the two apart:
- **Sound: the raw score, reported for every candidate.** The stream reports `snp` (the score p of the last decided candidate) and the harness reports every candidate's p. The timbre event (p ≥ τ, the committed rule) is reported beside it as `sne` (a running count). Any other rule (Otsu, prior EM, a different τ) can be applied offline to the reported p without touching the chip. No rule's state is carried on the chip beyond the one threshold (D.3).
- **Role: separate evidence, downstream, reported only.** The snare memory (D.7) learns from the timbre events only. Its reported verdict for each event says whether the event fell where the memory predicted a snare, in the held cycle's bins, before the event was learned. A pattern break is a verdict, never a deletion. Nothing the memory computes reaches the score, the threshold or the candidates.
- **What role-from-recurrence can and can't do, stated now:** a clap that recurs in its own slot becomes a predicted slot whatever its musical role, so a recurring percussion clap off the snare's slot is "in pattern" too. T3s scores it as a false snare prediction, and the report shows it. **No beat-3 rule, and no rule about where a snare falls** (owner, §6: guidance, not to be codified). Occupancy is learned per track, at whatever cycle the tracker holds (R5).
- **No pass marks** (owner, §6): every number is reported per track and as a mean, with the misses.

### D.2 Candidates on the chip: an un-biased shadow of the main picker (R3)

Stage A/B's candidates are the main SuperFlux picker's onsets with the pattern bias off (`--onset-pattern-bias=0`). On the chip the main picker runs with the bias on (default 0.3), and RhythmSignals' presence picker covers less (mean coverage 0.740 against 0.888, §7.2). So:
- **A shadow decision inside `AudioTracker::pickOnset`.** The ODF history doesn't depend on the bias (`odfHistory_` takes every step's ODF). Only the threshold and the gap counter do. The shadow tests the same step at `mean + delta` (no `patternBias`) with its own gap counter, and its strength is the same `act`. State: one `uint32_t` gap counter and one float. With the bias at 0, or below the 0.3 confidence gate, it equals the main picker step for step.
- **A candidate is the first frame of a run of shadow pulses** (stage A's `candidate_frames`). Two candidates are therefore at least 2 frames apart. At SuperFlux's 2 steps per frame with W5 = 2 frames they can be exactly 2 frames apart.
- **R3 on the chip:** the shadow's candidates, and so every snare output, are byte-identical at `--onset-pattern-bias=0` and `0.3`. The main picker is untouched: its onsets are byte-identical with stage D on or off.

### D.3 The score, as committed, computed the way the chip can

**Inputs per spectral frame** (the harness frame dump's columns, which define the reference's inputs):
- the compressed magnitudes (`getMagnitudes()`), summed into the dump's 11 bands (edges 1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 128 bins);
- the globals `act`, `superflux`, `flux`, `bassflux`, `rawflux`, `highflux`, `hfc`, `flat`, `crest`, `cent`, `roll`;
- the band half-wave fluxes. The scorer reads only two sums of them: the noise bands' (6–9) and all 11. They need the previous frame's magnitudes, which `SharedSpectralAnalysis` overwrites before the tracker runs (`savePrevCompressedMagnitudes`). So it computes the two sums in `process()` before that, as the dump does (plain difference, per-bin mean per band). That costs 8 B and about 127 compares a frame. A 512 B copy of the magnitudes would cost far more.

**The 50 features** are stage B's `features_b`, unchanged in definition (EPS 1e-5, dB = 20 log10(x + EPS), the 11-band percentiles, flatness and spread). The model is stage B's `inv_both`: 44 level-invariant raw features plus 50 track-normalised ones.

**Timing: decided 2 frames late** (§1.5: published classifiers peak 16–32 ms after the onset; only reported fields wait).
- **At the candidate frame n:** 42 features use frames n−1 and n (and the prior second, for the prominences). Their z values come from the normaliser's state before this candidate. Their part of the logit is summed, and their normaliser entries are updated.
- **At n+1:** the maxima of the allT, noise and body dB for the 1–2 frame attacks, and the noise level for `decay1_noise`.
- **At n+2:** the 8 delayed features (`attack2`, `noise_attack2`, `body_rise2`, `decay1_noise`, `decay2_noise`, `decay2_body`, `noise_outlasts_body`, `decay2_top`), their z values, the rest of the logit, then the shared normaliser weights, and the decision.
- **Why this equals the reference's row-by-row order:** no other candidate can arrive before n+2 (D.2). At n+2 the old candidate is finished first, then a new one at n+2 starts with the old one fully learned. One pending slot holds about a dozen floats, not 50.
- **The normaliser** is stage A's `normalise` (the anchored mean, the MAD, the running quantile of strength; α 1/32, min_seen 8, z clipped at ±6, z = 0 when MAD = 0). It runs continuously from boot, as the reference runs from a track's start. The first 8 candidates get no score (an explicit flag: no NaN under -Ofast).
- **The prominences** are the mean of allT and of the noise band over the k frames before n (k = 62 in stage B; fewer at boot). They are kept in a float ring of k frames per band and summed only at candidate frames.
- **The decision is stage B's committed rule, the global threshold:** event iff logit ≥ logit(τ), which equals p ≥ τ. p = σ(logit) is reported. Otsu (+128 B) stays offline on the reported p: within 0.01 of global, it trades places with one track (§8.8).

**The cut-off on the chips is 0.05, not the fit's 0.30 (2026-12-13).** A snare heard through the mic scores lower than on the clean audio the fit used. The number and its test on both chips are in the coupled-rhythm plan's §9, "The host on the chips' own mics". A refit (`snare_stage_d_study.py`) writes the clean-audio number back into the weights file, so set the cut-off again after one.

**The weights are refitted on exact inputs, then fixed.** Stage B fitted on the frame dump at `%.5f`, while the chip computes in float32. The harness gains `--frame-features-exact=1` (every column at `%.9g`, which round-trips a float32). The refit (D.6) uses the unchanged stage B procedure on exact dumps, with the rule fixed to global, since that is what the chip carries. The report gives the committed model's held-out F on exact inputs beside the refit's, so the effect of precision is measured, not assumed. A generator writes `blinky-things/audio/SnareWeights.h` from the JSON, and a test fails if the two differ.

### D.4 Where it lives, what it reports

- `blinky-things/audio/SnareScore.h`, header-only, owned by `RhythmSignals` and fed by `onFrame` from a `SnareFrame` struct (the shadow pulse, the globals, the magnitudes pointer, the two band fluxes). That way `rsBytes` (`sizeof(RhythmSignals)`) counts it and `rsUs` times it.
- **Stream:**
  - `snp`: the last decided candidate's p (null until one is decided);
  - `sne`: snare events since boot;
  - `snc`: candidates decided since boot (`sne/snc` is the event share; stage B measured 0.09–0.53 per track).
- **Harness:**
  - columns `snare_p` and `snare_event` (on the frame each candidate is decided);
  - `--snare-dump=PATH`: one row per decided candidate, holding its frame, the shadow strength, the 50 raw features, the 50 z values, the logit, p and the event. It is a chip output, compared to the reference, never fed into it;
  - `--no-snare=1` (L4);
  - the dump's new `upulse` column (the shadow's strength), so the reference reads the chip's candidates at any bias.
- blinky_time's rhythm-signals check gains the three fields (as #569, #573, #578 did), in its own PR.

### D.5 Cost (derived; L6 measures)

| item | RAM |
|---|---|
| normaliser: anchor mean and MAD per normalised feature (8 B each), the strength quantile, the shared weights | 8·N_z + 22 B |
| prominence rings, k frames × the bands kept | 4·k per band |
| the previous frame's 11 band totals | 44 B |
| pending candidate, outputs, counters | ~70 B |
| shadow picker (`AudioTracker`, outside `rsBytes`) | 8 B |
| **full score (N_z = 50, k = 62, both bands)** | **≈ 1.03 KB** |

- **CPU:** about 140 adds per frame for the bands; per candidate (at most one every 2 frames, 31 a second; one pending candidate at a time, D.2), 94 multiply-adds, about 30 `log10f` and one `expf`, plus 2k adds for the prominences. Well under 10 µs a frame on average on the nRF52840 (*derived*; wrong: the libm logs cost about 70 µs a frame on the box, D.10 item 2).
- **The weights** (94 + bias, or fewer on the nRF) are `const` tables in flash.

### D.6 The nRF52840: the full score doesn't fit; trimmed by measured impact

**R6's arithmetic** (2026-12-05):
- `rsBytes` is 3164 B. The kick-evidence work, which has priority, estimates about 200 B (120–320).
- That leaves about 610–730 B, against the full score's ~1.03 KB.
- The full score goes on the ESP32-S3 (R6 binds the nRF52840).
- The nRF52840 gets the variant that loses least, chosen by measurement. The 4 KB cap is the owner's (#283) and stage D doesn't touch it.

**The levers are the two things that take RAM.** Raw features cost nothing to keep (computed per candidate).
- **Normalised features:** none (the `inv` variant: no normaliser at all); the six level-dependent magnitudes only (`flux`, `bassflux`, `rawflux`, `highflux`, `hfc`, `noise_flux`, which are absent from the raw half); all 50.
- **Prominence rings:** none (both prominences dropped); the noise band only at k = 62; both at k = 16, 31 and 62.

**Study `snare_stage_d` (CI, after PR 2's tests pass):**
- every complete review at −60, −50 and −40 dB on exact dumps;
- for each of the 15 combinations, stage B's procedure with the rule fixed to global: λ and τ by the inner leave-one-track-out, the outer leave one track out, fitted at −50 dB, tested at all three levels;
- reported per variant: its RAM by D.5's formula (a C++ unit test holds `sizeof` to the formula for each configuration), the held-out mean and worst-level F, AUROC and the per-track F;
- the full variant's result beside the committed weights on the same exact inputs;
- **chosen for the nRF52840:** the variant with the best mean-over-levels held-out F whose RAM fits the budget left once the kick work's `sizeof` is known. The per-variant table goes to the owner if no variant within the budget is within 0.02 of the full score's F;
- its final weights are fitted on every review, as for the S3.

The memory's T3s (D.7) joins this table once it exists, since the owner judges by pattern prediction.

### D.7 The snare section memory and T3s (plan §7 item 6, second half)

**What §9 of the plan already measured, with perfect snare evidence** (the human snares at the chip's own cycles and lock), mean T3s at h = 1:
- S3's 1× counts 0.205, the pattern-sequence table 0.435, the cycle choice 0.414 (the oracle bar 0.494).
- The 1× can't hold a backbeat on a beat cycle; the table and the bar can.

**Stage D measures the same forms on the chip's own snare evidence** (study `snare_memory`, CI). The references are each L3-proven equal to the chip's code:
- `Q8Repetition` (S3);
- `pattern_sequence_ref.TableRef`;
- `cycle_choice_ref`.

They run on the chip's timbre events at the chip's own cycles and lock, from the harness at the default bias. The rules:
- **The chip's causality is modelled:** an event counts for a cycle only if it was decided (2 frames after its candidate) by the frame the cycle is scored at. A reference that reads events decided after the wrap is a must-fail mutant.
- **Event times** are the candidate frames, on the label clock at the harness's known onset lag (`harness_lag`).
- **Per complete review:** T3s at h = 1, 2 and 4 for each form, beside the perfect-evidence ceiling (the same forms on the human snares), with the misses.
- **Plus the role verdict's numbers:** the share of events in pattern, and its precision against the human snares, per track.

**On the chip.** The memory forms cost 352 B (S3-style counts), 764 B (the table) or 916 B (the cycle choice) on top of the score.
- **The ESP32-S3** has room: the form the study finds best is ported there, reported only, with its own L1–L6, as a later PR.
- **The nRF52840** can't hold any of them beside the trimmed score under R6 with the kick work. The measured trade-off (score variant and memory form against T3s and RAM) goes to the owner. Nothing is dropped in advance.

### D.8 Test plan (every layer before any measurement; expected values derived in the tests, never from the reference's output)

**L1: the stage-D reference** (`tests/tracker/snare_stage_d_ref.py`, written from this section: a frame-by-frame streaming class in float64, the chip's order and pending scheme; `test_snare_stage_d.py`). Two implementations check each other: the vectorised study code (`features_b`, `normalise`, `predict`) and the streaming reference.
- On random frame dumps (dense candidates, candidates exactly 2 frames apart, quiet bands at 0, energies below EPS), the streaming reference's features, z and p equal the study's to 1e-9.
- **Candidates:** the first frame of each pulse run only; a run of 3 pulses gives one candidate.
- **Normaliser:** no score for the first 8 candidates; z clipped at ±6; MAD 0 gives z = 0; the anchor updates only at or above the strength quantile it is judged against.
- **Prominence:** the k frames before n, never n itself; fewer at boot (frames 0..n−1); k = 16, 31, 62 and 0.
- **Decision:** event iff p ≥ τ, at exactly τ included; equal to logit ≥ logit(τ) on a grid around τ.
- **The weights header** equals the JSON (generator round trip).
- **Variants (D.6):** each variant's feature mask selects the named columns and nothing else; the RAM formula's known values.

**Mutation (§3.3), as must-fail cases running the real reference:**
- the normaliser updated before the candidate's z (look-ahead);
- the delayed features read at n instead of n+1 or n+2;
- the prominence window including frame n;
- a second candidate at n+2 started before the pending one is finished;
- candidates on every pulse frame, not run starts;
- EPS 1e-6;
- the anchor gated after the quantile's update;
- a slot or phase feature name passed to the score (`assert_timbre_only`);
- the memory reading an event decided after the wrap (D.7);
- the header with one weight changed.

**C++ units** (`tests/unit/test_snare_score.cpp`, -O1 and -Ofast with UBSan):
- known-answer frames: a step in each band, the pending timing, candidates 2 frames apart, the normaliser warm-up;
- no NaN or Inf from zero spectra or a zero MAD;
- `sizeof` for each variant against D.5's formula.

**L2: the harness on synthetic audio:**
- **The snare-role kit** at −60, −50 and −40 dB, from the chip's own `snare_p`: snares and clap+snares rank above hats, toms, bass and kicks (stage B's §8.5 check, now on chip outputs).
- **The lone clap is reported, not asserted:** its p and event per level are printed. The kit's lone clap sits on step 4 of bar 2, where bar 1 has its snare, so the kit already plays a clap in the snare's role.
- **Two new kit variants, for D.1's role verdict:**
  - a lone clap on the snare's slot every bar;
  - claps at random 16ths.
  - Both score as sound. The memory's verdict calls the first in pattern after learning and the second mostly out. The derived bounds are in the test.
- **The A scenarios:** A8 (hats only) gives no events, or the count is recorded if any; A9 (room noise) gives no candidates; A4–A6 give snare events on the truth's snares (recall derived from the truth, recorded).

**L3: parity of the C++ with the reference:**
- on A1–A13, the kit and every complete review, at the default bias 0.3, on exact dumps;
- candidates identical (integers);
- every feature within 1e-4 relative or 1e-6 absolute (float32 against float64);
- p within 1e-4;
- events identical, except candidates within 1e-4 of τ, which are counted and listed (at most 3 per track);
- the snare dump is compared row by row;
- chip-side mutants on the recorded output must fail: a z computed one candidate late, p from a weight table one entry shifted.

**R3:** every snare output (dump, columns, stream fields) byte-identical at `--onset-pattern-bias=0` and `0.3`, on A1–A13 and the reviews. At bias 0 the shadow strength equals the main pulse on every frame.

**L4: no influence:** with `--no-snare=1`, every pre-existing output is byte-identical on A1–A13 and all 18 corpus tracks: the harness rows without the new columns, the trace, the pattern, the pattern-sequence and the cycle-choice dumps, and the frame dump without `upulse`. The main picker's onsets are among them. The score really ran in one run and not in the other.

**L6, both chips (the firmware PR's hardware gate):**
- `snp`, `sne` and `snc` present and in range;
- `rsBytes` per chip: the nRF52840 under 4 KB with the kick work's `sizeof`;
- `rsUs` within 200 µs on the nRF52840, and `rsMaxUs` reported;
- heap reported and `frames_late` 0;
- **the owner's reviews through the box's rig:** the chip's `sne` and `snc` per track against the harness's on the same audio, within noise. This needs the box's validation run, and is reported as run.

**L5, only after all of the above:**
- the chip's snare events against the human snares per track (F at ±50 ms), beside stage B's offline F on the same reviews;
- then D.7's T3s, recorded in the plan's §9 and §7 status table as reported only, misses included.

### D.9 The PRs, in order

1. **This design and test plan** (docs only).
2. **Reference, tests and mutants, and the refit and trim study:**
   - the harness's `--frame-features-exact`, host-only, so the firmware image is unchanged;
   - `snare_stage_d_ref.py` and its L1 tests and mutants;
   - the `snare_stage_d` study with its L0.
   - Then the CI study run (refit and D.6's variants), and the weights committed in their own PR.
3. **Firmware on both chips:**
   - the shadow picker, the band fluxes, `SnareScore.h`, the stream fields, harness columns and dumps;
   - C++ units, L2, L3, R3, L4 and L6 (heap, `frames_late` 0, `rsBytes`, `rsUs`);
   - the blinky_time PR for the box's field check.
4. **The memory study and T3s (D.7)**, with its L0, then its run, recorded in the plan's §9 and §7 table.
5. **Later, by measurement and the owner's choice:** the chosen memory form on the S3, and on the nRF52840 only if the trade-off allows.

**If a test contradicts this design,** the PR says so and this section records it.

### D.11 L5: the chip's snare events and the memory forms (2026-12-06)

Study `snare_memory` (run 47600501220). The record is the coupled-rhythm plan's §9, "Snares in the pattern".
- **The events:** F 0.697 against the human snares, in-sample (0.637 held out). The chip's old high-band events score 0.422.
- **As memory evidence, T3s h = 1** (1× / table / chosen / bar oracle):
  - snare events 0.099 / 0.249 / **0.299** / 0.358;
  - high-band events 0.187 / 0.212 / 0.231 / 0.239;
  - human ceiling 0.214 / 0.434 / 0.408 / 0.492.
- **The proposed bar** (chosen: mean up, no track down by more than 0.02) **is missed.** The mean is +0.067, and 9 of 15 tracks are up, but 6 fall by more than 0.02. techno-dub-groove's 0.251 → 0 is S3's silence gate meeting sparse false positives in a snare-free intro. The memory learns 40 s of "no snare" and can't learn the later backbeat without forgetting. It is not a bug (plan §9).
- **The role verdict (D.1):** in-pattern events are more often real snares than out-of-pattern ones on 11 of 13 tracks.
- **A section reset that doesn't depend on silence** (plan §4.7, 2026-12-06; offline, #329): Page's CUSUM per slot, resetting the memory when a quiet slot starts to repeat. It passes every test layer but misses the bar too: 0.286 chosen, 7 tracks down. It fires on techno-dub-groove 21 s into the backbeat (0 → 0.046), and costs techno-minimal-emotion 0.24. The kick memory isn't hurt (+0.006). The port waits (plan §9).

### D.10 As built, and what the tests and the trim study found (2026-12-05)

**PRs:**
- #309: this design.
- #312: the streaming reference `snare_stage_d_ref.py`, its tests and 7 must-fail mutants, the harness's `--frame-features-exact`, and the trim study `snare_stage_d_study.py`.
- #315: the firmware on both chips, with the study's weights.

**The trim study** (tracker-study run 47572337841, after its test gate):
- **Setup:** 15 complete reviews, 2,077 snares. Exact dumps; the global rule; every variant fitted leave one track out at −50 dB and tested at −60, −50 and −40 dB.
- **Budget:** the nRF52840's is 696 B, R6's 4096 B less `RhythmSignals` with the kick evidence (3400 B, #313).

| variant | RAM | mean F over levels | worst level | AUROC −50 |
|---|---|---|---|---|
| all normalised, both rings at 31 frames | 820 B | 0.641 | 0.636 | 0.929 |
| **the six magnitudes normalised, both rings at 31 frames (both chips)** | **468 B** | **0.637** | **0.634** | 0.928 |
| the six normalised, the noise ring at 62 | 472 B | 0.633 | 0.632 | 0.931 |
| nothing normalised, both rings at 31 | 428 B | 0.629 | 0.624 | 0.928 |
| the full score (D.3: all normalised, both rings at 62) | 1068 B | 0.616 | 0.610 | 0.929 |
| all normalised, no rings | 564 B | 0.570 | 0.565 | 0.905 |
| nothing normalised, no rings | 188 B | 0.531 | 0.527 | 0.886 |

(All 15 variants are in the run's step summary.)

- **The full score is not the best.** A one-second prominence window (62 frames) scores below half a second (31 frames) whichever features are normalised. Normalising the six level-dependent magnitudes keeps nearly all of what normalising all 50 gives.
- **The choice.** Both chips carry the six-normalised, 31-frame variant: 468 B, mean F 0.637.
  - It is the best variant that fits the nRF52840.
  - On the ESP32-S3 the only variant above it is 0.004 better at 820 B. That gap is well inside this truth's known instability (§8.8: the procedure's pick changes when one track is left out).
  - So no variant has earned the S3 more RAM, and one configuration on both chips keeps the L3 simple. `SnareWeights.h` holds the two configurations separately, so the S3 can take another by a regenerated header.
- **The kit:**
  - The chosen model ranks snares and clap+snares above hats, toms, bass and kicks at every level (AUROC 1.000).
  - **It scores the lone clap 0.013–0.033 and doesn't fire on it**, where the full refit fired at 0.55–0.80. That is a property of these features, not a role rule. The kit's lone clap is on bar 2's snare slot, so this model would miss a clap playing the snare's role (D.1). Reported, not chosen for.
- **The committed stage B weights on the same exact inputs:** 0.695 in-sample (they were fitted on these tracks), against the refit's 0.616 held out. The precision of the dump didn't change the model's ranking (AUROC 0.956 in-sample).

**What the firmware tests found:**
1. **The nRF52840 core builds C++11.** Static constexpr member arrays didn't link, and the ESP32-S3's `xtensa/config/specreg.h` defines `EPS` as a macro. The tables now live at namespace scope behind constexpr functions, and the constant is `EPS_DB`.
2. **The score's logs cost the nRF52840 about 70 µs a frame.**
   - `rhythm_signals_cost` read 215–262 µs on the box, against 150–196 µs on staging.
   - With float-only `log2Fast`/`exp2Fast` (accurate to about 1e-7, unit-tested against the libm) it reads 187 µs, inside the 200 µs rule. `rsMaxUs` fell from 8790 to 5860 µs.
   - The newlib float log and exp likely go through soft double on the M4F.
   - The derived "< 10 µs a frame" (D.5) was wrong for that reason.
3. **The corpus R3 compared the shadow's strength between an exact and a rounded dump.** It is now compared at the rounded dump's precision; every snare dump is byte-identical across the bias.

**L3, R3 and L4 on all 18 corpus tracks** (`rhythm_signals_corpus.py`, pre-weights run on #315; both configurations then held stage B's weights):
- every candidate identical; max |Δp| 1.2e-6 to 6.3e-6 per track;
- no events differing at τ, and no constant-feature z differences;
- every snare output byte-identical at bias 0 and 0.3;
- every other output byte-identical with the score off.
The run with the chosen weights repeats this as the PR's gate.

### D.13 The review's fixes and the two lone-clap kits (2026-12-07)

The record is the coupled-rhythm plan's §9, "The snare review's fixes".
- **The refit with the L2 grid past 10** (λ to 1000; the folds now choose 30 or 100) and the known lag gives λ 30 and the same trim choice (468 B, held-out F 0.634). `SnareWeights.h` is regenerated from it.
- **tau by held-out T3s** falls to 0.20, on a curve flat from 0.05 to 0.45 within the noise. Against the fold's F tau it gains +0.008 (within noise), with goa and techno-minimal-01 down 0.15.
- **D.8's two lone-clap kits** (`synth.clap_kit_track`; L2 in `test_snare_score_harness.py`):
  - **slot** (a lone clap on 2 and 4, breakbeat kicks): both chips score the clap at a median p of 0.05 and never fire, so the memory misses a lone-clap backbeat;
  - **random** (2 claps a bar at random 16ths): 14 of 40 claps fire, all out of pattern;
  - **with perfect-sound claps**, the memory's verdict is 1.000 in pattern (slot) against 0.050 (random).
  - The verdict reads role once the sound is detected. The trimmed features don't detect a lone clap. No position rule is made of it.

### D.12 The normaliser across tracks (review of 2026-12-07)

**The gap.** The score's normaliser (the anchored means, the MADs and the strength quantile) is track-relative by design, and the weights were fitted with it starting fresh on every track. On the chip it ran from boot, reset only by `RhythmSignals::reset()`, so a new song inherited the old song's anchors for the first 30-60 s of candidates (α = 1/32 on the anchors, which move on about a quarter of the candidates).

**The signal the chip has.** S3's silence clock: no kick event for 2 s freezes its counts, and 30 s more resets them as a new track (IDyOM empties its short-term model per piece; `repetition.py`). The chip has no other song-change signal; a DJ mix with no gap gives none, and the normaliser then adapts at its own rate, as before.

**The change (both chips, reported only).** At the silence's first reset (S3 resets again on every cycle until a kick returns, but the signal fires once), `RhythmSignals` calls `SnareScore::newTrack()`. The normaliser restarts, warm-up included, at the next candidate. A candidate pending at the signal finishes on the old state. The rings and the previous frame are the audio's own and stay. The flag fills a padding byte, so `rsBytes` is unchanged (4088 B on the nRF52840).

**Tests.**
- **C++:** after `newTrack()` the next candidates repeat the warm-up and then equal a fresh score on the same candidates; a pending candidate is scored on the old state; the size holds. 35 s of silence leaves a restart pending, 20 s (a freeze) doesn't.
- **Reference:** `SnareRef(restarts=...)`, the harness's `--snare-restarts`. After the signal the z values equal stage A's `normalise` run on those candidates alone. A signal at a candidate's own frame takes the next candidate (must-fail mutant: `>=`). No signals is today's reference.
- **L3:** two tracks with 37.5 s of hats between them give one signal; both configurations equal the reference given it, and fail without it. The corpus L3 now reads every run's signals.
- **L4:** every other output is unchanged.

## Sources

**Drum transcription, per-class results**
1. Wu, Dittmar, Southall, Vogl, Widmer, Hockman, Müller, Lerch. "A Review of Automatic Drum Transcription." IEEE/ACM TASLP 26(9):1457–1483, 2018. https://musicinformatics.gatech.edu/wp-content_nondefault/uploads/2018/05/Wu-et-al.-2018-A-review-of-automatic-drum-transcription.pdf; per-instrument values: https://www.audiolabs-erlangen.de/resources/MIR/2017-DrumTranscription-Survey/ [V], [V-site]
2. Vogl, Widmer, Knees. "Towards Multi-Instrument Drum Transcription." DAFx 2018. https://arxiv.org/pdf/1806.06676 [V]
3. Zehren, Alunno, Bientinesi. "ADTOF: A Large Dataset of Non-Synthetic Music for Automatic Drum Transcription." ISMIR 2021. https://archives.ismir.net/ismir2021/paper/000102.pdf [V]
4. Zehren et al. "High-Quality and Reproducible Automatic Drum Transcription from Crowdsourced Data." Signals 4(4), 2023. [V]
5. Zehren et al. "In-depth performance analysis of the ADTOF-based algorithm." ISMIR 2024. https://zenodo.org/record/14877515/files/000119.pdf [V]
6. Riley, Dixon. ISMIR 2024 late-breaking demo. https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2024/482_lbd.pdf (tables also in arXiv 2509.24853) [V]
7. Weyers, Uhle, Müller, Lang. STAR Drums. ISMIR 2025. [V]
8. Jacques, Röbel. "Automatic Drum Transcription with Convolutional Neural Networks." DAFx 2018. https://dafx.de/paper-archive/2018/papers/DAFx2018_paper_59.pdf [V]
9. Jacques, Röbel. "Data Augmentation for Drum Transcription with Convolutional Neural Networks." EUSIPCO 2019. https://arxiv.org/pdf/1903.01416 [V]
10. Cartwright, Bello. "Increasing Drum Transcription Vocabulary Using Data Synthesis." DAFx 2018. https://dafx.de/paper-archive/2018/papers/DAFx2018_paper_60.pdf [V]
11. Callender, Hawthorne, Engel. "Improving Perceptual Quality of Drum Transcription with the Expanded Groove MIDI Dataset." arXiv 2004.00188, 2020. [V]
12. Southall, Stables, Hockman. ISMIR 2017 (soft attention): mean-instrument F only, no per-class SD. https://archives.ismir.net/ismir2017/paper/000146.pdf [V]
13. Paulus, Klapuri. "Drum Sound Detection in Polyphonic Music with Hidden Markov Models." EURASIP JASMP 2009, 497292. [V]
14. Gillet, Richard. ISMIR 2007: see the literature record. [V]

**Adaptation and per-track models**

15. Yoshii, Goto, Okuno. "Automatic Drum Sound Description for Real-World Music Using Template Adaptation and Matching Methods." ISMIR 2004. https://archives.ismir.net/ismir2004/paper/000172.pdf [V]
16. Yoshii, Goto, Okuno. "Drum Sound Recognition for Polyphonic Audio Signals by Adaptation and Matching of Spectrogram Templates With Harmonic Structure Suppression." IEEE TASLP 15(1), 2007. https://repository.kulib.kyoto-u.ac.jp/dspace/handle/2433/50283 [V] (its Table III condition numbers are images, not verified)
17. Sandvold, Gouyon, Herrera. "Percussion Classification in Polyphonic Audio Recordings Using Localized Sound Models." ISMIR 2004. https://archives.ismir.net/ismir2004/paper/000150.pdf [V]
18. Gillet, Richard. ISMIR 2005 (noise-subspace features, automatic localized model). https://archives.ismir.net/ismir2005/paper/000061.pdf [V]
19. Gillet, Richard. "Transcription and Separation of Drum Signals from Polyphonic Music." IEEE TASLP 16(3), 2008. [U] (abstract only)
20. Paulus, Klapuri. "Model-Based Event Labeling in the Transcription of Percussive Audio Signals." DAFx 2003. https://dafx.de/paper-archive/2003/pdfs/dafx77.pdf [V]
21. Wu, Lerch. "Drum Transcription Using Partially Fixed Non-Negative Matrix Factorization with Template Adaptation." ISMIR 2015. [V]
22. Wu, Lerch. "Automatic Drum Transcription Using the Student-Teacher Learning Paradigm with Unlabeled Music Data." ISMIR 2017. https://archives.ismir.net/ismir2017/paper/000148.pdf [V]
23. Dittmar, Gärtner. "Real-Time Transcription and Separation of Drum Recordings Based on NMF Decomposition." DAFx 2014. https://dafx14.fau.de/papers/dafx14_christian_dittmar_real_time_transcription_a.pdf [V]
24. Röbel, Pons, Liuni, Lagrange. "On Automatic Drum Transcription Using Non-Negative Matrix Deconvolution and Itakura Saito Divergence." ICASSP 2015. https://hal.science/hal-01261256 [V]
25. Battenberg, Huang, Wessel. "Toward Live Drum Separation Using Probabilistic Spectral Clustering Based on the Itakura-Saito Divergence." AES 45th Conference, 2012 [U]; Battenberg, PhD thesis, UCB/EECS-2012-250 [V-pre]
26. Wang, Salamon, Cartwright, Bryan, Bello. "Few-Shot Drum Transcription in Polyphonic Music." ISMIR 2020. arXiv 2008.02791 [V]
27. Arazo, Ortego, Albert, O'Connor, McGuinness. "Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised Learning." IJCNN 2020, arXiv 1908.02983 [V]

**Separation**

28. FitzGerald. "Harmonic/Percussive Separation Using Median Filtering." DAFx 2010. [V]
29. Böck, Widmer. "Maximum Filter Vibrato Suppression for Onset Detection." DAFx 2013 (see `ONSET_DETECTION_LITERATURE_2026_05_02.md`).

**Features and small classifiers**

30. Herrera, Yeterian, Gouyon. "Automatic Classification of Drum Sounds: A Comparison of Feature Selection Methods and Classification Techniques." ICMAI 2002, LNCS 2445. [V]
31. Herrera, Dehamel, Gouyon. "Automatic Labeling of Unpitched Percussion Sounds." AES 114th Convention, 2003, paper 5806. [V] (clap, snare and side stick as separate classes; no clap–snare confusion published; claps sit "close to snares")
32. Tindale, Kapur, Tzanetakis, Fujinaga. "Retrieval of Percussion Gestures Using Timbre Classification Techniques." ISMIR 2004. https://archives.ismir.net/ismir2004/paper/000235.pdf [V]
33. Stowell, Plumbley. "Delayed Decision-Making in Real-Time Beatbox Percussion Classification." JNMR 39(3):203–213, 2010. [V-pre] (Stowell's PhD thesis, ch. 4)
34. Hazan. "Performing Expressive Rhythms with BillaBoop Voice-Driven Drum Generator." DAFx 2005. https://dafx.de/paper-archive/2005/P_254.pdf [V]
35. Turchet, McPherson, Barthet. "Real-Time Hit Classification in a Smart Cajón." Frontiers in ICT 5:16, 2018. [V]
36. Martelloni, McPherson, Barthet. "Real-Time Percussive Technique Recognition and Embedding Learning for the Acoustic Guitar." ISMIR 2023. https://ar5iv.labs.arxiv.org/html/2307.07426 [V-pre]
37. Miron, Davies, Gouyon. "An Open-Source Drum Transcription System for Pure Data and Max MSP." ICASSP 2013. [U] (code README only)
38. Bello, Daudet, Abdallah, Duxbury, Davies, Sandler. "A Tutorial on Onset Detection in Music Signals." IEEE TSAP 13(5), 2005. [V]
39. Goto. "An Audio-based Real-time Beat Tracking System for Music With or Without Drum-sounds." JNMR 30(2), 2001. [V] (see the literature record)

**Snare and clap acoustics**

40. Reid. "Synth Secrets: Practical Snare Drum Synthesis" (part 36) and "Synthesizing Drums: The Snare Drum." Sound On Sound, 2002. [V] (not peer-reviewed)
41. Skrodzka, Hojan, Proksza. "Vibroacoustic Investigation of a Batter Head of a Snare Drum." Archives of Acoustics 31(3):289–297, 2006. [V] (cites Rossing et al., JASA 92(1), 1992)
42. Jylhä, Erkut. "Inferring the Hand Configuration from Hand Clapping Sounds." DAFx 2008. https://dafx.de/paper-archive/2008/papers/dafx08_52.pdf [V]
43. Peltola, Erkut, Cook, Välimäki. "Synthesis of Hand Clapping Sounds." IEEE TASLP 15(3), 2007. [U]
44. Roland TR-808 service notes, hand clap section. [V via OCR summary]; the burst spacing is unverified.

**Thresholding and prior shift** (stage B's decision rules; methods as published, cited for the method, not re-read for this study)

45. Otsu. "A Threshold Selection Method from Gray-Level Histograms." IEEE Trans. SMC 9(1):62–66, 1979. [U]
46. Kittler, Illingworth. "Minimum Error Thresholding." Pattern Recognition 19(1):41–47, 1986. [U]
47. Saerens, Latinne, Decaestecker. "Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure." Neural Computation 14(1):21–41, 2002. [U]
48. Cappé, Moulines. "On-line Expectation–Maximization Algorithm for Latent Data Models." JRSS-B 71(3):593–613, 2009. [U]

**Corpus and internal measurements** (blinky-corpus `docs/DRUM_LABEL_FINDINGS.md`; this repo's `COUPLED_RHYTHM_PLAN_2026_12.md` §9 and `ONSET_VERIFIER_DESIGN_2026_12.md`): measured on the 11 complete reviews as stated there.
