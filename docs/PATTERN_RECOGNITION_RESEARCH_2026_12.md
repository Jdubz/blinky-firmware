# Pattern recognition beyond kicks and snares: research (2026-12-03)

Research, not a plan. The owner (2026-12-03): "We should do another research pass similar to the original one that the current plan is based on, but focused on pattern recognition, not simply tempo. Are there other signals that we can listen for that are not simply kicks and snares and bass energy? … let's be sure we aren't leaving any bleeding edge techniques behind." And, the same day: "We don't actually care what the tempo is if we can accurately identify, track, and predict musical patterns." Build and test thoroughly before measuring.

This note asks what a real-time listener can use to identify, track and predict bar-level patterns, their repetition and their changes, beyond kicks, snares and bass energy. It ranks what transfers to the nRF52840 and the ESP32-S3, and names the measurement on the owner's reviews that would decide each candidate.

Companions:
- The verified evidence is in `PATTERN_RECOGNITION_LITERATURE_2026_12.md` (about 90 sources; how each was read, numbers as printed).
- It builds on `COUPLED_RHYTHM_RESEARCH_2026_12.md` and `COUPLED_RHYTHM_LITERATURE_2026_12.md` (joint models, coupling, agreement, repetition and expectation), the plan's measurements (`COUPLED_RHYTHM_PLAN_2026_12.md` §9) and `SNARE_DETECTION_RESEARCH_2026_12.md`. Those are not repeated. Where this note extends or contradicts them, it says so (§6).

Ground rules that apply (plan §1): new signals are reported only (R1); truth is the owner's complete reviews, kicks and snares only, hats never a target (R2); no estimator learns from evidence its own output shaped (R3); total rhythm state under 4 KB (1 KB of new RAM until the owner raised it on 2026-12-04) and well under 0.2 ms per frame on the nRF52840 (R6); a signal is judged by whether it predicts pattern-prediction success on the reviews (R7). The owner's guidance (snares on beat 3, octave multiples don't matter, pattern bias is wanted) is used as guidance, not codified.

---

## 0. The answer in brief

- **Yes, there are other signals, but the evidence ranks them very differently from how they sound.** On EDM the published bar evidence comes mostly from the low band and from repetition over many bars. Harmony, melody and bass pitch help on pop, not on loop-based dance music. Sidechain pumping, crashes and risers have no published detector at all.
- **Our losses are timing losses, so the best candidates are timing evidence.** The plan's measurements put the largest loss in phase (next-cycle kick F 0.74 with the phase stable, 0.41 without) and the bottleneck of the period decision on syncopated tracks. The two strongest candidates attack those directly:
  1. **A probabilistic phase filter whose template is the fold** (Cannon's PIPPET, 2021): it treats a missing expected hit as evidence and lets its gain fall as it becomes certain. That is the published form of the plan's 4f, and it addresses the overshoot measured on A7. About 0.1 KB, both chips.
  2. **Tatum evidence from the high band as a constraint on the period decision**: hats are never a target, but their fast regular grid says which periods are legal. It generalises D1's finding that snares fixed the drum & bass periods. Both chips.
- **The ceiling of about 0.7 on perfect labels is partly reachable.** Two-bar patterns folded on one bar and fills cap it. Multi-bar memory and an 8/16-bar phrase position are cheap and supported in spirit (EDM phrasing is regular: 156 of 160 dnb songs had every boundary on a multiple of 8 bars). A label-only measurement decides how much they can recover before anything is built.
- **The bleeding edge moved in November 2026.** Beat This! Live (ISMIR 2026) is the first causal tracker near offline quality: GTZAN beat F 86.7, downbeat F 74.1 at 23 ms latency (BeatNet+ 56.5 downbeat). It is a desktop transformer: a teacher, not a device model. On the S3, a 30–45 k-parameter causal network (a TCN per frame, or a GRU once per beat) fits the ~7 ms budget. Nothing neural fits the nRF52840.
- **No one evaluates "predict the next bar's drums from audio".** T3 is our own and is closest to MIREX's Patterns for Prediction task. Two changes from that literature are worth adopting: score prediction at several horizons, and report a probabilistic score beside F.

---

## 1. What the measurements say we are losing

From `COUPLED_RHYTHM_PLAN_2026_12.md` §9 (11–13 complete reviews):

| Loss | Measured | What kind of evidence would fix it |
|---|---|---|
| **Phase** | T3 0.74 with period right and phase stable; 0.41 with period right and phase unstable; after a 40 ms kick displacement the phase overshoots and runs 20–62 ms early for ~10 s (A7) | A better phase *estimator* (how evidence is weighted), and evidence of where in the bar we are |
| **Period on syncopated material** | Wrong and stable on dubstep (55% of windows) and dnb-energetic; flips on 6 tracks; perfect kicks don't fix it (D1); kicks + snares fix drum & bass but break trap and amapiano | Evidence of the metrical grid that does not depend on the sparse kick train |
| **Pattern content** | The "kick-band" events are bass events (precision 0.31 on reggaeton, 0.35 dnb-liquid); S3's bins lose to the fold on 9 of 11 tracks | Evidence that separates a kick from a bass note |
| **The ceiling** | Even the human labels top out at `repPred` ≈ 0.7: fills and two-bar patterns folded on one bar | Memory longer than one bar; knowing where in the phrase fills fall |

Every candidate below is placed against one of these four rows.

---

## 2. Other signals: what the literature shows

Each family: what it would solve, the evidence, whether it is causal, the cost here, and the risk on EDM. Read status and full numbers are in the literature record (section numbers in brackets).

### 2.1 Hi-hats and the tatum grid (lit §1.1, §1.3)

- **What it solves:** the period decision. The tatum (the fastest regular pulse, usually hats on 8ths or 16ths) stays regular when the kick is syncopated. A beat must be a small integer multiple of it.
- **Evidence:**
  - Seppänen, Eronen & Hiipakka 2006 choose beat and tatum jointly, with a prior favouring beat/tatum ratios 2, 4, 6, 8, from band accents at 125 Hz, causal, in fixed point on phones (13% of a 220 MHz ARM9). They never scored the tatum itself.
  - Dittmar et al. 2015: swing and grid timing come out well from an autocorrelation of the hat signal (correlation with truth ≈ 0.9) and badly from picked onsets (0.66).
  - Ours: D1 showed snares fix the drum & bass periods. S2's high-band vote already raises its tempo flag (firmware T1 AUROC 0.66 → 0.70).
- **Causal:** yes. **Cost:** an autocorrelation of the existing 2–8 kHz flux over 2–4 s at lags of one 16th to one 8th (≈ 4–20 frames at 62.5 fps): ≈ 17 multiply-adds per frame, 0.3–0.6 KB with an int16 history (*derived*). Both chips.
- **Risk:** hats absent (techno-deep's high band never reached the event delta); shuffled hats; hat patterns with their own syncopation (open hats on off-beats are regular, which helps). The tatum says which periods are legal; it doesn't pick the bar.
- **Not the same as a "Don't retry" item.** A band-specific (mid/high flux) epoch fold regressed 8–10 of 18 tracks (`AUDIO_ARCHITECTURE.md`). That replaced the fold's source. Here the high band only constrains or votes on period candidates; the fold stays on bass flux.

### 2.2 Accent and cross-band patterns (lit §1.1, §1.2, §4.1)

- **What it solves:** bar position, and which pattern family is playing.
- **Evidence:**
  - Hockman, Davies & Fujinaga 2012, jungle and dnb: a low-band onset function alone found the downbeat 72.8% of the time (tuning set), 83.4% with priors; general trackers scored 29–51% on the test set. **Our bass-flux fold is already this cue.**
  - Durand et al. 2017, mean downbeat F over 9 sets: onset features 57.0, chroma 61.0, both 69.9, all four 72.6. Pop-heavy.
  - Pohle et al. 2009: for rhythm similarity, **averaging over bands beat keeping them apart.** Dixon, Gouyon & Widmer 2004: our fold-plus-slot-cache design, published, with k = 4 bar clusters per piece.
  - Holzapfel, Krebs & Srinivasamurthy 2014, with the authors' errata: **one learned pattern per rhythm family is as good as two or three.** Krebs et al. EUSIPCO 2014: more patterns help only when they cover genuinely different families.
- **What transfers:** keep the bass fold as the bar cue; use other bands for named roles (the tatum in 2.1, the snare role in `SNARE_DETECTION_RESEARCH_2026_12.md`), not as a richer joint fold. Four slots are enough. Cheap per-bar descriptors (Dixon's syncopation and swing factors, tens of operations per bar) can label a pattern family for the slot cache.

### 2.3 Microtiming and swing (lit §1.3)

- **What it solves:** slot assignment on swung material (garage, amapiano, afrobeat).
- **Evidence:** measured or derived swing in groove music is about 9–40 ms; expert drummers deviate about 15–27 ms (Senn 2016); microtiming profiles change very slowly within a piece (Fuentes 2019). No peer-reviewed swing measurement exists for garage, amapiano or afrobeat.
- **For us:** that is 1–2.5 frames, inside T3's ±50 ms and inside a 16th slot (≈ 113 ms at 133 BPM), except triplet swing, which moves an off-16th a third of a slot. **Low priority**, unless the labels show large offsets (measurement M2, §4).

### 2.4 Sidechain pumping (lit §1.4)

- **What it solves:** telling a kick from a bass note, and finding a kick the mix has masked. In much EDM the bass and pads duck under each kick; a bass note does not duck itself.
- **Evidence:** **none published.** One peer-reviewed music-theory paper documents kick-keyed pumping qualitatively (Brøvig-Hanssen et al. 2020). One preprint defines a proxy and doesn't evaluate it.
- **Causal:** yes. **Cost:** one or two band envelopes (sustained 60–250 Hz level, a pad band) and a 16-bin fold of their dips, ≈ 0.1 KB (*derived*). Both chips.
- **Risk:** pumping is a production choice, absent on many tracks; the duck follows the kick by tens of ms, so it is confirmation, not detection. This is our own measurement to make, and we have the kick truth for it (M3).

### 2.5 Harmony, bass pitch and melody (lit §2.1–2.3)

- **What it solves:** bar and phrase position from chord changes and riff repetition.
- **Evidence:**
  - Goto & Muraoka 1999, drumless pop: a chord-change score that needs no chord names (did the dominant spectral peaks below 1 kHz move between beat strips?), accumulated in leaky per-position integrators (0.99 decay), found the bar in 32 of 34 songs; without it, 0 of 40. Causal.
  - Durand 2017: a chroma-only heuristic is **8 points worse on Ballroom**, where "the harmonic-change assumption" fails. Böck & Davies 2020: chroma systems do worse where bars are defined by rhythm. Papadopoulos & Peeters 2011: songs with half-bar chord changes put the downbeat on beat 3.
  - Bass: the only measured bar-position use of bass is Durand's low-band *energy* pattern (+1.6 F), not pitch. Melody alone is weak (Jiang 2022: F1 0.74 one level above the bar, against 0.98 with all parts).
- **Our front end can't resolve pitch below ≈ 1 kHz** (62.5 Hz bins; ≈ 525 Hz with the onset STFT; *derived*). Real chroma or bass-note pitch needs a window of 4096 samples or more: possible on the S3 in PSRAM, not on the nRF52840.
- **For us:** a Goto-style spectral-change score on the mel bands, per beat, is cheap and causal (≈ 0.2 KB). Expected value on EDM is low; it is a tie-breaker for bar position, not primary evidence.

### 2.6 EDM structure events: drops, breakdowns, build-ups, crashes (lit §2.4, §2.5)

- **Evidence:**
  - A breakdown is "usually marked by the removal of the bass drum"; a drop is where the "full bassline is re-introduced"; 80% of drops sit exactly on a structure boundary (Yadati et al. 2018, 500 tracks). Detectors reach drop F+ 73.7 with 2.8 s error, offline.
  - Vande Veire & De Bie 2018: a low-to-high loudness change matched the drop in 82.4% of 160 dnb songs.
  - Crashes: in pop MIDI, a downbeat with a crash is about 3× as likely to start a top-level phrase (Jiang 2022). Not measured on audio or EDM.
  - Build-ups are the hardest to place, even for people.
- **For us:** the pattern-relevant events are the breakdown (kicks stop for several bars) and the drop (kicks and bass return). The chip already sees both as rhythm presence and the plan's freeze. Their use is in recall: after a breakdown, does the old pattern return (4b's slot cache)? Crash and riser detectors have no evidence base and come last.

### 2.7 Structure, repetition and phrases (lit §3.2–3.4, §2.5)

- **Causal structure analysis is an open problem** (Nieto et al. 2020). No streaming novelty or recurrence tracker for music was found; the one streaming self-similarity method is speech enhancement (Online REPET-SIM).
- **EDM phrasing is regular but not strict:**

  | Source | Finding |
  |---|---|
  | Vande Veire & De Bie 2018, 160 dnb songs | 156 had every boundary on a multiple of 8 bars |
  | Argüello et al. 2024, 4,710 tracks (mostly dnb, unverified share) | most follow 16-bar phrasing, then 8 |
  | Harmonix Set 2019, 912 pop/EDM tracks | 81% of segments start on a downbeat |
  | Rocha et al. 2013; Zehren et al. 2020 | producers add extra bars; 36% of an every-4-bars rule's misses are tracks without a strict 4-bar period |

- **Long accumulation wins for bar phase:** Vande Veire's per-beat downbeat classifier is right 75.4% of the time, and 95.3–98.1% when its votes are summed over the song. Goto's integrators keep ~200 or ~400 beats of memory (0.99 per update, each position updated every 2 beats for the half bar, every 4 for the bar). This matches phase 0's finding that the labels predict best with no forgetting.
- **For us:** a bar counter modulo 8 and 16, re-phased when a breakdown or drop lands within a bar of the predicted boundary, gives the tracker a phrase position. Its uses: expect a fill in the last bar of a phrase (so S3 does not reset on it), and expect a pattern change at a phrase boundary. Whether fills concentrate there on the reviews is a label-only question (M1).

### 2.8 Pattern and expectation models (lit §4)

- **PIPPET** (Cannon 2021, simulations only): a causal Bayesian phase filter. Phase drifts with variance σ²; expected events form a template, λ(φ) = λ₀ + Σᵢ λᵢ·N(φ; φᵢ, vᵢ), which is a bar pattern with per-slot strength and timing precision; between events the phase and its variance follow the expected-event rate (the hazard Λ); at an event the estimate jumps toward the slot that most likely caused it. **An expected hit that doesn't arrive moves the estimate**, which fills the gap the earlier record found in Large & Jones. State: 2 numbers (5 with tempo). Separate kick and snare streams can share one phase.
- **Oscillator models** (Large 2015; Lambert 2016): no published beat-tracking accuracy on music audio. Not worth their cost here.
- **Online prediction from audio, event by event** (Marxer & Purwins 2016): next-event prediction on drums reaches only ARI 39.2%; "lack of metrical analysis" makes it fragile to missed onsets. **Predict in metrical slots, not event to event**, as the fold and S3 already do.
- **Bar similarity:** for matching a bar to a stored pattern, edit distance (r = 0.77 with listeners) or a beat-weighted coincidence distance (Spearman 0.76–0.81, beat 1 weighted about 5×, in-sample) beat swap distance (r = 0.34, n.s.). Tiny stimulus sets. Relevant to slot recall (4b).
- **Learned drum generators** (GrooVAE and others) report no next-bar accuracy. Offline only.

### 2.9 The bleeding edge, chip by chip (lit §3.1, §5)

| Technique | Best published number | Causal | nRF52840 | ESP32-S3 | Teacher |
|---|---|---|---|---|---|
| Beat This! Live (ISMIR 2026) | GTZAN beat 86.7, downbeat 74.1, 23 ms | yes | no | no (desktop transformer) | **yes, beats and downbeats** |
| Beat This! (2024) | GTZAN 89.1 / 78.3; HJDB (breakbeat) 98.2 / 96.6 | no | no | no | yes |
| BeatNet+ (2024) | 80.6 / 56.5 | yes | no | borderline (≈ 0.7 M MACs for the LSTMs alone, *derived*; no ESP-NN LSTM kernel) | — |
| All-in-one (2023) | Harmonix downbeat .915, boundary HR.5F .660; 46 k-parameter variant .901 | no (demixing, 40–80 s context) | no | no | **yes, downbeats and sections** |
| Böck, Davies & Knees TCN (2019) | GTZAN beat 0.843 with 29,901 parameters | no as published; a causal TCN is a standard change | no | **yes**, ≈ 0.1–0.2 M MACs per frame (*derived*) | — |
| Krebs et al. 2016 beat-synchronous GRU | downbeat 77.3 (mean, detected beats) | no (bidirectional) | no | **yes if unidirectional**, ≈ 44 k MACs *per beat* | — |
| tnibler/beattracker (README) | qualitative; ≈ 18 k parameters, EDM-trained | yes | no (≈ 61 KB fp32) | after an int8 / ESP-NN port | — |
| MERT, self-supervised trackers | GTZAN beat 88 (MERT, at 20 ms tolerance) | no | no | no | yes, but not shown better than supervised teachers |
| Distillation (DCASE 2024 low-complexity) | all six top teams distilled; matters most when labels are scarce | — | — | method transfers | — |
| Test-time adaptation (TENT etc.) | made noisy speech *worse* (57.5% → 79.2% error) | — | — | avoid gradient TTA | — |

- **The nRF52840 gets no network:** a Cortex-M4 does ≈ 55–65 Mops/s at 180 MHz (MicroNets), so the 0.2 ms budget at 64 MHz is ≈ 4–5 k operations (*derived*).
- **The S3 has room:** WakeNet9 runs in 3.0 ms per 32 ms frame with 16 KB of RAM; ESP-NN gives 11–38× over plain C.
- **Size matters little for beats** (Beat This! 20 M vs 2 M: 89.1 vs 88.8; a 30 k TCN 0.843). The gap between a teacher and an S3 student is data and context, not width.
- **Online downbeat tracking levels off with ≈ 5 s of context** (Beat This! Live). A causal student needs no long buffer.
- **A rule to check before any teacher:** CLAUDE.md forbids beat-tracker output as *training targets* (it taught the onset network to skip off-beat hits). A rhythm network for the pattern path, trained on Beat This! downbeats, would be a new use of beat-tracker output and needs the owner's decision (§7, Q1). A pattern-continuation target from the human or ADTOF drum labels avoids beat labels entirely.

---

## 3. How others evaluate prediction (lit §6)

- **MIREX Patterns for Prediction** (Janssen, Collins & Ren 2019): given a prime, predict the next 10 beats; score predicted against true events (precision, recall, F). About a third of a monophonic continuation and half of a polyphonic one is predicted, and **accuracy falls with distance into the future.** It also has an implicit task (pick the real continuation from a true/foil pair). It is translation-invariant, which the authors list as a flaw; T3's offset search has the same weakness, kept until D3 explained the offset.
- **Beat metrics overstate accuracy** (Davies & Böck 2014): listener ratings correlate best with continuity at a 9% tolerance (r = 0.89), not the default 17.5%; Information Gain is the most robust to its parameter.
- **Boundary metrics:** hit rate within 0.5 s and 3 s (mir_eval).
- **No standard metric exists for predicting the next bar's drum events from audio.** T3 is our own.

What to add to the plan's measurement (§6 of the plan), all offline and cheap:
1. **T3 at horizons of 1, 2 and 4 cycles.** A pattern model that is right should decay slowly; one that is merely locked to the last cycle will not.
2. **T3 at ±30 ms beside ±50 ms**, following Davies & Böck: the looser tolerance hides phase loss.
3. **A probabilistic score per slot** (log-loss or Brier over the predicted hit probabilities) beside F, so a calibrated "maybe" scores better than a confident miss. S3's α/(α+β) is already a probability.

---

## 4. Ranked candidates

Ranked by expected gain in pattern prediction (T3, T3s) per unit cost. "Deciding measurement" is the one result on the owner's reviews that keeps or drops it. Every candidate starts reported only (R1), with the plan's test layers: known-answer synthetic tests first (L1, L2), then parity (L3), no influence (L4) and measurement on the reviews (L5).

### 4.0 Label-only measurements first (no firmware, no harness change)

These use only the human labels and decide whether candidates 3, 4, 5 and 9 are worth building.

| id | Measurement | Decides |
|---|---|---|
| **M1** | **The ceiling decomposition.** On the human kicks and snares, at the human bar: S3-style prediction folded at 1, 2 and 4 bars; plus a bar-pattern sequence model (which stored bar comes next); plus phrase position (bar index mod 8 and 16 from the first downbeat of each section). Where do the bars that break the section's pattern fall in the phrase? | How much of the gap between 0.7 and 1.0 multi-bar memory and phrase position can recover (candidates 3, 4) |
| **M2** | Per track, the median offset of the human off-16th hits from the straight grid | Whether swing-aware slots matter (candidate 9) |
| **M3** | From the harness's 11-band frame dump: the level dip in the low and mid bands 30–300 ms after each human kick, against the same after bass-only events (the "kick" events that match no human kick) | Whether a ducking index separates kicks from bass notes (candidate 5) |

### 4.1 Cheap, on both chips

| # | Candidate | Loss row | Evidence | Cost (nRF52840, *derived*) | Deciding measurement |
|---|---|---|---|---|---|
| **1** | **Probabilistic phase filter with the fold as template** (PIPPET form; a forward-filtered 16–64-state bar-position model is the discrete alternative). Shadow phase beside today's; kick and high-band streams; variance as phase confidence; the gain falls as certainty rises | Phase | Cannon 2021 (simulations); bar DBNs add 3–7 F over thresholding (Krebs 2016, Fuentes 2018); Large & Jones; B-Keeper's accuracy gate | ≈ 0.1 KB; ≤ 16 Gaussian terms per frame (≈ 12 µs) | **A7 step response** (settles within 4 cycles, no overshoot), then **T2 and T3 on the reviews with the shadow phase in place of today's**, per-track signs; the filter's variance against T3 (AUROC, low-quartile ratio) |
| **2** | **Tatum constraint on the period decision**: a high-band autocorrelation at 16th–8th lags; candidates whose beat isn't 2, 3, 4, 6 or 8 tatums are marked; the tatum period joins S2's votes | Period | Seppänen 2006 (joint beat/tatum, causal, on phones); Dittmar 2015 (ACF beats picked onsets for grid timing); D1 (snares fixed drum & bass periods) | 0.3–0.6 KB; ≈ 17 MACs per frame | **T1 and T3 on the 6 flipping and 2 stably-wrong tracks** with candidates filtered by tatum consistency; no loss on the steady 3. First on synthetic A13 (sparse breakbeat kicks, a stably wrong period today) with 16th hats added, then A5 and A6 |
| **3** | **Multi-bar pattern memory**: S3 also folds at 2 bars (and 4), choosing by `repPred`; or a 4 × 4 table of which slot-cache pattern follows which | Ceiling | Phase 0 (two-bar patterns cap the labels at 0.7); Marxer & Purwins (repetition learned in 2 cycles, in metrical slots); Dixon 2004 (bar clusters) | +0.55 KB for a 2-bar S3 (doubles its bins), or 64 B for the table | Synthetic A11 (a 2-bar pattern) first: the 2-bar hypothesis must win there and lose on A1. Then **M1**, then T3 at horizons 1, 2, 4 on the tracks M1 flags |
| **4** | **Phrase position**: a bar counter mod 8/16, re-phased by breakdown and drop events; S3 doesn't reset on a fill in the phrase's last bar; reported as phrase position and "change expected" | Ceiling (fills, section changes) | Vande Veire 2018 (156/160 on 8-bar multiples); Argüello 2024; Rocha 2013 (fills just before boundaries; extra bars); Goto's per-position integrators | ≈ 16 B | **M1** (do fills and pattern breaks concentrate in bars 8 and 16?). Then T3 across phrase boundaries, and S3 reset counts on A5 and the reviews |
| **5** | **Ducking (pumping) index**: the dip of the sustained low and mid band level after each un-biased kick event, folded per slot | Pattern content (kick vs bass) | None published; production practice (Brøvig-Hanssen 2020) | ≈ 0.1 KB | **M3.** A known-answer case: A12 (moving bass under kicks) with a sidechained pad added; the index must separate the kicks from the bass notes there and stay silent on A12 as it is. Then kick-event precision on reggaeton, dnb-liquid and amapiano with the index as a reported per-event score; within-track AUROC (kick vs bass event) |
| **6** | **Multi-cue bar-position accumulator**: per slot, leaky sums (a time constant in seconds, minutes long: Goto's 0.99 per same-position update, every 2 or 4 beats, is ≈ 200 or 400 beats) of low-band onsets, high-band onsets and spectral change; a bar-phase vote independent of the accent | Phase (bar level) | Goto 1999 (leaky per-position integrators); Vande Veire (75% per beat → 95% summed); Hockman (low band first) | ≈ 0.2 KB | Agreement of its phase with the accent against T3 (does disagreement flag wrong windows?); then as an observation in candidate 1 |
| **7** | **Breakdown and drop events**: kicks absent for several seconds (the threshold in seconds, measured on the reviews); return of kicks and low band after it | Ceiling (recall after sections) | Yadati 2018 (breakdown = kick removal; 80% of drops on a boundary); Vande Veire (82.4% low-to-high match) | ≈ 16 B | On the reviews: after each breakdown, does the returning pattern match the stored one (slot-cache recall, 4b)? T3 in the 15 s after a drop, with and without recall |
| **8** | **Spectral-change score per beat** (Goto-style, no pitch, on mel bands) | Phase (bar level), weak | Goto 1999 (drumless pop); weak on dance music (Durand: −8 on Ballroom) | ≈ 0.2 KB | As an input to 6: does adding it change 6's agreement with T3? Dropped if not |
| **9** | **Swing-aware slots**: a per-track offset of odd 16th slots | Pattern content, swung genres | Fuentes 2019 (slow profiles); Dittmar 2015 | ≈ 16 B | **M2**; only if some track shows offsets above ≈ 25 ms |
| **10** | **Crash at phrase boundaries**: a long-decay high-band transient on a downbeat | Phrase position | Pop MIDI only, 3× (Jiang 2022) | ≈ 16 B | Its hit rate at the phrase boundaries M1 finds; dropped if near chance |

All ten together are about 1.5–2 KB on the nRF52840: over R6's 1 KB as written then, within its 4 KB of total rhythm state since 2026-12-04 (with `RhythmSignals`' 1480 B, about 3–3.5 KB). The owner's rule applies: as many as possible on both chips, the nRF trimmed by measured impact.

### 4.2 S3 only

| # | Candidate | Evidence | Cost on the S3 | Deciding measurement |
|---|---|---|---|---|
| **11** | **A causal rhythm network distilled from an offline teacher**: either a per-frame causal TCN (≈ 30 k parameters) on the mel frames, or a unidirectional GRU run once per beat on beat-synchronous band fluxes (≈ 44 k parameters). Output: bar position and next-cycle kick/snare activation per slot | Böck, Davies & Knees 2019 (30 k TCN, GTZAN 0.843); Krebs 2016 (beat-synchronous GRU); Beat This! Live (5 s of context is enough); distillation under scarce labels (DCASE 2024) | ≈ 0.1–0.2 M MACs per frame (TCN) or ≈ 44 k MACs per beat (GRU) against the ≈ 0.9 M budget (*derived*) | T3 and T3s on the reviews against the DSP tracker, held out by track; the teacher's own T3 on the reviews as the ceiling. Needs Q1's answer |
| **12** | **Real chroma and bass pitch** from a 4096-sample window in PSRAM | Goto 1999, Durand 2017; weak on EDM | an FFT of 4096 every few frames | Only after 8 shows any value |

### 4.3 Offline teachers only

- **Beat This! / Beat This! Live** for beats and downbeats; **all-in-one** for downbeats and sections (Harmonix .915 / .660); **ADTOF** (already used) for kicks and snares; EDMFormer (a student preprint) for EDM sections.
- **Uses:** training targets for candidate 11 (Q1), a diagnostic of our phase on unreviewed tracks (never truth, R2), and section boundaries on the reviewed tracks for M1 if the owner prefers that to marking them (Q3).
- **Not useful:** MERT and the self-supervised trackers (not better than supervised teachers for this), LarsNet (needs a drum stem), learned drum generators (no next-bar accuracy evidence).

---

## 5. Risks across the candidates

- **Self-reinforcement (R3):** candidates 1 and 6 use the fold as a template or prior for the phase that decides the fold. The plan's loop L7 (4f) names this. The template must come from un-biased evidence, the filter's gain must be bounded, and the step test on A7 must settle.
- **This is a "Don't retry" family.** A forward filter, a particle filter, an HMM phase tracker and a PLL were each built and removed (v64; `AUDIO_ARCHITECTURE.md`). Candidate 1 needs a new reason, and has one: the measured phase loss and the A7 overshoot. It is a shadow phase scored on T2/T3, not a replacement until it wins there.
- **Thin truth:** 13–15 reviews. Every fit is held out by track; per-track signs are the bar (plan §6). Phrase-level signals have very few events per track (a handful of boundaries), so M1 may not give a decision on its own.
- **Genre split:** the tatum helps where hats are regular and hurts where they are absent; pumping exists only where producers used it; phrasing is strictest on dnb. Each candidate is judged per track, not pooled.
- **Chip differences:** Q didn't carry across mics (4a). Every new score needs scale-free inputs or a per-platform check before it can influence anything.

---

## 6. Where this extends or contradicts the existing work

- **Confirms:** the bass fold is the right bar cue on EDM (Hockman); long memory beats fast forgetting (Vande Veire, Goto); four slots are enough (Holzapfel errata); predict in metrical slots (Marxer & Purwins); "no published detector raises its prior from recent repetition" still holds, and no causal music-structure tracker exists either.
- **Extends:**
  - 4f (phase correction weighted by S5) gets a published form: PIPPET's variance-weighted update, where a missed expected hit is evidence. It answers the earlier record's gap in Large & Jones.
  - S2's high-band vote becomes a tatum constraint on the period decision, generalising D1's snare result.
  - S3 gains a multi-bar hypothesis and a phrase position; S4 (novelty, lowest priority) can be recast as phrase-position prediction plus breakdown/drop events.
  - 4b's slot recall can match bars with a perceptually weighted distance.
- **Contradicts or qualifies:**
  - The earlier record's "learned beat trackers don't fit": still true on the nRF, no longer on the S3 (a 30–45 k-parameter causal network fits), and the causal state of the art moved in November 2026.
  - Krebs 2016 found downbeat phase errors "relatively rare" once beats are right, while our largest loss is phase. These are different phases: theirs is which beat is 1; ours is timing stability within ±50 ms. Both can hold.
  - A richer multi-band joint fold looks attractive and isn't supported: averaging bands won for similarity (Pohle), and a band-specific fold regressed here before.
  - The owner's question names harmony, bass lines, melody, risers and crashes. On EDM the evidence for each is weak or absent; they rank last, not first.

---

## 7. Open questions for the owner

1. **A beat/downbeat teacher for the S3 rhythm path?** CLAUDE.md forbids beat-tracker output as training targets, because it taught the onset network to skip off-beat hits. A network that predicts bar position and next-cycle drums for the *pattern* path, distilled from Beat This! downbeats, would be a new use. The alternative avoids beat labels: train it to continue the human or ADTOF drum patterns. Which, if either?
2. **Is phrase-level prediction in scope?** Predicting where a section will change (8/16-bar boundaries, breakdowns, drops) helps the tracker not reset on fills and recall patterns after breakdowns. It also opens LED uses, which are parked. Should it be built for the tracker's own use now?
3. **Section boundaries on the reviewed tracks.** Phrase and structure signals have no truth today (novelty fired twice in 11 tracks). They can be derived from the kick and snare labels (bars whose pattern changes), taken from an offline teacher (never as truth), or marked by the owner (a few per track). Which?
4. **Hats as period evidence.** Hats stay non-targets. Using their regular grid only to constrain which periods are legal (candidate 2), reported only first: agreed?


### The owner's answers (2026-12-04)

1. **No new model training for now.** "Focus on the programmatic detection first, then see where the system can most effectively use NN assistance." Candidates 11–12 and the offline teachers wait.
2. **Phrase and section prediction:** useful, low priority, and it follows answer 3.
3. **Section truth comes first, in this order:** section markers in the drum reviewer (blinky_time `labels-service`); then automatic seed markers from the kick and snare labels and harmonic changes (seeds, never truth); then the owner corrects them on the 18 test tracks.
4. **The hi-hat grid:** yes, test whether it actually helps the full system as a signal (reported only; hats stay non-targets). It gets a design and a full test plan before any measurement.

---

## 8. How this connects to the plan

| Plan item | Change this research suggests |
|---|---|
| "Next, pattern first" item 2 (D4: where pattern prediction is lost) | Add **M1** beside D4: D4 splits timing from content; M1 splits the content ceiling into multi-bar and phrase parts |
| 4f (phase weighting by S5) | Candidate 1 as its design, built first as a shadow phase (phase 3 style), with the A7 step test already named |
| S2 (agreement) | Candidate 2: a tatum vote and a tatum-consistency mark on candidates |
| S3 (section memory) | Candidates 3 and 4: a 2-bar hypothesis and phrase position, after M1 |
| §4.4 kick events | Candidate 5's ducking index as a per-event score, after M3 |
| 4b (slot cache) | Candidate 7's breakdown/drop events; a weighted bar distance for recall |
| S4 (novelty) | Recast as phrase-position prediction (candidate 4); stays lowest until it has truth (Q3) |
| §6 measurement | T3 at horizons 1, 2, 4; T3 at ±30 ms; a probabilistic slot score |
| P3 (S3 NN) | Candidate 11 is the pattern-path counterpart of the shelved onset NN, gated on Q1 |

## References

Full citations, read status and numbers: `PATTERN_RECOGNITION_LITERATURE_2026_12.md`. The ones this summary leans on:

- Cannon, PLoS Comp. Biol. 17(6), 2021 (PIPPET). [V]
- Seppänen, Eronen & Hiipakka, ISMIR 2006. [V]
- Dittmar, Pfleiderer & Müller, ISMIR 2015. [V]
- Hockman, Davies & Fujinaga, ISMIR 2012. [V]
- Durand, Bello, David & Richard, IEEE/ACM TASLP 25(1), 2017. [V-pre]
- Holzapfel, Krebs & Srinivasamurthy, ISMIR 2014, with errata. [V]
- Krebs, Korzeniowski, Grachten & Widmer, EUSIPCO 2014. [V]
- Dixon, Gouyon & Widmer, ISMIR 2004. [V]
- Pohle et al., ISMIR 2009. [V]
- Goto & Muraoka, Speech Communication 27, 1999. [V]
- Vande Veire & De Bie, EURASIP JASMP 2018. [V]
- Yadati et al., IEEE TMM 20(9), 2018. [V]
- Rocha, Bogaards & Honingh, SMC 2013. [V]
- Argüello, Lanzendörfer & Wattenhofer, ISMIR 2024. [V]
- Jiang, Chin, Zhang & Xia, ISMIR 2022. [V-pre]
- Marxer & Purwins, IEEE/ACM TASLP 24(5), 2016. [V-pre]
- Juhász, Widmer & Schlüter, ISMIR 2026 (Beat This! Live). [V-pre]
- Foscarin, Schlüter & Widmer, ISMIR 2024 (Beat This!). [V-pre]
- Heydari & Duan, TISMIR 7(1), 2024 (BeatNet+). [V]
- Böck, Davies & Knees, ISMIR 2019; Böck & Davies, ISMIR 2020. [V]
- Krebs, Böck, Dorfer & Widmer, ISMIR 2016; Fuentes et al., ISMIR 2018. [V]
- Kim & Nam, WASPAA 2023 (all-in-one). [V-pre]
- Nieto et al., TISMIR 3(1), 2020. [V]
- Banbury et al., MLSys 2021 (MicroNets); Espressif ESP-NN and ESP-SR pages. [V], [V-site]
- Schmid et al., DCASE 2024 (arXiv 2405.10018). [V-pre]
- Janssen, Collins & Ren, ISMIR 2019 (Patterns for Prediction). [V]
- Davies & Böck, ISMIR 2014. [V]
