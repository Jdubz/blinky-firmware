# An onset verifier: design note (2026-12-02)

A design for blinky-firmware#8, not yet built. It adds a second stage that scores each candidate onset by whether it sounds like the track's real drum hits. Hi-hats are not a target (owner): the detector fires on them anyway, and this score is a way to tell them apart.

**Owner, 2026-12-24: build it on `SnareScore::pHit`.** Stage D's hit weight already scores each un-biased candidate by whether it sounds like a labelled kick or snare (band attack levels and prominence, fitted offline). The pattern lock's best predictor folds by it. So the verifier is that score carried to each picked onset, not a second scorer. The sections below are the 2026-12-02 design: its problem, measurements and adoption gates still apply, while its feature set and weights are `pHit`'s. The plan's roadmap (`COUPLED_RHYTHM_PLAN_2026_12.md`, "Where it stands", part A) holds the build.

**Built 2026-12-24, reported only.**
- **Where:** AudioTracker hands each picked onset's frame to `RhythmSignals::onPick` before that frame's snare step. When the snare score decides the un-biased candidate at the same frame, the pick takes its `pHit`. The pick is in the warm-up if the score's normaliser was still warming up. It is unmatched if there was no candidate at its frame: the pattern bias admitted a pick the un-biased picker didn't make, or the score's first 2 frames. Since 2026-12-31 (plan 5.3s) every pick is a candidate's and is handed over by its candidate's frame, so only the score's first 2 frames leave a pick without a score.
- **Outputs:** stream `vp` (the last scored pick's `pHit`); harness column `ver_p`; `--verifier-dump` (every settled pick).
- **Cost:** 48 B; `sizeof(RhythmSignals)` is 3736 B.
- **Tests:**
  - `tests/unit/test_rhythm_signals.cpp`, with must-fail `VER_MUTANT` 1–4.
  - `tests/tracker/test_verifier_harness.py`: with the bias at 0, every pick past the score's first 2 frames has its candidate. Scored picks carry the snare dump's `pHit`.
  - Every existing output is unchanged (L4).
- **Its first measurement (2026-12-24; host, the 18 complete reviews, device level, 60 fps; rules set before the numbers; reported only).**
  - **Setup:** 9,620 picks, of which 98.8% were scored, 0.1% were in the warm-up and 1.1% were unmatched. A pick is true when it is matched one-to-one to a human kick or snare within the drum tolerance (the drum-errors study's scoring).
  - **Weights:** the shipped hit weights were fitted on the chips' recordings of these same tracks. So the number that counts is a refit on the host's candidates, held out by track. It uses the nRF configuration's 50 columns, L2 λ 10 and a cut-off chosen leave-one-track-out.

  | | AUROC true vs false (pooled; within-track signs) | mean drum F (today 0.639) | tracks up/down |
  |---|---|---|---|
  | onset strength (today's per-pick score) | 0.719; 17/1 | — | — |
  | shipped `pHit`, cut-off 0.1 | 0.871; 18/0 | 0.755 (+0.116 [+0.073, +0.160]) | 16/2 |
  | **refit held out by track, cut-off 0.3** | **0.877; 18/0** | **0.769 (+0.130 [+0.084, +0.179])** | **16/2** |
  | refit in-sample (the fit's optimism) | 0.934; 18/0 | 0.818 | 18/0 |

  - **It beats onset strength.** At the same share of picks removed per track, the held-out score beats onset strength by +0.097 (18/0).
  - **The two tracks it loses are the ones section 5 predicted:** dubstep (−0.062) and trap (−0.047).
  - **The shipped weights aren't inflated by their fit:** their gain lies inside the held-out interval.
  - **Next:** whether its vote helps the pattern lock (4e) is part C's question, in combination.
- **What sections 3–6 still decide:** the adoption steps (section 6) are measured on these picks. The section 3 normalizer and weights are `pHit`'s, not the 8-feature model.

**Owner, 2026-12-26: the vote (4e; R1's approval).** A picker vote: a pick whose `pHit` (stream `vp`) is below 0.1 (0.15 since 2026-12-30, plan 5.3p) is dropped. The rhythm-pattern bias stays beside it, unchanged (section 4's open choice: beside, not replaced, not an input). A host screen first, then a chip job. Re-setting the picker's delta for recall (section 4) comes later, not now.
- **Built behind a setting** (`VerifierVote.h`, in `AudioTracker::voteFrame`; `verifiervote`, default 2 early since 2026-12-27; the harness's `--verifier-vote`). Its design, tests and screen are the plan's §5.3g.
- **The timing it has to solve:** `pHit` is decided 2 frames (32 ms) after the pick. The score's 8 delayed terms (attack maxima at n + 1, decays at n + 2) are part of the model, so `pHit` can't be read at the pick's own frame.
  - WAIT holds every scored pick until it is known: the owner's rule exactly, +32 ms on each kept onset.
  - EARLY emits at once the picks whose early part already clears the cut by the late part's running 5% quantile, and holds only the rest. Drops never cost latency.
- **Host screen (2026-12-26, plan §5.3g):**
  - drum F against today at today's lag: early +0.092 [+0.048, +0.136] (14 up / 4 down; passes); wait +0.071 [+0.003, +0.130] (13/5; Holm p 0.050, a near miss);
  - at each row's own lag, +0.115 and +0.118: the held-out estimate;
  - the latency: wait delays 95% of the kept onsets (30.5 ms mean), early 70% (22.5 ms). On the kicks both move the box's latency check by about +31 ms, which its strict rule blocks (beyond 30 ms);
  - losers: dubstep and trap, the failure modes of §5, plus garage and techno-minimal-01, which lose only to the delay.

  Two chip jobs passed (plan §5.3g), and the owner turned early on by default (2026-12-27).

**Owner, 2026-12-02: a signal beside the proven mechanisms, not a decision.** Until it is shown reliable, on hardware as well as offline, the verifier only computes and reports its score at each onset. No LED, picker, pattern-bias, tempo or repetition decision uses it. If it proves reliable, the owner decides what it may inform, and how it should assist and be corrected by the other estimators (tempo, phase, pattern, an on-chip repetition measure; research in progress). Every number here is measured against the owner's complete reviews only (blinky-corpus `edm/drums_human/`, 11 tracks on 2026-12-02); unreviewed tracks' labels are not accurate and play no part.

**2026-12-05: the kick-against-bass half is designed separately.** The owner made better kick input the next step of the coupled-rhythm plan. Its question is different from this note's: not drum hit against hat at the picker, but kick against bass note among the un-biased kick-band events that S3, the pattern-sequence table and the cycle choice learn from. It is `COUPLED_RHYTHM_PLAN_2026_12.md` §4.25: a percussive confirmation of each kick event (median-filter harmonic/percussive separation, FitzGerald 2010; Driedger et al. 2014), with no fitted weights, reported only. This note's verifier is unchanged.

## 1. The problem, measured

The `drum_errors` tracker study (`tests/tracker/drum_errors_study.py`, `tracker-study.yml`; #208), at device level and 60 fps:

- **Recall is high and precision is low:** 5,087 detections against 3,020 drum hits (a kick and a snare together are one hit). Pooled precision 0.536, recall 0.902, drum F 0.672.
- **Most false detections fall off the pattern, on offbeats (likely hats; the study has no hat labels, so this is not measured).** 1,667 of the 2,362 fall where the human pattern has no kick or snare, 1,227 of those on 8th and 16th offbeats. 456 more fall in a pattern slot with nothing in it that bar; 239 are timing near-misses (50–100 ms).
- **Strength separates them only relative to each track.** False hits are weaker than real ones on most tracks, but a false hit on trance-goa-mantra (median 0.62) is as strong as a real one on edm-trap-electro (0.61). A per-track strength threshold chosen with the labels would lift mean drum F from 0.667 to 0.742; a label-free running-median threshold gains nothing (0.664), since the right threshold runs from 0.30 to 0.85.
- **Misses are concentrated:** edm-trap-electro (kick recall 0.51), dubstep-edm-halftime (0.57 / 0.50) and techno-dub-groove; every other track is above 0.96. A verifier can't add a missed hit; those are a separate problem (section 7).

So the root cause of most lost drum F is a detector that fires on any sharp onset, hats included, with no notion of what this track's kicks and snares sound like.

## 2. What the literature says

- **Detect, then classify.** Automatic drum transcription has long split the task into an onset stage and a per-onset classifier: Wu et al.'s review (IEEE/ACM TASLP 2018; `ONSET_DETECTION_LITERATURE_2026_05_02.md`) calls this family segment-and-classify, alongside separation-based, match-and-adapt and activation-based methods. Gillet & Richard (IEEE TASLP 2008, "Transcription and separation of drum signals from polyphonic music") classify each detected onset from spectral features. Our picker is already the onset stage; the verifier is the classifier, reduced to one question (a kick or snare, or not).
- **Adapt to the track, anchored.** Drum sounds differ per track (the owner: "every track's snare sounds different"). Yoshii, Goto & Okuno (TASLP 2007) adapt seed templates to each song. Every adaptation that worked was anchored: Dittmar & Gärtner (DAFx 2014) found fully adaptive templates worse than fixed ones, and Arazo et al. (2019) show self-training fits its own mistakes without trusted anchors (`ADAPTIVE_DETECTION_RESEARCH_2026_11.md` §4). Here the anchor is twofold: weights fixed offline on human-reviewed hits, and per-track statistics taken from the track's strongest detections, not all of them.
- **Normalize against the track.** Stowell & Plumbley (ICMC 2007) normalize each band against the playing track; the verifier normalizes its features the same way (section 3), which is what makes one set of weights work across tracks with different levels and timbres.

## 3. The design

**Where it sits.** In `AudioTracker::pickOnset`, after the detector and the picker have produced a candidate, before it becomes an onset. One place for both detectors (SuperFlux and the NN), through the `OnsetDetector` abstraction, as CLAUDE.md requires.

**Its inputs.** The features at the candidate's frame in the harness's `--frame-features` dump. HFC, flux, bass flux and centroid are `SharedSpectralAnalysis`'s getters. `e0`, `e1` and `f0` are not: only the harness's `FrameDump::hook` computes them (`tests/tracker/tracker_harness.cpp`), as band means of the compressed magnitudes (`getMagnitudes()`): `e0` and `e1` the mean magnitude over FFT bins 1–2 and 3–4 (62.5–187.5 and 187.5–312.5 Hz), `f0` the mean binwise half-wave difference over bins 1–2 against the previous frame, unfiltered (the bass-flux getter uses SuperFlux's 3-bin max filter). The chip must add that extraction, with the previous frame's magnitudes for those bins, to reproduce the offline inputs. The 8 that separate real hits from false ones best on the reviewed tracks (within-track AUC, true vs false): HFC (0.78), low-band energy `e1` (0.76), flux (0.76), bass flux (0.73), the candidate's onset strength (0.71), band flux `f0`, band energy `e0`, centroid.

**What it knows about "this track", honestly: little.** The weights are fixed, fitted on other tracks' reviews. The only per-track part is the normalization below: each feature is compared with running averages, anchored on the strongest detections: the anchor means span roughly the last 128 detections (α = 1/32, updated only for the quarter above the 75th percentile; about 40–80 s of music), the deviations roughly the last 32 (10–20 s). So "this track" means "the recent loud detections", and it assumes those are drum hits. That assumption is what fails on edm-trap-electro and dubstep-edm-halftime, whose hats are as loud as their hits. It learns nothing lasting about a track's kick or snare sound.

**Track-relative, causal, anchored normalization.** For each feature, a running estimate of where the track's confident detections sit and how much its detections vary:
- a running 75th percentile of onset strength (stochastic approximation, one float);
- for detections above it (the anchors), an exponential moving average of each feature (α = 1/32);
- over all detections, an exponential moving average of each feature's absolute deviation (α = 1/32).

A candidate's input is `(x − anchor mean) / (1.25 × mean abs deviation)`, clipped to ±6. No buffer: 8 features × 3 floats plus the quantile is about 100 bytes, against ~8.7 KB for a 64-detection window of 34 features. It also scored better (below).

**The score.** A logistic model: 8 weights and a bias, fixed offline, one dot product and a sigmoid per candidate (tens of operations a few times per second). Offline, "keep the candidate if p ≥ 0.3" is how its value is measured below; on the device the score is only reported (owner, above).

**Measured** (offline, on the study's per-detection output; weights fitted leave-one-track-out):

| | mean drum F | tracks below today's detector |
|---|---|---|
| today | 0.667 | — |
| verifier, 34 features, 64-detection window | 0.715 | 3 |
| verifier, 34 features, running averages | 0.751 | 3 |
| **verifier, 8 features, running averages** | **0.761** | 2 |

Per track (today → 8 features, running averages): amapiano 0.81 → 0.87, dnb-energetic 0.82 → 0.92, dnb-liquid 0.85 → 0.86, **dubstep 0.67 → 0.59**, **trap 0.54 → 0.53**, reggaeton 0.34 → 0.63, techno-deep-ambience 0.79 → 0.90, techno-dub-groove 0.54 → 0.64, techno-machine-drum 0.82 → 0.89, trance-goa 0.48 → 0.64, trance-party 0.67 → 0.90.

**Not yet held out:** the 8 features, the threshold and α were chosen with all 11 tracks visible. The weights are held out; the choices are not. The adoption run (section 6) nests them.

## 4. What it would replace, if it proves reliable (not now)

CLAUDE.md asks that a new stage replace a mechanism, not stack on one. The picker has two decision mechanisms left after #280:

- **The picker's delta** (`fluxPeakWeight`, a fixed `fluxDelta` until plan 7a; `pulseOnsetFloor`) is today the only precision control: it was swept for the best drum F, trading misses for hats. With a verifier, delta stops deciding and only proposes: it is re-set for recall (candidates are cheap to reject) and the verifier carries precision. Same parameter, one job instead of two; its new value comes from the adoption sweep, inside this design.
- **The rhythm-pattern bias** (`onsetPatternBias`) also rejects candidates, by position. The owner wants it (it is how musical repetition shows), so it stays. Measure whether, once the verifier exists, the bias still adds drum F or repetition consistency (`repS`); if it doesn't, the owner decides whether it goes. The PLP pattern value at the candidate could instead be a verifier input, folding the two into one decision. That's an open choice for the owner.

## 5. Failure modes to fix before it ships

- **dubstep-edm-halftime (0.67 → 0.59):** its detections are already 88% real, so normalizing against them makes the weaker real hits look below average. Candidates to test: abstain while the track's detections look mostly real (for example, when few candidates fall on 8th/16th offbeats of the tracker's own grid); or weight anchors by pattern agreement instead of strength alone.
- **edm-trap-electro (0.54 → 0.53):** its false hits are as strong as its real ones and its misses dominate (kick recall 0.51). The verifier can only hold it level; the misses need their own look (section 7).
- **Per-track losses are reported beside the mean** (section 6): fix both or have the verifier abstain there, but a single losing track is a later investigation, not a veto (owner, 2026-12-07).

## 6. How it's adopted

1. **Offline,** leave-one-track-out with the feature set, threshold and α chosen inside each fold (nested). The study output holds only today's picks, so it measures the verifier at today's delta only; each lower delta that section 4's re-set considers needs the full picker and verifier replayed in the harness at that delta, inside the same nested evaluation. Report mean drum F, each track's change and `repS`; the mean gain across styles is what counts (owner, 2026-12-07), not any single track.
2. **In the host harness,** the score computed in `pickOnset` and written out per onset, changing nothing it picks, for both detectors, the same reviewed tracks, device level, 35/60/90 fps. The offline numbers must reproduce from it.
3. **On the box:** the score reported per onset (a stream field), changing nothing; the box's runs show whether it behaves on the device as it did offline, including its consistency across repeats.

   **Step 3's rules, registered 2026-12-26 before its numbers** (`chip_pl --verifier`; the rules are `tests/tracker/chip_verifier.h`'s, its tests `tests/tracker/test_chip_verifier.cpp` with must-fail `CPV_MUTANT` 1–8).
   - **Data:** box job b5bce43bb5ec (a staging-equivalent build, #576, K_gate), the 18 complete reviews, 2 runs, both chips through their mics; its bundles (blinky_time release `chip-pl-b5bce43bb5ec`). One build.
   - **A pick's `vp`:** the stream carries the last scored pick's `pHit`, and a pick settles 2 frames after its frame. A pick's frame is the `sf` of the last stream line at or before it. A vp event is a line whose `vp` differs from the line before's (the first line's value is carried in from before the run). In line order, each event goes to the earliest pick still waiting whose frame is 1–5 frames before the event's `sf`. A pick past that window gets no `vp`: it was unscored (warm-up, unmatched) or its `pHit` repeated the last pick's to 3 decimals. An event with no pick waiting is an orphan. A pick without a `vp` is kept at every cut-off and left out of the AUROC. The recovery's counts, read before this was committed (nothing else was): nRF 98.2% of 16,409 picks have a `vp`, 15 orphan events (0.1%), event delays 1–5 frames; ESP32-S3 97.9% of 15,861, 69 orphans (0.4%), delays 2–4.
   - **A pick's truth:** the drum score's own one-to-one matching at the drum tolerance (blinky-corpus `drum_pick_truth`, at the lag the box's drum score used): true on a human kick or snare, left out on a minor hit, else false. Drum F today is the box's own per run (71 of 72 runs exactly; one only to within one true positive, since the capture keeps times to 0.1 ms).
   - **Measured, per chip:** the pooled AUROC of `vp`, true against false, beside onset strength's on the same picks, with a 95% bootstrap interval by track (10,000 resamples of the tracks, seed 0) for `vp`'s and for `vp` minus strength; within-track signs. Mean drum F today against dropping the picks with `vp` below 0.1 (the shipped cut-off) and below 0.3 (the host's held-out one): per track the mean over its runs, the mean gain with its paired bootstrap 95% interval by track, tracks up and down, the sign-flip p. Repeats: run 1's and run 2's picks paired one-to-one within 32 ms on the track clock (t − lag + seek); the `vp` correlation of the pairs with a `vp` in both, and the share kept or dropped alike at each cut-off; the per-track gain and AUROC, run 1 against run 2.
   - **The rule, per chip.**
     - Readable: at least 90% of the picks have a `vp`, and at most 1% of the events are orphans.
     - Behaves as offline, both of:
       - separates: `vp`'s pooled AUROC is above strength's (the interval of the difference above 0), and `vp`'s AUROC is above 0.5 within at least 16 of the 18 tracks (host 0.871 against 0.719, 18/0);
       - helps: the mean drum F gain at cut-off 0.1 has its 95% interval above 0 (host +0.116 [+0.073, +0.160], 16/2).
     - Consistent across repeats: at cut-off 0.1, at least 90% of the paired picks are kept or dropped alike, and the per-track gain correlates run 1 against run 2 at r ≥ 0.7.
     - Cut-off 0.3 is reported without a rule: the host chose it for refit weights, and the chips carry the shipped ones.
   - **Step 3 is met** when both chips are readable, behave as offline and are consistent. The mean gain across styles is what counts; a losing track is a later investigation. Met or not, 4e (the verifier as a vote) needs the owner's decision on what it may inform (R1).

   **Step 3's result (2026-12-26): not met as registered.** Both chips separate true from false picks and gain drum F, by wide margins. The consistency bar is missed by 0.7 points on both chips: 89.3% of the paired picks are kept or dropped alike at cut-off 0.1, against the bar of 90%. Every test passed before any number was read: `test_chip_pl.sh` (CPL 1–11, CPV 1–8) and the corpus's `cpp/check.sh` (mutants 1–53). Numbers from `chip_pl --verifier`, on the job and rules above.

   | | host (§ "Built", 18 reviews) | nRF52840 | ESP32-S3 |
   |---|---|---|---|
   | picks; with a `vp` | 9,620; 98.8% scored | 16,409; 98.2% (291 none, 2 before the stream; 15 orphan events) | 15,861; 97.9% (329 none; 69 orphan events) |
   | AUROC, `vp` (pooled [by-track 95%]; within-track) | 0.871; 18/0 (held-out refit 0.877) | **0.920** [0.898, 0.942]; 18/0 | **0.919** [0.891, 0.944]; 18/0 |
   | AUROC, onset strength | 0.719; 17/1 | 0.655; 16/2 | 0.680; 18/0 |
   | `vp` − strength [95%] | — | +0.265 [+0.220, +0.305] | +0.239 [+0.189, +0.279] |
   | mean drum F today → cut-off 0.1 | 0.639 → 0.755 (+0.116 [+0.073, +0.160]), 16/2 | 0.621 → 0.714 (**+0.093** [+0.070, +0.119]), 18/0 | 0.640 → 0.730 (**+0.090** [+0.064, +0.119]), 17/1 |
   | → cut-off 0.3 | refit 0.769 (+0.130), 16/2 | 0.771 (+0.151 [+0.107, +0.194]), 17/1 | 0.782 (+0.142 [+0.084, +0.198]), 17/1 |
   | repeats: kept or dropped alike at 0.1 (at 0.3) | — | **89.3%** (86.3%) of 6,802 pairs | **89.3%** (86.4%) of 7,035 pairs |
   | repeats: paired picks' `vp` r; per-track gain r at 0.1; per-track AUROC r | — | 0.844; 0.973; 0.943 | 0.864; 0.984; 0.905 |
   | verdict: readable, separates, helps, consistent | | yes, yes, yes, **no** | yes, yes, yes, **no** |

   - **In-sample for the weights.** The shipped hit weights were fitted on the chips' recordings of these same tracks (§ "Built"), so the chips' AUROC compares with the host's in-sample 0.934, not its held-out 0.877. A held-out reading on the chips needs a refit on the chips' candidates held out by track, or new tracks, which the owner has ruled out (2026-12-15).
   - **Per-track losers.** At 0.1 the only loser is dubstep-edm-halftime on the ESP32-S3: −0.018 (run 1 −0.041, run 2 +0.005). The nRF52840 gains +0.015 there, its smallest gain. At 0.3 dubstep loses on both chips (−0.050 nRF52840, −0.174 ESP32-S3). It is the failure that section 5 predicted: dubstep's picks are already mostly real. Trap gains on the chips (+0.084, +0.065) where the host lost.
   - **Repeats.** Per track the verifier repeats closely: the gain correlates at 0.97–0.98 run to run, and every other track's gain at 0.1 has the same sign in both runs. Per pick about 11% of the pairs flip across the 0.1 cut-off between runs, and 8% (ESP32-S3) and 14% (nRF52840) of run 1's picks have no partner in run 2 at all.
   - **Next (a follow-up, not a decision):** find why paired picks flip. Candidates are a `vp` near the cut-off, and the normaliser's state, which differs when the picks before it differ. The flips can be read from these same captures. 4e still needs the owner's decision on what the verifier may inform (R1).

   **Why paired picks flip: registered 2026-12-26 before its numbers** (`chip_pl --verifier-flips`; the definitions are `tests/tracker/chip_verifier.h`'s flip study, its tests `test_chip_verifier.cpp` 8–10 with must-fail `CPV_MUTANT` 9–16). The same job, bundles, pairing (run 1 against run 2, 32 ms on the track clock) and truth as above; nothing but the numbers above has been read. A pair counts when both picks have a `vp`; it flips when one `vp` is below 0.1 and the other isn't. Per chip, and both chips together (a track's pairs on both chips one unit), every interval a 95% bootstrap by track (10,000 resamples, seed 0):
   - **The shortfall:** the share of pairs kept or dropped alike, with its interval. The miss is inside the noise when 0.90 is inside it.
   - **(a) Near the cut-off:** `|vp − 0.1|` per pick for flipping and stable pairs (quartiles), and the share of flips with both `vp` in [0.05, 0.2]. Against that, the flip rate one homogeneous noise would give: on the logit, each pick is its pair's value plus noise with one spread for all picks. A pair's mean m and difference D are then independent, and the pair flips when |D| > 2 |m − logit 0.1|. So P(flip) = 2 (1 − Φ(2 |m − logit 0.1| / sd(D))), summed over the pairs at their own m, with sd(D) from the MAD (and from the plain SD beside it). **Reading:** the flips are noise at the boundary when observed minus predicted (MAD) has an interval containing 0.
   - **(b) The normaliser:** the autocorrelation of D along each track's pairs in time order, centred on that track's mean, at lag 1 (with its interval) and lag 16 (the normaliser's α = 1/32 remembers about 32 candidates); P(flip) after a flipped pair against after a stable one; the flip rate by time from the run's start (< 10 s, 10–30 s, ≥ 30 s) and with or without an unpartnered pick (either run) in the 2 s before the pair; per-track agreement. **Reading:** drift shows as a lag-1 autocorrelation with its interval above 0, flips that follow flips, or flips concentrated early or after unpartnered picks. Per-pick noise shows none of these.
   - **(c) What flips:** pairs by their two picks' truth (both on a hit, both false, one of each, a minor hit in either): each class's flip rate and its share of the flips. Hits lost to flips (the dropped pick of a flipped pair is on a hit) and false picks kept by them.
   - **(d) Against the picker:** the picker's own repeat, the Dice of the picks 2P / (n₁ + n₂), and of the true picks; the same after the cut-off (the picks kept; the true picks kept). A strength cut-off matched per track to the share of paired picks `vp` drops, with its agreement on the same pairs: a score read straight from the mic, with no normaliser. **Reading:** the verifier adds inconsistency to what the chips output when the kept picks' Dice is below the picks' Dice, and to the hits they output when the kept true picks' Dice is below the true picks'. A matched strength cut-off agreeing within a point of `vp` says the flip level is what any cut-off dropping that share gets from the mic; one agreeing clearly more points at the score.
   - **The pair's offset:** the flip rate by |Δt| between the two picks on the track clock (≤ 8 ms, 8–16 ms, > 16 ms): picks a frame apart see different frames.
   - **What a flip costs:** drum F at 0.1 against each run with its flipped pairs' picks decided by truth (kept iff on a hit: the most the flips can cost), and decided by the pair's mean `vp` (consistent, with no new information): per track the mean over its runs, the mean change with its paired interval by track.

   **Why paired picks flip: the result (2026-12-26).** The miss is noise at the boundary. Every test passed before any number was read (`test_chip_pl.sh`: CPL 1–11, CPV 1–16). Numbers from `chip_pl --verifier-flips` on the job above; intervals are 95% by track.

   | | nRF52840 | ESP32-S3 | both chips |
   |---|---|---|---|
   | pairs with a `vp` in both; flips | 6,802; 725 | 7,035; 752 | 13,837; 1,477 |
   | kept or dropped alike | 89.3% [87.4, 91.5] | 89.3% [87.2, 91.6] | 89.3% [87.4, 91.5] |
   | median \|vp − 0.1\|, flipping (stable) pairs' picks | 0.050 (0.544) | 0.047 (0.460) | 0.049 (0.501) |
   | flip rate observed; one-noise model (MAD; plain SD) | 10.7%; 11.5% (12.5%) | 10.7%; 11.0% (12.2%) | 10.7%; 11.2% (12.5%) |
   | observed − model (MAD), points | −0.85 [−1.74, +0.05] | −0.27 [−0.97, +0.48] | −0.51 [−1.20, +0.15] |
   | sd(D), the paired picks' logit difference (MAD) | 1.38 | 1.14 | 1.24 |
   | D's autocorrelation along a track, lag 1 (lag 16) | −0.010 [−0.063, +0.049] (+0.014) | +0.007 [−0.057, +0.087] (+0.027) | −0.002 [−0.056, +0.060] (+0.019) |
   | P(flip) after a flip; after a stable pair | 10.0%; 10.8% | 10.2%; 10.8% | 10.1%; 10.8% |
   | flip rate: < 10 s, 10–30 s, ≥ 30 s into the run | 10.8%, 10.5%, 10.7% | 12.8%, 11.6%, 10.1% | 11.8%, 11.1%, 10.4% |
   | flip rate with no unpartnered pick in the 2 s before; with one or more | 10.5%; 10.7% | 10.7%; 10.7% | 10.6%; 10.7% |
   | flip rate, pairs both on a hit; both false (share of the flips) | 1.7% (8.3%); 19.9% (91.7%) | 2.0% (9.6%); 19.5% (90.4%) | 1.9% (8.9%); 19.7% (91.1%) |
   | hits lost to flips; false picks kept by them | 60; 665 | 72; 680 | 132; 1,345 |
   | flip rate by the pair's offset: ≤ 8 ms, 8–16 ms, > 16 ms | 10.0%, 11.0%, 12.0% | 9.8%, 13.5%, 26.4% (53 pairs) | 9.9%, 12.0%, 12.6% |
   | drum F at 0.1; flips decided by truth; by the pair's mean `vp` | 0.714; +0.024 [+0.018, +0.029], 18/0; −0.004 [−0.007, −0.001], 3/15 | 0.731; +0.028 [+0.021, +0.034], 18/0; −0.002 [−0.007, +0.002], 6/12 | 0.722; +0.026 [+0.020, +0.031]; −0.003 [−0.007, +0.001] |
   | Dice of the picks (of the true picks) | 0.857 (0.934) | 0.925 (0.970) | 0.891 (0.952) |
   | Dice after the cut-off: kept (kept true) | 0.832 (0.928) | 0.880 (0.963) | 0.856 (0.945) |
   | a strength cut-off matched per track: alike | 79.2% | 73.4% | 76.2% |

   - **The shortfall is inside the noise.** 0.90 lies inside the by-track interval on each chip and on both, and the interval is about ±2 points wide. The track-to-track spread is real (trance-infected-vibes 0.82 to breakbeat-drive 0.98, on both chips alike).
   - **(a) Yes: the flips are boundary noise.** Flipping pairs sit near 0.1 (median distance 0.049, against 0.50 for stable pairs). One noise of the same spread for every pick predicts the flip rate to within a point, a little above what is seen, on both chips. That noise is about 0.9 on the logit per pick (sd(D) / √2), a factor of about 2.4 in odds. So "near" reaches past [0.05, 0.2], which holds only 36% of the flips.
   - **(b) No: the normaliser doesn't drift apart between runs.** Paired differences don't persist along a track (lag 1 ≈ 0, its interval about ±0.06), flips don't follow flips, and unpartnered picks before a pair don't raise its flip rate. The first 10 s flip a little more on the ESP32-S3 (12.8% against 10.1% after 30 s), which fits the warm-up, but it holds only a tenth of the pairs.
   - **(c) Mostly false picks.** 91% of the flips are pairs of two false picks, which flip at 19.7%; pairs of two hits flip at 1.9%. Only 132 of 13,837 pairs lost a hit to a flip. No pair met a minor hit.
   - **(d) The verifier's per-pick repeat is about the picker's.** The picker itself fails to repeat about 11% of its picks (Dice 0.891), as often as the verifier flips. After the cut-off the kept picks' Dice is 3.5 points lower (0.856), but the true picks' Dice drops only 0.7 points (0.952 → 0.945): the extra disagreement is in false picks. A strength cut-off dropping the same share per track agrees only 76%, so a cut on the mic's own level repeats far worse than `vp` does.
   - **The pair's offset** adds a little: pairs more than a frame apart flip at 12–13%, against 9.9% within 8 ms.
   - **What the flips cost.** Deciding every flipped pair by truth would add +0.026 drum F, the most they can cost. Deciding each pair alike by its mean `vp` changes drum F by −0.003 [−0.007, +0.001]. Consistency alone buys nothing, because a flipped pick near 0.1 is a coin toss at any cut-off.
   - **Verdict:** the repeat miss is the boundary's own noise, not a defect: the flips are what the measured per-pick spread gives at the density of picks near 0.1, with no drift, mostly on false picks, and they cost no drum F. The 90% bar was set without a baseline, and the mic's own matched baseline repeats at 76%. The rest of step 3 stands as met on both chips. Whether to read step 3 as met is the owner's call (the registered rule is unchanged); 4e still needs the owner's decision on what the verifier may inform (R1).
4. **Only then,** and only as the owner decides, may it influence anything.
5. **The weights** are fitted by a script in `tests/tracker/` from the study output and written to a generated header with a check that the header matches the script's output. They are refitted and re-scored, the same way, as the owner completes reviews; a refit replaces the header only if step 1 shows a mean gain.

## 7. Out of scope here

- **Missed kicks on trap and dubstep.** Trap's 808 kicks and dubstep's halftime kicks are missed at the picker, before any verifier. Next: look at their frames in the study output (onset strength and delta at the missed kicks).
- **Telling kicks from snares.** The task is drum hits; which drum doesn't matter (CLAUDE.md).
- **The NN as a teacher** (`ADAPTIVE_DETECTION_RESEARCH_2026_11.md` §4). The verifier is the cheaper version of the same idea: a classifier trained on corrected labels, applied only at candidates.

## Open questions for the owner

- ~~Does the verifier replace the pattern bias, take the pattern value as an input, or sit beside it (section 4)?~~ Beside it (owner, 2026-12-26).
- The vote's latency: WAIT's +32 ms on every kept onset, or EARLY's smaller delay with its disagreement (plan §5.3g's screen reports both).
- Is a drum-F gain with `repS` unchanged enough, or must `repS` rise too?
