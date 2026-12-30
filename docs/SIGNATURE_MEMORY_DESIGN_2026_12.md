# The signature memory: class-free events weighted by their own repetition (design, 2026-12-22; built host only, failed its host gate, removed)

**Owner, 2026-12-22:** "onsets should simply be given a sonic signature based on how much they stand out in the mix and their frequency band/content. when similar onsets are more repetitive and predictable they should be tracked by the pattern with more importance. we dont care if it is a kick, snare, or hat. we should also be tracking patterns outside of onsets ... any repeated signal should influence the pattern lock." Step 2 of the order in `COUPLED_RHYTHM_PLAN_2026_12.md` ("Where it stands").

**Result (2026-12-22):** K_sig scored 0.087 against K_soft's 0.315 (mean PL_f, 18 reviews, exact bar null, unlabelled repeats don't-care, five sub-frame shifts), 17 of 18 tracks down by more than 0.05; below the unweighted class-free fold (0.199). It missed Step 1's gate and was removed (plan §9 "K_sig"; the code is PR #541's commit 83dd69e3). The design below is as built; K_soft with beat sharing is the only predictor since 2026-12-30 (plan §5.3n), and K_snare and K_gate below no longer exist.

## Why

- The pattern lock signal's best predictor on the host, K_soft (0.317 on the exact bar null with unlabelled repeats don't-care, plan §9's 2026-12-22 re-score; 0.315 in the gate run below, the mean over five sub-frame shifts), folds every candidate onset weighted by `SnareScore::pHit`. That weight is a logistic model fitted to the human kicks and snares: a class model by another name.
- The same fold unweighted (`sfold_onsets`) scores 0.197 (0.199 in the gate run). So the weighting is what carries K_soft, and the owner's model says what it should be instead: how well similar events repeat, measured by the chip itself.
- K_snare and the kick gate are class-shaped too (stage D's snare classifier, the kick-versus-bass check). The design would replace all three in the lock path rather than add a fourth.

## Research (`[V]` read this session in the source or code; `[R]` recalled, not checked)

**Grouping onsets without classes.**
- Hazan, Marxer, Brossier, Purwins, Herrera & Serra 2009 (Connection Science 21:119–143) [V]: causal, unsupervised timbre symbols for drum events plus a timing expectation, the closest published system.
  - 13 MFCCs over 100 ms, a 40-event bootstrap choosing K by AIC/BIC over diagonal GMMs, then online k-means at rate 1/n_k.
  - Cluster/class ratio 0.75 with AIC; BIC collapsed to one cluster in 20% of runs. Both chose fewer clusters than classes. The joint what/when model was best.
  - ENST drums only, not mixes.
  - Adopted: the running stage (nearest centroid, rate 1/n), with leader-style spawning in place of the GMM bootstrap.
- Marchini & Purwins 2010/11 [V, abstract]: cluster at several thresholds and keep the level whose sequence is most regular. That is the owner's idea; per-group predictability weights do it without choosing a level.
- Paulus & Klapuri, DAFx 2003 [V, abstract]: cluster events, then name clusters by metrical position. It supports role from position; the naming step is what this design leaves out.
- Not adopted: semi-adaptive NMF (Dittmar & Gärtner, DAFx 2014 [V]), which needs templates trained on isolated hits and is class-shaped, and Smaragdis's NMD [R], which is offline. REPET is offline, and the epoch fold already is the repetition model (`PATTERN_RECOGNITION_RESEARCH_2026_12.md`).

**Weighting by predictive success.**
- Dynamic model averaging (Raftery, Kárný & Ettler, Technometrics 2010) [V]:
  - w ← (w^α + c) / Σ, then × each model's predictive likelihood;
  - α = 0.99 and c = 0.001/K, results insensitive over α 0.97–0.995.
- Fixed share (Herbster & Warmuth 1998) [R]: the floor c keeps a dormant group revivable when a section brings it back.
- IDyOM's entropy weighting (Pearce, Conklin & Wiggins 2005) [V, secondary]: its models predict one alphabet. Ours predict different events, so the mixture is arithmetic: a product would zero every bin one group leaves empty.

**Salience.**
- The chip already computes `PROMINENCE_DB` per candidate: its attack level against the mean of the frames before it [V, `SnareScore.h`].
- It is level-relative, so it survives the mic's gain and the music's compression. Povel & Essens 1985 and Parncutt 1994's accents work on symbolic sequences [R], and no published audio salience measure is better grounded for this use.

**Folding signals other than onsets.**
- Band-accent folds (Klapuri 2006 [R]), fluctuation and onset patterns (Pampalk; Pohle et al. 2009 [V, secondary]), and bar-length patterns as genre cues (Dixon, Gouyon & Widmer 2004 [V, abstract]) are all similarity descriptors.
- No source merges envelope folds and onset folds into one prediction, so here envelopes join only as members of the same weighted mixture.
- Band-specific folds as a replacement for the period's fold regressed 8–10 of 18 tracks ("Don't retry"). As weighted members they are a different use, decided by the gate below.

## Design (K_sig, a `plvariant` beside the five rules)

**Signature.**
- K_soft's own candidates (every decided, scored snare-score candidate), so the comparison isolates the weighting: the class model's `pHit` against each group's own record.
- The signature is the 11 band attack dBs (`ATTACK1_B0..B10`, 62.5 Hz–8 kHz) as they are: all in dB, so a Euclidean distance over them needs no normaliser (none, no warm-up).
- Salience = `PROMINENCE_DB`, clipped to [0, 40] dB (the uint8 store's range; not tuned).

**Groups.**
- Leader clustering (Hartigan 1975), G = 8: each candidate joins its nearest centroid within R = 6 dB RMS over the bands (a doubling of amplitude per band), else it spawns a group.
- When all 8 are used, the stalest group with no weight is replaced (else the least weighted). Its generation is bumped, so its old events no longer count in the new group's fold.
- Centroid rate 1/min(n, 64). Groups and records restart on S3's new-track signal.

**Folds.**
- Per group: K_soft's own `foldBins` and shape on its events, at K_soft's cycle (the power-of-two multiple of the period in 1.5–3 s; no beat/bar choice, plan step 3), weighted by salience.
- One fold code path, the group id a filter.

**Weights.**
- Each group's prequential record. At each cycle report, the group's prediction for the cycle before the one that just ended, recomputed from the epochs before it only, is scored against that group's own events in it. That cycle is fully decided: a candidate is stored 2 frames after its frame, so the cycle that just ended can lack its last hits (the lock's check stops `LATE` frames early for the same reason). Scoring the cycle that just ended charged every end-of-cycle sound a miss each cycle: the first host run floored the kicks' group on techno-deep-ambience and scored K_sig at chance (mean 0.004).
- The score is the F at the match tolerance minus its exact mean over every rotation of the predicted bins. A dense, even group (hats in every 16th) gains nothing for filling every bin; a sparse, consistent one gains a lot.
- The weight is the record's forgotten mean (α = 0.97 per report, from dynamic model averaging's published range), floored at 0.
- Not DMA's likelihood product: the groups predict different events, so a likelihood mixture has no common target, and the chance-corrected gain needs no temperature constant. A dormant group revives as soon as its gain turns positive, which is what DMA's fixed share was for.

**Not self-referential.** The weights and the combined mask feed nothing back: not the assignment, not the folds, not the period.

**Output.**
- K_soft's own fold, with K_soft's `p` replaced: each candidate weighs its group's record relative to the best group's, times its salience. Then K_soft's shape, peak rule and mapping onto the cycle.
- One train, not a mean of per-group folds: the groups predict different hits, so their events add. The first build took the weighted mean of each group's own normalised fold; every peak was divided by the number of groups that had one and fell under the peak rule's level, so K_sig predicted nothing on most cycles (the second host run, 0.034). `testSigTwoSounds` holds it.
- Each predicted hit's strength (for "big visuals for big hits") is the fold's value there, which already carries salience and the record. Reported only, like everything in the lock path.

**Envelopes (a second variant, K_sig_env; not built yet).** The low, mid and high band fluxes as three more members: leaky phase histograms on the nRF52840, full refolds on the ESP32-S3. They are scored by the same prequential rule.

**Memory on the nRF52840 (estimate, to be measured in `rsBytes`):**

| Item | Bytes |
|---|---|
| Event ring, 160 × 4 B (frame, group, salience) | 640 (replaces K_soft's 480) |
| Centroids, int16 | 192 |
| Group counts and recency | 32 |
| Weights | 64 |
| Frozen predictions | ~100 |
| Envelope histograms (K_sig_env) | ~290 |

About 1.4 KB, +0.9 KB net. It fits under R6's 4096 B only with what it replaces removed. Until then, the host harness carries it beside them (host only, `BLINKY_HOST_HARNESS`), and the chip build is the replacing one.

**What it would replace, in the PR that adopts it:**
- stage D's logistic and `pHit` in the lock path;
- K_snare, K_soft and K_gate's switch;
- the kick gate in the lock path.

The chip's own `locked()` check, which matches predictions against the gated kick and stage D events today, is redefined against the groups' weighted events.

## Failure modes, and what to watch

1. **The period is still the limit:** a wrong cycle drives every weight down. Better hits are worth at most about 0.08 (plan §9, 2026-12-14). The cycle-stability reading (plan §9, 2026-12-22) is reported beside PL on every run.
2. **808s:** kicks and bass notes can land in one group and blur its fold.
3. **G:** too many groups dilutes the evidence and slows the weights; too few blurs the patterns. G is fixed, not tuned on the 18.
4. **Group identity churn**, and the 1/n rate trailing a slow drift in timbre.
5. **The weight is not the anchor:** a group that predicts itself well can sit off the human kicks and snares (afrobeat's off-beat). The score decides, with unlabelled repeats don't-care: that is the owner's rule.
6. **Mic clusters differ from clean audio:** the chip–host gap seen with K_snare (2026-12-13). The chips decide.
7. **Cost:** G folds at each cycle report, about 18k inner steps; measured with `RsProfile` before any chip job.

## The test plan and the gate (set 2026-12-22, before any number)

**Step 0: every test before any real track** ("test fully before measuring"). Built for K_sig (`tests/unit/test_pattern_lock_signal.cpp` section 14, mutants 32–37, all caught), plus the harness's end-to-end and no-influence checks: grouping within and beyond the radius, salience not splitting a group, a periodic sound taking over 80% of the weight from a random one and from a dense even one (also on the cycle's last frame, stored after the report), its prediction in its own cycle of the bar only, salience shaping the fold, a first-heard sound earning no record (no peek), slow drift staying one group, a new track restarting the groups.
- Synthetic scenarios (harness WAVs):
  - a periodic timbre beside a random one: the periodic group takes over 80% of the weight within 16 cycles;
  - two identical sounds at different salience: one group, strength follows salience;
  - a slow drift in timbre: the group follows, no spawn;
  - a track change: groups and weights restart;
  - a breakbeat that repeats every two beats: the prediction matches its pattern whatever level the tracker holds.
- Must-fail mutants, each failing one of the above:
  - uniform weights;
  - a weight that reads the cycle it predicts;
  - shuffled group ids;
  - no chance correction in the weight;
  - salience ignored.
- Unit known answers for the clustering, the DMA update and the prequential score in `tests/unit/`.
- The full tracker suite passes with no test rewritten for this change.

**Step 1: host** (staging's C++ harness, the 18 reviews, clean audio, the exact bar null, unlabelled repeats don't-care, micro PL_f from 10 s, sub-frame shifts 0, ±0.25 and ±0.5).
- The decided variants are K_sig and K_sig_env, Holm across the two. Equal weights and one group weighted by salience are reported only.
- Pass: mean ΔPL_f against K_soft above 0 with its 95% paired bootstrap interval above 0. A single losing track is no veto ("average gains over one loser").
- On a miss: one mechanism fix, named and justified, then it goes. G, α, c and the spawn threshold are not tuned on the 18.

**Step 2: the chips** (both chips, bar null, two runs, all 18).
- Adopt when each chip gains at least +0.03 over K_gate.
- Only then the replacing PR: the replaced mechanisms are removed in the same change.
