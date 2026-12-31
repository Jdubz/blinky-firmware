# A small model that nudges the pattern lock's predictions (ESP32-S3): the design (2026-12-29)

**Status: approved by the owner, 2026-12-29. On the ESP32-S3 since 2026-12-30, reported only. Its chip test passed only just, and repeated with the box playing mono it failed one of the four rules by 0.003. With repeating hi-hats no longer counted against it (owner, 2026-12-31) that run passes. It stays reported only until the owner decides (below).** The results in order:

**Correcting the lock, the chip test (owner's go-ahead, 2026-12-31).** The device's next announced hit follows the model; nothing else on the chip changes, so one run holds both sides and the comparison needs no second build. The rule was committed before any chip ran it (`tests/tracker/nudge_chip.cpp`): the reporting build's five parts, but scored on the hits as they were announced in time, not on each cycle as if all its answers had been there from the start. Drum F and repeat consistency can't differ, since the hits are the same; frame timing is the pull request's hardware test.

- **Rehearsed on the reporting build's mono run,** the corrected hits worked out from its reports: +0.042 [+0.014, +0.074], 14 up, 4 down; the 9 that lock best +0.010; over its additions moved +0.080. Dubstep 0.357 to 0.581. Hurt: techno-minimal-emotion -0.064, dnb-liquid -0.015, techno-minimal-01 -0.009, breakbeat-background -0.002. Coming in time costs it nothing.
- **On the chip, live:** running.

**First training run, 2026-12-30: NO-GO, by 0.002.** The run only answers section 6 step 0: can a model predict well enough on songs it has not seen?

| On the held-out songs (197 that count, 101 artists) | Needed | Network (29,473 weights) | Lock alone |
|---|---|---|---|
| AUC | at least 0.900 | **0.898** [0.885, 0.910] | 0.840 |
| Drums predicted, right as often | +0.05 | **+0.195** [0.176, 0.213]: 0.747 | 0.553 |
| Predictions right | no more than 0.01 lower | -0.001: 0.647 | 0.648 |

- **More songs won't close the gap:** AUC 0.888 with 100 songs, 0.897 with 800, 0.898 with all 1,176. The weighted sum stays at 0.884.
- **In locked cycles it trades:** 0.81 of the drums predicted against 0.60, right 0.68 of the time against 0.72.
- **Weakest styles:** drum and bass 0.860, dubstep 0.877. Best: trance 0.944.

**The real model on the 18 tracks' microphone recordings (owner's request, 2026-12-30): FAIL.** The rule was committed first (`tests/tracker/nudge_sim.cpp`, blinky-firmware#651). ESP32-S3 recordings, three starts each, three training runs, replayed on the host.

| | Needed | Measured |
|---|---|---|
| Pattern lock, model less lock alone (0.480 to 0.508) | at least +0.030, interval above 0 | **+0.028** [-0.005, +0.061], 13 up, 5 down: fails |
| The 9 tracks that lock best | above -0.010 | **-0.011** [-0.049, +0.023]: fails |
| Model less the same rule on the lock's own estimate | interval above 0 | +0.073 [+0.044, +0.112]: passes |

- **It predicts more, as reliably:** 0.77 of the drums against 0.66, right 0.885 of the time against 0.880. While locked it is right a little less often: 0.856 against 0.873.
- **Most helped:** dubstep 0.29 to 0.48, breakbeat-drive +0.12, trap and garage +0.09. **Most hurt:** techno-minimal-emotion -0.11, dnb-liquid -0.10.
- **The cap did nothing: a design fault.** At 2 logits a predicted place can always fall below the cut and an empty one can always rise above it, so the capped and uncapped results are identical. What was tested is the model's answer, not a nudge of the lock's.
- **Seen on the 203 held-out songs:** the say improves F at every level of the lock's certainty. But where the lock is surest its own predictions are right 0.78 of the time, and the places the model adds only 0.56.

**The fault corrected, and the test run once more (owner's go-ahead, 2026-12-30): PASS.** The model's pull on a place is now multiplied by `half / (half + evidence)`, the lock's own evidence (0 to 4.6). `half` = 16 was chosen on the 197 held-out songs by a committed rule; the 18 tracks took no part. The rule for the 18 is the first test's, unchanged.

| | Needed | First | Second |
|---|---|---|---|
| Pattern lock, model less lock alone | at least +0.030, interval above 0 | +0.028 [-0.005, +0.061] | **+0.035** [+0.007, +0.064], 14 up, 4 down |
| The 9 tracks that lock best | above -0.010 | -0.011 | **+0.002** [-0.028, +0.029] |
| Model less the same rule on the lock's own estimate | interval above 0 | +0.073 | **+0.038** [+0.020, +0.056] |

- **Predictions:** 0.76 of the drums against the lock's 0.66, right 0.898 of the time against 0.880; while locked 0.870 against 0.873.
- **Most helped:** dubstep 0.29 to 0.47, breakbeat-drive +0.11, trap +0.10, garage +0.09. **Still hurt:** dnb-liquid -0.08, techno-minimal-emotion -0.07, breakbeat-background -0.03.
- **How far to trust it:** it is a second look at the same 18 tracks, the first of which showed what to fix, and the margin over the bar is small. The selection rule was also changed once after its first numbers on the songs (the decision cut was being refitted, which undid the limit; and its margin let "no limit" win). Both versions are in `nudge_sim.cpp`'s header and the history of blinky-firmware#651.
- **It earns** a build for the ESP32-S3 that reports the model's predictions and changes nothing. The chip decides the rest.

**On the ESP32-S3 itself, reported only (2026-12-30, blinky-firmware#661, merged): PASS, only just.** Live sound, 54 plays of the 18 tracks; the rule committed before any chip ran it (`tests/tracker/nudge_chip.cpp`).

| | Needed | Measured |
|---|---|---|
| Cycles without a report; places answered | at most 1 %; 99 % | 5 of 7,090; 99.95 % |
| Longest place | 7 ms | 4.6 ms |
| Pattern lock, with the model less without (0.484 to 0.515) | at least +0.030, interval above 0 | **+0.030** [+0.002, +0.058], 13 up, 5 down |
| The 9 tracks that lock best | above -0.010 | **-0.006** [-0.040, +0.023] |

- **The host foretold it:** the same tracks gain (dubstep +0.17, trap, breakbeat-drive and dnb-energetic +0.08) and the same two lose (dnb-liquid -0.10, techno-minimal-emotion -0.09).
- **Speed:** as floats read from flash a place took 5.2 ms. In 16 bits from the external RAM it takes 1.9 ms, with no decision changed.
- **The training sound was not quite the box's:** the measured microphone path was fed a mono mix, but the box plays left and right from two speakers (dubstep's hits: 134 with the mono path, 86 with a side path estimated from recordings, 88 recorded).

**The same test with the box playing mono (2026-12-31, 54 plays of build 00c716af): FAIL, on the last rule.** Both speakers now play the same mono mix (owner, 2026-12-30; blinky_time#666), which is also what the training songs are. Same model, same rule.

| | Needed | Measured |
|---|---|---|
| Cycles without a report; places answered | at most 1 %; 99 % | 1 of 7,140; 99.95 % |
| Longest place | 7 ms | 4.6 ms |
| Pattern lock, with the model less without (0.494 to 0.528) | at least +0.030, interval above 0 | **+0.034** [+0.002, +0.068], 14 up, 4 down |
| The 9 tracks that lock best | above -0.010 | **-0.013** [-0.045, +0.016] |

- **The same two tracks as before:** dnb-liquid -0.10 and techno-minimal-emotion -0.09. The other seven of the nine change by -0.013 to +0.016. Dubstep gains 0.23.
- **What it does there:** it adds predictions at a fixed place of the bar. On dnb-liquid 87 of its 132 wrong additions are at one place, and 85 of those 87 are on a labelled hi-hat. On techno-minimal-emotion 68 of 88 are at one place, 43 on a hi-hat and 26 on a kick the owner removed from the automatic labels. So it predicts something that does repeat; the score counts kicks and snares only.
- **Its additions and its removals apart:** removing alone gives +0.007 [+0.003, +0.011], and +0.008 on the nine. Adding alone gives +0.026 [-0.005, +0.060], and -0.021 on the nine. The gain and the harm are both in the additions.
- Added predictions that were right had a heard hit within 50 ms 85 % of the time, wrong ones 43 %.

**Next: train once more, on the sound the box plays (written 2026-12-31, before any row was made).** Not to rescue the result: the first model's songs went through a path 3 dB too quiet (measured from a one-channel sweep, which ffmpeg turned down). Only the path file changes (both speakers, full level). The songs, their split, the network, its training, `half` and the way the cut is chosen stay as they were, so nothing is fitted on the 18 tracks. It is then judged in order, and stops at the first failure:
1. the held-out songs (`nudge_judge.h`), against the first model on the same rows;
2. the 18 tracks' mono recordings on the host (`nudge_sim.cpp`'s rule);
3. the chip (`nudge_chip.cpp`'s rule).

**Result (2026-12-31): the retrained model stops at step 1, by 0.001. It isn't put on the chip.** Same 1,176 training songs; the held-out songs are 202, one fewer than before (its replay trips a rounding check in the harness). Both models scored on the same new rows:

| | Needed | First model | Retrained |
|---|---|---|---|
| AUC, held-out songs | at least 0.900 | 0.899 | **0.899** [0.886, 0.911] |
| Drums predicted, right as often | +0.05 | +0.193 | +0.189 |
| Pattern lock, the 18 mono recordings on the host | +0.030, interval above 0 | +0.034 [+0.005, +0.066] | +0.037 [+0.010, +0.066] |
| The 9 tracks that lock best | above -0.010 | -0.000 | +0.005 |

- **The last two rows were run out of order,** in the same command as step 1, and don't count as a pass.
- The 3 dB made no difference that can be told from noise, and more songs add little: 0.897 with 800, 0.899 with 1,176.
- dnb-liquid still loses 0.09, techno-minimal-emotion 0.035 (0.06 with the first model).

**Repeating hi-hats no longer count against a prediction (owner, 2026-12-31).** Written and committed before any number was made with it.
- **What changes:** a prediction on a repeating hi-hat is neither right nor wrong (`tests/tracker/nudge_hats.h`): most of the bars around it have a hi-hat at the same place, and no kick or snare is labelled there. It holds for the lock, the model and the chance level alike, on the held-out songs, the recordings and the chip.
- **What stays:** every limit. A hi-hat never earns a point. The kick and snare score is printed beside and decides nothing.
- **One rule more, on the chip:** the excuse makes stray predictions cheaper on tracks full of hi-hats, so the model must also beat its own additions moved to random empty places (`nudge_chip.cpp`, rule 5). `nudge_sim.cpp` has such a control already.
- **How far to trust it:** the hi-hat labels are the automatic labeller's, not reviewed. And the runs rescored are ones whose first scores led to this decision, so a pass is a second reading of them, not fresh proof.
- **What follows:** both models are rescored in the order above. If the one on the chip passes, the owner is asked whether it may correct the lock. The retrained one goes to the chip only if it passes steps 1 and 2.

**Result (2026-12-31, rule at bfef0bab): both models pass everything they were scored on.**

| | Needed | On the chip now | Retrained |
|---|---|---|---|
| AUC, held-out songs | at least 0.900 | 0.905 [0.893, 0.917] | 0.904 [0.892, 0.916] |
| Drums predicted, right as often | +0.05 | +0.208 | +0.204 |
| Pattern lock, the 18 recordings on the host | +0.030, interval above 0 | +0.035 [+0.010, +0.064], 13 up, 5 down | +0.037 [+0.014, +0.063], 15 up, 3 down |
| The 9 that lock best, host | above -0.010 | +0.003 | +0.007 |
| **Pattern lock, the chip's mono run** (0.470 to 0.504) | +0.030, interval above 0 | **+0.035** [+0.008, +0.066], 14 up, 4 down | not run |
| The 9 that lock best, chip | above -0.010 | **-0.003** [-0.024, +0.017] | not run |
| Less its additions moved at random, chip | interval above 0 | **+0.074** [+0.043, +0.106] | not run |

- **Predicting more isn't what helps:** the same number of additions at random empty places loses 0.039.
- **What was excused:** on the held-out songs 24 % of the places without a drum are repeating hi-hats.
- **Still hurt on the chip:** techno-minimal-emotion -0.07 (was -0.09), dnb-liquid -0.03 (was -0.10), breakbeat-background -0.015, techno-minimal-01 -0.008.
- **The two models can't be told apart.** The chip test of the retrained one hasn't been run.

**Open, the owner's:** whether it may correct the lock's predictions on the ESP32-S3; which of the two models.

**Owner, 2026-12-29:**
- The model is one more input to the coupled rhythm plan. It corrects and nudges the tuned logic, and never replaces it.
- It may see everything the analysis produces, pattern data included, to pick the important moments and reliable hits. Those help pattern tracking and could later tell the LED generators how to react.
- It is trained on our own detector's output compared with offline labels, so it is retrained after each significant change to onset detection or pattern tracking.

## 1. What it could fix

| Gap today | Measured |
|---|---|
| Drums that repeat but aren't predicted | 25% of drums (17-19% with beat sharing and fill-ins) |
| Hits sent that aren't labelled drums | 25-28% of sent hits |
| Drums never offered as a candidate | about 10% |

## 2. Where a nudge helps: simulated, no model trained (2026-12-29)

The real rhythm code ran on both chips' microphone recordings of the 18 tracks, three start offsets each, with made-up opinions added: perfect ones (from the reviews), and ones that are wrong at a realistic rate. In the "repeated" rows a wrong opinion tends to be wrong at the same place every bar, as a real model's would be. A "good" model separates right from wrong at AUC 0.92 by itself, a "modest" one at 0.76. Host replay, exploratory, decided by no rule.

**Pattern lock score, change from 0.48** (the pending long-cycle + sharing package; nRF / S3):

| What is nudged | Perfect | Good, repeated errors | Modest, repeated errors | Useless but confident |
|---|---|---|---|---|
| Each heard hit, as the lock reads it | +0.036 / +0.036 | +0.016 / +0.015 | +0.006 / +0.001 | -0.107 / -0.076 |
| **The lock's next predictions** | **+0.131 / +0.129** | **+0.057 / +0.055** | +0.011 / +0.011 (not clear of zero) | -0.260 / -0.244 |

- **Correct the predictions, not the hits.** It is worth three to four times as much. A good model would take the share of drums predicted ahead from 60% to 70%, with predictions right as often as now (about 90%).
- **Most of that is adding places the lock leaves out** (+0.09 / +0.10 of the perfect gain). Dropping wrong predictions gives +0.035. Simply copying what was heard in the last two bars loses (-0.05), so it takes judgement.
- **Fills:** knowing which hits are one-offs adds nothing beyond knowing which are drums (+0.036-0.038 either way). A "this is a fill" output isn't worth building for this.
- **Feeding the lock its own predictions as evidence hurts** (-0.02 at a nudge of 2). The model's corrections must not go back into the lock's evidence.
- **Hit accuracy needs no model first.** A plainly stricter vote (the cut near 0.3 instead of 0.1) gives drum F +0.07, as much as a good model's nudge (+0.08) and most of a perfect judge's (+0.10). It costs 6-8 points of the drums that fall off the pattern. Using the lock's predictions in the vote gives about 0.01 more at a similar cost, and keeps more of the on-pattern drums.

**What these numbers can't say:** whether a model can be that good. The simulated opinions come from the answers, and no model can know that a drummer will leave out one beat. The predictions were corrected in the score, on the reviews' beat grid; the chip has only its own. `pHit`'s weights were fitted on these tracks, so the vote's gain is optimistic.

## 2b. What it does

At the start of each cycle it looks at every 16th place in the coming cycle and gives one number: how likely is a drum here?
- **It nudges the lock's own estimate for that place** by less the more evidence the lock has: `half / (half + evidence)`. The lock's rule then predicts as it does today. Tempo, picker, vote and evidence stay as they are.
- **"Not sure" means no shift.** That is an ordinary output of the one code path, not a fallback. A missing or mismatched model is a build failure.
- **For the LEDs, later:** they'd get more of the coming hits ahead of time, each with a confidence, so an effect can build towards a hit instead of reacting after it. No LED work is part of this.

## 3. What it reads

All of it is computed on the chip already:
- **What was heard at each place** in the last several bars: `pHit`, strength, low/high balance.
- **What the lock makes of it:** its estimate for the place, the cycle length and how often it switches, and the trust signals.

**One danger is a loop:** predictions that count as evidence confirm themselves (section 2). So the lock's evidence is only what was heard, and the model never reads its own earlier corrections.

## 4. Training data: a fixed half and a remade half

| | Fixed: made once, kept | Remade: for each firmware version |
|---|---|---|
| What | Audio, drum stems, corrected labels, people's checks, microphone recordings | Every cycle: what was heard at each place, and the lock's estimates |
| Made by | The Spark, and people in the drum reviewer | The firmware's own C++, run on the audio |
| Tagged with | Song hash, labelling method id | Firmware commit |

- **Songs:** 1,500, six styles. None of the 18 test tracks. Duplicates are removed by audio fingerprint before any training.
- **Labels:** the automatic drum labels with every correction learned from the 18 reviews. Held out by track, snare F is 0.78 (was 0.71) and kick F 0.94 (was 0.92). They are good, not perfect, so:
  - a moment where the label sources disagree is left out of training, not counted as "no hit";
  - inside a section a person checked, the person's labels are used;
  - the 24 songs in the reviewer measure how good the labels really are on new music.
- **The answers** come from the song's own labels: did a drum come at this place in the next cycle?
- **The microphone gap:** the chips hear a speaker in a room, and results on clean audio have reversed on the chips before. So no song goes in clean: each one first passes through the measured path from file to microphone (`tests/tracker/mic_path.h`: speaker, room, microphone and noise, measured with test sweeps, not from the 18 reviewed tracks), with the level, noise and filter varied so the model doesn't learn one room. A filter made the same way from recordings matched the ESP32-S3's real ones closely (hit agreement 0.889 against 0.79 for clean files; pattern lock within 0.004), except on dubstep. The songs themselves aren't recorded.

## 5. When to retrain

After a change to onset detection or pattern tracking:
1. Remake the second half of the data with the new code.
2. Score the *current* model on it.
3. If its gain has dropped by more than the noise between training runs, retrain. If not, keep it.

The model file names the firmware commit and input list it was trained for. Changing the input list without a new model fails the build. Training data from two firmware versions is never mixed.

## 6. How it is judged

0. **Is it good enough to matter?** On held-out songs it must tell coming drums from empty places nearly as well as the simulated "good" model. A "modest" one gains nothing, and a confidently wrong one does real damage. If it falls short, stop there: nothing goes on the chip. The exact rule, written before any training, is in `tests/tracker/nudge_judge.h`: AUC at least 0.90; at least 5 points more of the drums predicted than the lock alone, when right as often; and no more wrong predictions.
1. **Simple first.** A weighted sum, then a small network (10–50 thousand weights). The network is used only if it beats the sum on held-out songs.
2. **Songs are split by artist:** about 200 are held out for every choice made along the way.
3. **How much data is enough:** train on 100, 200, 400, 800 and all songs. If the curve is flat, more songs aren't needed.
4. **The 18 reviewed tracks are the final test,** first on their microphone recordings, then on the S3 itself. They are never used for training or choices.
5. **On the chip it only reports at first.** Then one comparison of two builds, today against today + nudge. The better one stays and the other is deleted.
6. **To be adopted:** pattern lock up, with drum F, repeat consistency and frame timing not worse. The exact rule is written down before any number is seen. Dubstep is reported by name.

**Cost on the S3:** about 7 ms a frame is free for a model, and this one runs once a cycle. The nRF52840 doesn't get it.

## 7. Where each part runs

- **Training:** the Spark's existing job API, nothing added to it (blinky_time `ml-training/nudge_train.py`, `scripts/nudge_set.py`).
- **Remaking the inputs:** the C++ harness on the build host, as one-shot jobs.
- **Audio logic:** C++ only. The trainer reads the C++ output and never recomputes a measurement.

## 8. Decided, and open

- **Approved (owner, 2026-12-29):** this design, and a chip test of a stricter vote (`COUPLED_RHYTHM_PLAN_2026_12.md` §5.3p).
- **Order:** the data tool is built now. The training inputs are made once the running chip comparison (§5.3n) has picked its winner, since that changes what the lock estimates.
- **Settled (2026-12-30):** the songs aren't recorded through the test box's microphones; the measured path (above) stands in. The ESP32-S3's passed its rule (`tests/tracker/mic_path.cpp`): hits 0.882 against the real recordings, pattern lock within 0.017. With the box playing mono (2026-12-31) both chips' pass: hits 0.921 and 0.922, lock -0.009 and -0.010, dubstep 0.92.
- **Split (2026-12-30):** 1,480 labelled songs: 1,177 train, 100 validate (when to stop, the threshold), 203 held out, whole artists each.

## Sources

Self-training repeats its own mistakes without trusted anchors (Arazo et al. 2019, `ADAPTIVE_DETECTION_RESEARCH_2026_11.md` §4), hence the left-out doubtful moments and the human checks. Agreement between estimators predicts failure better than it predicts success (Holzapfel et al. 2012, `COUPLED_RHYTHM_LITERATURE_2026_12.md` §3), hence disagreement removes a moment and agreement alone proves nothing. A second stage that judges each detected onset: `ONSET_VERIFIER_DESIGN_2026_12.md` §2.
