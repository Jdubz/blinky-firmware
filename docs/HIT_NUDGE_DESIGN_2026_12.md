# A small model that nudges the hits (ESP32-S3): design for approval (2026-12-29)

**Status: a proposal. Nothing is trained, and nothing will be until the owner approves this.**

**Owner, 2026-12-29:**
- The model is one more input to the coupled rhythm plan. It corrects and nudges the tuned logic, and never replaces it.
- It may see everything the analysis produces, pattern data included, to pick the important moments and reliable hits. Those help pattern tracking and could later tell the LED generators how to react.
- It is trained on our own detector's output compared with offline labels, so it is retrained after each significant change to onset detection or pattern tracking.

## 1. What it could fix

| Gap today | Measured | Can the model help? |
|---|---|---|
| Hits sent that aren't labelled drums | 25–28% of sent hits | Yes. This is its main job |
| Drums that repeat but aren't predicted | 25% of drums (17–19% with beat sharing and fill-ins) | Partly: better-weighted hits give the pattern cleaner evidence |
| Drums never offered as a candidate | about 10% | No. It only scores what was heard |

An unfinished host pilot on the 18 tracks (held out by track, the chips' own microphone recordings) gives the size of the prize. Mean drum F, nRF / S3: today's hit score 0.69 / 0.71, a score that also reads hit history 0.77 / 0.78, a perfect judge 0.90 / 0.92. Two warnings from it: a plain weighted sum did as well as a small network, and dubstep got worse (0.70 to about 0.50). It says nothing yet about pattern lock.

## 2. What it does

At each candidate hit it reads the recent past and gives two numbers:
1. **Drum:** is this a real kick or snare?
2. **Repeats:** will a hit come at this place again in the next repeats?

- **The nudge is small and capped.** It shifts the hit score (`pHit`) up or down by at most a fixed amount. The picker, the early vote, the vote memory and the pattern lock stay as they are and read the shifted score.
- **"Not sure" means no shift.** That is an ordinary output of the one code path, not a fallback. A missing or mismatched model is a build failure.
- **A third output, "this is a fill: hold the pattern", comes later.** Its answers must come from each song's own repeating pattern, and the tool that finds that pattern hasn't passed its check on the 18 tracks (blinky-corpus#74).
- **LEDs:** the two numbers per hit are in a form the generators could use. No LED work is part of this.

## 3. What it reads

All of it is computed on the chip already:
- **The hit:** its 50 sound measurements and `pHit`.
- **History:** for the last 32 or so candidates, the time since each, its strength, low/high balance and `pHit`.
- **Pattern evidence:** the cycle length and how often it switches, how full the hit's own place in the cycle was over the last repeats, and the trust signals.

**One danger is a loop:** if the model reads the lock's own predictions, its nudges confirm those predictions, which then feed the model. So it reads what was *heard* at that place in earlier repeats, never what was predicted. Adding predictions would be a separate test.

## 4. Training data: a fixed half and a remade half

| | Fixed: made once, kept | Remade: for each firmware version |
|---|---|---|
| What | Audio, drum stems, corrected labels, people's checks, microphone recordings | Every candidate with its measurements, history and pattern evidence |
| Made by | The Spark, and people in the drum reviewer | The firmware's own C++, run on the audio |
| Tagged with | Song hash, labelling method id | Firmware commit |

- **Songs:** 1,500, six styles. None of the 18 test tracks. Duplicates are removed by audio fingerprint before any training.
- **Labels:** the automatic drum labels with every correction learned from the 18 reviews. Held out by track, snare F is 0.78 (was 0.71) and kick F 0.94 (was 0.92). They are good, not perfect, so:
  - a moment where the label sources disagree is left out of training, not counted as "no hit";
  - inside a section a person checked, the person's labels are used;
  - the 24 songs in the reviewer measure how good the labels really are on new music.
- **"Repeats" answers** come from the song's own labels: does the same drum come back at this place in the following repeats? A song with no clear cycle gives no "repeats" answers.
- **The microphone gap:** the chips hear a speaker in a room, and results on clean audio have reversed on the chips before. Record about 100 of the songs once through the test box's microphones (about one night). The recordings are raw audio, so every later firmware version can be run on them. They stay private.

## 5. When to retrain

After a change to onset detection or pattern tracking:
1. Remake the second half of the data with the new code.
2. Score the *current* model on it.
3. If its gain has dropped by more than the noise between training runs, retrain. If not, keep it.

The model file names the firmware commit and input list it was trained for. Changing the input list without a new model fails the build. Training data from two firmware versions is never mixed.

## 6. How it is judged

1. **Simple first.** A weighted sum, then a small network (10–50 thousand weights). The network is used only if it beats the sum on held-out songs.
2. **Songs are split by artist:** about 200 are held out for every choice made along the way.
3. **How much data is enough:** train on 100, 200, 400, 800 and all songs. If the curve is flat, more songs aren't needed.
4. **The 18 reviewed tracks are the final test,** first on their microphone recordings, then on the S3 itself. They are never used for training or choices.
5. **On the chip it only reports at first.** Then one comparison of two builds, today against today + nudge. The better one stays and the other is deleted.
6. **To be adopted:** pattern lock up, with drum F, repeat consistency and frame timing not worse. The exact rule is written down before any number is seen. Dubstep is reported by name.

**Cost on the S3:** about 7 ms a frame is free for a model, and this one runs only at a candidate hit. The nRF52840 doesn't get it.

## 7. Where each part runs

- **Training:** the Spark's existing job API, nothing added to it.
- **Remaking the inputs:** the C++ harness on the build host, as one-shot jobs.
- **Audio logic:** C++ only. The trainer reads the C++ output and never recomputes a measurement.

## 8. Decisions for the owner

1. **Approve the design** (sections 2–6), so the input files can be built and the first training run started?
2. **Record about 100 songs through the test box's microphones?** Recommended, because the chips' microphones have reversed clean-audio results before. It takes the box for about a night.
3. **Order:** start after the current chip comparison (section 5.3n of the plan) picks its winner. Recommended, since that verdict changes the pattern evidence and would force a retrain straight away.

## Sources

Self-training repeats its own mistakes without trusted anchors (Arazo et al. 2019, `ADAPTIVE_DETECTION_RESEARCH_2026_11.md` §4), hence the left-out doubtful moments and the human checks. Agreement between estimators predicts failure better than it predicts success (Holzapfel et al. 2012, `COUPLED_RHYTHM_LITERATURE_2026_12.md` §3), hence disagreement removes a moment and agreement alone proves nothing. A second stage that judges each detected onset: `ONSET_VERIFIER_DESIGN_2026_12.md` §2.
