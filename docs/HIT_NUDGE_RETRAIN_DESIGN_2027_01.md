# The hit nudge model, retrained: the design (2027-01-02)

**Status: waiting for the owner's approval. Nothing is trained.** It builds on `HIT_NUDGE_DESIGN_2026_12.md` (the first model, its results and its rules), which stays true where this document doesn't change it.

**In short**
- Retrain the ESP32-S3's small model on today's firmware, and let it remember the song: what came next the last time the music looked like this, and how the energy has been moving.
- Add a second, separate small output: a breakdown, a drop or a fill is coming. It is for the LEDs, and only reports.
- Nothing waits for the owner's markers in the drum reviewer. They check the result as they arrive, and are never trained on.

## 1. Why retrain, and why these inputs

**The model on the chip is out of date.** Five of its six trust signals are gone (the grid, pumping, S1, S2 and S5 removals), and the lock it corrects has changed since its training (the carried pattern and the fill-ins, #687). Its reports mean nothing now.

**Correcting the lock's predictions is the lever.** If each were perfect, the lock score (about 0.5) would gain:

| Perfect... | Gain | Measured for real |
|---|---|---|
| correction of the lock's predictions | +0.13 | +0.035 on the chip |
| judgement of each heard hit | +0.036 | not built |
| knowledge of when the pattern changes, used to forget the old one | 0.00 | not built |

The first two are from 2026-12-29's simulation, on older firmware. The third is new (2027-01-02, host, both chips' sound, 124 automatic change marks): dropping the bars before each change gains -0.000 and +0.001. The lock is worse after a change (F 0.65 in the first 2 bars, 0.81 from bar 8), but what it lacks is the new pattern, not the news that the old one ended.

**More songs won't help; more to go on might.** The first model's score was flat in the number of songs (AUC 0.897 with 800, 0.898 with 1,176), and it sees only the last 8 bars.

**Recalling an earlier part of the song does help.** Measured on the labels alone, predicting each bar's kicks and snares from the bars before it (mean F a song):

| Predict the next bar as | 1,444 songs, all bars | first 4 bars after a change | 18 reviewed songs, all bars |
|---|---|---|---|
| the last bar | 0.774 | 0.722 | 0.821 |
| what 2 of the last 4 bars had | 0.825 | 0.745 | 0.893 |
| what followed the earlier 4 bars most like the last 4 | **0.847** | **0.776** | 0.908 |
| the better of the first and third (not possible live) | 0.884 | 0.826 | 0.942 |

- The recall beats the 4-bar vote by 0.022, and by 0.031 after a change. On the 18 songs the same gap is 0.015, and not clear of chance after a change.
- This is from perfect hits. What the chip hears is noisier, so the real gain will be smaller.
- Two earlier recall ideas failed as *replacements* for the lock: the pattern table (#402) and the signature memory (#541). Here it is one more input, and the model learns when to trust it.

## 2. What it predicts

### 2a. A drum at each place (as now)
At each cycle's start, for each 16th of the coming cycle: how likely is a kick or snare here? How that nudges the lock is unchanged: a weighted average, the model's weight `half / (half + evidence)`.

**One change in training:** places where a hi-hat repeats are left out. The score has excused them since 2026-12-31 (owner), while training still taught the model that they are wrong.

### 2b. An event is coming (new, reported only)
At each bar's start, six chances: a breakdown, a drop or a fill **starts in this bar**, or **within the next 4 bars**.

| Event | The automatic rule, from a song's drum labels | In the 1,444 songs | Is the rule musical? |
|---|---|---|---|
| Breakdown | the kicks stop for 4 bars or more | 2,304 | 40% last a multiple of 4 bars (chance 25%) |
| Drop | the kicks come back after one | 2,165 | 34% are a multiple of 8 bars from the last (chance 12%) |
| Fill | one bar unlike the 3 alike before it, and the bar after is like them again | 4,518 | 56% are a multiple of 4 bars from the last (chance 25%) |

- **The phrasing is the check that needs no person:** the rules know nothing of 4 or 8 bars, yet the events fall on them more than chance. It also shows the rules aren't clean.
- **Left out: "the pattern changed".** The automatic rule marks 27 a song and they don't follow the phrasing, so it is mostly label noise.
- **Left out: bridges and build-ups.** No automatic rule names them. They can be added once enough are marked.
- **A network of its own,** about 3,000 weights, fed by the song inputs (section 3, groups B and C). Training or removing it can't change the drum predictions.
- It is not fed to the lock. The measurement above gives no reason to.

## 3. What it reads

Everything is computed on the chip already, or from what is. An unknown input is 0 with a flag beside it.

| Group | Inputs | Number |
|---|---|---|
| **A. Today's, cleaned** | The cycle, the lock's state, S3's `repPred` and now `repN`, 8 bars of hits at the place, the lock's estimate and hits at the 4 places either side. The five dead signals go. | about 200 |
| **B. Recall** | For the last 1 and the last 4 bars, the 3 most similar earlier moments: what came next there at this place and the two beside it, how alike they were, how long ago, whether the 3 agree. | about 20 |
| **C. The song so far** | Over the last 1, 4 and 16 bars: kicks and other hits a bar; low, middle and high level against the song's own average, and whether each is rising or falling. Bars since kicks were last heard. Bars since the last breakdown or drop heard, and that count's place in 4, 8 and 16 bars. | about 40 |

- **The bar memory (new, `BarMemory.h`):** the last 64 bars, each 16 hit scores and 6 levels in 8 bits: about 1.4 KB, ESP32-S3 only. Finding the best match is some 4,000 byte comparisons a bar.
- **When the tempo changes to another family,** the memory's 16ths no longer line up: recall is unknown until it has new bars. The levels stay.
- **No loop:** it reads what was heard and the lock's own estimate, never the model's earlier answers.
- **Levels can be used** because both microphones run at a fixed gain. They are taken relative to the song, so the volume doesn't matter.
- **One copy of the code.** The chip and the training rows use the same C++ header, as now; `nudge_parity.cpp` holds the chip's answers to the trainer's.

## 4. What is compared

Few enough that the best isn't just luck:

| | Inputs | Answers |
|---|---|---|
| 0 | none: today's lock | What is there to gain now that the fill-ins are in? |
| 1 | A | What does retraining alone give? |
| 2 | A + B | Does recall help? |
| 3 | A + B + C | Does the energy help? |

- The same small network as now (two layers of 96) and the plain weighted sum, three training runs each.
- **The simplest wins ties:** a larger set is used only if it beats the next smaller one by 0.005 AUC with its 95% interval above 0, on the validation songs.
- A network with its own memory (recurrent) is not in this round. It is the next step if 2 and 3 help but fall short.

## 5. Data

- **Songs:** the same 1,480, already labelled. No new downloads, no built tracks, none of the 18.
- **A new split.** The 203 held-out songs have judged two models and chosen one setting, so they are no longer unseen. About 200 others, whole artists, which were only trained on before, become the held-out ones; the old ones go into training. `half` and the cut are chosen on the validation songs.
- **The inputs are made again** from the audio through the measured microphone path (mono), by the firmware's C++ at one named commit, after #689 has merged.
- **Doubtful moments stay out:** where the label sources disagree about a drum, or about whether the kicks stopped.

## 6. The rules, written before any training

**Step 1, held-out songs (drums).** All of:
1. AUC at least 0.90, repeating hi-hats excused.
2. At least 5 points more of the drums predicted than today's lock alone, when right as often.
3. Right no more than 0.01 less often than the lock.

**Step 2, the 18 reviewed songs on the host,** once, with the one model chosen. As before: lock score at least +0.030 with its interval above 0; the 9 best-locked songs above -0.010; better than its own additions moved at random.

**Step 3, the ESP32-S3, reported only.** The five chip rules in `nudge_chip.cpp`, unchanged. Dubstep, dnb-liquid and techno-minimal-emotion are reported by name.

It stops at the first failure, and a failed rule isn't moved.

**The event output, held-out songs.** Judged by itself; it can fail without stopping the drums:
1. For each event, better average precision than a phrase clock (the chance from the number of bars since the last event alone), its interval above 0.
2. To be worth an LED effect: at one false alarm every 3 minutes, at least half the drops announced in the 4 bars before. This is a proposal: how many false drops look bad is the owner's call.

**Always reported, deciding nothing:** the drum score in the first 4 bars after a breakdown, drop or fill; the kick-and-snare score without the hi-hat excuse; each style.

## 7. The owner's markers

- **Nothing above waits for them.** Every rule in section 6 uses automatic labels or the finished drum reviews.
- **As songs are marked,** first the automatic event rules are checked against them (right within one bar?), then the event output itself. Until about 10 drops and 10 breakdowns are marked, the numbers are only reported.
- If the automatic rules turn out wrong, they are fixed and the event output is trained again. The drum output isn't touched.
- **They are never trained on,** so the 18 songs stay a test.
- The reviewer has drop and breakdown markers today. A fill marker has to be added, and must not count as a section start in the studies that read sections.

## 8. Cost

- **On the chip:** about 35,000 weights against 29,473, so about 2.3 ms a place (estimated from today's 1.9), one place a frame, against the 7 ms allowed. The event output is under 1 ms a bar. The rule is the measured time, not this estimate.
- **The nRF52840 gets none of it.** Its firmware must not change by a byte.
- **Training:** the Spark's existing job API, nothing added. The inputs are made on the build host.

## 9. The work, in order

1. **Firmware:** `BarMemory.h`, the recall and song inputs, the new rows, unit tests with must-fail mutants. The chip's model isn't touched yet.
2. **Trainer (blinky_time):** the new inputs, the hi-hat mask, the new split, the event network and its phrase clock.
3. **Make the inputs, train once, judge** (section 6, steps 1 and 2).
4. **Only if it passes:** the new weights on the ESP32-S3 in place of the old ones, reported only, and the chip test.
5. **The owner decides** whether it may correct the lock. If it fails, the model on the chip is out of date with nothing to replace it, and keeping it is the owner's decision too.

## 10. What could go wrong

- **The fill-ins may already have taken part of the gain.** They add predictions too, and came after the +0.035. Comparison 0 shows it before anything goes on the chip.
- **The 18 songs are well used.** They have shaped many choices, and their interval is about as wide as the gain looked for. That is why the held-out songs decide first.
- **The labels are automatic:** kick F 0.94, snare F 0.78 against people. The model can't learn past their mistakes.
- **Recall can be confidently wrong,** when a song returns to a part with a twist. The flags for "how alike" and "do the three agree" are there for this, and rule 3 of step 1 catches it.

## 11. What approval covers

Sections 9.1 to 9.4: building it, **one** training run, and a report-only build on the test box. Not covered, and asked again: a second training run, letting the model correct the lock, any LED use.

## Sources

- The measurements of 2027-01-02: exploratory, decided by no rule, code and output in the session notes. The changes used are `section_seeds`' automatic marks.
- Drops and breakdowns as the kicks' return and removal: Yadati et al., ISMIR 2014, and Yadati 2018 (`COUPLED_RHYTHM_PLAN_2026_12.md` §4.20, which also has the evidence on 8-bar phrasing).
- No published model was found that predicts such changes live; the published boundary detectors read the whole song (the same section).
- Fills: Tamagnan & Yang, CMMR 2019, name the lack of labelled fills as the obstacle. Only the abstract was read.
