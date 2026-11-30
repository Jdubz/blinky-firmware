# Adapting the flux detector to each track: research against the ADTOF correction evidence

Research, 2026-11-30. Not a plan, and nothing here replaces SuperFlux and the Böck picker: they are what the device runs because a tie goes to flux (blinky_time `docs/ML_IMPROVEMENT_PLAN.md`). The question is narrower. The owner's corrections of ADTOF's drum labels on the corpus (blinky-corpus `docs/DRUM_LABEL_FINDINGS.md`) show what tells a real snare from a false one. Can published adaptation techniques bring that knowledge into our detector as *nudges*, without changing the parts that work? Each technique below is judged against that evidence and against our architecture as it is.

## The evidence

From two complete human reviews (edm-trap-electro, reggaeton-fuego-lento), a partial one (dnb-energetic-breakbeat), and an experiment on ADTOF's own activations (`scripts/adtof_post.py` there):

1. **A real snare is defined relative to the track, not by fixed bands.**
   - On the trap track, real snares carry a median 22% of their energy in 1.5–5 kHz and the false ones 5%. Relative to the track's confident snares that is 0.93 against 0.22.
   - On the reggaeton track, the real snares carry 3.6%. A fixed "crack" band would delete every one.
   - The owner: "every track's snare sounds different".
2. **Attack separates real from false in both tracks:** +3.5 dB against +1.9 dB on trap, +7.2 against +0.2 dB on reggaeton. A fixed spectral band doesn't separate them.
3. **The pattern break is the strongest single signal.**
   - A snare in a 16th slot the track's snares use in under 35% of the bars: ADTOF's snare F rose from 0.85 to 0.97 (trap) and from 0.87 to 0.98 (reggaeton).
   - On the suspect map it flags 58 of 60 and 18 of 18 snares the owner removed.
   - It is label-free, and it worked on reggaeton with a grid at double time (184 BPM for ~92). **The tempo octave doesn't matter:** a pattern folded at any stable period is the same repeating structure.
4. **Bounded nudges recover misses that deletion can't.**
   - A per-slot threshold lowered the bar in the track's common slots. It found 13 of the 28 snares ADTOF missed on dnb (it had called them hi-hats).
   - The same threshold let reggaeton's ghost double peaks back in where its upper bound was too permissive. A nudge has to be bounded both ways.
5. **Hats and percussion co-firing with a hat are most false snares on trap:** 58 of 61. The pattern-break signal catches them without any hat model.
6. **Two more complete reviews (2026-11-30) add a failure mode and a warning.**
   - **techno-machine-drum:** ADTOF labels the kick as a snare too. 67 of its 82 false snares sit on a kick, with 94% of their energy below 150 Hz.
     - Those doubles *are* the repeating pattern, so the pattern break can't see them. Applied there, it removes real snares instead (recall 0.98 → 0.86).
     - The track also has two real snare sounds, "a hard clap and a soft snare" (the owner's note): one template per class would miss one of them.
   - **dnb-energetic-breakbeat:** every false snare broke the pattern (the filter sweeps in the owner's note). Its real snares co-fire with hats, so a "confident snare" reference picked from the detector's own hits chose the wrong class, and track-relative crack came out inverted.
   - The corpus doc has the numbers.
7. **More models are not the fix.** ADTOF on a drum stem was worse on snares (precision 0.61 and 0.72) and shared most of the mix run's false snares.

## Our detector, as it is

Paths are under `blinky-things/audio/`.

- **One onset stream.** SuperFlux over the overlapped onset STFT (512-sample Hann, 128 hop, 125 fps; 101 log bands, 24 per octave) is summed **unweighted over bands 0–84 (≤ 5 kHz)** (`SharedSpectralAnalysis.cpp:603-632`).
  - The per-band rectified differences exist inside that loop and are then discarded (`:624-627`).
  - Kick vs snare is never decided. The 7-feature snapshot at each pick is for offline analysis only (`AudioTracker.h:59-69`).
- **Picker:** Böck 2012's online picker with δ = 8 (`AudioTracker.cpp:1353-1470`).
- **`onsetPatternBias`** raises δ by up to 30% off-pattern (`:1386-1394`). Its pattern is a fold of **bass flux only** (`:1081-1230`), so it favours kick positions and mildly penalises snares, the opposite of what evidence 3 asks for.
- **The NN** (v33, `FrameOnsetNN.h`) is shelved on the nRF52840 for accuracy, not compute: drum F 0.672 against flux's 0.657 is a tie.
  - It has one onset output channel. The code supports up to 4.
  - Its 8 KB arena is still compiled into device builds, unused (`FrameOnsetNN.h:500-503`).
- **Budget:**
  - nRF52840: the tracker takes ~6–8 ms of a 16 ms frame. Heap is the scarce resource (~25 KB free at 64 LEDs).
  - ESP32-S3: the listener core has ~8 ms of headroom per frame.

## What the literature offers, and how it could nudge our design

### 1. Per-track band weights for the flux sum (adaptive whitening, track-relative)
- **Literature:**
  - Stowell & Plumbley (ICMC 2007) normalise each band by a slowly decaying per-band peak, so each band is judged against the playing track (gains of over 10 F-points for some detection functions; abstract).
  - Böck, Krebs & Schedl (ISMIR 2012) find log compression and more bands raise online flux F from 74.5 to 80.3, mostly through precision. They note that whole-signal normalisation can't be done online, only local averages.
- **Against the evidence:** evidence 1 says a snare is defined by *its track's* spectrum. Our sum treats bands 0–84 equally on every track. Evidence 6 says where those weights come from matters: seeded from the detector's own hits, they learned the wrong class on dnb. They need an anchor or a teacher (technique 4).
- **The nudge:** keep SuperFlux and the picker exactly as they are, but let the sum's per-band weights drift slowly toward where *this track's* confident drum hits put their flux, and away from where hat-like onsets do.
  - **It needn't be real time.** An update per bar or per phrase, from accumulated per-band differences at picks, is enough. The weights then "point" the existing detector at the track's kick and snare bands.
  - **Anchoring:** the uniform weights are the anchor, as in every successful adaptation below. The weights are blended back toward uniform and bounded, so a bad update can't mute a band.
- **Cost:** keep the 101 per-band differences of the pick frame instead of discarding them (~0.4 KB) and one weight vector (~0.4 KB). A few hundred operations per bar. It also covers evidence 1's dull reggaeton snare, which a fixed band can't.

### 2. A pattern prior per drum class, in place of the bass-only fold
- **Literature:** Gillet & Richard (ISMIR 2007) model each drum event conditioned on the events one beat and one bar earlier ("periodic N-grams"); Paulus & Klapuri (EURASIP 2009) combine detection and pattern modelling.
  - Gillet: snare F 59.6, up to 67.0 with the true pattern, and only ~60–61 learned from the system's own output. The gain "depends on the reliability of the acoustic scores".
  - On acoustic kits; EDM's rigid patterns are the favourable case (unverified).
- **Against the evidence:** evidence 3 is exactly this prior, measured: the pattern break is the strongest snare signal we have.
  - Evidence 6 bounds it: a per-class fold has to be built from hits that really are that class.
  - Kicks double-counted as snares (techno-machine-drum) would build a "snare" fold on the kick slots and defend the doubles.
  - So the snare fold should exclude onsets that coincide with a kick, or come from the teacher's classes.
- **The nudge:** the same `onsetPatternBias` slot, with one fold *per class* (kick from bass flux as now, snare from the snare-like onsets of technique 1 or 4) instead of one bass fold.
  - That turns the current mild penalty on snares into support for the track's snare slots. The δ multiplier already exists, so it replaces a mechanism rather than adding a knob.
  - It works at whatever period the tracker holds, a beat or a bar. Per-class folds keep kick and snare apart even when the period is one beat.

### 3. A bounded, pattern-aware δ (the per-slot threshold)
- **Literature:** none for exactly this. It is our experiment (evidence 4), in the spirit of Gillet's acoustic score × pattern model.
- **The nudge:** δ per class and slot, lowered in the track's strong slots, raised in rare ones, bounded on both sides and blended toward the global δ.
  - Evidence 4 says both bounds matter: the lower one recovers misses, the upper one keeps ghosts out.
  - It is technique 2's prior applied as a threshold, not a separate mechanism.

### 4. The NN as a sparse teacher, not the detector
- **Literature:**
  - Wu & Lerch (ISMIR 2017, https://archives.ismir.net/ismir2017/paper/000148.pdf) train a student on a teacher's pseudo-labels.
  - Arazo et al. (https://arxiv.org/abs/1908.02983) show pseudo-labelling fits its own mistakes unless a share of trusted labels anchors every update.
  - Yoshii, Goto & Okuno (ISMIR 2004 / TASLP 2007, https://archives.ismir.net/ismir2004/paper/000172.pdf) adapt seed drum templates to each song.
  - Wu & Lerch's partially fixed NMF (ISMIR 2015) blends template updates back toward fixed templates: snare F from 0.585 to 0.617, through precision.
- **Against the evidence:** our NN tied flux as a *detector*. Evidence 1 and 5 say what's missing is *what kind* of hit, per track, and the NN's input (mel bands, 144 ms receptive field) sees exactly that.
  - Evidence 6 is the strongest case for it. Every self-seeded heuristic failed on some track: the crack reference on dnb, the pattern on techno-machine-drum.
  - A teacher trained on the corrected labels is the anchor those heuristics lacked.
  - Two snare sounds in one track argue for more than one template per class (Battenberg 2012; Wu & Lerch 2015 found one snare template limiting).
- **The nudge:**
  - A small kick/snare/other output on the NN (the code already supports 4 channels) is run only at flux's picks, or a sample of them, off the LED path. Its labels set technique 1's band weights and technique 2's per-class folds.
  - Flux stays the detector and keeps its latency. The NN only tells it, per track, which bands and slots are the snare's.
  - **Cost:** inference at a few picks per second, not every frame. On the nRF52840, at ~12 ms per v33-sized inference and ~4 picks/s, that is ~5% CPU, unmeasured; a streaming export is estimated at ~0.75 ms. The ESP32-S3's listener core has room either way.
  - **Training labels:** the same corrected labels that produced this evidence: human files where complete, ADTOF corrected by the pattern rule elsewhere.
- **The offline half:** without any on-device NN, the corrected corpus labels can produce the *anchor* weights and templates the device starts each track from. Per the literature, adaptation starts from an anchor.

### 5. Attack, against ghosts
- **Literature:** Böck & Widmer (DAFx 2013, SuperFlux) added the maximum filter across frequency to cut false positives from vibrato (up to 60%; abstract). Bello et al.'s 2005 tutorial covers attack features.
- **Against the evidence:** evidence 2 and the reggaeton ghosts. They are ADTOF activation double peaks with no new attack.
- **Our detector:** SuperFlux measures new flux by construction, and the picker needs a local maximum above the moving mean. Whether flux has ADTOF's ghost failure at all is unmeasured, and may be a non-problem here. If it does, the attack test belongs in the picker's existing conditions, not in a timing window. The lesson of the failed ghost merge: never define a time window in grid units.

## What the evidence and the literature argue against
- **Free-running adaptation.** Dittmar & Gärtner (DAFx 2014, https://dafx14.fau.de/papers/dafx14_christian_dittmar_real_time_transcription_a.pdf) found fully adaptive templates *worse* than fixed ones (crosstalk). Every adaptation that worked was anchored and blended back.
- **Learning from the detector's own output without an anchor.** Gillet's self-learned prior recovered ~1.5 of 7.4 snare F-points. Arazo et al. describe the mechanism.
- **Replacing flux with a per-frame NN.** That is the gate in `ML_IMPROVEMENT_PLAN.md`, and it hasn't been passed.
- **Hard rules without a per-track check.** The pattern-break rule, applied blind, would flag half or all of the snares on 5 of 18 tracks with no single snare pattern. The suspect map gates it (top slot ≥ 60% of bars, ≤ 30% flagged).
- **More separation or ensembles.** Evidence 6.

## Questions the evidence can't answer yet
- **Does SuperFlux make ADTOF's mistakes?** The evidence describes ADTOF's false snares. Our detector's false picks, on the same tracks, haven't been classified: hats without crack, ghosts, pattern breaks.
  - Kick and snare accuracy waits on the owner's label fixes. The lone-hat share and repetition consistency (`repS`) are label-free now.
- **Are the attack and pattern signals as strong on flux picks as on ADTOF's?** The host harness (`tests/tracker/`), through `pickOnset`, can tell.
- **How fast should per-track weights move?** Slow enough not to follow a fill, fast enough to follow a DJ mix's next track. The slot cache's section changes are the natural reset.
