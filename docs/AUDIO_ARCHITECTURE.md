# Audio-Reactive Architecture (AudioTracker)

> **Last checked against the code: 2026-11-23 (SETTINGS_VERSION 100; onset picking 2026-12-11, 101; the pattern 2026-12-31, 102).** The task is **drum-hit detection** (kicks and snares, on the beat or not), not beat or all-onset detection. The only validation corpus is `corpus/edm/` (the blinky-corpus submodule), scored with the drum metrics against the drum labels and with repetition consistency (`repS`, below). When in doubt, `audio/AudioTracker.{h,cpp}`, `audio/OnsetDetector.h` and `audio/SharedSpectralAnalysis.h` win.

## Overview

AudioTracker turns the microphone into one `AudioControl` struct that the generators read. It combines:
- mic input with window/range normalization,
- onset detection (spectral flux on devices; the onset NN is compiled out),
- ACF period detection on three rhythm sources,
- one pattern of the hits to come: the pattern lock's (`audio/PatternLockSignal.h`).

**Period detection:** ACF on three mean-subtracted sources (bass flux, bass mel energy, mic level), beat lags 20-80 frames in steps of 2, every `acfPeriodMs` (100 ms). Peaks are refined by parabolic interpolation. Each beat peak spawns bar candidates at 2×/3×/4×, plus syncopation-derived candidates (#166). Candidates are scored by ACF strength × epoch-fold contrast, divided by sqrt(multiplier), times a log-Gaussian tempo prior around 120 BPM (`tempoPriorWidth` 0.8 octave). **Pattern quality is the objective: a half- or double-time period is fine if it gives a better visual pattern.**

**Phase:** The bass-flux buffer is folded at the chosen period to find the accent, which the phase follows. The phase keeps absolute time on the mic's sample clock (see Frame Clock).

**Pattern:** At each cycle report the pattern lock folds the hits the snare score scored, each weighted by its score, over the last bars (recency-weighted, Winsorized, per-bin reliability) and predicts the next cycle's hits. The tracker keeps that bar (`takePattern()`; bin 0 = the cycle's start, the accent), and `plpPulse` is the pattern read at the current phase. Its confidence is the lock's evidence, 0-1. This is the only pattern: until 2026-12-31 a second one, folded from bass flux every 100 ms, fed `plpPulse` and the picker's bias, with a 4-slot section cache on top.

**Onset detection:** the task is drum hits (kicks and snares). On devices: SuperFlux (Böck & Widmer, DAFx-13) through the online peak picker of Böck, Krebs & Schedl (ISMIR 2012) (`BLINKY_ONSET_NN_ENABLED=0`). The NN path (FrameOnsetNN through the same picker) is kept only in the host NN harness; it is shelved on the nRF52840 (a tie goes to flux; blinky_time [`docs/ML_IMPROVEMENT_PLAN.md`](https://github.com/Jdubz/blinky_time/blob/master/docs/ML_IMPROVEMENT_PLAN.md), 2026-11-03). NN feasibility is now an ESP32-S3 question (`docs/NEXTGEN_ESP32S3_PLAN.md`). See "Onset Detection" below.

**AGC:** Removed (v72). Hardware gain is fixed at the platform value (`Platform::Microphone::DEFAULT_GAIN`: nRF52840 = 32, i.e. GAINL -4 dB; ESP32-S3 = 0, a unity software gain, which puts the S3 at the nRF52840's level for the same sound). Window/range normalization is the only dynamic-range system. There is no noise gate (removed again 2026-10-20).

**How it's measured:** `tests/tracker/` runs the real tracker code on edm/ audio at simulated loop rates. Hit metrics: kick/snare recall (±50 / ±30 ms), on-drum share and drum F against the cleaned drum labels (the CI corpus gate). Consistency: `rep` / `repS`. Rhythm: `lock` (phase consistency at strong onsets), `worst20s`, `bpm`. See `tests/tracker/README.md`.

**Repetition consistency (`repS`), the primary metric for #8.** Music repeats, so a detector that follows the music fires the same hits, at the same strengths, one repeat apart. `tests/tracker/consistency.h` scores that with no labels: it finds the track's repeat lag, keeps only regions whose audio really matches the audio one lag later, and matches detections there one-to-one. `repS` = `1 − Σ|s_a − s_b| / Σ max(s_a, s_b)` (an unmatched detection pairs with 0; 1 = same hits, same strengths). It doesn't replace the drum metrics: a consistency change ships only if `repS` rises without lowering kick recall or on-drum share. Details: `docs/AUDIO-TUNING-GUIDE.md`.

**Evolution:**
- **v1 (2024)**: PLL-based phase tracking (unreliable with noisy transients)
- **v2 (December 2024)**: Single-hypothesis autocorrelation (robust but slow to adapt)
- **v3 (January 2026)**: Multi-hypothesis tracking (complex, phase jitter from competing corrections)
- **v4 (February 2026)**: CBSS beat tracking (deterministic phase, counter-based beats)
- **v5 (March 2026)**: AudioTracker — ACF+Comb+PLL, replaces AudioController CBSS. ~400 lines, ~10 params (vs ~2100 lines, ~56 params). No CBSS, no Bayesian fusion.
- **v6 (March 2026)**: PLP (Predominant Local Pulse) — replaced PLL with Fourier tempogram. Soft blend, cold-start template seeding, beat stability gated learning. PLL proven ineffective (phase consistency ~0.04).
- **v7 (March 2026)**: Pattern slot cache — 4-slot LRU of 16-bin PLP pattern digests for instant section recall. v77 pattern memory replaced. Fisher's g removed.
- **v8 (March 2026)**: Multi-source ACF replaces Fourier tempogram (75ms → ~4ms). Parabolic interpolation on ACF peaks. Bar multipliers (2×/3×/4×) with sqrt penalty. Pattern-quality-driven period selection — octave matches are valid.
- **b208 (2026-10)**: Frame clock — every rhythm step runs once per spectral frame; fractional period; accent-aligned pattern; `onset` and `beatCount` outputs.
- **2026-10**: Mic level replaces the NN as rhythm source 2 (#155); syncopation-derived candidates (#166); NN off on devices, tuned flux onsets; noise gate and silence detection removed ("rhythm needs hits").
- **2026-12-31**: One pattern tracker. The bass-flux pattern fold, its confidence settings and the section slots are gone; the pattern lock's bar is the pattern everywhere.
- **PR #268 (2026-10-21)**: phase advances on the absolute sample clock and is extrapolated to drawing time (#260, #261).

---

## Output: AudioControl Struct

Generators receive a single struct (`audio/AudioControl.h`):

```cpp
struct AudioControl {
    float energy;         // Audio energy level (0-1), never below a 0.12-0.20 "smolder" floor
    float level;          // Mic loudness, auto-ranged 0-1, no gate, no extra smoothing
    float pulse;          // Hit envelope (0-1): onset strength at each onset, 150 ms decay (`pulsedecay`)
    float onset;          // Onset EVENT: strength this update, 0 if none
    float phase;          // Rhythm-cycle phase (0-1, 0 = accent)
    uint16_t beatCount;   // +1 per rhythm cycle, never decrements
    float plpPulse;       // The pattern lock's pattern at the current phase (0-1)
    float rhythmStrength; // Confidence in rhythm (0-1)
    float onsetDensity;   // Smoothed onsets per second (0-10+)
};
```

| Parameter | Description | Use For |
|-----------|-------------|---------|
| `energy` | Blend of mic level, bass mel energy and flux peak-hold | Baseline intensity, brightness |
| `level` | Normalized mic loudness, swings the full range | Continuous "breathing with the music" (height, brightness) |
| `pulse` | Transient envelope (level, decays) | Continuous brightness/size modulation |
| `onset` | One non-zero value per detected drum hit: its strength, 0-1, on the same scale whichever detector ran | Edge-triggered bursts/flashes (`onset > 0`); strength-gated bursts |
| `phase` | Position in rhythm cycle (0=accent); can be corrected slightly backward | Continuous phase-based modulation |
| `beatCount` | Monotonic cycle counter | "A beat happened": `beatCount != last` (never threshold `phase`) |
| `plpPulse` | The pattern lock's pattern at the current phase; 0 with no pattern | Beat-synced pulsing, breathing animations |
| `rhythmStrength` | Periodicity confidence | Music mode vs organic mode |
| `onsetDensity` | Smoothed transients/second (EMA) | Content classification (dance=2-6, ambient=0-1) |

`rhythmStrength` and `plpPulse` fade to 0 when no onset has fired for 2-4 s (`RHYTHM_HOLD_S` + `RHYTHM_FADE_S`); the next onset restores them at once.

---

## Architecture

```
PDM Microphone
      |
AdaptiveMic (fixed gain + window/range normalization; no AGC, no noise gate)
      |
SharedSpectralAnalysis (FFT-256, 62.5 Hz frames -> soft-knee compressor -> 50 mel bands + spectral flux)
      |
      +--- [ONSET PATH]
      |    Devices: SuperFlux on its own onset STFT (Hann 512, hop 128 = 125 fps, #20;
      |         101-band log filterbank, log10(32768 S + 1), +-1 band max filter,
      |         unweighted half-wave sum over bands <= 5 kHz)
      |    NN builds only: FrameOnsetNN activation
      |         -> shared online picker (max of 30 ms, mean of 100 ms + delta, 30 ms gap)
      |            + pattern bias
      |         |
      |    +--- onset (event), pulse (envelope), onsetDensity
      |    +--- Energy: mic level + bass mel energy + flux peak-hold
      |
      +--- [PERIOD PATH: every acfPeriodMs = 100 ms, after 100 frames of warm-up]
      |    3 sources, 792 frames each (~12.7 s at 62.5 Hz):
      |      1. bass flux ^ odfcontrast (the "OSS" buffer)
      |      2. bass mel energy (mel bands 0-5)
      |      3. mic level, each frame's own samples through the mic's normalizer (#155: never the NN)
      |    ACF from exact incremental lag tables (SlidingAcf.h, updated every frame)
      |    ACF lags 20-80 (step 2) -> top 5 peaks -> x1/x2/x3/x4 + syncopation-derived candidates
      |    Score = ACF x sqrt(fold variance) / sqrt(multiplier) x tempo prior
      |    Fractional period: ACF refined at the K-th repetition (K <= 12)
      |    One decision is spread over the frames of its cycle (snapshot, pass 2 in thirds,
      |    decide), so no loop iteration carries it whole
      |
      +--- [PHASE PATH]
      |    Accent measured on the bass-flux fold (whichever source won)
      |    Phase advanced on the sample clock, pulled toward the measured accent
      |
      +--- [PATTERN PATH: PatternLockSignal, at each cycle]
           Hits scored by SnareScore, folded over the bar: recency weights, Winsorized mean, per-bin reliability
           Its bar is the tracker's pattern (bin 0 = the cycle's start); its evidence the confidence
           plpPulse = pattern at phase (extrapolated to drawing time)
                |
AudioControl { energy, level, pulse, onset, phase, beatCount, plpPulse, rhythmStrength, onsetDensity }
      |
Generators (Fire, Water, PlasmaGlobe ["lightning"], Audio)
```

**Key Design Decisions:**

1. **Hits and rhythm use different signals.** Onset detection fires on every kick and snare, on-beat or not. The rhythm sources are tuned for periodicity. When the NN drove an ACF source it locked straight 4/4 to 2/3 tempo and broke DnB (#155: corpus tempo 0.726 → 0.621), so source 2 is the mic level in every build.

2. **Multi-source ACF period detection.** ACF scans beat lags 20-80 on three mean-subtracted sources. Bar candidates come from multiples of the beat peaks. Breakbeat/DnB patterns put the strongest peaks at 1.5 and 2.5 beats, so each beat peak L also yields beat hypotheses 2L/3 and 2L/5 and bar candidates at 2× and 4× of those (#166, `syncopatedCandidateScale`, default 1.0). Every bar-level candidate (×2/×3/×4 and derived) sits at its own source's ACF peak within 2 frames of its nominal lag, and that ACF is its strength; of two same-source candidates within 10%, the higher ACF stays (2026-12-22, `COUPLED_RHYTHM_PLAN_2026_12.md` §9).

3. **Pattern quality over BPM accuracy.** The system is a visualizer, not a BPM meter. Half/double time is fine if it captures more rhythmic structure.

4. **One pattern.** The pattern lock (`PatternLockSignal::predict`) folds the scored hits over a bar of 1.5-3 s: up to 12 bars, each weighted by recency; with 4+, the highest and lowest value per bin are dropped (Winsorized mean); bins whose bars disagree (high coefficient of variation) are blended toward the fold mean; the result is min-max normalized. Before two bars are heard there is no pattern: `plpPulse` is 0 and nothing is biased. The bass-flux fold (`plpDecayRate`) finds only the accent.

5. **Rhythm needs hits.** There is no silence detector. Room noise fires no flux onsets, so `rhythmStrength` and `plpPulse` fade out 2-4 s after the last onset. Tempo and phase state are kept, so a breakdown can't wipe them (#172).

---

## Frame Clock (b208)

**Every rhythm computation runs exactly once per spectral frame** (16 kHz /
256 samples = 62.5 Hz, `AudioTracker::OSS_FRAME_RATE`). `update()` drains
the samples that were waiting in the mic ring when it was called and calls
`processFrame()` for each completed window: pulse detection, OSS/bass/level
buffers, ACF cadence (counted in frames) and one phase step. In NN builds the
NN runs at most once per `update()`, on the last frame (every frame is still
pushed into its input window). The main loop's rate only decides how many
frames are handled per call.

**The phase keeps absolute time on the sample clock** (`audio/PhaseClock.h`).
- **Overruns (#261):** each phase step covers the samples that actually elapsed, measured by the mic's absolute read index, which counts dropped samples too. Normally that's one frame. When an overrun dropped samples inside a window, the step covers them, so lost audio doesn't put the beat behind real time. Every accent crossed is counted.
- **At output (#260):** `control_.phase` (and `plpPulse`) are extrapolated from the last processed frame to the moment of drawing: `AdaptiveMic::samplesHeardSince()`, which counts samples in the ring plus the PDM block being captured. It's capped at 4 frames, so a stalled audio path waits instead of spinning. It's held just below 1.0, so it never crosses an accent the tracker hasn't counted yet.

Before b208, the phase advanced once per *loop iteration*, only the last
frame of a catch-up burst reached the NN/OSS/pulse detector, the frame rate
constant was 66 instead of 62.5, and the period was an integer. Phase ran at
`loopFps / 62.5` of the tempo, about a third of frames were invisible at
~43 fps, and the NN's input window held unevenly spaced frames.

**Phase model.** The epoch fold is end-aligned: bin `P-1` holds the newest
frame. So at each analysis, `(P-1 - accentBin) / P_frac` is the phase of
"now", which `correctPlpPhase()` pulls toward with gain `plpPhaseGain` (0.3,
not serial-tunable). A period jump of more than 10% snaps instead. Between
analyses, `advancePlpPhase()` adds `elapsedFrames / P_frac` per frame.

**Accent source.** The accent is always measured on the OSS buffer (half-wave rectified bass flux), folded at the chosen period, whichever source won the period vote. Smooth sources (bass energy, mic level) put the fold maximum at the newest frames whenever loudness trends, so the accent tracked "now" and phase stalled near 1.0.

**Fractional period.** The period is refined by unbiased ACF at the K-th
repetition of the beat lag (K up to 12), then divided by K. This removes the
frame-quantization bias a single-period parabola has (~0.15 frame short).

**Pattern storage.** `plpPattern_` holds the pattern lock's bar from the cycle's
start (bin 0 = accent). The bar is `patternCycles_` cycles, so the phase indexes
its first cycle (`patternValueAt()`); it is taken anew at every cycle.

Verify with `tests/tracker/` (host harness, real `AudioTracker` code on
corpus audio at simulated loop rates).

## Rhythm Tracking Algorithm

### Multi-Source ACF, accent and pattern (current)

**Every spectral frame (62.5 Hz), in `processFrame()`:**
1. **Onset detection**: the detector's ODF, then `pickOnset()` (SuperFlux on devices; the NN in NN builds). See "Pulse Detection".
2. **OSS sample**: bass flux raised to `odfContrast` (default 1.25), clamped to 0-1, into the 792-frame OSS buffer.
3. **Bass energy sample**: mean of mel bands 0-5, into the bass buffer.
4. **Level sample**: `mic_.getLevel()`, into source buffer 2.
5. **Phase advance**: `elapsedFrames / P_frac` (see Frame Clock).

6. **Incremental ACF**: each source's sample enters an exact running table of lag products over the 792-frame window (`SlidingAcf.h`, lags 0-404): it adds its products with the samples before it, and the sample leaving the window takes its products out. 16-bit integers in 48-bit sums, so the table equals a from-scratch sum bit for bit, forever (no drift). The mean-subtracted ACF at any lag follows exactly from the raw sum and two range sums. This is the online sliding-window ACF of madmom (`madmom/features/tempo.py`) and BTrack (Stark, Davies & Plumbley, DAFx 2009).

**Every `acfPeriodMs` (100 ms), once the OSS buffer holds 100 frames:** a decision is spread over the frames of that cycle (`runAcfJob`; frame offset k from the snapshot, at P = 6 frames per cycle):
7. **k = 0, snapshot**: linearize + mean-subtract all three sources (the snapshot every later step reads), then the **ACF** from the tables: lags 20-80 in steps of 2 on each source; local maxima above 0.05, parabolic refinement; top 5 peaks kept (10% minimum separation); then **candidates**: each peak × 1/2/3/4, plus syncopation-derived bar candidates, each bar-level one at its own ACF peak (±2 frames); periods up to 264 frames with 2+ epochs in the buffer. The tables are held at this window until step 9.
8. **k = 1-3, scoring**: a third of the candidates per frame, ACF strength × sqrt(epoch-fold variance) / sqrt(multiplier) × tempo prior, running best in candidate order.
9. **k = 4, decide**: **fractional period** (from the held tables) and **accent position** (on the bass-flux fold), then phase correction toward the target moved on by the frames since the snapshot. **BPM**: `OSS_FRAMES_PER_MIN / P_frac`, clamped to `bpmMin`..`bpmMax`, EMA with `tempoSmoothing`. The tables catch up (3 samples per frame, all before the next snapshot).

Every step reads the snapshot, so each decision is the one the old inline code made at the snapshot frame (`tests/tracker/acf_gate.cpp`: all 23,581 decisions on edm/ identical); it is applied 4 frames (64 ms) later. Shorter cycles compress the slots (P = 1 runs everything in one frame); a cycle shortened at runtime finishes the running decision first.

**At every cycle** (a cycle is the locked period, a beat or a bar), in `signalsCycle()`: the pattern lock checks the cycle that ended, folds its bar and predicts the next cycle; `takePattern()` keeps the bar.

### Evolution: Why ACF and a fold, and Why PLL Failed

| Version | Approach | Strengths | Weaknesses |
|---------|----------|-----------|------------|
| **v1 (PLL)** | Event-driven phase locking | Low latency | Jitter from unreliable transients |
| **v2 (Single Autocorr)** | Pattern-based single tempo | Robust to noise | Slow adaptation, tempo ambiguity |
| **v3 (Multi-Hypo)** | Multiple concurrent tempos | Handles ambiguity | Competing corrections cause phase jitter |
| **v4 (CBSS)** | Cumulative beat strength | Deterministic phase, no jitter | Complex (~2100 lines, ~56 params). Removed in v75. |
| **v5 (ACF+Comb+PLL)** | ACF tempo + comb validation + PLL phase | Simple (~400 lines, ~10 params), smooth phase | **PLL phase consistency ~0.04 (random)** — onset-gated corrections insufficient |
| **v8+ (ACF + fold, current)** | Multi-source ACF + PLP epoch-fold | ACF selects period, epoch-fold extracts pattern, 3 sources | Bar-length periods phase-lock worse than beat-length ones |

---

## Generator Usage

Generators implement `generate(PixelMatrix& matrix, const AudioControl& audio)` (`generators/Generator.h`). Typical patterns:

### Basic Usage

```cpp
void MyGenerator::generate(PixelMatrix& matrix, const AudioControl& audio) {
    const float dt = frameClock_.tick(millis());   // real seconds, never clamped
    if (audio.onset > 0.0f) {
        burst(audio.onset);                        // one burst per drum hit
    }
    if (audio.rhythmStrength > 0.3f) {
        setBrightness(audio.plpPulse);             // beat-synced breathing
    } else {
        updateOrganic(dt);                         // no rhythm detected
    }
}
```

### Phase Patterns

```cpp
// The pattern's pulse (where the repeating hits are)
float breathe = audio.phaseToPulse();  // == audio.plpPulse

// Raw phase (0.0 -> 1.0 over one rhythm cycle)
float sawPhase = audio.phase;

// Beat-synced event: use the monotonic counter, not phase thresholds
if (audio.beatCount != lastBeatCount_) { lastBeatCount_ = audio.beatCount; /* beat */ }

// One event per drum hit
if (audio.onset > 0.0f) { /* burst with strength audio.onset */ }
```

### Hybrid Mode

```cpp
// Blend between organic and beat-synced based on confidence
float organic = randomPulse();
float synced = audio.phaseToPulse();
float blend = audio.rhythmStrength;
float output = organic * (1.0f - blend) + synced * blend;
```

---

## Tuning Parameters

Every tunable (serial name, default, range, saved or runtime) is listed in one place: `docs/AUDIO-TUNING-GUIDE.md`, "All Tunable Parameters". Defaults are the factory values in `config/ConfigStorage.cpp`.

---

## Onset Detection: spectral flux on devices; FrameOnsetNN off

**The NN is off on devices** (`BLINKY_ONSET_NN_ENABLED=0`, `AudioTracker.h`). Onset pulses come from SuperFlux. The first comparison, on all onsets (onsets_consensus, ±50 ms, host harness CPU cost model calibrated to porkpie_hat, `tests/tracker/README.md`), is kept for the frame-rate cost:

| Detector (onsets_consensus, ±50 ms, cost model) | F1 | Precision | Recall | LED fps |
|---|---|---|---|---|
| Spectral flux (pre-#280 picker) | 0.546 | 0.457 | 0.679 | 178 |
| v33 NN (50 mel, 19.6 KB, **12 ms/inference** on device) | 0.480 | 0.394 | 0.613 | 48 |

Those are all-onset numbers; detectors are now scored on drums (kick + snare labels aligned per track, ±50 ms, host harness at 60 fps, no cost model; #280). **The corpus plays at the device's level:** porkpie_hat's mic peaks at about 0.003 FS with music, about −50 dB re the mastered files, re-quantized to int16. Drum F at −60 / −50 / −40 dB; the other columns at −50 dB:

| Detector | Picker | drum F (−60 / −50 / −40 dB) | on-drum | kick R | snare R* | det/s | noise det/s |
|---|---|---|---|---|---|---|---|
| Spectral flux (weighted, adaptive baseline) | 96 ms window + cooldown + gates | 0.243 / 0.543 / 0.603 | 57% | 63% | 20% | 3.1 | 3–6 |
| SuperFlux, all 78 bands | online (Böck 2012), δ 10, λ 32768 | 0.647 / 0.651 / 0.648 | 55% | 79% | 81% | 4.8 | 0 |
| SuperFlux ≤ 5 kHz, 62.5 fps frames (before #20) | online (Böck 2012), δ 7, λ 32768 | 0.648 / 0.657 / 0.657 | 56% | 79% | 76% | 4.7 | 0 |
| **SuperFlux ≤ 5 kHz, onset STFT 512/128 (devices, #20)** | **online at 125 fps, δ 8, λ 32768** | **— / 0.640† / —** | **61%†** | **80%†** | **63%†** | **4.4†** | **—** |
| v33 NN, floor 0.20 | 96 ms window + cooldown + gates | 0.594 / 0.595 / 0.588 | 50% | 75% | 72% | 5.0 | ~5 |
| v33 NN, floor 0.55 | online (Böck 2012) | 0.677 / 0.672 / 0.672 | 52% | 95% | 95% | 6.1 | 1–2 |

†Mean over 35 / 60 / 90 fps (`tracker-ab.yml`), not the 60 fps of the other rows; master in the same setup (62.5 fps frames, δ 7): drum F 0.638, kick R 79 %, snare R 73 %, on-drum 58 %. −60 / −40 dB and noise not yet run for it. \*Snare labels are provisional (#284). Noise: steady white or pink noise from −70 to −30 dBFS. Kick timing moves from +4 ms to −4 ms, because the online picker reports the peak frame itself. The harness SuperFlux matches the Python replica of the audit to within 1.3e-4.

The NN is shelved on the nRF52840: on accuracy it ties flux, and a tie goes to flux (blinky_time [`docs/ML_IMPROVEMENT_PLAN.md`](https://github.com/Jdubz/blinky_time/blob/master/docs/ML_IMPROVEMENT_PLAN.md), 2026-11-03). The host NN harness (`BLINKY_HOST_NN`) keeps the NN path tested in CI. The section below describes the NN for that case.

**Drain-loop livelock (b208-b210, fixed):** `update()` used to keep processing samples that arrived *during* a ~12 ms inference. Every frame looked like the newest, so the NN ran on every frame and starved the renderer: porkpie_hat b210 ran at 12 fps with 62.4 inferences/s. `update()` now drains only what was waiting at entry and runs at most one inference. CI gates on simulated fps with and without the NN.

**No noise gate, no level-based silence detection (2026-10-20).** This MEMS mic is so weak that music sits at the level a fixed gate calls silence: the b200 gate (0.002) equalled the measured average music level of a mic with enclosure holes, and on porkpie_hat it silenced music entirely. It was removed once before (2025-12-26) for the same reason. With the hardware gain fixed at its SNR optimum, the normalizer adapts to whatever is there.

Silence detection went with it. At device-like levels on edm/, an adaptive noise floor falsely reset tempo 487–2159 times in music. Never resetting gave 0 false resets and re-locked on a new song as fast or faster. Instead, **rhythm needs hits**: `rhythmStrength` and `plpPulse` fade out 2–4 s after the last onset, and the next onset restores them instantly. Room noise fires no flux onsets, so the rhythm outputs drop to 0 within 5 s after music stops (they read 0.45–0.77 without this). In music the fade engages 2.1% of the time, mostly in percussion-free breakdowns.

## FrameOnsetNN — off on devices, see above

`FrameOnsetNN` (`audio/FrameOnsetNN.h`) runs a TFLite Micro INT8 model on a sliding window of mel frames. The embedded model (`audio/frame_onset_model_data.h`) is the v33 export: 50 mel bands (30-8000 Hz, `SpectralConstants::NUM_MEL_BANDS`), 20,056 bytes, about 12 ms per inference on porkpie_hat. Its single output is an onset activation. It detects acoustic onsets (kicks, snares, other hits), not metrical beats.

In NN builds it only drives onset detection. It never feeds the rhythm sources (#155). If the model fails to initialize, `BLINKY_ASSERT` reports it (no silent fallback).

### Spectral Flux

Two flux signals, for different jobs:

- **`getSuperFlux()`: onset detection (#280).** SuperFlux (Böck & Widmer, "Maximum filter vibrato suppression for onset detection", DAFx-13):
  0. **Framing (#20):** SuperFlux has its own STFT, separate from the 256-sample frames: a Hann window of 512 samples (32 ms) right-aligned at the newest sample, hop 128 (8 ms, 125 fps, 75 % overlap), two onset frames per spectral frame (`computeOnsetFrame`). With hop = window, a hit was seen by one frame only, weighted 0.08–1.0 by where it landed: 38 % of edm/ kicks and snares fired at some frame phases and not others (frame-phase study, blinky_time PR #347). The published framing overlaps heavily: SuperFlux uses Hann 46 ms at 200 fps; the online detector of Böck, Arzt, Krebs & Schedl (DAFx-12) uses Hann 11.6–46 ms, right-aligned, at 100 fps. And an STFT avoids time aliasing only for hop ≤ N/4 with a Hann window (Smith, *Spectral Audio Signal Processing*, "Choice of Hop Size"). 512 / 128 is that bound, inside the published 23–46 ms and 100–200 fps. After the change, 9.6 % of hits are phase-sensitive. The onset path uses magnitudes without the compressor and without noise subtraction (which is off by default). After an overrun, the onset frames whose windows span the gap give 0 (`markDiscontinuity`).
  1. The magnitudes go through a triangular log-frequency filterbank: 24 bands per octave from 62.5 Hz to 8 kHz, not area-normalised. Edges that round to the same onset-STFT bin (31.25 Hz) are merged, so there are 101 bands, and bins 2–41 are one band each (`SUPERFLUX_EDGES`, generated, with `static_assert`s on its size and voting range).
  2. Each band is log-compressed: `log10(λ·S + 1)`, with λ = `superFluxLambda` = 32768 (the paper's log(1 + X) on int16-scale magnitudes).
  3. Each band is differenced against the previous onset frame, max-filtered over ±1 band, half-wave rectified, and summed with no weights over the bands centred ≤ 5 kHz (85 of 101). The bands above mostly add hats: at device level, lone hats triggered 75% with all bands and 60% with ≤ 5 kHz at the same δ, with kick and snare recall unchanged. At δ 7 it's 45%.
  - **Why unweighted:** in a full mix a kick rises only about 2–3 dB below 190 Hz but 6–7 dB from 190 Hz to over 4 kHz. A drum hit rises across many bands, a bass note in a few. The old band weights gave each bass bin about 26× a high bin's weight, which amplified bass lines and buried the broadband attack.
  - **Why log:** there is no AGC. Log flux measures relative change, so one picker δ works at any input level. On edm/, drum F was 0.650 / 0.650 / 0.648 / 0.646 at −20 / −10 / 0 / +10 dB, against linear flux's 0.158 / 0.554 / 0.675 / 0.632.
  - **Deviations from the paper:** a 32 ms window at 125 fps, not 46 ms at 200 fps (512 is the power of two inside the published window range at 16 kHz; 125 fps is the N/4 bound). The difference is to the previous onset frame: the paper's ratio-0.5 rule gives round((N/2 − N/6) / hop) = 1. λ is on our [−1, 1] sample scale, chosen by that level test (1000 scored the same); the window is not normalised, as in the reference code.
- **`getSpectralFlux()`: energy synthesis only.** Band-weighted half-wave flux of the compressed magnitudes, with the previous frame max-filtered over 3 bins. Each band is normalised by its bin count, then weighted by `bassflux` 0.5 (bins 1–6), `midflux` 0.2 (bins 7–32) and `highflux` 0.3 (bins 33–127). It feeds the flux peak-hold in `energy`, and the `bassRatio` feature in the onset snapshot.

`getBassFlux()` (bass band only) feeds the OSS rhythm buffer.

### Pulse Detection

`AudioTracker::pickOnset()` runs once per spectral frame, for whichever detector is in use (`audio/OnsetDetector.h`):

```
SharedSpectralAnalysis ─► OnsetDetector ─► OnsetEvidence {count, odf[]}  (evidenceRate per frame)
                            FluxOnsetDetector (SuperFlux) | NNOnsetDetector (activation)
                       ─► AudioTracker::pickOnset (shared)
                            online peak picker (Böck, Krebs & Schedl, ISMIR 2012)
                            × rhythm-pattern bias on delta
                            activation (0-1) + feature snapshot for every onset
                       ─► onset strength, pulse envelope, onset density, rhythm timing
```

- **Picker:** the picker steps once per ODF value, at the detector's rate (`OnsetDetector::evidenceRate`: SuperFlux 2 per spectral frame, 125 fps; the NN 1). Step t is an onset if:
  - its ODF is the maximum of the last W1 steps and itself;
  - it reaches mean(ODF over the last W3 steps and itself) + δ;
  - more than W5 steps have passed since the last onset.

  The paper's online values are 30 / 100 / 30 ms. W1 = 2 (`onsetmaxframes`), W3 = 6 (`fluxavgframes`, flux only) and W5 = 2 (`onsetmingap`) are set in 62.5 fps spectral frames and scaled by the rate, so they are 32 / 96 / 32 ms at any rate. These are runtime-tunable and not saved. There's no look-ahead: the onset is reported at the step that peaks.
- **Per-detector δ and average:**
  - Flux: δ follows the ODF's own recent peaks (`audio/OnsetPeakLevel.h`): δ = max(4.5, `fluxpeak` × v), v the largest ODF step so far, decaying with a 4 s time constant; `fluxpeak` 0.215, saved (settings v101). The form is Glover, Lazzarini & Timoney's causal threshold (EURASIP JASP 2011:68, eq. 1–2), with v kept up to date as adaptive whitening keeps its peaks (Stowell & Plumbley, ICMC 2007). It replaced a fixed δ of 8, which read each front end's kick contrast: the nRF52840's kicks sat at it (`docs/COUPLED_RHYTHM_PLAN_2026_12.md` §9, "The picker's margin at the kicks"). The floor of 4.5 is the lowest δ steady noise crosses less than once in 10 minutes, at any level. Flux uses the moving average.
  - NN: `pulseonsetfloor`, default 0.55, saved. Its activation is already a probability, so the NN uses a fixed threshold with no moving average. The old 0.20 fired 10/s without the window and cooldown.
- **What it replaced, and why:**
  - **Deleted** in the same change: the 96 ms local-max window, the tempo-adaptive 40–150 ms cooldown, the adaptive flux baseline (`pulsethreshmult`, `fluxonsetfloor`, `blfastdrop`, `blslowrise`), and the crest, beat-grid, re-arm, bass-ratio and presence gates.
  - **Why:** the cooldown blocked 61–71% of the kicks the old picker missed. The adaptive baseline settled at the noise level, so the old flux fired 3–6/s on steady noise at −60 to −30 dBFS; SuperFlux fires 0. The bass gate cost recall for no drum F. Presence never blocked an onset.
- **Rhythm-pattern bias** (`onsetpatternbias` 0.3, runtime, 0 = off): while the pattern's confidence is above 0.3, δ is raised by up to 30% where the pattern predicts no hit. It is on by default and wanted: triggers prefer the music's pattern. The work on it is tuning and improving it where the pattern tracker is wrong or too strict (#8). It is neutral on edm/ drum F and on repetition consistency (`repS` 0.662 on and off, 2026-11-03).
- **Activation** (onset strength and pulse-envelope input, 0–1):
  - NN: the activation itself.
  - Flux: `1 − 0.7·r^−0.9` with `r = (odf − mean) / δ`, which is 0.30 at the threshold. Below the threshold it is linear to 0.
- **Expensive detectors:** the NN runs at most once per `update()`. Frames it skips return `fresh = false`, and the picker doesn't step on them.
- **Selection:** the NN when built in (`BLINKY_ONSET_NN_ENABLED`) and ready, otherwise flux. Devices use flux. `show nn` names the detector in use.
- `onset` = strongest pulse fired in this `update()`, else 0.
- `pulse` envelope: each picked onset raises it to that onset's strength, then it decays with a 150 ms time constant (`pulsedecay`, runtime-tunable; 100 ms read as a glitch on the hat).
  - It used to max-hold the per-frame activation above 0.4, mapped `(a − 0.4) / 0.6`, with a 240 ms decay. That was a second, threshold-only path beside the picker, and its decay equalled the median gap between drum hits (kick+snare gaps are p25 157 ms, p50 240 ms).
  - Host, device level: only 53% of drum hits made a visible flash, although the picker caught 79%. Driving the pulse from onsets raises that to 77% with a 100 ms decay, and 72% with the 150 ms default.
  - Onset strength barely separates drum from non-drum picks (AUC 0.60). So the pulse can't make drums brighter than other onsets; that needs a drum cue in the detector.
- **An onset's time is when it was heard, not when it was confirmed** (owner, 2026-12-27). The early vote (`verifiervote`) confirms some onsets two frames late. The envelope starts them already decayed by that age, `audio.onsetUs` is the heard time, and each `TRANSIENT` line's `timestampMs` is the heard time with the delay in `heldMs`. Heard means when the audio arrived, on the mic's sample count, not when `update()` got to it (2026-12-28: up to 39 ms later on the nRF52840 behind the tempo job, and by another amount at the next repeat). Anything new that stamps an onset must do the same (`AudioTracker::getUpdateOnsetHeardAgeMs`, or `getUpdateOnsetUs`).
- `onsetDensity`: picked onsets per second, EMA 0.7/0.3.
- Gate mask (TRANSIENT stream `gateMask`): bit 1 = pattern bias raised δ. Bits 0, 2 and 3 belonged to the deleted gates and are never set.

### Energy Synthesis

Energy is a blend of three sources, with a 0.12-0.20 deterministic "smolder" floor:
- **Mic level** (`emicweight` 0.30): normalized mic amplitude
- **Bass mel energy** (`emelweight` 0.30): mean of mel bands 0-5
- **Flux peak-hold** (`eodfweight` 0.40): peak spectral flux, released by `odfpkdecay` (0.85) per frame

**Previous approaches (REMOVED):** BandFlux Solo detector (removed v67, ~2600 lines), EnsembleDetector/EnsembleFusion/BassSpectralAnalysis. Mel-spectrogram CNN (v4-v9, 79-98ms, too slow). Beat-proximity pulse/energy boosts (`pulseboost`, `pulsesuppress`, `energyboost`) and the `odfgate` information gate no longer exist.

---

## Don't retry

Each of these was built and measured, and lost or broke something. Don't re-run them without a new reason. (Issue and PR numbers here are blinky_time's.)

**Onset detection / NN**
- Mel-spectrogram Conv2D CNNs (v4–v9): 79–98 ms per inference on the nRF52840. Far over the frame budget.
- Running the NN every other frame: alternating frame latency makes LED animation jerk.
- PCEN input (v18): onset AUC 0.506, i.e. chance. It normalizes away onset contrast.
- Delta features (v15) and band-flux input (v17): zero on-device benefit, extra cost.
- SpecMix / CutMix, SWA, OWBCE proximity loss, global mixup (v12–v14): no gain, or unsound for frame-level labels.
- Beat-tracker labels (`consensus_v*`, beat_this, allin1, ...) and beat-tracker distillation: they teach the model to skip off-beat hits. The task is drum-hit detection (CLAUDE.md).
- The NN as a gate on spectral flux: the NN as the primary signal was better when the NN was on.
- PLP beat-grid AND-gate on onsets (`beatgridmin`, b142): suppressed 65–84% of true onsets. Deleted in #292.
- A refractory cooldown or stacked gates after the picker (tempo-adaptive cooldown, bass-ratio, crest, presence, re-arm): the cooldown blocked 61–71% of the kicks the old picker missed, usually behind an earlier non-drum detection. Deleted in #292; picking is the Böck 2012 online picker only.
- An adaptive flux baseline (`pulsethreshmult`, `fluxonsetfloor`): it settled at the noise floor and fired 3–6/s on steady noise. Any threshold that follows the signal needs a floor measured on noise (`OnsetPeakLevel::DELTA_MIN`).
- A flux threshold relative to its ~100 ms mean alone (a ratio, or aubio's median + α·mean): on the chips' own captures it barely narrows the gap between them (plan §7 item 7a, 2026-12-11).
- A low-band-only (62–187 Hz) kick flux: bass lines share the band, so it does not separate kicks.
- SuperFlux voting bands cut below 5 kHz: ≤ 3 kHz drops snare recall to 75%. Frequency alone can't isolate drums.
- An absolute noise gate, or level-based silence detection: on this weak mic they swallowed quiet music or reset tempo in breakdowns (removed twice; v98).
- "Wider models don't help": only tested below the published parameter range. See blinky_time's [`docs/ML_IMPROVEMENT_PLAN.md`](https://github.com/Jdubz/blinky_time/blob/master/docs/ML_IMPROVEMENT_PLAN.md) before treating this as settled.

**Rhythm tracking**
- PLL phase tracking (phase consistency ~0.04, i.e. random), CBSS (removed v75), Bayesian tempo fusion, comb filter bank, Percival harmonic enhancement, Rayleigh prior (removed v80).
- Forward filter, particle filter, HMM phase tracker, multi-agent, template/sub-beat checks (removed v64).
- The NN activation as an ACF source (#155): locked straight 4/4 to 2/3 tempo and broke DnB.
- Band-specific (mid/high flux) epoch-fold: regressed 8–10 of 18 tracks.
- Duple-support scoring for syncopated tempo (#166): did not help.

**The period decision, judged by the pattern lock** (coupled-rhythm plan §9, 2026-12-14 to 12-22; firmware PRs here). Each traded tracks against each other and none moved the 18-track mean by its rule. (K_gate, K_snare and K_soft were the predictors of the time; K_soft with beat sharing is the only one since 2026-12-30, plan §5.3n.)
- Five period choosers among the tracker's own candidates: S1's lock, S2's vote, the events' own repetition with and without a margin (2026-12-14). A perfect choice is worth about +0.04.
- A comb-filtered beat peak (Davies & Plumbley 2007): fixes trap's period, loses K_gate 0.03–0.04 (the steady period turns off K_gate's K_soft half).
- No tempo prior, a wider prior, sources scaled to unit variance, no √m on derived candidates, all four together; a peak's strength at its exact lag; the 10% merge within a source only; pass 1 without the level sources (2026-12-21).
- Holding the period under K_gate (#523); a veto for no repetition at 2L; the hi-hat tatum filter on the pattern lock (+0.011).
- The nested-period test in place of √m (2026-12-22, PR #537's §9): sound alone, but its verdict flips where two levels are both right, and the decision flaps. Not without an answer for that boundary (plan §10 item 10).

**The lock's predicted hits** (plan §9; `docs/SIGNATURE_MEMORY_DESIGN_2026_12.md`):
- K_sig, K_soft's candidates grouped by their band attacks (leader clustering, 6 dB) and weighted by each group's own chance-corrected record instead of `pHit` (2026-12-22): 0.087 against K_soft's 0.315 on the host, 17 of 18 tracks down, below the unweighted fold (0.199). A per-group record of this kind needs a new reason, not new constants.

---

## The recent hits: one list

Every onset candidate the snare score decides and scores is kept once, in `audio/HitHistory.h`: its frame and its hit score (`pHit`), plus two details on the ESP32-S3 for the hit nudge. `AudioTracker::processFrame` is the only writer. The pattern lock, the vote's memory and the hit nudge read it; none keeps hits of its own. A new reader of past hits reads this list.

- **Length:** nRF52840 160 hits in 1088 frames (17 s, the pattern lock's reach), 660 B; ESP32-S3 320 in 1824 (29 s, the hit nudge's 8 bars), 3860 B.

## Hit nudge (ESP32-S3, reported only)

A small network (`audio/HitNudge.h`, weights in `hit_nudge_model_data.cpp`, 29,473 of them; the big matrices in 16 bits, copied from flash to the external RAM at start-up, where a place takes 1.9 ms against 5.2 ms as floats from flash) gives each 16th place of the pattern lock's coming cycle a chance of a drum, from what was heard there in the 8 bars before and the lock's own state, and says what it would make of the lock's predictions. One place a frame, after the frame's own work. **Nothing reads it**: the lock, the vote and the LEDs are the same with and without it (checked byte for byte in the host harness).

- **Stream:** `"nud"` in the music record, once a cycle, when its places are done: `[cycle, frame, start, width, evidence, places, done, own, say, "chances", "offsets", us]` (`HitNudge.h`, `write()`).
- **`json info`:** `nudgeModel` (the weights' id), `nudgeUs`, `nudgeMaxUs` (a place's time), `nudgeBytes` (its RAM).
- **A new network:** made on rows from the firmware it will run on (`tests/tracker/nudge_data.cpp`), so onset or lock changes that move those rows need a retrained one. Exported by blinky_time's `ml-training/scripts/nudge_set.py export`; `tests/tracker/nudge_parity.cpp` must pass before it ships.
- **The verdict:** `tests/tracker/nudge_chip.cpp` holds the rule for the chips' run.

## ESP32-S3 Platform Notes

ESP32-S3 support was cut in March 2026 and came back in Nov 2026 (#50) for the next-generation fixtures (`docs/NEXTGEN_ESP32S3_PLAN.md`).

### JTAG Pin Conflict (Esp32PdmMic)

On XIAO ESP32-S3 Sense, the PDM microphone is wired to GPIO42 (CLK) and GPIO41 (DATA). These are also JTAG strap pins (MTMS and MTDI). When compiled with `USBMode=hwcdc` (required for serial on ESP32 core 3.3.7+), the `USB_SERIAL_JTAG` peripheral can claim these pins via IO_MUX during boot. The I2S driver's `gpio_set_direction()` silently fails to override the JTAG mux, so `i2s_channel_read()` returns zero bytes -- the mic appears dead while `begin()` returns true.

**Fix:** `Esp32PdmMic::begin()` calls `gpio_reset_pin()` on GPIO42 and GPIO41 before I2S initialization. This disconnects the pins from the JTAG peripheral, resets them to GPIO function, and allows the I2S PDM driver to claim them. A verification read (500ms timeout) confirms data is flowing before returning success.

`gpio_reset_pin()` also enables the pin's internal pull-up, which the I2S setup never turns off. `begin()` turns it off again on DATA (GPIO41): the mic drives DATA for only half of each clock period, and Seeed's example (ESP_I2S) and espp's `xiao-esp32s3-sense` board support leave it without a pull.

### DC offset (Esp32PdmMic, #108)

The ESP32-S3's PDM-to-PCM filter has no high-pass (`SOC_I2S_SUPPORTS_PDM_RX_HP_FILTER` is unset for the S3; the chips that have one enable it by default at 35.5 Hz), so its PCM carries the front end's DC offset. On the box's XIAO ESP32-S3 Sense, `mic raw` read a mean of +1260 counts against about 40 counts RMS of room noise. The then 30 dB software gain turned that DC into about 39,800, past full scale, so 99.96% of samples clipped in silence and the level read 1.0. `poll()` now runs a first-order DC blocker, `y[n] = x[n] - x[n-1] + R*y[n-1]` with `R = 1 - 2*pi*fc/fs` (J. O. Smith, *Introduction to Digital Filters*, "DC blocker"), before the gain. Its corner is 20 Hz rather than Espressif's 35.5 Hz default, because only DC has to go, kick fundamentals start around 40-50 Hz, and the nRF52840 chain has no high-pass at all. The gain itself is now unity (0 dB): at unity the S3 reads within 2 dB of the nRF52840 for the same sound, where 30 dB read 28-32 dB hotter and still clipped loud sound (`hal/PlatformConstants.h`).

### Software Gain

ESP32-S3 has no hardware PDM gain register. `setGain()` applies a software linear multiplier to PCM samples in `poll()`. The firmware uses unity gain (`DEFAULT_GAIN = 0`), which matches the nRF52840's level (hardware gain 32) for the same sound; see `hal/PlatformConstants.h`.

---

## Resource Usage

Every cost `json info` reports (`micUs` through `snMaxUs`, and the stream lines') is wall time in us on the fine cost clock, `ISystemTime::costTicks` (`audio/CostWindow.h`): TIMER4 at 16 MHz on the nRF52840, `esp_timer` on the ESP32-S3; mean and max over the last closed 5 s window. A span counts whatever preempts it (on the nRF52840 the listener runs below the render loop, USB and the SoftDevice). Before 2026-12-25 all but `rs*` and `sn*` were `micros()`, on the nRF52840 the FreeRTOS tick: maxima in steps of 976.6 us, means dithered.

| Component | RAM | CPU Time | Notes |
|-----------|-----|----------|-------|
| Spectral frame (FFT, compressor, mel, flux) | a few KB | ~3.2 ms/frame on porkpie_hat (before #20) | |
| Onset STFT (2 × Hann 512 FFT + SuperFlux per frame, #20) | ~6 KB (ring, FFT buffers, window, weights) | **2.7 ms per 16 ms spectral frame, ~17% CPU** (measured on porkpie_hat, 2026-11-05; twice the 1.4 ms estimate). No dropped frames: the loop held 134–142 fps, longest frame 30 ms | harness cost model `--frame-cost-us=4600` (3.2 ms + the old estimate) |
| Rhythm buffers | ~19 KB | - | 6 float arrays of 792 (OSS, bass, level, their linear copies) |
| Incremental ACF tables | ~15.4 KB (3 × 4.1 KB + 3.2 KB head/tail sums; 26 KB until 2026-12-29, when the samples went from 24 bits to 16) | one update of 3 × 404 lags per frame | `acfStageUs[6]` (update) |
| Scratch buffers | ~3 KB | - | 3 × 264 floats, class members so they stay off the 4 KB loop stack |
| ACF analysis | - | ~3.5 ms per 100 ms, spread over 6 frames: at most ~2 ms in any one (code estimate; was 17-19.5 ms in one frame, measured) | `json info`: `acfUs`/`acfMaxUs` (per decision), `acfSliceUs`/`acfSliceMaxUs` (per frame), `acfStageUs`/`acfStageMaxUs` [linearize, pass1, sync, pass2, refine, accent, update] |
| Debug stream lines | - | not in any tracker timer: `stream nn`'s line is in the listener's step (audio task), `stream on`'s in the loop | `json info`: `streamNnUs`/`streamNnMaxUs`, `streamUs`/`streamMaxUs` (per line written; `core/diag/StreamCost.h`) |
| FrameOnsetNN | 8 KB arena + input window | ~12 ms/inference (NN builds only) | The class and its arena are still in device builds; the model never runs there |

---

## Files

**Core Audio System:**
- `blinky-things/audio/AudioTracker.h` - Main tracker class: tunable params and defaults
- `blinky-things/audio/AudioTracker.cpp` - Implementation (frame clock, ACF, phase, pulse detection, output synthesis)
- `blinky-things/audio/PhaseClock.h` - Sample-clock phase advance and render-time extrapolation
- `blinky-things/audio/AudioControl.h` - Output struct definition (9 fields)
- `blinky-things/audio/SharedSpectralAnalysis.h` - FFT -> compressor -> mel bands, spectral flux
- `blinky-things/audio/FrameOnsetNN.h` - TFLite Micro NN onset activation (NN builds only)
- `blinky-things/audio/frame_onset_model_data.h` - INT8 TFLite model weights

**Input Processing:**
- `blinky-things/inputs/AdaptiveMic.h` - Microphone processing (fixed hardware gain, window/range normalization)
- `blinky-things/inputs/SerialConsole.h` - Command interface
- `blinky-things/inputs/SerialConsole.cpp` - `registerTrackerSettings()`, `handleBeatTrackingCommand()`

**Platform HAL:**
- `blinky-things/hal/hardware/Esp32PdmMic.h` - ESP32-S3 PDM mic with JTAG pin conflict fix
- `blinky-things/hal/hardware/Esp32PdmMic.cpp` - `gpio_reset_pin()` fix, software gain, I2S PDM-RX driver

**Tests:**
- `tests/tracker/` - host harness running the real tracker on edm/ audio (CI gate)

---

## SerialConsole Commands

**Beat Tracker Inspection:**
```bash
show beat           # AudioTracker state (BPM, phase, periodicity, pattern confidence, pulse, onset density)
audio               # Overall audio status + BPM (aliases: music, rhythm)
json beat           # JSON tracker state (alias: json rhythm)
show spectral       # Spectral analysis state (JSON: json spectral)
show nn             # NN diagnostics (says the NN is disabled on device builds)
show visual         # Render frame metrics (brightness, contrast, activity, centroid) as one JSON line
```

**Debug Control:**
```bash
debug               # Show enabled channels
debug rhythm on     # Enable rhythm debug output
debug rhythm off    # Disable rhythm debug output
debug transient on  # Enable transient detection debug
debug all off       # Disable all debug output
```

Channels: `transient`, `rhythm`, `audio`, `generator`, `ensemble`, `all`.

---

## Related Documentation

- `docs/AUDIO-TUNING-GUIDE.md` - Every tunable parameter, test procedures, metrics
- blinky_time [`blinky-test-player/PARAMETER_TUNING_HISTORY.md`](https://github.com/Jdubz/blinky_time/blob/master/blinky-test-player/PARAMETER_TUNING_HISTORY.md) - Calibration history
- `docs/ONSET_DETECTION_LITERATURE_2026_05_02.md` - The papers the design rests on
- `docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md` - Research: adapting the flux detector to each track, against the corpus's ADTOF correction evidence
- `docs/GENERATOR_EFFECT_ARCHITECTURE.md` - Generator design patterns
- `docs/VISUALIZER_GOALS.md` - Design philosophy (visual quality over metrics)
- `tests/tracker/README.md` - Host tracker harness and CPU cost model
