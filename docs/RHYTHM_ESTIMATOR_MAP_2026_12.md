# Rhythm estimator map (2026-12-02)

Every estimator in the audio path, what it reads, what it feeds, what confidence it carries, what feedback and memory it has, and what has been measured about it. Companion to `COUPLED_RHYTHM_RESEARCH_2026_12.md` and the reference that `COUPLED_RHYTHM_PLAN_2026_12.md` builds on.

Read from staging at e2d9528. Paths are under `blinky-things/` unless noted; `AT.cpp`/`AT.h` = `audio/AudioTracker.cpp`/`.h`. **Line numbers drift:** search for the named symbol when they no longer match. Update this map when an estimator, an edge or a confidence changes.

## Changes since e2d9528 (2026-12-03; updated 2026-12-22)

The entries below describe e2d9528. What has changed since:

| Change | Entries | What it does |
|---|---|---|
| **Plan 4g** (#225): the accent fold (B8), the PLP pattern fold and its mic-level fold (B9) step back by the **fractional** period `plpPeriodF_`, reading between samples (`FoldLinear::sample`) | B8, B9 | The integer step shifted the accent by up to ~26 ms, depending on the tempo. Now constant at 6–8 ms. On the reviews T3 0.42 → 0.46, T2 0.198 → 0.220, median accent residual 19 → 8 ms. Behind `plpFoldFractional` (serial `plpfoldfrac`). The tempo candidate scoring fold (B7) still steps by the integer period. |
| **Plan phase 3** (#226): new **B17 RhythmSignals**, reported only | new | See B17 below. |
| **`beatStability_` retired** | B10 | It carried no information about correctness (phase 1: T1 AUROC 0.46, T3 0.42). Its stream key `bs`, its serial line and its harness column are gone. |
| **Pass 1 records each source's best lag** (`srcBestLag_`, `srcBestStr_`) | B6 | S2's per-source votes. Nothing else reads them. |
| **`SharedSpectralAnalysis::getHighFlux()`** | B2 | The 2–8 kHz half-wave flux per bin, already computed for the weighted flux. Now stored for B17's high-band events. |
| **Snare score, stage D** (`audio/SnareScore.h`, `SnareWeights.h`; #309, #312, #315), reported only | B17 | A logistic timbre score on each un-biased onset candidate, track-relative; cut-off 0.05 fitted on the chips' own mics (#499). Its events are the pattern lock signal's snare evidence. |
| **Kick evidence and the kick gate** (`audio/KickEvidence.h`; #311–#316, #338), reported only | B17 | A percussive confirmation of each kick event; S3's memory counts a kick only when its slot confirms it (the gate, on both chips). |
| **Pattern lock signal** (`audio/PatternLockSignal.h`; #443, #470, #501, #507, #520), reported only | B17 | Predicted hits per cycle, eight values of `plvariant`: the rules K, K_freeze, K_hold, K_snare (the snare events alone) and K_soft, K_gate (the default) (K_soft while the period flaps, else K_snare), K_mem (the fold, S3 and the templates combined by their certainty, plan §5.3), and K_q (K_soft while the trust Q is below 0.5, else K_snare, plan §5.3b). One prediction per match window. Nothing reads it. |
| **The pattern-sequence table and the cycle choice removed** (#402) | B17 | Both missed their bars (plan §4.24, §4.18); their stream fields, references, tests and studies went with them. |
| **The picker's δ from the ODF's recent peaks** (`audio/OnsetPeakLevel.h`, #473): a behaviour change | B4 | δ = max(4.5, 0.215·v), v the largest ODF step with a 4 s decay, in place of the fixed 8.0 (Glover, Lazzarini & Timoney 2011; Stowell & Plumbley 2007). nRF52840 kick recall 0.80 → 0.90. |
| **Pass 1's peak detector starts from r(16) and r(18)** (#531): a bug fix | B6 | It started from zeros, so the falling flank of any peak below lag 20 entered the top 5 as a beat peak at 20. |
| **Open: bar candidates at their own ACF peak, family strength, fractional pass-2 folds** (PR #537, not merged) | B6, B7 | See plan §9, "The bar candidates' own evidence". Until it merges B6/B7 describe staging. |
| **Comments fixed** | B2, B9, B10, B7 | `AudioControl.h` no longer claims a cosine fallback or a `max()`. The PLP fold comment and the header now say bass-flux OSS. The tempo prior's 0.60 → 0.67 note sits on `tempoPriorWidth`. `AUDIO_ARCHITECTURE.md` says the slot check runs every 4 cycles. |

Still as described: the period decision is applied blindly (G1), `plpConfidence_` gates the bias, and `plpNNAgreement_` (no information on correctness) still feeds `plpConfidence_`. Removing it is a behaviour change, so it waits for 4a/4d. `plpVarianceSens` is still persisted and unread: removing it means a settings-version bump.

### B17. RhythmSignals (`audio/RhythmSignals.h`, plan phase 3), reported only

1. **Computes**, on its own audio clock `signalFrame_` (frames processed plus frames lost to overruns, as the phase advances):
   - **Events:** un-biased kick events (Böck picker on the bass flux, δ 0.02) and high-band events (the same picker on `getHighFlux`, δ 0.002745, fitted against the human snares; 0.02 until 2026-12-03, when it never fired), counted only within 2 s of an un-biased SuperFlux onset ("music present").
   - **S1:** a reported lock that switches when another period family holds 60% of a 4.5 s window of decisions with evidence and the lock's family is below 20%, at a cycle boundary. Families keep a centroid and fold by ×2 and ×4. Also `lockSupport`, an 8 s exponential average.
   - **S2:** `agree`, the votes (each source's best lag, the kick-event and kick + high-band event periods) in the family of the period in force; and `agreeLock`, the same against the lock.
   - **S3:** section memory over each cycle (cycles start at counted accents, `signalsCycle`). Q8 hit/miss counts per bin of about 32 ms, at most 88 bins, no forgetting, a count ceiling, an exact remap within a family, a reset across families or after 30 s of silence, a partial reset on novelty, and one-bin jitter snapped. Outputs `repPred` and `repN`.
   - **Fold peakiness:** `(max − mean)/max` of the PLP pattern.
2. **Inputs:** bass flux, high-band flux, SuperFlux (B1, B2); each decision's period and per-source lags (B6–B8); the phase wrap (B10); the PLP pattern (B9). Never picked onsets (plan R3).
3. **Outputs:** debug stream `lp`, `lsup`, `agr`, `agl`, `rp`, `rn`, `fpk`, S5's `sy` and `dph` (2026-12-24), the onset verifier's `vp` (2026-12-24), the hi-hat grid's `tt`, `tok` and `agt` (2026-12-24: the tatum, today's period a tatum multiple, S2's agreement with the tatum's vote), the pumping score's `dk` and `pmp` (2026-12-25: the latest scored kick event's pad-band dip in dB, pumping in force) (null until measured, from explicit flags: no NaN, since the core builds with -Ofast) and `s3x`, and harness columns `lock_period` … `peakiness`. **No consumer in the firmware.**
4. **Confidence:** these *are* confidences. Measured on the reviews (plan §9): fold peakiness earns a T3 vote; firmware `repPred` is at the bar (T3 AUROC 0.86, 7/1, 2.14). The S1 lock raises T1 on 8 tracks and lowers it on dubstep and dnb-energetic.
5. **Feedback:** none into the tracker. Internally, S1 re-opens when S3's `repPred` collapses with kick events present, and S3 follows S1's lock.
6. **Memory:** about 1.4 KB. Kick ring 32, merged ring 48, supervisor window 48 decisions, S3 88 bins × 2 × uint16.
7. **Tests:** off vs on leaves every pre-existing output byte-identical (L4); `tests/unit/test_rhythm_signals.cpp` covers uptime, counter wrap, aliasing, the remap ceiling, off-lock cycles and too-long cycles. A cycle too long for 88 bins isn't measured, by design: `rp` is null for it, and the stream's `s3x` counts them. It is not a `[FALLBACK]`, because the hardware test fails on those.

**Headline (e2d9528):** tempo, phase and pattern are open-loop. Picked onsets never reach the tempo, phase or pattern estimators. Nothing measures whether any confidence predicts correctness. The confidence the LEDs see (`rhythmStrength`) is not the one the onset bias uses (`plpConfidence_`).

---

## A. Dependency list (A → B: what flows)

**Front end**
- PDM mic → AdaptiveMic → `level` (0–1): to rhythm source 2, `levelEnv_`, `energy`, `control.level`.
- Raw samples (ring, before compressor and noise subtraction) → SuperFlux ODF, 2 values a frame at 125 fps (`audio/SharedSpectralAnalysis.cpp:377-388, 648-700`).
- FFT magnitudes → noise subtraction (off by default) → compressor → magnitudes, which feed:
  - bass flux (bins 1–6) and band-weighted spectral flux (`SharedSpectralAnalysis.cpp:446-487`);
  - mel bands, then whitening (`:507-508, 858-885`).
- Raw mel/flux/flatness → NN input window. The NN is compiled out on devices.

**Onset path**
- SuperFlux (or the NN) → `pickOnset` → onset strength (`AT.cpp:283-286`).
- `plpConfidence_` + `plpPulseValue_` → `pickOnset` δ multiplier, the pattern bias (`AT.cpp:1425-1432, 1467`).
- Spectral flux → `odfPeakHold_` → `energy` (`AT.cpp:1400-1405, 1684`).
- Picked onsets feed:
  - `lastPulseFrame_` → `rhythmPresence` → `rhythmStrength` and `plpPulse` outputs (`AT.cpp:1479, 1730-1751`);
  - `pulseEnvelope_` → `control.pulse`; `control.onset`/`onsetUs`;
  - `onsetDensity`; the AudioBus onset ring.

**Rhythm path** (independent of picked onsets, `AT.cpp:305-343`)
- Bass flux^1.25 → OSS ring and ACF table 0 (`AT.cpp:309-323`).
- Mean of whitened mel 0–5 → bass ring and ACF table 1 (`AT.cpp:327-332`).
- Mic level → source-2 ring and ACF table 2. It is named `nn*` but holds mic level (`AT.cpp:340-343`).
- 3 ACF tables → pass 1 (beat-lag peaks) → candidates (×1–4, plus syncopation-derived) → pass 2 score (ACF × √fold variance / √multiplier × tempo prior) → best period, source, strength (`AT.cpp:546-876`).
- Best → fractional period (`plpPeriodF_`), accent bin (from the OSS fold only) → phase correction, `bpm_`, `periodicityStrength_` (`AT.cpp:878-1107`).
- Period + snapshot → PLP fold → `plpPattern_`, `plpMeanReliability_`, `plpNNAgreement_` → `plpConfidence_` (`AT.cpp:1119-1324`).
- `plpPeriodF_` → phase advance each frame → `beatCount_`, `plpPulseValue_`, `beatStability_` (`AT.cpp:1349-1373`).
- `plpPattern_` + `plpConfidence_` + `beatCount_` → slot cache. On recall the cache writes back into `plpPattern_` and `plpConfidence_` (`AT.cpp:258-263, 1574-1589`).
- `bpm_` jump → `resetSlots` (`AT.cpp:1097-1100`).

**Outputs**
- `periodicityStrength_` × `rhythmPresence` → `rhythmStrength` (`AT.cpp:1751`).
- `patternValueAt(phase)` × `rhythmPresence` → `plpPulse` (`AT.cpp:1745`).
- LoadGovernor → `setLoadShed` → NN skip / tempo decisions halved (`core/audio/AudioListener.h:126`).

**Consumers** (generators, renderer, telemetry)
- **Fire** (`generators/Fire.cpp`): `energy`, `pulse`, `onset` (`:72, 81, 336-337`); `beatCount` only when rs > 0.5 (`:334-347`); `rs × plpPulse` (`:346`).
- **Water** (`generators/Water.cpp`):
  - `energy` and `rhythmStrength` blend (`:66-72`);
  - `phaseToPulse()` = `plpPulse` (`:71, 225-227`);
  - beat tick only when rs > 0.3, and `onsetDensity` (`:133, 231-233`);
  - `onset`/`pulse` (`:128, 173-179`); organic/music mix (`:241, 248-249`).
- **PlasmaGlobe** (`generators/PlasmaGlobe.cpp`): `energy`, `pulse` (`:81-88`); `plpPulse` only when rs > 0.2 (`:108-109`).
- **Audio** (`generators/Audio.cpp`): `energy`, `pulse` (`:38-42`); beat tick only when rs ≥ `musicModeThreshold` (`:50-52`); `phase` and rs (`:64-67`).
- **Renderer:** `render/HitClock.h` and `render/HitLayer.h` read `onset`/`onsetUs`.
- **Serial `stream`** `m` object (`inputs/SerialConsole.cpp:1995-2090`):
  - `a` and `q` use `rhythmStrength > activationThreshold` (`:2001, 2007`);
  - debug adds `conf` (= periodicity), `plpc`, `aph`, `src`, `nna`, `rel`, `bs`, slot ids and confidences (`:2055-2086`).
- **TRANSIENT line:** features plus `plpP`, `plpC`, `gateMask` (`core/audio/AudioListener.h:~607-630`). NN line: `bpm`, `phase`, `rstr` (`:~678-705`).
- **RecordStream:** `nna`, `bpm`, `phase`, `rstr` (`comms/RecordStream.cpp:352-362`).
- **`json info`** carries only costs (micUs … acfStageUs), no estimates or confidences (`core/diag/DeviceInfo.h`).

---

## B. Per-estimator entries (points 1–6)

### B1. SuperFlux ODF (onset detector on devices)
1. **Computes:** log10(32768·band+1) over 101 log bands of a 512-sample Hann onset STFT, hop 128 (125 fps). It is the half-wave difference against the previous frame, max-filtered ±1 band, summed unweighted over bands ≤ 5 kHz (`SharedSpectralAnalysis.cpp:648-700`; λ at `.h:190-203`). Wrapped by `FluxOnsetDetector`, δ = 8, W3 = 6 frames (`audio/OnsetDetector.h:83-126`).
2. **Inputs:** raw mic samples only. No compressor, no noise subtraction, no other estimator.
3. **Outputs:** ODF to `pickOnset`.
4. **Confidence:** none. Strength is derived later by the picker (`OnsetDetector.h:101-109`).
5. **Feedback:** none.
6. **Memory:** 1 onset frame back; a splice reset on mic overrun (`SharedSpectralAnalysis.cpp:683-699`).

### B2. Band-weighted spectral flux and bass flux
1. **Computes:** SuperFlux-style flux on compressed 256-point magnitudes (3-bin max reference). Bass = bins 1–6 normalized; spectral flux = 0.5·bass + 0.2·mid + 0.3·high (`SharedSpectralAnalysis.cpp:446-487`; weights `.h:210-212`).
2. **Inputs:** compressor output.
3. **Outputs:**
   - Bass flux^`odfContrast` (1.25) is rhythm source 0: OSS ring, ACF table 0, the accent fold and the PLP pattern fold (`AT.cpp:309-323`).
   - Spectral flux feeds only `odfPeakHold_` → `energy` (`AT.cpp:1400-1405`) and the bassRatio feature (`AT.cpp:1489-1490`).
4. **Confidence:** none.
5. **Feedback:** inherits the compressor's gain loop (B12).
6. **Memory:** 1 frame.
- **Stale comment:** `AT.cpp:1134-1136` says the PLP fold is "broadband spectral flux"; the code folds `epochFoldLinear_`, which is a copy of the bass-flux OSS (`AT.cpp:557`). The header comment "PLP epoch-folds NN-gated flux" (`AT.h:87`) is also stale.

### B3. Onset NN (`FrameOnsetNN`)
1. **Computes:** TFLite activation 0–1 per frame. Inference runs only on frames the NN guard and governor allow (`OnsetDetector.h:132-166`).
2. **Inputs:** raw mel, linear mel, raw flatness, raw flux (`OnsetDetector.h:148-149`).
3. **Outputs:** the ODF the picker sees (fixed threshold `pulseOnsetFloor` 0.55, no moving average).
4. **Confidence:** the activation itself.
5. **Feedback:** none. Its use as a tempo source was removed (#155, `AT.cpp:334-339`).
6. **Memory:** the model's input window.
- **Status:** OFF on devices (`BLINKY_ONSET_NN_ENABLED 0`, `AT.h:6-18`; `AT.cpp:69-73`). The 8 KB arena is still compiled into nRF builds (`docs/AUDIO_ARCHITECTURE.md:428`).

### B4. Online peak picker (`pickOnset`) and δ
1. **Computes:** Böck 2012 online picker. An onset fires if the ODF:
   - is ≥ the last W1 (2 frames) values,
   - is ≥ mean(W3) + δ·patternBias,
   - and more than W5 (2 frames) have passed since the last onset.

   Windows scale with evidence rate (×2 for SuperFlux). Strength = `activation()` against the ungated threshold (`AT.cpp:1391-1508`; constants `AT.h:342-363`).
2. **Inputs:** ODF (B1/B3), `plpConfidence_`, `plpPulseValue_` (through the bias).
3. **Outputs:**
   - pulse strength → `updateOnsets_`, `lastPulseStrength_` → `control.onset`/`pulse`;
   - `onsetCountInWindow_` → density; `lastPulseFrame_` → `rhythmPresence`;
   - feature snapshot and gate mask → TRANSIENT line (`AT.cpp:1486-1499`).
4. **Confidence:** strength (0–1). It is computed against the *ungated* threshold, so a bias-raised onset still reports full strength (`AT.cpp:1471-1474`). No downstream stage checks it apart from generator thresholds (e.g. Fire `burstThreshold`).
5. **Feedback:** the pattern bias (B5).
6. **Memory:** `odfHistory_` of 32 steps (`AT.h:357-358, 482`). Gap counter only.

### B5. Rhythm-pattern bias (`onsetPatternBias`, default 0.3)
1. **Computes:** δ multiplier = 1 + 0.3 · `plpConfidence_` · (1 − `plpPulseValue_`), applied only when `plpConfidence_` > 0.3 (hard-coded, `AT.cpp:1425-1432`). One value per spectral frame.
2. **Inputs:** `plpConfidence_` (B9), `plpPulseValue_` = accent-aligned bass-flux pattern at the *current internal* phase (`AT.cpp:1364`).
3. **Outputs:** raises the picker threshold off-pattern; bit 0x02 in the gate mask (`AT.cpp:1487`).
4. **Confidence:** uses `plpConfidence_`. Does **not** use:
   - `plpMeanReliability_`, `beatStability_`, `periodicityStrength_`, `rhythmPresence`;
   - any phase-error measure;
   - any check that the pattern (bass flux only, i.e. kick positions) is the right class for snares (`docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md:38`).
5. **Feedback:** pattern → onsets. Onsets do **not** feed back into period, phase or pattern: the rhythm buffers take bass flux, bass energy and mic level "whichever detector runs" (`AT.cpp:279-281, 305-343`). So a wrong lock cannot be confirmed through biased onsets. The only return path is onset → `lastPulseFrame_` → `rhythmPresence` (2 s hold), which gates outputs, not the estimators.
6. **Memory:** none of its own.

### B6. ACF tempo estimator (incremental tables + decision)
1. **Computes:**
   - **Tables:** exact sliding lag products (Q24/int64) of 3 sources over 792 frames (12.67 s), lags 0–404 (`audio/SlidingAcf.h`; `AT.h:488-507`; `AT.cpp:404-453`).
   - **Decision every 100 ms**, spread over about 6 frames (`AT.cpp:487-534`):
     - pass 1: lags 20–80 step 2 per source, local max > 0.05, parabolic refine, top 5 with 10% separation (`AT.cpp:593-656`);
     - candidates: each peak ×1/2/3/4 up to 264 frames with 2+ epochs (`AT.cpp:662-684`), plus syncopation-derived 2L/3 and 2L/5 → ×2/×4 bar lags scored by their own ACF (`AT.cpp:696-747`).
2. **Inputs:** sources 0/1/2 (B2, whitened mel, B12 level). The ACF does not read picked onsets.
3. **Outputs:** candidate list to B7.
4. **Confidence:**
   - A peak needs ACF > 0.05 (`AT.cpp:612, 740`).
   - For ×m candidates `acfStrength` was the *parent beat peak's* ACF, not the ACF at the multiplied lag (`AT.cpp:681`). Fixed 2026-12-22: every ×m (m > 1) and derived candidate sits at its own ACF peak within 2 frames of its nominal lag, with that strength, and one dedupe rule keeps the higher ACF (plan §9, "The bar candidates' own evidence").
5. **Feedback:** none. It never reads the previous decision.
6. **Memory:** 12.67 s window, never cleared after `begin`. No silence or track reset (`AT.cpp:241-247`).

### B7. Tempo prior and multiple handling (pass-2 scoring)
1. **Computes:** score = acfStrength × √(variance of recency-weighted epoch fold) / √multiplier.
   - Derived candidates × `syncopatedCandidateScale` (1.0).
   - × log-Gaussian prior on the *beat* lag around 120 BPM, width 0.8 octave (`AT.cpp:794-840`; params `AT.h:276-279`).
   - Running best wins. The fold peak, parabolically refined, is the provisional accent (`AT.cpp:842-873`).
2. **Inputs:** B6 candidates; the snapshot buffers.
3. **Outputs:** best period, source, multiplier, strength, accent bin → B8.
4. **Confidence:**
   - `acfBestScore_` is used only as "< 0 means no candidate" (`AT.cpp:899`).
   - Its magnitude, and the margin over the runner-up, are never computed or used. Not found.
5. **Feedback:** none. No hysteresis toward the current period: the scorer never reads `plpBestPeriod_`.
6. **Memory:** fold recency decay exp(−0.2·epoch) (`plpDecayRate`, `AT.cpp:800`).
- **Multiples:** 1/2/3/4 are all candidates. The winner's period *includes* the multiplier, so phase, `beatCount` and `bpm_` run at the *cycle* rate (a bar when ×4). `bpmMin` 15 exists for that (`AT.h:273`).
- **Doc mismatches:** `docs/AUDIO_ARCHITECTURE.md:189` says the slot check runs "every 4 beats"; it is every 4 cycles (`AT.cpp:258`). `bpm_` is a cycle rate, not musical BPM.

### B8. Decision apply: fractional period, accent, phase correction, BPM, periodicity
1. **Computes:**
   - Fractional period: parabola plus long-lag K-th repetition refinement, accepted only if within 0.75 frame (`AT.cpp:929-993`).
   - Accent from the OSS (bass-flux) fold, whichever source won, accepted if peak > mean + 1e-6 (`AT.cpp:1005-1039`).
   - Phase target from the end-aligned fold; snap (gain 1.0) on the first lock or a period jump > 10%, else gain 0.3 (`AT.cpp:1043-1067`).
   - `bpm_` = EMA 0.85 of 3750/periodF (`AT.cpp:1092-1094`).
   - `periodicityStrength_` = 0.5·old + 0.5·bestStrength (`AT.cpp:894-895`).
2. **Inputs:** B7 best, snapshot.
3. **Outputs:**
   - `plpBestPeriod_`/`plpPeriodF_`: to PLP, phase advance, AudioBus `periodFrames` (`core/audio/AudioListener.h:570`).
   - `plpPhase_` correction, `plpAccentBin_`/`plpAccentPhase_`.
   - `bpm_` to the slot reset and telemetry.
   - `periodicityStrength_` to `rhythmStrength` (LEDs) and telemetry `conf`/`rstr`/`str`.
4. **Confidence:** period and phase are applied unconditionally whenever any candidate exists. No strength floor, no runner-up margin, no agreement test between sources. `periodicityStrength_` is the only confidence passed to the LEDs, and it measures beat-peak ACF height, not lock correctness.
5. **Feedback:** none through the signal. The phase target comes from the fold, which doesn't read phase.
6. **Memory:**
   - `periodicityStrength_` EMA half-life of one decision.
   - `phaseLocked_` is never reset after the first lock (only `AT.cpp:1067` sets it).
   - No reset on silence or track change.

### B9. PLP analysis: pattern, reliability, agreement, confidence
1. **Computes,** each decision at the chosen period (`AT.cpp:1119-1324`):
   - Winsorized (drop min and max epoch when ≥ 4), recency-weighted fold of the bass-flux OSS, up to 12 epochs.
   - Epoch weight = recency × (0.5 + clamp(mean source-2, 0, 0.5)). Source 2 is mean-subtracted, so this is about 0.5 × recency: the "NN-confidence weighting" is inert (`AT.cpp:1164-1183`).
   - Per-bin CV reliability blends noisy bins toward the mean; `plpMeanReliability_` is their weighted mean (`AT.cpp:1241-1256`).
   - Min-max normalize, rotate to accent-aligned (`AT.cpp:1259-1315`).
   - `plpNNAgreement_` = EMA 0.3 of the cosine between the pattern and the mic-level fold (`AT.cpp:1273-1292`).
   - `plpConfidence_` += 0.25·(acfPeakStrength × signalPresence(`levelEnv_` at snapshot) × (0.5 + 0.5·agreement) − conf) (`AT.cpp:1319-1323`).
2. **Inputs:** period/accent (B8), OSS, mic level (B12), `levelEnv_`.
3. **Outputs and consumers:**
   - `plpPattern_` → `plpPulseValue_` (bias), `control.plpPulse` (LEDs), slot digest.
   - `plpConfidence_` → bias gate and scale, slot gating (> 0.1 to check, > 0.25 to save), feature snapshot, telemetry `plpc`/`plpC`. Not seen by any generator.
   - `plpMeanReliability_` → telemetry `rel` only (`SerialConsole.cpp:2067`).
4. **Confidence notes:**
   - The `plpConfidence_` inputs are ACF strength (shared with periodicity), loudness, and agreement with a loudness envelope. None measures whether the pattern repeats bar to bar or predicts onsets.
   - `plpMeanReliability_`, the closest thing to a per-bin repetition measure, is computed and never used.
   - `plpVarianceSens` is persisted and settable but never read by the tracker (dead: `AT.h:289`; only ConfigStorage and SerialConsole reference it).
5. **Feedback:** via slots (B11).
6. **Memory:** the fold window (≤ 12 epochs inside 12.67 s), confidence EMA α 0.25 per analysis, agreement EMA 0.3.

### B10. Phase clock, beat counter, `plpPulse`, beat stability
1. **Computes:**
   - Phase += elapsedFrames/`plpPeriodF_` per spectral frame, on the mic sample clock. Accents crossed bump `beatCount_`; a backward correction across 0 sets `skipNextWrap_` (`AT.cpp:1326-1373`; `audio/PhaseClock.h:49-56`).
   - Output phase is extrapolated to draw time, held below 1 (`AT.cpp:1738-1743`; `PhaseClock.h:68-73`).
   - `beatStability_` = pattern value near the accent / its EMA (α 0.1) (`AT.cpp:1367-1372`). *Retired 2026-12-03 (no information).*
2. **Inputs:** `plpPeriodF_`, corrections (B8), `plpPattern_`.
3. **Outputs:** `control.phase`, `beatCount`, `plpPulse` (× `rhythmPresence`, `AT.cpp:1745`), `plpPulseValue_` (bias), the slot-check cadence. `beatStability_` goes to telemetry `bs` only.
4. **Confidence:**
   - `plpPulse` and `phase` carry none: only `rhythmPresence`, an onset-recency gate, not a lock measure.
   - Generators gate `beatCount` and `plpPulse` on `rhythmStrength` (Fire 0.5, Water 0.3, PlasmaGlobe 0.2, Audio `musicModeThreshold`), never on `plpConfidence`.
   - `AudioControl.h:75, 81-82` claims a "cosine fallback when PLP confidence is low" and "rhythmStrength = max(periodicity, PLP confidence)". Neither exists in code (`AT.cpp:1745, 1751`).
   - `beatStability_` is unused, and its stream comment ("rolling stability of inter-beat intervals", `SerialConsole.cpp:2068-2075`) does not match what it computes.
5. **Feedback:** none.
6. **Memory:** phase is continuous forever; no reset.

### B11. Pattern slot cache (v82, 4 slots × 16 bins)
1. **Computes,** every 4 cycles when `plpConfidence_` > 0.1 (`AT.cpp:258-263, 1555-1656`): resamples `plpPattern_` to 16 bins and takes the best cosine against valid slots.
   - **Recall** (sim > 0.70, a different slot): blends the slot into `plpPattern_` at 0.7 and sets `plpConfidence_ = max(conf, 0.8·slot.conf)`.
   - **Reinforce** (same slot, sim > 0.40, conf > 0.25): slot EMA 0.15, `totalBars++`.
   - **New** (sim < 0.40, conf > 0.25): allocate, LRU eviction.
   - **Seed** (`totalBars` 1–3, once): blends the best of 8 fixed templates (cosine > 0.5) into the slot *and* `plpPattern_` at 0.7 (`AT.cpp:19-28, 1629-1655`).
2. **Inputs:** `plpPattern_`, `plpConfidence_`, `beatCount_`, `bpm_` (reset).
3. **Outputs:**
   - Writes `plpPattern_` and `plpConfidence_`, which feed the bias and `plpPulse`.
   - The `plpPattern_` write lasts only until the next `updatePlpAnalysis` fully rewrites it (≤ 100 ms; 200 ms under DeferTempo).
   - The confidence boost decays at α 0.25 per analysis.
   - Telemetry `sl` (`SerialConsole.cpp:2078-2086`).
4. **Confidence:**
   - `slot.confidence` is a stored copy of `plpConfidence_`, used only to boost on recall.
   - `slot.totalBars`, the one existing repetition count, is used only to open the seeding window (1–3); never as a confidence. Its measured effect: not found.
5. **Feedback (can reinforce itself):**
   - Recall raises `plpConfidence_` from stored, not current, evidence. That raised value then passes the save threshold (0.25) and the bias gate (0.3).
   - Seeding writes a fixed template into slot bins permanently, so later recall comparisons are made against template-shaped slots.
6. **Memory and resets:**
   - Memory is up to 4 slots, held until reset.
   - Resets: `begin()` (`AT.cpp:79`), the serial `resetSlots` command (`SerialConsole.cpp:2533`), and a `bpm_` change > 15% between consecutive decisions (`AT.cpp:1097-1100`).
   - Because `bpm_` is an EMA with 0.85 (`AT.cpp:1094`), that change exceeds 15% only if the raw new BPM is above 2× the smoothed BPM. A tempo *decrease* can never trigger it (arithmetic of the two lines).

### B12. Level and noise tracking: AdaptiveMic, compressor, whitening, noise estimator
1. **Computes:**
   - **AdaptiveMic:** peak follower (2 s attack, 5 s release), valley (0.2 s attack, 20 s release), instant adapt and section jump, riser mode; level = (x − valley)/(peak − valley). No gate, no AGC (`inputs/AdaptiveMic.cpp:88-204`; `inputs/AdaptiveMic.h:108-109`).
   - **Compressor:** soft-knee, −30 dB threshold, 3:1, 15 dB knee, +6 dB makeup, 1 ms attack, 2 s release, frame-level (`SharedSpectralAnalysis.cpp:887-948`; `.h:179-188`).
   - **Mel whitening:** running max, decay 0.97 per frame, about 0.53 s (`SharedSpectralAnalysis.cpp:858-885`).
   - **Noise estimator:** Martin 2001, **off by default** (`.h:173`).
2. **Inputs:** mic samples.
3. **Outputs:**
   - Level: to source 2, `levelEnv_` (1 s EMA, `AT.cpp:252-255`) → PLP signal presence, and to `energy`/`level`.
   - Compressor: shapes bass flux (tempo and accent) and mel (bass energy).
   - SuperFlux and the NN raw inputs bypass the compressor.
4. **Confidence:** none.
   - ~~`mic_.update` runs once per `update()` (`AT.cpp:134`), so every frame in a multi-frame update writes the *same* level into source 2 (`AT.cpp:340`).~~ Fixed 2026-12-07 (plan 11): each frame's own level.
5. **Feedback:** the level-adaptive loops act only on their own signals.
6. **Memory:** 2/5/20 s (mic), 2 s (compressor), 0.53 s (whitening). Never reset.

### B13. Onset density
1. **Computes:** onsets counted per 1 s window, EMA 0.3 (`AT.cpp:294, 1757-1763`).
2. **Inputs:** picked onsets.
3. **Outputs:** `control.onsetDensity` → Water wave size (`Water.cpp:231-233`); stream `od`.
4. **Confidence:** none.
5. **Feedback:** none.
6. **Memory:** about 3 s.

### B14. Pulse envelope, energy, `rhythmPresence`
1. **Computes:**
   - `pulse` = the strongest onset of the update, decaying with τ 150 ms (`AT.cpp:1711-1715`).
   - `energy` = 0.3 mic + 0.3 bass mel + 0.4 `odfPeakHold`, floored by smolder (`AT.cpp:1682-1697`).
   - `rhythmPresence` = 1 for 2 s after the last onset, then fades over 2 s (`AT.cpp:1730-1732`; `AT.h:310-311`).
2. **Inputs and outputs:** as in section A.
3. **Confidence:** `rhythmPresence` is the only "music present" signal (there is no silence detector, `AT.cpp:241-247`).
4. **Feedback:** onset → presence → rhythm outputs only.
5. **Memory:** about 4 s.

### B15. LoadGovernor
1. **Computes:** 4 levels (Full / HalfExpensive / DeferTempo / Shed). Raises above 75% of the frame on a cost EMA (about 16 frames) or on a backlog ≥ 3 frames; lowers below 67.5% after a calm stretch, with backoff (`core/audio/LoadGovernor.h:49-160`).
2. **Inputs:** listener step cost, frames, backlog.
   - On the nRF the cost is passed as 0, so only the backlog drives it (`AudioListener.h:354-368`).
3. **Outputs:** `setLoadShed` (`AudioListener.h:126` → `AT.h:225-229`).
   - Half/no-expensive affects the NN only; flux ignores `mayRunExpensive` (`OnsetDetector.h:113-118`).
   - DeferTempo halves the decision rate (`AT.cpp:360`), so phase corrections and pattern refresh run at 200 ms.
4. **Confidence:** n/a.
5. **Feedback:** a control loop on cost.
6. **Memory:** calm/backoff up to 32 s; resets after 60 s without a raise.

### B16. AudioBus (S3 task mode)
- The renderer reads the last published frame. When the frame is older than 200 ms it switches to organic mode: smolder energy, phase and beatCount held (`core/audio/AudioBus.h:82, 139-146, 246-251`).
- Between frames, phase is carried by `periodFrames` (`AudioBus.h:51, 153`). It is not an estimator.

---

## C. Repetition and history summary (point 6)

| State | Horizon | Reset |
|---|---|---|
| Rhythm rings / ACF tables | 792 frames = 12.67 s | never after `begin` |
| Pass-2 / accent / PLP fold | recency exp(−0.2·epoch); PLP ≤ 12 epochs | — |
| `periodicityStrength_` | EMA 0.5 per decision (100 ms) | never |
| `plpConfidence_` | EMA 0.25 per analysis | never (slot recall can raise it) |
| `plpNNAgreement_` | EMA 0.3 | never |
| phase / `phaseLocked_` | continuous | snap only on period jump > 10% |
| `bpm_` | EMA 0.85 | never |
| slots | 4 × 16 bins, `totalBars` count | begin, serial cmd, raw BPM > 2× smoothed |
| ~~`beatStability_`~~ (retired 2026-12-03) | EMA 0.1 near accents | never |
| onset density | ~3 s | never |
| `rhythmPresence` | 2 s hold + 2 s fade | next onset |
| AdaptiveMic | 2 / 5 / 20 s | never |

**Repetition counting today:**
- The only explicit count is `slot.totalBars`, which is not used as a confidence.
- `plpMeanReliability_` (per-bin consistency) is computed and unused.
- There is no explicit section-change detector besides slot recall/new; no silence or track-change detector (deliberately removed: `AT.cpp:241-247`; `docs/AUDIO_ARCHITECTURE.md:291`).

---

## D. Measured reliability on record (point 7)

**How tests/tracker defines the metrics** (`tests/tracker/tracker_metrics.h`, `consistency.h`, scored by `corpus_gate.cpp`):
- **tempo:** share of post-warmup time with `period_f` within ±4% of 0.5/1/2/4 beats (`tempoScore`). Octave and bar errors count as correct; 2/3, 1.5× and 3-beat count as wrong. There is no separate octave metric.
- **lock:** max over m ∈ {1,2,4} of |mean e^{2πi·m·phase}| at strong ground-truth onsets (`lockScore`). **excess** = lock minus a random-time null (`evaluate`).
- **repS:** strength agreement across detected repeats (`tests/tracker/consistency.h`, `score`).
- **Never scored:** the harness writes `plp_conf` and `rhythm` to its CSV (`tests/tracker/tracker_harness.cpp:340-347`), but no script scores them. **Whether any confidence predicts correctness has never been measured.**

**Tempo**
- Device level (−50 dB): 0.678; file level 0.726 (`.github/workflows/pr-validation.yml:543-547`); gate floor 0.66 (`:568`).
- #166 on/off: 0.667 → 0.729, from commit 76de61b. dnb-liquid 0.00 → 0.83, garage 0.06 → 0.47, reggaeton 0.81 → 0.64.
- #155 (NN as source 2): 0.726 → 0.621 (`docs/AUDIO_ARCHITECTURE.md:121`).
- There is no per-track table for the current build.

**Multiples, including fw#26** (open: "Wrong tempo multiple on syncopated content (DnB, UK garage)")
- Issue text: ACF peaks at 1.5×/2× the beat lag get multiplied up to 6–8-beat cycles. "The 0.8-octave tempo prior lifted valid-tempo time 0.60 → 0.67; dnb-liquid-jungle ~0.0, garage ~0.05."
- That predates #166's per-track gains above.
- `AT.h:278-279` attributes the same 0.60 → 0.67 to `syncopatedCandidateScale` instead. Inconsistent.
- "More tracks lock to bar cycles, which phase-lock worse" is stated with no counts (`AT.cpp:711-715, 727-731`).

**Phase**
- Device-level excess 0.081, floor 0.07 (`pr-validation.yml:543, 568`).
- Excess 0.096 → 0.094 with #166 (commit).
- Lock 0.189 / excess 0.097 (commit 7e82b2b).
- PLL was about 0.04, i.e. random (`docs/AUDIO_ARCHITECTURE.md:204`).
- Accent-at-"now" bug: 30% of the time phase sat in 0.9–1.0 on techno-dub-groove, before the OSS accent fold (`AT.cpp:1002`).

**Pattern**
- No metric compares the PLP pattern with ground truth (`.pattern_gt.json` is read for BPM only, `corpus_gate.cpp`).
- The bias is "neutral on edm/ drum F and repS (0.662 on and off, 2026-11-03)" (`docs/AUDIO_ARCHITECTURE.md:341`). That predates the #178 onset STFT.
- The bias pattern is a bass-flux fold, so it favours kicks: a code reading, not a measurement (`docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md:38`).

**repS**
- δ sweep 5/7/8/9/11 → 0.742/0.717/0.715/0.690/0.680; pre-#178 0.661 (`audio/OnsetDetector.h:88-97`). Not gated (`pr-validation.yml:563`). No per-track values.

**Re-lock and silence**
- Re-lock on a new song: 2.1–12.0 s; 0 false resets with no silence detector, against 487–2159 with an adaptive floor (`AT.cpp:244-246`).
- The fade engages 2.1% of music time (max 7%).
- Rhythm outputs reach 0 within 5 s of stop (`docs/AUDIO_ARCHITECTURE.md:291`).
- Without the fade, rhythm read 0.45–0.77 in room noise (`AT.cpp:1722-1724`). That is direct evidence that `periodicityStrength` alone isn't a reliability signal.

**Onsets** (feed only the outputs and the bias)
- Human-reviewed tracks: P 0.536, R 0.902, drum F 0.672. 1,667 of 2,362 false hits fall in slots with no kick or snare, 1,227 on 8th/16th offbeats (`docs/ONSET_VERIFIER_DESIGN_2026_12.md`).
- Misses are concentrated on trap (kick R 0.51) and dubstep (0.57/0.50).
- Flux 0.657 vs NN 0.672 is called a tie (`docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md:39`).

**Slot cache:** no measured effect found anywhere.

---

## E. Proposed systems on this graph (point 8)

**Onset verifier** (`docs/ONSET_VERIFIER_DESIGN_2026_12.md`)
- Sits inside `pickOnset` after a candidate passes, before it becomes an onset (`:26`).
- Inputs (`:28-37`): 8 existing per-frame features (HFC, e1, flux, bass flux, strength, f0, e0, centroid), normalized against running anchors (75th-percentile strength, α = 1/32), about 100 B.
- Output: a logistic score per onset, **report-only** (owner, `:5`). It would join the TRANSIENT/stream outputs; no edge into picking, bias, tempo or LEDs yet.
- Open: whether the PLP pattern value at the candidate becomes a verifier input, merging it with B5 (`:59, 83`).
- If adopted later, δ stops carrying precision (`:58`).
- Anchoring on "recent loud detections" fails where hats are as loud as hits: dubstep 0.67 → 0.59, trap 0.54 → 0.53 (`:30, 50, 63-64`).

**Adaptive detection research** (`docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md`), not a plan:
1. Per-track SuperFlux band weights. Adds an edge picks → band weights → B1, updated per bar or phrase, anchored to uniform (`:48-56`).
2. Per-class pattern folds in the same `onsetPatternBias` slot. This would add an edge **picked onsets → pattern**, which doesn't exist today, and with it a self-confirmation path (`:58-68`; it warns about kick-as-snare doubles, `:64`).
3. A bounded per-slot δ (`:70-74`).
4. The NN run at picks as a teacher setting 1 and 2 (`:76-91`).

It names slot-cache section changes as the natural reset for adaptation (`:109`). Its line citations into `AudioTracker.cpp` are stale (e.g. bias `:1386-1394`; it is now `:1425-1432`).

---

## F. Resource bounds (point 9)

**nRF52840** (one core; audio listener is a task below the renderer since #200)
- **Heap:** `heapUsed` 157,944 B of `heapTotal` 182,984 B at 64 LEDs, about 25 KB free; about 71 B/LED; ceiling about 420 LEDs (`docs/HARDWARE.md:85`). AudioTracker is heap-allocated (`blinky-things.ino:372`).
- **Tracker RAM** (`docs/AUDIO_ARCHITECTURE.md:420-428`): rhythm buffers ~22 KB, ACF tables ~26 KB, scratch ~4 KB, onset STFT ~6 KB, NN arena 8 KB (unused but compiled in).
- **Loop stack:** 4 KB, so large arrays must be members (`AT.h:622-628`).
- **CPU per 16 ms frame:**
  - spectral ~3.2 ms; onset STFT 2.7 ms (17%); ACF+PLP at most ~2 ms in any frame (code estimate) (`docs/AUDIO_ARCHITECTURE.md:421-427`);
  - tracker ~6–8 ms of 16 ms (`docs/ADAPTIVE_DETECTION_RESEARCH_2026_11.md:43`);
  - ACF decisions up to ~7 ms (`docs/LED_FRAME_PACING_RESEARCH_2026_11.md:34`);
  - render ~30 µs/LED (`docs/LED_FRAME_PACING_RESEARCH_2026_11.md:201`).
- **Timing resolution:** `micros()` is about 1 ms quantized without DWT (`AT.h:151-152`).
- **Governor:** backlog only on nRF.

**ESP32-S3**
- Core 0 listener: 4.4 ms of 16 ms (27%): mic 0.3, spectral 2.8, tempo slice 0.9 (3 ms peaks), buffers and publish 0.3 (`docs/NEXTGEN_ESP32S3_PLAN.md:31-37`).
- About 11 ms more fits; about 12 ms more overruns DMA.
- NN budget about 7 ms a frame (core 0 under 75%).
- Governor raises at 75%, lowers at 67.5% (`core/audio/LoadGovernor.h:55-56`).

**Proposed costs**
- Verifier: about 100 B, tens of operations per candidate (`ONSET_VERIFIER_DESIGN_2026_12.md:37-39`).
- Band weights: about 0.8 KB (`ADAPTIVE_DETECTION_RESEARCH_2026_11.md:56`).
- NN teacher: about 5% nRF CPU, unmeasured (`:89`).

---

## G. Blind-trust points, ranked by downstream dependence

1. **The period decision** (`AT.cpp:1046-1047`). Applied on every decision when any candidate exists. There is no strength floor beyond pass-1's 0.05, no runner-up margin (`acfBestScore_` is used only as < 0), no cross-source agreement, and no hysteresis toward the current lock. Everything rhythmic depends on it: phase advance, `beatCount`, pattern length and fold, bias, slots, `bpm_` and the slot reset, AudioBus `periodFrames`.
2. **Phase / accent correction** (`AT.cpp:1062-1066`). Corrected unconditionally (gain 0.3, or a 1.0 snap on a > 10% period change). The accent is accepted if the fold peak beats the mean by 1e-6. It feeds `control.phase`, `beatCount`, `plpPulse` and `plpPulseValue_` (bias).
3. **`beatCount` and `plpPulse` to the LEDs** (`AT.cpp:1744-1745`). Generators gate on `rhythmStrength`, i.e. ACF beat-peak height × onset recency (`AT.cpp:1751`). `plpConfidence_` is never exported. `AudioControl.h:75, 81-82` documents a confidence fallback and a max() that don't exist. The serial `q`/`a` beat flags use the same gate.
4. **`plpConfidence_` itself.** It is the gate for the bias and the slots, built from ACF strength (the same input as periodicity), loudness, and agreement with a loudness fold. It contains no measure of repetition, onset prediction or phase error. `plpMeanReliability_` and `beatStability_` are computed and never used.
5. **Slot recall and seeding** (`AT.cpp:1586-1589, 1643-1652`). Recall raises `plpConfidence_` from a stored value, and that raised value clears the bias (0.3) and save (0.25) gates: self-reinforcing. Seeding writes fixed templates into the slots permanently. `totalBars` (repetition count) is unused as a confidence. ~~The BPM-jump reset can't fire on tempo decreases.~~ Fixed 2026-12-07 (plan 11).
6. **The pattern bias** (`AT.cpp:1427-1431`). It does check confidence (above). Its pattern is bass-flux only and its phase is trusted unchecked. Effect measured neutral (`docs/AUDIO_ARCHITECTURE.md:341`, pre-#178). It is not self-reinforcing today, because onsets don't feed the pattern; proposal E2 would make it so.
7. **Onset strength to generators** (`control.onset`/`pulse`). The only confidence is activation strength, computed against the ungated threshold. The proposed verifier score would be the first per-onset reliability signal (report-only).
8. **Smaller items:**
   - `onsetDensity` → Water: no confidence.
   - `bpm_` (a cycle rate) → slot reset and telemetry.
   - ~~Source-2 mic level is duplicated across the frames of one update (`AT.cpp:134, 340`).~~ Fixed 2026-12-07 (plan 11).
   - Dead or unused: `plpVarianceSens` (never read); `activationThreshold` (telemetry only).
