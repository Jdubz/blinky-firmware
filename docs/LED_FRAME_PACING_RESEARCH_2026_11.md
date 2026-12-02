# LED frame pacing: exactly 60 fps (research, 2026-11-30)

**Status (2026-12):** built on both chips. The ESP32-S3's GPTimer clock: blinky-firmware#187. The nRF52840's RTC2 clock, with the audio listener as a task below the renderer: #200 (measured on the box at 64 LEDs: 60.0 fps, framesLate 0, presentIntervalUs 16666, presentErrMaxUs 912 with the transmit task starting the wire). Phase 2, the PPI start of §2, with a prepare event 2 ms before each present for the encode and the late hit layer, and a one-shot PPI group: in review.

Owner, 2026-11-30: *"the leds need to be consistent - our goal is exactly 60 fps. research the most dependable and reliable design for smooth animations without dropping frames or playing too fast."*

This is research and a proposed design, not a plan with PRs yet. It covers both chips: the nRF52840 fleet and the ESP32-S3. It replaces the open owner decision "pace the S3 loop on the LED wire instead of the tick" (`ESP32_REFACTOR_PLAN.md`, "Dual-core split: render isolation"). That was a step toward the same goal, and this design answers it.

## The goal, made testable

"Exactly 60 fps" means four things, each one measurable:

1. **One frame per 1/60 s slot**, presented on a hardware clock: the interval between presentations is 16.667 ms, within the clock's own granularity.
2. **Never early.** No frame is shown before its slot, and the display never "catches up" by showing frames faster after a late one. That is the "playing too fast" failure.
3. **Never late.** A frame that isn't ready for its slot is a counted failure (`framesLate`), not something we absorb silently. The target is zero.
4. **Animation time equals presentation time.** Frame *n* animates for exactly the moment it will appear, *t₀ + n/60*, so motion speed is exact and identical on every chip and at every LED count.

## Today's design, and why it can't meet this

Both chips free-run the loop as fast as it goes:
- the loop renders;
- `show()` hands the frame to a transmit task, newest frame wins (`core/led/StagedFrameStrip.h`);
- every generator advances by `dt` taken from `millis()` (`types/FrameClock.h`).

| | nRF52840 (64 LEDs) | ESP32-S3 (64 LEDs) |
|---|---|---|
| loop rate | ~182 fps | ~984 fps |
| frame interval | 4 ms (`minFrameMs`) to 15–18 ms (`maxFrameMs`) | mostly 1 ms, 2 ms when a frame's work passes 1 ms |
| LED wire | 64 × 30 µs + 300 µs latch = 2.2 ms | the same: ~433 frames/s reach the LEDs |
| frames rendered but never shown | few | about 56 % (984 rendered, 433 shown: `ledSuperseded`) |
| animation clock | `millis()` deltas | `millis()` deltas: at ~1000 fps, dt is 0, 1 or 2 ms |

What goes wrong, per chip:
- **nRF52840: intervals vary by ~12–14 ms.** The audio work runs inline in the same loop, and the ACF decisions take up to ~7 ms, so frames swing between 4 ms and 15–18 ms. In a controlled study, swings of 12 ms around the mean frame time clearly lowered perceived smoothness; swings of 4 ms mattered much less (Klein et al., NVIDIA / IEEE CoG 2024).
- **ESP32-S3: rendering and display are out of step.** Frames are rendered on a 1–2 ms grid but reach the wire on a 2.2 ms cycle, so the animation time between two *shown* frames varies.
  - Most of core 1's work is thrown away.
  - A frame whose work passes 1 ms waits a whole extra FreeRTOS tick.
- **Neither is deterministic.** The same input gives different output from run to run and at each LED count. The simulator can't match the device frame for frame either.
- **The generators were tuned for 60 fps anyway.** `PlasmaGlobe` scales decay by `dt * 62.5` ("normalize to ~60 Hz"). `Fire` and `Water` convert dt to `frames60`, "how many 60 fps frames elapsed". Free-running only adds variation to code that was designed around 60.

The published practice says the same:
- **Android:** the Frame Pacing library (Swappy) exists because "short frames followed by long frames are perceived by the player as stuttering". It fixes this by never presenting a frame early (presentation timestamps) and by choosing a rate that the display can hold.
- **Glenn Fiedler, "Fix Your Timestep!":** a fixed `dt` makes the simulation reproducible and stable. Interpolation is only needed when the simulation rate differs from the display rate. Here they can be the same, 60 Hz, so it isn't needed.

## The proposed design

### 1. A hardware frame clock at exactly 60 Hz

The frame clock isn't the FreeRTOS tick, `millis()` or the loop. It is a hardware timer compare, on a crystal:
- **nRF52840: RTC2,** clocked from the 32.768 kHz crystal (LFXO).
  - Every XIAO nRF52840 variant defines `USE_LFXO` (Seeeduino core `variant.h`).
  - RTC0 belongs to the SoftDevice and RTC1 to FreeRTOS (`portNRF_RTC_REG NRF_RTC1`). RTC2 is free.
  - 60 Hz isn't a whole number of ticks (32768 / 60 = 546.13), but **15 frames are exactly 8192 ticks**, a quarter second. So the compare steps 546, 546, 547, … in a fixed pattern of 15 that repeats exactly. The jitter is at most one 30.5 µs tick, and the error never accumulates.
  - The crystal's ±20–50 ppm puts 60 Hz within ±0.003 Hz.
  - Never use the internal RC oscillators: their error is in percent, which would make every animation visibly fast or slow.
- **ESP32-S3: a GPTimer,** clocked from the 40 MHz crystal at 1 MHz resolution.
  - **3 frames are exactly 50 000 µs**, so the next alarm is always *start + (n × 50000) / 3* in integer arithmetic (16667, 16667, 16666 µs, …), with no drift.
  - Its callback must be IRAM-safe, so that a flash write (NVS, OTA), which turns the cache off, doesn't delay it (ESP-IDF GPTimer, "IRAM Safe").

### 2. Presentation is started by the clock, not by the loop

Each compare starts the wire with the frame that is ready, and nothing else does.
- **nRF52840: a PPI channel** connects `RTC2.EVENTS_COMPARE[0]` to `PWM.TASKS_SEQSTART[0]`. The hardware starts the frame with zero CPU involvement, so no interrupt, SoftDevice radio event or task can delay it.
  - With the SoftDevice on, it reserves PPI channels 17–31 and groups 4–5 (S140 7.3.0 `nrf_soc.h`, `NRF_SOC_SD_PPI_CHANNELS_SD_ENABLED_MSK`). Channels 0–16 are the application's.
  - The channel is assigned through `sd_ppi_channel_assign` / `sd_ppi_channel_enable_set` once BLE is up.
  - A PWM sequence started while PWM is idle "loads the first value from RAM and then starts" (nRF52 PWM reference).
- **ESP32-S3:** the S3 has no event-task matrix (ETM is on the C6/H2/P4), so a peripheral can't start the RMT on its own.
  - The GPTimer's IRAM interrupt wakes the transmit task (`ledtx`, already the highest-priority application task on core 1), and it starts the RMT.
  - The jitter is the interrupt-to-task latency, tens of µs. That is well under anything visible, but it must be measured (below).
  - Whether `rmt_transmit` can be called straight from the interrupt in our ESP-IDF (arduino-esp32 3.3.12) is worth checking. It would remove the task hop.

WS2812s latch on the reset gap, so every LED changes at once, at a fixed *start + wire time + 300 µs*. The wire is the display's vsync, and its delay is the same constant every frame.

**One buffer is enough on the nRF52840.** At 64 LEDs the wire is busy for 2.2 ms of each 16.7 ms slot.
- The next frame is encoded into the PWM buffer after `SEQEND` and before the next compare, and only then is the PPI channel armed.
- If the frame isn't encoded in time, the channel stays disarmed, so the wire doesn't start and the LEDs hold the last frame.
- This avoids a second 48 B/LED duty buffer. RAM is the nRF52840's limit (`HARDWARE.md`, ~71 B/LED of heap).

### 3. A renderer that can't be held up by audio, rendering late

**The renderer is its own task, woken by the frame clock:**
- **nRF52840:** at a higher priority than the loop and audio work, so a 7 ms ACF decision is preempted instead of delaying a frame.
  - On one core this is the same split as the S3's: the AudioBus seqlock between listener and renderer.
  - A reader that preempts a writer mid-publish keeps the last frame, and it never spins. Gate 4 measured exactly this: 1443 reads found the sequence odd and kept the last frame.
- **ESP32-S3:** the loop on core 1, as now, but woken by the frame clock instead of the tick hook.

**When it renders: late, with the newest audio.** The renderer wakes at *T(n+1) − L*. *L* is the render's measured worst case at this LED count, plus the encode, plus a margin. It reads the newest audio state, renders and encodes frame *n+1*, then arms the clock to present it at *T(n+1)*. This is "late latching", and it keeps the delay from sound to light small:

| design | added sound-to-light delay (mean) | margin for a slow frame |
|---|---|---|
| today, nRF52840 | ~3 ms (half a ~5.5 ms loop) | none: a long frame is a late frame |
| today, ESP32-S3 | ~1 ms | none |
| render right after the previous frame is shown | ~25 ms (half a slot, plus a whole slot) | a whole slot |
| **late latch, L = 4 ms** | **~12 ms** (half a slot, plus *L*) | *L* minus the render time |

Late latch costs about 9 ms (nRF52840) to 11 ms (S3) of mean delay over today, but every frame lands on its slot. The camera harness's sound-to-light review will show the change; it's a secondary review, never a gate. `detection_latency` measures the audio side, before the LEDs, so it doesn't move.

*L* starts conservative and fixed per device. It could adapt later from the measured render times, as Android's library picks its swap interval from measured CPU time.

### 4. Animation time is the slot's time, and dt is exactly 1/60

Frame *n* gets *t = t₀ + n/60* from an integer frame counter, and `dt = 1/60` exactly, never `millis()` deltas.
- The generators' dt code works unchanged. Every physics step becomes exactly one substep, because 16.7 ms is under `MAX_PHYSICS_STEP_S` (50 ms).
- Their 60 fps tuning (`frames60`, `dt * 62.5`) becomes exact instead of approximate.
- The output becomes deterministic: the same input gives the same frames. The simulator can then reproduce a device frame for frame.

**Audio onto the slot clock.** The listener steps at the audio's own 62.5 Hz (16 kHz / 256). If the renderer just took "the latest audio" each frame, that 2.5 Hz difference would beat: every 0.4 s one audio step would be skipped or repeated. So the renderer takes audio **by timestamp**, not by sample:
- onsets carry their own time (the AudioBus's onset sequence and ring already deliver each onset once);
- envelopes are evaluated in closed form at the slot's time;
- the beat phase is projected to the slot's time, as `AudioBus::read()` already does with `PhaseClock::outputPhase`.

Locking the display to the audio at 62.5 Hz would also remove the beat, but the target is 60.

### 5. A late frame: repeat, never catch up

If frame *n+1* isn't ready by its slot, the LEDs keep showing frame *n*: one visible repeat. Then:
- `framesLate` counts it, with the slot and how late it was;
- the next frame animates for **its own** slot time (absolute time: #259's rule, kept);
- frames are never shown back to back to catch up, and none ever goes out before its slot.

Android's library does the same: a late frame waits for the display, it doesn't queue extra frames behind it.

### 6. Cutting the delay without leaving the slot grid

Owner, 2026-11-30: *"is there a way to reduce that 12ms delay and have the frame show on time? calculating slightly early is acceptable, what we want to avoid is playing frames at a faster framerate."*

Computing early is free: the frame clock still decides when a frame appears, so nothing can play fast. The delay comes from **two independent waits**:
- **The audio frame.** The tracker decides in 256-sample steps (16 ms at 16 kHz). The onset STFT's two 128-sample sub-frames are computed together at the end of each step (`SharedSpectralAnalysis`, `ONSET_FRAMES_PER_FRAME`). A hit waits for the end of its step: 8 ms on average. Today's calibration already includes this wait.
- **The display slot.** The detection then waits for the next latch: 8.3 ms on average, plus *L*.

Sound to light (the variable part; the wire, mic and compute are fixed and calibrated):

| design | mean | how |
|---|---|---|
| today, nRF52840 | ~11 ms | 8 (audio step) + ~3 (half a loop) |
| today, ESP32-S3 | ~9 ms | 8 + ~1 |
| §3 as written (*L* = 4 ms) | ~20 ms | 8 + 8.3 + 4 |
| **(a)** a tighter *L* | ~18 ms | *L* from the measured render, ~2 ms at 64 LEDs |
| **(b)** a late hit layer | ~16.6 ms | the hit applied at *T* − ~0.3 ms |
| **(c)** audio steps on the slot clock, with (b) | **~8.6 ms** | the two waits merge: 8.3 + 0.3 |

**(a) A tighter latch margin.** *L* is the render's measured worst case, plus the encode, plus jitter. At 64 LEDs the render is 0.4–1.4 ms on the S3 and ~2 ms on the nRF52840 (30 µs/LED). Measure first (First steps, 1). If a slot is ever missed, the counter shows it.

**(b) A late hit layer.** This is the late-latch and time-warp idea from VR (Carmack, "Latency mitigation strategies"; post-render warp with late input sampling, Kim et al. 2020).
- Render the frame's body early, with a safe margin.
- About 0.3 ms before the slot, apply a cheap layer from the newest detection: a per-pixel brightness lift or flash envelope, multiplied over the body. At 545 LEDs that is a few tens of µs.
- The generator's full response (particles, ripples) starts in the next frame's body.

The expensive render then gets all the margin it wants, and only the cheap layer has to be late. The cost is design work: each generator's hit response splits into an instant layer and a body. That is a visual decision (`VISUALIZER_GOALS.md`).

**(c) Run the audio steps on the slot clock.** Today a hit waits for the end of its audio step, then separately for the next slot. If each audio step ends just before a latch, those two waits become one:
- the hit waits for the step that ends at *T − L*, which is 8.3 ms on average;
- then it is shown at *T*.

That brings sound-to-light back to today's figure or better, with every frame on the grid. The cost is in the audio pipeline: its steps become 60 Hz instead of 62.5 Hz.
- That means a hop of 266⅔ samples at 16 kHz (267, 267, 266, …). Counting samples, not time, keeps it locked even if the mic's clock and the frame clock differ.
- Everything counted in frames moves: ACF lags, tempo, PLP and the pattern tracker's periods.
- The mel front end contract (`tests/parity/spec/`, `hop_length` 256) is shared with blinky_time's ml-training.

Under this repo's audio rules, it's a change that needs measuring on the corpus before and after, with both detectors. A display at 62.5 Hz would get the same merge with no audio change at all, but the target is 60 Hz.

**Not proposed: showing a predicted hit before it's heard.** The rhythm tracker could pre-render an expected hit. When the hit doesn't come, though, the result is a flash with no drum, a false positive that breaks the pattern.

**Order:** (a) comes with the design. (b) is a generator change that can follow it. (c) is a P1/P2 audio item with its own measurement. Each one keeps every frame on its slot.

**Measured: where a hit's time goes before the renderer shows it (2026-11-30).** `json listener` reports `onsetLatency` for every listener step that fired an onset, since boot. Measured on the box after 5 edm/ tracks (`b211-dev-a3595b9c`); each value is mean / max in ms, over 1385 onset steps on the nRF52840 and 1001 on the ESP32-S3:

| stage | nRF52840 | ESP32-S3 | what it is |
|---|---|---|---|
| `backlogUs`: samples waiting at the update's start | 16.0 / 16.0 | 15.0 / **32.0** | one frame (16 ms of audio); more means a frame waited |
| `prePickUs`: update start → onset decided | **5.3** / 5.9 | **5.8** / 6.5 | the onset STFT (2.4–2.8 ms, `json info` `onsetUs`), then the 256-point FFT and features the picker's gates read, then the pick |
| `postPickUs`: onset decided → renderer can see it | 1.5 / 4.9 | 1.4 / 4.6 | the rest of the update (ACF slice, PLP, pattern) and the publish |
| `toRenderUs`: visible → renderer reads it | 1.2 / 2.0 | 1.5 / 3.8 | nRF52840: the loop's `vTaskDelay(1)` before rendering; S3: the render loop's tick |

**What follows, by mean time saved:**
1. **S3: a DMA block the size of the frame.**
   - The S3's I2S DMA delivers 240 samples every 15 ms (6 buffers), but a frame is 256 samples. So a frame's last sample usually waits in a block that isn't complete: 0–14 ms, about 7 ms on average, since gcd(256, 240) = 16 samples = 1 ms.
   - The listener also polls every 4 ms (`kStepSleepMs`).
   - The nRF52840's PDM library delivers 256-sample blocks, which is why its backlog is exactly one frame.
   - **The fix:** 256-sample (or 128) DMA buffers, and a listener woken by the DMA's receive callback instead of polling. That's about 7–9 ms mean on the S3 alone. The samples are the same, so it isn't an algorithm change.
2. **S3: a faster FFT.** The S3 uses ArduinoFFT where the nRF52840 uses CMSIS (`ESP32_REFACTOR_PLAN.md`), yet its pre-pick time is longer despite a faster core. ESP-DSP's FFT is Espressif's tuned one, and it would cut part of the 5.8 ms. It changes numerics, so the corpus gate must cover the S3 first (a known gap).
3. **Hand the onset over at the pick (early hand-off):** 1.4–1.5 ms mean, up to ~5 ms when an ACF slice follows. It's most useful inside the 60 fps design, where the late latch reads it. It is scheduling, not detection logic.
4. **nRF52840: render before the loop's yield:** ~1 ms. The 60 fps design's renderer task replaces this anyway.
5. **Audio steps on the slot clock (c, above):** ~8 ms mean, the largest structural item. It is an audio-pipeline change with its own measurement.

The pick's own compute (pre-pick) is the analysis itself. It shrinks only with a faster FFT or less feature work before the gates.

## What changes in the checks

The frame clock makes smoothness a counted, yes-or-no property:
- **`frames_late`,** the new blocking strict rule: zero late frames over every run. It replaces `fps ≥ 60` and `frame_time ≤ 50 ms` as the smoothness gate, because a long frame is now only bad if it misses its slot.
- **Presentation interval:** every presentation is timestamped. The nRF52840 can use a PPI fork to a TIMER capture, or the RTC counter read at `SEQSTARTED`; the S3 uses the interrupt's own timestamp.
  - `json frametime` reports the presentation intervals: their mean must be 16.667 ms, and their spread one RTC tick on the nRF52840, tens of µs on the S3.
  - `ledFps` must read 60.0.
- **Render headroom:** the worst render time against *L*, per device and LED count. This is the S3's Gate 1, restated: 60 fps with zero late frames at the largest planned LED count.
- **The camera** can confirm the 16.7 ms cadence from outside, as a secondary review.

## Limits at exactly 60 fps

- **LEDs per wire:** (16.667 − 0.3) ms / 30 µs = **545 LEDs per strand.** The 1024-LED matrices need at least two strands driven in parallel (`CompositeLedStrip`; the nRF52840 has 4 PWMs, the S3 4 RMT TX channels), and both start on the same compare.
- **Render time:** at ~30 µs/LED on the nRF52840 (`HARDWARE.md`), 420 LEDs take ~12.6 ms. That leaves the audio side little time in each 16.7 ms slot, so the nRF52840's LED ceiling at 60 fps with audio has to be measured, not assumed. The S3 renders on its own core.
- **Flash writes on the S3** stop both cores' caches. A task that isn't in IRAM can't run during the write, so a frame due then can be late. Settings saves go through the config writer task, and they should be timed to start just after a presentation. Erases at boot, as on the nRF52840's settings journal, keep the writes short. OTA frame drops are already accepted (owner, 2026-11-29); they would now be counted.

## Considered and not proposed

- **Pacing the free-running loop with `vTaskDelayUntil` on the tick.** The tick is 1024 Hz on the nRF52840 (`configTICK_RATE_HZ`) and 1 kHz on the S3. Slots would alternate 16/17 ms, and a long audio step would still delay a frame.
- **Pacing the loop on the LED wire** (the open S3 decision). It removes the tick rounding, but it paces at the wire's rate (~433 Hz at 64 LEDs), not at 60 Hz, and it still lets the loop's work decide when a frame is late.
- **A higher output rate with interpolation and temporal dithering** (Fadecandy). Its smooth fades rely on a ~400 Hz output to dither between frames. At exactly 60 Hz, dithering would flicker, so low-brightness steps stay a gamma and palette matter.
- **Fixed timestep with interpolation** (Fiedler's accumulator). It's needed only when the simulation and display rates differ; here both are 60 Hz.

## First steps, when this becomes a plan

1. **Measure first.** Take the render worst case and spread per generator at 64 and 384 LEDs on both chips, to choose *L*. On the S3, also measure the GPTimer-to-wire jitter.
2. **S3 first:** it already has a renderer of its own on core 1. Add the GPTimer frame clock, wake the renderer at *T − L*, start the wire on the clock, use dt = 1/60, and add `framesLate`.
3. **Then the nRF52840:** RTC2 and the PPI-started PWM, and the renderer as a task above audio, with the AudioBus between them.
4. **Then the checks:** `frames_late` as a strict rule, with readiness as usual.

## Sources

- Glenn Fiedler, [Fix Your Timestep!](https://gafferongames.com/post/fix_your_timestep/): a fixed dt for a reproducible, stable simulation, and interpolation only when the simulation rate differs from the display rate.
- Android, [Frame Pacing library](https://developer.android.com/games/sdk/frame-pacing) and [frame pacing overview](https://source.android.com/docs/core/graphics/frame-pacing): short-then-long frames read as stutter, and presentation timestamps keep frames from showing early.
- D. Klein, J. Spjut, B. Boudaoud, J. Kim, [Variable Frame Timing Affects Perception of Smoothness in First-Person Gaming](https://research.nvidia.com/publication/2024-08_variable-frame-timing-affects-perception-smoothness-first-person-gaming) (IEEE CoG 2024; [arXiv](https://arxiv.org/abs/2306.01691)): 12 ms swings in frame time lower perceived smoothness, 4 ms swings much less.
- Nordic, [nRF52840 PWM](https://docs.nordicsemi.com/r/bundle/ps_nrf52840/page/pwm.html) (`TASKS_SEQSTART`), and the S140 7.3.0 `nrf_soc.h` (PPI channels 17–31 and groups 4–5 reserved with the SoftDevice on). Seeeduino nRF52 core: `USE_LFXO` in every XIAO nRF52840 variant; FreeRTOS on RTC1 at 1024 Hz (checked in 1.1.12; the build pins 1.1.10).
- Espressif, ESP32-S3 [GPTimer](https://docs.espressif.com/projects/esp-idf/en/v5.4.1/esp32s3/api-reference/peripherals/gptimer.html) and [RMT](https://docs.espressif.com/projects/esp-idf/en/v5.3/esp32s3/api-reference/peripherals/rmt.html) ("IRAM Safe" in both).
- John Carmack, [Latency mitigation strategies](https://danluu.com/latency-mitigation/) (2013; archived), and J. Kim et al., [Post-Render Warp with Late Input Sampling Improves Aiming Under High Latency Conditions](https://research.nvidia.com/publication/2020-07_post-render-warp-late-input-sampling-improves-aiming-under-high-latency) (HPG 2020): sample input as late as possible, render early and correct late.
- [Fadecandy](https://github.com/scanlime/fadecandy): keyframe interpolation and temporal dithering need a ~400 Hz hardware frame rate.
- WLED [#4244](https://github.com/wled/WLED/pull/4244): WLED paces frames to a target rate in `strip.service()`, separately from the rate it measures in `strip.show()`.
