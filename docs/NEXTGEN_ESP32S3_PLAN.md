# Next-gen fixtures: XIAO ESP32-S3 Sense, dual-core

**Status (2026-11-30):** the ESP32-S3 builds, runs the dual-core split on a 60 fps hardware frame clock (#187), takes signed OTA (`docs/ESP32S3_OTA.md`) and is hardware-tested on the box alongside the nRF52840. Still ahead: render isolation at the largest planned LED count (met at 64 LEDs), the flash-write stall work (low priority: frames dropping during an OTA is accepted for now) and the NN investigation. Decided 2026-10-15. The current fleet stays on the XIAO nRF52840 (Sense and Sense Plus); nothing here changes deployed devices. The next generation of fixtures is built on the XIAO ESP32-S3 Sense. Owner priority P3 (2026-11-23): ESP32-S3 dual-core, and NN feasibility there.

**The onset NN is shelved on the current fleet.** On the nRF52840 it at best ties SuperFlux on the drum metrics, and a tie goes to flux. Whether a drum-hit NN earns its place on the S3 (its CPU and PSRAM headroom, every-frame inference, beating SuperFlux on kick/snare recall, on-drum share and `repS`) is the P3 investigation. The plan below assumes an NN listener; if the investigation says no, the listener core runs SuperFlux and the architecture is unchanged.

## Why

1. **Visuals come first.** Smooth LED output matters more than audio. On the nRF52840 a single 64 MHz core runs rendering, LED output, BLE and the whole audio pipeline. Audio work (FFT, mel, onset NN, tempo/phase) competes with rendering for the same core. The NN is already skipped on catch-up frames (#165) and stream formatting can stall the loop (#23).
2. **Every unit is fully independent.** Each fixture has its own listener and its own analysis and works alone. Fleet features (broadcast commands, gossip ACK, shared timing) are a bonus layered on top, never a dependency.
3. **The fixtures are being rebuilt anyway.** Any physical change dwarfs firmware cost, so the platform can change now at no extra hardware cost.

## Architecture: one board, two cores

```
Core 1 (APP_CPU): renderer             Core 0 (PRO_CPU): listener
  Arduino loop(): generators /           PDM mic (I2S-PDM DMA)
  effects / pipeline                     FFT -> mel -> onset NN (every frame)
  LED output (RMT, transmit task)        tempo, phase, PLP pattern
  serial console, NUS lines              NimBLE host + BT controller (ESP-IDF's)
  reads latest AudioControl ------<----- publishes AudioControl per step
```

**Status (2026-11-29):** the split is on (refactor PR 13, #156, built it; the S3 profile switched to it after). Measured on the box it renders 2.3x faster than single-core at a fifth of the jitter, and 12x faster with the listener loaded; what looked like core 0's load slowing core 1 was the loop's tick-timed sleep and the hardware RNG, both fixed (#167, #166): with the listener on, the renderer now runs at 98 % of the audio-disabled rate. The numbers: `docs/ESP32_REFACTOR_PLAN.md`, "Dual-core split: bench results" and "Dual-core split: render isolation". The cores are target options (`BLINKY_CORE_RENDER`, `BLINKY_CORE_AUDIO`, `BLINKY_AUDIO_MODE` in `tools/targets/esp32s3.json`; `docs/ESP32_REFACTOR_PLAN.md`, "Task table"). The owner's default: the renderer on core 1, where arduino-esp32 runs `loop()` (`LoopCore=1`), and the listener on core 0, which it shares with the NimBLE host and the BT controller (arduino-esp32 pins both there); they outrank it, so BLE always preempts the listener.

- **Renderer has priority by construction.** It owns its core and never waits on audio. The LED bit timing is done in hardware (RMT/I2S DMA), so a busy core can't corrupt frames.
### Measured load and the listener's budget (2026-11-30)

Measured on the box's S3 (64 LEDs, the 60 fps frame clock, #187) with `json info` `cpuLoad` / `taskCpu` (#188), calibrated against a known load (`listener burn`: +6.25 % of core 0 per extra ms a frame, measured 6.05–6.8 %):

| | core 0 (listener) | core 1 (renderer) |
|---|---|---|
| load | 27 %, every generator | 5–12 % (Fire the heaviest, 2.8 ms max render) |
| per frame | 4.4 ms of 16 ms: mic 0.3, spectral front end 2.8 (FFT + mel 1.4, onset 1.4), tempo slice 0.9, buffers and publish 0.3 (`json info` micUs, spectralUs, onsetUs, acfSliceUs, frameUs, updateUs, #190) | ~1.5 ms of 16.7 ms |
| ceiling | ~11 ms more a frame; ~12 ms more overran the mic DMA, and a core held busy past the 5 s task watchdog reset the chip | ~88 % free |

Tempo tracking stays on core 0 with the listener: the sliding-window ACF spreads each decision over its 100 ms cycle, so it costs ~0.9 ms a frame (3 ms peaks) and leaves core 1 to the frame clock alone. The budget for an onset NN is ~7 ms a frame (core 0 under ~75 %): about 0.9 M int8 MACs at ESP-NN speed, ~4x the shelved model.

The listener sheds load instead of overrunning (`core/audio/LoadGovernor.h`, #190): above 75 % of the frame or on a growing backlog it runs the expensive per-frame work (the NN) on every other frame, then halves the tempo decision rate, then drops the expensive work and yields a tick a step so core 0's idle task always runs. The mic, the spectral front end and onset detection's cheap path are never shed. `json listener` `gov` reports it; `listener gov off` pins it for measurements. Measured: a 14 ms burn a frame runs at level 2 with no overruns, where it used to reset the chip.

- **Listener runs on the audio clock.** It is a task pinned to the other core and processes every frame, with no catch-up skipping. Its CPU and PSRAM budget allow a larger onset model than the nRF52 can run.
- **Handoff, part 1: a snapshot for the continuous fields.** These are `energy`, `pulse`, `phase`, `plpPulse`, `rhythmStrength` and `onsetDensity`. The listener publishes them each frame through a seqlock or double buffer, with a publish timestamp.
  - The renderer makes a **bounded** number of read attempts, for example 3.
  - If it can't get a consistent copy (the writer is mid-publish or stalled), it reuses its last complete snapshot. It never spins waiting for the writer.
  - Neither side ever blocks the other.
- **Handoff, part 2: events delivered as counters, not as values in the snapshot.** `onset` and `beatCount` are one-shot events. `AudioControl.h` promises exactly one non-zero `onset` per hit, and `Water` edge-triggers on every non-zero read.
  - With a latest-only snapshot on two independent clocks, a slower renderer misses an onset that a newer frame overwrote, and a faster one reads the same onset twice.
  - So the listener keeps monotonic event counters instead: `onsetSeq`, plus the strength of the newest onset, and `beatCount`, which already is one.
  - The renderer remembers the last value it consumed and synthesises one `onset` per draw when the counter has advanced.
  - When several onsets landed between two draws, it emits one onset with the **maximum** strength and records the count. That matches the existing one-event-per-update contract, and the generators' own cooldowns would merge them anyway.
  - Counters are 32-bit and compared with wrap-safe subtraction, so there is no queue and nothing can overflow.
- **Graceful degradation.** The renderer checks the snapshot's age. If no fresh frame has arrived within a timeout (for example 200 ms), or the listener reports no rhythm, it runs organic mode. A frozen or absent audio core must never freeze the visuals.

### The contract stays the same

`AudioControl` (`blinky-things/audio/AudioControl.h`) is the interface between analysis and visuals: `energy`, `level`, `pulse`, `onset`, `phase`, `beatCount`, `plpPulse`, `rhythmStrength`, `onsetDensity`. Generators keep consuming it unchanged. What runs underneath is free to change: the model, the features, even a different listener entirely.

## What carries over

- **Phase A, done (#50):** the current tree builds for the XIAO ESP32-S3 under a pinned toolchain. That toolchain is `tools/targets/esp32s3.json`: arduino-esp32 `3.3.12`, NimBLE-Arduino `2.5.2`, OPI PSRAM, and the `default_8MB` partitions (two OTA app slots, chosen now so OTA won't need a repartition). CI compiles it (`Compile Firmware (ESP32-S3)`), and every staging build and candidate carries `blinky-things-b<N>-esp32s3.bin` (the full flash image at `0x0`) and `.app.bin` (`docs/RELEASE_PROCESS.md`, "The ESP32-S3 image"). Phase A ran single-core (renderer and audio in the normal loop, as on the nRF52840); the split replaced that in #158. The nRF52840 build is unchanged (its fingerprint image is byte-identical). What the S3 has in place of the nRF52840's platform code:
  - **LEDs:** `Esp32RmtLedStrip` (RMT; DMA on the one channel that has it). `show()` hands off and never waits, with the same staged-frame / latest-wins contract and `ledFps` / `ledSuperseded` / `ledTxStackFree` as `Nrf52PwmLedStrip`. `ledPin` is a GPIO number (D0 = GPIO1).
  - **Settings and device config:** NVS (`Preferences`, namespace `blinky`), the same `ConfigData` and the same `device upload` JSON. Saves are synchronous NVS writes; whether they hitch a frame is part of the flash-write stall work below.
  - **Serial output:** the `SerialOut` ring and low-priority drain task (#23 / fw#85) on HWCDC. Without it, HWCDC's write waits up to ~2 s for a host that isn't reading.
  - **Watchdog and crash loops:** the task watchdog (15 s, a panic on timeout) with an RTC no-init boot counter. After 3 failed boots the chip parks in ROM download mode. The `RebootFrequencyCounter` lives in NVS (`blinkyboot`) and quarantines the device config after 5 fault resets. `json info` `resetReason` uses the nRF52840's RESETREAS bits, which fold every watchdog into one bit. `crash` answers with this boot's `esp_reset_reason()` and the last panic's record from the core dump partition (panic reason, task, PC, backtrace, the crashed build's ELF SHA prefix); the record survives app flashes until the next panic.
  - **`json info`:** the same fields as the nRF52840, the stack, heap and `streamDropped` ones included (except `recStackFree`, since record mode is nRF52840-only), with `platform: "esp32s3"`.
  - **BLE:** NUS lines run on the loop task (the queue BleNus got in #173). The advertised name follows the nRF52840's `Blinky-<deviceId>-<sn2>` scheme. The NimBLE host task only sets state and counters; connects, disconnects and cut RX lines are logged from the loop through `SerialOut`. Nothing is lost silently: TX ring overflow (`tx_dropped`), refused notifications (`notify_failed`, retried) and cut RX bytes show in `ble`. TX output is discarded while no central is connected, and sent only once it subscribes, as on the nRF52840.
  - **No fleet broadcast.** The March 2026 `BleAdvertiser` replaced the advertising data (dropping the NUS UUID and name), held the loop ~150 ms per `ble broadcast`, and stopped advertising until the next disconnect. It is removed; `ble broadcast` answers with an error until fleet broadcast is redesigned (the S3 has no fleet scanner either).
  - **Mic:** `Esp32PdmMic` (I2S PDM RX, GPIO42/41 on the Sense board), the March 2026 code. I2S DMA queue overflows (the loop fell behind by more than the DMA ring) count into `json info` `audioOverruns` / `audioSamplesLost` with the FFT-ring overruns. `mic raw` reports the raw sample statistics (before the DC blocker and the gain) since the last call. The PCM's DC offset is removed before the software gain (#108). That gain is unity (0 dB): at unity the S3 reads within 2 dB of the nRF52840 for the same sound, where the old 30 dB read 28-32 dB hotter and clipped loud sound (`hal/PlatformConstants.h`).
  - **Removed:** the unsigned network firmware paths (the ArduinoOTA listener with a shared password, and `wifi ota <url>`). Only signed, released firmware reaches a device; signed S3 OTA is `docs/ESP32S3_OTA.md`.
  - **Wi-Fi is off.** The March 2026 Wi-Fi TCP command server (mDNS-advertised, started once `wifi ssid` / `wifi pass` were set) handed the full console to anyone on the network, unauthenticated. It is removed from the build with its credential commands (`WifiManager`, `WifiCommandServer`); `wifi` now answers with an error, and nothing initialises the radio, so BLE is the only radio on. A real, authenticated network design comes later, as its own plan; until then nothing may start a network listener.
  - **Verified on hardware:** the box flashes its S3 (blinky-server's esptool path; signed OTA proven too), and the hardware checks (mic, LEDs, BLE, response) run on it with the nRF52840.
- **Portable code:** generators, effects, render pipeline, `AudioTracker`, `SharedSpectralAnalysis` (ESP-DSP's FFT in place of CMSIS since #184), `FrameOnsetNN` (TFLite Micro, using ESP-NN kernels), and the settings/config storage logic.
- **Tooling:** the `tests/tracker` harness and corpus gate are platform-independent, and the validation corpus stays `corpus/edm/` (CLAUDE.md).
- **Release discipline:** the same channels apply (stable / candidate / dev, `docs/RELEASE_PROCESS.md`). The S3 image ships in every candidate. It isn't gated or promoted on its own, and it is signed for OTA with the nRF52840 pair, under the same gate and key (`docs/ESP32S3_OTA.md`).

## Known risks (from the March 2026 cut and since)

| Risk | Notes / mitigation |
|---|---|
| Antenna / RF | Reported in the earlier ESP32-S3 work. Check fixture layout and enclosure early, with BLE range measured inside a built fixture. |
| Sense pin conflicts | On the Sense, the PDM mic shares pins with JTAG/other functions. Fix the pin map before the PCB/fixture layout. |
| Mic calibration | Different mic and gain path. **Mic-level** calibration (hardware gain, levels, normalizer thresholds, noise floor) is redone from scratch for the new mic; don't copy nRF52 values. **End-to-end quality** (the drum metrics and `repS` on `corpus/edm/`, and the tracker metrics) is measured against the same ground truth, so it *is* compared with the nRF52 fleet. That comparison is bench gate 3. |
| Power | Tens of mA active with radio, against a few mA on the nRF52840. Size battery fixtures for it, and measure under real LED and audio load. |
| Flash writes stall both cores | **Unresolved; low priority (owner, 2026-11-29): frames dropping only during an OTA update is accepted for now; investigate later, and before fixtures if settings saves hitch too.** During an ESP-IDF flash erase or write (settings save, OTA), the normal flash path disables the cache and parks the other core. Ordinary tasks on *both* cores are suspended, including IRAM-resident ones, so IRAM placement alone doesn't prevent a render hitch. Options to evaluate on the bench: flash auto-suspend (`CONFIG_SPI_FLASH_AUTO_SUSPEND`) on a flash chip that supports it; LED DMA fed from internal-RAM frame buffers, so output continues while rendering pauses; and scheduling flash writes so they can't overlap visible animation (deferred saves, OTA only in a maintenance state). Any ISR that may run with the cache disabled must keep all its code **and data** in internal RAM. Same class of problem as #191 on the nRF52. |
| Recovery path | The ROM bootloader can't be bricked (BOOT + USB always works), which is better than the nRF52. But there is no equivalent of the nRF52's BLE-DFU path for sealed fixtures: design OTA (dual app partitions with rollback) before sealing anything. |
| Platform split | Two fleets during the transition. Keep `AudioControl` and the fleet protocol identical on both so the server and console treat them the same. |

## Bench gates before building fixtures

1. **Render isolation.** With the listener running at full load, render fps and frame-time jitter on the largest planned LED count match a build with audio disabled.
2. **Every-frame inference** (if the P3 investigation keeps the NN). The onset NN runs on 100 % of frames at 62.5 Hz, with core-1 headroom recorded.
3. **Audio quality.** Kick/snare recall, on-drum share and `repS` on `corpus/edm/` meet or beat the current nRF52 fleet, measured on the new mic.
4. **Robustness.**
   - Settings save and OTA cause no visible render hitch, using whichever flash-concurrency design the bench work picks (see the risks table).
   - A deliberately crashed or stalled listener, including one stalled mid-publish, leaves the visuals running in organic mode.
   - Onsets are neither lost nor doubled when render fps and audio frame rate differ.
5. **Power.** Measured current under typical and worst-case load, against the fixture battery budget.
6. **Recovery drill.** Interrupted OTA → rollback → re-flash, with the fixture sealed.

## Open questions

- LED driver choice: RMT versus I2S-parallel DMA, given the number of strands and LEDs per fixture.
- Whether an NN beats SuperFlux on drum hits at all on the S3 (P3), and whether to retrain for the new mic or fine-tune. How large a model the listener can afford is measured: ~7 ms a frame (above). Before training, the training corpus's drum labels are being refined with what the owner's reviews of the 18 test tracks showed (blinky-corpus `docs/DRUM_LABEL_FINDINGS.md`).
- Fleet transport on ESP32-S3: BLE only, or Wi-Fi/ESP-NOW too: see "Wi-Fi (roadmap)" below.
- When to retire the nRF52 fleet, and whether mixed fleets need any protocol changes.

## Wi-Fi (roadmap, low priority)

Owner, 2026-11-29: every S3 chip has an antenna, and we should use it as well as we can. It starts with **research and planning, not code**: no Wi-Fi development until a plan here is agreed. It's low priority (after the split, signed OTA and render isolation).

The research covers:
- **What it's for.** Fleet sync and control (ESP-NOW or Wi-Fi between fixtures, timing shared across a fleet), faster OTA than BLE, telemetry to blinky-server, and a single-device page. Rank them by value.
- **Security.** Nothing on the network without authentication (the removed command server, "Wi-Fi is off" above). Only signed firmware is accepted over any link. Credentials are provisioned without exposing them.
- **Cost on the device.** The radio shares core 0 with the listener and NimBLE, the Wi-Fi/BLE coexistence arbiter, RAM and PSRAM, power against the fixture battery budget, and flash-write stalls during OTA.
- **Published references first.** ESP-IDF Wi-Fi, ESP-NOW, coexistence and provisioning docs, plus prior art for LED fleet sync.

Output: a plan section in this file (transport, security model, the work in PR-sized steps, and the bench gates for each). Until then BLE stays the only radio, and nothing may start a network listener.

## Multi-platform code

Moved from `docs/DEVELOPMENT.md`. One codebase builds for the XIAO nRF52840 Sense (and Sense Plus) and the XIAO ESP32-S3 Sense. CI builds both: `Compile Firmware` on every PR and `Compile Firmware (ESP32-S3)` on every PR that changes a path in `tools/firmware_paths.json`, both images in every staging build and candidate, with a fingerprint for each (`Firmware fingerprint (nRF52840)`, `Firmware fingerprint (ESP32-S3)`), and the PR status `Firmware image vs base` says whether a change touched either image. How the shared code, the HAL and the build are being reorganised, PR by PR: `docs/ESP32_REFACTOR_PLAN.md`.

### Platform Detection

`hal/Platform.h` is the one place that selects the platform:

```cpp
#if defined(CONFIG_IDF_TARGET_ESP32S3) || \
    defined(ARDUINO_SEEED_XIAO_ESP32S3) || defined(ARDUINO_XIAO_ESP32S3)
  #define BLINKY_PLATFORM_ESP32S3 1
#elif defined(ESP32)
  #define BLINKY_PLATFORM_ESP32S3 1
#elif defined(ARDUINO_ARCH_NRF52) || defined(NRF52) || defined(NRF52840_XXAA)
  #define BLINKY_PLATFORM_NRF52840 1
#else
  #error "Unsupported platform. Add detection to hal/Platform.h"
#endif
```

**Rules:**
- Never test the core's macros (`ARDUINO_ARCH_*`, `ESP32`, `NRF52`, `NRF52840_XXAA`) outside `Platform.h`
- Always use `BLINKY_PLATFORM_*`, and include `hal/Platform.h` in every file that does: a file that tests `BLINKY_PLATFORM_*` without it compiles as neither platform
- Code that is the same on both platforms is written once, outside any platform branch
- Add new platforms to `Platform.h` first, then implement HAL

### Platform Detection Macros Reference

| Core | Key Macros Defined |
|------|--------------------|
| Seeeduino nRF52 (`Seeeduino:nrf52`, Adafruit-based) | `ARDUINO_ARCH_NRF52`, `NRF52`, `NRF52840_XXAA` |
| arduino-esp32 | `ESP32`, `ARDUINO_ARCH_ESP32`, `ARDUINO_XIAO_ESP32S3` (board) |

Note: `ARDUINO_ARCH_*` macros come from `platform.txt` as `-DARDUINO_ARCH_{build.arch}`. They are only present when that core is installed and selected. The mbed core (`Seeeduino:mbed`) is not supported (`docs/BUILD_GUIDE.md`). Host builds (tests, simulator) pass `-DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840`.

### Adding Platform-Specific Code

**Preferred pattern — HAL interface + per-platform implementation:**

```
hal/
├── interfaces/IPdmMic.h        ← abstract interface (no platform code)
├── hardware/Nrf52PdmMic.h/cpp  ← nRF52840 implementation
├── hardware/Esp32PdmMic.h/cpp  ← ESP32-S3 implementation
└── DefaultHal.h                ← factory: returns correct impl at compile time
```

The `DefaultHal.h` factory pattern: the platform picks the type, the factory is written once:
```cpp
#ifdef BLINKY_PLATFORM_NRF52840
  using PlatformPdmMic = Nrf52PdmMic;
#elif defined(BLINKY_PLATFORM_ESP32S3)
  using PlatformPdmMic = Esp32PdmMic;
#endif
inline PlatformPdmMic& pdm() { static PlatformPdmMic i; return i; }
```

**Guard .cpp files at the file level:**
```cpp
// Nrf52PdmMic.cpp
#include "hal/Platform.h"
#ifdef BLINKY_PLATFORM_NRF52840
#include <PDM.h>
// ... all nRF52-specific implementation ...
#endif
```

This prevents the ESP32 toolchain from seeing `PDM.h` (which doesn't exist on ESP32).

### Key Platform Differences

| Feature | nRF52840 | ESP32-S3 |
|---------|----------|----------|
| PDM mic | Hardware PDM interrupt → `onReceive()` callback | I2S peripheral, polling via `poll()` in `AdaptiveMic::update()` |
| Flash storage | settings journal + `InternalFileSystem` | `Preferences` (NVS key-value store) |
| Battery monitor | GPIO + ADC divider circuit | Not available — all pins set to -1 |
| Compile output | `.hex` → `.uf2` via `uf2conv.py` | `.ino.merged.bin` (full flash image, `0x0`) and `.ino.bin` (app, `0x10000`); flashed with esptool, no UF2 |
| LED pin numbers | Arduino pin numbers (D0..D10) | GPIO numbers (D0 = GPIO1) |

### Common Pitfalls

**Library not available on target platform**
Symptom: `fatal error: PDM.h: No such file or directory` when compiling for ESP32.
Fix: Guard the `#include` and the `.cpp` file with `#ifdef BLINKY_PLATFORM_NRF52840`.

**Library .cpp files cannot be gated from the sketch**
Arduino compiles library `.cpp` files independently — sketch-level `#define` values do not propagate. Always put platform guards inside the library `.cpp` file itself (or in its header).

**Struct layout differs across platforms**
The nRF52 (ARM Cortex-M4) and ESP32-S3 (Xtensa LX7) compilers may pad structs differently. `ConfigStorage` stores structs to flash — if struct layout diverges between platforms, the stored data becomes unreadable. Mitigations:
- Use `__attribute__((packed))` on stored structs
- Use fixed-width types (`uint32_t`, not `int`)
- Validate struct size with `static_assert` (will fail at compile time if padding changed)
- Each platform has a separate NVS namespace / flash region

**Testing a core macro directly**
`ARDUINO_ARCH_NRF52`, `NRF52840_XXAA` and `ESP32` are the core's. Test `BLINKY_PLATFORM_*` instead; detection lives only in `Platform.h`.

### Compiling for Both Platforms

```bash
./scripts/build.sh --no-bump          # nRF52840, inside the pinned toolchain
./scripts/build.sh --target esp32s3 --no-bump  # ESP32-S3, inside its pinned toolchain (.arduino-esp32s3/)
```

Or via Makefile: `make compile-out` and `make esp32-compile`. Don't call `arduino-cli compile` directly: it would bypass the pinned toolchains.
