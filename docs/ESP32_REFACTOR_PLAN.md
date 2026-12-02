# ESP32-S3 / nRF52840 refactor plan

**Status:** approved 2026-11-28. PRs 0–13 done (#106, #109, #110, #117, #123, #127, #128, #130, #132, #134, #136, #146, #148, #156); the S3 profile runs the split since #158. The goal is the dual-core ESP32-S3 (`docs/NEXTGEN_ESP32S3_PLAN.md`) on a codebase where the shared logic is written once and only peripheral code is per platform, without touching the deployed nRF52840 fleet's image until a PR means to.

## Why

- **Copied logic.** The LED drivers share about 60% of their code (pixel and staged buffers, latest-wins, sequence counters, metrics, color order, the transmit task); the sketch builds multi-strand strips twice. The crash-loop logic (`RebootFrequencyCounter`, `SafeBootWatchdog`), the NUS line assembler, command queue and TX ring, `json info` / `MemTelemetry`, and the `ConfigStorage` async writer are each copied or interleaved with `#if`s, when only storage, transport or a register differs.
- **Platform `#if`s against the repo's own rules.** Raw `ARDUINO_ARCH_NRF52`, `ESP32` or `NRF52840_XXAA` instead of `BLINKY_PLATFORM_*`, dead mbed branches, identical code in both branches, and platform branches in application code (`SerialConsole.cpp`, the sketch).
- **A build pipeline with targets scattered through it.** The nRF FQBN is written in three places and there are two nRF compile paths; per-target `if`s in `build.sh`; per-target blocks repeated in each workflow; the packager hard-codes the S3.
- **Shared code that assumes one core.** The S3 already runs NimBLE on its own core, and the dual-core split puts audio on the other: `vTaskSuspendAll` stops only the current core, `SerialOut`'s indices rely on volatile ordering, and the watchdog watches only the loop task.
- **No proof the nRF image is untouched.** One fingerprint covered both images, so an S3-only change looked like an nRF change, and nothing could show before merge that a refactor left the nRF image alone. PR 1 fixes that first, so every later "identical" claim is checked by CI.

## Proposed structure

```
blinky-things/
  core/                      platform-neutral, written once
    led/StagedFrameStrip.h   buffers, latest-wins, metrics, color order; CRTP hooks startWire()/wireDone()
    led/LedFactory.h         single/two-strand construction (replaces both sketch copies)
    boot/BootGuard.h         boot-fail policy over IBootRegs + IWatchdog
    boot/CrashLoopDetector.h fault-reset policy over IPersistentCounter + IResetReason
    comms/NusLink.h          line assembler, SPSC command queue, TX ring, drop counters over INusTransport
    storage/ConfigStore      validation, migration, skip-identical, async writer over IConfigBackend
    diag/DeviceInfo          json info over IPlatformInfo
    rt/Tasks.h, rt/TaskTable.h   task API and the one task table
    audio/AudioBus.h         seqlock snapshot + event counters
  hal/
    interfaces/  + IBootRegs IWatchdog IResetReason IPersistentCounter INusTransport IConfigBackend IPlatformInfo IFft
    nrf52840/    PwmWire, PdmMic, JournalBackend, Gpregret2, Wdt, LittleFsCounter, BluefruitNus, Info, CmsisFft, Tasks
    esp32s3/     RmtWire, PdmMic, NvsBackend, RtcNoInit, TaskWdt, NvsCounter, NimbleNus, Info, Fft, Tasks
    Platform.h   the one place that picks `namespace platform = nrf52840|esp32s3`
```

Hot paths (LED encode, FFT) use static polymorphism (CRTP or `using`), not virtual calls, so the nRF code generated stays close to today's.

## Task table

Done in PR 11: `core/rt/Tasks.h` (the types and `rt::start<Id>()`), `core/rt/TaskTable.h` (the rows), and the platform's mapping in `hal/<platform>/TaskHal.h`.

```cpp
enum class Prio : uint8_t { Background, BelowLoop, Loop, AboveLoop, Listener };  // mapped per platform
enum class CoreRole : uint8_t { Render, Audio, Any };                             // logical, not core numbers
enum class Mode : uint8_t { Task, InlineInLoop };   // InlineInLoop: step() is called from loop()

struct StackBytes { uint16_t nrf52840; uint16_t esp32s3; };   // 0: no such task on that platform
struct TaskSpec { TaskId id; const char* name; StackBytes stack; Prio prio; CoreRole core; Mode mode; };

// core/rt/TaskTable.h: the one place
constexpr TaskSpec kTasks[] = {
  {TaskId::LedTx,        "ledtx", {1024, 3072}, Prio::AboveLoop,  CoreRole::Render, Mode::Task},
  {TaskId::SerialOut,    "sout",  {1536, 3072}, Prio::BelowLoop,  CoreRole::Any,    Mode::Task},
  {TaskId::ConfigWriter, "cfgw",  {4096, 4096}, Prio::Background, CoreRole::Any,    Mode::Task},
  {TaskId::CrashClear,   "rfcc",  {4096, 4096}, Prio::Background, CoreRole::Any,    Mode::Task},
  {TaskId::Record,       "rec",   {3072, 0},    Prio::Loop,       CoreRole::Any,    Mode::Task},
};

rt::start<rt::TaskId::LedTx>(txTaskMain, nullptr, &txTask_);   // the owning module, when it needs the task
```

- **Entry and argument at the call site, not in the row.** Several entries are template members (`StagedFrameStrip<Wire, N>::txTaskMain`, `ConfigStore<Backend, N>::writerMain`), and each module starts its task when it needs it (the first strip's `begin()`, the record command, the 5 min crash-counter clear), so the table holds what the platform decides: name, stack, priority, core and mode. `start()` checks at compile time that the row is a `Task` and has a stack on this platform.
- **Stacks per platform:** the two columns are today's sizes (the nRF52840's were words: 256, 384, 1024, 1024, 768); ESP-IDF's paths need more.
- `platform::TaskHal::coreFor(role)` comes from the target defines `BLINKY_CORE_RENDER` / `BLINKY_CORE_AUDIO` (`tools/targets/esp32s3.json`); `Any` is `tskNO_AFFINITY`. `BLINKY_CORE_RENDER` must equal the loop's core (`ARDUINO_RUNNING_CORE`, the `LoopCore` board option), checked by a `static_assert`, since the renderer is `loop()`.
- **nRF52840:** `xTaskCreate` with today's `TASK_PRIO_*` (Background and BelowLoop `TASK_PRIO_LOWEST`, Loop `TASK_PRIO_LOW`, AboveLoop `TASK_PRIO_NORMAL`); affinity ignored; audio `InlineInLoop`.
- **ESP32-S3, single-core profile:** `BLINKY_CORE_RENDER=1`, `BLINKY_CORE_AUDIO=1`, `LoopCore=1`: `ledtx` pinned to the loop's core, the rest unpinned, as before the table (the S3 profile until #158; now for bench comparison only).
- **ESP32-S3, dual-core profile (PR 13; the S3 profile since #158):** `BLINKY_AUDIO_MODE=Task`, the renderer on core 1 (`BLINKY_CORE_RENDER=1`, `LoopCore=1`, the owner's default) and the listener on core 0 (`BLINKY_CORE_AUDIO=0`), with NimBLE. Both stay target options.

## AudioBus

The handoff between listener and renderer described in `NEXTGEN_ESP32S3_PLAN.md`. Done in PR 12: `core/audio/AudioBus.h`, `core/audio/SettingsMailbox.h`, `core/audio/AudioListener.h` (`audioListener()`, the build's one listener), unit-tested on the host with two threads (`tests/unit/test_audio_bus.cpp`, in the Tracker Harness job).

- **The listener's step:** the settings mailbox, then `AudioTracker::update()`, then the frame to the bus, then the TRANSIENT and NN debug lines. Inline, `loop()` calls it where it called `update()`; as a task (PR 13) the listener task calls it on the audio clock.
- **Snapshot:** the listener publishes `AudioControl` (the continuous fields and `beatCount`), `publishMs`, `onsetSeq`, a ring of the last 8 onset strengths, and the period and pulse time constant, through a seqlock. The frame is copied as relaxed atomic words between the sequence loads and fences (Boehm, "Can seqlocks get along with programming language memory models?", MSPC 2012), so the race is defined behaviour.
- **Bounded read:** the renderer makes at most 3 attempts; if none is consistent, it keeps its last snapshot (counted).
- **Onsets:** one onset per draw when `onsetSeq` has advanced, at the maximum strength over the skipped sequence numbers (counted as merged; beyond the ring, counted with no strength), with wrap-safe 32-bit compares. The tracker lists every onset of an update (`getOnsetsThisUpdate()`, one per frame at most) for the listener to count.
- **Between frames:** the renderer carries the phase along the sample clock (`PhaseClock::outputPhase`, #260) and the pulse envelope's decay from the frame's publish time, as the inline path gets them by reading right after the update.
- **Stale audio:** past 200 ms the renderer runs organic mode: what the tracker outputs in silence (`AudioControl::smolderEnergy`, no pulse, onset, PLP pulse or rhythm), phase and `beatCount` held. Each episode is reported once (`takeStaleChange()`). (No rhythm is already organic mode: the generators blend on `rhythmStrength`.)
- **Inline mode:** with audio inline (the single-core S3; the nRF52840 too until its frame clock made the listener a task below the loop, 2026-12), `AudioBus<false>` is a direct reference to the tracker's `AudioControl`, and `SettingsMailbox<false>` writes and calls at once.
- **Settings mailbox:** the console's writes to the listener's values (the `audio`, `tracker` and `slots` settings: `SettingsRegistry::beginListenerOwned()`) are applied at the listener's frame boundary; a display shows a write still waiting (`peek`), so `set` then `get` reads back what was set. Compound changes (`restore_runtime_settings`, `load`, `reset slots`) run as a call at the frame boundary while the loop waits (250 ms at most; a stalled listener gets an `[ERROR]` and nothing changes), and `save` first waits for the writes before it. A full ring is refused with an error, never dropped.
- **Debug lines:** TRANSIENT and NN lines are the listener's, written into `SerialOut` (mutex-safe; its line-drop counter is now an atomic add). The NN stream therefore goes to USB only, no longer also to BLE NUS.
- **Bench commands** (for the split's gates, safe to ship: runtime only, bounded, off after a reboot): `json frametime` (the render loop's frame interval in us over 5 s: mean, standard deviation, min, max: `core/diag/FrameTiming.h`), `json listener` (the listener's mode, steps and step cost; `onsetLatency`, the onset latency budget: backlog, pre-pick, post-pick, to render, in `LED_FRAME_PACING_RESEARCH_2026_11.md` §6; as a task, the bus counters), `listener burn <us>` (busy-wait for every spectral frame a step processes, at most 14 ms a frame: a stand-in for a heavier listener such as the onset NN, to load it fully).
- **As a task (PR 13):** the listener task steps, then sleeps 4 ms (the mic's DMA delivers 240 samples every 15 ms), so its core's idle task runs; the task watchdog watches it (fed every step), both idle tasks and the loop task. The renderer logs one `[FALLBACK]` line when it enters organic mode for stale audio and an `[INFO]` line when frames come back. `listener stall <ms> [mid]` (at most 5 s; `mid` holds the bus sequence odd) and `listener off|on` exist for bench gates 1 and 4; inline builds refuse them.

## Build target definition

One file per target, `tools/targets/<id>.json` (done in PR 3), replacing `tools/firmware_toolchain.json` and `tools/firmware_toolchain_esp32s3.json`. Everything reads it through `tools/build_targets.py`, which validates it. The shape (`esp32s3.json`, abridged):

```json
{ "id": "esp32s3", "label": "ESP32-S3", "platform_macro": "BLINKY_PLATFORM_ESP32S3",
  "arduino_dir": ".arduino-esp32s3", "arduino_cli": "1.3.1",
  "board_index_url": "...", "core": "esp32:esp32@3.3.12",
  "fqbn": "esp32:esp32:XIAO_ESP32S3",
  "board_options": {"USBMode":"hwcdc","PSRAM":"opi","PartitionScheme":"default_8MB","LoopCore":"1","EventsCore":"1"},
  "libraries": ["Adafruit NeoPixel@1.15.1","arduinoFFT@2.0.4","ArduinoJson@7.4.2","NimBLE-Arduino@2.5.2"],
  "extra_libraries": [], "every_library_used": true,
  "setup_steps": [],
  "build_properties": [],
  "defines": {"BLINKY_CORE_RENDER":1,"BLINKY_CORE_AUDIO":0,"BLINKY_AUDIO_MODE":"Task"},
  "output_dir": "/tmp/blinky-build-esp32s3", "fingerprint_dir": "/tmp/blinky-fingerprint-esp32s3",
  "outputs": {"merged":"blinky-things.ino.merged.bin","app":"blinky-things.ino.bin"},
  "artifacts": [{"name":"blinky-things-b{N}-esp32s3.bin","from":"merged"},{"name":"blinky-things-b{N}-esp32s3.app.bin","from":"app"}],
  "validators": ["esp32s3_image"], "upload": "none", "signed_ota": true,
  "pr_compile": "firmware_change" }
```

The nRF52840 file has `"setup_steps": ["tflite","core_patches"]`, `"build_properties": ["compiler.c.elf.extra_flags=-Wl,--wrap=flash_nrf5x_event_cb"]`, `"extra_libraries": ["Arduino_TensorFlowLite"]` (installed by the tflite step), `"upload": "uf2"` and `"signed_ota": true`. `defines` (passed as `compiler.cpp.extra_flags`, with the OTA bench key when that is on) is empty in the nRF52840 file, so it adds no flag there; the S3 file sets `BLINKY_CORE_RENDER` / `BLINKY_CORE_AUDIO` / `BLINKY_AUDIO_MODE` for the task table (PRs 11 and 13, the split since #158).

- **One script:** `build.sh --target <id>` (`--esp32` stays as an alias), and `setup_toolchain.sh --target <id>` reads the same file. The Makefile calls `build.sh` (`make compile TARGET=<id>`); `in_toolchain.sh`, its only other compile path, is gone. `tools/firmware_toolchain.json` stays as a copy of the nRF52840 pins generated by `build_targets.py sync` (CI checks it), because blinky_time's build service reads it as the toolchain a commit asks for.
- **One CI workflow** (done in PR 4): the reusable `firmware-build.yml`, a matrix from `tools/build_targets.py matrix` (`pr_compile`: `always`, or `firmware_change` to build on a PR only when a firmware path changed), called by PR validation (mode `check`: build, then the release validators), the staging build (`dev`) and the release (`release`). Each leg uploads its build directory with `build.json` (the stamped version and the manifest's toolchain), and the caller packages them. The required checks `Compile Firmware` and `Compile Firmware (ESP32-S3)` stay as PR Validation jobs that report their target's leg (`scripts/ci_build_leg.sh`), since a check from a called workflow is named `<caller> / <job>`.
- **One packager** (done in PR 4): `firmware_release.py package --target <id>=<dir>` reads the target files (outputs, artifact names, validators) and a registry of validators (`nrf52840_hex`: the deploy paths' hex and UF2 checks, deriving the UF2; `esp32s3_image`: the image layout and version, plus the manifest's `esp32s3` block). Manifest and asset names stay byte-for-byte the same, since blinky_time depends on them (`test_package_manifest_contract`). The `--hex` form stays for blinky_time's build service and the fingerprint script.
- **Per-target fingerprints** (done in PR 1): a status per target next to the combined `Firmware fingerprint`, which the box keys on.

## Checking the images

- `scripts/firmware_fingerprint.sh` builds each image with every per-commit field fixed (`build.sh --fingerprint`) and prints a sha256 per target plus the combined one. That build is reproducible byte for byte: CI builds of different commits with the same code post the same fingerprint, so no stripping or normalising is needed.
- `staging-build.yml` posts `Firmware fingerprint` (both images, the formula the box and `release.yml` have always read), `Firmware fingerprint (nRF52840)` (hex + UF2) and `Firmware fingerprint (ESP32-S3)` (the full flash image) on every staging head.
- On every PR, `.github/workflows/firmware-identical.yml` (GitHub-hosted) builds every target's fingerprint at the PR head and at its merge base, in the same directory and toolchains, and posts the verdict on the combined fingerprint, IDENTICAL, CHANGED or UNKNOWN (a build failed), in the description of the status **`Firmware image vs base`**, with the per-target values in the job summary. With no change under `tools/firmware_paths.json` it reports IDENTICAL without building. (Until 2026-11-28 it was `nrf-identical.yml`, the nRF52840 image only, status `nRF52840 image vs base`: the box's ESP32-S3 now counts in the hardware tests, so a change to its image alone must run them.)
- It is information, not a gate: the job and the status always succeed, and the images may change. The box reads the status to skip a PR's hardware test when the images are IDENTICAL; when they changed, the hardware tests run again, on both test chips.

## Phased PRs

Each PR is small; the core-assignment API lands before the dual-core split.

| # | PR | nRF52840 image (parity expected; hardware tests re-run if it changed) |
|---|---|---|
| 0 | Done (#106): the unauthenticated Wi-Fi command server removed | identical |
| 1 | Done (#109): per-target fingerprint statuses; the `nRF52840 image vs base` status; this plan | identical |
| 2 | Done (#110): S3 bug fixes: `ble broadcast` (non-blocking, restores NUS advertising, or removed), `BLINKY_SERIAL` everywhere, count NUS drops and I2S overflow | identical (S3-only) |
| 3 | Done (#117): `tools/targets/*.json` replace the two toolchain pin files; `build.sh --target`; the Makefile goes through it (`in_toolchain.sh` removed) | identical |
| 4 | Done (#123): reusable build workflow + matrix; packager driven by the target files and a validator registry (same manifest); the image status made informational | identical |
| 5 | Done (#127): macro cleanup, `hal/Platform.h` the one place that selects the platform, `BLINKY_PLATFORM_*` only, dead mbed branches deleted, identical branches merged | identical (preprocessor-only) |
| 6 | Done (#128): `core/led/StagedFrameStrip` (CRTP base; the PWM and RMT drivers are wire back ends) + `core/led/LedFactory` | identical where CRTP allows; otherwise same behaviour, gated by `Hardware test (PR)` |
| 7 | Done (#130): `core/boot/BootGuard` / `CrashLoopDetector` over static per-platform back ends (`hal/nrf52840/BootHal.h`, `hal/esp32s3/BootHal.h`; `platform::` from `Platform.h`) | same behaviour + hardware test |
| 8 | Done (#132): `core/comms/NusLink` (CRTP base: line assembler, command queue, TX ring, drop counters, event logs) over the transports `hal/nrf52840/BluefruitNus` and `hal/esp32s3/NimbleNus`; `comms/BleNus.h` names the platform's as `BleNus` | same behaviour + hardware test |
| 9 | Done (#134): `core/diag/DeviceInfo` (the `json info` reply, fields unchanged) + `core/diag/MemTelemetry` over `platform::Info` (`hal/nrf52840/InfoHal.h`, `hal/esp32s3/InfoHal.h`); an odd LED count with `ledPin2` set reports `ledMode: "degraded"` with a `[FALLBACK]` line | same behaviour + hardware test |
| 10 | Done (#136): `core/storage/ConfigStore` (skip-identical + the async writer) under `ConfigStorage` (schema, migration, validation, now platform-free) over `platform::ConfigBackend` (`hal/nrf52840/ConfigBackend`: the settings journal + `/config.bin`; `hal/esp32s3/ConfigBackend`: NVS); on-flash formats unchanged; the S3 gets the async writer (the flash-write stall itself stays out of scope) | same behaviour + hardware test |
| 11 | Done (#146): `core/rt/Tasks.h` + `core/rt/TaskTable.h` over `platform::TaskHal` (`hal/nrf52840/TaskHal.h`, `hal/esp32s3/TaskHal.h`); the 5 tasks (`ledtx`, `sout`, `cfgw`, `rfcc`, `rec`) migrated, nRF priorities and stacks mapped 1:1, S3 pinned as today; `BLINKY_CORE_RENDER` / `BLINKY_CORE_AUDIO` in `esp32s3.json` | same behaviour + hardware test |
| 12 | Done (#148): `core/audio/AudioBus` + `AudioListener` (the listener step) + `SettingsMailbox`, inline everywhere (`BLINKY_AUDIO_MODE=InlineInLoop` in `esp32s3.json`); the `audio` row in the task table; TRANSIENT and NN lines moved to the listener | same behaviour + hardware test (inline: a direct reference; the settings path and the moved lines change code) |
| 13 | Done (#156): the dual-core split, built: the listener task (priority 5, below NimBLE and ESP-IDF on core 0; 4 ms between steps), the task watchdog on it and on both idle tasks, `mic raw` taken at the listener's boundary, `listener stall <ms> [mid]` and `listener off\|on` for the gates. The S3 profile switched to the split afterwards (#158: `BLINKY_AUDIO_MODE=Task`, audio on core 0): it beats single-core everywhere ("Dual-core split: bench results" below) | untouched |

The last column is what each PR expects, not a gate: `Firmware image vs base` (`nRF52840 image vs base` before 2026-11-28) reports what happened, and a changed image means the hardware tests run again. Audio-path PRs (6, 12) also run the corpus gate when they touch the harness's dependencies.

## Dual-core split: bench results (2026-11-29)

Measured on the box's ESP32-S3 (64 LEDs) through blinky-server's command route: `json frametime` over 5 s windows (four per row; jitter = the standard deviation of the frame interval), `json info`, `json listener`. Single-core: `b211-dev-e80e2b98` (step 12 inline). Split: `b211-dev-15ca8c3e` (#156 with `BLINKY_AUDIO_MODE=Task`, render core 1, audio core 0). Room sound only (no stimulus). `listener burn 12000`: 12 ms of busy work per spectral frame on the listener, a stand-in for the onset NN.

| | fps | frame mean | jitter (sd) | frame max | LED fps |
|---|---|---|---|---|---|
| single-core, audio on | 277.9 | 3598 us | 2324 us | 10.3 ms | 273 |
| single-core, listener burn 12 ms/frame | 26.2 | 38152 us | 2248 us | 45.9 ms | 26.5 |
| split, audio on | 645.4 | 1550 us | 465 us | 4.6 ms | 433 |
| split, listener burn 12 ms/frame | 317.3 | 3200 us | 1234 us | 10.9 ms | 313 |
| split, listener off (audio disabled) | 995.1 | 1005 us | 222 us | 2.2 ms | 435 |

- **Gate 1 (render isolation): at 64 LEDs, met for a listener within its frame budget since #167 and #166 (below).** These numbers are from before them. With audio on, the split rendered at 65 % of the audio-disabled rate with twice its jitter. Under the 12 ms burn it rendered at 32 % with 5.6 times the jitter, and the LEDs dropped from 433 to 313 fps. The split is still far ahead of single-core (2.3x the fps at a fifth of the jitter; 12x the fps under the burn). The cause turned out not to be the cores sharing hardware: see "Dual-core split: render isolation".
- **Gate 4 (robustness), the measurable parts: met.**
  - A 1.5 s listener stall (`listener stall 1500`) and one held mid-publish (`listener stall 1500 mid`: 1443 reads found the sequence odd and kept the last frame) each entered organic mode once (`staleEpisodes` +1) and came back; the frame-time windows over them stayed at 736-739 fps with a 3.1 ms worst frame.
  - Onsets: over the whole split run (renderer ~645 fps, listener ~140 steps/s on the 62.5 Hz frame clock), `onsetSeq` 218, consumed 218, delivered 217 (plus the one before the renderer's first frame), merged 0: each onset delivered once, none lost or doubled. A renderer slower than the audio frames (merging) is covered by the host test (`tests/unit/test_audio_bus.cpp`, 30 Hz renderer).
  - Settings save: no hitch in either profile (worst frame over the save 10.3 ms single-core vs 10.3 ms without; 2.5 ms split vs 4.5 ms without). OTA wasn't built on the S3 then; under signed OTA since, frames drop during the flash writes, accepted for now (`docs/ESP32S3_OTA.md`, "Bench test").
- **Other:** the split boots and passes the box's hardware checks (resetReason 0, BLE stack up, mic, response); the listener task's stack keeps 4420 of 8192 bytes free; `audioOverruns` doesn't grow with the listener running (it grows while it's off or stalled, as expected).
- **On (2026-11-29, #158).** The S3 profile runs the split.

## Dual-core split: render isolation (2026-11-29)

**Cause:** not contention between the cores. Two things made the renderer on core 1 slower or more jittery while the listener worked on core 0, and neither is a hardware coupling:

1. **The loop's sleep, `vTaskDelay(1)`, waited for core 0's tick.** In ESP-IDF's FreeRTOS only core 0's tick wakes delayed tasks. For a task pinned to core 1 it only sets a pending yield (`xYieldPending[1]` in `xTaskIncrementTick`, `tasks.c`), and core 1 acts on that at its own tick. ESP-IDF starts core 1's tick half a period after core 0's (`port_systick.c`). So the loop woke 0.5 ms after core 0's tick, and a frame with more than 0.5 ms of work slept a whole extra tick: frames of 1 ms or 2 ms by a few hundred µs of work. Audio-reactive visuals cost more than organic mode (render 420 vs 290 µs a frame), so with the listener on about half the frames took 2 ms. That is the whole drop from ~1000 to ~650 fps, and the jitter. **Fix, #167:** a tick hook on the loop's core notifies the loop (`hal/esp32s3/LoopTick.h`). The loop still blocks every frame for at most one tick, so the idle task runs for the task watchdog, but it now gets the whole tick for its work. The nRF52840 keeps `vTaskDelay(1)`.
2. **Arduino's `random()` waited on the hardware RNG.** Until `randomSeed()` is called it calls `esp_random()`, which on the S3 spaces reads 1778 APB cycles (~22 µs) apart (`hw_random.c`). The particle generators call it per particle per frame (`ParticleGenerator::stochasticRound`), so with particles alive the renderer waited ~1.3 ms a frame. **Fix, #166:** seed the software generator once in `setup()` (S3 only).

**The suspects, measured one at a time** (box S3, 64 LEDs, Fire, room sound; bench builds off `staging` with `listener burn <us> <kind>`, per-section loop timing and per-task CPU from FreeRTOS run-time stats; not merged):

| Suspect | How | Result |
|---|---|---|
| Shared cache, memory or peripheral bus | 12 ms/frame burn as a `micros()` loop, a cycle-counter loop in flash, the same in IRAM, IRAM reading/writing 16 KB of internal RAM, 256 KB of PSRAM, 256 KB of mapped flash | All six cut render fps alike (217-241). A fixed compute probe on core 1 ran in the same cycles under every kind (flash 2260-2555, IRAM 1627-1948 cycles vs 2449 / 1859 with no burn). **Ruled out.** |
| The burn reading the systimer (`micros()`) | `micros` vs cycle-counter burn | Same (230 vs 231 fps). **Ruled out.** |
| Listener code not in IRAM | flash vs IRAM burn loop | Same (231 vs 241 fps). **Ruled out** as a coupling. |
| Listener data in PSRAM | `json placement` (bench) | The tracker (69 KB) is in PSRAM: Arduino puts allocations over 4 KB there. The renderer's objects (pipeline, generators, pixel matrix) are internal. Internal-RAM vs PSRAM burn: same render cost. **Not a coupling**; left as is. |
| Renderer reading PSRAM or flash data | placement; flash-data burn (DCache misses on core 0) | The renderer's hot data is internal; the flash-data burn didn't slow it. **Ruled out.** |
| Interrupts and other tasks on core 1 | per-task CPU over 5 s windows | Under the burn, `loopTask` took 72 % of core 1 for 246 fps (2.9 ms a frame) vs 33 % for 670 fps (0.5 ms). The extra time is the loop's own code (render: 0.4 → 2.3 ms), not ISRs or other tasks (ledtx 4-8 %). **Ruled out.** |
| Is `burn 12000` a fair stand-in? | burn sweep 4000-14000 | **No.** The tracker costs ~6 ms a frame, so 12 ms more overruns the 16 ms frame. From 10000 up the listener takes 2+ frames per step, and the tracker then fires ~7 onsets/s in a quiet room (0 at 0-8000). Fire bursts on each, and the particles make render 0.4 → 2.3 ms. At 4000 and 8000 (core 0 86 % busy) the render cost doesn't change (413 / 414 vs 437 µs). The 12 ms row measured the visuals reacting to false onsets, not core 0 slowing core 1. |
| Tick-quantized sleep (found) | interval histogram, time in the sleep vs work | Audio on: work 0.5-0.6 ms, but 55-60 % of frames 1.5-2.5 ms. With the core-tick wait: 97 % under 1.5 ms. **Fixed, #167.** |
| Hardware RNG (found) | `fakeaudio on` (steady bursts), hardware vs seeded RNG | Render 2967 → 1626 µs a frame. **Fixed, #166.** |

**Before / after** (box S3, 64 LEDs, Fire, room sound; 5 s `json frametime` windows, four per row; before: `staging` at 7659131; after: the same with #167 and #166):

| | fps | frame mean | jitter (sd) | frame max | LED fps |
|---|---|---|---|---|---|
| before: split, audio on | 652.3 | 1533 us | 470 us | 4.8 ms | 433 |
| before: split, listener burn 8 ms/frame | 683.5 | 1463 us | 478 us | 2.6 ms | 433 |
| before: split, listener burn 12 ms/frame | 242.2 | 4132 us | 965 us | 10.7 ms | 246 |
| before: split, `fakeaudio` bursts | 252.5 | 3962 us | 1097 us | 10.6 ms | 261 |
| before: split, listener off (audio disabled) | 991.3 | 1009 us | 230 us | 2.1 ms | 435 |
| after: split, audio on | 983.6 | 1017 us | 177 us | 2.1 ms | 433 |
| after: split, listener burn 8 ms/frame | 986.9 | 1014 us | 171 us | 2.2 ms | 433 |
| after: split, listener burn 12 ms/frame | 455.7 | 2196 us | 510 us | 3.8 ms | 409 |
| after: split, `fakeaudio` bursts | 447.4 | 2235 us | 495 us | 4.4 ms | 415 |
| after: split, listener off (audio disabled) | 1000.0 | 1000 us | 104 us | 1.6 ms | 435 |

With a listener that fits its frame (burn up to 8 ms on top of the tracker), the renderer now runs at the audio-disabled rate (98-99 %). Its jitter is 170-180 µs against 104 µs; the rest is frames whose own work passes 1 ms. The after build passed the box's hardware checks on the S3. Five settings saves (NVS writes, so both caches off) ran with the tick hook active: worst frame 2.0 ms, no reset.

**Left:**
- Frames with more than 1 ms of work (particle bursts: Fire render ~1.4 ms with the software RNG) still round up to whole ticks. That cost is in the visuals on core 1, not a coupling. Removing the rounding would mean pacing the loop on something other than the tick (e.g. the LED wire), a design change for the owner. Superseded (owner, 2026-11-30: the goal is exactly 60 fps): `LED_FRAME_PACING_RESEARCH_2026_11.md` proposes a 60 Hz hardware frame clock instead.
- The tracker fires false onsets when the listener takes 2+ frames per step (above). That matters if the onset NN makes the listener heavier: an audio follow-up (P1), not a render one.
- Gate 1 asks for the largest planned LED count; the box has 64.

## Follow-ups outside this plan's PRs

- **The box and `release.yml` still key on the combined fingerprint,** so an S3-only change still runs the nRF52840 hardware suite and cuts a candidate. Keying the box's skip on `Firmware fingerprint (nRF52840)` (and the S3 suite on the S3 one; the box tests both chips now) is a blinky_time change to `scripts/testbox/staging.py`; whether an S3-only change should cut a candidate is a release-policy decision for `release.yml`.
- **Flash writes that stall both cores** on the S3 (NVS settings saves, on the config writer task since PR 10 but still a flash write that stops both cores' caches, `RebootFrequencyCounter` NVS writes, a non-`IRAM_ATTR` RMT done callback) are flagged, not solved, here.
- **Download-mode recovery:** confirm on hardware that `RTC_CNTL_FORCE_DOWNLOAD_BOOT` clears after a flash.
- **Smaller:** `ledPin` means an Arduino pin on the nRF52840 and a GPIO on the S3; the S3 uses ESP-DSP's FFT (since 2026-11-30; ArduinoFFT before) where the nRF52840 uses CMSIS, and the corpus gate doesn't cover the S3 numerics; the onset-NN stub is chosen by platform, so nRF images link TFLite while the NN is off.
