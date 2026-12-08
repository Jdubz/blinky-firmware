/**
 * Blinky Time - LED Fire Effect Controller
 *
 * A sophisticated fire effect system for wearable LED installations.
 * Supports multiple device configurations with realistic fire simulation,
 * audio reactivity, battery management, and motion sensing.
 *
 * Hardware: nRF52840 XIAO Sense with WS2812B LED strips
 * Author: Blinky Time Project Contributors
 * License: Creative Commons Attribution-ShareAlike 4.0 International
 * Repository: https://github.com/Jdubz/blinky-firmware
 *
 * Device Types:
 * - Hat: 89 LEDs in string configuration
 * - Tube Light: 60 LEDs in 4x15 zigzag matrix
 * - Bucket Totem: 128 LEDs in 16x8 matrix
 */

// v74: AudioTracker replaces AudioController (ACF+Comb+PLL, ~10 params, 60fps).

// NOTE: Adafruit_NeoPixel must be first. PDM.h is included separately in
// Nrf52PdmMic.cpp to avoid pinDefinitions.h redefinition (Seeeduino mbed platform bug)
#include <Adafruit_NeoPixel.h>
#include "hal/Platform.h"

// Pinned-toolchain guard (#252). The TinyUSB this build links must carry the
// CDC patch (TX FIFO never overwritable; stock TinyUSB silently drops all
// serial output once DTR drops). The patch set also defines
// BLINKY_TINYUSB_CDC_PATCHED in cdc_device.h, so any other TinyUSB (a
// user-installed copy shadowed the core's in b209-b213) fails right here
// instead of shipping.
#ifdef BLINKY_PLATFORM_NRF52840
#include <Adafruit_TinyUSB.h>
#ifndef BLINKY_TINYUSB_CDC_PATCHED
#error "Unpatched TinyUSB: build with scripts/build.sh after scripts/setup_toolchain.sh (pinned toolchain, #252)"
#endif
#endif

#include "BlinkyArchitecture.h"     // Includes all architecture components and config
#include "BlinkyImplementations.h"  // Includes all .cpp implementations for Arduino IDE
#include "render/RenderPipeline.h"  // Generator/Effect/Renderer management
#include "inputs/GeneratorButton.h"  // Debounced GPIO button → cycle generator
#include "types/Version.h"           // Version information from repository
#include "hal/DefaultHal.h"          // HAL singleton instances
#include "audio/LoopMetrics.h"       // Main-loop fps + frame-time observability (#137)
#include "core/diag/FrameTiming.h"   // The same frame interval in us (json frametime)
#include "core/diag/PresentStats.h"  // render time per frame (the frame clock's render lead)
#include "core/led/LedFactory.h"           // single / two-strand LED strip construction
#include "render/RenderClock.h"            // the time a frame is rendered for (the frame clock's slot)
#include "render/HitLayer.h"               // the late hit layer (frame clock)
#include "config/DeviceConfigLoader.h"       // Runtime device config loading
#include "devices/TestChipConfig.h"           // Fallback config for unconfigured chips
#include "hal/Uf2BootloaderOverride.h"       // Fix 1200-baud touch → UF2 mode (not serial DFU)
#include "hal/SafeBootWatchdog.h"            // Hardware WDT + auto-recovery to UF2 bootloader
#include "hal/RebootFrequencyCounter.h"      // Flash-backed crash-loop detector (survives power cycles)
#include "hal/FaultCapture.h"                 // The last HardFault's registers (json info lastFault)
#include "audio/FakeAudio.h"                 // Synthetic audio for visual design/debug
#include "audio/AudioTracker.h"              // Simplified ACF+Comb+PLL tracker (v74)
#include "core/audio/AudioListener.h"        // The audio side: settings mailbox, update, AudioBus
#include "hal/PresentClock.h"                 // The 60 fps hardware frame clock (GPTimer / RTC2)
#ifdef BLINKY_PLATFORM_ESP32S3
#include "hal/esp32s3/LoopTick.h"            // The loop's sleep: until its own core's next tick
#endif

// Runtime Device Configuration (v28+)
// Device config is now loaded from flash at boot time instead of compile-time selection.
// This allows a single firmware to support multiple device types without recompilation.
//
// To configure a device:
// 1. Flash this universal firmware
// 2. Upload device config via serial: `upload config <JSON>`
// 3. Reboot - device will auto-configure from flash
//
// If no config is present in flash, the device enters SAFE MODE:
// - Audio analysis runs normally
// - Serial console available for configuration
// - LED output DISABLED (prevents driving wrong hardware)
DeviceConfig config;  // Runtime device configuration (loaded from flash)
bool validDeviceConfig = false;  // Is device configured and ready?
LEDMapper ledMapper;

// Hardware abstraction layer for testability
// A pointer, built in setup() (static initialization order fiasco)
ILedStrip* leds = nullptr;
// Set true when a multi-strand config (ledPin2 != 0) was requested but
// the multi-strand alloc failed and we fell back to single-strand on
// ledPin only. Surfaces in `json info` as `ledMode: "degraded"` so the
// fleet console can spot it without log triage (PR #139 review).
bool ledModeDegraded = false;

// New Generator-Effect-Render Architecture
// === ARCHITECTURE STATUS ===
// ✅ Core System: Inputs→Generator→Effect(optional)→Render pipeline operational
// ✅ Fire: Realistic fire simulation (red/orange/yellow) for all layout types
// ✅ Water: Flowing water effects (blue/cyan) for all layout types
// ✅ Lightning: Electric bolt effects (yellow/white) for all layout types
// ✅ Effects: HueRotation for color cycling, NoOp for pass-through
// ✅ Hardware: AdaptiveMic ready for audio input
// ✅ Compilation: Ready for all device types (Hat, Tube Light, Bucket Totem)
RenderPipeline* pipeline = nullptr;  // Manages generators, effects, and rendering
GeneratorButton generatorButton;     // Per-device "next generator" button (no-op if buttonPin==0)

// HAL-enabled components - use pointers to avoid static initialization order fiasco
// These are initialized in setup() AFTER Arduino runtime is ready
AudioTracker* audioController = nullptr;     // ACF+Comb+PLL beat tracker (v74)
BatteryMonitor* battery = nullptr;
IMUHelper imu;                     // IMU sensor interface; auto-initializes, uses stub mode if LSM6DS3 not installed
ConfigStorage configStorage;       // Persistent settings storage
SerialConsole* console = nullptr;  // Serial command interface
#include "hal/MemTelemetry.h"
#ifdef BLINKY_PLATFORM_NRF52840
#include <services/BLEDfu.h>
#include "hal/MallocLock.h"
BLEDfu bleDfu;                     // BLE DFU service (wireless firmware updates)
BleScanner bleScanner;             // BLE passive scanner (receives fleet broadcasts)
bool bleReady = false;             // Bluefruit.begin() succeeded (SoftDevice enabled)
RecordStream recordStream;         // Phone record mode: raw PCM + analysis over BLE (docs/PHONE_RECORD_MODE_PLAN.md)
#endif
BleNus bleNus;                     // BLE NUS peripheral (serial-over-BLE for fleet server)

uint32_t lastMs = 0;
bool prevChargingState = false;
FakeAudio fakeAudio;  // Synthetic 120 BPM audio for visual design/debug ("fakeaudio on/off")

// Helper function for Generator-Effect-Renderer pipeline
bool edgeFrameArmed = false;   // a test-pattern edge waits for its frame to start (#14)
uint32_t edgeFrameSeq = 0;     // that frame's ILedStrip sequence number
void stampStartedEdge();

// The late hit layer's question, from the LED transmit task at each present: the newest hit the
// body hasn't drawn, as a lift (render/HitLayer.h). 0: none.
float hitLayerLift() {
  // Not over a test pattern (the camera's lights walk and edge timing read exact pixels), and
  // not with fake audio on (the frame's body never read the bus, so every real onset would
  // look late).
  if (!pipeline || pipeline->testPattern().active() || fakeAudio.isEnabled()) return 0.0f;
  float strength = 0.0f;
  uint32_t hitUs = 0;
  if (!audioListener().lateHit(strength, hitUs)) return 0.0f;
  return HitLayer::liftFor(strength, hitUs, micros());
}

void renderFrame() {
  // Generate -> Effect -> Render -> Display pipeline
  if (pipeline && audioController) {
    const uint32_t renderStartUs = micros();  // the render lead must cover render + show()
    stampStartedEdge();  // before handing off a newer frame
    pipeline->testPattern().update(millis());
    if (fakeAudio.isEnabled()) {
      AudioControl fakeCtrl = fakeAudio.getControl();
      pipeline->render(fakeCtrl);
    } else {
      // Inline: the tracker's own AudioControl. As a task: the AudioBus snapshot.
      // At the time the frame is rendered for (on the frame clock: when it will appear).
      const AudioControl& audio = audioListener().read(RenderClock::nowMs());
      pipeline->render(audio);
    }
    const uint32_t showStartUs = micros();
    leds->show();
    const uint32_t shownUs = micros();
    LoopMetrics::noteShowUs(shownUs - showStartUs);
    PresentStats::noteRender(shownUs - renderStartUs, shownUs);
    // A test-pattern flash edge in this frame: remember the frame, then stamp the edge
    // with the time that frame (or a newer one that replaced it) began transmitting.
    TestPattern& tp = pipeline->testPattern();
    if (tp.edgePending() && !edgeFrameArmed) {
      edgeFrameArmed = true;
      edgeFrameSeq = leds->framesHanded();
    }
    stampStartedEdge();
  }
}

// The LED driver may start a frame after show() returns: it waits for the wire, and a newer
// frame can replace it. Stamp the edge once the newest started frame is the edge's frame or
// a later one. Also called before the next frame is handed off, so a started edge frame is
// still the newest started one and its own start time is the one stamped.
void stampStartedEdge() {
  if (!edgeFrameArmed || !pipeline || !leds) return;
  if (!pipeline->testPattern().edgePending()) {  // pattern turned off meanwhile
    edgeFrameArmed = false;
    return;
  }
  uint32_t seq = 0, startMs = 0;
  leds->lastStarted(seq, startMs);
  if ((int32_t)(seq - edgeFrameSeq) >= 0) {
    pipeline->testPattern().shown(startMs);
    edgeFrameArmed = false;
  }
}

/**
 * Cleanup all dynamically allocated resources.
 * Called on allocation failure to prevent memory leaks.
 * Also useful for future sleep/wake or restart scenarios.
 */
void cleanup() {
  delete console;    console = nullptr;
  delete pipeline;   pipeline = nullptr;  // RenderPipeline cleans up generators/effects/renderer
  delete battery;    battery = nullptr;
  delete audioController; audioController = nullptr;
  delete leds;       leds = nullptr;
}

/**
 * Halt execution with error message after cleanup.
 * Use instead of bare while(1) loops to prevent memory leaks.
 */
void haltWithError(const __FlashStringHelper* msg) {
  BLINKY_SERIAL.println(msg);
  cleanup();
  while(1) { delay(10000); }
}

void setup() {
  // The core runs setup() inside its "loop" task (both platforms); record the
  // handle so `json info` can report that task's stack headroom from any task.
  MemTelemetry::captureLoopTask();
  // CRITICAL: Hardware watchdog + boot counter — catches HardFaults, heap
  // exhaustion, infinite loops. After 3 consecutive failed boots, automatically
  // enters UF2 bootloader for safe firmware upload. Uses GPREGRET2 which
  // persists across all reset types (WDT, soft reset, HardFault).
  SafeBootWatchdog::begin();
  // The HardFault before this reset, if there was one (hal/FaultCapture.h): taken now, before
  // the heap grows near its RAM, and after begin(), so a boot that went to recovery leaves it
  // for the next. Only read: no policy depends on it. Logged once the serial is up.
  const bool hadFault = platform::FaultCapture::takeAtBoot();
#ifdef BLINKY_PLATFORM_ESP32S3
  // Arduino's random() reads the hardware RNG until randomSeed() is called, and on the S3
  // ESP-IDF's esp_random() spaces its reads 1778 APB cycles apart (~22 us, hw_random.c).
  // The generators call random() per particle per frame (ParticleGenerator::stochasticRound,
  // spawning), so during bursts the renderer spent ~1.3 ms a frame waiting on it
  // (docs/ESP32_REFACTOR_PLAN.md, "Dual-core split: render isolation"). The visuals need no
  // hardware entropy: seed the software generator once (randomSeed(0) would keep the hardware one).
  randomSeed(esp_random() | 1u);
#endif

  // The hardware WDT is now armed with a 15 s timeout. setup() must
  // either complete within 15 s OR feed the WDT at any phase that
  // could exceed 15 s on its own. The bare SafeBootWatchdog::feed()
  // calls below are at known-slow phase boundaries (LED test 3 s
  // delay, Bluefruit BLE stack init, etc.). 2026-05-18 postmortem
  // (docs/POSTMORTEM_2026_05_18_LEDTYPE.md) confirmed bare setup()
  // without these feeds could approach the WDT limit; the feeds are
  // defensive, not a workaround for a known bug.

  // Initialize serial with default baud rate (config not loaded yet)
  // Increase RX buffer to handle large device config JSON commands (default 256 is too small)
#ifdef BLINKY_PLATFORM_ESP32S3
  // 4 KB: on the 60 fps frame clock the console is read once a frame (16.7 ms), and HWCDC drops
  // the rest of a USB packet when its queue is full (no flow control): a 1-2 KB config line
  // must fit between two reads.
  Serial.setRxBufferSize(4096);
#if BLINKY_SERIAL_OUT
  Serial.setTxBufferSize(SerialOut::HWCDC_TX_BUFFER);  // SerialOut::flush() waits on it
#endif
#endif
  Serial.begin(115200);
#if BLINKY_SERIAL_OUT
  // From here on every line, setup()'s included, goes through SerialOut: a RAM ring that a
  // low-priority task feeds to USB, so neither setup() nor the loop ever waits on the host
  // (#23). First, before setup() prints anything: a direct Serial write blocks while a host
  // keeps the port but doesn't read. On the ESP32-S3 HWCDC::write() then waits up to 2 s
  // per call (20 x its 100 ms TX timeout), and after esptool's reset into the app the
  // host had just been reading (HWCDC counts the port connected) and then nobody reads
  // until blinky-server reopens it, so setup()'s first few dozen lines held the loop task
  // past the 15 s task watchdog: "loopTask (CPU 1)", with core 1 idle (the box's S3,
  // first boot after every flash). Through the ring, setup()'s output waits in RAM for the
  // host, or is dropped and counted after one STALL_MS wait.
  SerialOut::instance().begin();
#endif
  delay(1000);  // Give serial time to initialize
  SafeBootWatchdog::feed();

  // Display version information (always show on boot)
  BLINKY_SERIAL.println(F("\n=== BLINKY TIME STARTUP ==="));
  BLINKY_SERIAL.print(F("Blinky Time ")); BLINKY_SERIAL.println(F(FIRMWARE_VERSION));
  BLINKY_SERIAL.print(F("[INFO] Built: ")); BLINKY_SERIAL.println(F(FIRMWARE_BUILD_DATE));
  if (hadFault && platform::FaultCapture::last()) {
    char line[224];
    platform::FaultCapture::last()->formatLog(line, sizeof(line));
    BLINKY_SERIAL.println(line);
  }

  // Debug: detailed boot info
  if (SerialConsole::getGlobalLogLevel() >= LogLevel::DEBUG) {
    BLINKY_SERIAL.print(F("[DEBUG] Boot count: "));
    BLINKY_SERIAL.print(SafeBootWatchdog::getBootCount());
    BLINKY_SERIAL.print(F("/"));
    BLINKY_SERIAL.println(SafeBootWatchdog::BOOT_FAIL_THRESHOLD);
  }

  // Initialize configuration storage and load device config from flash.
  // Falls back to TEST_CHIP_CONFIG if no config stored — avoids safe mode
  // on bare chips so audio analysis and serial commands still work.
  configStorage.begin();
  // Wire the crash-loop quarantine hook BEFORE checkAndIncrement so that if
  // the threshold is tripped on this boot, the stored device config is
  // invalidated before we hand off to BLE DFU recovery. Without this, a
  // config that crashes the app every boot (e.g., misconfigured multi-strand
  // hardware) would just re-crash forever after each recovery firmware
  // flash — there'd be no way to break the loop wirelessly.
  RebootFrequencyCounter::setOnThresholdHook([]() {
    configStorage.quarantineDeviceConfig();
  });

  // Flash-backed crash-loop detector — catches runtime crashes that survive
  // setup() (and therefore SafeBootWatchdog's GPREGRET2 markStable clear) and
  // those across power cycles. MUST be called after configStorage.begin()
  // (which initializes LittleFS) and BEFORE the rest of setup (so we trip
  // recovery before any potentially-crashing component runs).
  // See docs/BOOTLOADER_WORKFLOW.md §5b (F4).
  RebootFrequencyCounter::checkAndIncrement();
  validDeviceConfig = DeviceConfigLoader::loadFromFlash(configStorage, config);
  if (!validDeviceConfig) {
    config = TEST_CHIP_CONFIG;
    validDeviceConfig = true;
    BLINKY_SERIAL.println(F("[INFO] No stored config — using Test Chip defaults"));
  }

  // Reinitialize serial if configured baud rate differs from default. Not with SerialOut:
  // both of its consoles are USB CDC, where the baud rate means nothing, and Serial.end()
  // would free HWCDC's ring under SerialOut's drain task.
#if BLINKY_SERIAL_OUT
  if (validDeviceConfig && config.serial.baudRate != 115200) {
    BLINKY_SERIAL.print(F("[INFO] Serial baud rate "));
    BLINKY_SERIAL.print(config.serial.baudRate);
    BLINKY_SERIAL.println(F(" ignored: the console is USB CDC"));
  }
#else
  if (validDeviceConfig && config.serial.baudRate != 115200) {
    Serial.print(F("[INFO] Switching serial baud rate to: "));
    Serial.println(config.serial.baudRate);
    Serial.println(F("Reinitializing serial port in 2 seconds..."));
    delay(2000);  // Give user time to see message before baud rate changes
    Serial.end();
    Serial.begin(config.serial.baudRate);
    delay(500);   // Let serial stabilize
    Serial.println(F("\n[INFO] Serial port reinitialized"));
  }
#endif

  if (!validDeviceConfig) {
    // SAFE MODE: No valid device configuration
    BLINKY_SERIAL.println(F("\n!!! SAFE MODE - NO DEVICE CONFIG !!!"));
    BLINKY_SERIAL.println(F("LED output DISABLED"));
    BLINKY_SERIAL.println(F("Audio analysis ENABLED"));
    BLINKY_SERIAL.println(F("Serial console ENABLED"));
    BLINKY_SERIAL.println(F("\nUpload device config via serial:"));
    BLINKY_SERIAL.println(F("  device upload <JSON>"));
    BLINKY_SERIAL.println(F("  Example: device upload {\"deviceId\":\"hat_v1\",\"ledWidth\":89,\"ledHeight\":1,...}"));
    BLINKY_SERIAL.println(F("\nOr use the web console to select a device type."));
    BLINKY_SERIAL.println(F(""));
  } else {
    // Valid config loaded
    BLINKY_SERIAL.print(F("[INFO] Device: "));
    BLINKY_SERIAL.println(config.deviceName);

    // Validate critical configuration parameters
    if (config.matrix.width <= 0 || config.matrix.height <= 0) {
      haltWithError(F("ERROR: Invalid matrix dimensions"));
    }
    if (config.matrix.brightness > 255) {
      SerialConsole::logWarn(F("Brightness clamped to 255"));
      config.matrix.brightness = 255;
    }
  }

  // Initialize HAL-enabled components.
  //
  // Audio is initialized on every device (works independently of LED config,
  // needed for serial-streamed audio diagnostics even in safe mode).
  //
  // Battery is only allocated when this device is battery-equipped per the
  // config. Non-battery devices (carts, buckets, display, umbrella) leave
  // the BQ24074 charger IC unpowered — instantiating BatteryMonitor on
  // them wastes a heap allocation, would halt boot if that allocation
  // failed, and would run an ADC poll + GPIO read every main-loop
  // iteration (see line ~761) for a charging-state that can never
  // change. The downstream call sites all null-check `battery` already,
  // so leaving it null is the cleanest "fully disabled" state.
  // The fine cost clock (rsUs, rsStageUs, snUs, rsIntPct; ISystemTime::costTicks), before the tracker
  // times anything. On the nRF52840 it is TIMER4, never the DWT cycle counter: the core's micros()
  // turns into CYCCNT / 64 while that runs (hal/nrf52840/CostClock.h).
  if (!DefaultHal::time().beginCostClock()) {
    BLINKY_SERIAL.println(F("[FALLBACK] cost clock: TIMER4 didn't count; rsUs, rsStageUs and snUs read 0"));
  }
#ifdef BLINKY_PLATFORM_NRF52840
  if (nrf52840::CostClock::cycleCounterWasOn()) {
    // Left on through the reset by an earlier firmware (b271-b275) or a debugger: micros() was
    // CYCCNT / 64 until now. Off from here (hal/nrf52840/CostClock.h).
    BLINKY_SERIAL.println(F("[INFO] cost clock: the DWT cycle counter was on (it survives resets); turned off, micros() is the tick"));
  }
  if (!DefaultHal::time().costExceptionsKnown()) {
    BLINKY_SERIAL.println(F("[FALLBACK] cost clock: DWT EXCCNT didn't move in 5 ms; rsIntPct is null, clean = wall"));
  }
#endif
  audioController = new(std::nothrow) AudioTracker(DefaultHal::pdm(), DefaultHal::time());
  if (!audioController) {
    haltWithError(F("ERROR: AudioController allocation failed"));
  }
  battery = nullptr;
  if (validDeviceConfig && config.charging.battery) {
    battery = new(std::nothrow) BatteryMonitor(DefaultHal::gpio(), DefaultHal::adc(), DefaultHal::time());
    if (!battery) {
      haltWithError(F("ERROR: BatteryMonitor allocation failed"));
    }
  }

  // Initialize audio controller (uses default or configured sample rate)
  // Slow: PDM mic init + FFT setup + TFLite tensor arena allocation.
  uint16_t audioSampleRate = validDeviceConfig ? config.microphone.sampleRate : 16000;
  bool audioOk = audioController->begin(audioSampleRate);
  if (!audioOk) {
    SerialConsole::logError(F("Audio controller failed to start"));
  } else {
    SerialConsole::logDebug(F("Audio controller initialized"));
  }
  audioListener().begin(*audioController);
  SafeBootWatchdog::feed();
  // === LED SYSTEM INITIALIZATION (only if valid device config) ===
  if (validDeviceConfig) {
    BLINKY_SERIAL.println(F("\n=== Initializing LED System ==="));

    // Initialize LED strip (must be done in setup, not global scope).
    // The platform's StagedFrameStrip back end (core/led/): Nrf52PwmLedStrip (PWM +
    // EasyDMA, Arduino pin numbers) or Esp32RmtLedStrip (RMT, GPIO numbers: D0 = GPIO1).
    // RGB-only. show() never waits on the wire (~30 us/LED: 1.9 ms at 64 LEDs, ~30 ms at
    // 1024): a frame starts at once when the wire is idle, else it waits in a staged copy
    // and the transmit task starts it when the wire frees, the newest frame winning (#14).
    // Pre-allocated buffers, no per-frame malloc. The nRF52840's hard upper bound is 1365
    // LEDs (PWM SEQ[n].CNT 15-bit limit, enforced in begin()). ledPin2 != 0 splits the
    // pixels across two strands (LedFactory.h, which also covers the fallback and the
    // crash-loop recovery for a config that crashes this path).
    const uint16_t numLeds = config.matrix.width * config.matrix.height;
    leds = LedFactory::create<PlatformLedStrip>(numLeds, config.matrix.ledPin, config.matrix.ledPin2,
                                                config.matrix.ledType, ledModeDegraded);
    if (!leds) {
      haltWithError(F("ERROR: LED strip allocation failed"));
    }
    leds->begin();
    leds->setBrightness(min((int)config.matrix.brightness, 255));
    leds->show();
    // Basic LED test - light up first few LEDs to verify hardware
    if (SerialConsole::getGlobalLogLevel() >= LogLevel::DEBUG) {
      BLINKY_SERIAL.print(F("[DEBUG] LED Test at brightness "));
      BLINKY_SERIAL.println(config.matrix.brightness);
    }
    leds->setPixelColor(0, leds->Color(255, 0, 0));  // Should show RED
    leds->setPixelColor(1, leds->Color(0, 255, 0));  // Should show GREEN
    leds->setPixelColor(2, leds->Color(0, 0, 255));  // Should show BLUE
    leds->show();
    // Hold for 3 seconds to verify colors are correct. Break the wait
    // into 1-second chunks so the WDT is fed and the boot trace shows
    // the wait completing (otherwise a crash during the delay looks
    // identical to a crash before the delay).
    for (int i = 0; i < 3; ++i) {
      delay(1000);
      SafeBootWatchdog::feed();
    }
    // Clear test LEDs
    leds->setPixelColor(0, 0);
    leds->setPixelColor(1, 0);
    leds->setPixelColor(2, 0);
    leds->show();

    if (!ledMapper.begin(config)) {
      haltWithError(F("ERROR: LED mapper initialization failed"));
    }
    // Debug: detailed config info
    if (SerialConsole::getGlobalLogLevel() >= LogLevel::DEBUG) {
      BLINKY_SERIAL.print(F("[DEBUG] Layout: "));
      switch (config.matrix.layoutType) {
        case MATRIX_LAYOUT:  BLINKY_SERIAL.print(F("MATRIX")); break;
        case LINEAR_LAYOUT:  BLINKY_SERIAL.print(F("LINEAR")); break;
        case RANDOM_LAYOUT:  BLINKY_SERIAL.print(F("RANDOM")); break;
        default:             BLINKY_SERIAL.print(F("UNKNOWN")); break;
      }
      BLINKY_SERIAL.print(F(", Matrix: "));
      BLINKY_SERIAL.print(config.matrix.width);
      BLINKY_SERIAL.print(F("x"));
      BLINKY_SERIAL.print(config.matrix.height);
      BLINKY_SERIAL.print(F(" = "));
      BLINKY_SERIAL.print(config.matrix.width * config.matrix.height);
      BLINKY_SERIAL.println(F(" LEDs"));
    }

    // Initialize RenderPipeline (manages generators, effects, and rendering)
    // Slow: allocates and runs begin() for all 4 generators + 2 effects.
    pipeline = new(std::nothrow) RenderPipeline();
    if (!pipeline || !pipeline->begin(config, *leds, ledMapper)) {
      haltWithError(F("ERROR: RenderPipeline initialization failed"));
    }
    SerialConsole::logDebug(F("RenderPipeline initialized"));
    SafeBootWatchdog::feed();

    // Per-device "cycle generator" button. No-op when buttonPin == 0.
    // Logs the pin assignment at INFO so it's visible during deployment
    // verification (matches the "BLE name:" / "[INFO] Device:" pattern).
    //
    // The pin is bound once here; runtime `device upload` updates the
    // persisted buttonPin but does NOT re-init the GPIO. That's
    // consistent with the rest of the device config (ledPin, ledType,
    // orientation, etc. all also bind at setup() and require a reboot
    // to take effect). `SerialConsole::uploadDeviceConfig` already
    // prints `**REBOOT DEVICE TO APPLY CONFIGURATION**` to make the
    // requirement explicit at upload time.
    generatorButton.begin(config.input.buttonPin);
    if (config.input.buttonPin != 0) {
      BLINKY_SERIAL.print(F("[INFO] Generator-cycle button on pin D"));
      BLINKY_SERIAL.println(config.input.buttonPin);
    }
    // Load effect parameters from flash
    if (configStorage.isValid()) {
      // Load parameters directly into generators' internal storage
      Fire* fireGen = pipeline->getFireGenerator();
      Water* waterGen = pipeline->getWaterGenerator();
      PlasmaGlobe* plasmaGen = pipeline->getPlasmaGlobeGenerator();

      if (fireGen && waterGen && plasmaGen) {
        configStorage.loadConfiguration(
          fireGen->getParamsMutable(),
          waterGen->getParamsMutable(),
          plasmaGen->getParamsMutable(),
          audioController->getMicForTuning(),
          audioController
        );
        SerialConsole::logDebug(F("Loaded effect params from flash"));

        // CRITICAL: Sync physics params to force adapters after loading from flash
        // The force adapters were initialized with default params before we loaded
        // the saved values, so we must explicitly update them now
        fireGen->syncPhysicsParams();
        waterGen->syncPhysicsParams();
      } else {
        SerialConsole::logWarn(F("Generator pointers invalid, using defaults"));
      }
    } else {
      SerialConsole::logDebug(F("Using default effect params"));
    }
    BLINKY_SERIAL.println(F("=== LED System Ready ===\n"));
  }
  // End of LED system initialization

  // Initialize battery monitor on battery-equipped devices. The
  // `battery` global is non-null iff `config.charging.battery` is true
  // (gated at allocation, line ~250), so reaching this branch means
  // we have a real BatteryMonitor to bring up. Fast charge is
  // hardcoded on — per operator direction it's never configurable
  // per-device.
  if (battery) {
    if (!battery->begin()) {
      SerialConsole::logWarn(F("Battery monitor failed to start"));
    } else {
      battery->setFastCharge(true);
      SerialConsole::logDebug(F("Battery monitor initialized"));
    }
  } else {
    SerialConsole::logDebug(F("Battery monitor skipped (no battery on this device)"));
  }

  // Rhythm tracking handled internally by AudioTracker (ACF+Comb+PLL)

  // Initialize serial console for interactive settings management
  // Uses RenderPipeline for generator/effect switching
  console = new(std::nothrow) SerialConsole(pipeline, &audioController->getMicForTuning());
  if (!console) {
    haltWithError(F("ERROR: SerialConsole allocation failed"));
  }
  console->setConfigStorage(&configStorage);
  console->setBatteryMonitor(battery);
  console->setAudioController(audioController);
  console->setFakeAudio(&fakeAudio);
  console->begin();
  console->setResetReason(RebootFrequencyCounter::getLastResetReason());  // RESETREAS bits
  SerialConsole::logDebug(F("Serial console initialized"));
  // Initialize BLE (nRF52840 only)
#ifdef BLINKY_PLATFORM_NRF52840
  // Initialize BLE stack with 1 peripheral connection (NUS) + observer (scanner)
  // Slow: SoftDevice + Bluefruit + GAP/GATT setup, ~500 ms typical.
  //
  // Bandwidth MUST be configured before begin(): it sizes the SoftDevice's
  // per-connection ATT MTU ceiling, event length, and HVN TX queue. Without
  // this call the ceiling is MTU 23 / 3.75 ms / queue 1 regardless of what
  // BleNus::onConnect requests — 20-byte notifications, one in flight. That
  // capped NUS (and app-mode BLE throughput generally) at a few KB/s and
  // made phone record mode (docs/PHONE_RECORD_MODE_PLAN.md) impossible.
  // BANDWIDTH_MAX = MTU 247, event len 125 ms, HVN queue 3 — Adafruit's
  // tested config, fits the stock S140 v7 linker RAM start for 1 periph.
  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);
  bleReady = Bluefruit.begin(1, 0);
  if (!bleReady) {
    // SoftDevice enable failed (most likely: config needs more SRAM than
    // the linker reserves). BLE — including BLE-DFU recovery — is dead.
    // Don't halt: USB CDC/UF2 remain the recovery path. Log loudly.
    BLINKY_SERIAL.println(F("[FALLBACK] Bluefruit.begin() FAILED — BLE unavailable (NUS, BLE-DFU, record mode)"));
    BLINKY_SERIAL.println(F("[FALLBACK] Likely SoftDevice RAM: check configPrphBandwidth vs linker RAM origin"));
  }
  SafeBootWatchdog::feed();
  // Every BLE service below needs an enabled SoftDevice; skip them all if
  // begin() failed rather than poke an uninitialized stack.
  if (bleReady) {
    // Per-device BLE name — "Blinky-<deviceId>-<snSuffix2>" when the chip has a
    // stored device config, or "Blinky-<snSuffix4>" for unconfigured chips.
    // snSuffix comes from FICR DEVICEID[0] lower bits (hardware-unique, same
    // source the fleet server uses for the canonical device ID). This gives
    // every device a distinct name in phone scan lists and fleet-console
    // discovery output, and the deviceId segment conveys which hardware
    // variant (hat_v1 / necklace_v2 / etc.) is running.
    {
      char bleName[32];
      const auto& storedDev = configStorage.getDeviceConfig();
      uint32_t sn = NRF_FICR->DEVICEID[0];
      if (configStorage.isDeviceConfigValid()
          && storedDev.deviceId[0] != '\0'
          && strcmp(storedDev.deviceId, "none") != 0) {
        snprintf(bleName, sizeof(bleName), "Blinky-%.16s-%02lX",
                 storedDev.deviceId, (unsigned long)(sn & 0xFF));
      } else {
        snprintf(bleName, sizeof(bleName), "Blinky-%04lX",
                 (unsigned long)(sn & 0xFFFF));
      }
      Bluefruit.setName(bleName);
      BLINKY_SERIAL.print(F("BLE name: "));
      BLINKY_SERIAL.println(bleName);
    }
    Bluefruit.setTxPower(4);  // 4 dBm for peripheral advertising reach

    // BLE DFU service — allows wireless firmware updates from fleet server.
    // Failure is not fatal (NUS-based `bootloader ble` still works), but it
    // removes a recovery path on sealed sculpture devices, so log loudly per
    // no-silent-fallbacks rule. See docs/BOOTLOADER_WORKFLOW.md §5b (F6).
    {
      err_t bleDfuErr = bleDfu.begin();
      if (bleDfuErr != ERROR_NONE) {
        BLINKY_SERIAL.print(F("[FALLBACK] bleDfu.begin() failed err=0x"));
        BLINKY_SERIAL.println((unsigned)bleDfuErr, HEX);
        BLINKY_SERIAL.println(F("[FALLBACK] Bootloader-mode BLE DFU advertisement may be unavailable."));
        BLINKY_SERIAL.println(F("[FALLBACK] App-mode `bootloader ble` command still works via NUS."));
      }
    }
    SafeBootWatchdog::feed();
    // NUS peripheral — bidirectional serial-over-BLE for fleet server.
    // GATT ORDER MATTERS: DFU, DIS, NUS are registered in the same order as
    // every earlier firmware so their attribute handles are unchanged. A
    // client with a cached GATT table (BlueZ caches unbonded devices; the
    // fleet server only clears it on reconnects, best-effort) would
    // otherwise write commands to shifted handles and lose NUS entirely.
    bleNus.begin();
    bleNus.setLineCallback([](const char* line) {
        if (console) {
            console->handleCommand(line);
        }
    });
    console->setBleNus(&bleNus);
    SerialConsole::logDebug(F("BLE NUS peripheral initialized"));

    // Record service — APPENDED after NUS (new handles only; existing ones
    // untouched), before advertising starts so the table is complete
    // before any central connects.
    recordStream.begin(audioController, &audioController->getMicForTuning());
    console->setRecordStream(&recordStream);
    SafeBootWatchdog::feed();

    bleNus.startAdvertising();

    // Passive scanner — receives fleet broadcasts from ESP32-S3 gateway
    bleScanner.begin();
    bleScanner.setCommandCallback([](const char* payload, size_t len) {
        if (console) {
            console->handleCommand(payload);
        }
    });
    console->setBleScanner(&bleScanner);
    SerialConsole::logDebug(F("BLE scanner initialized"));
  }  // bleReady
#elif defined(BLINKY_PLATFORM_ESP32S3)
  // BLE on ESP32-S3 requires external NimBLE-Arduino v2.3.8+ (pinned 2.5.2)
  // to fix NimBLE porting layer crash (arduino-esp32 #12357, #12362).
  // No fleet broadcaster: BleAdvertiser's `ble broadcast` replaced the advertising data
  // (dropping the NUS UUID and name) and held the loop ~150 ms, so it is off on the S3
  // until fleet broadcast is redesigned (the S3 has no fleet scanner either).
  // NUS peripheral — bidirectional serial-over-BLE (as on the nRF52840), under the
  // nRF52840's name scheme; the hardware-unique part is the eFuse MAC (json info "sn").
  {
    char bleName[32];
    const auto& storedDev = configStorage.getDeviceConfig();
    const uint32_t sn = static_cast<uint32_t>(ESP.getEfuseMac() & 0xFFFFFFFFULL);
    if (configStorage.isDeviceConfigValid()
        && storedDev.deviceId[0] != '\0'
        && strcmp(storedDev.deviceId, "none") != 0) {
      snprintf(bleName, sizeof(bleName), "Blinky-%.16s-%02lX",
               storedDev.deviceId, (unsigned long)(sn & 0xFF));
    } else {
      snprintf(bleName, sizeof(bleName), "Blinky-%04lX", (unsigned long)(sn & 0xFFFF));
    }
    bleNus.begin(bleName);
  }
  bleNus.setLineCallback([](const char* line) {
      if (console) {
          console->handleCommand(line);
      }
  });
  // Wire BLE NUS TX as TeeStream secondary — serial output goes to both
  // USB Serial and BLE NUS, enabling bidirectional serial-over-BLE.
  console->setBleNus(&bleNus);
  // No Wi-Fi. The unauthenticated TCP command server (and the credential commands
  // that started it) is gone until a real, authenticated design lands
  // (docs/NEXTGEN_ESP32S3_PLAN.md). Nothing in the sketch uses the WiFi library, so the
  // radio is never initialised: BLE is the only radio on. No network firmware upload either:
  // only signed, released firmware reaches a device. Signed ESP32-S3 OTA with
  // rollback is a later phase (#50); the partition table already has both app slots.
  SerialConsole::logDebug(F("ESP32-S3 BLE initialized (Wi-Fi off)"));
#endif

  // FIX: Reset frame timing to prevent stale state from previous boot
  lastMs = 0;

  // The mic has been capturing since audioController->begin(), seconds ago;
  // its 128 ms ring overflowed long since. Start the loop from "now" and
  // don't count that as an overrun (#275). Last thing before loop().
  if (audioController) {
    const uint32_t dropped = audioController->discardSetupBacklog();
    BLINKY_SERIAL.print(F("[BOOT] Mic backlog from setup dropped: "));
    BLINKY_SERIAL.print(dropped);
    BLINKY_SERIAL.println(F(" samples (not an overrun)"));
  }

  BLINKY_SERIAL.println(F("Ready."));
  // NOTE: SafeBootWatchdog::markStable() is intentionally NOT called here.
  // Deferred to loop() once millis() >= 60000 — a runtime crash that happens
  // after setup() completes but before that point should still count toward
  // the boot-fail threshold and eventually trigger BLE DFU recovery on sealed
  // devices. See docs/BOOTLOADER_WORKFLOW.md §5b (F3).

  BLINKY_SERIAL.print(F("[BOOT] Watchdog active, boot attempt #"));
  BLINKY_SERIAL.println(SafeBootWatchdog::getBootCount());
  // With audio as a task (the ESP32-S3's dual-core profile): the listener starts now, on its
  // core, at the end of setup(). Inline: nothing to start.
  if (audioController) audioListener().startTask();
  // The 60 fps frame clock (hal/PresentClock.h; owner, 2026-11-30: exactly 60 fps): the loop
  // renders each slot's frame at the clock's render event and the LED driver starts it at the
  // present event. Only with LEDs to present (a device in safe mode free-runs). Without it the
  // loop sleeps until its core's next tick on the ESP32-S3 (hal/esp32s3/LoopTick.h), or one
  // slot's time on the nRF52840 (its listener runs below the loop and needs the rest).
  bool frameClock = false;
  if (validDeviceConfig && leds) {
    PlatformLedStrip::setClocked(true);
#ifdef BLINKY_PLATFORM_NRF52840
    // The wire started by the clock's compare through the PPI (hal/nrf52840/PresentClock.h):
    // without free PPI channels it falls back to the transmit task starting it, as on the S3.
    static const nrf52840::PresentClock::HardwareStart hwStart = {
        &PlatformLedStrip::enableHardwareStart, &PlatformLedStrip::presentedFromIsr};
    frameClock = platform::PresentClock::begin(&PlatformLedStrip::presentFromIsr, &hwStart);
#else
    frameClock = platform::PresentClock::begin(&PlatformLedStrip::presentFromIsr);
#endif
    // The late hit layer (render/HitLayer.h): a hit decided after this slot's body was rendered
    // still flashes in it, lifted at the present event.
    if (frameClock) PlatformLedStrip::setLateLayer(&hitLayerLift);
    if (!frameClock) {
      PlatformLedStrip::setClocked(false);
      BLINKY_SERIAL.println(F("[ERROR] PresentClock: no hardware frame clock: the loop free-runs, frames not paced at 60 fps"));
    }
  }
#ifdef BLINKY_PLATFORM_ESP32S3
  if (!frameClock && !esp32s3::LoopTick::begin()) {
    BLINKY_SERIAL.println(F("[ERROR] LoopTick: no tick-hook slot on the loop's core: the loop sleeps with vTaskDelay(1), frames 1-2 ms"));
  }
#endif
}

void loop() {
  SafeBootWatchdog::feed();  // Keep hardware WDT alive

  // Deferred markStable: keep the boot-fail counter armed for the first 60s
  // of runtime, so that a crash shortly after setup() still counts toward the
  // BLE DFU recovery threshold (F3 in docs/BOOTLOADER_WORKFLOW.md §5b). After
  // 60s of stable uptime we assume the boot succeeded and clear the counter.
  static bool stableMarked = false;
  if (!stableMarked && millis() >= 60000) {
    SafeBootWatchdog::markStable();
    // Also clear the BL's app-handshake watchdog (OPEN_ISSUES §3.1). The BL
    // encodes a boot-attempt counter as GPREGRET=0x1N (N=count); we clear
    // it here to signal "the app reached steady state, no need to force
    // DFU on the next reset." Older bootloaders never write the 0x1N
    // pattern, so the clear's pattern check returns false and this is a
    // forward-compatible no-op for fleet devices not yet on the new BL.
    // Note: SafeBootWatchdog::begin() also clears at boot (load-bearing
    // for the §3.1 contract); this 60 s clear is defense in depth.
    SafeBootWatchdog::clearBootAttemptCounter();
    stableMarked = true;
    if (SerialConsole::getGlobalLogLevel() >= LogLevel::INFO) {
      BLINKY_SERIAL.println(F("[BOOT] Marked stable (60s uptime) — boot-fail counter cleared"));
    }
  }

  // Flash-backed crash counter — separately clears at 5min uptime (F4).
  // Two thresholds because: the in-RAM GPREGRET2 counter wipes on power-on so
  // 60s is enough; the flash counter persists, so we want stronger evidence
  // (5 min) that the device is genuinely stable before clearing it.
  RebootFrequencyCounter::tickStable(millis());

  // Per-device "next generator" button. No-op if buttonPin == 0 in config.
  // Poll every loop iter — debounce lives inside GeneratorButton, so this
  // is just a cheap digitalRead + timestamp check on most iterations.
  if (generatorButton.poll()) {
    GeneratorButton::cycleGenerator(pipeline);
    if (SerialConsole::getGlobalLogLevel() >= LogLevel::INFO) {
      LineBuffer line(BLINKY_SERIAL);
      line.print(F("[BUTTON] Generator -> "));
      line.println(pipeline->getGeneratorName());
    }
  }

  uint32_t now = millis();
  float dt = (lastMs == 0) ? Constants::DEFAULT_FRAME_TIME : (now - lastMs) * 0.001f;

  // FPS counter — always-on (cheap), queryable via `json info`. The serial
  // print remains log-level-gated so production output isn't noisy, but the
  // underlying counters are always tracked so any operator can read them.
  // Required for v36-fmax (#136) merge gate: ≥30 fps under typical load.
  LoopMetrics::tick(now);
  FrameTiming::tick(micros());  // the same interval in us, for `json frametime` (jitter)
  // Heap stats for `json info`, sampled here because on the nRF52840 only the
  // loop task can walk the newlib heap safely. See hal/MemTelemetry.h.
  static uint32_t lastHeapSampleMs = 0;
  if (lastHeapSampleMs == 0 || now - lastHeapSampleMs >= 1000) {
    lastHeapSampleMs = now ? now : 1;
    MemTelemetry::sampleHeap();
    platform::Info::sampleCpu();  // json info cpuLoad / taskCpu (ESP32-S3; a no-op on the nRF52840)
#ifdef BLINKY_PLATFORM_NRF52840
    MallocLock::reportIsrAllocs();
#endif
  }
  static uint32_t lastFpsLogMs = 0;
  if (SerialConsole::getGlobalLogLevel() >= LogLevel::INFO &&
      LoopMetrics::getLastWindowMs() != lastFpsLogMs &&
      LoopMetrics::getLastWindowMs() != 0) {
    lastFpsLogMs = LoopMetrics::getLastWindowMs();
    LineBuffer line(BLINKY_SERIAL);  // one write: a line can't be split (#23)
    line.print(F("[FPS] "));
    line.print(LoopMetrics::getFps(), 1);
    line.print(F(" fps  frame: "));
    line.print(LoopMetrics::getMinFrameMs());
    line.print(F("-"));
    line.print(LoopMetrics::getMaxFrameMs());
    line.print(F("ms  acf="));
    line.print(audioController ? audioController->getLastAcfMs() : 0);
    line.print(F("+"));
    line.print(audioController ? audioController->getLastPlpMs() : 0);
    line.println(F("ms"));
  }

  // Frame time diagnostics: only warn for unexpectedly long frames.
  // When NN inference is active (~98ms per frame), long frames are expected
  // and warnings would flood serial output, corrupting JSON streams.
  // Only warn when frame time exceeds 200ms (indicates actual performance issue).
  if (dt > 0.2f) {
    if (SerialConsole::getGlobalLogLevel() >= LogLevel::WARN) {
      LineBuffer line(BLINKY_SERIAL);
      line.print(F("[WARN] Frame time: "));
      line.print((now - lastMs));
      line.println(F("ms"));
    }
  }

  // No upper clamp (#259): dt is real elapsed time, and everything that
  // takes it keeps absolute time (closed-form envelopes, sample-clocked
  // rhythm, FakeAudio's measure clock). Only a 0 ms frame is floored.
  if (dt < Constants::MIN_FRAME_TIME) dt = Constants::MIN_FRAME_TIME;
  lastMs = now;

  // The audio listener's step: the console's audio changes, the tracker's update (mic +
  // rhythm tracking), the result to the renderer, the TRANSIENT / NN debug lines. Inline
  // here (the ESP32-S3's single-core profile); as a task (the nRF52840, below the loop; the
  // ESP32-S3's dual-core profile, on its own core) the listener task does this.
  if (Listener::kStepsInLoop && audioController) {
    audioListener().step(dt);
  }
#ifdef BLINKY_PLATFORM_NRF52840
  // Record mode: queue this frame's analysis + periodic status (no-op when idle).
  recordStream.onLoop();
#endif

  // The loop's wait. On the frame clock: until the next slot's render event (it sets RenderClock to the slot's
  // presentation time). Otherwise until the loop core's next tick (ESP32-S3), or one slot's
  // time (nRF52840: the listener runs below the loop and needs the CPU the loop leaves).
  if (platform::PresentClock::active()) {
    platform::PresentClock::waitRenderSlot();
  } else {
#ifdef BLINKY_PLATFORM_ESP32S3
    esp32s3::LoopTick::wait();
#else
    vTaskDelay(pdMS_TO_TICKS(16));
#endif
  }

  // Advance fake audio clock when enabled
  fakeAudio.update(dt);

  // Track charging-state transitions. Skipped entirely on non-battery
  // devices where `battery` is null — no ADC read, no GPIO poll, no
  // comparison work per loop iteration. The previous form
  // (`battery ? battery->isCharging() : false`) was already cheap on
  // non-battery devices, but wrapping the whole block makes the
  // dead-code-elimination intent unambiguous and means the
  // `prevChargingState` comparison also doesn't run.
  if (battery) {
    bool currentChargingState = battery->isCharging();
    if (currentChargingState != prevChargingState) {
      if (currentChargingState) {
        SerialConsole::logInfo(F("Charging started"));
      } else {
        SerialConsole::logInfo(F("Charging stopped"));
      }
      prevChargingState = currentChargingState;
    }
  }

  // Render current generator through the effect pipeline (only if valid config)
  if (validDeviceConfig) {
    renderFrame();

    // Auto-save dirty settings to flash (debounced)
    if (audioController && pipeline) {
      Fire* fireGen = pipeline->getFireGenerator();
      Water* waterGen = pipeline->getWaterGenerator();
      PlasmaGlobe* plasmaGen = pipeline->getPlasmaGlobeGenerator();

      if (fireGen && waterGen && plasmaGen) {
        configStorage.saveIfDirty(
          fireGen->getParams(),
          waterGen->getParams(),
          plasmaGen->getParams(),
          audioController->getMicForTuning(),
          audioController
        );
      }
    }
  } else {
    // Safe mode: blink built-in LED as heartbeat
    static uint32_t lastHeartbeat = 0;
    if (now - lastHeartbeat > 1000) {
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      lastHeartbeat = now;
    }
  }


  // Handle serial commands via SerialConsole (always active)
  if (console) {
    console->update();
  }

  // Process wireless data
#ifdef BLINKY_PLATFORM_NRF52840
  if (bleReady) {
    bleNus.update();       // NUS peripheral (serial-over-BLE)
    bleScanner.update();   // Fleet broadcast receiver

    // Gossip-ACK: when the scanner has accepted a NEW command_id (not an
    // idempotent re-emit), expose it in our own BLE adv's scan-response
    // manufacturer data so a fleet server can detect lagged devices and
    // re-broadcast missed commands without us holding a GATT connection.
    // The setter is a no-op when the value hasn't changed since last
    // call (cheap polling). See BLE_FLEET_RELIABILITY_PLAN.md item #5.
    bleNus.setLastAckedCommandId(bleScanner.getLastAcceptedCommandId());
  }  // bleReady
#elif defined(BLINKY_PLATFORM_ESP32S3)
  bleNus.update();  // NUS peripheral (serial-over-BLE)
#endif

  // Battery monitoring - periodic voltage check. Gated on `battery`
  // being non-null (which it is iff the device is battery-equipped per
  // the conditional allocation at setup() ~line 250). Thresholds come
  // straight from `Platform::Battery::*` — chemistry-derived
  // constants, not configurable per device.
  static uint32_t lastBatteryCheck = 0;
  if (battery && millis() - lastBatteryCheck > Constants::BATTERY_CHECK_INTERVAL_MS) {
    lastBatteryCheck = millis();
    float voltage = battery->getVoltage();
    if (voltage > 0 && voltage < Platform::Battery::VOLTAGE_CRITICAL) {
      // Through the output ring (#23): a direct Serial print could land
      // inside a stream line already half in the USB FIFO.
      if (SerialConsole::getGlobalLogLevel() >= LogLevel::ERROR) {
        BLINKY_SERIAL.print(F("[ERROR] CRITICAL BATTERY: "));
        BLINKY_SERIAL.print(voltage);
        BLINKY_SERIAL.println(F("V"));
      }
    } else if (voltage > 0 && voltage < Platform::Battery::VOLTAGE_LOW) {
      if (SerialConsole::getGlobalLogLevel() >= LogLevel::WARN) {
        BLINKY_SERIAL.print(F("[WARN] Low battery: "));
        BLINKY_SERIAL.print(voltage);
        BLINKY_SERIAL.println(F("V"));
      }
    }
  }

}
