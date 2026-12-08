#pragma once

/**
 * BlinkyImplementations.h - Include all implementation files
 *
 * Arduino IDE doesn't automatically compile .cpp files in subdirectories.
 * This file includes all implementations to ensure they're compiled.
 *
 * ARCHITECTURE STATUS:
 * ✅ Core: Generator→Effect(optional)→Render pipeline operational
 * ✅ Fire: Particle-based fire with audio reactivity
 * ✅ Water: Flowing water effects (float hit interface)
 * ✅ Lightning: Electric bolt effects (float hit interface)
 * ✅ Effects: HueRotation, NoOp
 * ✅ Hardware: AdaptiveMic, BatteryMonitor, SerialConsole
 * ✅ ConfigStorage: Flash persistence (nRF52)
 * ✅ SettingsRegistry: Unified settings management
 * ⚠️  IMUHelper: Disabled (LSM6DS3 library dependency)
 */

// Core data types
#include "types/BlinkyAssert.cpp"
#include "types/PixelMatrix.cpp"

// Math implementations
#include "math/SimplexNoise.cpp"

// Physics implementations
#include "physics/PhysicsContext.cpp"

// Particle implementations (one file at present — holds the runtime-tunable
// MAX_PARTICLE_VELOCITY definition that Particle.h externs)
#include "particles/Particle.cpp"

// Generator implementations
#include "generators/Fire.cpp"
#include "generators/Water.cpp"
#include "generators/PlasmaGlobe.cpp"
#include "generators/Audio.cpp"

// Effect implementations
#include "effects/HueRotationEffect.cpp"
// Note: NoOpEffect is header-only

// Render implementations
#include "render/EffectRenderer.cpp"
#include "render/RenderPipeline.cpp"

// HAL implementations
#include "hal/hardware/Nrf52PwmLedStrip.cpp"  // Async PWM driver (nRF52840, for high-LED-count devices)
// NOTE: Nrf52PdmMic.cpp is in sketch root for separate compilation (avoids pinDefinitions.h conflict on nRF52 mbed core)
// On ESP32-S3 the I2S library has no such conflict so Esp32PdmMic.cpp compiles normally here.
#include "hal/Platform.h"
#ifdef BLINKY_PLATFORM_ESP32S3
  #include "hal/hardware/Esp32PdmMic.cpp"
  #include "hal/hardware/Esp32RmtLedStrip.cpp"  // Async RMT driver (ESP32-S3)
#endif

// Input implementations
#include "inputs/AdaptiveMic.cpp"
#include "inputs/BatteryMonitor.cpp"
#include "inputs/IMUHelper.cpp"     // Stub mode without LSM6DS3; define IMU_ENABLED to activate
#include "inputs/SerialOut.cpp"     // Non-blocking USB serial output (#23)
#include "inputs/SerialConsole.cpp"

// Configuration implementations
#include "config/SettingsJournal.cpp"   // Erase-free settings saves (#49)
#include "config/NrfJournalFlash.cpp"   // Its nRF52840 flash (SoftDevice API)
#include "config/ConfigStorage.cpp"     // Persistent settings storage
#ifdef BLINKY_PLATFORM_NRF52840
#include "hal/nrf52840/ConfigBackend.cpp"  // Its storage: the settings journal + /config.bin
#include "hal/nrf52840/PresentClock.cpp"  // The 60 fps hardware frame clock (RTC2: render + present events)
#include "hal/nrf52840/FaultCapture.cpp"  // HardFault_Handler: the fault's registers kept for the next boot
#elif defined(BLINKY_PLATFORM_ESP32S3)
#include "hal/esp32s3/ConfigBackend.cpp"   // Its storage: NVS
#include "hal/esp32s3/EspOtaRollback.cpp"  // Signed OTA: Arduino leaves a new image to markStable()
#include "hal/esp32s3/LoopTick.cpp"        // The render loop's sleep: until its core's next tick
#include "hal/esp32s3/PresentClock.cpp"    // The 60 fps hardware frame clock (render + present events)
#endif
#include "config/DeviceConfigLoader.cpp"  // v28: Runtime device config loading
#include "config/SettingsRegistry.cpp"  // Settings abstraction layer

// Audio processing implementations
#include "audio/SharedSpectralAnalysis.cpp"
#include "audio/AudioTracker.cpp"

// Communications implementations
#ifdef BLINKY_PLATFORM_NRF52840
  #include "hal/MallocLock.cpp"  // newlib __malloc_lock: task-safe heap (#223)
  #include "comms/BleScanner.cpp"
  #include "hal/nrf52840/BluefruitNus.cpp"  // NUS transport (core/comms/NusLink)
  #include "comms/RecordStream.cpp"
#elif defined(BLINKY_PLATFORM_ESP32S3)
  #include "hal/esp32s3/NimbleNus.cpp"     // NUS transport (core/comms/NusLink)
#endif

// Test implementations (only when testing enabled)
#ifdef ENABLE_TESTING
#include "tests/GeneratorTestRunner.cpp"
#include "render/tests/EffectRendererTest.cpp"
#include "effects/tests/GeneralEffectTests.cpp"
#include "effects/tests/HueRotationEffectTest.cpp"
#endif
