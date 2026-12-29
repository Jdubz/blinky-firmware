#pragma once

#include <Arduino.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include "AudioBus.h"
#include "SettingsMailbox.h"
#include "LoadGovernor.h"
#include "../rt/Tasks.h"
#include "../../audio/AudioTracker.h"
#include "../../inputs/SerialOut.h"      // BLINKY_SERIAL (#23)
#include "../../inputs/SerialLine.h"     // the listener task's log lines: one write each
#include "../../inputs/SerialConsole.h"  // LineBuffer, debug channels, stream room
#include "../../hal/DeviceInfo.h"        // micOverruns() for the NN line
#include "../../hal/BootHal.h"           // platform::Watchdog: the listener task is watched
#include "../../hal/DefaultHal.h"         // the fine cost clock: the NN line's cost
#include "../diag/StreamCost.h"           // json info streamNnUs
#include "../../config/Constants.h"      // MIN_FRAME_TIME
#include "../../types/BlinkyAssert.h"

/**
 * AudioListener — the audio side of the renderer/listener split
 * (docs/NEXTGEN_ESP32S3_PLAN.md; docs/ESP32_REFACTOR_PLAN.md, "AudioBus").
 *
 * One step() is everything the audio side does between two looks at the microphone:
 *   1. the console's changes waiting in the settings mailbox, at the frame boundary;
 *   2. AudioTracker::update(): every spectral frame the mic has delivered;
 *   3. the result to the renderer through the AudioBus;
 *   4. the per-onset and per-frame debug lines (TRANSIENT, the NN stream), through SerialOut.
 *
 * Inline (Mode::InlineInLoop: the ESP32-S3's single-core profile) loop() calls step() where it
 * called AudioTracker::update(), and read() is the tracker's own AudioControl by reference: the
 * same work in the same order as before the split.
 * As a task (Mode::Task) the listener task (`audio` in core/rt/TaskTable.h) calls step(), then
 * blocks until the mic delivers its next block (IPdmMic::waitForData):
 *   - ESP32-S3 dual-core profile (BLINKY_AUDIO_MODE=Task): pinned to BLINKY_CORE_AUDIO, priority
 *     above every application task and below ESP-IDF's and NimBLE's, on a core of its own;
 *   - nRF52840: on the one core, BELOW the loop, so the renderer woken by the 60 fps frame clock
 *     preempts it (hal/nrf52840/TaskHal.h); the PDM library's 256-sample block wakes it. On the ESP32-S3 a
 * DMA buffer is exactly one analysis frame, so the listener steps the moment a frame is whole
 * (it used to poll every 4 ms against 240-sample buffers: up to 18 ms late). The core's idle
 * task runs while it waits. A wait that times out (kWaitTimeoutMs: no DMA buffer, the mic has
 * stopped or never started) is counted (`json listener` waitTimeouts; the first is logged)
 * and the step runs anyway; the wait blocks even with no mic, so the listener never spins.
 * The task watchdog watches it (fed every step) next to both idle tasks and the loop task.
 *
 * The one instance is audioListener() (constructed on first use: no static-init order).
 *
 * Console (handleCommand), for the bench gates of the split (docs/NEXTGEN_ESP32S3_PLAN.md):
 *   json listener          mode, steps, the step's cost (mean / max us over the last 5 s
 *                          window), the burn setting, the load governor ("gov": level,
 *                          smoothed cost a frame, frames at each level, raises/lowers,
 *                          worst backlog; core/audio/LoadGovernor.h); as a task also the
 *                          AudioBus counters
 *   listener gov off|on    pin the load governor at Full (off) to measure an ungoverned
 *                          listener, or let it govern again (on, the default after a reboot)
 *   listener burn <us>     busy-wait this long for every spectral frame allowed the expensive
 *                          work (the NN guard: an update's last frame; and the load governor's
 *                          shedding), after the tracker: a stand-in for a heavier listener (the onset
 *                          NN costs ~12 ms a frame on the nRF52840), to load it fully. 0 (the
 *                          default, and after a reboot) turns it off; at most kMaxBurnUs a
 *                          frame. Inline it burns the render core, as the NN did.
 * As a task only (inline they would stall the renderer, so they are refused):
 *   listener stall <ms> [mid]   one stall of the listener task (vTaskDelay: its core idles),
 *                          at most kMaxStallMs; `mid` stalls it mid-publish, the AudioBus
 *                          sequence odd, so every read in that time fails (bench gate 4: the
 *                          visuals must go on in organic mode)
 *   listener off|on        stop and restart the listener's steps (audio disabled, for bench
 *                          gate 1's comparison). While off the mic's DMA overflows (counted
 *                          in audioOverruns), console audio changes wait and compound ones
 *                          fail, and the renderer runs organic mode.
 */

// The settings mailbox's bounded wait, on FreeRTOS.
struct RtosWait {
    static void sleepMs(uint32_t ms) {
        const TickType_t t = pdMS_TO_TICKS(ms);
        vTaskDelay(t ? t : 1);
    }
    static uint32_t nowMs() { return millis(); }
};

// Names only a platform with a listener task has (platform::Watchdog::watchCurrentTask(), a
// Task row for "audio"), reached through this template so they depend on Concurrent: an
// inline build (the ESP32-S3's single-core profile) never looks them up. (Not in a namespace `detail`: ArduinoJson
// pulls its own into the global scope, and the name would be ambiguous.)
template <bool Concurrent>
struct AudioListenerTaskNames {
    using Wdt = platform::Watchdog;
    static constexpr rt::TaskId kTask = rt::TaskId::Audio;
};

// The lock between the listener's latency sums and the console that prints them: a spinlock
// (platform::TaskHal::Spinlock, the ESP32-S3's portMUX) when the listener is a task on the
// other core; inline both are one task and it is empty (an empty base: no storage, so the
// inline listener is laid out as before). Hal keeps the name dependent, so an inline build
// (the ESP32-S3's single-core profile) never looks it up.
template <bool Concurrent, typename Hal = platform::TaskHal>
struct AudioListenerStatLock : Hal::Spinlock {};
template <typename Hal>
struct AudioListenerStatLock<false, Hal> {
    void lock() {}
    void unlock() {}
};

template <bool Concurrent>
class AudioListener : private AudioListenerStatLock<Concurrent> {
    using StatLock = AudioListenerStatLock<Concurrent>;

public:
    using Bus = AudioBus<Concurrent>;
    using Mailbox = SettingsMailbox<Concurrent, RtosWait>;
    static constexpr bool kConcurrent = Concurrent;
    // How long the console waits for a compound change to be taken (a frame is 16 ms).
    static constexpr uint32_t kCallTimeoutMs = 250;

    // Setup, once the tracker has begun.
    void begin(AudioTracker& tracker) {
        tracker_ = &tracker;
        attach(std::integral_constant<bool, Concurrent>());
    }

    // The listener's step (see above). dt: seconds since the previous step.
    void step(float dt) {
        const uint32_t t0 = micros();
        mailbox_.drain();
        tracker_->setLoadShed(gov_.halfExpensive(), gov_.noExpensive(), gov_.deferTempo());
        tracker_->update(dt);
        burn();
        publish(std::integral_constant<bool, Concurrent>());
        noteOnsetLatency();
        debugLines(millis());
        const uint32_t cost = micros() - t0;
        noteStep(cost, millis());
        governStep(cost);
    }

    // `json listener` and `listener ...` (see above). False: not a listener command.
    bool handleCommand(const char* cmd, Print& out) {
        if (strcmp(cmd, "json listener") == 0 || strcmp(cmd, "listener") == 0) {
            printJson(out);
            return true;
        }
        if (strcmp(cmd, "listener gov off") == 0 || strcmp(cmd, "listener gov on") == 0) {
            // At the listener's frame boundary (the mailbox), not from the console: on the S3 noteStep()
            // changes the level on the audio task, and a pin racing it could leave shedding on while pinned.
            struct Pin {
                LoadGovernor* gov;
                bool on;
            } pin = {&gov_, cmd[14] == 'f'};
            if (!mailbox_.call([](void* a) { static_cast<Pin*>(a)->gov->pin(static_cast<Pin*>(a)->on); }, &pin,
                               kCallTimeoutMs)) {
                out.println(F("{\"error\":\"the listener did not take it in time (stalled?): not applied\"}"));
                return true;
            }
            out.print(F("{\"governor\":\""));
            out.print(gov_.pinned() ? F("pinned at full") : F("governing"));
            out.println(F("\"}"));
            return true;
        }
        if (strncmp(cmd, "listener burn", 13) == 0 && (cmd[13] == ' ' || cmd[13] == '\0')) {
            const char* arg = cmd + 13;
            while (*arg == ' ') arg++;
            char* end = nullptr;
            const long us = strtol(arg, &end, 10);
            if (*arg == '\0' || end == arg || *end != '\0' || us < 0 || us > static_cast<long>(kMaxBurnUs)) {
                out.print(F("{\"error\":\"usage: listener burn <us>, 0.."));
                out.print(kMaxBurnUs);
                out.println(F("\"}"));
                return true;
            }
            burnUs_ = static_cast<uint32_t>(us);
            out.print(F("{\"burnUs\":"));
            out.print(burnUs_);
            out.println(F("}"));
            return true;
        }
        return handleTaskCommand(cmd, out, std::integral_constant<bool, Concurrent>());
    }

    // Renderer: this draw's AudioControl.
    const AudioControl& read(uint32_t nowMs) {
        const AudioControl& a = bus_.read(nowMs);
        reportStale(nowMs, std::integral_constant<bool, Concurrent>());
        noteRenderRead();
        return a;
    }

    // loop() calls step() itself (inline), or the listener task does.
    static constexpr bool kStepsInLoop = !Concurrent;

    // At the end of setup(): start the listener task (as a task; inline there is none).
    // False, logged, if FreeRTOS refused it (the renderer then runs organic mode: no audio).
    bool startTask() { return startTask(std::integral_constant<bool, Concurrent>()); }

    // Between steps (ms): a quarter of a spectral frame.
    static constexpr uint32_t kStepSleepMs = 4;      // only if the mic can't wake the task
    static constexpr uint32_t kWaitTimeoutMs = 100;  // ~6 DMA buffers: the mic has stopped
    static constexpr uint32_t kMaxStallMs = 5000;  // far under the 15 s task watchdog

    Mailbox& settings() { return mailbox_; }
    Bus& bus() { return bus_; }

    // The late hit layer (render/HitLayer.h, the LED transmit task): the newest hit the
    // renderer's frames haven't drawn yet, its strength and when it happened. As a task only
    // (inline, the renderer reads the tracker itself, so there is no later hit to show).
    bool lateHit(float& strength, uint32_t& us) const { return lateHit(strength, us, std::integral_constant<bool, Concurrent>()); }

    // A frame's burn: just under a 16 ms spectral frame, so the listener still keeps up.
    static constexpr uint32_t kMaxBurnUs = 14000;

private:
    void attach(std::false_type) { bus_.attach(tracker_->getControl()); }

    // --- The listener task (concurrent only) ---
    using Wdt = typename AudioListenerTaskNames<Concurrent>::Wdt;

    bool startTask(std::false_type) { return true; }
    bool startTask(std::true_type) {
        if (rt::start<AudioListenerTaskNames<Concurrent>::kTask>(taskMain, this, &task_)) return true;
        BLINKY_ASSERT(false, "audio listener task not started (out of heap): no audio");
        return false;
    }
    static void taskMain(void* self) { static_cast<AudioListener*>(self)->run(); }
    void run() {
        const int err = Wdt::watchCurrentTask();
        if (err != 0) logWatchdogRefused(err);
        // The mic must be able to wake this task (the ESP32-S3's I2S DMA can). Without it the
        // listener would step on a timer again: say so, and do that.
        const bool waits = tracker_->getMicForTuning().supportsWaitForData();
        if (!waits) {
            SerialLine::write(BLINKY_SERIAL, "[ERROR] audio listener: the mic can't wake it (IPdmMic::waitForData); stepping every 4 ms, frames up to 4 ms late");
        }
        uint32_t prevUs = micros();
        for (;;) {
            Wdt::feed();
            if (off_) {
                vTaskDelay(pdMS_TO_TICKS(10));
                prevUs = micros();
                continue;
            }
            const uint32_t nowUs = micros();
            float dt = (nowUs - prevUs) * 1e-6f;
            prevUs = nowUs;
            if (dt < Constants::MIN_FRAME_TIME) dt = Constants::MIN_FRAME_TIME;
            const uint32_t stall = takeStall(false);
            if (stall) stallFor(stall, false);
            step(dt);
            // At the governor's top level the listener can't keep up even shedding: give the
            // core's idle task one tick, so the task watchdog (which watches it) never resets
            // the chip for a busy core. Audio is being lost by then anyway (overruns count it).
            if (gov_.mustYield()) vTaskDelay(1);
            if (!waits) {
                vTaskDelay(pdMS_TO_TICKS(kStepSleepMs));
            } else if (!tracker_->getMicForTuning().waitForData(kWaitTimeoutMs)) {
                // Once: every later timeout is only counted (`json listener` waitTimeouts).
                if (waitTimeouts_++ == 0) logNoMicData();
            }
        }
    }
    // Not inlined into run(), whose frame lives under every step (debugLines()).
    __attribute__((noinline)) static void logWatchdogRefused(int err) {
        char line[112];
        snprintf(line, sizeof(line), "[ERROR] audio listener: task watchdog refused it (err %d): a hung listener would go unnoticed", err);
        SerialLine::write(BLINKY_SERIAL, line);
    }
    __attribute__((noinline)) static void logNoMicData() {
        char line[160];
        snprintf(line, sizeof(line),
                 "[ERROR] audio listener: no mic data in %lu ms (the mic stopped, or never started): stepping on silence, visuals without audio",
                 static_cast<unsigned long>(kWaitTimeoutMs));
        SerialLine::write(BLINKY_SERIAL, line);
    }

    // A pending `listener stall` (one word: ms, bit 31 = mid-publish), taken once where it
    // applies: at the start of a step, or between the bus's two publish halves.
    static constexpr uint32_t kStallMid = 0x80000000u;
    uint32_t takeStall(bool mid) {
        const uint32_t s = stall_;
        if (s == 0 || ((s & kStallMid) != 0) != mid) return 0;
        stall_ = 0;
        return s & ~kStallMid;
    }
    __attribute__((noinline)) void stallFor(uint32_t ms, bool mid) {   // out of run()'s frame (debugLines())
        char line[80];
        snprintf(line, sizeof(line), "[BENCH] audio listener: stalling %lu ms%s",
                 static_cast<unsigned long>(ms), mid ? " mid-publish" : "");
        SerialLine::write(BLINKY_SERIAL, line);
        vTaskDelay(pdMS_TO_TICKS(ms));  // blocks: the core's idle task runs, the watchdog is fed after
        Wdt::feed();
    }

    bool handleTaskCommand(const char* cmd, Print& out, std::false_type) {
        if (strncmp(cmd, "listener ", 9) != 0) return false;
        out.println(F("{\"error\":\"audio runs inline in loop() in this build: no listener task to stall or stop\"}"));
        return true;
    }
    bool handleTaskCommand(const char* cmd, Print& out, std::true_type) {
        if (strcmp(cmd, "listener off") == 0 || strcmp(cmd, "listener on") == 0) {
            off_ = (cmd[10] == 'f');
            BLINKY_SERIAL.println(off_ ? F("[BENCH] audio listener off: no audio, visuals in organic mode")
                                       : F("[BENCH] audio listener on"));
            out.print(F("{\"off\":"));
            out.print(off_ ? F("true") : F("false"));
            out.println(F("}"));
            return true;
        }
        if (strncmp(cmd, "listener stall", 14) == 0 && (cmd[14] == ' ' || cmd[14] == '\0')) {
            const char* arg = cmd + 14;
            while (*arg == ' ') arg++;
            char* end = nullptr;
            const long ms = strtol(arg, &end, 10);
            while (*end == ' ') end++;
            const bool mid = strcmp(end, "mid") == 0;
            if (end == arg || (*end != '\0' && !mid) || ms < 1 || ms > static_cast<long>(kMaxStallMs)) {
                out.print(F("{\"error\":\"usage: listener stall <ms> [mid], 1.."));
                out.print(kMaxStallMs);
                out.println(F("\"}"));
                return true;
            }
            stall_ = static_cast<uint32_t>(ms) | (mid ? kStallMid : 0u);
            out.print(F("{\"stallMs\":"));
            out.print(ms);
            out.print(F(",\"mid\":"));
            out.print(mid ? F("true") : F("false"));
            out.println(F("}"));
            return true;
        }
        if (strncmp(cmd, "listener ", 9) == 0) {
            out.println(F("{\"error\":\"usage: listener burn <us> | stall <ms> [mid] | off | on\"}"));
            return true;
        }
        return false;
    }

    // Renderer: say when it enters organic mode for stale audio, and when audio is back.
    void reportStale(uint32_t, std::false_type) {}
    void reportStale(uint32_t nowMs, std::true_type) {
        const typename Bus::Stats& s = bus_.stats();
        if (s.staleEpisodes != staleLogged_) {  // a new episode (never the boot wait)
            staleLogged_ = s.staleEpisodes;
            staleSinceMs_ = nowMs - s.ageMs;
            inStale_ = true;
            char line[128];
            snprintf(line, sizeof(line),
                     "[ERROR] AudioBus: no audio frame for %lu ms: the visuals run as in silence",
                     static_cast<unsigned long>(s.ageMs));
            SerialLine::write(BLINKY_SERIAL, line);  // one write: the listener task writes too
            BLINKY_ASSERT(off_, "AudioBus: the audio listener stalled");   // off_: stopped by the bench command
        } else if (inStale_ && !s.stale) {
            inStale_ = false;
            char line[96];
            snprintf(line, sizeof(line), "[INFO] AudioBus: audio frames again after %lu ms",
                     static_cast<unsigned long>(nowMs - staleSinceMs_));
            SerialLine::write(BLINKY_SERIAL, line);
        }
    }

    // Once for every frame allowed the expensive work, as the NN it stands in for would run: the
    // NN guard and the load governor's shedding apply to it too.
    void burn() {
        const uint32_t us = burnUs_ * static_cast<uint32_t>(tracker_->getExpensiveFramesThisUpdate());
        if (us == 0) return;
        const uint32_t t0 = micros();
        while (micros() - t0 < us) {
        }
    }

    // The load governor (core/audio/LoadGovernor.h): this step's cost, its frames, and the
    // frames' worth of mic samples waiting when it began (1 = up to date). A change of level
    // is logged: it is rare, and it means the listener is shedding work (or stopped).
    __attribute__((noinline)) void governStep(uint32_t costUs) {   // out of run()'s frame (debugLines())
        const uint32_t fft = static_cast<uint32_t>(SpectralConstants::FFT_SIZE);
        // Backlog only as a task: inline (the ESP32-S3's single-core profile) the samples wait
        // behind the loop's render and saves, not the listener's work, and shedding audio work
        // wouldn't help.
        const uint32_t backlog = Concurrent ? (tracker_->getPendingAtStart() + fft - 1) / fft : 1;
        const LoadGovernor::Level before = gov_.level();
        // Where the listener shares its core with the renderer (the nRF52840: a task below the
        // loop), a step's wall time includes the renderer's and the SoftDevice's, so it can't say
        // whether the listener keeps up: only the backlog can, and the governor sheds on that
        // alone (cost 0: never "hot", and it lowers once the backlog is gone).
        const uint32_t cost = platform::TaskHal::kListenerOwnsCore ? costUs : 0u;
        gov_.noteStep(cost, static_cast<uint32_t>(tracker_->getFramesThisUpdate()), backlog);
        if (gov_.level() != before) {
            static const char* const kNames[LoadGovernor::kLevels] = {
                "full", "NN on every other frame", "+ tempo decisions halved", "shedding all NN work, yielding"};
            char line[128];
            snprintf(line, sizeof(line), "[%s] audio load: level %d (%s), %lu us a frame, backlog %lu",
                     gov_.level() > before ? "WARN" : "INFO", static_cast<int>(gov_.level()),
                     kNames[gov_.level()], static_cast<unsigned long>(gov_.emaUs()),
                     static_cast<unsigned long>(backlog));
            SerialLine::write(BLINKY_SERIAL, line);
        }
    }

    // The step's cost over windows of 5 s: the last closed window's mean and max.
    void noteStep(uint32_t us, uint32_t nowMs) {
        steps_++;
        costSum_ += us;
        costN_++;
        if (us > costMax_) costMax_ = us;
        if (nowMs - costStartMs_ >= 5000) {
            costMean_ = costSum_ / costN_;  // costN_ >= 1: this step counted
            costMaxClosed_ = costMax_;
            costSum_ = costN_ = costMax_ = 0;
            costStartMs_ = nowMs;
        }
    }

    // -- the onset latency budget (`json listener` onsetLatency) ----------------------------
    // For every step that fired an onset, since boot: how long its mic samples had waited
    // before the step (backlog), the step's work before the first onset was decided (pre),
    // from that decision until the renderer can see it (post: the rest of the update and the
    // publish), and until the renderer next read the audio (render). Each as mean and max, us.
    struct LatencyStat {
        uint64_t sum = 0;
        uint32_t max = 0;
        void add(uint32_t us) {
            sum += us;
            if (us > max) max = us;
        }
    };

    void noteOnsetLatency() {
        if (tracker_->getOnsetsThisUpdate() <= 0) return;
        const uint32_t now = micros();
        const uint32_t pick = tracker_->getFirstPickUs();
        // 16 kHz: 62.5 us per sample waiting (SpectralConstants::SAMPLE_RATE).
        const uint32_t backlogUs = static_cast<uint32_t>(tracker_->getPendingAtStart() * 1000000ULL /
                                                         static_cast<uint32_t>(SpectralConstants::SAMPLE_RATE));
        const uint32_t preUs = pick - tracker_->getUpdateStartUs();
        StatLock::lock();  // as a task the console copies these on the other core (printLatencyJson)
        latBacklog_.add(backlogUs);
        latPre_.add(preUs);
        latPost_.add(now - pick);
        latN_++;
        StatLock::unlock();
        __atomic_store_n(&visibleUs_, now, __ATOMIC_RELAXED);
        __atomic_store_n(&visibleSeq_, latN_, __ATOMIC_RELEASE);
    }

    // The renderer's side (its own core under the split): the first read after a step that
    // fired an onset.
    void noteRenderRead() {
        const uint32_t seq = __atomic_load_n(&visibleSeq_, __ATOMIC_ACQUIRE);
        if (seq == renderSeenSeq_) return;
        renderSeenSeq_ = seq;
        latRender_.add(micros() - __atomic_load_n(&visibleUs_, __ATOMIC_RELAXED));
        latRenderN_++;
    }

    static void printStat(Print& out, const __FlashStringHelper* name, const LatencyStat& st, uint32_t n) {
        out.print(F(",\""));
        out.print(name);
        out.print(F("\":["));
        out.print(n ? static_cast<uint32_t>(st.sum / n) : 0);
        out.print(F(","));
        out.print(st.max);
        out.print(F("]"));
    }

    // Inline the listener's side is this task's own: printed as it stands.
    void printLatencyJson(Print& out, std::false_type) {
        printLatency(out, latBacklog_, latPre_, latPost_, latN_);
    }
    // As a task, one consistent copy of it: the listener writes these on its own core, and a
    // 64-bit sum read mid-update (two 32-bit loads) or a count from another step would print
    // a wrong mean. The renderer's side (toRenderUs) is the console's own task either way.
    void printLatencyJson(Print& out, std::true_type) {
        StatLock::lock();
        const LatencyStat backlog = latBacklog_, pre = latPre_, post = latPost_;
        const uint32_t n = latN_;
        StatLock::unlock();
        printLatency(out, backlog, pre, post, n);
    }
    void printLatency(Print& out, const LatencyStat& backlog, const LatencyStat& pre,
                      const LatencyStat& post, uint32_t n) const {
        out.print(F(",\"onsetLatency\":{\"n\":"));
        out.print(n);
        printStat(out, F("backlogUs"), backlog, n);
        printStat(out, F("prePickUs"), pre, n);
        printStat(out, F("postPickUs"), post, n);
        printStat(out, F("toRenderUs"), latRender_, latRenderN_);
        out.print(F("}"));
    }

    void printJson(Print& out) {
        out.print(F("{\"mode\":\""));
        out.print(Concurrent ? (off_ ? F("off") : F("task")) : F("inline"));
        out.print(F("\",\"steps\":"));
        out.print(steps_);
        out.print(F(",\"stepUs\":"));
        out.print(costMean_);
        out.print(F(",\"stepMaxUs\":"));
        out.print(costMaxClosed_);
        out.print(F(",\"burnUs\":"));
        out.print(burnUs_);
        out.print(F(",\"waitTimeouts\":"));
        out.print(waitTimeouts_);
        printGovernorJson(out);
        printLatencyJson(out, std::integral_constant<bool, Concurrent>());
        printBusJson(out, std::integral_constant<bool, Concurrent>());
        out.println(F("}"));
    }
    // "gov": the load governor's level, its smoothed cost a frame (us), the frames processed
    // at each level since boot, its raises and lowers (backlogRaises: raised by backlog, not
    // cost), and the worst backlog seen (frames' worth of samples waiting at a step).
    void printGovernorJson(Print& out) {
        const LoadGovernor::Stats& g = gov_.stats();
        out.print(F(",\"gov\":{\"level\":"));
        out.print(static_cast<int>(gov_.level()));
        out.print(F(",\"pinned\":"));
        out.print(gov_.pinned() ? F("true") : F("false"));
        out.print(F(",\"frameUs\":"));
        out.print(gov_.emaUs());
        out.print(F(",\"framesAt\":["));
        for (int i = 0; i < LoadGovernor::kLevels; i++) {
            if (i) out.print(',');
            out.print(g.framesAt[i]);
        }
        out.print(F("],\"raises\":"));
        out.print(g.raises);
        out.print(F(",\"lowers\":"));
        out.print(g.lowers);
        out.print(F(",\"backlogRaises\":"));
        out.print(g.backlogRaises);
        out.print(F(",\"maxBacklog\":"));
        out.print(g.maxBacklog);
        out.print('}');
    }
    void printBusJson(Print&, std::false_type) {}
    void printBusJson(Print& out, std::true_type) {
        const typename Bus::Stats& s = bus_.stats();
        out.print(F(",\"bus\":{\"published\":"));
        out.print(s.published);
        out.print(F(",\"reads\":"));
        out.print(s.reads);
        out.print(F(",\"readsKept\":"));
        out.print(s.readsKept);
        out.print(F(",\"onsetSeq\":"));
        out.print(s.onsetSeq);
        out.print(F(",\"consumed\":"));
        out.print(s.consumedSeq);
        out.print(F(",\"delivered\":"));
        out.print(s.onsetsDelivered);
        out.print(F(",\"merged\":"));
        out.print(s.onsetsMerged);
        out.print(F(",\"pastRing\":"));
        out.print(s.onsetsPastRing);
        out.print(F(",\"staleEpisodes\":"));
        out.print(s.staleEpisodes);
        out.print(F(",\"stale\":"));
        out.print(s.stale ? F("true") : F("false"));
        out.print(F(",\"ageMs\":"));
        out.print(s.ageMs);
        out.print(F(",\"mailboxRefused\":"));
        out.print(mailbox_.refused());
        out.print(F("},\"stackFree\":"));  // the listener task's least free stack, bytes
        out.print(task_ ? static_cast<uint32_t>(uxTaskGetStackHighWaterMark(task_)) * sizeof(StackType_t) : 0u);
    }
    void attach(std::true_type) {}

    bool lateHit(float&, uint32_t&, std::false_type) const { return false; }
    bool lateHit(float& strength, uint32_t& us, std::true_type) const {
        uint32_t seq = 0;
        if (!bus_.peekNewestOnset(seq, strength, us)) return false;
        return static_cast<int32_t>(seq - bus_.bodySeq()) > 0 && strength > 0.0f;
    }

    void publish(std::false_type) {}  // inline: the renderer reads the tracker directly
    void publish(std::true_type) {
        const uint32_t midStall = takeStall(true);
        for (int i = 0; i < tracker_->getOnsetsThisUpdate(); i++) {
            onsetSeq_++;
            onsetRing_[onsetSeq_ % AudioFrame::kOnsetRing] = tracker_->getUpdateOnset(i);
            onsetUsRing_[onsetSeq_ % AudioFrame::kOnsetRing] = tracker_->getUpdateOnsetUs(i);
        }
        AudioFrame f;
        f.control = tracker_->getControl();
        f.publishMs = millis();
        f.onsetSeq = onsetSeq_;
        memcpy(f.onsetStrength, onsetRing_, sizeof(onsetRing_));
        memcpy(f.onsetUs, onsetUsRing_, sizeof(onsetUsRing_));
        f.periodFrames = tracker_->getPlpPeriodF();
        f.pulseDecayMs = tracker_->pulseDecayMs;
        if (midStall) {
            bus_.beginPublish();  // sequence odd: every read fails until finishPublish
            stallFor(midStall, true);
            bus_.finishPublish(f);
            return;
        }
        bus_.publish(f);
    }

    // Not inlined: the two lines' LineBuffers (768 B each) would otherwise sit in run()'s frame for the task's
    // life, under the whole of AudioTracker::update(). On the nRF52840 that put the listener's deepest path (update ->
    // processFrame -> ... -> RhythmSignals::scoreCycle) past its 4 KB stack: `json listener` stackFree 0, and the
    // overflow wrote over the heap below it (tools/check_stack_depth.py now checks that path at build time).
    __attribute__((noinline)) void debugLines(uint32_t now) {
        transientLines(now);
        nnLine(now);
        pcmLines();
    }

    // The discrete onset events, when `debug transient on`: one line per onset of the step (a step can carry one the
    // vote held and the newest frame's own), NOT audio.pulse (the generators' continuous envelope, non-zero ~60% of
    // the time in music: ~35 events/s).
    void transientLines(uint32_t now) {
        if (!SerialConsole::isDebugChannelEnabled(DebugChannel::TRANSIENT)) return;
        for (int i = 0; i < tracker_->getOnsetsThisUpdate(); i++) transientLine(now, i);
    }

    // timestampMs is when the onset was heard, never when it was confirmed (owner, 2026-12-27) nor when its frame was
    // processed. heldMs is what was taken off the time the line goes out: the vote's hold, the frames of a catch-up and
    // how late the step ran. timestampMs + heldMs is when the line went out.
    void transientLine(uint32_t now, int i) {
        const uint32_t heldMs = tracker_->getUpdateOnsetHeardAgeMs(i, now);
        // cppcheck-suppress knownConditionTrueFalse  // always room off the nRF52840 (no SerialOut)
        if (!SerialConsole::streamRoom()) {
            // The host isn't reading: skip this data line whole and count it, as the stream
            // does (#23), rather than wait for room.
            SerialConsole::streamLineDropped();
            return;
        }
        // T1.4/T1.5: gate_mask + spectral feature snapshot at firing time, so offline analysis
        // can classify TPs vs FPs by gate state and spectral signature without persist_raw
        // signal_frame replay.
        const auto& pf = tracker_->getLastPulseFeatures();
        // One write through SerialOut (#23): a line can't be split, and the floats skip printf
        // (FixedFloat, same bytes).
        LineBuffer line(BLINKY_SERIAL);
        line.print(F("{\"type\":\"TRANSIENT\",\"timestampMs\":"));
        line.print(now - heldMs);
        line.print(F(",\"heldMs\":"));
        line.print(heldMs);
        line.print(F(",\"strength\":"));
        line.printFloat(tracker_->getUpdateOnsetRaw(i), 2);
        if (!tracker_->updateOnsetHasFeatures(i)) {  // the snapshot is a later pick's
            line.println(F("}"));
            return;
        }
        line.print(F(",\"gateMask\":"));
        line.print((unsigned int)tracker_->getLastPulseGateMask());
        line.print(F(",\"features\":{\"flat\":"));
        line.printFloat(pf.flatness, 3);
        line.print(F(",\"rflux\":"));
        line.printFloat(pf.rawFlux, 3);
        line.print(F(",\"cent\":"));
        line.printFloat(pf.centroid, 3);
        line.print(F(",\"crest\":"));
        line.printFloat(pf.crest, 3);
        line.print(F(",\"roll\":"));
        line.printFloat(pf.rolloff, 3);
        line.print(F(",\"hfc\":"));
        line.printFloat(pf.hfc, 3);
        line.print(F(",\"bassR\":"));
        line.printFloat(pf.bassRatio, 2);
        line.print(F(",\"plpP\":"));
        line.printFloat(pf.plpPulse, 2);
        line.print(F(",\"plpC\":"));
        line.printFloat(pf.plpConfidence, 2);
        line.println(F("}}"));
    }

    // The NN diagnostic stream (`stream nn`): the mel bands fed to the onset detector and its
    // output, one line per step with a new spectral frame. When a step processes several
    // frames only the last is emitted: "fc" (spectral frame count) and "skip" (frames not
    // emitted since the previous NN line) make those gaps explicit so offline replay can
    // exclude them (#170). Emitting every frame would add 10-50 ms of formatting per extra
    // frame on the nRF52840 (#171).
    // Format: {"type":"NN","ts":<ms>,"fc":<frame>,"skip":<n>,"ovr":<n>,"mel":[NUM_MEL_BANDS
    // floats],"onset":<float>,"nna":<float>,"nn":<0|1>,"bpm":<float>,"phase":<float>,
    // "rstr":<float>,"lvl":<float>,"gain":<float>,"flat":<float>,"rflux":<float>}
    //   "onset" gated pulse strength (non-zero only on onset events)
    //   "nna"   raw NN activation (continuous 0-1, before picking)
    //   "nn"    1 if the NN is loaded, 0 for the stub
    void nnLine(uint32_t now) {
        const bool on = SerialConsole::nnStreamEnabled();
        // A fresh `stream nn` starts with skip = 0. Re-sending it while on must not re-emit
        // the last frame: replay treats a repeated fc as a fatal counter reset.
        const bool first = on && !nnWasOn_;
        nnWasOn_ = on;
        if (!on) return;
        // Skip all formatting with no host on USB (SerialOut would discard the line).
        if (!Serial) {
            if (first) nnWasOn_ = false;  // still owe the first line
            return;
        }
        const SharedSpectralAnalysis& spectral = tracker_->getSpectral();
        const uint32_t fc = spectral.getFrameCount();
        if (!first && fc == lastNnFrameCount_) return;  // no new frame this step
        // cppcheck-suppress knownConditionTrueFalse  // always room off the nRF52840 (no SerialOut)
        if (!SerialConsole::streamRoom()) {
            // The host isn't draining: skip this frame's line, counted once. lastNnFrameCount_
            // stays, so the next line's "skip" covers it.
            if (fc != nnDroppedFc_) {
                nnDroppedFc_ = fc;
                SerialConsole::streamLineDropped();
            }
            if (first) nnWasOn_ = false;  // still owe the first line
            return;
        }
        // Its cost on this task (json info streamNnUs; core/diag/StreamCost.h): formatting and the write.
        const uint32_t t0 = DefaultHal::time().costTicks();
        const uint32_t skip = first ? 0 : fc - lastNnFrameCount_ - 1;
        lastNnFrameCount_ = fc;
        const float* mel = spectral.getRawMelBands();
        const AdaptiveMic& mic = tracker_->getMic();

        LineBuffer line(BLINKY_SERIAL);
        line.print(F("{\"type\":\"NN\",\"ts\":"));
        line.print(now);
        line.print(F(",\"fc\":"));
        line.print(fc);
        line.print(F(",\"skip\":"));
        line.print(skip);
        // Mic-ring overruns since boot: fc still counts up by one per frame, but audio was
        // lost, so the timeline drifts. Replay refuses label scoring when this rises during a
        // capture.
        line.print(F(",\"ovr\":"));
        line.print(DeviceInfo::micOverruns());
        line.print(F(",\"mel\":["));
        for (int i = 0; i < SpectralConstants::NUM_MEL_BANDS; i++) {
            if (i > 0) line.print(',');
            line.printFloat(mel[i], 4);
        }
        line.print(F("],\"onset\":"));
        line.printFloat(tracker_->getLastOnsetStrength(), 4);
        line.print(F(",\"nna\":"));
        line.printFloat(tracker_->getFrameOnsetNN().getLastOnset(), 4);
        line.print(F(",\"nn\":"));
        line.print(tracker_->getFrameOnsetNN().isReady() ? 1 : 0);
        line.print(F(",\"bpm\":"));
        line.printFloat(tracker_->getCurrentBpm(), 1);
        line.print(F(",\"phase\":"));
        line.printFloat(tracker_->getControl().phase, 4);
        line.print(F(",\"rstr\":"));
        line.printFloat(tracker_->getControl().rhythmStrength, 3);
        line.print(F(",\"lvl\":"));
        line.printFloat(mic.getLevel(), 3);
        line.print(F(",\"gain\":"));
        line.print(mic.getHwGain());
        // Hybrid features: the exact values fed into the NN this frame. b136+: "flat" is the
        // RAW (pre-compressor) flatness the NN consumes, matching the Python training
        // pipeline; pre-b136 captures stream the compressed flatness (gap 4), so offline
        // replay of old captures must read the build stamp first.
        line.print(F(",\"flat\":"));
        line.printFloat(spectral.getRawFlatness(), 4);
        line.print(F(",\"rflux\":"));
        line.printFloat(spectral.getRawSpectralFlux(), 4);
        line.println(F("}"));
        StreamCost::nnLine().add(
            (DefaultHal::time().costTicks() - t0) / DefaultHal::time().costTicksPerUs(), millis());
    }

    // `stream pcm`: the mic's raw samples, every whole block waiting (inputs/PcmStream.h has the format). Without room for
    // a line the block stays in the mic's ring and goes out at a later step. Not inlined: 1.3 KB of buffers.
    // Whether a host is there is SerialOut's to judge: on the ESP32-S3 `Serial` reads false for milliseconds at a time
    // (UsbLinkGate.h), and stopping on it lost 48 ms each time (the box's first capture, 2026-12-13).
    __attribute__((noinline)) void pcmLines() {
        const bool on = SerialConsole::pcmStreamEnabled();
        const AdaptiveMic& mic = tracker_->getMic();
        if (on && !pcmWasOn_) mic.startPcm(pcm_);
        pcmWasOn_ = on;
        if (!on) return;
        static_assert(PcmStream::MAX_LINE <= LineBuffer::CAPACITY, "a PCM line goes out in one write");
        int16_t block[PcmStream::BLOCK];
        uint32_t first = 0;
        const uint32_t lost = pcm_.samplesLost();
        // cppcheck-suppress knownConditionTrueFalse  // always room off the nRF52840 (no SerialOut)
        while (SerialConsole::streamRoom() && mic.nextPcm(pcm_, block, first)) {
            LineBuffer line(BLINKY_SERIAL);
            line.print(F("{\"type\":\"PCM\",\"i\":"));
            line.print(first);
            line.print(F(",\"s\":\""));
            // 24 samples (48 bytes, 64 characters) at a time; the last piece is shorter
            for (uint32_t k = 0; k < PcmStream::BLOCK; k += 24) {
                const uint32_t n = PcmStream::BLOCK - k < 24 ? PcmStream::BLOCK - k : 24;
                char b64[64];
                PcmStream::base64(reinterpret_cast<const uint8_t*>(block + k), n * 2, b64);
                line.write(reinterpret_cast<const uint8_t*>(b64), (n * 2 + 2) / 3 * 4);
            }
            line.println(F("\"}"));
        }
        if (pcm_.samplesLost() != lost) SerialConsole::streamLineDropped();   // json info streamDropped
    }

    AudioTracker* tracker_ = nullptr;
    Bus bus_;
    Mailbox mailbox_;
    // Concurrent only: the onset sequence the bus carries.
    uint32_t onsetSeq_ = 0;
    float onsetRing_[AudioFrame::kOnsetRing] = {0};
    uint32_t onsetUsRing_[AudioFrame::kOnsetRing] = {0};
    // NN stream state (listener only).
    bool nnWasOn_ = false;
    bool pcmWasOn_ = false;
    PcmStream pcm_;   // `stream pcm`
    uint32_t lastNnFrameCount_ = 0;
    uint32_t nnDroppedFc_ = 0;
    // Bench: the burn (written by the console, read by the step: one aligned word) and the
    // step's cost (listener only; read for `json listener` as plain words).
    volatile uint32_t burnUs_ = 0;
    LoadGovernor gov_;  // the listener's own: read and written by step() only
    // Bench, as a task: the pending stall and the off switch (console writes, listener reads).
    volatile uint32_t stall_ = 0;
    volatile bool off_ = false;
    TaskHandle_t task_ = nullptr;
    // Renderer: stale-audio reporting.
    uint32_t staleLogged_ = 0;
    uint32_t staleSinceMs_ = 0;
    bool inStale_ = false;
    uint32_t steps_ = 0;
    uint32_t waitTimeouts_ = 0;  // the task's waits for a DMA buffer that timed out
    // The onset latency budget (noteOnsetLatency, noteRenderRead).
    LatencyStat latBacklog_, latPre_, latPost_, latRender_;
    uint32_t latN_ = 0, latRenderN_ = 0;  // StatLock guards latN_ and the first three
    uint32_t visibleUs_ = 0;      // when the newest onset step became visible (step's core)
    uint32_t visibleSeq_ = 0;     // latN_ at that moment (release: visibleUs_ first)
    uint32_t renderSeenSeq_ = 0;  // the renderer's side
    uint32_t costSum_ = 0, costN_ = 0, costMax_ = 0;
    uint32_t costMean_ = 0, costMaxClosed_ = 0;
    uint32_t costStartMs_ = 0;
};

// The build's listener: inline or a task, as the task table's "audio" row says.
using Listener = AudioListener<rt::kAudioTask>;

inline Listener& audioListener() {
    static Listener listener;  // constructed on first use (no static-init order issue)
    return listener;
}
