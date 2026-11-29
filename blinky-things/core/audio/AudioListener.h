#pragma once

#include <Arduino.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include "AudioBus.h"
#include "SettingsMailbox.h"
#include "../rt/Tasks.h"
#include "../../audio/AudioTracker.h"
#include "../../inputs/SerialOut.h"      // BLINKY_SERIAL (#23)
#include "../../inputs/SerialConsole.h"  // LineBuffer, debug channels, stream room
#include "../../hal/DeviceInfo.h"        // micOverruns() for the NN line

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
 * Inline (Mode::InlineInLoop: the nRF52840, and the ESP32-S3's single-core profile) loop()
 * calls step() where it called AudioTracker::update(), and read() is the tracker's own
 * AudioControl by reference: the same work in the same order as before the split.
 * As a task (Mode::Task, refactor PR 13) the listener task calls step() on the audio clock.
 *
 * The one instance is audioListener() (constructed on first use: no static-init order).
 *
 * Console (handleCommand), for the bench gates of the split (docs/NEXTGEN_ESP32S3_PLAN.md):
 *   json listener          mode, steps, the step's cost (mean / max us over the last 5 s
 *                          window), the burn setting; as a task also the AudioBus counters
 *   listener burn <us>     busy-wait this long for every spectral frame a step processed,
 *                          after the tracker: a stand-in for a heavier listener (the onset
 *                          NN costs ~12 ms a frame on the nRF52840), to load it fully. 0 (the
 *                          default, and after a reboot) turns it off; at most kMaxBurnUs a
 *                          frame. Inline it burns the render core, as the NN did.
 */

// The settings mailbox's bounded wait, on FreeRTOS.
struct RtosWait {
    static void sleepMs(uint32_t ms) {
        const TickType_t t = pdMS_TO_TICKS(ms);
        vTaskDelay(t ? t : 1);
    }
    static uint32_t nowMs() { return millis(); }
};

template <bool Concurrent>
class AudioListener {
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
        tracker_->update(dt);
        burn();
        publish(std::integral_constant<bool, Concurrent>());
        debugLines(millis());
        noteStep(micros() - t0, millis());
    }

    // `json listener` and `listener ...` (see above). False: not a listener command.
    bool handleCommand(const char* cmd, Print& out) {
        if (strcmp(cmd, "json listener") == 0 || strcmp(cmd, "listener") == 0) {
            printJson(out);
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
        return false;
    }

    // Renderer: this draw's AudioControl.
    const AudioControl& read(uint32_t nowMs) { return bus_.read(nowMs); }

    Mailbox& settings() { return mailbox_; }
    Bus& bus() { return bus_; }

    // A frame's burn: just under a 16 ms spectral frame, so the listener still keeps up.
    static constexpr uint32_t kMaxBurnUs = 14000;

private:
    void attach(std::false_type) { bus_.attach(tracker_->getControl()); }

    void burn() {
        const uint32_t us = burnUs_ * static_cast<uint32_t>(tracker_->getFramesThisUpdate());
        if (us == 0) return;
        const uint32_t t0 = micros();
        while (micros() - t0 < us) {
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

    void printJson(Print& out) {
        out.print(F("{\"mode\":\""));
        out.print(Concurrent ? F("task") : F("inline"));
        out.print(F("\",\"steps\":"));
        out.print(steps_);
        out.print(F(",\"stepUs\":"));
        out.print(costMean_);
        out.print(F(",\"stepMaxUs\":"));
        out.print(costMaxClosed_);
        out.print(F(",\"burnUs\":"));
        out.print(burnUs_);
        printBusJson(out, std::integral_constant<bool, Concurrent>());
        out.println(F("}"));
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
        out.print(F("}"));
    }
    void attach(std::true_type) {}

    void publish(std::false_type) {}  // inline: the renderer reads the tracker directly
    void publish(std::true_type) {
        for (int i = 0; i < tracker_->getOnsetsThisUpdate(); i++) {
            onsetSeq_++;
            onsetRing_[onsetSeq_ % AudioFrame::kOnsetRing] = tracker_->getUpdateOnset(i);
        }
        AudioFrame f;
        f.control = tracker_->getControl();
        f.publishMs = millis();
        f.onsetSeq = onsetSeq_;
        memcpy(f.onsetStrength, onsetRing_, sizeof(onsetRing_));
        f.periodFrames = tracker_->getPlpPeriodF();
        f.pulseDecayMs = tracker_->pulseDecayMs;
        bus_.publish(f);
    }

    void debugLines(uint32_t now) {
        transientLine(now);
        nnLine(now);
    }

    // A discrete onset event, when `debug transient on`. Uses lastPulseStrength (floor-tracking
    // baseline + rising-edge + cooldown), NOT audio.pulse (the generators' continuous
    // envelope, non-zero ~60% of the time in music: ~35 events/s).
    void transientLine(uint32_t now) {
        if (!SerialConsole::isDebugChannelEnabled(DebugChannel::TRANSIENT)) return;
        const float onsetStrength = tracker_->getLastOnsetStrength();
        if (!(onsetStrength > 0.0f)) return;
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
        line.print(now);
        line.print(F(",\"strength\":"));
        line.printFloat(onsetStrength, 2);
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
    }

    AudioTracker* tracker_ = nullptr;
    Bus bus_;
    Mailbox mailbox_;
    // Concurrent only: the onset sequence the bus carries.
    uint32_t onsetSeq_ = 0;
    float onsetRing_[AudioFrame::kOnsetRing] = {0};
    // NN stream state (listener only).
    bool nnWasOn_ = false;
    uint32_t lastNnFrameCount_ = 0;
    uint32_t nnDroppedFc_ = 0;
    // Bench: the burn (written by the console, read by the step: one aligned word) and the
    // step's cost (listener only; read for `json listener` as plain words).
    volatile uint32_t burnUs_ = 0;
    uint32_t steps_ = 0;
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
