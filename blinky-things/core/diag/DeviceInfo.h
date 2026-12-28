#pragma once

#include "PresentStats.h"  // frame clock: frameClockHz, framesLate, presentation timing
#include "../../hal/PresentClock.h"  // renderLeadUs (the platform's frame clock)
#include <Arduino.h>
#include "MemTelemetry.h"
#include "../../types/Version.h"
#include "../../config/ConfigStorage.h"
#include "../../render/RenderPipeline.h"
#include "../../audio/AudioTracker.h"
#include "../../audio/LoopMetrics.h"
#include "StreamCost.h"
#include "../../inputs/AdaptiveMic.h"
#include "../../inputs/SerialOut.h"
#include "../../comms/BleNus.h"
#include "../boot/FaultRecord.h"

namespace diag {

/**
 * DeviceInfo — the `json info` reply, written once for both platforms (hal/DeviceInfo.h
 * instantiates it over platform::Info). blinky-server, the fleet UI, the deploy tools and
 * the box's hardware checks read these fields: their names, order and meaning are a wire
 * protocol (CLAUDE.md), the same on both platforms except where a field says otherwise.
 *
 * Info (the platform's facts, hal/<platform>/InfoHal.h), all static:
 *   const __FlashStringHelper* name();      "platform"
 *   void serialNumber(char (&)[17]);        "sn", 16 hex digits
 *   uint32_t heapTotal(); void readHeap(uint32_t& used, uint32_t& peak);
 *   bool kHeapLoopTaskOnly;                 (MemTelemetry)
 *   uint32_t mallocIsr();                   "mallocIsr"
 *   uint32_t micDmaOverflows(), micDmaSamplesLost();   added to the mic ring's overruns
 *   uint32_t ledTxStackFree();              "ledTxStackFree"
 *   bool kLedTxErrors; uint32_t ledTxErrors();          "ledTxErrors" (ESP32-S3 only)
 *   void sampleCpu(); void printCpuAndPsram(Print&);    "cpuLoad", "taskCpu", "psramTotal",
 *                                           "psramUsed" (ESP32-S3 only; sampled ~1 Hz by loop())
 */
template <class Info>
class DeviceInfo {
public:
    // What the reply reads that the console owns.
    struct Sources {
        ConfigStorage* config = nullptr;
        RenderPipeline* pipeline = nullptr;
        AudioTracker* audio = nullptr;
        const BleNus* nus = nullptr;          // "ble": empty without a BLE stack
        TaskHandle_t recordTask = nullptr;    // "recStackFree": the record sender, while it runs
        bool ledDegraded = false;             // "ledMode" (LedFactory)
        uint32_t resetReason = 0;             // RESETREAS bits (RebootFrequencyCounter)
        const FaultRecord* lastFault = nullptr;   // "lastFault": the fault before this boot
    };

    // Audio lost since boot. The ESP32-S3 can also lose it before the mic ring: the I2S
    // driver drops whole DMA buffers when the loop falls behind, and those count too.
    static uint32_t micOverruns() { return AdaptiveMic::getOverrunCount() + Info::micDmaOverflows(); }
    static uint32_t micSamplesLost() {
        return AdaptiveMic::getOverrunSamplesLost() + Info::micDmaSamplesLost();
    }

    static void printJson(Print& out, const Sources& src) {
        out.print(F("{\"version\":\""));
        out.print(F(FIRMWARE_VERSION));
        out.print(F("\",\"platform\":\""));
        out.print(Info::name());
        out.print(F("\""));

        // Hardware serial number (nRF52840: FICR DEVICEID, the USB serial number;
        // ESP32-S3: the eFuse MAC)
        out.print(F(",\"sn\":\""));
        {
            char snBuf[17];
            Info::serialNumber(snBuf);
            out.print(snBuf);
        }
        out.print(F("\""));

        // BLE address
        out.print(F(",\"ble\":\""));
        if (src.nus) src.nus->printAddress(out);
        out.print(F("\""));

        // Device configuration status (v28+)
        if (src.config && src.config->isDeviceConfigValid()) {
            const ConfigStorage::StoredDeviceConfig& cfg = src.config->getDeviceConfig();
            out.print(F(",\"device\":{\"id\":\""));
            out.print(cfg.deviceId);
            out.print(F("\",\"name\":\""));
            out.print(cfg.deviceName);
            out.print(F("\",\"width\":"));
            out.print(cfg.ledWidth);
            out.print(F(",\"height\":"));
            out.print(cfg.ledHeight);
            out.print(F(",\"leds\":"));
            out.print(cfg.ledWidth * cfg.ledHeight);
            out.print(F(",\"ledPin\":"));
            out.print(cfg.ledPin);
            if (cfg.ledPin2 != 0) {
                out.print(F(",\"ledPin2\":"));
                out.print(cfg.ledPin2);
                // ledMode signals whether the multi-strand path is live or
                // whether init fell back to single-strand on ledPin only —
                // surfaced so fleet tooling can flag a sealed device whose
                // LED layout doesn't match its config without log triage
                // (PR #139 review).
                out.print(F(",\"ledMode\":\""));
                out.print(src.ledDegraded ? F("degraded") : F("multistrand"));
                out.print(F("\""));
            }
            out.print(F(",\"configured\":true}"));
        } else {
            out.print(F(",\"device\":{\"configured\":false,\"safeMode\":true}"));
        }
        // The LEDs' brightness now, and whether the test box's runtime override (`leds`)
        // set it rather than the device config (render/LedBrightness.h).
        if (src.pipeline && src.pipeline->ledBrightness().attached()) {
            out.print(F(",\"ledBrightness\":"));
            out.print(src.pipeline->ledBrightness().current());
            out.print(F(",\"ledOverride\":"));
            out.print(src.pipeline->ledBrightness().overridden() ? F("true") : F("false"));
        }

        out.print(F(",\"millis\":"));
        out.print(millis());

        // Audio overrun counters (monotonic from boot). See AdaptiveMic
        // and ML_IMPROVEMENT_PLAN "Audio sampling overrun" (2026-04-29).
        // These let server-side validation correlate F1 swings with
        // overrun events, and let any operator spot a device whose main
        // loop is falling behind the audio stream.
        out.print(F(",\"audioOverruns\":"));
        out.print(micOverruns());
        out.print(F(",\"audioSamplesLost\":"));
        out.print(micSamplesLost());
        // Clipping telemetry: samples at int16 full scale since boot, and
        // total samples for the denominator. A nonzero clip rate means the
        // PDM path saturated (loud venue / too much hw gain).
        out.print(F(",\"clipSamples\":"));
        out.print(AdaptiveMic::getClipSampleCount());
        out.print(F(",\"totalSamples\":"));
        out.print(AdaptiveMic::getTotalSampleCount());
        if (src.audio) {
            AudioTracker& a = *src.audio;
            out.print(F(",\"spectralAccumOverflow\":"));
            out.print(a.getSpectral().getAccumulatorOverflowSamples());
            out.print(F(",\"melSaturated\":"));
            out.print(a.getSpectral().getRawMelSaturatedCount());
            out.print(F(",\"melTotal\":"));
            out.print(a.getSpectral().getRawMelTotalCount());
            // Every audio cost below (mic through snMaxUs) is us of wall time on the fine cost
            // clock (ISystemTime::costTicks, audio/CostWindow.h: TIMER4 at 16 MHz on the
            // nRF52840, esp_timer on the ESP32-S3), mean / max over the last closed 5 s window;
            // a span counts whatever preempts it. Before 2026-12-25 all but rs* and sn* were
            // micros(), on the nRF52840 the FreeRTOS tick (1024 Hz: maxima in steps of 976.6 us).
            // Onset STFT cost per spectral frame (#178; the staging suite reports it, #349).
            // The whole audio frame (AudioTracker: mic, spectral, frame, update), so the stages
            // add up to the listener's step (`json listener` stepUs, which is micros()).
            // spectral holds onset; frame holds spectral and acfSlice.
            out.print(F(",\"micUs\":"));
            out.print(a.getMicUs());
            out.print(F(",\"spectralUs\":"));
            out.print(a.getSpectralUs());
            out.print(F(",\"spectralMaxUs\":"));
            out.print(a.getSpectralMaxUs());
            out.print(F(",\"frameUs\":"));
            out.print(a.getFrameUs());
            out.print(F(",\"frameMaxUs\":"));
            out.print(a.getFrameMaxUs());
            out.print(F(",\"updateUs\":"));
            out.print(a.getUpdateUs());
            out.print(F(",\"updateMaxUs\":"));
            out.print(a.getUpdateMaxUs());
            out.print(F(",\"onsetUs\":"));
            out.print(a.getSpectral().getOnsetUs());
            out.print(F(",\"onsetMaxUs\":"));
            out.print(a.getSpectral().getOnsetMaxUs());
            // Tempo analysis cost, mean and max over the last closed 5 s window. acf / plp: one
            // decision's ACF work and its PLP (every acfPeriodMs, spread over that cycle's
            // frames). acfSlice: all tempo work in one spectral frame, i.e. what one loop
            // iteration carries (compare maxFrameMs). acfStage: per stage, in AcfStage order
            // [linearize, pass1, sync, pass2, refine, accent, update]; update is per frame
            // (incremental ACF tables), the rest per decision.
            out.print(F(",\"acfUs\":"));
            out.print(a.getAcfUs());
            out.print(F(",\"acfMaxUs\":"));
            out.print(a.getAcfMaxUs());
            out.print(F(",\"plpUs\":"));
            out.print(a.getPlpUs());
            out.print(F(",\"plpMaxUs\":"));
            out.print(a.getPlpMaxUs());
            out.print(F(",\"acfSliceUs\":"));
            out.print(a.getAcfSliceUs());
            out.print(F(",\"acfSliceMaxUs\":"));
            out.print(a.getAcfSliceMaxUs());
            out.print(F(",\"acfStageUs\":["));
            for (int s = 0; s < AudioTracker::ACF_STAGE_COUNT; s++) {
                if (s) out.print(',');
                out.print(a.getAcfStageUs(s));
            }
            out.print(F("],\"acfStageMaxUs\":["));
            for (int s = 0; s < AudioTracker::ACF_STAGE_COUNT; s++) {
                if (s) out.print(',');
                out.print(a.getAcfStageMaxUs(s));
            }
            out.print(']');
            // Coupled-rhythm signals (RhythmSignals, reported only; plan L6): their time per spectral frame, mean /
            // max us over the same window (a frame with a decision or a cycle start carries S1/S2 or S3), and their
            // state's size in bytes (static, part of AudioTracker: the heap figures don't include it).
            out.print(F(",\"rsUs\":"));
            out.print(a.getRhythmSignalsUs());
            out.print(F(",\"rsMaxUs\":"));
            out.print(a.getRhythmSignalsMaxUs());
            out.print(F(",\"rsBytes\":"));
            out.print(static_cast<uint32_t>(sizeof(RhythmSignals)));
            // The cost profile's own state (bytes; AudioTracker::rsProfileBytes): the timing windows and counters,
            // apart from rsBytes. Whether it counts against R6's memory bound is the owner's call.
            out.print(F(",\"rsProfBytes\":"));
            out.print(AudioTracker::rsProfileBytes());
            // Where RhythmSignals' time goes (mean / max us per frame; AudioTracker::RsStage order): the kick evidence's
            // bands, pickers, kick evidence, decision (S1/S2's agreement), S3 + peakiness/trust, snare score, S2's
            // event votes, the pattern lock signal (plan 4.27: its cycle check and fold).
            out.print(F(",\"rsStageUs\":["));
            for (int k = 0; k < AudioTracker::RS_STAGES; k++) {
                if (k) out.print(',');
                out.print(a.getRsStageUs(k));
            }
            out.print(F("],\"rsStageMaxUs\":["));
            for (int k = 0; k < AudioTracker::RS_STAGES; k++) {
                if (k) out.print(',');
                out.print(a.getRsStageMaxUs(k));
            }
            out.print(']');
            // The code's own time (audio/RsOwnTime.h): each stage's mean per call over the spans no interrupt landed
            // in, times its calls per frame; null for a stage (and the total) that ran but never in a clean span this
            // window. The longest clean frame, and the shares of frames none / one landed in (null where the chip has
            // no exception counter: the ESP32-S3, whose own time is its wall time).
            out.print(F(",\"rsCleanUs\":"));
            if (a.rsCleanKnown()) out.print(a.getRsCleanUs());
            else out.print(F("null"));
            out.print(F(",\"rsCleanMaxUs\":"));
            out.print(a.getRsCleanMaxUs());
            out.print(F(",\"rsStageCleanUs\":["));
            for (int k = 0; k < AudioTracker::RS_STAGES; k++) {
                if (k) out.print(',');
                if (a.rsStageCleanKnown(k)) out.print(a.getRsStageCleanUs(k));
                else out.print(F("null"));
            }
            out.print(F("],\"rsCleanPct\":"));
            if (a.rsExceptionsKnown()) out.print(a.getRsCleanPct());
            else out.print(F("null"));
            out.print(F(",\"rsIntPct\":"));
            if (a.rsExceptionsKnown()) out.print(a.getRsInterruptedPct());
            else out.print(F("null"));

            // The snare score's share (stage D; SNARE_DETECTION_RESEARCH_2026_12.md 9, L6): time per frame and state.
            out.print(F(",\"snUs\":"));
            out.print(a.getSnareUs());
            out.print(F(",\"snMaxUs\":"));
            out.print(a.getSnareMaxUs());
            out.print(F(",\"snBytes\":"));
            out.print(static_cast<uint32_t>(sizeof(SnareScore)));
            // The pattern lock signal (plan 4.27, L6): its state's size (part of rsBytes), its predicted-hits rule and
            // K_MEM's bias b (plan 5.3).
            out.print(F(",\"plBytes\":"));
            out.print(static_cast<uint32_t>(sizeof(PatternLockSignal)));
            out.print(F(",\"plVariant\":"));
            out.print(a.getRhythmSignals().patternLock().variant());
            out.print(F(",\"plLockRule\":"));   // the lock's rule in force (plan 5.3k), the setting pllockrule
            out.print(a.getRhythmSignals().patternLock().lockRule());
            out.print(F(",\"plMemBias\":"));
            out.print(a.getRhythmSignals().patternLock().memBias());
            out.print(F(",\"barCycle\":"));   // Part C's Design 1 (BarCycle.h), the setting barcycle
            out.print(a.getRhythmSignals().patternLock().barCycle().on() ? 1 : 0);
            // H2, the hi-hat grid as period evidence (plan 5.3h): the setting tatumperiod (0 off, 1 beat, 2 period)
            out.print(F(",\"tatumPeriod\":"));
            out.print(a.tatumPeriod);
            // 4e, the onset verifier's vote (plan 5.3g): the setting verifiervote (0 off, 1 late, 2 early)
            out.print(F(",\"verifierVote\":"));
            out.print(a.verifierVote);
            out.print(F(",\"voteMemory\":"));   // its memory (VoteMemory.h): the setting votememory
            out.print(a.voteMemory);
            // The shadow record (plan Part C): plshadow (0/1) and its store's heap bytes (0 until it was first on; not in
            // rsBytes: the stream's buffer, outside R6).
            out.print(F(",\"plShadow\":"));
            out.print(a.patternLockShadow ? 1 : 0);
            out.print(F(",\"plsBytes\":"));
            out.print(a.plShadowStore() ? AudioTracker::plShadowBytes() : 0u);
        }
        // The debug stream lines' cost to the task that writes them (core/diag/StreamCost.h): mean / max us per
        // line written over the last closed 5 s window of lines, fine cost clock. streamNn: `stream nn`'s line, on
        // the audio listener's task, in its step but in no tracker timer above; stream: `stream on`'s line, on
        // the loop task. 0 and 0 until that stream has run 5 s; after it stops, its last window stays.
        out.print(F(",\"streamNnUs\":"));
        out.print(StreamCost::nnLine().mean);
        out.print(F(",\"streamNnMaxUs\":"));
        out.print(StreamCost::nnLine().maxClosed);
        out.print(F(",\"streamUs\":"));
        out.print(StreamCost::line().mean);
        out.print(F(",\"streamMaxUs\":"));
        out.print(StreamCost::line().maxClosed);

        // Main-loop fps + frame-time range (#137). The publicly-readable
        // values are the LAST CLOSED 5 s window — stable from one read to
        // the next regardless of operator timing. v36-fmax (#136) needs
        // these as the merge gate (≥30 fps under typical music+LED load).
        out.print(F(",\"fps\":"));
        out.print(LoopMetrics::getFps(), 1);
        out.print(F(",\"minFrameMs\":"));
        out.print(LoopMetrics::getMinFrameMs());
        out.print(F(",\"maxFrameMs\":"));
        out.print(LoopMetrics::getMaxFrameMs());
        // When that window closed (uptime ms, the same clock as "millis") and how long it
        // ran, so the host can place it exactly; 0 and 0 until the first window closes.
        out.print(F(",\"frameWindowEndMs\":"));
        out.print(LoopMetrics::getLastWindowMs());
        out.print(F(",\"frameWindowMs\":"));
        out.print(LoopMetrics::getLastWindowLenMs());
        // Loop time spent handing frames to the LEDs (#14): mean per show() and max, same window.
        out.print(F(",\"showUs\":"));
        out.print(LoopMetrics::getShowUs());
        out.print(F(",\"showMaxUs\":"));
        out.print(LoopMetrics::getShowMaxUs());
        // LED refresh (#14): frames that began transmitting per second in that window, and
        // frames replaced by a newer one before the wire was free (since boot). A strip
        // whose wire time (30 us/LED) exceeds the loop's frame time refreshes at the wire's
        // rate with the newest frame each time; the loop never waits for it.
        out.print(F(",\"ledFps\":"));
        out.print(LoopMetrics::getLedFps(), 1);
        out.print(F(",\"ledSuperseded\":"));
        out.print(LoopMetrics::getLedSuperseded());
        // A hardware frame clock (the ESP32-S3's 60 fps PresentClock; 0: free-running): its rate,
        // the slots with no new frame since boot (a repeated frame), and how the frames reached
        // the wire in the last closed window (mean interval, worst deviation from the period).
        out.print(F(",\"frameClockHz\":"));
        out.print(PresentStats::hz());
        out.print(F(",\"framesLate\":"));
        out.print(PresentStats::framesLate());
        // Why (diagnostics): per kind since boot, in PresentStats::Late order [render held off,
        // prepare late, skipped, not staged, wire busy, armed too late], and the render timing at
        // the last late slot (lastLateWhy -1: none yet).
        out.print(F(",\"framesLateBy\":["));
        for (uint8_t k = 0; k < PresentStats::kLateKinds; k++) {
            if (k) out.print(',');
            out.print(PresentStats::lateBy(k));
        }
        out.print(F("],\"lastLateWhy\":"));
        out.print(PresentStats::lastLateWhy() == 0xFF ? -1 : static_cast<int>(PresentStats::lastLateWhy()));
        out.print(F(",\"lastLateRenderUs\":"));
        out.print(PresentStats::lastLateRenderUs());
        out.print(F(",\"lastLateRenderPeakUs\":"));
        out.print(PresentStats::lastLateRenderPeakUs());
        out.print(F(",\"lastLateLeadUs\":"));
        out.print(PresentStats::lastLateLeadUs());
        out.print(F(",\"presentIntervalUs\":"));
        out.print(PresentStats::intervalUs());
        out.print(F(",\"presentErrMaxUs\":"));
        out.print(PresentStats::errMaxUs());
        // The renderer's work per frame (render + show()): last window's max and since boot. On
        // the frame clock the render lead (renderLeadUs) must cover it, or slots go late.
        out.print(F(",\"renderMaxUs\":"));
        out.print(PresentStats::renderMaxUs());
        out.print(F(",\"renderMaxEverUs\":"));
        out.print(PresentStats::renderMaxEverUs());
        // The frame clock's render lead, and its two faults (never expected): render waits
        // that timed out (the clock stopped) and renders moved past a slot already gone (the
        // loop overran). All null when the clock isn't running.
        if (platform::PresentClock::active()) {
            out.print(F(",\"renderLeadUs\":"));
            out.print(platform::PresentClock::leadUs());
            out.print(F(",\"clockWaitTimeouts\":"));
            out.print(platform::PresentClock::waitTimeouts());
            out.print(F(",\"pastSlotWakes\":"));
            out.print(platform::PresentClock::pastSlotWakes());
        } else {
            out.print(F(",\"renderLeadUs\":null,\"clockWaitTimeouts\":null,\"pastSlotWakes\":null"));
        }

        // Stack / heap headroom (#186, #187). Stack values are the minimum free bytes
        // ever seen per task. cmdStackFree is whichever task runs this command: the
        // loop task for USB serial and, since #173, for BLE NUS too (NusLink queues
        // NUS lines for update()). Fleet broadcast commands also run on the loop
        // (BleScanner::update).
        {
            using Mem = MemTelemetry<Info>;
            TaskHandle_t loopTask = Mem::loopTaskSlot();
            if (loopTask) {
                out.print(F(",\"loopStackFree\":"));
                out.print(Mem::stackFreeBytes(loopTask));
            } else {
                // setup() didn't capture it: a real init-order bug, not a
                // runtime case. Report it instead of a misleading number.
                out.print(F(",\"loopStackFree\":null"));
            }
            out.print(F(",\"cmdStackFree\":"));
            out.print(Mem::stackFreeBytes(nullptr));
            out.print(F(",\"ledTxStackFree\":"));
            out.print(Info::ledTxStackFree());
            if (src.recordTask) {  // record mode (nRF52840 only), while a session runs
                out.print(F(",\"recStackFree\":"));
                out.print(Mem::stackFreeBytes(src.recordTask));
            }
            if (Info::kLedTxErrors) {
                // Frames the wire refused (never reached the LEDs); must stay 0.
                out.print(F(",\"ledTxErrors\":"));
                out.print(Info::ledTxErrors());
            }
            // Heap: cached ~1 Hz sample taken on the loop task (MemTelemetry).
            typename Mem::HeapInfo h = Mem::heap();
            if (h.valid) {
                out.print(F(",\"heapTotal\":"));
                out.print(h.total);
                out.print(F(",\"heapUsed\":"));
                out.print(h.used);
                out.print(F(",\"heapPeak\":"));
                out.print(h.peak);
            } else {
                out.print(F(",\"heapTotal\":null,\"heapUsed\":null,\"heapPeak\":null"));
            }
            // Allocations attempted from interrupt context; must stay 0.
            out.print(F(",\"mallocIsr\":"));
            out.print(Info::mallocIsr());
            // Per-core load, the busiest tasks, and PSRAM (ESP32-S3 only).
            Info::printCpuAndPsram(out);
        }
#if BLINKY_SERIAL_OUT
        // Stream lines skipped since boot because the USB host wasn't
        // draining the output ring (#23); must stay 0 with a reading host.
        out.print(F(",\"streamDropped\":"));
        out.print(SerialOut::instance().streamLinesDropped());
        // Writes (command replies, logs: stream lines never wait) that blocked for ring room since
        // boot, the longest wait (ms), the ring's high water (bytes of 8192), and stalls (a wait
        // that hit STALL_MS and dropped): a wait on the loop task delays its next render.
        out.print(F(",\"serialWaits\":"));
        out.print(SerialOut::instance().waits());
        out.print(F(",\"serialWaitMaxMs\":"));
        out.print(SerialOut::instance().waitMaxMs());
        out.print(F(",\"serialHighWater\":"));
        out.print(SerialOut::instance().highWater());
        out.print(F(",\"serialStalls\":"));
        out.print(SerialOut::instance().stalls());
        // The host flag (inputs/UsbLinkGate.h): false "no host" readings absorbed (ESP32-S3; 0 on
        // the nRF52840, whose DTR is exact), disconnects after a host had been seen, and the
        // bytes and line ends discarded while it was gone. All 0 with a host reading throughout.
        out.print(F(",\"serialFlaps\":"));
        out.print(SerialOut::instance().flaps());
        out.print(F(",\"serialDisconnects\":"));
        out.print(SerialOut::instance().disconnects());
        out.print(F(",\"serialDropped\":"));
        out.print(SerialOut::instance().droppedBytes());
        out.print(F(",\"serialDroppedLines\":"));
        out.print(SerialOut::instance().droppedLines());
#endif
        // Hardware reset reason of this boot (nRF52 RESETREAS bits: 0x1 pin,
        // 0x2 watchdog, 0x4 soft reset, 0x8 CPU lockup; 0 = power-on). The
        // ESP32-S3 maps esp_reset_reason() onto the same bits.
        out.print(F(",\"resetReason\":"));
        out.print(src.resetReason);
        // The CPU fault that caused this boot's reset (core/boot/FaultRecord.h: the stacked PC,
        // LR and xPSR, CFSR, HFSR, MMFAR, BFAR, the stack pointer and the task), or null: none,
        // or a platform that doesn't capture them (the ESP32-S3: its `crash` command reads the
        // core dump). Reported until the next reset; the next boot's is its own.
        out.print(F(",\"lastFault\":"));
        if (src.lastFault) src.lastFault->printJson(out);
        else out.print(F("null"));

        out.println(F("}"));
    }
};

}  // namespace diag
