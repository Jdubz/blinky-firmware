#pragma once

#include <Arduino.h>
#include <string.h>
#include "../../hal/interfaces/ILedStrip.h"
#include "../../audio/LoopMetrics.h"
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../rt/Tasks.h"            // the transmit task's row: rt::TaskId::LedTx
#include "../diag/PresentStats.h"   // a frame clock's late slots and presentation timing

/**
 * StagedFrameStrip — the platform-neutral half of a WS2812B driver whose show() never waits
 * on the wire (#14): Nrf52PwmLedStrip (PWM + EasyDMA) and Esp32RmtLedStrip (RMT) are thin
 * wire back ends over it (CRTP: no virtual call between the two halves).
 *
 * Written once here:
 *   pixels_  3 B/LED  the render target (setPixelColor), owned by the loop
 *   staged_  3 B/LED  the newest frame handed off by show(), waiting for the wire
 *   - show() copies pixels_ into staged_ under the back end's frame lock and wakes the
 *     transmit task; it never waits on the wire.
 *   - The transmit task (one for every strip, above the loop; `ledtx` in core/rt/TaskTable.h)
 *     starts the staged frame the moment the wire is idle; the wire's done interrupt wakes
 *     it. A newer show() before
 *     then replaces the waiting frame: latest wins, so the wire always carries the freshest
 *     render, back to back, and no frame is ever held for the loop. The replaced frame is
 *     counted (`ledSuperseded`), and so is each started frame (`ledFps`).
 *   - On a hardware frame clock (setClocked(true): the ESP32-S3's PresentClock) a frame
 *     starts only at the clock's present event (presentFromIsr), never when show() hands it
 *     over: the wire starts on the slot. A slot opens only if every strip has a fresh frame
 *     and an idle wire, so a multi-strip fixture never shows a torn frame; otherwise no strip
 *     starts, the LEDs keep the last frame and the slot is counted late (PresentStats). A frame
 *     staged after its slot waits for the next one: frames are never shown faster to catch up.
 *   - With the hardware start too (the nRF52840, whose PPI lets the clock's
 *     compare start the PWM itself; enableHardwareStart()) the present event comes ~2 ms early as a prepare: the task
 *     encodes every strip and arms the wire (Wire::armAll) if the slot's present is still ahead,
 *     the hardware starts it on the tick, and presentedFromIsr() does the bookkeeping. A frame not
 *     armed in time goes back to staged_ for the next slot; the slot is counted late.
 *   - Frame sequence numbers (framesHanded(), lastStarted()), NEO_* color order, the
 *     Adafruit brightness convention, the strip registry, the transmit-task stack figure
 *     and transmit failures (a frame the wire refused: counted on the task, logged by
 *     show() on the loop, `ledTxErrors`).
 *
 * The back end (class Wire) supplies, all inline:
 *   static const __FlashStringHelper* name();       for log lines
 *   static uint8_t* allocFrame(uint32_t bytes);    zeroed, or nullptr
 *   static void freeFrame(uint8_t* p);
 *   bool wireBufferReady() const;                    its own buffer was allocated
 *   void frameLock() const / frameUnlock() const;    show() and lastStarted() vs the task
 *   void serviceLock() / serviceUnlock();           the task's claim of staged_
 *   void isrLock() / isrUnlock();                   the done interrupt
 *   void captureStaged();      under serviceLock(), staged_ whole: take the frame onto the wire buffer
 *   int startWire();           start it; 0, or the error the wire refused it with
 * and, for the hardware start (every back end defines them; the ESP32-S3's are stubs, since
 * txTaskMain instantiates armEncoded() everywhere):
 *   static bool setupHardwareStart(volatile uint32_t* event);   route the clock's event to every strip
 *   static bool armAll();      arm every strip for the coming present, if still in time
 *   bool startedFromIsr();     the present interrupt: did this strip's wire start (and clear it)
 *   static void disarmAll();   the transmit task: take back an arm the present didn't fire
 * and implements begin() (claims its peripheral, then registerStrip()) and its destructor
 * (stops the wire: dropStaged(), waits, unregisterStrip(); this class frees the frames).
 */
template <class Wire, uint8_t MaxStrips>
class StagedFrameStrip : public ILedStrip {
public:
    // ILedStrip interface
    void show() override final {
        if (!begun_) return;
        const uint32_t bytes = (uint32_t)numPixels_ * 3;
        wire().frameLock();  // the transmit task can't read a half-copied frame
        const bool superseded = stagedFresh_;
        memcpy(staged_, pixels_, bytes);
        handedSeq_ = handedSeq_ + 1;
        stagedSeq_ = handedSeq_;
        stagedFresh_ = true;
        wire().frameUnlock();
        if (superseded && metricsOwner_) LoopMetrics::noteLedSuperseded();
        // Free-running, the task starts it now (higher priority, wire idle). On a frame clock
        // the present event starts it, at its slot.
        if (!clocked_) xTaskNotifyGive(txTask_);
        reportTxErrors();
    }

    void setPixelColor(uint16_t index, uint8_t r, uint8_t g, uint8_t b) override final {
        if (!pixels_ || index >= numPixels_) return;
        if (brightness_) {
            r = ((uint16_t)r * (uint16_t)brightness_) >> 8;
            g = ((uint16_t)g * (uint16_t)brightness_) >> 8;
            b = ((uint16_t)b * (uint16_t)brightness_) >> 8;
        }
        uint8_t* p = &pixels_[index * 3];
        p[rOffset_] = r;
        p[gOffset_] = g;
        p[bOffset_] = b;
    }

    void setPixelColor(uint16_t index, uint32_t color) override final {
        setPixelColor(index, (uint8_t)(color >> 16), (uint8_t)(color >> 8), (uint8_t)color);
    }

    void clear() override final {
        if (pixels_) memset(pixels_, 0, (uint32_t)numPixels_ * 3);
    }

    // Adafruit convention: store b+1 so internal 0 = max (no scaling).
    // setBrightness(0) stores 1 (near-off); setBrightness(255) stores 0 (max).
    void setBrightness(uint8_t brightness) override final { brightness_ = (uint8_t)(brightness + 1); }

    // brightness_ == 0: setBrightness() was never called, max brightness (255).
    uint8_t getBrightness() const override final { return brightness_ ? (brightness_ - 1) : 255; }

    uint16_t numPixels() const override final { return numPixels_; }

    uint32_t Color(uint8_t r, uint8_t g, uint8_t b) const override final {
        return ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
    }

    uint32_t framesHanded() const override final { return handedSeq_; }

    void lastStarted(uint32_t& seq, uint32_t& startMs) const override final {
        // The pair is written by the task, or with the hardware start by the present interrupt,
        // which the frame lock (the scheduler) doesn't hold off: read it under the writers'
        // generation count (odd while a write is in progress; a reader preempted mid-read retries).
        for (;;) {
            wire().frameLock();
            const uint32_t g1 = startedGen_;
            seq = startedSeq_;
            startMs = startedMs_;
            const uint32_t g2 = startedGen_;
            wire().frameUnlock();
            if (g1 == g2 && !(g1 & 1u)) return;
        }
    }

    bool isValid() const { return pixels_ != nullptr && staged_ != nullptr && wire().wireBufferReady(); }
    bool isBegun() const { return begun_; }

    /// True while a frame is on the wire or waiting for it.
    bool isTransmitting() const { return onWire_ || stagedFresh_; }

    /// Frame-clock mode, for every strip of this back end (before the clock starts).
    static void setClocked(bool on) { clocked_ = on; }

    /// The late hit layer (render/HitLayer.h), on the frame clock: asked at each present for a
    /// lift 0..1, which brightens every pixel of the frame about to start toward the strip's
    /// brightness. nullptr: none.
    using LateLayer = float (*)();
    static void setLateLayer(LateLayer f) { lateLayer_ = f; }
    static bool isClocked() { return clocked_; }

    /// The frame clock's present event, from its ISR: open the slot (every strip has a fresh
    /// frame and an idle wire) or count it late, then wake the transmit task to start the
    /// frames. Returns whether it woke a higher-priority task.
    static BaseType_t presentFromIsr() {
        bool ready = true;
        bool any = false;
        bool busy = false;
        for (uint8_t i = 0; i < MaxStrips; i++) {
            StagedFrameStrip* s = strips_[i];
            if (!s) continue;
            any = true;
            s->wire().isrLock();
            if (s->onWire_) busy = true;
            if (s->onWire_ || !s->stagedFresh_) ready = false;
            s->wire().isrUnlock();
        }
        if (!any) return pdFALSE;
        if (!ready) {
            PresentStats::lateSlotFromIsr(busy ? PresentStats::Late::WireBusy : PresentStats::Late::NotStaged);
            return pdFALSE;
        }
        for (uint8_t i = 0; i < MaxStrips; i++) {
            StagedFrameStrip* s = strips_[i];
            if (!s) continue;
            s->wire().isrLock();
            s->slotOpen_ = true;
            s->wire().isrUnlock();
        }
        if (hwStart_) slotPending_ = true;  // presentedFromIsr() counts it late if nothing starts
        BaseType_t woken = pdFALSE;
        if (txTask_) vTaskNotifyGiveFromISR(txTask_, &woken);
        return woken;
    }

    /// The hardware start (the nRF52840's PPI): route the clock's present event to every strip's
    /// wire. On success the task arms instead of starting, and the clock calls presentedFromIsr().
    /// (Named apart from the back end's setupHardwareStart(), which this calls: the derived
    /// name would hide it.)
    static bool enableHardwareStart(volatile uint32_t* presentEvent) {
        if (!Wire::setupHardwareStart(presentEvent)) return false;
        hwStart_ = true;
        return true;
    }

    /// The present interrupt, after the hardware started the armed strips at startUs: record what
    /// started, or count the slot late when one was opened and nothing started.
    static void presentedFromIsr(uint32_t startUs) {
        bool started = false;
        bool missed = false;
        for (uint8_t i = 0; i < MaxStrips; i++) {
            StagedFrameStrip* s = strips_[i];
            if (!s || !s->armed_) continue;
            if (s->wire().startedFromIsr()) {
                s->armed_ = false;
                s->startedGen_ = s->startedGen_ + 1;  // odd: lastStarted() retries
                s->startedSeq_ = s->armedSeq_;
                s->startedMs_ = millis();
                s->startedGen_ = s->startedGen_ + 1;
                started = true;
            } else {
                missed = true;  // armed, and this present didn't start it (armed too late)
            }
        }
        if (missed && !started) {
            // The group may still be enabled and would start this (now stale) frame at the next
            // present. The interrupt can't call the SoftDevice: the transmit task disarms it.
            disarmRequested_ = true;
            if (txTask_) {
                BaseType_t woken = pdFALSE;
                vTaskNotifyGiveFromISR(txTask_, &woken);
                portYIELD_FROM_ISR(woken);
            }
        }
        if (started) {
            for (uint8_t i = 0; i < MaxStrips; i++) {
                StagedFrameStrip* s = strips_[i];
                if (s && s->metricsOwner_) LoopMetrics::noteLedFrameStarted();
            }
            PresentStats::noteStart(startUs);
        } else if (slotPending_) {
            PresentStats::lateSlotFromIsr(PresentStats::Late::ArmedTooLate);
        }
        slotPending_ = false;
    }

    /// The transmit task's minimum free stack ever, in bytes (0 before the first begin()).
    /// StackType_t is 4 bytes on the nRF52840 and 1 on ESP-IDF.
    static uint32_t txStackFreeBytes() {
        return txTask_ ? (uint32_t)uxTaskGetStackHighWaterMark(txTask_) * sizeof(StackType_t) : 0;
    }

    /// Frames the wire refused since boot, all strips (each never reached the LEDs).
    static uint32_t txErrors() { return txErrors_; }

protected:
    // ledType: Adafruit_NeoPixel's NEO_* color order (lower 8 bits; the upper bits, the
    // 400/800 kHz selector, are ignored: 800 kHz is fixed in the wire timing):
    //   bits 0-1: byte offset of Blue, 2-3: Green, 4-5: Red, 6-7: White (RGB only).
    // Defaults to NEO_GRB (82), the standard WS2812B order. The device config's ledType
    // overrides it: some strips ship as RGB (6), BGR (164), etc.
    StagedFrameStrip(uint16_t numPixels, int16_t pin, uint32_t ledType)
        : numPixels_(numPixels), pin_(pin), brightness_(0),
          rOffset_(0), gOffset_(0), bOffset_(0),
          pixels_(nullptr), staged_(nullptr), begun_(false), metricsOwner_(false),
          onWire_(false), stagedFresh_(false),
          handedSeq_(0), stagedSeq_(0), startedSeq_(0), startedMs_(0) {
        const uint8_t order = (uint8_t)(ledType & 0xFF);
        bOffset_ = (order >> 0) & 0x3;
        gOffset_ = (order >> 2) & 0x3;
        rOffset_ = (order >> 4) & 0x3;
        // A 2-bit field can hold 3, but a pixel slot is 3 bytes: an offset of 3 (RGBW
        // constants) would write into the next pixel. Fail loud (no silent fallbacks): the
        // back end allocates nothing, isValid() is false, and the caller halts on it.
        if (!colorOrderOk()) {
            const bool inRange = rOffset_ <= 2 && gOffset_ <= 2 && bOffset_ <= 2;
            BLINKY_SERIAL.print(F("[ERROR] "));
            BLINKY_SERIAL.print(Wire::name());
            BLINKY_SERIAL.print(F(": invalid ledType 0x"));
            BLINKY_SERIAL.print(ledType, HEX);
            BLINKY_SERIAL.print(F(" decoded r="));
            BLINKY_SERIAL.print(rOffset_);
            BLINKY_SERIAL.print(F(" g="));
            BLINKY_SERIAL.print(gOffset_);
            BLINKY_SERIAL.print(F(" b="));
            BLINKY_SERIAL.print(bOffset_);
            BLINKY_SERIAL.println(inRange ? F(" (offsets must be distinct; check device JSON)")
                                          : F(" (offsets must be 0-2; RGBW types are not supported)"));
        }
    }

    ~StagedFrameStrip() override {
        Wire::freeFrame(staged_);
        Wire::freeFrame(pixels_);
    }

    StagedFrameStrip(const StagedFrameStrip&) = delete;
    StagedFrameStrip& operator=(const StagedFrameStrip&) = delete;

    bool colorOrderOk() const {
        return rOffset_ <= 2 && gOffset_ <= 2 && bOffset_ <= 2 &&
               rOffset_ != gOffset_ && rOffset_ != bOffset_ && gOffset_ != bOffset_;
    }

    // pixels_ and staged_, zeroed. False when either is missing.
    bool allocFrames() {
        const uint32_t bytes = (uint32_t)numPixels_ * 3;
        pixels_ = Wire::allocFrame(bytes);
        staged_ = Wire::allocFrame(bytes);
        return pixels_ != nullptr && staged_ != nullptr;
    }

    // The back end's constructor, when an allocation failed: one line with the total it needed.
    void logOutOfMemory(uint32_t totalBytes) const {
        BLINKY_SERIAL.print(F("[ERROR] "));
        BLINKY_SERIAL.print(Wire::name());
        BLINKY_SERIAL.print(F(": out of RAM for "));
        BLINKY_SERIAL.print(numPixels_);
        BLINKY_SERIAL.print(F(" LEDs (needs "));
        BLINKY_SERIAL.print(totalBytes);
        BLINKY_SERIAL.println(F(" bytes)"));
    }

    // begin(): refuse a strip whose constructor failed (it logged why).
    bool readyToBegin() const {
        if (isValid()) return true;
        BLINKY_SERIAL.print(F("[ERROR] "));
        BLINKY_SERIAL.print(Wire::name());
        BLINKY_SERIAL.println(F(": not initialized (see the error above); LEDs stay dark"));
        return false;
    }

    // begin(): the one transmit task for every strip, created by the first.
    bool ensureTxTask() {
        if (txTask_) return true;
        if (!rt::start<rt::TaskId::LedTx>(txTaskMain, nullptr, &txTask_)) {
            txTask_ = nullptr;
            BLINKY_SERIAL.print(F("[ERROR] "));
            BLINKY_SERIAL.print(Wire::name());
            BLINKY_SERIAL.println(F(": transmit task creation failed (out of heap); LEDs stay dark"));
            return false;
        }
        return true;
    }

    static bool slotFree(uint8_t slot) { return strips_[slot] == nullptr; }

    static int8_t firstFreeSlot() {
        for (uint8_t i = 0; i < MaxStrips; i++) {
            if (strips_[i] == nullptr) return (int8_t)i;
        }
        return -1;
    }

    // begin(), once the wire is set up: the task services the strip from now on. The first
    // strip begun feeds LoopMetrics' LED counters.
    void registerStrip(uint8_t slot) {
        vTaskSuspendAll();
        metricsOwner_ = true;
        for (uint8_t i = 0; i < MaxStrips; i++) {
            if (strips_[i]) metricsOwner_ = false;
        }
        strips_[slot] = this;
        xTaskResumeAll();
        begun_ = true;
    }

    void unregisterStrip(uint8_t slot) {
        if (strips_[slot] == this) strips_[slot] = nullptr;
    }

    // Destructor: nothing new starts.
    void dropStaged() {
        wire().serviceLock();
        stagedFresh_ = false;
        wire().serviceUnlock();
    }

    static StagedFrameStrip* stripAt(uint8_t slot) { return strips_[slot]; }

    // The wire's done interrupt: the frame is latched, the wire is free. Returns whether a
    // higher-priority task (the transmit task) was woken.
    static BaseType_t onWireDoneFromIsr(StagedFrameStrip* s) {
        if (s) {
            s->wire().isrLock();
            s->onWire_ = false;
            s->wire().isrUnlock();
        }
        BaseType_t woken = pdFALSE;
        if (txTask_) vTaskNotifyGiveFromISR(txTask_, &woken);
        return woken;
    }

    uint16_t numPixels_;
    int16_t pin_;
    uint8_t brightness_;
    // Byte offsets of R, G, B within each 3-byte pixel slot, decoded once from ledType so
    // setPixelColor() doesn't re-parse it per pixel.
    uint8_t rOffset_;
    uint8_t gOffset_;
    uint8_t bOffset_;

    uint8_t* pixels_;
    uint8_t* staged_;
    bool begun_;
    bool metricsOwner_;

    // Shared between the loop (show), the transmit task and the done interrupt:
    volatile bool onWire_;          // set by the task as it starts a frame, cleared at done
    volatile bool stagedFresh_;     // staged_ holds a frame not yet started (show sets, task clears)
    volatile uint32_t handedSeq_;   // frames handed to show() so far (loop writes)
    volatile uint32_t stagedSeq_;   // seq of the frame in staged_ (loop writes)
    volatile uint32_t startedSeq_;  // seq of the newest frame started (task writes)
    volatile uint32_t startedMs_;   // millis() it started at (task writes)
    volatile bool slotOpen_ = false;  // frame clock: the present event allows one start (ISR sets, task clears)
    // Hardware start: encoded for the coming slot (task), armed on the PPI (task sets, the
    // present interrupt clears once it started), and the sequence number it carries.
    volatile bool encoded_ = false;
    volatile bool armed_ = false;
    volatile uint32_t armedSeq_ = 0;
    uint32_t liftedSeq_ = 0;              // the staged frame the late layer last lifted (task)
    volatile uint32_t startedGen_ = 0;    // odd while startedSeq_/startedMs_ are being written

private:
    Wire& wire() { return *static_cast<Wire*>(this); }
    const Wire& wire() const { return *static_cast<const Wire*>(this); }

    static void txTaskMain(void*) {
        for (;;) {
            ulTaskNotifyTake(pdTRUE, portMAX_DELAY);  // show() or a finished frame
            if (disarmRequested_) disarmMissed();
            // The late layer's lift, asked once per wake (before any lock: it reads the audio
            // side's shared words) and given to every strand alike: asked per strand, an onset
            // published between two strands would lift one and not the other (a torn frame),
            // and the layer would count one present twice.
            bool anyOpen = false;
            for (uint8_t i = 0; i < MaxStrips; i++) {
                StagedFrameStrip* s = strips_[i];
                if (s && s->clocked_ && s->slotOpen_) anyOpen = true;
            }
            const LateLayer layer = lateLayer_;
            const float lift = (anyOpen && layer) ? layer() : 0.0f;
            for (uint8_t i = 0; i < MaxStrips; i++) {
                StagedFrameStrip* s = strips_[i];
                if (s) s->serviceFromTask(lift);
            }
            if (hwStart_) armEncoded();
        }
    }

    // Transmit task, hardware start: an arm the present didn't fire (enabled after its compare).
    // Disarm the group and give the frames back to staged_, so the next prepare encodes the newest
    // instead of the stale one starting a slot late.
    static void disarmMissed() {
        disarmRequested_ = false;
        Wire::disarmAll();
        for (uint8_t i = 0; i < MaxStrips; i++) {
            StagedFrameStrip* s = strips_[i];
            if (!s || !s->armed_) continue;
            s->wire().serviceLock();
            if (!s->wire().startedFromIsr()) {
                s->armed_ = false;
                s->onWire_ = false;
                s->stagedFresh_ = true;  // staged_ still holds this frame, or a newer one
            } else {
                s->armed_ = false;       // it did start after all: its SEQEND will free the wire
            }
            s->wire().serviceUnlock();
        }
    }

    // Transmit task, hardware start: arm every strip encoded for this slot at once (one PPI
    // group, so a multi-strand fixture starts whole or not at all), if the slot's present is
    // still ahead. Too late: the frames go back to staged_ (unless show() already put a newer
    // one there) and the present interrupt counts the slot late.
    static void armEncoded() {
        bool any = false;
        for (uint8_t i = 0; i < MaxStrips; i++) {
            StagedFrameStrip* s = strips_[i];
            if (s && s->encoded_) any = true;
        }
        if (!any) return;
        const bool armed = Wire::armAll();
        for (uint8_t i = 0; i < MaxStrips; i++) {
            StagedFrameStrip* s = strips_[i];
            if (!s || !s->encoded_) continue;
            s->wire().serviceLock();
            s->encoded_ = false;
            if (armed) {
                s->armed_ = true;
            } else {
                s->onWire_ = false;
                s->stagedFresh_ = true;  // staged_ still holds this frame, or a newer one
            }
            s->wire().serviceUnlock();
        }
    }

    // Transmit task only.
    void serviceFromTask(float lift) {
        wire().serviceLock();
        if (onWire_ || !stagedFresh_ || (clocked_ && !slotOpen_)) {
            wire().serviceUnlock();
            return;
        }
        slotOpen_ = false;
        // Once per frame: a frame put back after a failed arm is already lifted.
        if (lift > 0.0f && liftedSeq_ != stagedSeq_) {
            liftStaged(lift);
            liftedSeq_ = stagedSeq_;
        }
        wire().captureStaged();
        stagedFresh_ = false;
        if (hwStart_ && clocked_) {
            // Encoded; armed with the other strips once all are (txTaskMain), started by the
            // hardware on the tick. The wire buffer is busy from here: nothing re-encodes it.
            armedSeq_ = stagedSeq_;
            encoded_ = true;
            onWire_ = true;
            wire().serviceUnlock();
            return;
        }
        startedGen_ = startedGen_ + 1;
        startedSeq_ = stagedSeq_;
        startedMs_ = millis();
        startedGen_ = startedGen_ + 1;
        onWire_ = true;  // before the wire starts: its done interrupt clears it
        wire().serviceUnlock();
        const int err = wire().startWire();
        // Always 0 for the nRF52840's PWM (it can't refuse a frame); the S3's RMT can.
        // cppcheck-suppress knownConditionTrueFalse
        if (err != 0) {
            wire().serviceLock();
            onWire_ = false;
            wire().serviceUnlock();
            lastTxErr_ = err;
            txErrors_ = txErrors_ + 1;  // this task is the only writer; show() logs it
            return;
        }
        if (metricsOwner_) {
            LoopMetrics::noteLedFrameStarted();
            if (clocked_) PresentStats::noteStart(micros());
        }
    }

    // The late hit layer's flash, on staged_ (the task holds it under serviceLock): each byte
    // toward the strip's brightness cap by `lift`, so it never exceeds the configured level.
    void liftStaged(float lift) {
        const uint32_t cap = getBrightness();
        const uint32_t k = static_cast<uint32_t>(lift * 256.0f);
        const uint32_t bytes = (uint32_t)numPixels_ * 3;
        for (uint32_t i = 0; i < bytes; i++) {
            const uint32_t v = staged_[i];
            if (v < cap) staged_[i] = static_cast<uint8_t>(v + (((cap - v) * k) >> 8));
        }
    }

    // Loop (show()): transmit failures since the last report, counted on the transmit task
    // (it never prints: a write into SerialOut can wait for ring room and hold the wire).
    // The first at once, then at most every 10 s, so a failing wire can't flood the port.
    static void reportTxErrors() {
        const uint32_t errs = txErrors_;
        if (errs == txErrorsReported_) return;
        static uint32_t lastReportMs = 0;
        if (txErrorsReported_ != 0 && millis() - lastReportMs < 10000) return;
        lastReportMs = millis();
        BLINKY_SERIAL.print(F("[ERROR] "));
        BLINKY_SERIAL.print(Wire::name());
        BLINKY_SERIAL.print(F(": transmit failed (err="));
        BLINKY_SERIAL.print(lastTxErr_);
        BLINKY_SERIAL.print(F("): "));
        BLINKY_SERIAL.print(errs - txErrorsReported_);
        BLINKY_SERIAL.println(F(" frame(s) dropped (json info ledTxErrors)"));
        txErrorsReported_ = errs;
    }

    static StagedFrameStrip* volatile strips_[MaxStrips];
    static volatile bool clocked_;
    static volatile bool hwStart_;      // the clock starts the wire (PPI): arm, don't start
    static volatile bool slotPending_;  // hardware start: a slot opened, its present not yet seen
    static volatile bool disarmRequested_;  // hardware start: the present found an arm it didn't fire
    static LateLayer volatile lateLayer_;
    static TaskHandle_t txTask_;
    static volatile uint32_t txErrors_;
    static volatile int lastTxErr_;
    static uint32_t txErrorsReported_;
};

template <class W, uint8_t N>
StagedFrameStrip<W, N>* volatile StagedFrameStrip<W, N>::strips_[N] = {};
template <class W, uint8_t N>
volatile bool StagedFrameStrip<W, N>::clocked_ = false;
template <class W, uint8_t N>
volatile bool StagedFrameStrip<W, N>::hwStart_ = false;
template <class W, uint8_t N>
volatile bool StagedFrameStrip<W, N>::slotPending_ = false;
template <class W, uint8_t N>
volatile bool StagedFrameStrip<W, N>::disarmRequested_ = false;
template <class W, uint8_t N>
typename StagedFrameStrip<W, N>::LateLayer volatile StagedFrameStrip<W, N>::lateLayer_ = nullptr;
template <class W, uint8_t N>
TaskHandle_t StagedFrameStrip<W, N>::txTask_ = nullptr;
template <class W, uint8_t N>
volatile uint32_t StagedFrameStrip<W, N>::txErrors_ = 0;
template <class W, uint8_t N>
volatile int StagedFrameStrip<W, N>::lastTxErr_ = 0;
template <class W, uint8_t N>
uint32_t StagedFrameStrip<W, N>::txErrorsReported_ = 0;
