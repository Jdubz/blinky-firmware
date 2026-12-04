#include "PresentClock.h"

#ifdef BLINKY_PLATFORM_ESP32S3

#include <Arduino.h>
#include <esp_timer.h>
#include "../../inputs/SerialOut.h"  // BLINKY_SERIAL (#23)
#include "../../core/diag/PresentStats.h"
#include "../../render/RenderClock.h"

namespace esp32s3 {

gptimer_handle_t PresentClock::timer_ = nullptr;
TaskHandle_t PresentClock::loopTask_ = nullptr;
PresentClock::PresentHook PresentClock::hook_ = nullptr;
int64_t PresentClock::t0Us_ = 0;
uint64_t PresentClock::slot_ = 0;
bool PresentClock::nextIsPresent_ = false;
volatile uint64_t PresentClock::renderSlotUs_ = 0;
uint32_t PresentClock::waitTimeouts_ = 0;
uint32_t PresentClock::pastSlotWakes_ = 0;
volatile uint32_t PresentClock::leadUs_ = PresentClock::kLeadStartUs;

bool PresentClock::begin(PresentHook hook) {
    if (timer_ || !hook) return false;
    hook_ = hook;
    loopTask_ = xTaskGetCurrentTaskHandle();
    gptimer_config_t cfg = {};
    cfg.clk_src = GPTIMER_CLK_SRC_DEFAULT;
    cfg.direction = GPTIMER_COUNT_UP;
    cfg.resolution_hz = 1000000;  // microseconds
    gptimer_handle_t t = nullptr;
    if (gptimer_new_timer(&cfg, &t) != ESP_OK) return false;
    gptimer_event_callbacks_t cbs = {};
    cbs.on_alarm = &PresentClock::onAlarm;
    gptimer_alarm_config_t first = {};
    first.alarm_count = presentAt(0) - leadUs_;
    slot_ = 0;
    nextIsPresent_ = false;
    if (gptimer_register_event_callbacks(t, &cbs, nullptr) != ESP_OK ||
        gptimer_enable(t) != ESP_OK ||
        gptimer_set_alarm_action(t, &first) != ESP_OK) {
        gptimer_del_timer(t);
        return false;
    }
    if (gptimer_start(t) != ESP_OK) {
        gptimer_disable(t);
        gptimer_del_timer(t);
        return false;
    }
    // Map timer counts onto esp_timer (millis/micros): read both back to back.
    uint64_t count = 0;
    gptimer_get_raw_count(t, &count);
    t0Us_ = esp_timer_get_time() - static_cast<int64_t>(count);
    PresentStats::setClock(kHz, 1000000u / kHz);
    PresentStats::seedRenderPeak(kRenderPeakSeedUs);
    timer_ = t;  // active() from here
    return true;
}

void PresentClock::waitRenderSlot() {
    // The lead for the coming slots, from the measured render time (see kLeadStartUs).
    const uint32_t peak = PresentStats::renderPeakUs();
    if (peak) {
        uint32_t lead = peak + peak / 2 + 1000;
        if (lead < kLeadMinUs) lead = kLeadMinUs;
        if (lead > kLeadMaxUs) lead = kLeadMaxUs;
        leadUs_ = lead;
        PresentStats::noteLead(lead);
    }
    if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100)) == 0) {
        // The clock stopped: render anyway, for now (a frozen slot time would stop every
        // animation's clock too), and say so once: presents have stopped, the LEDs hold.
        if (waitTimeouts_++ == 0) {
            BLINKY_SERIAL.println(F("[ERROR] PresentClock: no render event for 100 ms (the frame clock stopped): rendering on the loop's own time, frames not presented"));
        }
        RenderClock::setSlot(static_cast<uint64_t>(esp_timer_get_time()));
        return;
    }
    // A render woken for a slot whose present time has already passed (the loop reached its
    // wait late, after the event fired): render for the next slot instead. Rendering for a
    // time in the past would put the audio's newest frame "in the future" and the slot's own
    // present has gone anyway (counted late by the ISR).
    uint64_t slotUs = renderSlotUs_;
    const uint64_t now = static_cast<uint64_t>(esp_timer_get_time());
    while (slotUs <= now) {
        slotUs += 1000000ULL / kHz;
        pastSlotWakes_++;
    }
    RenderClock::setSlot(slotUs);
}

bool PresentClock::onAlarm(gptimer_handle_t timer, const gptimer_alarm_event_data_t* edata, void*) {
    BaseType_t woken = pdFALSE;
    const uint64_t now = edata->count_value;
    if (!nextIsPresent_) {
        if (now + 50 >= presentAt(slot_)) {
            // The render event ran after its slot's present time (the ISR was held off: a
            // flash write disables the cache): too late to render for it. The slot is late;
            // the skip-ahead below finds the next render event.
            PresentStats::lateSlotFromIsr(PresentStats::Late::RenderHeldOff);
            slot_++;
        } else {
            renderSlotUs_ = static_cast<uint64_t>(t0Us_) + presentAt(slot_);
            if (loopTask_) vTaskNotifyGiveFromISR(loopTask_, &woken);
            nextIsPresent_ = true;
        }
    } else if (now + 50 >= presentAt(slot_ + 1)) {
        // The present ran so late that the next slot's time has come (a flash write held the
        // ISR off): this frame is obsolete. Count the slot late, start nothing.
        PresentStats::lateSlotFromIsr(PresentStats::Late::PrepareLate);
        slot_++;
        nextIsPresent_ = false;
    } else {
        if (hook_ && hook_()) woken = pdTRUE;
        slot_++;
        nextIsPresent_ = false;
    }
    // The next event. If the ISR ran late enough that it has already passed, skip ahead: every
    // skipped slot is late (its frame never presented), and a render event in the past becomes
    // the next slot's, so the schedule never runs fast to catch up.
    const uint32_t lead = leadUs_;
    uint64_t next = nextIsPresent_ ? presentAt(slot_) : presentAt(slot_) - lead;
    while (next <= now + 50) {
        if (nextIsPresent_) {
            // Its present time passed with the render woken but no present: late.
            PresentStats::lateSlotFromIsr(PresentStats::Late::Skipped);
            slot_++;
            nextIsPresent_ = false;
        } else {
            nextIsPresent_ = true;  // too late to render for it: wait for its present
        }
        next = nextIsPresent_ ? presentAt(slot_) : presentAt(slot_) - lead;
    }
    gptimer_alarm_config_t a = {};
    a.alarm_count = next;
    gptimer_set_alarm_action(timer, &a);
    return woken == pdTRUE;
}

}  // namespace esp32s3

#endif  // BLINKY_PLATFORM_ESP32S3
