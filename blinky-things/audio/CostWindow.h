#pragma once

#include <stdint.h>

/**
 * CostWindow - the mean and max of a recurring cost (us) over windows of WINDOW_MS; the getters'
 * fields (mean, maxClosed) are the last closed window, so a read is stable within one. Before the
 * first window closes both are 0. A window closes on the add() that crosses WINDOW_MS, so a cost
 * that stops being added (a stream turned off) keeps its last closed window.
 *
 * The audio costs `json info` reports (AudioTracker's mic, spectral, frame, update, acf*, plp, rs*,
 * sn; SharedSpectralAnalysis's onset) and the stream lines' (core/diag/StreamCost.h) are added in
 * us of the fine cost clock (ISystemTime::costTicks, divided by costTicksPerUs): TIMER4 at 16 MHz on
 * the nRF52840, esp_timer (1 us) on the ESP32-S3. Wall time: a span counts whatever preempts it.
 *
 * Plain words, written by one task: another task may read mean and maxClosed (aligned 32-bit
 * loads) for `json info`, and at worst sees one window's mean beside the next one's max.
 */
struct CostWindow {
    static constexpr uint32_t WINDOW_MS = 5000;
    uint32_t sum = 0, count = 0, max = 0;   // the open window
    uint32_t mean = 0, maxClosed = 0;       // the last closed window
    uint32_t startMs = 0;
    void add(uint32_t us, uint32_t nowMs) {
        sum += us;
        count++;
        if (us > max) max = us;
        if (nowMs - startMs >= WINDOW_MS) {
            mean = sum / count;   // count >= 1: this add just counted
            maxClosed = max;
            sum = count = max = 0;
            startMs = nowMs;
        }
    }
};
