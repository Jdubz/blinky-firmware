#pragma once
#include <stdint.h>

/**
 * PcmUnwrap - undoes 16-bit wrap-around in a PCM stream.
 *
 * The ESP32-S3's PDM-to-PCM converter doesn't saturate: past full scale its 16-bit output wraps
 * round (+32768 reads -32768). One loud kick then becomes full-scale steps, whose spectrum fills
 * every band to 8 kHz: hits are invented and the snares beside them are buried.
 *
 * The method is one-dimensional phase unwrapping (Itoh, "Analysis of the phase unwrapping
 * algorithm", Applied Optics 21(14), 1982): a signal known only modulo M is recovered exactly by
 * summing its differences taken modulo M, as long as the true step between samples stays under
 * M/2. Here M = 65536. Music loud enough to pass full scale is bass: a 100 Hz wave at twice full
 * scale steps 2,600 counts a sample at 16 kHz, against the 32,768 allowed.
 *
 * A step that breaks the rule (a splice, a click) would leave the sum a whole turn off for good.
 * So an excursion outside 16 bits may last at most MAX_HOLD samples, half a period of 20 Hz,
 * the lowest the DC blocker after this passes; then the sum starts again from the raw sample.
 *
 * In range it returns its input, bit for bit. The caller saturates the result.
 */
class PcmUnwrap {
public:
    static constexpr uint16_t MAX_HOLD = 400;  // 25 ms at 16 kHz

    int32_t next(int16_t x) {
        if (!primed_) {
            primed_ = true;
            y_ = x;
        } else {
            // The difference modulo 2^16, as a signed 16-bit number: the shortest way round.
            const int16_t step = (int16_t)(uint16_t)((uint16_t)x - (uint16_t)prev_);
            y_ += step;
        }
        prev_ = x;
        if (y_ == x) {
            held_ = 0;
        } else {
            if (held_ == 0) excursions_++;
            if (++held_ > MAX_HOLD) {
                resyncs_++;
                held_ = 0;
                y_ = x;
            }
        }
        return y_;
    }

    // The next sample doesn't follow the last (audio was lost): start again from it.
    void reset() { primed_ = false; held_ = 0; }

    uint32_t excursions() const { return excursions_; }  // times the input wrapped, since boot
    uint32_t resyncs() const { return resyncs_; }        // of those, given up after MAX_HOLD

private:
    int32_t y_ = 0;
    int16_t prev_ = 0;
    bool primed_ = false;
    uint16_t held_ = 0;  // samples since y_ left the input's range
    uint32_t excursions_ = 0;
    uint32_t resyncs_ = 0;
};
