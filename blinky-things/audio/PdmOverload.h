#pragma once
#include <stdint.h>

/**
 * PdmOverload - repairs the ESP32-S3's PDM-to-PCM output when the mic is overloaded.
 *
 * What happens (raw samples dumped from the test box's chip, 2026-12-13): the mic's modulator
 * reaches its limit at about +-28,000 counts and the wave goes flat. Pushed further, the mic
 * sends all ones. A decimation filter then puts out exactly +2^15, one count more than 16 bits
 * hold in two's complement (the full-scale corner of Hogenauer's register bound, "An economical
 * class of digital filters for decimation and interpolation", IEEE TASSP 29(2), 1981), and the
 * S3's converter wraps: the positive peak flips to the negative rail, about -31,000, until the
 * sound eases. The converter's last filter smears each flip over 2-4 samples. One loud kick
 * becomes several full-scale steps, whose spectrum fills every band to 8 kHz: hits are invented
 * and the snares beside them are buried. All zeros fits (-2^15), so negative peaks are right.
 *
 * The repair: from near the top, a fall of DROP or more in one sample is a flip, so the output
 * holds the mic's own limit until two samples in a row are back near the top (a flip can end and
 * start again within one). Sound can't fall like that: a full-scale wave would need to be at
 * 1.1 kHz or above, and overload is bass. If one does, the samples after it aren't on the rail,
 * and the hold ends after SMEAR of them. A hold also ends after MAX_HOLD, half a period of 20 Hz.
 *
 * The result saturates, as the nRF52840's PDM does. Any other signal comes back bit for bit.
 */
class PdmOverload {
public:
    static constexpr int16_t TOP = 15000;       // a flip starts and ends above this
    static constexpr int32_t DROP = 12000;      // the least fall in one sample that is a flip
    static constexpr int16_t LIMIT = 28000;     // the mic's own limit: the output while holding
    static constexpr int16_t RAIL = -29000;     // at or below: the wrapped rail, past the limit's other side
    static constexpr uint8_t SMEAR = 6;         // samples off the rail that end a hold
    static constexpr uint16_t MAX_HOLD = 400;   // 25 ms at 16 kHz

    int16_t next(int16_t x) {
        if (!holding_) {
            if (primed_ && last_ > TOP && (int32_t)last_ - x >= DROP) {
                holding_ = true;
                held_ = 0;
                off_ = 0;
                flips_++;
            } else {
                primed_ = true;
                last_ = x;
                return x;
            }
        }
        held_++;
        off_ = x <= RAIL ? 0 : (uint8_t)(off_ + 1);
        const bool back = x > TOP && last_ > TOP && held_ > 1;
        last_ = x;
        if (back || off_ > SMEAR || held_ > MAX_HOLD) {
            if (!back) falseHolds_++;
            holding_ = false;
            return x;
        }
        return LIMIT;
    }

    // The next sample doesn't follow the last (audio was lost).
    void reset() { primed_ = false; holding_ = false; }

    uint32_t flips() const { return flips_; }            // holds started, since boot
    uint32_t falseHolds() const { return falseHolds_; }  // of those, ended away from the top

private:
    int16_t last_ = 0;  // the last sample in
    bool primed_ = false;
    bool holding_ = false;
    uint16_t held_ = 0;
    uint8_t off_ = 0;
    uint32_t flips_ = 0;
    uint32_t falseHolds_ = 0;
};
