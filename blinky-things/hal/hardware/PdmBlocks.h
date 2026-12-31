#pragma once
// The PDM peripheral's two sample buffers (Nrf52PdmMic), as pure logic: tests/unit/test_pdm_blocks.cpp.
//
// The peripheral latches SAMPLE.PTR when a block starts (EVENTS_STARTED) and fills that buffer over the next block time.
// So at each start the finished block is in the OTHER buffer: that one is delivered, and is also where the block after
// this one goes. The reader has a whole block time (16 ms at 256 samples of 16 kHz) before it is written again.
//
// The Seeeduino core's PDM library delivers the buffer that has just started filling instead. It still holds the block
// from two starts ago, so all audio came one block (16 ms) late, and an interrupt served late found its first samples
// already overwritten with new ones: about one block in 1000 on the test box, 119 of 120 such samples equal to the one
// 512 later. Each is a click, and one click could keep the onset picker silent for seconds.
//
// Must-fail mutant (PDM_BLOCKS_MUTANT): 1 the library's order.

#include <stdint.h>

#ifndef PDM_BLOCKS_MUTANT
#define PDM_BLOCKS_MUTANT 0
#endif

template <int SAMPLES>
class PdmBlocks {
public:
    // Before the peripheral starts: where the first block goes.
    int16_t* first() {
        filling_ = 0;
        finished_ = false;
        return buf_[0];
    }

    // At every EVENTS_STARTED. `next` is where the block after the one now filling goes; the return is the finished
    // block, or nullptr at the first start (nothing is finished yet).
    const int16_t* started(int16_t*& next) {
        int16_t* const other = buf_[filling_ ^ 1];
        next = other;
        const int16_t* done = finished_ ? (PDM_BLOCKS_MUTANT == 1 ? buf_[filling_] : other) : nullptr;
        finished_ = true;
        filling_ ^= 1;   // at the next start the buffer handed out here is the one filling
        return done;
    }

private:
    alignas(4) int16_t buf_[2][SAMPLES] = {};   // EasyDMA writes whole words
    uint8_t filling_ = 0;                       // the buffer latched at the coming start
    bool finished_ = false;
};
