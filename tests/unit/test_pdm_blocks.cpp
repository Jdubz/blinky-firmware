// PdmBlocks.h against a model of the nRF52840's PDM peripheral: SAMPLE.PTR latched at each block's start, one sample
// written at a time, the interrupt served `late` samples after the start. Every delivered block must be the one that
// has just finished, whole, in order, whatever the lateness.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "hal/hardware/PdmBlocks.h"

int main() {
    constexpr int N = 256;
    int bad = 0;
    for (int late = 0; late < N; late++) {
        PdmBlocks<N> blocks;
        int16_t* ptr = blocks.first();   // SAMPLE.PTR
        int16_t* dma = nullptr;          // the buffer the peripheral latched
        std::vector<int16_t> got;
        int16_t v = 1;                   // the sample written at time t is t + 1
        for (int b = 0; b < 20; b++) {
            dma = ptr;
            for (int i = 0; i < N; i++) {
                if (i == late) {         // before this sample is written
                    int16_t* next = nullptr;
                    const int16_t* done = blocks.started(next);
                    if ((done == nullptr) != (b == 0)) bad++;
                    if (done) {
                        for (int k = 0; k < N; k++) got.push_back(done[k]);
                        if (got.size() != static_cast<size_t>(b) * N) bad++;   // delivered in the block after its own
                    }
                    ptr = next;
                }
                dma[i] = v++;
            }
        }
        for (size_t k = 0; k < got.size(); k++) {
            if (got[k] != static_cast<int16_t>(k + 1)) {
                if (bad < 5) std::printf("late %d: sample %zu is %d\n", late, k, got[k]);
                bad++;
                break;
            }
        }
        if (got.size() != 19u * N) bad++;
    }
    std::printf(bad ? "FAIL: %d\n" : "PASS: every block whole and on time at 0-255 samples late\n", bad);
    return bad ? 1 : 0;
}
