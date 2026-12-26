#pragma once

#include "../../audio/CostWindow.h"

/**
 * StreamCost - what the debug stream lines cost the task that writes them (`json info`
 * streamNnUs / streamNnMaxUs, streamUs / streamMaxUs): mean and max us per line written, over
 * the last closed 5 s window of lines (audio/CostWindow.h: the fine cost clock, wall time).
 *
 *   nnLine()  `stream nn`'s NN line, formatted and written on the audio listener's task
 *             (core/audio/AudioListener.h, nnLine): one a step with a new spectral frame, so it
 *             sits in the listener's step but in none of the tracker's frame timers
 *   line()    `stream on`'s audio line, on the loop task (inputs/SerialConsole.cpp, streamTick):
 *             one per STREAM_PERIOD_MS (STREAM_FAST_PERIOD_MS with `stream fast`), in the loop
 *
 * Only lines written count (a skipped line, no host or no room, costs no formatting). A window
 * closes on a line, so after a stream stops its last closed window stays: 0 and 0 until a
 * stream has run 5 s since boot.
 *
 * Each window is written by its one task and read as plain words by `json info` (CostWindow).
 */
struct StreamCost {
    static CostWindow& nnLine() {
        static CostWindow w;
        return w;
    }
    static CostWindow& line() {
        static CostWindow w;
        return w;
    }
};
