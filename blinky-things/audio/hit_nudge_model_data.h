#pragma once
// The hit nudge's network (HitNudge.h). Generated: blinky_time ml-training/scripts/nudge_set.py export. Don't edit.
// Run net-1176-2, trained on the rows of firmware=cf700583032ca4789564210f73e5ce6adeb449f6 config=esp32s3,mic-path-2026-12-30a.
#include "HitNudgeRule.h"

struct HitNudgeModel {
    static constexpr int IN = 208, HIDDEN = 96;
    static constexpr const char* ID = "dfc704c12662";   // of the weights
    static hitnudge::Say say() { return {0.598289547, -1.85459548, -0.731484722, 16.0}; }
    // the big matrices, a scale a row: weight = q * scale
    static const int16_t* w1();
    static const float* w1Scale();
    static const int16_t* w2();
    static const float* w2Scale();
    static const float* mean();
    static const float* spread();
    static const float* b1();
    static const float* b2();
    static const float* w3();
    static const float* b3();
};
