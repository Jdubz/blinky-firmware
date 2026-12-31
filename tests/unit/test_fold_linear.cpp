/**
 * FoldLinear unit tests (blinky-things/audio/FoldLinear.h), native C++. addRuns must add exactly what the per-sample
 * fold adds (fold[j] += sample(x, start + j) * weight, the callers' loop before 2026-12-25), bit for bit: compared as
 * bytes, never with a tolerance. Starts at and around every binade edge the folds cross (1 to 512), ties on a
 * coarser binade's grid, integer and sub-1 starts, then random ones. CI builds it at -O1, -O2 and -Ofast (where the
 * compiler may contract either loop into fused multiply-adds: on aarch64, and on the M4 for the chips).
 *
 * Epoch::at(j), the bin-by-bin reader, must equal sample(x, start + j) the same way.
 *
 * Must-fail mutants (FOLD_MUTANT, CI builds each): 1 one run per epoch (binades ignored), 2 each run one sample into
 * the next binade; 3 and 4 the same in Epoch.
 *
 *   g++ -std=c++17 -Wall -Wextra -Werror -O2 -Iblinky-things tests/unit/test_fold_linear.cpp -o build/test_fold_linear
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "audio/FoldLinear.h"

static int failures = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
            failures++;                                               \
        }                                                             \
    } while (0)

struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 11);
    }
    float uniform() { return static_cast<float>(next() & 0xFFFFFF) / 16777216.0f; }   // [0, 1), 24 bits
};

static constexpr int LEN = 801;   // the longest source (792) and then some
static float x[LEN + 1];

// The callers' loop before 2026-12-25 (AudioTracker.cpp: pass 2, the accent fold, PLP's level fold).
static void perSample(float* fold, float start, int n, float weight) {
    for (int j = 0; j < n; j++) fold[j] += FoldLinear::sample(x, start + j) * weight;
}

static int cases = 0;
static int multiRun = 0;   // cases whose epoch crossed a binade: more than one run

// The weight goes through a volatile, as the callers' weights are run-time values: a constant weight (1) lets -Ofast
// reassociate the per-sample sum differently from addRuns's (fold + x + f * d), a case no caller has.
static void compare(float start, int n, float weightIn, Rng& rng) {
    volatile float opaque = weightIn;
    const float weight = opaque;
    if (start < 0.0f || n <= 0) return;
    if (static_cast<int>(start + static_cast<float>(n - 1)) + 1 > LEN) return;   // sample() reads x[i + 1]
    float a[512], b[512];
    for (int j = 0; j < n; j++) a[j] = b[j] = rng.uniform() - 0.5f;   // earlier epochs' sums
    perSample(a, start, n, weight);
    FoldLinear::addRuns(b, x, start, n, weight);
    // The bin-by-bin reader against sample() itself
    FoldLinear::Epoch epoch(x, start);
    for (int j = 0; j < n; j++) {
        const float want = FoldLinear::sample(x, start + j), got = epoch.at(j);
        if (std::memcmp(&want, &got, sizeof(float)) != 0) {
            CHECK(false, "Epoch: start %.9g n %d: bin %d sample %.9g at %.9g", start, n, j, want, got);
            break;
        }
    }
    cases++;
    const float last = start + static_cast<float>(n - 1);
    if (static_cast<int>(start) == 0 || std::floor(std::log2(last)) != std::floor(std::log2(start))) multiRun++;
    if (std::memcmp(a, b, n * sizeof(float)) != 0) {
        int j = 0;
        while (a[j] == b[j] && std::memcmp(&a[j], &b[j], sizeof(float)) == 0) j++;
        CHECK(false, "start %.9g (0x%08x) n %d: bin %d per-sample %.9g addRuns %.9g", start,
              [&] { uint32_t u; std::memcpy(&u, &start, 4); return u; }(), n, j, a[j], b[j]);
    }
}

int main() {
    Rng rng{0x9E3779B97F4A7C15ull};
    for (int i = 0; i <= LEN; i++) x[i] = (i % 17 == 0) ? 0.0f : rng.uniform() * 2.0f - 0.7f;
    const int lens[] = {1, 2, 3, 16, 17, 33, 85, 128, 129, 267, 404};
    const float weights[] = {1.0f, 0.716531f, 0.0497871f};

    // Around every binade edge an epoch's indices cross.
    for (int e = 0; e <= 9; e++) {
        const float edge = std::ldexp(1.0f, e);
        const float offs[] = {0.0f, 1e-7f, 1e-6f, 1e-4f, 0.25f, 0.5f, 0.75f, 0.999f, 1.0f, 1.5f, 3.7f, 7.25f, 16.0f};
        for (float o : offs) {
            for (float s : {edge - o, edge + o, std::nextafter(edge - o, 0.0f), std::nextafter(edge + o, 2048.0f)}) {
                for (int n : lens) {
                    for (float w : weights) {
                        compare(s, n, w, rng);
                        compare(std::nextafter(s, 0.0f), n, w, rng);
                    }
                }
            }
        }
    }
    // Ties: start's remainder exactly half a coarser binade's grid (k * 2^-20 on 3 is a tie on [16, 32)'s 2^-19,
    // ...), so the sum's round-to-even and start's agree only because j is an even number of grid steps.
    for (int base : {0, 1, 3, 5, 9, 14, 30, 62, 126, 250}) {
        for (int p = 10; p <= 23; p++) {
            for (int k = 1; k < 8; k++) {
                const float s = static_cast<float>(base) + std::ldexp(static_cast<float>(k), -p);
                for (int n : lens) compare(s, n, 0.716531f, rng);
            }
        }
    }
    // Integer starts (the newest epoch, and the integer-period accent fold) and starts below 1.
    for (int s = 0; s < 400; s++) {
        for (int n : lens) compare(static_cast<float>(s), n, 1.0f, rng);
    }
    for (int i = 0; i < 2000; i++) compare(rng.uniform(), 1 + static_cast<int>(rng.next() % 404), 1.0f, rng);
    // The folds' own starts: count - period, then period after period down to 0, at random fractional periods.
    for (int t = 0; t < 4000; t++) {
        const int period = 16 + static_cast<int>(rng.next() % 389);   // 16..404
        const float periodF = static_cast<float>(period) + (rng.uniform() - 0.5f);
        const int count = 2 * period + static_cast<int>(rng.next() % (793 - 2 * period > 0 ? 793 - 2 * period : 1));
        if (count > 792) continue;
        float w = 1.0f;
        for (float start = static_cast<float>(count - period); start >= 0.0f; start -= periodF) {
            compare(start, period, w, rng);
            w *= 0.716531f;
        }
    }
    // Random starts anywhere.
    for (int t = 0; t < 40000; t++) {
        const int n = 1 + static_cast<int>(rng.next() % 404);
        compare(rng.uniform() * static_cast<float>(LEN - n), n, rng.uniform(), rng);
    }

    CHECK(cases > 100000, "only %d cases ran", cases);
    CHECK(multiRun > cases / 2, "only %d of %d cases crossed a binade", multiRun, cases);
    std::printf("fold linear: %d cases (%d over more than one run), %d failure(s)\n", cases, multiRun, failures);
    return failures == 0 ? 0 : 1;
}
