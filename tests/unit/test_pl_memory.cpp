/**
 * K_MEM unit tests: the pattern lock signal's memories combined by their certainty (blinky-things/audio/
 * PatternLockSignal.h, K_MEM; docs/COUPLED_RHYTHM_PLAN_2026_12.md 5.3, "as designed"), native C++ at -O1 and -Ofast.
 * Known answers from each case's construction:
 *
 *   1. The combination (IDyOM's rule): one memory present gives its p exactly; two identical memories give the same p
 *      (weights 1/2 each); b = 0 is the plain geometric mean over {hit, no hit}, by hand; at b = 7 a certain memory
 *      outweighs a flat one by the formula's number, by hand, with the certainty taken per memory (not per bin); the
 *      relative-entropy floor; none present predicts nothing.
 *   2. F's counts, triangular: a train repeating exactly on integer frames gives (E + 0.5) / (E + 1) on its bin,
 *      (E / 2 + 0.5) / (E + 1) a frame off and 0.5 / (E + 1) two frames off, so the peak is the event's own bin (K_SNARE's);
 *      half a frame between two bins, 3/4 on each and 1/4 on the next (the later of the two predicted, as K_SNARE); the
 *      count unweighted; K_SOFT's candidates by their largest weighted p; under 2 epochs F is absent.
 *   3. S3: its bins (2 frames) on the lock's bins as S3 places events (lock bins 2k - 1 and 2k read S3 bin k, the last
 *      half bin wrapping to bin 0), its p exactly; a period outside the 4% tolerance, empty counts or no view: absent;
 *      the min-max reading (S3 alone, its p all below 0.5, still predicts its peak).
 *   4. T: off by default; on via the switch, the template of highest cosine (4otf on four-on-the-floor) and the
 *      combination with F by hand; refused at a cosine of 0.5 or less.
 *   5. End to end through RhythmSignals: S3 read after it learned the cycle that ended (its p bin for bin), a steady
 *      4-beat kick train predicts the kicks and locks; with S3 and F agreeing the bins are K_SNARE's, on even and odd
 *      frames (S3's 2-frame bins span two lock bins; F's single peak decides between them).
 *   6. The bias b from the setting (plmembias, PatternLockSignal::setMemBias): 7 by default, 0..16 kept, out of range
 *      the default; with F and S3 present, b = 0 weighs them equally and gives the plain geometric mean by hand, and
 *      b = 2, 7, 16 give the formula's weights by hand; through RhythmSignals b = 0 weighs F and S3 equally at the
 *      kick train's last report, and every other variant's records are the same at b = 0 and b = 16.
 *
 * Must-fail mutants: PatternLockSignal.h's PL_MUTANT 34-44 and 48 (39 in RhythmSignals.h; 48: the setting ignored,
 * b = 7). CI builds this file once per mutant and requires a failure (pr-validation.yml, "K_MEM unit tests").
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_pl_memory.cpp -o build/test_pl_memory
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "audio/RhythmSignals.h"

static int failures = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            failures++;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

// The same float expression on both sides: bit for bit at -O1. Under -Ofast (-freciprocal-math) the compiler may turn
// one side's division into a reciprocal product, so there it is equal to a part in 10^6.
static bool same(float x, float y) {
#ifdef __FAST_MATH__
    return std::fabs(x - y) <= 1e-6f * std::fabs(y);
#else
    return x == y;
#endif
}

typedef PatternLockSignal PL;
typedef std::function<bool(uint32_t)> Events;

struct PatternLockSignalTest {
    typedef PL::Memories Memories;
    static int combine(const Memories& m, float bias, float* out, float* wn) { return PL::combine(m, bias, out, wn); }
    static float logWeight(float h, float bias) { return PL::memLogWeight(h, bias); }
    // F's counts for the cycle (back, periodF) reported at `at`; returns E
    static int counts(const PL& pl, uint32_t at, float back, float periodF, bool soft, float* c) {
        const int32_t backQ = (int32_t)std::lround(back * (float)PL::Q), pQ = (int32_t)std::lround(periodF * (float)PL::Q);
        const PL::Reader rd(&pl, at);
        int64_t e0s[PL::EPOCHS];
        PL& self = const_cast<PL&>(pl);   // epochs() records its count
        const int E = self.epochs(rd, at, -(int64_t)backQ, pQ, false, e0s);
        pl.countBins(rd, at, e0s, E, (int)periodF, pQ, soft, c);
        return E;
    }
};
typedef PatternLockSignalTest T;

struct RhythmSignalsTest {
    static void snare(RhythmSignals& r, uint32_t f) { r.pl_.onSnare(f); }
};

// S3's p for counts (alpha, beta), RhythmSignals::p's expression
static float s3p(uint16_t a, uint16_t b) { return (a / 256.0f + 0.5f) / ((a + b) / 256.0f + 1.0f); }

// Drives one signal frame by frame (test_pattern_lock_signal.cpp's Drive): stage D's events decided 2 frames late.
struct Drive {
    PL pl;
    float a[PL::MAX_BINS], b[PL::MAX_BINS];
    uint32_t next = 0;
    explicit Drive(uint8_t variant = PL::K_MEM) { pl.setVariant(variant); }
    void run(uint32_t to, const Events& snare) {
        for (;; next++) {
            pl.onFrame(next);
            if (snare && next >= 2 && snare(next - 2)) {
                pl.onCandidate(next - 2, 1.0f);   // stage D's events are scored candidates: the lock reads those
                pl.onSnare(next - 2);
            }
            if (next == to) { next++; return; }
        }
    }
    void cycle(uint32_t frame, float back, float period, const PL::MemoryView* s3 = nullptr) {
        pl.onCycle(frame, back, period, a, b, nullptr, 0, s3);
    }
    std::vector<int> bins() const {
        std::vector<int> v;
        for (int j = 0; j < pl.len(); j++)
            if (pl.predicted(j)) v.push_back(j);
        return v;
    }
};
static std::vector<int> one(int j) { return std::vector<int>(1, j); }
static std::string str(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}
static const Events none = [](uint32_t) { return false; };

// --- 1: the combination ---
static void testCombination() {
    const int nb = 8;
    float cnt[nb];
    uint16_t al[nb], be[nb];
    float out[nb], wn[PL::MEMS];
    // one memory (S3 alone): its p exactly, weight 1
    for (int i = 0; i < nb; i++) { al[i] = (uint16_t)(256 * i + 37); be[i] = (uint16_t)(512 + 100 * i); }
    PL::MemoryView v = {al, be, nb, 16.0f};
    T::Memories s3only;
    s3only.nb = nb;
    s3only.s3 = &v;
    CHECK(T::combine(s3only, 7.0f, out, wn) == 1, "S3 alone: not one memory");
    bool exact = wn[1] == 1.0f && wn[0] == 0.0f && wn[2] == 0.0f;
    for (int j = 0; j < nb; j++) exact = exact && out[j] == s3p(al[j], be[j]);   // copied: exact at any flags
    CHECK(exact, "one memory present: not its p exactly");

    // two identical memories (F: E = 3, counts c; S3: alpha = 256 c, alpha + beta = 3 x 256): the same p, weights 1/2
    for (int j = 0; j < nb; j++) {
        cnt[j] = (float)(j % 4);
        al[j] = (uint16_t)(256 * (j % 4));
        be[j] = (uint16_t)(256 * 3 - al[j]);
    }
    T::Memories two;
    two.nb = nb;
    two.counts = cnt;
    two.E = 3;
    two.s3 = &v;
    CHECK(T::combine(two, 7.0f, out, wn) == 2, "F and S3: not two memories");
    bool sameP = std::fabs(wn[0] - 0.5f) < 1e-6f && std::fabs(wn[1] - 0.5f) < 1e-6f;
    for (int j = 0; j < nb; j++) sameP = sameP && std::fabs(out[j] - two.p(0, j)) < 1e-6f && two.p(0, j) == two.p(1, j);
    CHECK(sameP, "two identical memories: weights %g %g, p %g against %g", wn[0], wn[1], out[1], two.p(0, 1));

    // b = 0: equal weights, the plain geometric mean over {hit, no hit}, by hand
    for (int j = 0; j < nb; j++) {
        cnt[j] = (float)j * 0.5f;   // E = 4: p_F = (j / 2 + 0.5) / 5
        al[j] = (uint16_t)(256 * (7 - j));
        be[j] = (uint16_t)(256 * 2);
    }
    two.E = 4;
    T::combine(two, 0.0f, out, wn);
    double worst = 0.0;
    for (int j = 0; j < nb; j++) {
        const double p1 = two.p(0, j), p2 = two.p(1, j);
        const double g = std::sqrt(p1 * p2), h = std::sqrt((1.0 - p1) * (1.0 - p2));
        worst = std::fmax(worst, std::fabs(out[j] - g / (g + h)));
    }
    CHECK(worst < 1e-5 && std::fabs(wn[0] - 0.5f) < 1e-6f, "b = 0: %g off the geometric mean (weights %g %g)", worst,
          wn[0], wn[1]);

    // b = 7: F flat (E = 2, counts 1: p 1/2, 1 bit) against S3 certain on bins 0-3 (40 hits or 40 misses) and flat on 4-7
    // (20 and 20: p 1/2). S3's relative entropy is its mean over the bins, w = H^-7, by hand.
    for (int j = 0; j < nb; j++) {
        cnt[j] = 1.0f;
        al[j] = (uint16_t)(j < 4 ? (j % 2 ? 40 * 256 : 0) : 20 * 256);
        be[j] = (uint16_t)(j < 4 ? (j % 2 ? 0 : 40 * 256) : 20 * 256);
    }
    two.E = 2;
    T::combine(two, 7.0f, out, wn);
    double hS = 0.0;
    for (int j = 0; j < nb; j++) {
        const double p = two.p(1, j);
        hS += -(p * std::log2(p) + (1.0 - p) * std::log2(1.0 - p));
    }
    hS /= nb;
    const double wS = std::pow(hS, -7.0), wF = 1.0, W = wS + wF;   // H_F = 1 bit: w_F = 1
    worst = 0.0;
    for (int j = 0; j < nb; j++) {
        const double pf = two.p(0, j), ps = two.p(1, j);
        const double g1 = (wF * std::log(pf) + wS * std::log(ps)) / W, g0 = (wF * std::log(1.0 - pf) + wS * std::log(1.0 - ps)) / W;
        worst = std::fmax(worst, std::fabs(out[j] - 1.0 / (1.0 + std::exp(g0 - g1))));
    }
    CHECK(std::fabs(wn[1] - wS / W) < 1e-5 && worst < 1e-4,
          "b = 7: S3's weight %.6f (by hand %.6f, H %.4f bits), p %g off", wn[1], wS / W, hS, worst);
    // the certain bins follow S3 (hit or miss), the flat ones stay 1/2
    CHECK(out[1] > 0.95f && out[0] < 0.05f && std::fabs(out[5] - 0.5f) < 1e-6f, "b = 7: p %g %g %g", out[0], out[1],
          out[5]);

    // the floor: below 1e-3 bits every relative entropy weighs as 1e-3
    CHECK(T::logWeight(1e-5f, 7.0f) == T::logWeight(1e-3f, 7.0f) &&
              std::fabs(T::logWeight(1e-2f, 7.0f) - (float)(-7.0 * std::log(1e-2))) < 1e-4f,
          "the floor: %g %g %g", T::logWeight(1e-5f, 7.0f), T::logWeight(1e-3f, 7.0f), T::logWeight(1e-2f, 7.0f));

    // none present: nothing, the output untouched
    T::Memories nothing;
    nothing.nb = nb;
    out[0] = -1.0f;
    CHECK(T::combine(nothing, 7.0f, out, wn) == 0 && out[0] == -1.0f && wn[0] == 0.0f, "none present");
    Drive d;
    d.run(40, [](uint32_t f) { return f == 13; });
    d.cycle(40, 0.0f, 32.0f);   // one epoch: F absent; no S3
    CHECK(d.pl.memories() == 0 && d.pl.len() == 1 && d.bins().empty(), "none present: memories %d, len %d, bins %s",
          d.pl.memories(), d.pl.len(), str(d.bins()).c_str());
}

// --- 2: F's counts ---
static void testFCounts() {
    // stage D's events at 13 + 32 n, a cycle at 1000 (= 8 mod 32): 12 epochs, each event 5 frames in (bin 5)
    const Events train = [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; };
    Drive d;
    d.run(1000, train);
    d.cycle(1000, 0.0f, 32.0f);
    const float on = (12.0f + 0.5f) / (12.0f + 1.0f), near = (6.0f + 0.5f) / (12.0f + 1.0f), off = 0.5f / (12.0f + 1.0f);
    bool ok = d.pl.memories() == PL::MEM_F && d.pl.lastEpochs() == 12 && d.pl.memWeight(0) == 1.0f;
    for (int j = 0; j < 32; j++) ok = ok && same(d.b[j], j == 5 ? on : (j == 4 || j == 6 ? near : off));
    CHECK(ok, "an exact train: memories %d epochs %d, p(3..7) %g %g %g %g %g (want %g, %g, %g)", d.pl.memories(),
          d.pl.lastEpochs(), d.b[3], d.b[4], d.b[5], d.b[6], d.b[7], off, near, on);
    // one peak, on the event's own bin: K_SNARE's
    Drive ks(PL::K_SNARE);
    ks.run(1000, train);
    ks.cycle(1000, 0.0f, 32.0f);
    CHECK(d.bins() == one(5) && ks.bins() == one(5), "F predicts the event's bin: %s (K_snare %s)",
          str(d.bins()).c_str(), str(ks.bins()).c_str());
    // half a frame later the event sits between bins 5 and 6: 3/4 on each, 1/4 on bins 4 and 7; the peak rule takes the
    // later of the two equal bins, as it does for K_SNARE
    Drive h;
    h.run(1000, train);
    h.cycle(1000, 0.5f, 32.0f);
    Drive hs(PL::K_SNARE);
    hs.run(1000, train);
    hs.cycle(1000, 0.5f, 32.0f);
    const float tq = (9.0f + 0.5f) / 13.0f, oq = (3.0f + 0.5f) / 13.0f;
    CHECK(same(h.b[5], tq) && same(h.b[6], tq) && same(h.b[4], oq) && same(h.b[7], oq) && same(h.b[3], off) &&
              h.bins() == one(6) && hs.bins() == one(6),
          "half a frame off: p(3..7) %g %g %g %g %g (want %g, %g, %g x2), bins %s (K_snare %s)", h.b[3], h.b[4], h.b[5],
          h.b[6], h.b[7], off, oq, tq, str(h.bins()).c_str(), str(hs.bins()).c_str());
    // the lock is checked as K_SNARE's: stage D's events are its hits (a frame early of the prediction)
    Drive lk;
    for (uint32_t c = 64; c <= 1400; c += 32) {
        lk.run(c, [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; });
        lk.cycle(c, 0.0f, 32.0f);
    }
    CHECK(lk.pl.locked() && lk.pl.hits() == 16, "F's lock on stage D's events: %d/%d", lk.pl.hits(),
          lk.pl.historyLength());
    // under 2 epochs: absent
    Drive e;
    e.run(40, [](uint32_t f) { return f == 13; });
    e.cycle(40, 0.0f, 32.0f);
    CHECK(e.pl.memories() == 0 && e.pl.lastEpochs() == 1, "one epoch: memories %d", e.pl.memories());

    // K_SOFT's candidates: each bin's largest p x (1 - |d| / 2). Every cycle a candidate 5 frames in (p 0.3) and 6
    // frames in (p 0.9); in one epoch (the 4th newest) the 6-frame one is 0.4. Bin 4 reads half the first; bin 5 the
    // first or half the second, the larger; bin 6 the second or half the first; bin 7 half the second; bins 3 and 8 none.
    PL pl;
    for (uint32_t f = 0; f <= 1000; f++) {
        pl.onFrame(f);
        if (f % 32 == 13) pl.onCandidate(f, 0.3f);
        if (f % 32 == 14) pl.onCandidate(f, f == 1000 - 32 * 4 + 6 ? 0.4f : 0.9f);
    }
    float c[32];
    const int E = T::counts(pl, 1000, 0.0f, 32.0f, true, c);
    const float q3 = 77.0f / 255.0f, q9 = 230.0f / 255.0f, q4 = 102.0f / 255.0f;   // p in 1/255, rounded
    float want[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // bins 4-7
    for (int r = 0; r < 12; r++) {
        const float q = r == 3 ? q4 : q9;
        want[0] += q3 * 0.5f;
        want[1] += q3 > q * 0.5f ? q3 : q * 0.5f;
        want[2] += q > q3 * 0.5f ? q : q3 * 0.5f;
        want[3] += q * 0.5f;
    }
    CHECK(E == 12 && same(c[4], want[0]) && same(c[5], want[1]) && same(c[6], want[2]) && same(c[7], want[3]) &&
              c[3] == 0.0f && c[8] == 0.0f,
          "candidates: E %d, counts %g %g %g %g %g %g (want 0, %g, %g, %g, %g, 0)", E, c[3], c[4], c[5], c[6], c[7], c[8],
          want[0], want[1], want[2], want[3]);
    // the same signal read on stage D's train: no events, no counts
    T::counts(pl, 1000, 0.0f, 32.0f, false, c);
    float sum = 0.0f;
    for (int j = 0; j < 32; j++) sum += c[j];
    CHECK(sum == 0.0f, "stage D's train read the candidates: %g", sum);
}

// --- 3: S3 ---
static void testS3() {
    // a lock cycle of 32 bins over 32 frames, S3's 16 bins of 2 frames, F absent (one epoch)
    uint16_t al[16], be[16];
    for (int i = 0; i < 16; i++) { al[i] = (uint16_t)(256 * i); be[i] = (uint16_t)(256 * 2 + 7 * i); }
    const PL::MemoryView v = {al, be, 16, 32.0f};
    Drive d;
    d.run(40, none);
    d.cycle(40, 0.0f, 32.0f, &v);
    bool ok = d.pl.memories() == PL::MEM_S3 && d.pl.memWeight(1) == 1.0f;
    for (int j = 0; j < 32; j++) {
        const int k = j == 31 ? 0 : (j + 1) / 2;   // lock bins 2k - 1 and 2k: S3 bin k; bin 31 wraps to 0
        ok = ok && same(d.b[j], s3p(al[k], be[k]));
    }
    CHECK(ok, "S3's bins: memories %d, p(1) %g (S3 bin 1: %g), p(31) %g (bin 0: %g)", d.pl.memories(), d.b[1],
          s3p(al[1], be[1]), d.b[31], s3p(al[0], be[0]));
    // S3's p rises with its bin to bin 15 (lock bins 29, 30): its peak is lock bin 30
    CHECK(d.bins() == one(30), "S3 alone: bins %s", str(d.bins()).c_str());
    // the period: within 4% of the cycle in force either way, else absent
    const float periods[] = {33.0f, 30.9f, 33.5f, 30.5f};
    const bool present[] = {true, true, false, false};
    for (int i = 0; i < 4; i++) {
        const PL::MemoryView w = {al, be, 16, periods[i]};
        Drive p;
        p.run(40, none);
        p.cycle(40, 0.0f, 32.0f, &w);
        CHECK((p.pl.memories() == PL::MEM_S3) == present[i], "S3 at %g against 32: memories %d", (double)periods[i],
              p.pl.memories());
    }
    // empty counts, or no view: absent
    uint16_t z[16] = {0};
    const PL::MemoryView empty = {z, z, 16, 32.0f};
    Drive e;
    e.run(40, none);
    e.cycle(40, 0.0f, 32.0f, &empty);
    Drive n;
    n.run(40, none);
    n.cycle(40, 0.0f, 32.0f, nullptr);
    CHECK(e.pl.memories() == 0 && e.bins().empty() && n.pl.memories() == 0, "S3 empty: memories %d; no view: %d",
          e.pl.memories(), n.pl.memories());
    // the reading's min-max: S3's p at most 0.375 (bin 4: 1 hit, 2 misses; the rest 0.125) still predicts its peak,
    // bin 4's later lock bin (8)
    uint16_t a2[16], b2[16];
    for (int i = 0; i < 16; i++) { a2[i] = (uint16_t)(i == 4 ? 256 : 0); b2[i] = (uint16_t)(i == 4 ? 512 : 768); }
    const PL::MemoryView low = {a2, b2, 16, 32.0f};
    Drive m;
    m.run(40, none);
    m.cycle(40, 0.0f, 32.0f, &low);
    CHECK(m.bins() == one(8) && same(m.b[8], 0.375f), "S3's p below 0.5: bins %s (p %g)", str(m.bins()).c_str(), m.b[8]);
}

// --- 4: T ---
// Cycles of 64 frames from 0; stage D's events at `at` within every cycle, plus frame 64 x `extraCycle` + 0 once.
static Drive templateRun(std::vector<uint32_t> at, int extraCycle) {
    Drive d;
    const uint32_t end = 64 * 14;
    d.run(end, [at, extraCycle](uint32_t f) {
        for (uint32_t x : at)
            if (f % 64 == x) return true;
        return extraCycle >= 0 && f == 64u * (uint32_t)extraCycle;
    });
    d.cycle(end, 0.0f, 64.0f);
    return d;
}

static void testTemplates() {
    // off by default
    CHECK(!PL::memTemplates() && PL().memBias() == PL::MEM_BIAS, "the switches' defaults");
    const std::vector<uint32_t> fourFloor = {0, 16, 32, 48};
    Drive off = templateRun(fourFloor, -1);
    CHECK(off.pl.memories() == PL::MEM_F, "T off by default: memories %d", off.pl.memories());
    // on: four-on-the-floor's counts resampled to 16 bins are 4otf's shape (cosine 1): template 0
    PL::memTemplates() = true;
    Drive on = templateRun(fourFloor, -1);
    float c[64];
    const int E = T::counts(on.pl, 64 * 14, 0.0f, 64.0f, false, c);
    CHECK(on.pl.memories() == (PL::MEM_F | PL::MEM_T) && on.pl.memTemplate() == 0, "T on: memories %d, template %d",
          on.pl.memories(), on.pl.memTemplate());
    // the combination with F by hand: p_T = (2 t / max t + 0.5) / 3, t 4otf resampled onto 64 bins (its own values at
    // every 4th bin, linear between)
    double hF = 0.0, hT = 0.0, pf[64], pt[64];
    for (int j = 0; j < 64; j++) {
        const double pos = j / 64.0 * 16.0;
        const int i0 = (int)pos % 16;
        const double fr = pos - std::floor(pos);
        const double t = SEED_TEMPLATES[0][i0] * (1.0 - fr) + SEED_TEMPLATES[0][(i0 + 1) % 16] * fr;
        pt[j] = (2.0 * t / 0.25 + 0.5) / 3.0;
        pf[j] = (c[j] + 0.5) / (E + 1.0);
        hF += -(pf[j] * std::log2(pf[j]) + (1 - pf[j]) * std::log2(1 - pf[j]));
        hT += -(pt[j] * std::log2(pt[j]) + (1 - pt[j]) * std::log2(1 - pt[j]));
    }
    hF /= 64;
    hT /= 64;
    const double wF = std::pow(hF, -7.0), wT = std::pow(hT, -7.0), W = wF + wT;
    double worst = 0.0;
    for (int j = 0; j < 64; j++) {
        const double g1 = (wF * std::log(pf[j]) + wT * std::log(pt[j])) / W;
        const double g0 = (wF * std::log(1 - pf[j]) + wT * std::log(1 - pt[j])) / W;
        worst = std::fmax(worst, std::fabs(on.b[j] - 1.0 / (1.0 + std::exp(g0 - g1))));
    }
    CHECK(E == 12 && worst < 1e-4 && std::fabs(on.pl.memWeight(2) - wT / W) <= 0.5f / 255.0f + 1e-6f,
          "F with T: E %d, p %g off, T's weight %g (by hand %g)", E, worst, on.pl.memWeight(2), wT / W);
    // refused at a cosine of 0.5 or less: events on 16ths no template uses (1, 5, 9, 13 of 16), and one downbeat
    Drive ref = templateRun({4, 20, 36, 52}, 9);
    CHECK(ref.pl.memories() == PL::MEM_F, "a pattern unlike every template: memories %d (template %d)",
          ref.pl.memories(), ref.pl.memTemplate());
    PL::memTemplates() = false;
}

// --- 5: end to end through RhythmSignals ---
// Kicks every 32 frames from 10 + off; cycles of 128 frames from 10 (4 beats); with `snares`, stage D's events at the
// kicks (decided 2 frames late). After each report, `rep(frame)`.
static void rsRun(RhythmSignals& r, float* a, float* b, uint32_t off, bool snares, uint32_t until,
                  const std::function<void(uint32_t)>& rep) {
    const auto kick = [off](uint32_t f) { return f >= 10 + off && (f - 10 - off) % 32 == 0; };
    for (uint32_t f = 0; f <= until; f++) {
        r.onFrame(f, kick(f) ? 1.0f : 0.0f, 0.0f, kick(f) ? 20.0f : 0.0f);
        if (snares && f >= 2 && kick(f - 2)) RhythmSignalsTest::snare(r, f - 2);
        if (f >= 10 && (f - 10) % 128 == 0) {
            r.onCycle(f, 0.0f, 128.0f, a, b);
            if (rep) rep(f);
        }
    }
}

static std::vector<int> rsBins(const RhythmSignals& r) {
    std::vector<int> v;
    for (int j = 0; j < r.patternLock().len(); j++)
        if (r.patternLock().predicted(j)) v.push_back(j);
    return v;
}

static void testEndToEnd() {
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    // at the second report S3 has learned the first cycle and F has one epoch: S3 alone, its p bin for bin
    {
        RhythmSignals r;
        r.setPatternLockVariant(PL::K_MEM);
        bool checked = false, ok = false;
        rsRun(r, a, b, 0, false, 138, [&](uint32_t f) {
            if (f != 138) return;
            checked = true;
            ok = r.s3Active() && r.s3Bins() == 64 && r.patternLock().memories() == PL::MEM_S3;
            for (int j = 0; ok && j < 128; j++) {
                int i = (2 * j * 64 + 128) / 256;
                if (i >= 64) i -= 64;
                ok = same(b[j], r.s3P(i));
            }
        });
        CHECK(checked && ok, "S3 read after it learned the cycle that ended: memories %d, S3 active %d",
              r.patternLock().memories(), (int)r.s3Active());
    }
    // a steady 4-beat kick train: K_MEM predicts the kicks (F flat without stage D's events, S3's shape) and locks
    {
        RhythmSignals r;
        r.setPatternLockVariant(PL::K_MEM);
        rsRun(r, a, b, 0, false, 10 + 128 * 30, nullptr);
        const std::vector<int> want = {0, 32, 64, 96};
        CHECK(rsBins(r) == want && r.patternLock().locked() && r.patternLock().memories() == (PL::MEM_F | PL::MEM_S3),
              "kicks: bins %s, locked %d, memories %d", str(rsBins(r)).c_str(), (int)r.patternLock().locked(),
              r.patternLock().memories());
    }
    // S3 and F agreeing (stage D's events at the kicks): K_SNARE's bins, on even and odd frames
    for (uint32_t off = 0; off < 2; off++) {
        RhythmSignals m, s;
        m.setPatternLockVariant(PL::K_MEM);
        s.setPatternLockVariant(PL::K_SNARE);
        rsRun(m, a, b, off, true, 10 + 128 * 30, nullptr);
        rsRun(s, a, b, off, true, 10 + 128 * 30, nullptr);
        std::vector<int> wantS, wantM;
        for (int k = 0; k < 4; k++) {
            wantS.push_back(32 * k + (int)off);
            wantM.push_back(32 * k + (int)off);
        }
        CHECK(rsBins(s) == wantS && rsBins(m) == wantM && m.patternLock().locked() &&
                  m.patternLock().memories() == (PL::MEM_F | PL::MEM_S3),
              "kicks and stage D %u frames in: K_snare %s, K_mem %s, locked %d", (unsigned)off, str(rsBins(s)).c_str(),
              str(rsBins(m)).c_str(), (int)m.patternLock().locked());
    }
}

// --- 6: the bias from the setting ---
static double h2d(double p) { return -(p * std::log2(p) + (1.0 - p) * std::log2(1.0 - p)); }

static void testBias() {
    // the setting's range: 7 by default, 0..16 kept, out of range refused
    PL r;
    CHECK(r.memBias() == 7 && PL::MEM_BIAS == 7 && PL::MEM_BIAS_MAX == 16, "the default bias %d", r.memBias());
    r.setMemBias(0);
    const uint8_t b0 = r.memBias();
    r.setMemBias(16);
    const uint8_t b16 = r.memBias();
    const bool took17 = r.setMemBias(17);
    CHECK(b0 == 0 && b16 == 16 && !took17 && r.memBias() == 16, "the bias set 0, 16, 17: %d %d %d", b0, b16,
          r.memBias());

    // F (stage D's events at 13 + 32 n, 12 epochs at the report at 1000: bin 5) and S3 (16 bins of 2 frames, a hit
    // 6 in 7 at S3 bin 3, the rest 1 in 7), a 32-frame cycle: both present, the weights and p by hand per b
    uint16_t al[16], be[16];
    for (int i = 0; i < 16; i++) {
        al[i] = (uint16_t)(256 * (i == 3 ? 6 : 1));
        be[i] = (uint16_t)(256 * (i == 3 ? 1 : 6));
    }
    const PL::MemoryView v = {al, be, 16, 32.0f};
    const Events train = [](uint32_t f) { return f >= 13 && (f - 13) % 32 == 0; };
    double pf[32], ps[32], hF = 0.0, hS = 0.0;
    for (int j = 0; j < 32; j++) {
        pf[j] = (j == 5 ? 12.5 : (j == 4 || j == 6 ? 6.5 : 0.5)) / 13.0;
        const int k = j == 31 ? 0 : (j + 1) / 2;
        ps[j] = s3p(al[k], be[k]);
        hF += h2d(pf[j]);
        hS += h2d(ps[j]);
    }
    hF /= 32;
    hS /= 32;
    const uint8_t biases[] = {0, 2, 7, 16};
    for (uint8_t bias : biases) {
        Drive d;
        d.pl.setMemBias(bias);
        d.run(1000, train);
        d.cycle(1000, 0.0f, 32.0f, &v);
        const double wF = std::pow(hF, -(double)bias), wS = std::pow(hS, -(double)bias), W = wF + wS;
        double worst = 0.0;
        for (int j = 0; j < 32; j++) {
            const double g1 = (wF * std::log(pf[j]) + wS * std::log(ps[j])) / W;
            const double g0 = (wF * std::log(1.0 - pf[j]) + wS * std::log(1.0 - ps[j])) / W;
            worst = std::fmax(worst, std::fabs(d.b[j] - 1.0 / (1.0 + std::exp(g0 - g1))));
        }
        const double q = 0.5 / 255.0 + 1e-6;   // the weights are kept in 1/255 steps
        CHECK(d.pl.memories() == (PL::MEM_F | PL::MEM_S3) && std::fabs(d.pl.memWeight(0) - wF / W) <= q &&
                  std::fabs(d.pl.memWeight(1) - wS / W) <= q && worst < 1e-4,
              "b = %d from the setting: memories %d, weights %g %g (by hand %g %g; H %.4f %.4f bits), p %g off", bias,
              d.pl.memories(), d.pl.memWeight(0), d.pl.memWeight(1), wF / W, wS / W, hF, hS, worst);
        if (bias == 0) {
            // equal weights: the plain geometric mean over {hit, no hit}
            double gm = 0.0;
            for (int j = 0; j < 32; j++) {
                const double g = std::sqrt(pf[j] * ps[j]), h = std::sqrt((1.0 - pf[j]) * (1.0 - ps[j]));
                gm = std::fmax(gm, std::fabs(d.b[j] - g / (g + h)));
            }
            CHECK(d.pl.memWeight(0) == d.pl.memWeight(1) && gm < 1e-5, "b = 0: weights %g %g, %g off the geometric mean",
                  d.pl.memWeight(0), d.pl.memWeight(1), gm);
        }
    }

    // through RhythmSignals: b = 0 weighs F and S3 equally at the kick train's last report (at b = 7 S3's counts
    // outweigh F's)
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    float w0[2] = {0, 0}, w7[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        RhythmSignals rs;
        rs.setPatternLockVariant(PL::K_MEM);
        rs.setPatternLockMemBias(i == 0 ? 0 : 7);
        rsRun(rs, a, b, 0, true, 10 + 128 * 30, nullptr);
        float* w = i == 0 ? w0 : w7;
        w[0] = rs.patternLock().memWeight(0);
        w[1] = rs.patternLock().memWeight(1);
        CHECK(rs.patternLock().memories() == (PL::MEM_F | PL::MEM_S3) && rs.patternLock().memBias() == (i ? 7 : 0),
              "RhythmSignals at b = %d: memories %d, bias %d", i ? 7 : 0, rs.patternLock().memories(),
              rs.patternLock().memBias());
    }
    CHECK(w0[0] == w0[1] && w7[0] != w7[1], "RhythmSignals: weights at b = 0 %g %g, at b = 7 %g %g", w0[0], w0[1],
          w7[0], w7[1]);

    // every other variant: the same records at b = 0 and b = 16, report by report
    for (uint8_t var = 0; var < PL::VARIANTS; var++) {
        if (var == PL::K_MEM) continue;
        std::vector<std::string> recs[2];
        for (int i = 0; i < 2; i++) {
            RhythmSignals rs;
            rs.setPatternLockVariant(var);
            rs.setPatternLockMemBias(i == 0 ? 0 : 16);
            rsRun(rs, a, b, 1, true, 10 + 128 * 12, [&](uint32_t) {
                PL::Record rec;
                char buf[PL::RECORD_CHARS];
                if (rs.patternLock().record(rec)) {
                    PL::formatRecord(rec, buf);
                    recs[i].push_back(buf);
                }
            });
        }
        CHECK(recs[0] == recs[1] && recs[0].size() == 13, "variant %d: records differ between b = 0 and 16 (%zu, %zu)",
              var, recs[0].size(), recs[1].size());
    }
}

int main() {
    std::printf("sizeof(PatternLockSignal) = %zu, sizeof(RhythmSignals) = %zu\n", sizeof(PL), sizeof(RhythmSignals));
    testCombination();
    testFCounts();
    testS3();
    testTemplates();
    testEndToEnd();
    testBias();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("K_MEM: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
