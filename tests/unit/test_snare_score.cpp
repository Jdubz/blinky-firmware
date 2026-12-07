/**
 * SnareScore unit tests (blinky-things/audio/SnareScore.h; SNARE_DETECTION_RESEARCH_2026_12.md section 9, D.8),
 * native C++, at -O1 and -Ofast (the firmware core's flags: no NaN tests anywhere):
 *
 *   1. sizeof for several configurations equals the RAM model the trim study chooses by (snare_stage_d_ref.Variant.ram;
 *      test_snare_stage_d.py holds the constants below to the reference's).
 *   2. Candidates are run starts, decided 2 frames late; two candidates exactly 2 frames apart are both decided (the
 *      old one finished before the new one starts); the first MIN_SEEN are not scored; none is dropped.
 *   3. Known feature values on flat spectra: the noise attack (+20 dB), its 2-frame decay (-20 dB), the 1-frame decay,
 *      the noise share, the prominence over the k frames before (not the candidate's own).
 *   4. Silence and zero spectra give finite outputs (checked on the bits, which -Ofast can't compile away).
 *   5. The event equals logit >= LOGIT_TAU, and p is the logistic of the logit.
 *   6. newTrack(): the normaliser restarts at the next candidate (its warm-up again; the candidate's p equals a fresh
 *      score's on the same candidates since the signal), a pending candidate finishes on the old state, the size holds.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"; tracker-study.yml's test gate):
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_snare_score.cpp -o build/test_snare_score
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: the host builds the nRF52840's configuration as the target (the harness's)
#endif
#define BLINKY_HOST_HARNESS        // the host debug record (static: sizeof is the device's)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "audio/SnareScore.h"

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

// The RAM model (snare_stage_d_ref.py: BYTES_FIXED, BYTES_PER_RING_FRAME, BYTES_PER_Z).
constexpr int BYTES_FIXED = 172;
constexpr int BYTES_PER_RING_FRAME = 4;
constexpr int BYTES_PER_Z = 8;

constexpr int ram(int nz, int kAll, int kNoise) {
    return BYTES_FIXED + BYTES_PER_RING_FRAME * ((kAll > 0 ? kAll : 1) + (kNoise > 0 ? kNoise : 1)) +
           BYTES_PER_Z * (nz > 0 ? nz : 1);
}

// Configurations for the layout check (their weights are never read: sizeof doesn't instantiate step()).
template <int NZ_, int K_, uint8_t RING_>
struct LayoutCfg {
    static constexpr int NZ = NZ_;
    static constexpr int K = K_;
    static constexpr uint8_t RING = RING_;
};

static bool finite(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (u & 0x7F800000u) != 0x7F800000u;
}

static void testFastLogExp() {
    // log2Fast against the libm over 60 decades (the snare inputs: energies from 1e-5 up), exp2Fast over its range
    // log2Fast's error relative to the float result's own precision: 2e-6 plus 1.5e-7 of |log2 x| (at x = 1e20,
    // log2 x = 66.4 and one float ulp is 7.6e-6). In dB that is at most 1.2e-5 + 9e-7 x |dB|: L3 allows 1e-4.
    double worstL = 0.0, worstE = 0.0;
    // Normal floats only: -Ofast flushes denormals (1e-40) to zero. The score's inputs are >= EPS_DB (1e-5), or ratios
    // of two such values.
    for (int i = -300; i <= 200; i++) {
        const float x = std::pow(10.0f, i / 10.0f);
        const double ref = std::log2((double)x);
        const double err = std::fabs(SnareFeat::log2Fast(x) - ref) / (2e-6 + 1.5e-7 * std::fabs(ref));
        if (err > worstL) worstL = err;
    }
    for (int i = -3000; i <= 3000; i++) {
        const float x = i / 100.0f;
        const double ref = std::exp2((double)x);
        const double rel = std::fabs(SnareFeat::exp2Fast(x) - ref) / ref;
        if (rel > worstE) worstE = rel;
    }
    std::printf("log2Fast worst error %.3g of its bound, exp2Fast worst rel error %.3g\n", worstL, worstE);
    CHECK(worstL <= 1.0, "log2Fast error %g of its bound", worstL);
    CHECK(worstE < 1e-6, "exp2Fast error %g", worstE);
    CHECK(SnareFeat::log2Fast(0.0f) == -150.0f && SnareFeat::exp2Fast(-200.0f) == 0.0f, "edges");
    CHECK(std::fabs(SnareFeat::db(0.1f) - 20.0 * std::log10(0.1 + 1e-5)) < 1e-4, "db %g", SnareFeat::db(0.1f));
}

static void testLayout() {
    using S = SnareScoreT<SnareCfgS3>;
    std::printf("sizeof(SnareScoreT<SnareCfgS3>) = %zu, <SnareCfgNrf> = %zu\n", sizeof(S),
                sizeof(SnareScoreT<SnareCfgNrf>));
    CHECK(sizeof(S) == (size_t)ram(SnareCfgS3::NZ, SnareCfgS3::RING == SnareFeat::RING_BOTH ? SnareCfgS3::K : 0,
                                   SnareCfgS3::RING != SnareFeat::RING_NONE ? SnareCfgS3::K : 0),
          "full: sizeof %zu", sizeof(S));
    CHECK(sizeof(SnareScoreT<SnareCfgNrf>) ==
              (size_t)ram(SnareCfgNrf::NZ, SnareCfgNrf::RING == SnareFeat::RING_BOTH ? SnareCfgNrf::K : 0,
                          SnareCfgNrf::RING != SnareFeat::RING_NONE ? SnareCfgNrf::K : 0),
          "nrf: sizeof %zu", sizeof(SnareScoreT<SnareCfgNrf>));
    const size_t a = sizeof(SnareScoreT<LayoutCfg<0, 0, SnareFeat::RING_NONE>>);
    const size_t b = sizeof(SnareScoreT<LayoutCfg<6, 62, SnareFeat::RING_NOISE>>);
    const size_t c = sizeof(SnareScoreT<LayoutCfg<50, 16, SnareFeat::RING_BOTH>>);
    const size_t d = sizeof(SnareScoreT<LayoutCfg<48, 0, SnareFeat::RING_NONE>>);
    std::printf("layouts: none %zu, level6+noise62 %zu, all+both16 %zu, all(48)+none %zu\n", a, b, c, d);
    CHECK(a == (size_t)ram(0, 0, 0), "none: %zu vs %d", a, ram(0, 0, 0));
    CHECK(b == (size_t)ram(6, 0, 62), "level6+noise62: %zu vs %d", b, ram(6, 0, 62));
    CHECK(c == (size_t)ram(50, 16, 16), "all+both16: %zu vs %d", c, ram(50, 16, 16));
    CHECK(d == (size_t)ram(48, 0, 0), "all(48)+none: %zu vs %d", d, ram(48, 0, 0));
}

// A frame with every bin at `level`, the noise bands (bins 20-79) at `noise`.
struct Frames {
    float mag[128];
    SnareFrame f;
    explicit Frames(float level = 0.01f) {
        std::memset(&f, 0, sizeof(f));
        set(level, level);
        f.mag = mag;
        f.act = 0.5f; f.superflux = 3.0f; f.flux = 0.01f; f.bassflux = 0.01f; f.highflux = 0.001f;
        f.hfc = 1.0f; f.flat = 0.3f; f.crest = 2.0f; f.cent = 1500.0f; f.roll = 3000.0f; f.rawflux = 0.5f;
        f.noiseFlux = 0.001f; f.bandFluxSum = 0.004f;
    }
    void set(float level, float noise) {
        for (int i = 0; i < 128; i++) mag[i] = (i >= 20 && i < 80) ? noise : level;
    }
};

template <class S>
static void run(S& s, Frames& fr, uint32_t& frame, int n, float pulse = 0.0f) {
    for (int i = 0; i < n; i++) {
        fr.f.pulse = pulse;
        s.step(frame++, fr.f);
    }
}

static void testCandidatesAndTiming() {
    using S = SnareScoreT<SnareCfgS3>;
    S s;
    Frames fr;
    uint32_t frame = 1000;
    run(s, fr, frame, 5);
    // a run of three pulses: one candidate (at its first frame)
    const uint32_t c0 = frame;
    run(s, fr, frame, 3, 0.5f);
    CHECK(s.decided() == 1 && s.lastFrame() == c0, "run of 3: decided %u at %u (want 1 at %u)", s.decided(),
          s.lastFrame(), c0);
    // decided exactly 2 frames after the candidate
    run(s, fr, frame, 5);
    const uint32_t c1 = frame;
    run(s, fr, frame, 1, 0.5f);
    run(s, fr, frame, 1);
    CHECK(s.decided() == 1, "decided before n+2");
    run(s, fr, frame, 1);
    CHECK(s.decided() == 2 && s.lastFrame() == c1, "decided at n+2: %u at %u", s.decided(), s.lastFrame());
    // two candidates exactly 2 frames apart: both decided, none dropped
    run(s, fr, frame, 4);
    const uint32_t c2 = frame;
    run(s, fr, frame, 1, 0.5f);
    run(s, fr, frame, 1);
    run(s, fr, frame, 1, 0.5f);   // n+2 of the first: it finishes, then this one starts
    CHECK(s.decided() == 3 && s.lastFrame() == c2, "first of the pair: %u at %u", s.decided(), s.lastFrame());
    run(s, fr, frame, 2);
    CHECK(s.decided() == 4 && s.lastFrame() == c2 + 2 && s.dropped() == 0, "second of the pair: %u at %u, dropped %u",
          s.decided(), s.lastFrame(), s.dropped());
    // the first MIN_SEEN are not scored
    CHECK(!s.hasP() && s.scored() == 0, "scored inside the warm-up");
    for (int k = 0; k < SnareCfgS3::MIN_SEEN; k++) {
        run(s, fr, frame, 1, 0.5f);
        run(s, fr, frame, 4);
    }
    CHECK(s.scored() == s.decided() - (uint32_t)SnareCfgS3::MIN_SEEN && s.hasP(), "scored %u of %u", s.scored(),
          s.decided());
    // a candidate needs two frames before it
    S t;
    Frames g;
    uint32_t f2 = 0;
    run(t, g, f2, 1, 0.5f);
    run(t, g, f2, 1);
    run(t, g, f2, 1, 0.5f);
    run(t, g, f2, 3);
    CHECK(t.decided() == 1 && t.lastFrame() == 2, "frames 0-1 can't start a candidate: %u at %u", t.decided(),
          t.lastFrame());
}

static void testKnownFeatures() {
    using S = SnareScoreT<SnareCfgS3>;
    using namespace SnareFeat;
    S s;
    Frames fr(0.01f);
    uint32_t frame = 0;
    run(s, fr, frame, 100);
    fr.set(0.01f, 0.1f);          // the noise bands x10 at the candidate and the frame after: +20 dB
    run(s, fr, frame, 1, 0.7f);
    run(s, fr, frame, 1);
    fr.set(0.01f, 0.01f);         // back at n+2: -20 dB
    run(s, fr, frame, 1);
    CHECK(s.decided() == 1, "decided %u", s.decided());
    const float* x = S::debug.x;
    CHECK(std::fabs(x[NOISE_ATTACK1] - 20.0f) < 0.01f, "noise_attack1 %g", x[NOISE_ATTACK1]);
    CHECK(std::fabs(x[NOISE_ATTACK2] - 20.0f) < 0.01f, "noise_attack2 %g", x[NOISE_ATTACK2]);
    CHECK(std::fabs(x[DECAY2_NOISE] + 20.0f) < 0.01f, "decay2_noise %g", x[DECAY2_NOISE]);
    CHECK(std::fabs(x[DECAY1_NOISE]) < 1e-4f, "decay1_noise %g", x[DECAY1_NOISE]);
    CHECK(std::fabs(x[BODY_RISE1]) < 1e-4f && std::fabs(x[BODY_X_NOISE]) < 1e-4f, "body %g %g", x[BODY_RISE1],
          x[BODY_X_NOISE]);
    const float tn = 0.1f * 60, ta = 0.01f * 67 + tn;   // the noise bands hold bins 20-79 of 1-127
    CHECK(std::fabs(x[NOISE_SHARE] - tn / ta) < 1e-4f, "noise_share %g vs %g", x[NOISE_SHARE], tn / ta);
    CHECK(std::fabs(x[NOISE_PROMINENCE_DB] - 20.0f) < 0.01f, "noise prominence %g (the frames before, not n)",
          x[NOISE_PROMINENCE_DB]);
    CHECK(x[STRENGTH] == 0.7f && x[ACT] == 0.5f, "strength %g act %g", x[STRENGTH], x[ACT]);
    // the prominence window is the K frames before: a loud frame K+1 back is outside it, K back inside
    static const int backs[2] = {SnareCfgS3::K + 1, SnareCfgS3::K};
    for (int back : backs) {
        S u;
        Frames g(0.01f);
        uint32_t f = 0;
        run(u, g, f, 200 - back);
        g.set(0.01f, 1.0f);
        run(u, g, f, 1);
        g.set(0.01f, 0.01f);
        run(u, g, f, back - 1);
        g.set(0.01f, 0.1f);
        run(u, g, f, 1, 0.7f);
        run(u, g, f, 2);
        const float pr = S::debug.x[NOISE_PROMINENCE_DB];
        if (back > SnareCfgS3::K) CHECK(std::fabs(pr - 20.0f) < 0.01f, "loud frame outside the window: %g", pr);
        else CHECK(pr < 19.0f, "loud frame inside the window: %g", pr);
    }
}

static void testSilenceIsFinite() {
    using S = SnareScoreT<SnareCfgS3>;
    S s;
    Frames fr(0.0f);
    std::memset(&fr.f, 0, sizeof(fr.f));
    fr.f.mag = fr.mag;
    uint32_t frame = 0;
    for (int k = 0; k < 40; k++) {
        run(s, fr, frame, 1, 0.3f);
        run(s, fr, frame, 3);
    }
    CHECK(s.scored() > 0, "scored %u", s.scored());
    CHECK(finite(s.p()) && finite(s.logit()), "p %g logit %g", s.p(), s.logit());
    for (int i = 0; i < SnareFeat::COUNT; i++)
        CHECK(finite(S::debug.x[i]) && finite(S::debug.z[i]), "feature %d: x %g z %g", i, S::debug.x[i], S::debug.z[i]);
}

static void testEventIsTheLogitAgainstTau() {
    using S = SnareScoreT<SnareCfgS3>;
    S s;
    Frames fr(0.01f);
    uint32_t frame = 0;
    int checked = 0, ev = 0;
    for (int k = 0; k < 200; k++) {
        const float noise = 0.01f * (1.0f + (k * 37 % 23));
        fr.set(0.01f, noise);
        fr.f.act = 0.1f + (k * 13 % 17) / 20.0f;
        run(s, fr, frame, 1, 0.2f + (k * 7 % 11) / 12.0f);
        fr.set(0.01f, 0.01f);
        run(s, fr, frame, 3 + k % 3);
        if (s.hasP() && s.lastScored()) {
            checked++;
            ev += s.lastEvent();
            CHECK(s.lastEvent() == (s.logit() >= SnareCfgS3::LOGIT_TAU), "event vs logit at %d", k);
            const float lc = s.logit() > 30.0f ? 30.0f : (s.logit() < -30.0f ? -30.0f : s.logit());
            CHECK(std::fabs(s.p() - 1.0f / (1.0f + std::exp(-lc))) < 2e-6f, "p vs logit at %d", k);
        }
    }
    CHECK(checked > 150, "checked %d", checked);
    std::printf("event check: %d scored, %d events\n", checked, ev);
}

// A run of candidates with varied strength and noise, so the normaliser's state matters (each candidate 6 frames).
template <class S>
static void candidates(S& s, Frames& fr, uint32_t& frame, int n, int seed) {
    for (int k = 0; k < n; k++) {
        const float v = 0.002f + 0.001f * static_cast<float>((k * 7 + seed * 3) % 11);
        fr.set(0.01f, v);
        run(s, fr, frame, 1, 0.2f + 0.05f * static_cast<float>((k * 5 + seed) % 9));
        fr.set(0.01f, 0.002f);
        run(s, fr, frame, 5);
    }
}

static void testNewTrackRestartsTheNormaliser() {
    using S = SnareScoreT<SnareCfgS3>;
    S a, fresh;
    Frames fr, gr;
    uint32_t frame = 100, g = 100;
    run(a, fr, frame, 5);
    candidates(a, fr, frame, 30, 1);                 // an old track: past the warm-up
    CHECK(a.scored() == 30u - (uint32_t)SnareCfgS3::MIN_SEEN, "old track scored %u", a.scored());
    // a candidate pending when the signal comes finishes on the old state
    fr.set(0.01f, 0.006f);
    run(a, fr, frame, 1, 0.4f);
    a.newTrack();
    CHECK(a.restartPending(), "newTrack sets the flag");
    fr.set(0.01f, 0.002f);
    run(a, fr, frame, 5);
    CHECK(a.decided() == 31 && a.lastScored(), "the pending candidate was scored on the old state");
    CHECK(a.restartPending(), "still pending: no candidate has started since");
    // the new track: its first MIN_SEEN candidates are not scored, then p equals a fresh score's on the same frames
    // (the rings hold different audio before; both see the same 5 quiet frames of padding and constant spectra)
    run(fresh, gr, g, 40);
    const uint32_t s0 = a.scored();
    for (int k = 0; k < 20; k++) {
        candidates(a, fr, frame, 1, 100 + k);
        candidates(fresh, gr, g, 1, 100 + k);
        if (k == 0) CHECK(!a.restartPending(), "the flag is taken at the first candidate");
        CHECK(a.lastScored() == fresh.lastScored(), "candidate %d: scored %d vs fresh %d", k, a.lastScored(),
              fresh.lastScored());
        if (a.lastScored()) CHECK(std::fabs(a.p() - fresh.p()) < 1e-6f, "candidate %d: p %g vs fresh %g", k, a.p(),
                                  fresh.p());
    }
    CHECK(a.scored() - s0 == 20u - (uint32_t)SnareCfgS3::MIN_SEEN, "warm-up again: %u scored", a.scored() - s0);
    // without the signal the same candidates would have been scored at once (the mutant the check above refuses)
    S b;
    Frames hr;
    uint32_t h = 100;
    run(b, hr, h, 5);
    candidates(b, hr, h, 30, 1);
    candidates(b, hr, h, 1, 100);
    CHECK(b.lastScored(), "no signal: scored");
    CHECK(sizeof(S) == (size_t)ram(SnareCfgS3::NZ, SnareCfgS3::RING == SnareFeat::RING_BOTH ? SnareCfgS3::K : 0,
                                   SnareCfgS3::RING != SnareFeat::RING_NONE ? SnareCfgS3::K : 0),
          "the flag fits the padding");
}

int main() {
    testFastLogExp();
    testLayout();
    testCandidatesAndTiming();
    testKnownFeatures();
    testSilenceIsFinite();
    testEventIsTheLogitAgainstTau();
    testNewTrackRestartsTheNormaliser();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("SnareScore: all tests passed\n");
    return 0;
}
