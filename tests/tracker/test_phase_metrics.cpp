// T2's known answers (tests/tracker/phase_metrics.h, 4f's screen: plan 5.3f), by construction:
//   1. lock: one phase repeated 1; {0, 0.5} 1 by m = 2 (0 at m = 1); {0, 0.25, 0.5, 0.75} 1 by m = 4; 3 phases a third
//      apart 0 (no m in {1, 2, 4} folds them).
//   2. windowStarts: rows every 16 ms to 20 s give windows 10..15 s (w + 4 <= the last row); rows every 0.5 s (8 in a
//      window) give none (the 10-row floor).
//   3. Kicks on the beat of a phase locked to them: every kick reads phase 0, lock 1, so T2 = 1 - the null; the null
//      over a uniform phase is about E|mean of 8 unit vectors| maxed over m, so T2 lies in (0.4, 0.8). Kicks on the
//      half beat alternating with the beat: the same through m = 2.
//   4. Kicks at random times: T2 near 0 (|T2| < 0.1).
//   5. The kick's row is the first at or after it: rows whose phase is 0 on every third row and scattered between,
//      kicks exactly on rows with phase 0: lock 1 (T2 > 0.4); the row before would read the scatter.
//   6. Blind to a constant offset: the beat kicks against a phase running 0.1 cycle late give the same T2 within 0.05.
// Must-fail mutants (PHM_MUTANT 1-4): 1 m = 1 only (cases 1 and 3), 2 no null (case 3: T2 near 1), 3 the row before
// (case 5), 4 no 10-row floor (case 2).
//
//   g++ -std=c++17 -O2 -I<corpus>/cpp -Itests/tracker tests/tracker/test_phase_metrics.cpp -o build/test_phase_metrics
#include <cmath>
#include <cstdio>
#include <vector>

#include "phase_metrics.h"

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

static double frac(double x) { return x - std::floor(x); }

int main() {
    // 1
    CHECK(std::fabs(phm::lock({0.3, 0.3, 0.3}) - 1.0) < 1e-12, "one phase: 1");
    CHECK(std::fabs(phm::lock({0.0, 0.5, 0.0, 0.5}) - 1.0) < 1e-12, "{0, 0.5}: 1 by m = 2, got %g",
          phm::lock({0.0, 0.5, 0.0, 0.5}));
    CHECK(std::fabs(phm::lock({0.0, 0.25, 0.5, 0.75}) - 1.0) < 1e-12, "quarters: 1 by m = 4");
    CHECK(phm::lock({0.0, 1.0 / 3, 2.0 / 3}) < 1e-12, "thirds: 0, got %g", phm::lock({0.0, 1.0 / 3, 2.0 / 3}));

    // 2
    std::vector<double> tl, sparse;
    for (int i = 0; i * 0.016 < 20.0; i++) tl.push_back(i * 0.016);
    for (int i = 0; i * 0.5 < 20.0; i++) sparse.push_back(i * 0.5);
    const auto ws = phm::windowStarts(tl);
    CHECK(ws.size() == 6 && ws.front() == 10.0 && ws.back() == 15.0, "windows 10..15 s, got %zu", ws.size());
    CHECK(phm::windowStarts(sparse).empty(), "8 rows a window: none, got %zu", phm::windowStarts(sparse).size());

    // 3, 4, 6: rows every 16 ms for 60 s, a 0.5 s beat
    std::vector<double> t, ph, late, beat, half, rnd, scatter;
    for (int i = 0; i * 0.016 < 60.0; i++) {
        t.push_back(i * 0.016);
        ph.push_back(frac(i * 0.016 / 0.5));
        late.push_back(frac(i * 0.016 / 0.5 - 0.1));
    }
    for (int k = 0; k * 0.5 < 60.0; k++) {
        beat.push_back(k * 0.5);
        half.push_back(k * 0.5 + (k % 2 ? 0.25 : 0.0));   // phases 0 and 0.5 alternating
    }
    blinky_scoring::SplitMix64 r(7);
    for (int k = 0; k < 120; k++) rnd.push_back(r.uniform(0.0, 60.0));
    const phm::T2 a = phm::t2(t, ph, beat);
    CHECK(a.scored == a.windows && a.windows == 46, "every window scored (10..55 s): %d of %d", a.scored, a.windows);
    CHECK(a.mean > 0.4 && a.mean < 0.8, "locked kicks: T2 %g (1 - the null)", a.mean);
    const phm::T2 h = phm::t2(t, ph, half);
    CHECK(h.mean > 0.4 && h.mean < 0.8, "the half beat through m = 2: T2 %g", h.mean);
    const phm::T2 z = phm::t2(t, ph, rnd);
    CHECK(std::fabs(z.mean) < 0.1, "random kicks: T2 %g", z.mean);
    const phm::T2 l = phm::t2(t, late, beat);
    CHECK(std::fabs(l.mean - a.mean) < 0.05, "a constant offset: %g against %g", l.mean, a.mean);

    // 5
    for (size_t i = 0; i < t.size(); i++) scatter.push_back(i % 3 == 0 ? 0.0 : frac(static_cast<double>(i) * 0.618));
    std::vector<double> onRows;
    for (size_t i = 0; i < t.size(); i += 30) onRows.push_back(t[i]);
    const phm::T2 s = phm::t2(t, scatter, onRows);
    CHECK(s.mean > 0.4, "kicks on the rows with phase 0: T2 %g", s.mean);

    if (failures) {
        std::printf("%d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("test_phase_metrics: all checks passed\n");
    return 0;
}
