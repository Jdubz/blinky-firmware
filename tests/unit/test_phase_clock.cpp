/**
 * PhaseClock::newAccent unit tests (blinky-things/audio/PhaseClock.h; coupled-rhythm plan 4.26, "Cycles in report
 * order") — native C++.
 *
 * A forward phase correction across the accent counts a new accent (a cycle report and a beat) only if the cycle it
 * implies begins more than SAME_ACCENT_FRAMES (50 ms) after the last one counted. Until 2026-12-09 every forward
 * crossing counted one, and a snap to another period could count the accent just counted a second time, as a cycle
 * starting before it or within 50 ms after it (21 reports on 10 of the 18 reviews at staging 9b0e271).
 *
 *   - known answers from those reports (frame, back of the last one counted and of the new one): each before or within
 *     50 ms after its predecessor is not new; the nearest one beyond, 81 ms (techno-machine-drum), is;
 *   - at a constant period nothing changes: every forward correction (any gain up to 1, any phase error in
 *     [-0.5, 0.5), any phase, periods of 20-250 frames) from the last counted accent is a new accent;
 *   - the boundary: exactly 50 ms is not new, a little more is;
 *   - the must-fail variant (plan 3.3): the old rule, every forward crossing a new accent, counts breakbeat-drive's
 *     accent twice.
 *
 * Compile and run (CI: pr-validation.yml, "Tracker Harness"):
 *   g++ -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=undefined -DARDUINO_ARCH_NRF52 -DBLINKY_PLATFORM_NRF52840 \
 *     -Iblinky-simulator/include -Iblinky-things tests/unit/test_phase_clock.cpp -o build/test_phase_clock \
 *     && build/test_phase_clock
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "audio/PhaseClock.h"

static int g_failed = 0;
#define EXPECT(cond, ...) do { if (!(cond)) { g_failed++; std::printf("  FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

using Rule = bool (*)(int32_t, float, float);

// The rule until 2026-12-09: a forward crossing always counted a new accent.
static bool oldRule(int32_t, float, float) { return true; }

// A report pair from the harness on a review (tracker-study 48465489993): (frame, back) of the last cycle counted and
// of the forward correction, as reported (breakbeat-drive, dnb-energetic, garage) or rebuilt from the reported starts.
struct Pair { const char* where; int32_t f0; float b0; int32_t f1; float b1; bool isNew; };

static bool newOf(Rule rule, const Pair& p) { return rule(p.f1 - p.f0, p.b0, p.b1); }

// breakbeat-drive at 8.9 s (80 -> 20 -> 80 frames): the cycle counted at frame 558 is reported again at 572, 2 frames
// earlier. The rule must not count it.
static const Pair BREAKBEAT = {"breakbeat-drive 8.9 s", 558, 0.8096f, 572, 16.8543f, false};

int main() {
    std::printf("PhaseClock::newAccent\n");

    EXPECT(std::fabs(PhaseClock::SAME_ACCENT_FRAMES - 3.125f) < 1e-6f, "50 ms is %g frames", PhaseClock::SAME_ACCENT_FRAMES);

    // Known answers: starts before their predecessor, within 50 ms after it, and the nearest beyond (81 ms).
    const Pair pairs[] = {
        BREAKBEAT,
        {"dnb-energetic-breakbeat 141 s (-338 ms)", 8834, 6.8704f, 8858, 52.0003f, false},
        {"garage-uk-2step 45 s (-0.4 ms)", 2828, 5.9146f, 2852, 29.9375f, false},
        {"edm-trap-electro (+0.5 ms)", 2554, 0.064f, 2580, 26.0320f, false},
        {"afrobeat-feelgood-groove (+47 ms)", 8080, 0.988f, 8100, 18.029f, false},
        {"techno-machine-drum (+81 ms)", 2503, 0.987f, 2520, 12.909f, true},
    };
    for (const Pair& p : pairs) {
        const float dt = static_cast<float>(p.f1 - p.f0) + p.b0 - p.b1;
        EXPECT(newOf(PhaseClock::newAccent, p) == p.isNew, "%s: start %+.3f frames after the last: new %d", p.where,
               static_cast<double>(dt), newOf(PhaseClock::newAccent, p) ? 1 : 0);
    }

    // The boundary: a start exactly 3.125 frames after the last is the same accent, 3.2 frames after is new.
    EXPECT(!PhaseClock::newAccent(10, 0.5f, 7.375f), "exactly 50 ms after");
    EXPECT(PhaseClock::newAccent(10, 0.5f, 7.3f), "3.2 frames after");

    // At a constant period every forward correction from the last counted accent is new. The last accent was counted
    // at a natural wrap (`b0` frames before its report, under a frame); `n` frames later the phase since it is
    // (n + b0) / P; a correction of gain g and error e crosses forward when phase + g e >= 1, landing at
    // q = phase + g e - 1, so back = q P and the new start is P (1 - g e) >= P / 2 after the last.
    int crossings = 0;
    for (float P = 20.0f; P <= 250.0f; P += 7.5f) {
        for (float b0 : {0.0f, 0.37f, 0.99f}) {
            for (int n = 1; n < static_cast<int>(P) + 2; n++) {
                const float phase = (static_cast<float>(n) + b0) / P;
                if (phase >= 1.0f) break;
                for (float g : {0.3f, 0.5f, 1.0f}) {
                    for (float e = -0.5f; e < 0.5f; e += 0.01f) {
                        const float p = phase + g * e;
                        if (p < 1.0f) continue;
                        crossings++;
                        const float back = (p - 1.0f) * P;
                        EXPECT(PhaseClock::newAccent(n, b0, back), "P %g n %d b0 %g g %g e %g: back %g", P, n, b0, g, e,
                               static_cast<double>(back));
                    }
                }
            }
        }
    }
    EXPECT(crossings > 10000, "the sweep made %d forward corrections", crossings);

    // --- sameAccentAhead: after a backward correction across the accent, is the crossing ahead the one counted? ---
    // A snap 80 -> 20 frames 34 frames after the last accent, to phase 0.95: the crossing a frame ahead is another one.
    // (Until 2026-12-26 every such crossing was skipped: the beat and its cycle were lost.)
    EXPECT(!PhaseClock::sameAccentAhead(33, 0.0f, 0.05f * 20.0f, 20.0f), "a snap 80 -> 20: a new accent ahead");
    EXPECT(PhaseClock::sameAccentAhead(3, 0.2f, 0.05f * 20.0f, 20.0f), "3 frames after the accent: the same one");
    // At a constant period every backward correction from the last counted accent re-crosses that accent.
    int backs = 0;
    for (float P = 20.0f; P <= 250.0f; P += 7.5f)
        for (float b0 : {0.0f, 0.37f, 0.99f})
            for (int n = 0; n < static_cast<int>(P); n++) {
                const float phase = (static_cast<float>(n) + b0) / P;
                for (float g : {0.3f, 0.5f, 1.0f})
                    for (float e = -0.5f; e < 0.5f; e += 0.01f) {
                        const float p = phase + g * e;
                        if (phase >= 1.0f || p >= 0.0f) continue;
                        backs++;
                        EXPECT(PhaseClock::sameAccentAhead(n, b0, -p * P, P), "P %g n %d b0 %g g %g e %g", P, n, b0, g, e);
                    }
            }
    EXPECT(backs > 10000, "the sweep made %d backward corrections", backs);

    // The must-fail variant: the old rule counts breakbeat-drive's accent twice.
    EXPECT(newOf(PhaseClock::newAccent, BREAKBEAT) == false, "the rule counts breakbeat-drive's accent once");
    EXPECT(newOf(oldRule, BREAKBEAT) == true, "the old rule counted it twice (the variant must differ)");

    if (g_failed) {
        std::printf("%d FAILED\n", g_failed);
        return 1;
    }
    std::printf("all PhaseClock checks passed\n");
    return 0;
}
