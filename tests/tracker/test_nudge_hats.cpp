// nudge_hats.h against known answers; its must-fail mutants (NH_MUTANT 1-3) must fail here.
#include <cstdio>

#include "nudge_hats.h"

static int failures = 0;
#define CHECK(c, what) do { if (!(c)) failures++, std::printf("FAIL %d: %s\n", __LINE__, what); } while (0)

int main() {
    using V = std::vector<double>;
    // a beat of 0.5 s: bars of 2 s. Out of order, up to 40 ms off its place.
    CHECK((hats::repeating({4.29, 0.25, 2.25, 6.25, 8.25}, {}, 0.5) == V{2.25, 4.29, 6.25}), "in the order of time; the two ends have only two bars to repeat in");
    CHECK((hats::repeating({0.25, 2.25, 4.25, 6.25, 8.25, 10.25}, {}, 0.5) == V{2.25, 4.25, 6.25, 8.25}), "three of the four are enough");
    CHECK((hats::repeating({0.25, 4.25, 8.25, 12.25}, {}, 0.5).empty()), "every second bar isn't most bars");
    CHECK((hats::repeating({1.1, 3.4, 5.7, 7.2}, {}, 0.5).empty()), "hi-hats that don't repeat");
    CHECK((hats::repeating({0.25, 2.25, 4.31, 6.25, 8.25}, {}, 0.5).empty()), "60 ms off is another place");
    CHECK((hats::repeating({0.25, 2.25, 4.25, 6.25, 8.25}, {4.23}, 0.5) == V{2.25, 6.25}), "one on a drum is the drum's");
    CHECK((hats::repeating({0.25, 2.25, 4.25, 6.25, 8.25}, {2.25, 6.25}, 0.5) == V{4.25}), "one on a drum still counts as a repeat of the others");
    CHECK(hats::repeating({}, {1}, 0.5).empty(), "none");
    bool threw = false;
    try { hats::repeating({1}, {}, 0); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "no beat");
    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("nudge_hats: all checks passed\n");
    return 0;
}
