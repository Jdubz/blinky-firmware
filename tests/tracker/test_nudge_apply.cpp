// Known answers for nudge_apply.h. Build: g++ -std=c++17 -O1 tests/tracker/test_nudge_apply.cpp; each NA_MUTANT 1-5 must fail.
#include "nudge_apply.h"

#include <cstdio>

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
    using namespace nudge;
    {   // 10 predicted places, 6 of them drums; 90 empty, 9 drums. A model that knows half of the empty places' drums.
        std::vector<Seen> v;
        for (int i = 0; i < 10; i++) v.push_back({true, i < 6, 0.6});
        for (int i = 0; i < 90; i++) v.push_back({false, i < 9, i < 5 ? 0.9 : 0.1});
        const Say s = fit(v);
        CHECK(near(s.yes, std::log(1.5)) && near(s.no, std::log(1.0 / 9)), "the priors: %g %g", s.yes, s.no);
        // the known ones end at the empty prior + 2, under the predicted prior: F 2*11/(15+15) with them, 2*6/(10+15) without
        CHECK(near(s.cut, s.no + 2), "the cut takes them in: %g", s.cut);
        CHECK(s.predicts(false, 0.9) && !s.predicts(false, 0.1), "added when the model is clear");
        CHECK(s.predicts(true, 0.6) && !s.predicts(true, 0.01), "dropped when the model is clear");
        CHECK(near(s.at(false, 1.0), s.no + 2) && near(s.at(true, 0.0), s.yes - 2), "at most the cap either way");
        CHECK(near(s.at(true, 0.5), 0.0), "inside the cap: the model's own chance");
    }
    {   // the largest F isn't the largest share right: 4 sure drums, then 6 drums among 10
        std::vector<Seen> v;
        for (int i = 0; i < 4; i++) v.push_back({true, true, 0.95});
        for (int i = 0; i < 10; i++) v.push_back({true, i < 6, 0.6});
        for (int i = 0; i < 80; i++) v.push_back({false, i < 1, 0.0125});
        const Say s = fit(v);
        CHECK(s.predicts(true, 0.6) && !s.predicts(false, 0.0125), "both groups predicted: cut %g", s.cut);
    }
    {   // a model that would have the lock's own predictions dropped when it isn't sure
        std::vector<Seen> v;
        for (int i = 0; i < 100; i++) v.push_back({true, i < 1, 0.01});
        for (int i = 0; i < 100; i++) v.push_back({false, i < 50, 0.5});
        bool threw = false;
        try { fit(v); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw, "a cut outside the priors is refused");
    }
    {
        CHECK(near(timeOf(100, {{0.8, 2}, {0.2, -3}, {-1, 5}, {0, 4}}), 101), "where the hits were heard: %g", timeOf(100, {{0.8, 2}, {0.2, -3}, {-1, 5}, {0, 4}}));
        CHECK(near(timeOf(100, {{0, 4}, {-1, 5}}), 100), "nothing heard: the place");
    }
    {
        Say s;
        s.yes = 1, s.no = -2, s.cut = -0.5;
        const std::vector<Place> c{{0, 0.7, {0.4}, {}}, {8, 0.01, {8.1}, {}}, {16, 0.9, {}, {{1, 1}}}, {24, 0.12, {}, {{1, 1}}}};
        const auto t = predictions(s, c);
        CHECK(t.size() == 2 && near(t[0], 0.4) && near(t[1], 17), "one kept, one dropped, one added, one left empty: %zu", t.size());
    }
    if (failures) return std::printf("%d check(s) FAILED\n", failures), 1;
    std::printf("nudge_apply: all checks passed\n");
}
