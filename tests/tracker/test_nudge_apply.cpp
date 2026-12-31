// Known answers for nudge_apply.h. Build: g++ -std=c++17 -O1 tests/tracker/test_nudge_apply.cpp; each NA_MUTANT 1-5 must fail.
#include "nudge_apply.h"

#include <cmath>
#include <cstdio>

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
    using namespace nudge;
    {   // 10 predicted places, 6 of them drums; 90 empty, 9 drums. A model that knows half of the empty places' drums.
        std::vector<Seen> v;
        for (int i = 0; i < 10; i++) v.push_back({true, i < 6, 0.6, 3});
        for (int i = 0; i < 90; i++) v.push_back({false, i < 9, i < 5 ? 0.9 : 0.1, 3});
        const Say s = fit(v);
        CHECK(near(s.yes, std::log(1.5)) && near(s.no, std::log(1.0 / 9)), "the priors: %g %g", s.yes, s.no);
        CHECK(near(s.cut, s.yes), "the known ones and the predicted: F 22/26, and no others: %g", s.cut);
        CHECK(near(s.at(false, 0.7, 50), hitnudge::logit(0.7)), "no half: the model's own chance");
    }
    {   // the weight: all with no evidence, half at the half, a quarter at three times it
        Say s;
        s.yes = 1, s.no = -2, s.cut = 0, s.half = 4;
        CHECK(near(s.at(false, 0.5, 0), 0) && near(s.at(false, 0.5, 4), -1) && near(s.at(false, 0.5, 12), -1.5), "an empty place: %g", s.at(false, 0.5, 4));
        CHECK(near(s.at(true, 0.5, 4), 0.5), "a predicted place, the other way: %g", s.at(true, 0.5, 4));
        CHECK(s.predicts(false, 0.8, 0) && !s.predicts(false, 0.8, 4), "the same chance adds a drum to an unsure lock, not to a sure one");
        CHECK(!s.predicts(true, 0.3, 0) && s.predicts(true, 0.3, 4), "and drops one from an unsure lock only");
        CHECK(s.predicts(false, 0.99, 4) && !s.predicts(true, 0.01, 4), "a sure model still moves it");
        bool threw = false;
        try { s.at(true, 0.5, -1); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw, "no evidence below 0");
    }
    {   // a surer lock's answer changes for fewer chances, never for one an unsure lock's stood against
        Say s;
        s.yes = 0.6, s.no = -1.9, s.cut = -0.6, s.half = 4;
        int before[2] = {1000, 1000};
        for (double e : {0.0, 1.0, 2.0, 4.6}) {
            int changed[2] = {0, 0};
            for (int i = 1; i < 1000; i++) changed[0] += s.predicts(false, i / 1000.0, e), changed[1] += !s.predicts(true, i / 1000.0, e);
            CHECK(changed[0] < before[0] && changed[1] < before[1] && changed[0] && changed[1], "at evidence %g: %d added, %d dropped", e, changed[0], changed[1]);
            before[0] = changed[0], before[1] = changed[1];
        }
    }
    {   // the largest F isn't the largest share right: 4 sure drums, then 6 drums among 10
        std::vector<Seen> v;
        for (int i = 0; i < 4; i++) v.push_back({true, true, 0.95, 0});
        for (int i = 0; i < 10; i++) v.push_back({true, i < 6, 0.6, 0});
        for (int i = 0; i < 80; i++) v.push_back({false, i < 1, 0.0125, 0});
        const Say s = fit(v);
        CHECK(s.predicts(true, 0.6, 0) && !s.predicts(false, 0.0125, 0), "both groups predicted: cut %g", s.cut);
    }
    {   // a model that would have the lock's own predictions dropped when it isn't sure
        std::vector<Seen> v;
        for (int i = 0; i < 100; i++) v.push_back({true, i < 1, 0.01, 0});
        for (int i = 0; i < 100; i++) v.push_back({false, i < 50, 0.5, 0});
        bool threw = false;
        try { fit(v); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw, "a cut outside the priors is refused");
    }
    {
        CHECK(near(timeOf(100, {{0.8f, 2}, {0.2f, -3}, {-1, 5}, {0, 4}}), 101), "where the hits were heard: %g", timeOf(100, {{0.8f, 2}, {0.2f, -3}, {-1, 5}, {0, 4}}));
        CHECK(near(timeOf(100, {{0, 4}, {-1, 5}}), 100), "nothing heard: the place");
    }
    {
        Say s;
        s.yes = 1, s.no = -2, s.cut = -0.5, s.half = 4;
        const std::vector<Place> c{{0, 0.7, 0, {0.4}, {}}, {8, 0.01, 0, {8.1}, {}}, {16, 0.9, 0, {}, {{1, 1}}}, {24, 0.12, 0, {}, {{1, 1}}}};
        const auto t = predictions(s, c);
        CHECK(t.size() == 2 && near(t[0], 0.4) && near(t[1], 17), "one kept, one dropped, one added, one left empty: %zu", t.size());
    }
    if (failures) return std::printf("%d check(s) FAILED\n", failures), 1;
    std::printf("nudge_apply: all checks passed\n");
}
