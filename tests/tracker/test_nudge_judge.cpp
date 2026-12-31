// Known answers for nudge_judge.h, by hand.
#include <cstdio>

#include "nudge_judge.h"

static int failed = 0;
#define CHECK(c, ...) do { if (!(c)) { failed++; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::puts(""); } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }
static judge::Place place(int answer, int label, int predicted, double score) {
    judge::Place p;
    p.answer = answer, p.label = label, p.predicted = predicted, p.score = score;
    return p;
}
static void add(judge::Song& s, int n, const judge::Place& p) { s.insert(s.end(), static_cast<size_t>(n), p); }

int main() {
    const auto score = [](const judge::Place& p) { return p.score; };
    // 20 drums at 2, 10 at 1; 20 empties at 1, 20 at 0; 50 disagreements at 5, which don't count.
    // Pairs won: 20 x 40 + 10 x 20 whole, 10 x 20 tied = 1100 of 1200.
    judge::Song s;
    add(s, 20, place(1, 1, 0, 2)), add(s, 10, place(1, 1, 0, 1)), add(s, 20, place(0, 0, 0, 1)), add(s, 20, place(0, 0, 0, 0));
    add(s, 50, place(-1, 1, 0, 5));
    CHECK(near(judge::auc(s, score), 1100.0 / 1200), "auc %g", judge::auc(s, score));
    judge::Song few;
    add(few, 19, place(1, 1, 0, 2)), add(few, 40, place(0, 0, 0, 1));
    CHECK(judge::auc(few, score) == -1, "too few drums");

    // The lock: 10 predictions, 8 right. The model: at 3, 10 of 10; at 2, 18 of 20; at 1, 26 of 32 (0.8125); at 0, 27 of 40.
    judge::Song v;
    add(v, 8, place(1, 1, 1, 3)), add(v, 2, place(1, 1, 0, 3)), add(v, 8, place(1, 1, 0, 2)), add(v, 2, place(0, 0, 1, 2));
    add(v, 8, place(1, 1, 0, 1)), add(v, 4, place(0, 0, 0, 1)), add(v, 1, place(1, 1, 0, 0)), add(v, 7, place(0, 0, 0, 0));
    const double t = judge::threshold({v});
    CHECK(t == 1, "threshold %g", t);
    const auto c = judge::count(v, [&](const judge::Place& p) { return p.score >= t; });
    CHECK(c.predicted == 32 && c.right == 26 && c.drums == 27 && near(c.share(), 0.8125) && near(c.ahead(), 26.0 / 27), "counts");
    // A disagreement is still a place here, on its corrected label.
    CHECK(judge::count(s, [](const judge::Place& p) { return p.score >= 5; }).right == 50, "every place counts");

    // Three of them only a repeating hi-hat's: gone, the rest in order.
    judge::Song h = v;
    h[0].hat = h[9].hat = h.back().hat = true;
    const auto left = judge::counted(h);
    CHECK(left.size() == v.size() - 3 && left[0].score == 3 && judge::count(left, [](const judge::Place& p) { return p.predicted != 0; }).predicted == 9, "hi-hats out");

    // One artist with 98 songs at 1 and one with 2 at 0: resampling the artists, an interval from 0 to 1; as if every song
    // were its own artist it would be narrow.
    std::vector<std::pair<std::string, double>> x(98, {"a", 1.0});
    x.insert(x.end(), 2, {"b", 0.0});
    const auto i = judge::byArtist(x);
    CHECK(near(i.mean, 0.98) && i.lo == 0 && i.hi == 1 && i.songs == 100 && i.artists == 2, "interval %g [%g, %g]", i.mean, i.lo, i.hi);

    const judge::Interval clear{0.06, 0.02, 0.1, 100, 50}, small{0.04, 0.02, 0.06, 100, 50}, wide{0.06, -0.01, 0.13, 100, 50};
    CHECK(judge::verdict(0.90, clear, -0.01).go(), "all three met");
    CHECK(!judge::verdict(0.899, clear, 0).go() && !judge::verdict(0.95, small, 0).go(), "a low AUC, a small gain");
    CHECK(!judge::verdict(0.95, wide, 0).go(), "an interval over 0");
    CHECK(!judge::verdict(0.95, clear, -0.011).go(), "more wrong predictions");
    std::printf(failed ? "%d check(s) FAILED\n" : "nudge_judge: all checks passed\n", failed);
    return failed ? 1 : 0;
}
