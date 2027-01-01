// Known answers for nudge_rows.h, by construction: a cycle of 32 frames (4 places of 8), so a bar is 128 frames.
#include <cstdio>

#include "nudge_rows.h"

static int failed = 0;
#define CHECK(c, ...) do { if (!(c)) { failed++; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::puts(""); } } while (0)

static plc::Record cycle(long long n, long long start, double period, std::vector<long long> bins) {
    plc::Record r;
    r.cycle = n;
    r.frame = start;
    r.pQ = static_cast<long long>(period * plc::Q16);
    r.len = 32;
    r.backQ = -plc::SEAM * 65536LL;   // the bins are given from the cycle's start, the accent; the record's begin SEAM later
    for (long long b : bins) r.bins.push_back((b - plc::SEAM + 32) % 32);
    return r;
}
static std::vector<nudge::Lock> locks(const std::vector<plc::Record>& r, std::vector<float> est = {}) {
    std::vector<nudge::Lock> out(r.size());
    for (size_t i = 0; i < r.size(); i++) out[i].frame = r[i].frame, out[i].bar = 128, out[i].estimate = est;
    return out;
}
static double sec(double frame, double lag) { return frame / plc::FRAMES_PER_S - lag; }

int main() {
    const double lag = 0.0217;
    CHECK(nudge::placeWidth(32) == 8 && nudge::placeWidth(128) == 8 && nudge::placeWidth(12) == 12, "place widths");
    bool threw = false;
    try { nudge::placeWidth(5); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "a cycle under a place is refused");

    // Cycle at 1024. Heard one bar back at place 1 (frame 904 + 1), two bars back at place 2; a later-decided one at
    // place 3; the lock predicts bins 0 and 24 (places 0 and 3), and bin 31 wraps to place 0.
    const std::vector<nudge::Decided> c{{{784, 0.4f, 0.2f, 0}, 786}, {{905, 0.9f, 0.7f, 1.5f}, 907}, {{906, 0.3f, 0.1f, 0}, 908}, {{920, 0.8f, 0.5f, 0}, 1025}};
    // Drums: place 0 in both sources; place 1 in the mix only; place 2 in neither; place 3 in both, 3 frames early.
    const std::vector<double> mix{sec(1024, lag), sec(1032, lag), sec(1045, lag)}, stem{sec(1025, lag), sec(1046, lag)};
    // The corrected labels lack place 0's drum. The lock's estimate: 32 bins of 4 frames, 0.95 a
    // place and a half before the start (nobody's) and 0.9 half a place before it, across the wrap.
    std::vector<float> est(32, 0.1f);
    est[31] = 0.9f, est[8] = 0.6f, est[29] = 0.95f;
    const std::vector<plc::Record> one{cycle(1, 1024, 32, {0, 24, 31})};
    const auto rows = nudge::rows(one, locks(one, est), c, {sec(1033, lag), sec(1046, lag)}, mix, stem, lag, 1e9);
    CHECK(rows.size() == 4, "4 places, got %zu", rows.size());
    if (rows.size() != 4) return 1;
    CHECK(rows[1].back[0].p == 0.9f && rows[1].back[0].offset == 1 && rows[1].back[0].low == 0.7f && rows[1].back[0].strength == 1.5, "the strongest one bar back");
    CHECK(rows[2].back[1].p == 0.4f && rows[2].back[0].p == 0, "two bars back, and silence one bar back");
    CHECK(rows[3].back[0].p == 0, "a candidate decided after the report isn't read (%g)", rows[3].back[0].p);
    CHECK(rows[0].back[6].p == 0 && rows[0].back[7].p == -1, "8 bars back began before the recording: not known");
    CHECK(rows[0].predicted == 1 && rows[1].predicted == 0 && rows[2].predicted == 0 && rows[3].predicted == 1, "predictions");
    CHECK(rows[0].estimate == 0.9f && rows[1].estimate == 0.1f && rows[2].estimate == 0.1f, "estimates %g %g %g", rows[0].estimate, rows[1].estimate, rows[2].estimate);
    CHECK(rows[0].label == 0 && rows[1].label == 1 && rows[3].label == 1, "the corrected labels");
    CHECK(rows[0].answer == -1 && rows[1].answer == -1 && rows[2].answer == 0 && rows[3].answer == 1, "answers %d %d %d %d",
          rows[0].answer, rows[1].answer, rows[2].answer, rows[3].answer);

    // A label half a place minus a frame late still answers here: the lag's sign shows (2 x 1.36 frames).
    const std::vector<plc::Record> plain{cycle(1, 1024, 32, {})};
    const auto late = nudge::rows(plain, locks(plain), {}, {sec(1035.5, lag)}, {sec(1035.5, lag)}, {sec(1035.5, lag)}, lag, 1e9);
    CHECK(late[1].estimate == -1, "no estimate");
    CHECK(late[1].answer == 1 && late[2].answer == 0, "a late drum is its nearest place's");
    const auto early = nudge::rows(plain, locks(plain), {}, {sec(1028.5, lag)}, {sec(1028.5, lag)}, {sec(1028.5, lag)}, lag, 1e9);
    CHECK(early[1].answer == 1 && early[0].answer == 0, "an early drum is its nearest place's");

    // Same music, the cycle an octave up: the same places and history.
    const std::vector<plc::Record> up{cycle(1, 1024, 64, {})};
    const auto twice = nudge::rows(up, locks(up), c, mix, mix, stem, lag, 1e9);
    CHECK(twice.size() == 8 && twice[1].back[0].p == 0.9f && twice[1].answer == -1, "octave");

    const std::vector<plc::Record> three{cycle(1, 1024, 32, {}), cycle(2, 1056, 32, {}), cycle(3, 1088, 40, {})};
    const auto two = nudge::rows(three, locks(three), {}, {}, {}, {}, lag, 1090);
    CHECK(two.size() == 9 && !two[4].changed && two[8].changed && two[4].steady == 1 && two[8].steady == 0, "a changed period, and no rows past the end (%zu)", two.size());
    threw = false;
    try { nudge::rows({}, {}, {{{10, 0.5f, 0.5f, 0}, 9}}, {}, {}, {}, lag, 1e9); } catch (const std::exception&) { threw = true; }
    CHECK(threw, "a candidate decided before it was heard is refused");
    for (int bad = 0; bad < 2; bad++) {   // the lock's dump of another run: a cycle short, or another frame
        auto l = locks(three);
        if (bad) l[1].frame++;
        else l.pop_back();
        threw = false;
        try { nudge::rows(three, l, {}, {}, {}, {}, lag, 1e9); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "a dump that isn't this run's is refused (%d)", bad);
    }
    std::printf(failed ? "%d check(s) FAILED\n" : "nudge_rows: all checks passed\n", failed);
    return failed ? 1 : 0;
}
