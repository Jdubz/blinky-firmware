// nudge_chip.h against known answers; its must-fail mutants (NC_MUTANT 1-7) must fail here.
#include <cstdio>

#include "blinky_scoring/pattern_lock.h"   // SplitMix64
#include "nudge_chip.h"

static int failures = 0;
#define CHECK(c, what) do { if (!(c)) failures++, std::printf("FAIL %d: %s\n", __LINE__, what); } while (0)

int main() {
    using blinky_scoring::json::parse;
    // 4 places of 8 frames from frame 1024, reported at 1026; the fourth isn't done. The lock: bins 0, 8, 24 and 31 of 32.
    // Chances 0.9, 0.05, 0.8; offsets 0, 0, -2.5 frames. The say keeps place 0, drops 1, adds 2.
    const std::string text = "[7,1026,-131072,524288,20480,4,3,11,5,\"e6650ccccccc\",\"0000d8\",3100]";
    const auto v = parse("[null," + text + "," + text + "]");
    const auto all = nchip::reports(v.as_array(), "t");
    CHECK(all.size() == 1, "one report, sent twice");
    const nchip::Report& r = all.at(7);
    CHECK(r.startFrames == 1024 && r.width == 8 && r.evidence == 2.5 && r.stepUs == 3100, "the cycle");
    CHECK(std::fabs(r.chance[0] - 0.9) < 1e-4 && std::fabs(r.chance[2] - 0.8) < 1e-4 && r.offset[2] == -2.5, "chances and offsets");
    plc::Record rec;
    rec.cycle = 7, rec.frame = 1026, rec.backQ = -(1 << 16), rec.pQ = 32 << 16, rec.len = 32, rec.bins = {5, 21, 28, 29};   // from 3 frames after 1024
    CHECK(nchip::ownOf(rec, 4) == 11, "the lock's own answers, bin 31 on the first place");
    CHECK((nchip::predictions(rec, r) == std::vector<double>{10.5, 21, 28, 29}), "kept, dropped, added, and not done");
    nchip::Report first = r;   // place 0 added, the lock's own answer there gone: 3 frames before the seam is the cycle's end
    first.own = 0, first.say = 1;
    plc::Record none = rec;
    none.bins = {};
    CHECK((nchip::predictions(none, first) == std::vector<double>{29}), "an addition before the seam goes to the cycle's end");
    const hitnudge::Say rule{1, -1, 0, 16};
    CHECK(nchip::sayHolds(r, rule), "the say is the rule's");
    nchip::Report bad = r;
    bad.say = 7;
    CHECK(!nchip::sayHolds(bad, rule), "a say that isn't");
    for (const char* s : {"[[7,1026,0,1,1,4,3,11,5,\"e665\",\"0000d8\",1]]", "[[7,1026,0,1,1,4,1,11,5,\"e66x\",\"00\",1]]", "[[1,2,3]]",
                          "[[7,1,0,1,1,4,0,0,0,\"\",\"\",1],[7,1,0,1,1,4,0,0,0,\"\",\"\",2]]"}) {
        bool threw = false;
        try { nchip::reports(parse(s).as_array(), "t"); } catch (const std::exception&) { threw = true; }
        CHECK(threw, s);
    }
    // 6 places, 5 done; the lock on 0 and 2; the say drops 2, adds 1 and 4. Moved: 0 stays, 2 stays dropped, two among 1, 3, 4.
    nchip::Report m;
    m.places = 6, m.done = 5, m.own = 0b101, m.say = 0b10011;
    blinky_scoring::SplitMix64 rng(1);
    int seen[6] = {0};
    for (int i = 0; i < 300; i++) {
        const unsigned s = nchip::moved(m, rng).say;
        CHECK((s & 0b100101) == 1 && __builtin_popcount(s) == 3, "as many, on places the lock leaves empty");
        for (int j = 0; j < 6; j++) seen[j] += (s >> j) & 1u;
    }
    for (int j : {1, 3, 4}) CHECK(seen[j] > 160 && seen[j] < 240, "each place as often");
    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("nudge_chip: all checks passed\n");
    return 0;
}
