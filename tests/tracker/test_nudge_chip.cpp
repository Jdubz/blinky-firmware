// nudge_chip.h against known answers; its must-fail mutants (NC_MUTANT 1-9) must fail here.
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
    rec.cycle = 7, rec.frame = 1026, rec.backQ = 2 << 16, rec.pQ = 32 << 16, rec.len = 32, rec.bins = {0, 8, 24, 31};
    CHECK(nchip::ownOf(rec, 4) == 11, "the lock's own answers, bin 31 on the first place");
    CHECK((nchip::predictions(rec, r) == std::vector<double>{0, 13.5, 24, 31}), "kept, dropped, added, and not done");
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
    // The cycle above from frame 1026 on: bins 0, 8, 24 and 31 at 1024 + bin. Place 1 is dropped at 1027 and place 2 added at
    // 1028, 2.5 frames early (bin 14, 13.5 rounded up). Without the reports, the lock's own.
    std::vector<nchip::Line> at;
    for (long long f = 1026; f < 1060; f++) at.push_back({f, 0, false});
    CHECK((nchip::came(nchip::announced({rec}, all, at)) == std::vector<double>{1038, 1048, 1055, 1056}), "announced with the say");
    CHECK((nchip::came(nchip::announced({rec}, {}, at)) == std::vector<double>{1032, 1048, 1055, 1056}), "the lock's own");
    // A correction that comes after its hit: the say drops place 0, already past, so only its repeat a period later goes.
    nchip::Report late = r;
    late.own = 11, late.say = 2;
    CHECK((nchip::came(nchip::announced({rec}, {{7, late}}, at)) == std::vector<double>{1032, 1048}), "place 0 gone from the next cycle");
    // The third place of a slow answer: a line at 1027 doesn't know it yet.
    const auto early = nchip::announced({rec}, all, {{1026, 0, false}, {1027, 0, false}, {1028, 0, false}});
    CHECK(early[0].at == 1032 && early[1].at == 1048 && early[2].at == 1038, "each place from its own frame");
    // Lines: 10 withdrawn for 12, which comes; said again at its own frame; then none.
    CHECK((nchip::came({{5, 10, true}, {6, 12, true}, {12, 12, true}, {13, 0, false}, {14, 0, false}}) == std::vector<double>{12}), "withdrawn, and once");
    CHECK(nchip::alike({1, 2, 3}, {1.1, 3, 9}) == 2.0 / 3 && nchip::alike({}, {}) == 1 && nchip::alike({1}, {}) == 0, "alike");
    if (failures) return std::printf("%d failed\n", failures), 1;
    std::printf("nudge_chip: all checks passed\n");
    return 0;
}
