/**
 * The pattern lock's shadow record (blinky-things/audio/PatternLockSignal.h, Shadow; docs/COUPLED_RHYTHM_PLAN_2026_12.md
 * Part C, "The shadow stream"), native C++ at -O1 and -Ofast. Known answers from each case's construction:
 *
 *   1. Every expert is its variant: on one input (gated kick events, some rejected by the kick evidence, stage D's events
 *      and scored candidates on other frames, a period that flaps for a stretch and a trust that crosses 0.5, so K_SNARE
 *      and K_SOFT differ and both gates read each), the shadow's SNARE, SOFT and MEM masks and lengths equal a run of
 *      K_SNARE, K_SOFT and K_MEM at every report, and K_GATE's and K_Q's choices are their bits: replaying K_GATE and
 *      K_Q from the shadow gives their own runs' bins. Whatever the variant running.
 *   2. No influence: each variant's outputs at every report (its bins and length, the lock and its history, the fold's,
 *      the last fold's epochs and multiple, K_MEM's memories and weights) are the same with the shadow on and off.
 *   3. The memories alone: F alone is K_MEM's prediction with no S3 view (F the only memory); S3 alone is the lock's
 *      reading of the view's p, by hand (its bin rule, the min-max, the peak rule); no view: S3 absent (length 0); C
 *      absent without 4b's recall.
 *   4. The events: each report's (from, to] is (the last report's frame - LATE, this one's - LATE], so the windows tile
 *      the run; inside, exactly the gated kick events (a rejected one left out) and stage D's events, by frame, each with
 *      the candidate at its frame's p (quantised as stored), none without one. The first report reaches EV_REACH back,
 *      as does one after a longer gap; past EVENTS events the rest are counted, the oldest kept.
 *   5. The text: a hand-built shadow's writeShadow text, character for character (a memory absent as 0,"", an event
 *      without a candidate as -1); the longest shadow fits SHADOW_CHARS; record() copies the store in its read.
 *   6. End to end through RhythmSignals: the store passed to onCycle under K_GATE holds the report's cycle, its S3 alone
 *      present once S3 is active, its MEM K_MEM's own run's, and the record the same as without it.
 *
 * Must-fail mutants: PatternLockSignal.h's PL_MUTANT 59-65 (the events to the report frame, the window from the last
 * report's frame, K_Q's choice read from K_GATE's, the variant's own prediction not computed last, S3 alone reading F's
 * p, the candidate a frame later, an event without one written 0). CI builds this file once per mutant and requires a
 * failure (pr-validation.yml, "Shadow record unit tests").
 *
 *   g++ -std=c++17 -O1 -I blinky-things tests/unit/test_pl_shadow.cpp -o build/test_pl_shadow
 */
#ifndef ARDUINO_ARCH_NRF52
#define ARDUINO_ARCH_NRF52 1   // hal/Platform.h: RhythmSignals owns the snare score; the host builds the nRF52840's
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "audio/PatternLockSignal.h"
#include "audio/RhythmSignals.h"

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

typedef PatternLockSignal PL;
typedef PL::Shadow SH;

struct PatternLockSignalTest {
    static void readMem(const float* p, int nb, int32_t pQ, float* a, uint8_t* m) { PL::readMem(p, nb, pQ, a, m); }
};

static bool bitAt(const uint8_t* m, int j) { return ((m[j >> 3] >> (j & 7)) & 1u) != 0; }
static std::vector<int> bins(const uint8_t* m, int n) {
    std::vector<int> v;
    for (int j = 0; j < n; j++)
        if (bitAt(m, j)) v.push_back(j);
    return v;
}
static std::string str(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

// ---- the scenario (1-4) ----
// Kick events at 3 frames into every 32 from 40 (every 5th rejected by the kick evidence 4 frames later), each a scored
// candidate (p 0.8); another candidate at 13 (p 0.3); stage D's events at 19, each a candidate (p 0.95), decided 2 frames
// late (a candidate and a stage D event are pushed at f - 2). Reports at the cumulative frames of the periods from 64:
// 32 frames, then a stretch alternating 32 and 48 (the switch rate past 10 a minute: K_GATE reads K_SOFT), then 31.5.
// The trust at report k: 0.8, falling to 0.3 for reports 6-11 and 30-35 (K_Q reads K_SOFT there).
struct Event {
    bool kick = false, rejected = false, snare = false, cand = false;
    float p = 0.0f;
};
static std::map<uint32_t, Event> scenarioEvents(uint32_t frames) {
    std::map<uint32_t, Event> ev;
    int kicks = 0;
    for (uint32_t f = 40; f < frames; f += 32) {
        Event& k = ev[f + 3];
        k.kick = true;
        k.rejected = ++kicks % 5 == 0;
        k.cand = true;
        k.p = 0.8f;
        Event& c = ev[f + 13];
        c.cand = true;
        c.p = 0.3f;
        Event& s = ev[f + 19];
        s.snare = s.cand = true;
        s.p = 0.95f;
    }
    return ev;
}
static std::vector<float> scenarioPeriods() {
    std::vector<float> p;
    for (int i = 0; i < 12; i++) p.push_back(32.0f);
    for (int i = 0; i < 16; i++) p.push_back(i % 2 ? 48.0f : 32.0f);
    for (int i = 0; i < 24; i++) p.push_back(31.5f);
    return p;
}
static float trustAt(size_t k) { return (k >= 6 && k < 12) || (k >= 30 && k < 36) ? 0.3f : 0.8f; }

// One report's outputs
struct Report {
    uint32_t frame = 0, cycle = 0;
    int len = 0, hits = 0, histN = 0, foldHits = 0, epochs = 0, mult = 0, mems = 0;
    bool locked = false, foldLocked = false, gateSoft = false, qSoft = false;
    std::vector<int> bins;
    float w[4] = {0, 0, 0, 0};
    SH shadow;
    bool haveShadow = false;
};
// S3's view at a report (nb 16 over the cycle in force; its counts a fixed pattern), or none
static uint16_t g_alpha[16], g_beta[16];
static void fillView() {
    for (int i = 0; i < 16; i++) {
        g_alpha[i] = (uint16_t)(i % 4 == 0 ? 6 * 256 : (i == 6 ? 3 * 256 : 128));
        g_beta[i] = (uint16_t)(i % 4 == 0 ? 256 : 4 * 256);
    }
}
static std::vector<Report> run(uint8_t variant, bool shadow, bool view, uint32_t* frameOut = nullptr) {
    PL pl;
    pl.setVariant(variant);
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    static SH store[2];
    std::memset(store, 0, sizeof store);
    const std::vector<float> periods = scenarioPeriods();
    float total = 0.0f;
    for (float p : periods) total += p;
    const uint32_t frames = 64 + (uint32_t)total + 8;
    const std::map<uint32_t, Event> ev = scenarioEvents(frames);
    std::vector<Report> out;
    double at = 64.0;
    size_t k = 0;
    fillView();
    float fold[16] = {1.0f, 0.1f, 0.2f, 0.1f, 0.9f, 0.1f, 0.2f, 0.1f, 1.0f, 0.1f, 0.2f, 0.1f, 0.9f, 0.1f, 0.2f, 0.1f};
    for (uint32_t f = 0; k < periods.size(); f++) {
        pl.onFrame(f);
        auto it = ev.find(f);
        if (it != ev.end() && it->second.kick) pl.onKick(f);
        if (f >= 4) {
            auto r = ev.find(f - 4);
            if (r != ev.end() && r->second.kick && r->second.rejected) pl.reject(f - 4);
        }
        if (f >= 2) {
            auto d = ev.find(f - 2);
            if (d != ev.end() && d->second.cand) pl.onCandidate(f - 2, d->second.p);
            if (d != ev.end() && d->second.snare) pl.onSnare(f - 2);
        }
        if (f == (uint32_t)std::lround(at)) {
            const PL::MemoryView mv = {g_alpha, g_beta, 16, periods[k]};
            const PL::TrustView tv = {true, trustAt(k), false, 0.0f, false, 0.0f};
            pl.onCycle(f, (float)((double)f - at), periods[k], a, b, fold, 16, view ? &mv : nullptr, &tv, nullptr,
                       shadow ? &store[0] : nullptr);
            Report r;
            r.frame = f;
            r.cycle = pl.cycles();
            r.len = pl.len();
            for (int j = 0; j < pl.len(); j++)
                if (pl.predicted(j)) r.bins.push_back(j);
            r.locked = pl.locked();
            r.hits = pl.hits();
            r.histN = pl.historyLength();
            r.foldLocked = pl.foldLocked();
            r.foldHits = pl.foldHits();
            r.epochs = pl.lastEpochs();
            r.mult = pl.lastMultiple();
            r.mems = pl.memories();
            for (int m = 0; m < 4; m++) r.w[m] = pl.memWeight(m);
            r.gateSoft = pl.gateSoft();
            r.qSoft = pl.qSoft();
            if (shadow) {
                PL::Record rec = {};
                CHECK(pl.record(rec, &store[0], &store[1]), "record() refused after a report");
                CHECK(std::memcmp(&store[0], &store[1], sizeof(SH)) == 0, "report %zu: record() didn't copy the store", k);
                CHECK(store[1].cycle == rec.cycle && store[1].frame == rec.frame && store[1].backQ == rec.backQ &&
                          store[1].pQ == rec.pQ,
                      "report %zu: the shadow's cycle isn't the record's", k);
                r.shadow = store[1];
                r.haveShadow = true;
            }
            out.push_back(r);
            at += periods[k++];
        }
        if (frameOut) *frameOut = f;
    }
    return out;
}

// --- 1, 2 ---
static void testExpertsAndNoInfluence() {
    const uint8_t variants[] = {PL::K, PL::K_FREEZE, PL::K_HOLD, PL::K_SNARE, PL::K_SOFT, PL::K_GATE, PL::K_MEM, PL::K_Q};
    std::vector<Report> own[PL::VARIANTS];
    for (uint8_t v : variants) own[v] = run(v, false, true);
    const size_t n = own[PL::K_GATE].size();
    int differ = 0, gateSoft = 0, qSoft = 0;
    for (size_t k = 0; k < n; k++) {
        differ += own[PL::K_SNARE][k].bins != own[PL::K_SOFT][k].bins ? 1 : 0;
        gateSoft += own[PL::K_GATE][k].gateSoft ? 1 : 0;
        qSoft += own[PL::K_GATE][k].qSoft ? 1 : 0;
    }
    CHECK(differ >= 10 && gateSoft >= 3 && gateSoft + 3 <= (int)n && qSoft >= 6 && qSoft + 3 <= (int)n,
          "the scenario: K_SNARE and K_SOFT differ on %d of %zu reports, K_GATE reads K_SOFT on %d, K_Q on %d", differ, n,
          gateSoft, qSoft);
    int gateDiffers = 0;
    for (size_t k = 0; k < n; k++) gateDiffers += own[PL::K_GATE][k].gateSoft != own[PL::K_GATE][k].qSoft ? 1 : 0;
    CHECK(gateDiffers >= 3, "the scenario: the two gates choose apart on %d reports", gateDiffers);
    for (uint8_t v : variants) {
        const std::vector<Report> sh = run(v, true, true);
        CHECK(sh.size() == n, "variant %d: %zu reports with the shadow, %zu without", v, sh.size(), n);
        int wrong = 0, moved = 0;
        for (size_t k = 0; k < sh.size() && k < n; k++) {
            const SH& s = sh[k].shadow;
            const int ex[3] = {PL::K_SNARE, PL::K_SOFT, PL::K_MEM};
            for (int e = 0; e < 3; e++) {
                const Report& o = own[ex[e]][k];
                if (s.len[e] != o.len || bins(s.mask[e], s.len[e]) != o.bins) {
                    if (wrong++ < 3)
                        std::printf("  variant %d report %zu expert %d: %d %s, its run %d %s\n", v, k, e, s.len[e],
                                    str(bins(s.mask[e], s.len[e])).c_str(), o.len, str(o.bins).c_str());
                }
            }
            // K_GATE and K_Q replayed from the shadow are their own runs
            const int g = (s.gate & SH::GATE_SOFT) ? SH::SOFT : SH::SNARE, q = (s.gate & SH::Q_SOFT) ? SH::SOFT : SH::SNARE;
            if (bins(s.mask[g], s.len[g]) != own[PL::K_GATE][k].bins || s.len[g] != own[PL::K_GATE][k].len ||
                bins(s.mask[q], s.len[q]) != own[PL::K_Q][k].bins || s.len[q] != own[PL::K_Q][k].len) {
                if (wrong++ < 3) std::printf("  variant %d report %zu: K_gate or K_q replayed apart\n", v, k);
            }
            if (s.memBias != PL::MEM_BIAS) wrong++;
            const Report& a = sh[k];
            const Report& b = own[v][k];
            bool same = a.frame == b.frame && a.cycle == b.cycle && a.len == b.len && a.bins == b.bins &&
                        a.locked == b.locked && a.hits == b.hits && a.histN == b.histN && a.foldLocked == b.foldLocked &&
                        a.foldHits == b.foldHits && a.epochs == b.epochs && a.mult == b.mult && a.mems == b.mems &&
                        a.gateSoft == b.gateSoft && a.qSoft == b.qSoft;
            for (int m = 0; m < 4; m++) same = same && a.w[m] == b.w[m];
            if (!same && moved++ < 3)
                std::printf("  variant %d report %zu: an output moved with the shadow on (len %d/%d mult %d/%d epochs "
                            "%d/%d mems %d/%d)\n", v, k, a.len, b.len, a.mult, b.mult, a.epochs, b.epochs, a.mems, b.mems);
        }
        CHECK(wrong == 0, "variant %d: %d expert(s) not their variant's", v, wrong);
        CHECK(moved == 0, "variant %d: %d report(s) with an output moved by the shadow", v, moved);
    }
}

// --- 3 ---
static void testMemoriesAlone() {
    // F alone: K_MEM's own prediction without S3's view (F its one memory)
    const std::vector<Report> mem = run(PL::K_MEM, false, false);
    const std::vector<Report> sh = run(PL::K_GATE, true, false);
    int wrong = 0, present = 0;
    for (size_t k = 0; k < sh.size() && k < mem.size(); k++) {
        const SH& s = sh[k].shadow;
        if (s.len[SH::S3] != 0 || s.len[SH::C] != 0) wrong++;
        if (mem[k].mems == PL::MEM_F) {
            present++;
            if (s.len[SH::F] != mem[k].len || bins(s.mask[SH::F], s.len[SH::F]) != mem[k].bins) wrong++;
        } else if (s.len[SH::F] != 0) {
            wrong++;
        }
    }
    CHECK(wrong == 0 && present >= 20, "F alone, no S3 view: %d wrong, F present on %d reports", wrong, present);
    // S3 alone: the reading of the view's p, by hand
    const std::vector<Report> withView = run(PL::K_GATE, true, true);
    const std::vector<float> periods = scenarioPeriods();
    wrong = 0;
    for (size_t k = 0; k < withView.size(); k++) {
        const SH& s = withView[k].shadow;
        const int nb = (int)periods[k];
        float p[PL::MAX_BINS], a[PL::MAX_BINS];
        for (int j = 0; j < nb; j++) {
            int i = (int)((2 * (int64_t)j * 16 + nb) / (2 * (int64_t)nb));
            if (i >= 16) i -= 16;
            p[j] = (g_alpha[i] / 256.0f + 0.5f) / ((g_alpha[i] + g_beta[i]) / 256.0f + 1.0f);
        }
        uint8_t m[PL::MASK_BYTES] = {0};
        PatternLockSignalTest::readMem(p, nb, s.pQ, a, m);
        if (s.len[SH::S3] != nb || bins(s.mask[SH::S3], nb) != bins(m, nb) || s.len[SH::C] != 0) {
            if (wrong++ < 3)
                std::printf("  report %zu: S3 alone %d %s, by hand %s\n", k, s.len[SH::S3],
                            str(bins(s.mask[SH::S3], s.len[SH::S3])).c_str(), str(bins(m, nb)).c_str());
        }
        if (k == 20)
            CHECK(bins(s.mask[SH::S3], nb) != bins(s.mask[SH::F], nb), "S3 alone and F alone don't differ at report 20");
    }
    CHECK(wrong == 0, "S3 alone: %d report(s) apart from the view's reading", wrong);
}

// --- 4 ---
static void testEvents() {
    const std::vector<Report> sh = run(PL::K_GATE, true, true);
    float total = 0.0f;
    for (float p : scenarioPeriods()) total += p;
    const std::map<uint32_t, Event> ev = scenarioEvents(64 + (uint32_t)total + 8);
    int wrong = 0, kicks = 0, snares = 0, rejected = 0, withVp = 0, without = 0;
    for (size_t k = 0; k < sh.size(); k++) {
        const SH& s = sh[k].shadow;
        const uint32_t to = sh[k].frame - (uint32_t)PL::LATE;
        const uint32_t from = k ? sh[k - 1].frame - (uint32_t)PL::LATE : to - (uint32_t)PL::EV_REACH;
        if (s.to != to || s.from != from || s.dropped != 0) {
            if (wrong++ < 3) std::printf("  report %zu: window (%u, %u], want (%u, %u]\n", k, s.from, s.to, from, to);
            continue;
        }
        std::vector<std::pair<uint32_t, int>> want;   // frame, kind | vp
        std::vector<uint8_t> wantP;
        // (from, to] as signed frames: the first report's from is before frame 0 (unsigned, it wraps)
        const int64_t lo = (int64_t)to - (int64_t)(int32_t)(to - from);
        for (auto it = ev.begin(); it != ev.end() && it->first <= to; ++it) {
            if ((int64_t)it->first <= lo) continue;
            const Event& e = it->second;
            const bool kick = e.kick && !e.rejected;
            if (e.kick && e.rejected) rejected++;
            if (!kick && !e.snare) continue;
            const int kind = (kick ? SH::EV_KICK : 0) | (e.snare ? SH::EV_SNARE : 0) | (e.cand ? SH::EV_VP : 0);
            want.push_back({it->first, kind});
            wantP.push_back(e.cand ? (uint8_t)(e.p * (float)PL::P_UNIT + 0.5f) : 0);
        }
        bool same = (int)want.size() == s.events;
        for (int i = 0; same && i < s.events; i++)
            same = sh[k].frame - s.evBack[i] == want[i].first && s.evKind[i] == want[i].second && s.evP[i] == wantP[i];
        if (!same && wrong++ < 3) {
            std::printf("  report %zu (frame %u): %d events, want %zu:", k, sh[k].frame, s.events, want.size());
            for (int i = 0; i < s.events; i++) std::printf(" %u/%d/%d", sh[k].frame - s.evBack[i], s.evKind[i], s.evP[i]);
            std::printf(" | want");
            for (size_t i = 0; i < want.size(); i++) std::printf(" %u/%d/%d", want[i].first, want[i].second, wantP[i]);
            std::printf("\n");
        }
        for (int i = 0; i < s.events; i++) {
            kicks += (s.evKind[i] & SH::EV_KICK) ? 1 : 0;
            snares += (s.evKind[i] & SH::EV_SNARE) ? 1 : 0;
            withVp += (s.evKind[i] & SH::EV_VP) ? 1 : 0;
        }
    }
    CHECK(wrong == 0 && kicks >= 30 && snares >= 30 && rejected >= 5, "the events: %d report(s) wrong (kicks %d, snares %d, "
          "rejected left out %d)", wrong, kicks, snares, rejected);
    (void)without;
    (void)withVp;

    // a kick with no candidate at its frame has no vp; a long gap reaches EV_REACH back; past EVENTS the rest counted
    PL pl;
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    SH s;
    std::memset(&s, 0, sizeof s);
    for (uint32_t f = 0; f <= 3000; f++) {
        pl.onFrame(f);
        if (f % 3 == 0 && f >= 1800) pl.onKick(f);   // dense: 1 every 3 frames
        if (f == 1000 && true) pl.onKick(f);          // one kick, no candidate
        if (f == 1100) {
            pl.onCycle(f, 0.0f, 32.0f, a, b, nullptr, 0, nullptr, nullptr, nullptr, &s);
            CHECK(s.from == s.to - (uint32_t)PL::EV_REACH && s.to == 1100u - PL::LATE && s.events == 1 &&
                      s.evBack[0] == 100 && s.evKind[0] == SH::EV_KICK && s.evP[0] == 0,
                  "the first report: (%u, %u], %d events, kind %d", s.from, s.to, s.events, s.events ? s.evKind[0] : -1);
        }
        if (f == 2900) {   // 1800 frames on: past EV_REACH
            pl.onCycle(f, 0.0f, 32.0f, a, b, nullptr, 0, nullptr, nullptr, nullptr, &s);
            const uint32_t to = 2900u - PL::LATE, from = to - (uint32_t)PL::EV_REACH;
            int all = 0;
            uint32_t oldest = 0;
            for (uint32_t g = from + 1; g <= to; g++)
                if (g % 3 == 0 && g >= 1800) {
                    if (!all) oldest = g;
                    all++;
                }
            CHECK(s.from == from && s.to == to && s.events == SH::EVENTS && s.dropped == all - SH::EVENTS &&
                      2900u - s.evBack[0] == oldest && 2900u - s.evBack[SH::EVENTS - 1] == oldest + 3 * (SH::EVENTS - 1),
                  "a long gap, dense: (%u, %u] want (%u, %u], %d events, %d dropped of %d", s.from, s.to, from, to,
                  s.events, s.dropped, all);
        }
    }
}

// --- 5 ---
static std::string text(const SH& s) {
    char buf[PL::SHADOW_CHARS];
    const int n = PL::formatShadow(s, buf);
    CHECK(n > 0 && n < PL::SHADOW_CHARS, "a shadow of %d characters (limit %d)", n, PL::SHADOW_CHARS - 1);
    return std::string(buf, n > 0 ? (size_t)n : 0);
}
static void testText() {
    SH s;
    std::memset(&s, 0, sizeof s);
    s.cycle = 12;
    s.frame = 4000;
    s.backQ = 65536 * 3 + 1;
    s.pQ = -5;   // integers as they are (a malformed period is the reader's to refuse)
    s.memBias = 7;
    s.gate = SH::GATE_SOFT;
    s.len[SH::SNARE] = 10;
    s.mask[SH::SNARE][0] = 0x21;   // bins 0, 5
    s.mask[SH::SNARE][1] = 0x02;   // bin 9
    s.len[SH::SOFT] = 1;           // no pattern
    s.len[SH::MEM] = 16;
    s.mask[SH::MEM][1] = 0x80;     // bin 15
    s.len[SH::F] = 16;
    s.len[SH::S3] = 0;             // absent
    s.len[SH::C] = 0;
    s.from = 3900;
    s.to = 3995;
    s.dropped = 2;
    s.events = 2;
    s.evBack[0] = 30;
    s.evKind[0] = SH::EV_KICK;     // no candidate at its frame
    s.evBack[1] = 6;
    s.evKind[1] = SH::EV_KICK | SH::EV_SNARE | SH::EV_VP;
    s.evP[1] = 242;
    const std::string want = "[12,4000,196609,-5,7,1,10,\"2102\",1,\"00\",16,\"0080\",16,\"0000\",0,\"\",0,\"\",3900,3995,"
                             "2,[30,1,-1,6,3,242]]";
    const std::string got = text(s);
    CHECK(got == want, "the text:\n    %s\n  want\n    %s", got.c_str(), want.c_str());
    // the longest: every length MAX_BINS, every event at its widest
    SH w;
    std::memset(&w, 0xff, sizeof w);
    w.backQ = w.pQ = INT32_MIN;
    w.memBias = 16;
    w.gate = 3;
    for (int e = 0; e < SH::EXPERTS; e++) w.len[e] = PL::MAX_BINS;
    w.events = SH::EVENTS;
    for (int i = 0; i < SH::EVENTS; i++) {
        w.evBack[i] = 9999;
        w.evKind[i] = SH::EV_KICK | SH::EV_SNARE | SH::EV_VP;
        w.evP[i] = 255;
    }
    const std::string longest = text(w);
    CHECK((int)longest.size() < PL::SHADOW_CHARS && (int)longest.size() > PL::SHADOW_CHARS - 40,
          "the longest shadow: %zu characters against SHADOW_CHARS %d", longest.size(), PL::SHADOW_CHARS);
}

// --- 6 ---
static void testEndToEnd() {
    static float a[PL::MAX_BINS], b[PL::MAX_BINS];
    // kicks every 32 frames from 10 (S3 learns them), 4-beat cycles of 128 frames
    RhythmSignals plain, shadowed, mem;
    mem.setPatternLockVariant(PL::K_MEM);
    SH store[2];
    std::memset(store, 0, sizeof store);
    int reports = 0, s3 = 0, wrong = 0;
    for (uint32_t f = 0; f <= 10 + 128 * 24; f++) {
        const bool kick = f >= 10 && (f - 10) % 32 == 0;
        for (RhythmSignals* r : {&plain, &shadowed, &mem}) r->onFrame(f, kick ? 1.0f : 0.0f, 0.0f, kick ? 20.0f : 0.0f);
        if (f >= 10 && (f - 10) % 128 == 0) {
            plain.onCycle(f, 0.0f, 128.0f, a, b);
            shadowed.onCycle(f, 0.0f, 128.0f, a, b, nullptr, 0, &store[0]);
            mem.onCycle(f, 0.0f, 128.0f, a, b);
            const PL& p = plain.patternLock();
            const PL& s = shadowed.patternLock();
            const PL& m = mem.patternLock();
            PL::Record rp = {}, rs = {};
            bool same = p.record(rp) && s.record(rs) && std::memcmp(&rp, &rs, sizeof rp) == 0 && p.hits() == s.hits();
            const SH& sh = store[0];
            same = same && sh.cycle == rs.cycle && sh.frame == f && sh.len[SH::MEM] == m.len();
            for (int j = 0; same && j < m.len(); j++) same = bitAt(sh.mask[SH::MEM], j) == m.predicted(j);
            if (!same && wrong++ < 3) std::printf("  report at %u: the shadow moved the record or MEM isn't K_MEM's\n", f);
            if (shadowed.s3Active() != (sh.len[SH::S3] > 0) && wrong++ < 3)
                std::printf("  report at %u: S3 active %d, S3 alone length %d\n", f, (int)shadowed.s3Active(),
                            sh.len[SH::S3]);
            s3 += sh.len[SH::S3] > 0 ? 1 : 0;
            reports++;
        }
    }
    CHECK(wrong == 0 && s3 >= 10, "through RhythmSignals: %d of %d reports wrong, S3 alone present on %d", wrong, reports,
          s3);
}

int main() {
    std::printf("sizeof(PatternLockSignal) = %zu, sizeof(RhythmSignals) = %zu, sizeof(Shadow) = %zu, SHADOW_CHARS %d\n",
                sizeof(PL), sizeof(RhythmSignals), sizeof(SH), PL::SHADOW_CHARS);
    testExpertsAndNoInfluence();
    testMemoriesAlone();
    testEvents();
    testText();
    testEndToEnd();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("shadow record: all passed (PL_MUTANT %d)\n", PL_MUTANT);
    return 0;
}
