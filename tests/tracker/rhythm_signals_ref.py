"""Python mirror of blinky-things/audio/RhythmSignals.h (docs/COUPLED_RHYTHM_PLAN_2026_12.md phase 3, L3 parity).

It replays the harness's --signals-trace (every call the tracker made into RhythmSignals, with its inputs) and must
reproduce the outputs logged after each call. Arithmetic is single precision (numpy float32) in the firmware's
order, so comparisons and sums match; logarithms may differ in the last bit (parity tolerance).

The algorithms are the phase 2 references (rhythm_ref.py, repetition.py) adapted for the chip: kick and high-band
event rings of the newest 96 each (frames mod 65536, dropped at 32768 frames old), a 48-entry supervisor window that
holds every decision of the last T_switch (S1 reads at most one per 6 frames), lockSupport as an 8 s exponential
average, section memory in Q8 counts with no forgetting, at most 88 bins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

F = np.float32
FPS = F(62.5)
PRE_MAX, PRE_AVG, MIN_GAP = 2, 6, 3
KICK_DELTA = F(0.02)
HIGH_DELTA = F(0.002745)   # RhythmSignals.h: the snare fit on getHighFlux (phase2_study.py, plan §9, 2026-12-03)
PRESENCE_DELTA, PRESENCE_AVG, PRESENCE_MIN_GAP = F(8.0), 12, 2
PRESENCE_FRAMES = EVIDENCE_FRAMES = 125
EVENT_RING, EVENT_KEEP = 96, 32768
IOI_WINDOW = F(8.0) * FPS
IOI_MIN, IOI_MAX, IOI_BIN = F(0.10) * FPS, F(1.28) * FPS, F(0.016) * FPS   # [100 ms, 1.28 s): the ACF votes' lags
IOI_BINS, IOI_MIN_COUNT = 74, 4
FAMILY_TOL = F(0.04)
SCORE_KEPT = True       # repPred scores the kick gate's kept hits (2026-12-08; False: every event, before)
HEARD_ONLY = True       # a cycle cut short learns its heard bins only (2026-12-08; False: its whole window, before)
T_SWITCH = F(4.5) * FPS
FULL_TOL = F(0.15) * FPS
S1_MIN_GAP = 6
SUP_WIN = 48
SHARE_NUM, LOSE_NUM, SHARE_DEN = 3, 1, 5
SUPPORT_TAU = F(8.0) * FPS
BIN_FRAMES, MAX_BINS = F(2.0), 88
COUNT_CEIL_Q8 = 200 * 256
FREEZE, FREEZE_MAX = F(2.0) * FPS, F(30.0) * FPS
NOVELTY_EMA, NOVELTY_MARGIN, NOVELTY_CYCLES = F(8.0) * FPS, F(0.3), 2
NAN = F("nan")
TRUST_RISE = F(0.00796808)
PEAK_X = [F(v) for v in (0.5191, 0.6859, 0.728, 0.7692, 0.8197, 0.8429, 0.8604, 0.8714,
                         0.8808, 0.8888, 0.8957, 0.905, 0.9175, 0.9249, 0.9284, 0.9728)]
PEAK_Y = [F(v) for v in (0.0, 0.0, 0.0, 0.0167, 0.0217, 0.0972, 0.2222, 0.4732,
                         0.5472, 0.5842, 0.5842, 0.5842, 0.6538, 0.8273, 0.8273, 0.8273)]
REP_X = [F(v) for v in (-1.2559, -0.3169, -0.0446, 0.0612, 0.1428, 0.1952, 0.2441, 0.3035,
                        0.3459, 0.4013, 0.4633, 0.5274, 0.6056, 0.7196, 0.8074, 0.9526)]
REP_Y = [F(v) for v in (0.0, 0.0667, 0.0727, 0.1356, 0.1356, 0.2574, 0.3269, 0.3805,
                        0.3805, 0.5, 0.6693, 0.6693, 0.6892, 0.9048, 0.9524, 1.0)]


def lut(xs, ys, x):
    if math.isnan(x):
        return NAN
    i = 0
    while i + 1 < len(xs) and xs[i + 1] <= x:
        i += 1
    return ys[i]


def within(x, y) -> bool:
    x, y = F(x), F(y)
    return bool(abs(F(x - y)) <= F(FAMILY_TOL * y))


def lroundf(x) -> int:
    """C's lroundf on a float32 value: half away from zero."""
    v = float(F(x))
    return int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))


def heard(start_frame, back, period, now, next_back, nb) -> tuple:
    """RhythmSignals::scoreCycle's end of a cycle and heardBins (plan 4.7, 2026-12-08): the next cycle began at now -
    next_back, span frames after this one's start (startFrame - back); the cycle collects to min(span, period) less
    half a bin (float32, as the chip), and its heard bins are those centred before the next start, b x period < span x
    nb, counted in integers (Q8 frames: ceil(span x nb / period), at most nb). Returns (end, nh)."""
    d = (int(now) - int(start_frame)) & 0xFFFFFFFF
    if d >= 2 ** 31:
        d -= 2 ** 32
    diff = F(F(back) - F(next_back))
    span = F(F(d) + diff)
    period = F(period)
    end = span if span < period else period
    e = d * 256 + lroundf(F(diff * F(256)))
    c = lroundf(F(period * F(256)))
    nh = 0 if e <= 0 or c <= 0 else min(nb, (e * nb + c - 1) // c)
    return end, nh


def same_family(a, b) -> bool:
    a, b = F(a), F(b)
    if not (a > 0 and b > 0):
        return False
    hi, lo = (a, b) if a > b else (b, a)
    return within(hi, lo) or within(hi, F(2) * lo) or within(hi, F(4) * lo)


def ratio_one(a, b) -> bool:
    a, b = F(a), F(b)
    hi, lo = (a, b) if a > b else (b, a)
    return within(hi, lo)


def lock_multiple(period, lock):
    """RhythmSignals::lockMultiple: period's multiple of the lock (1/4 .. 4), 0 with no lock or off its family."""
    period, lock = F(period), F(lock)
    if not (lock > 0 and period > 0):
        return F(0)
    hi, lo = (period, lock) if period > lock else (lock, period)
    for m in (F(1), F(2), F(4)):
        if within(hi, F(m * lo)):
            return m if period >= lock else F(F(1) / m)
    return F(0)


@dataclass
class Picker:
    size: int
    hist: list = field(default_factory=list)
    n: int = 0
    last: int = 0
    any: bool = False

    def __post_init__(self):
        self.hist = [F(0)] * self.size

    def step(self, x, delta, pre_max, pre_avg, min_gap, frame) -> bool:
        x = F(x)
        self.hist[self.n % self.size] = x
        self.n += 1
        n = self.n
        a, b = max(0, n - 1 - pre_max), max(0, n - 1 - pre_avg)
        mx = F(-1e30)
        for i in range(a, n):
            if self.hist[i % self.size] > mx:
                mx = self.hist[i % self.size]
        s = F(0)
        for i in range(b, n):
            s = F(s + self.hist[i % self.size])
        if x < mx:
            return False
        if x < F(s / F(n - b)) + delta:
            return False
        if self.any and frame - self.last < min_gap:
            return False
        self.last, self.any = frame, True
        return True


class Ring:
    """The newest EVENT_RING event frames (full frames here; the chip stores them mod 65536 and drops one once
    EVENT_KEEP frames old, which keeps every age it reads exact)."""

    def __init__(self, size=EVENT_RING):
        self.size, self.items = size, []

    def push(self, frame):
        self.items.append(frame)
        if len(self.items) > self.size:
            self.items.pop(0)

    def prune(self, now):
        while self.items and ((now - self.items[0]) & 0xFFFFFFFF) >= EVENT_KEEP:
            self.items.pop(0)


def ioi_period(rings, now: int):
    """rings: one ring, or two merged (one event per frame)."""
    items = sorted(set(e for r in rings for e in r.items))
    ev = [e for e in items if F((now - e) & 0xFFFFFFFF) < IOI_WINDOW]
    if len(ev) < IOI_MIN_COUNT + 1:
        return F(0)
    counts = [0] * IOI_BINS
    d, bins = [], []
    for i in range(1, len(ev)):
        di = F(ev[i] - ev[i - 1])
        if di < IOI_MIN or di >= IOI_MAX:
            continue
        b = int(F((di - IOI_MIN) / IOI_BIN))
        if b < 0 or b >= IOI_BINS:
            continue
        d.append(di)
        bins.append(b)
        counts[b] += 1
    if len(d) < IOI_MIN_COUNT:
        return F(0)
    top = 0
    for b in range(1, IOI_BINS):
        if counts[b] > counts[top]:
            top = b
    s, c = F(0), 0
    for di, b in zip(d, bins):
        if b == top:
            s = F(s + di)
            c += 1
    return F(s / F(c))


def agreement(P, votes) -> float:
    P = F(P)
    if not P > 0:
        return NAN
    n = a = 0
    for v in votes:
        if not v > 0:
            continue
        n += 1
        a += same_family(v, P)
    return F(F(a) / F(n)) if n else NAN


def fold_to(g, c):
    best, best_err = F(0), F(1e30)
    for f in (F(1.0), F(2.0), F(0.5), F(4.0), F(0.25)):
        v = F(F(g) * f)
        err = F(abs(F(v - F(c))))
        if within(v, c) and err < best_err:
            best, best_err = v, err
    return best


def top_family(gs):
    cent, reps, counts = [], [], []
    for g in gs:
        for f in range(len(cent)):
            v = fold_to(g, cent[f])
            if v > 0:
                cent[f] = F(F(F(cent[f] * F(counts[f])) + v) / F(counts[f] + 1))
                reps[f] = g
                counts[f] += 1
                break
        else:
            cent.append(F(g))
            reps.append(g)
            counts.append(1)
    if not cent:
        return 0, F(0), F(0)
    best = 0
    for f in range(1, len(cent)):
        if counts[f] > counts[best]:
            best = f
    return counts[best], reps[best], cent[best]


# --- 4b: the slot cache that seeds S3 (plan phase 4 step 4b, "Slot-cache seeding"; harness what-if only) -----------
# Off unless RhythmSignals.enable_slots() is called: every output above is unchanged with it off. The keys are
# AudioTracker::checkPatternSlots' (16-bin digests of the pattern at the cycle start, cosine similarity, its thresholds
# and LRU); what changes: no confidence boost, the save gate is Q, the slots clear on S1's switch, each slot carries
# S3's posterior at its last save, and a recall writes it into S3 at N0 cycles' strength.
SLOT_COUNT, SLOT_BINS = 4, 16
SLOT_SWITCH, SLOT_NEW, SLOT_RATE = F(0.70), F(0.40), F(0.15)   # AudioTracker.h's slotSwitch/New threshold, update rate
SLOT_CHECK_CYCLES = 4         # a check every 4 cycle calls (today: every 4 beats)
SLOT_Q_SAVE = F(0.462)        # save and reinforce only with Q at least this (Fire's 0.5 under trustToGate)
SLOT_N0 = 2                   # a seed's strength: N0 whole cycles of counts per bin
SEED_MODES = ("replace", "add")


def resample(src, n):
    """AudioTracker::resamplePattern (linear, wrapping), float32."""
    m = len(src)
    out = []
    for i in range(n):
        pos = F(F(i) / F(n) * F(m))
        i0 = int(pos) % m
        fr = F(pos - F(math.floor(pos)))
        out.append(F(F(src[i0]) * F(F(1) - fr) + F(src[(i0 + 1) % m]) * fr))
    return out


def cosine(a, b):
    """AudioTracker::cosineSimilarity, float32."""
    dot, na, nb = F(0), F(0), F(0)
    for x, y in zip(a, b):
        dot, na, nb = F(dot + F(x * y)), F(na + F(x * x)), F(nb + F(y * y))
    den = F(F(np.sqrt(na)) * F(np.sqrt(nb)))
    return F(dot / den) if den > F(1e-10) else F(0)


@dataclass
class Slot:
    key: list
    age: int = 0
    nb: int = 0               # S3's bins when its posterior was saved (0: none)
    post: list = field(default_factory=list)


class SlotSeed:
    """4b's slot cache beside S3 (the mirror's; slot_seed_ref.py is its independent reference). check() runs at every
    SLOT_CHECK_CYCLES-th cycle call, after S3 learned that cycle; it may write S3's counts (the seed)."""

    def __init__(self, mode: str):
        if mode not in SEED_MODES:
            raise ValueError(mode)
        self.mode = mode
        self.slots: list[Slot | None] = [None] * SLOT_COUNT
        self.active = -1
        self.sw = 0
        self.log: list[dict] = []

    def _allocate(self):
        for i, s in enumerate(self.slots):
            if s is None:
                return i
        return max(range(SLOT_COUNT), key=lambda i: (self.slots[i].age, -i))

    def check(self, rs: "RhythmSignals", frame: int):
        entry = {"frame": int(frame), "switches": rs.switches, "q": float(rs.trust), "weakened": rs.s3_weakened,
                 "s3": rs.s3_post() if rs.s3_active else None, "pattern": list(rs.last_pattern), "action": "none",
                 "best": -1, "sim": 0.0, "seeded": None, "mean_count": rs.s3_mean_count() if rs.s3_active else 0.0,
                 "counts": (rs.alpha[:rs.nb], rs.beta[:rs.nb]) if rs.s3_active else None, "after": None}
        if rs.switches != self.sw:            # reset on a lock change (S1's switch)
            self.slots, self.active, self.sw = [None] * SLOT_COUNT, -1, rs.switches
            entry["cleared"] = True
        rs.s3_weakened = False
        self.log.append(entry)
        if len(rs.last_pattern) < 2:
            return
        key = resample(rs.last_pattern, SLOT_BINS)
        best, sim = -1, F(0)
        for i, s in enumerate(self.slots):
            if s is None:
                continue
            c = cosine(key, s.key)
            if c > sim:
                best, sim = i, c
        entry["best"], entry["sim"] = best, float(sim)
        save = not math.isnan(rs.trust) and rs.trust >= SLOT_Q_SAVE
        post = entry["s3"]
        strong = post is not None and rs.s3_mean_count() >= SLOT_N0 * 256
        recall = best >= 0 and sim > SLOT_SWITCH and (best != self.active or entry["weakened"])
        seeded = False
        if recall and rs.s3_active and self.slots[best].nb:
            seeded = rs.s3_seed(self.slots[best].nb, self.slots[best].post, self.mode)
            entry["seeded"] = seeded
            if seeded:
                entry["after"] = (rs.alpha[:rs.nb], rs.beta[:rs.nb])
        if best >= 0 and best != self.active and sim > SLOT_SWITCH:
            self.active = best
            for i, s in enumerate(self.slots):
                if s is not None and i != best:
                    s.age += 1
            self.slots[best].age = 0
            entry["action"] = "recall"
        elif best == self.active and best >= 0 and sim > SLOT_NEW and save:
            s = self.slots[best]
            s.key = [F(F(k) * F(F(1) - SLOT_RATE) + F(c) * SLOT_RATE) for k, c in zip(s.key, key)]
            if strong and not seeded:
                if s.nb == len(post):
                    s.post = [F(F(a) * F(F(1) - SLOT_RATE) + F(b) * SLOT_RATE) for a, b in zip(s.post, post)]
                else:
                    s.nb, s.post = len(post), list(post)
            s.age = 0
            entry["action"] = "reinforce"
        elif sim < SLOT_NEW and save:
            i = self._allocate()
            self.slots[i] = Slot(key=list(key), nb=len(post) if strong else 0, post=list(post) if strong else [])
            for j, s in enumerate(self.slots):
                if s is not None and j != i:
                    s.age += 1
            self.active = i
            entry["action"] = "new"
        if seeded and entry["action"] == "none":
            entry["action"] = "recall"


class RhythmSignals:
    def __init__(self):
        self.presence, self.kick_pick, self.high_pick = Picker(16), Picker(8), Picker(8)
        self.last_presence, self.have_presence = 0, False
        self.kicks, self.highs = Ring(), Ring()
        self.last_kick, self.have_kick, self.last_frame, self.have_frame = 0, False, 0, False
        self.run_start = 0
        self.kick_total = 0
        self.high_total = 0
        self.win = []                       # (frame & 0xffff, g)
        self.L, self.pending, self.locked, self.switches = F(0), F(0), False, 0
        self.lock_frame = 0
        self.support, self.last_support_frame = NAN, 0
        self.agree, self.agree_lock = NAN, NAN
        self.alpha = [0] * MAX_BINS
        self.beta = [0] * MAX_BINS
        self.gate_c, self.gate_n = [0] * MAX_BINS, [0] * MAX_BINS   # the kick gate's slot counts (plan 4.25)
        self.rejected: set[int] = set()   # kick events the kick evidence rejected (reject(), from the trace)
        self.gate_on = True
        self.nb, self.cycle, self.s3_active = 0, F(0), False
        self.lock_sw, self.lock_mult = 0, F(0)   # RhythmSignals::followLock (the lock's identity: S1's switches)
        self.quiet, self.frozen, self.ema, self.below = F(0), F(0), NAN, 0
        self.rep_pred, self.rep_n = NAN, NAN
        self.recent, self.recent_reps, self.recent_max = [NAN, NAN], 0, F(0)
        self.have_prev, self.prev = False, (0, F(0), F(0), F(0), 0)
        self.peakiness = NAN
        self.trust_target, self.trust = NAN, NAN
        self.last_pattern: list = []
        self.slot_seed: SlotSeed | None = None   # 4b (enable_slots); None: off
        self.s3_weakened, self.cycle_calls = False, 0

    # --- calls ---
    def on_frame(self, frame, bass, high, sflux):
        if self.presence.step(sflux, PRESENCE_DELTA, PRE_MAX, PRESENCE_AVG, PRESENCE_MIN_GAP, frame):
            self.last_presence, self.have_presence = frame, True
        present = self.have_presence and frame - self.last_presence <= PRESENCE_FRAMES
        kick = self.kick_pick.step(bass, KICK_DELTA, PRE_MAX, PRE_AVG, MIN_GAP, frame) and present
        hi = self.high_pick.step(high, HIGH_DELTA, PRE_MAX, PRE_AVG, MIN_GAP, frame) and present
        if self.have_frame and ((frame - self.last_frame) & 0xFFFFFFFF) >= EVENT_KEEP:
            self.kicks.items, self.highs.items = [], []
        self.kicks.prune(frame)
        self.highs.prune(frame)
        self.last_frame, self.have_frame = frame, True
        if kick:
            self.kicks.push(frame)
            self.last_kick, self.have_kick = frame, True
            self.kick_total += 1
        if hi:
            self.highs.push(frame)
            self.high_total += 1
        if not math.isnan(self.trust_target):
            if math.isnan(self.trust) or self.trust_target <= self.trust:
                self.trust = self.trust_target
            else:
                self.trust = F(self.trust + TRUST_RISE * F(self.trust_target - self.trust))

    def reject(self, event_frame):
        """The kick evidence rejected this kick event (its decision, from the trace: KickEvidence is its own L3)."""
        self.rejected.add(int(event_frame))

    def on_decision(self, frame, g, lags, strs):
        evidence = self.have_kick and ((frame - self.last_kick) & 0xFFFFFFFF) <= EVIDENCE_FRAMES
        votes = [F(lags[s]) if (F(strs[s]) > F(0.05) and lags[s] > 0) else F(0) for s in range(3)]
        votes += [ioi_period([self.kicks], frame), ioi_period([self.kicks, self.highs], frame)]
        reopen = evidence and self.recent_reps == NOVELTY_CYCLES and self.recent_max < 0
        self._decide(frame, F(g), reopen, evidence)
        # agreement needs music, like S1's decisions (RhythmSignals.h, 2026-12-04)
        self.agree = agreement(F(g) if g > 0 else F(0), votes) if evidence else NAN
        self.agree_lock = agreement(self.L, votes) if evidence else NAN

    def on_cycle(self, frame, back, period):
        if self.pending > 0:
            self.L, self.pending = self.pending, F(0)
            self.switches += 1
        if self.have_prev:
            self._score_cycle(*self.prev, int(frame), F(back))
            if math.isnan(self.rep_pred):   # re-open reads the last two ended cycles, both scored
                self.recent_reps = 0
        self._update_trust_target()
        self.have_prev = True
        # S1's lock in force at the cycle's start (RhythmSignals::onCycle, 2026-12-05): none before the first lock or
        # for a cycle that started before the decision S1 first locked at
        start = F(F(int(frame)) - F(back))
        lock = self.L if (self.locked and F(self.lock_frame) <= start) else F(0)
        self.prev = (int(frame), F(back), F(period), lock, self.switches)   # the lock and its identity (prevSw_)
        self.cycle_calls += 1
        if self.slot_seed is not None and self.cycle_calls % SLOT_CHECK_CYCLES == 0:
            self.slot_seed.check(self, int(frame))

    def on_pattern(self, p):
        p = [F(x) for x in p]
        if not p:
            return
        self.last_pattern = p
        mx, mn, s = p[0], p[0], F(0)
        for x in p:
            mx, mn = max(mx, x), min(mn, x)
            s = F(s + x)
        self.peakiness = F(0) if (mx <= 0 or mn == mx) else F((mx - F(s / F(len(p)))) / mx)
        self._update_trust_target()

    def _update_trust_target(self):
        a, b = lut(PEAK_X, PEAK_Y, self.peakiness), lut(REP_X, REP_Y, self.rep_pred)
        if math.isnan(a):
            self.trust_target = b
        elif math.isnan(b):
            self.trust_target = a
        else:
            self.trust_target = a if a < b else b
        # Q falls at once here too, not only at the next frame (RhythmSignals::updateTrustTarget, 2026-12-08)
        if not math.isnan(self.trust) and not math.isnan(self.trust_target) and self.trust_target < self.trust:
            self.trust = self.trust_target

    # --- S1 ---
    def _decide(self, frame, g, reopen, evidence):
        span = T_SWITCH / F(2) if reopen else T_SWITCH
        if not g > 0 or not evidence:
            return
        if self.win and ((frame - self.win[-1][0]) & 0xFFFFFFFF) < S1_MIN_GAP:
            return
        if not self.win or not F((frame - self.win[-1][0]) & 0xFFFFFFFF) <= span:
            self.run_start = frame
        self.win.append((frame, g))
        if len(self.win) > SUP_WIN:
            self.win.pop(0)
        gs = [gv for fr, gv in self.win if F((frame - fr) & 0xFFFFFFFF) <= span]
        full = F((frame - self.run_start) & 0xFFFFFFFF) >= span - FULL_TOL
        if not self.locked:
            self.L = g
            top, rep, cent = top_family(gs)
            if full and top * SHARE_DEN >= SHARE_NUM * len(gs):
                self.L = g if fold_to(g, cent) > 0 else rep
                self.locked = True
                self.lock_frame = frame
                self.last_support_frame = frame
            return
        agree_l = same_family(g, self.L)
        dt = F(frame - self.last_support_frame)
        a = F(1) - F(np.exp(-dt / SUPPORT_TAU))
        x = F(1) if agree_l else F(0)
        self.support = x if math.isnan(self.support) else F(self.support + a * (x - self.support))
        self.last_support_frame = frame
        if agree_l:   # L tracks g's tempo at its own level: x1, or g moved by x2 / x4 onto L (2026-12-08)
            v = fold_to(g, self.L)
            if v > 0:
                self.L = v
        if full and not self.pending > 0:
            top, rep, cent = top_family(gs)
            mine = sum(1 for x in gs if fold_to(x, self.L) > 0)
            if (not fold_to(self.L, cent) > 0 and top * SHARE_DEN >= SHARE_NUM * len(gs)
                    and mine * SHARE_DEN < LOSE_NUM * len(gs)):
                self.pending = rep

    # --- S3 ---
    @staticmethod
    def _n_bins(period):
        nb = 4 * int(math.ceil(F(period / (F(4) * BIN_FRAMES))))
        return max(nb, 4)

    def _s3_reset(self):
        self.s3_weakened = True
        self.alpha, self.beta = [0] * MAX_BINS, [0] * MAX_BINS
        self.gate_c, self.gate_n = [0] * MAX_BINS, [0] * MAX_BINS
        self.ema, self.below = NAN, 0

    def _follow_lock(self, lock_at_start, sw_at_start):
        self.lock_sw = sw_at_start
        self.lock_mult = lock_multiple(self.cycle, F(lock_at_start) if lock_at_start > 0 else F(0))

    def _s3_remap(self, period, lock_at_start, sw_at_start):
        m = 0.0
        k_new = lock_multiple(period, lock_at_start)
        # the same lock: no S1 switch since S3's cycle was set against it (2026-12-08; its value drifts with no switch)
        if k_new > 0 and self.lock_mult > 0 and sw_at_start == self.lock_sw:
            r = float(F(k_new / self.lock_mult))   # a power of two, exact (S3 follows the lock, plan 4.7)
            if r in (1.0, 2.0, 4.0, 0.5, 0.25):
                m = r
        else:
            for k in (1.0, 2.0, 4.0, 0.5, 0.25):
                if within(period, F(F(k) * self.cycle)):
                    m = k
                    break
        if m == 1.0:
            self.cycle = F(period)
            return True
        if m == 0.0:
            return False
        if m > 1.0:
            k = int(m + 0.5)
            if self.nb * k > MAX_BINS:
                return False
            a, b = self.alpha[:self.nb], self.beta[:self.nb]
            c, n = self.gate_c[:self.nb], self.gate_n[:self.nb]
            for i in range(self.nb * k - 1, -1, -1):
                self.alpha[i] = a[i % self.nb] // k
                self.beta[i] = b[i % self.nb] // k
                self.gate_c[i] = c[i % self.nb] // k
                self.gate_n[i] = n[i % self.nb] // k
            self.nb *= k
        else:
            k = int(1.0 / m + 0.5)
            if self.nb % k:
                return False
            nn = self.nb // k
            for i in range(nn):
                a = sum(self.alpha[i + j * nn] for j in range(k))
                b = sum(self.beta[i + j * nn] for j in range(k))
                c = sum(self.gate_c[i + j * nn] for j in range(k))
                n = sum(self.gate_n[i + j * nn] for j in range(k))
                while a + b > COUNT_CEIL_Q8:
                    a, b, c, n = a // 2, b // 2, c // 2, n // 2
                self.alpha[i], self.beta[i] = a, b
                self.gate_c[i], self.gate_n[i] = c, n
            self.nb = nn
        self.cycle = F(period)
        return True

    # --- 4b's hooks into S3 (only SlotSeed calls them) ---
    def enable_slots(self, mode: str):
        self.slot_seed = SlotSeed(mode)

    def s3_post(self) -> list:
        """S3's posterior per bin (the 1x reads it): what a slot saves."""
        return [self._p(i) for i in range(self.nb)]

    def s3_mean_count(self) -> float:
        return sum(self.alpha[i] + self.beta[i] for i in range(self.nb)) / max(1, self.nb)

    def s3_seed(self, nb_saved: int, post: list, mode: str) -> bool:
        """Write a saved posterior into S3 at SLOT_N0 cycles' strength: "replace" sets every bin's counts to it, "add"
        adds them (halving at the ceiling as learning does). A saved bin count of a power-of-two multiple or fraction
        of today's is tiled or averaged (S3's remap rule); any other: no seed (False)."""
        nb = self.nb
        if nb_saved == nb:
            p = list(post)
        elif nb_saved < nb and nb % nb_saved == 0 and (nb // nb_saved) in (2, 4):
            p = [post[i % nb_saved] for i in range(nb)]
        elif nb_saved > nb and nb_saved % nb == 0 and (nb_saved // nb) in (2, 4):
            k = nb_saved // nb
            p = [F(sum(post[i + j * nb] for j in range(k)) / F(k)) for i in range(nb)]
        else:
            return False
        tot = SLOT_N0 * 256
        for i in range(nb):
            a = int(round(float(p[i]) * tot))
            if mode == "replace":
                self.alpha[i], self.beta[i] = a, tot - a
            else:
                self.alpha[i] += a
                self.beta[i] += tot - a
                while self.alpha[i] + self.beta[i] > COUNT_CEIL_Q8:
                    self.alpha[i] //= 2
                    self.beta[i] //= 2
        return True

    def _p(self, i):
        return F(F(F(self.alpha[i]) / F(256) + F(0.5)) / F(F(self.alpha[i] + self.beta[i]) / F(256) + F(1)))

    def _kick_rel(self, e, start_frame, back):
        d = (e - start_frame) & 0xFFFFFFFF          # (int32_t)(uint32 difference), then the fractional start
        if d >= 2 ** 31:
            d -= 2 ** 32
        return F(F(d) + back)

    def _silence(self, any_hit, period):
        if any_hit:
            self.quiet, self.frozen = F(0), F(0)
        else:
            self.quiet = F(self.quiet + period)
        if not self.quiet >= FREEZE:
            return False
        self.frozen = F(self.frozen + period)
        if self.frozen >= FREEZE_MAX:
            self._s3_reset()
        return True

    def _score_cycle(self, start_frame, back, period, lock_at_start, sw_at_start, now, next_back=None):
        self.rep_pred = self.rep_n = NAN   # a skipped cycle reports neither (RhythmSignals::scoreCycle, 2026-12-08)
        if lock_at_start > 0 and not same_family(period, lock_at_start):
            if self.s3_active:   # off the lock: the silence clock runs over the cycle's own bins (plan 4.7)
                half = F(F(period / F(self._n_bins(period))) * F(0.5))
                any_hit = any(not (r < -half or r >= period - half)
                              for r in (self._kick_rel(e, start_frame, back) for e in self.kicks.items))
                self._silence(any_hit, period)
            return
        if not self.s3_active:
            self.nb = self._n_bins(period)
            if self.nb > MAX_BINS:
                return
            self.cycle = period
            self._s3_reset()
            self.s3_active = True
            self._follow_lock(lock_at_start, sw_at_start)
        elif abs(F(period / self.cycle) - F(1)) > F(1e-3):
            if not self._s3_remap(period, lock_at_start, sw_at_start):
                self.nb = self._n_bins(period)
                if self.nb > MAX_BINS:
                    self.s3_active = False
                    return
                self.cycle = period
                self._s3_reset()
            self._follow_lock(lock_at_start, sw_at_start)
        nb = self.nb
        hits = [False] * nb
        conf = [False] * nb
        any_hit = False
        # a cycle cut short by the next start ends there; only its heard bins learn (plan 4.7, 2026-12-08)
        end, nh = (period, nb) if next_back is None else heard(start_frame, back, period, now, next_back, nb)
        if not HEARD_ONLY:
            end, nh = period, nb
        for e in self.kicks.items:
            rel = self._kick_rel(e, start_frame, back)
            half = F(F(period / F(nb)) * F(0.5))
            if rel < -half or rel >= F(end - half):
                continue
            v = float(F(rel / period * F(nb)))   # lroundf: half away from zero
            b = int(math.floor(v + 0.5)) if v >= 0 else -int(math.floor(-v + 0.5))
            b = min(max(b, 0), nb - 1)
            if b >= nh:
                continue
            hits[b] = True
            conf[b] = conf[b] or e not in self.rejected
            any_hit = True
        rn = F(0)
        for i in range(nb):
            rn = F(rn + F(F(self.alpha[i] + self.beta[i]) / F(256)))
        self.rep_n = F(rn / F(nb))
        if self._silence(any_hit, period):
            self.rep_pred = NAN
            return
        sum_a = sum(self.alpha[:nb])
        sum_all = sum(self.alpha[i] + self.beta[i] for i in range(nb))
        self.rep_pred = NAN
        # scored on the kept hits (2026-12-08): the snap and the gate on the counts before this cycle
        _, _, _, score_hits = self._snap_gate(hits, conf, nb, nh)
        if not SCORE_KEPT:
            score_hits = list(hits)
        if sum_all > 0 and any_hit:
            r = F(F(F(sum_a) / F(256) + F(0.5)) / F(F(sum_all) / F(256) + F(1)))
            ic, ic0 = F(0), F(0)
            for i in range(nh):   # the heard bins: the rest are neither hit nor miss
                ip, inn = (i + nb - 1) % nb, (i + 1) % nb
                covered = score_hits[i] or score_hits[ip] or score_hits[inn]
                if score_hits[i]:
                    q = max(self._p(i), self._p(ip), self._p(inn))
                    ic = F(ic - F(np.log2(q)))
                    ic0 = F(ic0 - F(np.log2(r)))
                elif not covered:
                    ic = F(ic - F(np.log2(F(1) - self._p(i))))
                    ic0 = F(ic0 - F(np.log2(F(1) - r)))
            if ic0 > 0:
                self.rep_pred = F(F(1) - F(ic / ic0))
                if math.isnan(self.ema):
                    self.ema = self.rep_pred
                else:
                    self.below = self.below + 1 if self.rep_pred < self.ema - NOVELTY_MARGIN else 0
                    self.ema = F(self.ema + F(F(1) - F(np.exp(-period / NOVELTY_EMA))) * F(self.rep_pred - self.ema))
                if self.below >= NOVELTY_CYCLES:
                    self.below = 0
                    self.s3_weakened = True
                    for i in range(nb):
                        self.alpha[i] //= 4
                        self.beta[i] //= 4
                        self.gate_c[i] //= 4
                        self.gate_n[i] //= 4
                if self.recent_reps < NOVELTY_CYCLES:
                    self.recent_reps += 1
                self.recent = [self.rep_pred, self.recent[0]]
                self.recent_max = max(self.recent[0], self.recent[1]) if self.recent_reps >= 2 else self.recent[0]
        learn, conf_l, keep, _ = self._snap_gate(hits, conf, nb, nh)   # on the counts as learned into (after a quarter)
        for i in range(nh):
            if learn[i] and keep[i]:
                self.alpha[i] += 256
            else:
                self.beta[i] += 256
            if learn[i]:
                self.gate_n[i] += 1
                self.gate_c[i] += 1 if conf_l[i] else 0
            if self.alpha[i] + self.beta[i] > COUNT_CEIL_Q8:
                self.alpha[i] //= 2
                self.beta[i] //= 2
                self.gate_c[i] //= 2
                self.gate_n[i] //= 2

    def _snap_gate(self, hits, conf, nb, nh=None):
        """S3's +-1-bin snap and the kick gate on the current counts: (learned mask, its confirmed flags, the gate's
        verdict per bin, the kept hits: each raw hit whose snapped bin the gate keeps). nh: the heard bins (None: all);
        a hit never snaps into a bin after them."""
        nh = nb if nh is None else nh
        learn = list(hits)
        conf_l = list(conf)
        dest = list(range(nb))
        for i in range(nb):
            if not hits[i]:
                continue
            best, pb = i, self._p(i)
            for j in ((i + nb - 1) % nb, (i + 1) % nb):
                if j < nh and not hits[j] and not learn[j] and self._p(j) > pb:
                    best, pb = j, self._p(j)
            if best != i:
                learn[i], learn[best] = False, True
                conf_l[i], conf_l[best] = False, conf[i]
                dest[i] = best
        # the kick gate (plan 4.25, redesigned 2026-12-07): a learned bin keeps its event as a hit where its slot
        # confirms at least half the reference rate, each bin's rate weighted by its confirmed events, from the counts
        # before this cycle (written from the plan, independently of the C++)
        cs, ns = self.gate_c[:nb], self.gate_n[:nb]
        C = sum(c * c for c in cs)
        N = sum(c * n for c, n in zip(cs, ns))
        keep = [not self.gate_on or 2 * (2 * c + 1) * (N + 1) >= (n + 1) * (2 * C + 1) for c, n in zip(cs, ns)]
        keep_hit = [hits[i] and keep[dest[i]] for i in range(nb)]
        return learn, conf_l, keep, keep_hit

    def outputs(self) -> tuple:
        return (self.L, int(self.locked), self.support, self.agree, self.agree_lock, self.rep_pred, self.rep_n,
                self.peakiness, self.switches, self.kick_total, self.trust, self.high_total)


def parse_trace(path):
    """[(kind, inputs, logged outputs)] from --signals-trace."""
    out = []
    for line in open(path):
        head, tail = line.rstrip("\n").split("|")
        parts = head.split(",")
        kind, ins = parts[0], [float(x) for x in parts[1:]]
        o = tail.split(",")
        outs = (float(o[0]), int(o[1]), float(o[2]), float(o[3]), float(o[4]), float(o[5]), float(o[6]), float(o[7]),
                int(o[8]), int(o[9]), float(o[10]), int(o[11]))
        out.append((kind, ins, outs))
    return out


def replay(trace, decisions=None, rs: RhythmSignals | None = None, after=None) -> list[tuple]:
    """The mirror's outputs after each traced call. decisions: the chip's kick-evidence decisions ((trace index, event
    frame, kick), rhythm_xref.kick_decisions), applied after the call they were made in (the kick gate); None: none.
    rs: the instance to drive (4b's what-if passes one with the slot cache on); after(kind, ins, rs): called after each
    call (slot_seed_whatif reads S3's counts after each cycle call there)."""
    rs, res = (rs if rs is not None else RhythmSignals()), []
    dec = {i: (f, k) for i, f, k in (decisions or [])}
    for idx, (kind, ins, _) in enumerate(trace):
        if kind == "F":
            rs.on_frame(int(ins[0]), ins[1], ins[2], ins[3])
            if idx in dec and not dec[idx][1]:
                rs.reject(dec[idx][0])
        elif kind == "D":
            rs.on_decision(int(ins[0]), ins[1], [int(x) for x in ins[2:5]], ins[5:8])
        elif kind == "C":
            rs.on_cycle(int(ins[0]), ins[1], ins[2])
        elif kind == "P":
            rs.on_pattern(ins)
        if after is not None:
            after(kind, ins, rs)
        res.append(rs.outputs())
    return res


def compare(trace, mirror, tol=1e-4) -> dict:
    """Per output field, the number of calls where the firmware and the mirror differ (nan == nan)."""
    names = ["lock_period", "locked", "lock_support", "agree", "agree_lock", "rep_pred", "rep_n", "peakiness",
             "switches", "kick_events", "trust", "high_events"]
    bad = {n: 0 for n in names}
    first = {}
    for k, ((kind, ins, fw), py) in enumerate(zip(trace, mirror)):
        for n, a, b in zip(names, fw, py):
            a, b = float(a), float(b)
            same = (math.isnan(a) and math.isnan(b)) or (not math.isnan(a) and not math.isnan(b) and
                                                         abs(a - b) <= tol * max(1.0, abs(a)))
            if not same:
                bad[n] += 1
                first.setdefault(n, (k, kind, a, b))
    return {"calls": len(trace), "mismatches": bad, "first": first}
