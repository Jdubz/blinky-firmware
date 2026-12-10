"""Reference for 4b's slot cache (docs/COUPLED_RHYTHM_PLAN_2026_12.md, phase 4 step 4b, "Slot-cache seeding"), written
from the plan in double precision, independently of the mirror (rhythm_signals_ref.SlotSeed) it checks.

The rules, at each check (every 4th cycle call, after S3 learned the cycle):
  0. S1 switched since the last check: every slot is cleared (reset on a lock change).
  1. The key is the pattern at the cycle start resampled to 16 bins (linear, wrapping); the best slot is the valid one
     with the highest cosine similarity (ties: the first).
  2. Recall: the best slot passes 0.70 and either isn't the active one or S3 was weakened (reset or quartered) since
     the last check. It seeds S3 when S3 is active and the slot holds a posterior: every bin's counts become (replace)
     or gain (add) N0 = 2 cycles at the slot's posterior (alpha = round(2 * 256 * p), beta = 512 - alpha), the saved
     bins tiled or averaged onto S3's when one is 2 or 4 times the other, no seed otherwise. No confidence changes.
  3. Then exactly one of: a different best slot over 0.70 becomes active (LRU ages); the active slot over 0.40 with
     Q >= 0.462 is reinforced (key and, if S3 holds at least N0 cycles per bin on average and no seed was written now,
     posterior, each an EMA at 0.15; a posterior of another bin count is replaced); a best under 0.40 with
     Q >= 0.462 opens a new slot (the first free, else the oldest), holding the posterior if S3 is that strong.
Inputs are the mirror's logged check inputs, so the two are compared decision for decision (test_slot_seed.py).
"""

from __future__ import annotations

import math

SWITCH, NEW, RATE = 0.70, 0.40, 0.15
Q_SAVE, N0, BINS, COUNT = 0.462, 2, 16, 4
CEIL = 200 * 256


def digest(p: list[float], n: int = BINS) -> list[float]:
    m = len(p)
    out = []
    for i in range(n):
        x = i / n * m
        j = int(math.floor(x)) % m
        f = x - math.floor(x)
        out.append(p[j] * (1 - f) + p[(j + 1) % m] * f)
    return out


def cos(a, b) -> float:
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den > 1e-10 else 0.0


def onto(post: list[float], nb: int) -> list[float] | None:
    """A saved posterior onto nb bins (tile or average by 2 or 4), None when they don't relate so."""
    m = len(post)
    if m == nb:
        return list(post)
    if m < nb and nb % m == 0 and nb // m in (2, 4):
        return [post[i % m] for i in range(nb)]
    if m > nb and m % nb == 0 and m // nb in (2, 4):
        k = m // nb
        return [sum(post[i + j * nb] for j in range(k)) / k for i in range(nb)]
    return None


def seed_counts(alpha, beta, post, mode: str):
    """S3's counts after a seed (Q8 integers)."""
    p = onto(post, len(alpha))
    if p is None:
        return None
    a2, b2 = [], []
    for a, b, x in zip(alpha, beta, p):
        s = int(round(float(x) * N0 * 256))
        if mode == "replace":
            a, b = s, N0 * 256 - s
        else:
            a, b = a + s, b + N0 * 256 - s
            while a + b > CEIL:
                a, b = a // 2, b // 2
        a2.append(a)
        b2.append(b)
    return a2, b2


class Cache:
    def __init__(self, mode: str):
        self.mode = mode
        self.slots: list[dict | None] = [None] * COUNT
        self.active, self.switches = -1, 0

    def step(self, pattern, q, switches, weakened, post, mean_count) -> dict:
        """One check. post: S3's posterior (None: S3 inactive); mean_count: S3's mean Q8 count per bin. Returns the
        action, the best slot and its similarity, and the posterior to seed with (None: no seed)."""
        out = {"action": "none", "best": -1, "seed_post": None}
        if switches != self.switches:
            self.slots, self.active, self.switches = [None] * COUNT, -1, switches
        if len(pattern) < 2:
            return out
        key = digest(pattern)
        sims = [(-1.0 if s is None else cos(key, s["key"])) for s in self.slots]
        best = max(range(COUNT), key=lambda i: (sims[i], -i)) if any(s is not None for s in self.slots) else -1
        if best >= 0 and sims[best] <= 0:
            best = -1
        sim = sims[best] if best >= 0 else 0.0
        out["best"], out["sim"] = best, sim
        saving = q == q and q >= Q_SAVE
        strong = post is not None and mean_count >= N0 * 256
        seeded = False
        if best >= 0 and sim > SWITCH and (best != self.active or weakened) and post is not None \
                and self.slots[best]["post"] and onto(self.slots[best]["post"], len(post)) is not None:
            out["seed_post"] = list(self.slots[best]["post"])
            seeded = True
        if best >= 0 and best != self.active and sim > SWITCH:
            for i, s in enumerate(self.slots):
                if s is not None and i != best:
                    s["age"] += 1
            self.slots[best]["age"] = 0
            self.active = best
            out["action"] = "recall"
        elif best >= 0 and best == self.active and sim > NEW and saving:
            s = self.slots[best]
            s["key"] = [k * (1 - RATE) + c * RATE for k, c in zip(s["key"], key)]
            if strong and not seeded:
                s["post"] = ([a * (1 - RATE) + b * RATE for a, b in zip(s["post"], post)]
                             if len(s["post"]) == len(post) else list(post))
            s["age"] = 0
            out["action"] = "reinforce"
        elif sim < NEW and saving:
            free = [i for i, s in enumerate(self.slots) if s is None]
            i = free[0] if free else max(range(COUNT), key=lambda j: (self.slots[j]["age"], -j))
            self.slots[i] = {"key": key, "age": 0, "post": list(post) if strong else []}
            for j, s in enumerate(self.slots):
                if s is not None and j != i:
                    s["age"] += 1
            self.active = i
            out["action"] = "new"
        elif seeded:
            out["action"] = "recall"
        return out
