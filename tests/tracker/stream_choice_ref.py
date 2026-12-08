"""Candidate 1 of KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md (section 3.1): choose between two kick-event streams by
balanced agreement with P, scored prequentially on one target. Offline only (plan 4.25's what-if); nothing on the chip
reads it.

Written from the research doc's section 3.1. Two streams (0: all of the chip's kick events, 1: the confirmed ones)
each feed their own memory (S3) and each predicts every coming cycle. When a cycle ends, before
anything learns it, both predictions of that cycle are matched against THE SAME events, all of them, each carrying its
P flag (confirmed: the kick flag set, or not decided, the confirmed stream's rule; unconfirmed: rejected):

  TP_s, FP_s   the confirmed / unconfirmed events stream s predicted: maximum one-to-one matchings within +-1 bin, not
               circular (max_matching, the cycle choice's until its removal on 2026-12-08), one against the confirmed events and one
               against the unconfirmed ones
  NC, NU       the confirmed / unconfirmed events
               all four leaky in seconds, lambda = exp(-T / TAU_S), TAU_S = 16 s (the cycle choice's, removed 2026-12-08)
  J_s          TP_s / NC - FP_s / NU (TPR - FPR: Blum & Mitchell's balanced error, against the noisy labels); undefined
               while either class holds less than MIN_CLASS (one event's weight) in the window

The choice: the incumbent starts as stream 0 (today's evidence). The other stream becomes the incumbent after leading
by more than MARGIN (0.05) for DWELL_S (4.5 s) of cycles: the cycle choice's hysteresis, in the chip's form of the
test (J_other > J_incumbent + MARGIN; a tie or exactly the margin keeps the incumbent). While J is undefined the choice
holds and the lead restarts. A section restart (the stream-0 memory's reset or novelty: S3's sections) returns the
choice to stream 0 with the sums zeroed.

Why it is not the circular rule (each stream's F against its own events): both streams forecast one outcome sequence
(Dawid's prequential precondition), and predicting more events overall doesn't help: a stream is credited for the
confirmed events it predicted and charged for the unconfirmed ones (the density bias IBT had to correct is gone).
The known risk (research 3.1): P's errors repeating at one slot (a hat on a bass note) credit the confirmed stream.

The constants are the doc's and the cycle choice's (copied here when it was removed, 2026-12-08); none is read from
the reviews.
"""

from __future__ import annotations

import math

import numpy as np

TAU_S = 16.0             # s
MARGIN = 0.05
DWELL_S = 4.5            # s
MIN_CLASS = 1.0          # a class is defined while its leaky count holds at least one event's weight
N_STREAMS = 2


def max_matching(hits: np.ndarray, pred: np.ndarray) -> int:
    """Maximum one-to-one matching of hit bins and predicted bins at most one bin apart, not circular (Kuhn's
    augmenting paths)."""
    hs = [int(i) for i in np.flatnonzero(hits)]
    ps = [int(j) for j in np.flatnonzero(pred)]
    owner: dict[int, int] = {}

    def augment(h: int, seen: set) -> bool:
        for q in ps:
            if abs(q - h) <= 1 and q not in seen:
                seen.add(q)
                if q not in owner or augment(owner[q], seen):
                    owner[q] = h
                    return True
        return False

    return sum(augment(h, set()) for h in hs)


class StreamChoice:
    def __init__(self):
        self.restart()

    def restart(self) -> None:
        self.TP = [0.0] * N_STREAMS
        self.FP = [0.0] * N_STREAMS
        self.NC = 0.0
        self.NU = 0.0
        self.chosen = 0
        self.lead = 0.0
        self.cycles = 0

    def j(self, s: int) -> float:
        if self.NC < MIN_CLASS or self.NU < MIN_CLASS:
            return float("nan")
        return self.TP[s] / self.NC - self.FP[s] / self.NU

    def score(self, preds: list, conf: np.ndarray, unc: np.ndarray, T: float) -> list[tuple[int, int]]:
        """One ended cycle of T seconds: each stream's prediction of it (bool masks over its bins; None = no
        prediction, an empty one) against its confirmed and unconfirmed events (bool masks), then the decision.
        Returns per stream (confirmed matched, unconfirmed matched)."""
        conf = np.asarray(conf, bool)
        unc = np.asarray(unc, bool)
        lam = math.exp(-T / TAU_S)
        out = []
        for s, p in enumerate(preds):
            p = np.zeros(len(conf), bool) if p is None else np.asarray(p, bool)
            mc, mu = max_matching(conf, p), max_matching(unc, p)
            self.TP[s] = lam * self.TP[s] + mc
            self.FP[s] = lam * self.FP[s] + mu
            out.append((mc, mu))
        self.NC = lam * self.NC + int(conf.sum())
        self.NU = lam * self.NU + int(unc.sum())
        self.cycles += 1
        self.decide(T)
        return out

    def decide(self, T: float) -> None:
        self.chosen, self.lead = decide(self.chosen, self.lead, [self.j(s) for s in range(N_STREAMS)], T)


def decide(chosen: int, lead: float, j: list[float], T: float, margin: float = MARGIN,
           dwell: float = DWELL_S) -> tuple[int, float]:
    """The hysteresis on given J values: (chosen, lead) after a cycle of T seconds. Undefined J holds (lead 0)."""
    if any(math.isnan(x) for x in j):
        return chosen, 0.0
    other = 1 - chosen
    if j[other] > j[chosen] + margin:
        lead += T
        if lead >= dwell:
            return other, 0.0
        return chosen, lead
    return chosen, 0.0
