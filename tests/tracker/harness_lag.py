"""The tracker harness's detection lag against the owner's reviews: known, not searched per track
(docs/COUPLED_RHYTHM_PLAN_2026_12.md 4.0 and 10 item 7).

The harness feeds the audio straight in, so a detector's lag behind the human labels is its own delay plus where the
reviewers place a hit: a property of the rig, not of the track. The onset and drum literature removes such a constant
as a fixed, calibrated value, never fitted per file (madmom's `delay`; Boeck, Krebs & Schedl, ISMIR 2012; the
docstring of blinky_scoring.lag). Until 2026-12-04 the studies searched it per track instead (blinky_scoring's
SIMULATED search, whose tie-break prior is 0 ms). On a dense track the match count is flat: techno-minimal-01's search
was ambiguous (-10 ms, 245 matches, against 220 ms, 237), the tie went to -10 ms, and that track was scored 33 ms off
the other tracks' lag.

The known lags, each calibrated once from the per-track searches on the 15 complete reviews (staging eeb246c and
899d852; the harness's detectors haven't changed since):
- ONSET_S, the picked onsets (the rows' `onset` edges) against kicks + snares: 23.7 ms, the median of the searches on
  the 14 reviews other than techno-minimal-01 (drum_errors, tracker-study run 47318408887; 20.0-29.2 ms). Two other
  searches were ambiguous and resolved to the detector's lag; the median is 23.7 ms with or without them.
- KICK_EVENT_S, RhythmSignals' kick events against the kicks: 21.7 ms, the median of the 15 searches (ducking, run
  47391929368; 16.0-32.2 ms). The same events searched against kicks + snares gave -57.7 and -20.0 ms on
  techno-minimal-01 and techno-minimal-emotion (pattern_sequence, run 47424008341).

- CANDIDATE_S, picker onsets on the spectral-frame clock (the frame dump's `t`, RhythmSignals' frame / 62.5): the
  snare score's candidates and events, stage D's un-biased candidates. 16.7 ms, the median of the per-track searches of
  the nRF52840's snare events against the human snares on the 15 complete reviews (snare_memory, tracker-study run
  47782416278; 12.5-21.2 ms, none ambiguous). Stage D's own per-track re-centred lags of every un-biased candidate
  against kicks + snares agree (run 47572337841: median 15.5 ms at -50 dB, 13.0-19.0). ONSET_S is the same picker on
  the rows' clock, which runs about 7 ms later (the 60 fps rows' latency, plan 10 item 7): the snare studies placed
  frame-clock events at ONSET_S until 2026-12-07.

The search stays, as a cross-check only: every track's searched lag is reported beside the known one, and one more than
DISAGREE_S away (or none at all) is printed and flagged in the study's JSON. It never replaces the known lag. Each
run's summary gives the median of its unambiguous searches against the known lag, so a detector change that moves the
lag shows (STALE_S).

The same cross-check (`cross_check`) serves T3's offset since 2026-12-05: T3 is scored at the known lag with no
further offset, and confidence_study.offset_check reports its +-100 ms search beside it (kind "T3 offset").

Synthetic scenarios have exact truth and no reviewer, so their lag is the detector's alone and differs (about 11 ms
for the kick events on A1); `searched` finds it there, with the search's 0 ms prior, and refuses a missing one.
"""

from __future__ import annotations

import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

# The scorers live with the labels, in the corpus submodule (as run_tracker_eval puts them on the path).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "corpus"))
from blinky_scoring.drum_scoring import DRUM_TOL_SEC  # noqa: E402
from blinky_scoring.lag import FALLBACK, SIMULATED, estimate_lag  # noqa: E402

ONSET_S = 0.0237
KICK_EVENT_S = 0.0217
CANDIDATE_S = 0.0167
# A searched lag this far from the known one is a disagreement: two steps of the search's 10 ms grid, beyond the
# per-track spread of the calibration searches (-3.7..+5.5 ms for onsets, -5.7..+10.5 ms for kick events).
DISAGREE_S = 0.020
# The median of a run's unambiguous searches this far from the known lag: the known lag may be stale.
STALE_S = 0.005


@dataclass(frozen=True)
class LagCheck:
    """The lag a track is scored at (always the known one) and what the search said."""

    what: str
    lag_s: float                    # the known lag: what the study uses
    search_s: float | None          # the search's lag; None when the music gave none
    ambiguous: bool                 # the search couldn't tell its lag from runner_up_s
    runner_up_s: float | None
    disagrees: bool                 # no search lag, or one more than DISAGREE_S from lag_s

    def as_dict(self) -> dict:
        ms = lambda v: None if v is None else round(v * 1000.0, 1)  # noqa: E731
        return {"lag_ms": ms(self.lag_s), "lag_search_ms": ms(self.search_s), "lag_search_ambiguous": self.ambiguous,
                "lag_search_runner_up_ms": ms(self.runner_up_s), "lag_disagrees": self.disagrees}

    @classmethod
    def from_dict(cls, d: dict, what: str) -> LagCheck:
        """as_dict() read back (a study's per-track record), for summary()."""
        s = lambda k: None if d[k] is None else d[k] / 1000.0  # noqa: E731
        return cls(what=what, lag_s=d["lag_ms"] / 1000.0, search_s=s("lag_search_ms"),
                   ambiguous=d["lag_search_ambiguous"], runner_up_s=s("lag_search_runner_up_ms"),
                   disagrees=d["lag_disagrees"])


def _search(det_h, ref_s, duration: float):
    return estimate_lag([(float(t), 1.0) for t in det_h], sorted(float(r) for r in ref_s), duration,
                        search=SIMULATED, tol_s=DRUM_TOL_SEC)


def known(det_h, ref_s, duration: float, known_s: float, what: str) -> LagCheck:
    """The known lag `known_s` (s; harness clock = label clock + lag) for detections `det_h` (harness clock) against
    the reference hits `ref_s` (label clock) over `duration` s, with blinky_scoring's search (SIMULATED) as the
    cross-check. A disagreement is printed; the known lag is used either way."""
    est = _search(det_h, ref_s, duration)
    return cross_check(None if est.source == FALLBACK else est.lag_ms / 1000.0, known_s, what,
                       ambiguous=bool(est.ambiguous),
                       runner_up_s=None if est.runner_up_ms is None else est.runner_up_ms / 1000.0)


def cross_check(search_s: float | None, known_s: float, what: str, ambiguous: bool = False,
                runner_up_s: float | None = None, kind: str = "lag") -> LagCheck:
    """A search's answer `search_s` (s; None: it found none) set beside the known value `known_s` that is used either
    way: a LagCheck, printed when they disagree (no search answer, or one more than DISAGREE_S away). `kind` names the
    quantity in the message: "lag" (the detection lag, `known`) or "T3 offset" (confidence_study.offset_check, T3's
    offset at the known lag, whose +-100 ms search is a cross-check only since 2026-12-05)."""
    disagrees = search_s is None or abs(search_s - known_s) > DISAGREE_S
    chk = LagCheck(what=what, lag_s=known_s, search_s=search_s, ambiguous=ambiguous, runner_up_s=runner_up_s,
                   disagrees=disagrees)
    if disagrees:
        found = f"no {kind}" if search_s is None else f"{search_s * 1000:.1f} ms" + (
            f" (ambiguous with {runner_up_s * 1000:.0f} ms)" if ambiguous and runner_up_s is not None else "")
        print(f"  {kind} check, {what}: the search gives {found}, the known {kind} is {known_s * 1000:.1f} ms; "
              f"scored at the known {kind}", flush=True)
    return chk


def searched(det_h, ref_s, duration: float, what: str) -> float:
    """The lag (s) of detections on synthetic audio, where the truth is exact and there is no reviewer: blinky_scoring's
    SIMULATED search, whose tie-break prior (0 ms, the detector's own few frames) is that rig's. A periodic scenario
    can tie a beat or an 8th away (A1's hats); the prior resolves it. No lag at all raises. Never for the reviews
    (use `known`)."""
    est = _search(det_h, ref_s, duration)
    if est.source == FALLBACK:
        raise ValueError(f"{what}: no lag on synthetic audio ({est.note})")
    return est.lag_ms / 1000.0


def summary(checks: list[LagCheck], kind: str = "lag") -> list[str]:
    """Lines for a study's report: the known value, the median of the unambiguous searches, and the disagreements.
    `kind` as in cross_check."""
    if not checks:
        return []
    out = []
    name = kind[0].upper() + kind[1:]
    for k in sorted({c.lag_s for c in checks}):
        cs = [c for c in checks if c.lag_s == k]
        ok = [c.search_s for c in cs if c.search_s is not None and not c.ambiguous]
        med = statistics.median(ok) if ok else None
        line = (f"{name}: known {k * 1000:.1f} ms on {len(cs)} tracks; the search's median over the {len(ok)} unambiguous "
                f"tracks {'-' if med is None else f'{med * 1000:.1f} ms'}.")
        if med is None or abs(med - k) > STALE_S:
            line += f" STALE? The search's median is more than {STALE_S * 1000:.0f} ms from the known {kind}: recalibrate."
        out.append(line)
        bad = [c for c in cs if c.disagrees]
        if bad:
            out.append(f"{name} disagreements (scored at the known {kind}): " + "; ".join(
                f"{c.what} {'none' if c.search_s is None else f'{c.search_s * 1000:.1f} ms'}"
                f"{' (ambiguous)' if c.ambiguous else ''}" for c in bad) + ".")
    return out
