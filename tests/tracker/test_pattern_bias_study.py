"""pattern_bias_study's repeat check (#340): each direction's repeat mask with its own fired counterpart."""

import numpy as np

import pattern_bias_study as P
from consistency import Repetition


def rep_where(lo: float, hi: float, lag_s: float = 2.0, n_s: float = 40.0) -> Repetition:
    """A repetition whose mask is true only for audio times in [lo, hi)."""
    frame_s = 0.016
    t = np.arange(int(n_s / frame_s)) * frame_s
    return Repetition(lag_s=lag_s, frame_s=frame_s, mask=(t >= lo) & (t < hi))


def test_a_forward_mask_with_a_backward_counterpart_is_no_repeat():
    """The audio at 10 s repeats at 12 s (mask true at 10 s only), but "on" fired only at 8 s: not a broken repeat
    (the old check OR'd the masks and the counterparts separately and counted it)."""
    assert not P.breaks_repeat(10.0, 0.0, rep_where(9.9, 10.1), np.array([8.0]))
    assert P.breaks_repeat(10.0, 0.0, rep_where(9.9, 10.1), np.array([12.0]))
    assert P.breaks_repeat(10.0, 0.0, rep_where(7.9, 8.1), np.array([8.0]))


def test_the_mask_is_read_on_the_audio_clock():
    """A hit at 10.2 s on the harness clock with a 0.2 s lag is audio at 10.0 s: the mask there counts."""
    r = rep_where(9.95, 10.05)
    assert P.breaks_repeat(10.2, 0.2, r, np.array([12.2]))
    assert not P.breaks_repeat(10.2, 0.0, r, np.array([12.2]))


def test_nearest_within():
    xs = np.array([1.0, 1.04, 2.0])
    assert P.nearest_within(xs, 1.03, 0.05) == 1
    assert P.nearest_within(xs, 1.5, 0.05) == -1
