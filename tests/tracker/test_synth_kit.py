"""Known answers for the synthetic snare-role kit (synth.kit_track and its sounds; SNARE_DETECTION_RESEARCH_2026_12.md
stage B): its truth and levels, and the spectral properties the research names for each sound.
"""

import math

import numpy as np
import pytest

import synth


def test_kit_track_truth_and_levels():
    tr = synth.kit_track(seconds=8.0)
    assert set(tr.truth.others) == {"B", "C", "CS", "T", "N"}
    assert len(tr.truth.kicks) == 4 and len(tr.truth.others["CS"]) == 2 and len(tr.truth.others["B"]) == 4
    a, b = tr.render(-60.0).astype(float), tr.render(-40.0).astype(float)
    ratio = 20 * math.log10(np.sqrt(np.mean(b ** 2)) / np.sqrt(np.mean(a ** 2)))
    assert ratio == pytest.approx(20.0, abs=0.3)
    assert synth.kit_track(seconds=8.0).render().tobytes() == tr.render().tobytes()


def band_db(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / synth.SR)
    P = np.abs(np.fft.rfft(x)) ** 2
    return 10 * math.log10(P[(f >= lo) & (f < hi)].sum() + 1e-12)


def test_kit_sounds_have_the_properties_the_research_names():
    rng = np.random.default_rng(0)
    sn, tm, cl, bn = synth.snare_bp(rng), synth.tom(rng), synth.clap(rng), synth.bass_note(rng)
    hat = synth.hat(rng)
    assert band_db(sn, 1250, 5000) > band_db(sn, 5000, 8000) + 10       # snare noise sits below the hats' band
    assert band_db(sn, 150, 400) > band_db(sn, 400, 1000)               # and has a body
    assert band_db(hat, 5000, 8000) > band_db(hat, 1250, 5000)          # hats live above 5 kHz
    for tonal in (tm, bn):                                              # no noise in the snare band
        assert band_db(tonal, 1250, 5000) < band_db(tonal, 40, 1000) - 20
    assert band_db(cl, 800, 3000) > band_db(cl, 40, 400) + 20           # clap: band noise, no body
