"""frame_phase_study's per-run firing (#178, #340): labels matched one-to-one to each run's detections."""

import numpy as np

import frame_phase_study as F


def test_one_onset_fires_for_one_label_only():
    """Labels 80 ms apart and one onset halfway between them (40 ms from each, inside +-50 ms): one label fires, not
    both (each label picking its nearest detection on its own counted it twice)."""
    fires, strs = F.fires_per_run([(np.array([10.04]), np.array([0.7]))], np.array([10.0, 10.08]))
    assert fires[:, 0].sum() == 1 and np.nansum(strs) == 0.7


def test_fires_per_run_is_a_maximum_matching_per_run():
    """Two runs: the second's detections can serve both labels only through the pairing a closest-first pass blocks
    (labels 10.000/10.060, detections 9.960/10.015)."""
    runs = [(np.array([10.0]), np.array([1.0])), (np.array([9.96, 10.015]), np.array([0.5, 0.6]))]
    fires, strs = F.fires_per_run(runs, np.array([10.0, 10.06]))
    assert fires[:, 0].tolist() == [True, False] and fires[:, 1].tolist() == [True, True]
    assert strs[:, 1].tolist() == [0.5, 0.6] and np.isnan(strs[1, 0])
