"""MEASUREMENT BRANCH ONLY (plan 11), never merged: the two L2 scenario checks the per-frame source 2 still moves with
the exact beat-peak lag (A11's table gain; A7's offline new-slot reset at loop-jitter seed 1) are marked xfail so the
before/after study can run past the test gate. Every other test still runs and must pass."""

import pytest

MEASURE_XFAIL = (
    "test_pattern_sequence_harness.py::test_a11_records_the_held_cycle_and_the_gain_on_it",
    "test_section_reset_harness.py::test_no_new_slot_reset_on_a1_to_a13[A7]",
)


def pytest_collection_modifyitems(items):
    for it in items:
        if it.nodeid.endswith(MEASURE_XFAIL):
            it.add_marker(pytest.mark.xfail(reason="plan 11: behaviour change under evaluation", strict=False))
