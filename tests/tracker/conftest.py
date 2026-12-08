"""MEASUREMENT BRANCH ONLY (plan 11, bug A), never merged: the five L2 scenario checks the per-frame source 2 changes
are marked xfail so the before/after study can run past the test gate. Each is a behaviour change under evaluation,
reported with the study's numbers; every scorer and study test still runs and must pass."""

import pytest

MEASURE_XFAIL = (
    "test_pattern_sequence_harness.py::test_a11_records_the_held_cycle_and_the_gain_on_it",
    "test_phase2_harness.py::test_supervisor_holds_steady_material[A4]",
    "test_rhythm_signals_l2.py::test_lock_holds_its_multiple[A4]",
    "test_rhythm_signals_l2.py::test_repetition_drops_at_a_section_change_and_recovers",
    "test_section_reset_harness.py::test_no_new_slot_reset_on_a1_to_a13[A7]",
)


def pytest_collection_modifyitems(items):
    for it in items:
        if it.nodeid.endswith(MEASURE_XFAIL):
            it.add_marker(pytest.mark.xfail(reason="plan 11 bug A: behaviour change under evaluation", strict=False))
