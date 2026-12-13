"""Throwaway: shows a failure on the build service reaching the required check. Never merged."""


def test_deliberate_failure():
    assert 1 == 2, "deliberate failure: the build service's verdict must turn the required check red"
