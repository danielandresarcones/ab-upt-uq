"""Minimal import test so the test suite is never empty."""

import elasticity_abupt


def test_version() -> None:
    assert elasticity_abupt.__version__
