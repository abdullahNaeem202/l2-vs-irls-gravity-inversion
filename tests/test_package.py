"""Smoke tests for the package skeleton."""

import l2_vs_irls_gravity_inversion


def test_package_imports() -> None:
    assert callable(l2_vs_irls_gravity_inversion.main)
