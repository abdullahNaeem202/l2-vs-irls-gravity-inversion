"""Tests for synthetic data generation."""

import numpy as np
import pytest

from l2_vs_irls_gravity_inversion.make_synthetic import make_survey

# Centred on the origin, with different x and y sizes and spacings so that
# swapped axes are caught.
VALID_GRID: dict[str, float] = {
    "x_min": -500.0,
    "x_max": 500.0,
    "x_step": 50.0,
    "y_min": -400.0,
    "y_max": 400.0,
    "y_step": 100.0,
    "height_m": 5.0,
}


def test_make_survey_places_receivers_at_requested_spacing() -> None:
    locations = make_survey(**VALID_GRID).receiver_locations

    assert np.allclose(np.unique(locations[:, 0]), np.arange(-500.0, 501.0, 50.0))
    assert np.allclose(np.unique(locations[:, 1]), np.arange(-400.0, 401.0, 100.0))


def test_make_survey_has_one_receiver_per_grid_point() -> None:
    survey = make_survey(**VALID_GRID)

    # 21 x-positions times 9 y-positions, with no repeated locations.
    assert survey.nD == 21 * 9
    assert np.unique(survey.receiver_locations, axis=0).shape == (21 * 9, 3)


def test_make_survey_puts_all_receivers_at_positive_height() -> None:
    locations = make_survey(**VALID_GRID).receiver_locations

    # Z is positive upward, so receivers above ground at z = 0 m have z > 0.
    assert np.allclose(locations[:, 2], 5.0)


def test_make_survey_measures_only_gz() -> None:
    receiver_list = make_survey(**VALID_GRID).source_field.receiver_list

    assert len(receiver_list) == 1
    assert list(receiver_list[0].components) == ["gz"]


@pytest.mark.parametrize(
    "invalid_input",
    [
        {"x_max": -500.0},
        {"x_max": -600.0},
        {"y_max": -400.0},
        {"y_max": -500.0},
        {"x_step": 0.0},
        {"x_step": -50.0},
        {"y_step": 0.0},
        {"y_step": -100.0},
        {"height_m": 0.0},
        {"height_m": -5.0},
    ],
)
def test_make_survey_rejects_invalid_input(invalid_input: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        make_survey(**(VALID_GRID | invalid_input))
