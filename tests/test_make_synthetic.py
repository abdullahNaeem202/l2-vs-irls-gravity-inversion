"""Tests for synthetic data generation."""

import numpy as np
import pytest
from discretize.utils import active_from_xyz

from l2_vs_irls_gravity_inversion.make_synthetic import (
    generate_tensor_mesh,
    make_survey,
)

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


def test_generate_tensor_mesh_has_25_m_cells_throughout_core() -> None:
    mesh, _ = generate_tensor_mesh()

    # Core: 800 m x 800 m centred on the origin, from the surface to 400 m depth.
    core_edges = np.arange(-400.0, 401.0, 25.0)
    x_edges, y_edges, z_edges = (np.unique(mesh.nodes[:, axis]) for axis in range(3))

    assert np.allclose(x_edges[np.abs(x_edges) < 400.1], core_edges)
    assert np.allclose(y_edges[np.abs(y_edges) < 400.1], core_edges)
    assert np.allclose(z_edges[z_edges > -400.1], np.arange(-400.0, 1.0, 25.0))


def test_generate_tensor_mesh_is_centred_with_top_at_ground() -> None:
    mesh, _ = generate_tensor_mesh()

    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    assert np.allclose(lower[:2], -upper[:2])
    assert upper[2] == pytest.approx(0.0, abs=1e-6)


def test_generate_tensor_mesh_padding_grows_outward() -> None:
    mesh, _ = generate_tensor_mesh()

    padding_widths = 25.0 * 1.3 ** np.arange(1, 9)
    for widths in (mesh.h[0], mesh.h[1]):
        assert np.allclose(widths[:8], padding_widths[::-1])
        assert np.allclose(widths[-8:], padding_widths)
    # Below the core only: padding above it would put cells in the air.
    assert np.allclose(mesh.h[2][:8], padding_widths[::-1])
    assert np.allclose(mesh.h[2][8:], 25.0)


def test_generate_tensor_mesh_active_cells_match_flat_ground() -> None:
    mesh, active_cells = generate_tensor_mesh()

    # Flat topography at z = 0 m covering the whole mesh.
    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    x, y = np.meshgrid([lower[0], upper[0]], [lower[1], upper[1]])
    flat_topo = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]

    assert active_cells.dtype == bool
    assert active_cells.shape == (mesh.n_cells,)
    assert active_cells.all()
    assert np.array_equal(active_cells, active_from_xyz(mesh, flat_topo))
