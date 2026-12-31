"""Tests for synthetic data generation."""

import numpy as np
import pytest
from discretize.utils import active_from_xyz
from numpy.typing import NDArray
from simpeg.potential_fields import gravity

from l2_vs_irls_gravity_inversion.make_synthetic import (
    add_gaussian_noise,
    create_block_model,
    create_empty_model,
    create_forward_simulation,
    create_gradual_model,
    generate_tensor_mesh,
    get_active_cells,
    make_survey,
)

# Different x and y sizes and spacings, so that swapped axes are caught.
VALID_GRID: dict[str, float] = {
    "x_min": -500.0,
    "x_max": 500.0,
    "x_step": 50.0,
    "y_min": -400.0,
    "y_max": 400.0,
    "y_step": 100.0,
    "height_m": 5.0,
}

# Off-centre, with a different size along each axis, so that swapped axes are caught.
BODY_CENTER_XYZ = (50.0, -75.0, -200.0)
BODY_SIZE_XYZ = (200.0, 150.0, 100.0)
BODY_DENSITY_GCC = 0.4
BODY_VOLUME_M3 = 200.0 * 150.0 * 100.0

NOISE_MGAL = 0.01


def simulate_block_gz(center_xyz: tuple[float, float, float]) -> NDArray[np.float64]:
    """Simulate noise-free gz in mGal over VALID_GRID for the test block."""
    mesh = generate_tensor_mesh()
    active_cells = get_active_cells(mesh)
    model = create_block_model(
        mesh, active_cells, center_xyz, BODY_SIZE_XYZ, BODY_DENSITY_GCC
    )
    return create_forward_simulation(
        make_survey(**VALID_GRID), mesh, active_cells, model
    )


def simulate_empty_gz() -> NDArray[np.float64]:
    """Simulate noise-free gz in mGal over VALID_GRID with no body."""
    mesh = generate_tensor_mesh()
    active_cells = get_active_cells(mesh)
    return create_forward_simulation(
        make_survey(**VALID_GRID), mesh, active_cells, create_empty_model(active_cells)
    )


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


@pytest.mark.parametrize(
    "uneven_step",
    [
        {"x_step": 30.0},  # 1000 m does not divide into 30 m steps
        {"y_step": 300.0},  # 800 m does not divide into 300 m steps
    ],
)
def test_make_survey_rejects_uneven_step(uneven_step: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="exact multiples"):
        make_survey(**(VALID_GRID | uneven_step))


def test_generate_tensor_mesh_has_25_m_cells_throughout_core() -> None:
    mesh = generate_tensor_mesh()

    # Core: 800 m x 800 m centred on the origin, from the surface to 400 m depth.
    core_edges = np.arange(-400.0, 401.0, 25.0)
    # The 0.1 m slack below keeps the core's own edges despite float rounding.
    x_edges, y_edges, z_edges = (np.unique(mesh.nodes[:, axis]) for axis in range(3))

    assert np.allclose(x_edges[np.abs(x_edges) < 400.1], core_edges)
    assert np.allclose(y_edges[np.abs(y_edges) < 400.1], core_edges)
    assert np.allclose(z_edges[z_edges > -400.1], np.arange(-400.0, 1.0, 25.0))


def test_generate_tensor_mesh_is_centred_with_top_at_ground() -> None:
    mesh = generate_tensor_mesh()

    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    assert np.allclose(lower[:2], -upper[:2])
    assert upper[2] == pytest.approx(0.0, abs=1e-6)


def test_generate_tensor_mesh_padding_grows_outward() -> None:
    mesh = generate_tensor_mesh()

    # Eight padding cells, each 1.3x wider than the one before.
    padding_widths = 25.0 * 1.3 ** np.arange(1, 9)
    for widths in (mesh.h[0], mesh.h[1]):
        assert np.allclose(widths[:8], padding_widths[::-1])
        assert np.allclose(widths[-8:], padding_widths)
    # Below the core only: padding above it would put cells in the air.
    assert np.allclose(mesh.h[2][:8], padding_widths[::-1])
    assert np.allclose(mesh.h[2][8:], 25.0)


def test_get_active_cells_matches_flat_ground() -> None:
    mesh = generate_tensor_mesh()
    active_cells = get_active_cells(mesh)

    # Flat topography at z = 0 m covering the whole mesh.
    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    x, y = np.meshgrid([lower[0], upper[0]], [lower[1], upper[1]])
    flat_topo = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]

    assert active_cells.dtype == bool
    assert active_cells.shape == (mesh.n_cells,)
    assert active_cells.all()
    assert np.array_equal(active_cells, active_from_xyz(mesh, flat_topo))


def test_create_block_model_fills_only_the_block() -> None:
    mesh = generate_tensor_mesh()
    model = create_block_model(
        mesh, get_active_cells(mesh), BODY_CENTER_XYZ, BODY_SIZE_XYZ, BODY_DENSITY_GCC
    )

    # Block faces worked out by hand from the centre and size: centre +/- half the size.
    x, y, z = mesh.cell_centers.T
    is_inside = (
        (x > -50.0)
        & (x < 150.0)
        & (y > -150.0)
        & (y < 0.0)
        & (z > -250.0)
        & (z < -150.0)
    )

    assert np.allclose(model[is_inside], BODY_DENSITY_GCC)
    assert np.allclose(model[~is_inside], 0.0)
    assert mesh.cell_volumes[model > 0].sum() == pytest.approx(BODY_VOLUME_M3)


def test_create_gradual_model_fades_linearly_across_each_face() -> None:
    mesh = generate_tensor_mesh()
    model = create_gradual_model(
        mesh,
        get_active_cells(mesh),
        BODY_CENTER_XYZ,
        BODY_SIZE_XYZ,
        BODY_DENSITY_GCC,
        edge_width_m=50.0,
    )

    # Walk outward from the middle of the body through its upper face on each axis.
    for axis in range(3):
        offset = mesh.cell_centers - np.array(BODY_CENTER_XYZ)
        others = [other for other in range(3) if other != axis]
        # Cells beside the centre line, where the other two axes have not faded.
        is_on_line = np.all(np.abs(offset[:, others]) < 13.0, axis=1)
        # Distance from the upper face in m: negative is inside, positive is outside.
        from_face = offset[:, axis] - BODY_SIZE_XYZ[axis] / 2
        for distance, fraction in [
            (-37.5, 1.0),
            (-12.5, 0.75),
            (12.5, 0.25),
            (37.5, 0.0),
        ]:
            cells = is_on_line & np.isclose(from_face, distance)
            assert cells.any()
            assert np.allclose(model[cells], fraction * BODY_DENSITY_GCC)


@pytest.mark.parametrize("edge_width_m", [25.0, 50.0, 100.0])
def test_create_gradual_model_has_same_mass_as_block(edge_width_m: float) -> None:
    mesh = generate_tensor_mesh()
    model = create_gradual_model(
        mesh,
        get_active_cells(mesh),
        BODY_CENTER_XYZ,
        BODY_SIZE_XYZ,
        BODY_DENSITY_GCC,
        edge_width_m,
    )

    mass = (model * mesh.cell_volumes).sum()
    assert mass == pytest.approx(BODY_DENSITY_GCC * BODY_VOLUME_M3)


@pytest.mark.parametrize(
    ("center_xyz", "size_xyz", "density_gcc"),
    [
        ((0.0, 0.0, -200.0), (0.0, 100.0, 100.0), 0.4),  # no width
        ((0.0, 0.0, -200.0), (100.0, 100.0, 100.0), 0.0),  # no density contrast
        ((0.0, 0.0, -200.0), (100.0, 100.0, 100.0), 1.5),  # above inversion bounds
        ((0.0, 0.0, -25.0), (100.0, 100.0, 100.0), 0.4),  # partly above ground
    ],
)
def test_create_models_reject_invalid_body(
    center_xyz: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    density_gcc: float,
) -> None:
    mesh = generate_tensor_mesh()
    active_cells = get_active_cells(mesh)

    with pytest.raises(ValueError, match="must"):
        create_block_model(mesh, active_cells, center_xyz, size_xyz, density_gcc)
    with pytest.raises(ValueError, match="must"):
        create_gradual_model(
            mesh, active_cells, center_xyz, size_xyz, density_gcc, edge_width_m=25.0
        )


def test_create_block_model_rejects_block_outside_mesh() -> None:
    mesh = generate_tensor_mesh()

    with pytest.raises(ValueError, match="inside the mesh"):
        create_block_model(
            mesh,
            get_active_cells(mesh),
            (5000.0, 0.0, -200.0),
            (100.0, 100.0, 100.0),
            0.4,
        )


@pytest.mark.parametrize(
    ("center_z", "edge_width_m"),
    [
        (-200.0, 0.0),
        (-200.0, 125.0),  # wider than the body, so full density is never reached
        (-50.0, 50.0),  # body touches the surface, so its edge would fade into air
    ],
)
def test_create_gradual_model_rejects_invalid_edge(
    center_z: float, edge_width_m: float
) -> None:
    mesh = generate_tensor_mesh()

    with pytest.raises(ValueError, match="must"):
        create_gradual_model(
            mesh,
            get_active_cells(mesh),
            (0.0, 0.0, center_z),
            (100.0, 100.0, 100.0),
            0.4,
            edge_width_m,
        )


def test_create_block_model_reports_invalid_size() -> None:
    mesh = generate_tensor_mesh()

    with pytest.raises(ValueError, match="size_xyz values must be positive"):
        create_block_model(
            mesh,
            get_active_cells(mesh),
            (0.0, 0.0, -200.0),
            (0.0, 100.0, 100.0),
            0.4,
        )


@pytest.mark.parametrize(
    ("center_x", "width_m"),
    [
        (0.0, 60.0),  # cells would cover less than the block
        (0.0, 80.0),  # cells would cover more than the block
        (400.0, 100.0),  # reaches the wider padding cells
    ],
)
def test_create_block_model_rejects_wrong_mass(center_x: float, width_m: float) -> None:
    mesh = generate_tensor_mesh()

    with pytest.raises(ValueError, match="line up with cell edges"):
        create_block_model(
            mesh,
            get_active_cells(mesh),
            (center_x, 0.0, -200.0),
            (width_m, width_m, width_m),
            0.4,
        )


@pytest.mark.parametrize(
    "center_x",
    [
        400.0,  # reaches the wider padding cells
        5000.0,  # outside the mesh, so the model would be empty
    ],
)
def test_create_gradual_model_rejects_wrong_mass(center_x: float) -> None:
    mesh = generate_tensor_mesh()

    with pytest.raises(ValueError, match="line up with cell edges"):
        create_gradual_model(
            mesh,
            get_active_cells(mesh),
            (center_x, 0.0, -200.0),
            (100.0, 100.0, 100.0),
            0.4,
            edge_width_m=50.0,
        )


def test_create_empty_model_is_all_zeros() -> None:
    mesh = generate_tensor_mesh()
    active_cells = get_active_cells(mesh)
    model = create_empty_model(active_cells)

    assert model.shape == (int(active_cells.sum()),)
    assert model.dtype == np.float64
    assert np.allclose(model, 0.0)


def test_forward_simulation_uses_choclo_on_the_25_m_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulations = []
    original_class = gravity.simulation.Simulation3DIntegral

    # Keep a copy of the simulation as it is built, since the function returns only data.
    def build_and_record(**kwargs: object) -> gravity.simulation.Simulation3DIntegral:
        simulations.append(original_class(**kwargs))
        return simulations[-1]

    monkeypatch.setattr(gravity.simulation, "Simulation3DIntegral", build_and_record)
    simulate_empty_gz()

    assert len(simulations) == 1
    assert simulations[0].engine == "choclo"
    assert simulations[0].mesh.h[0].min() == pytest.approx(25.0)


def test_dense_body_gives_negative_gz_everywhere() -> None:
    clean_gz = simulate_block_gz(BODY_CENTER_XYZ)

    # Z is positive upward, so extra mass below the receivers pulls gz negative.
    assert clean_gz.shape == (21 * 9,)
    assert np.all(clean_gz < 0.0)


def test_no_body_clean_data_is_exactly_zero() -> None:
    assert np.count_nonzero(simulate_empty_gz()) == 0


def test_no_body_noisy_data_is_only_the_noise() -> None:
    noisy_gz = add_gaussian_noise(simulate_empty_gz(), NOISE_MGAL, seed=1)

    # Draw the same noise by hand: with no body there is nothing else in the data.
    expected_noise = np.random.default_rng(1).normal(0.0, NOISE_MGAL, noisy_gz.size)
    assert np.allclose(noisy_gz, expected_noise, rtol=0.0, atol=1e-12)


def test_add_gaussian_noise_has_requested_size() -> None:
    noise = add_gaussian_noise(np.zeros(100_000), NOISE_MGAL, seed=1)

    # With this many samples, both land well within 2% of the noise level.
    assert noise.std() == pytest.approx(NOISE_MGAL, rel=0.02)
    assert noise.mean() == pytest.approx(0.0, abs=0.02 * NOISE_MGAL)


def test_same_seed_gives_identical_noisy_data() -> None:
    clean_gz = simulate_block_gz(BODY_CENTER_XYZ)

    # Exact comparison on purpose: a repeat run must match to the last digit.
    assert np.array_equal(
        add_gaussian_noise(clean_gz, NOISE_MGAL, seed=1),
        add_gaussian_noise(clean_gz, NOISE_MGAL, seed=1),
    )
    assert np.array_equal(
        add_gaussian_noise(clean_gz, NOISE_MGAL),
        add_gaussian_noise(clean_gz, NOISE_MGAL),
    )


def test_different_seed_changes_only_the_noise() -> None:
    first_clean_gz = simulate_block_gz(BODY_CENTER_XYZ)
    second_clean_gz = simulate_block_gz(BODY_CENTER_XYZ)
    first_noisy_gz = add_gaussian_noise(first_clean_gz, NOISE_MGAL, seed=1)
    second_noisy_gz = add_gaussian_noise(second_clean_gz, NOISE_MGAL, seed=2)

    # Checked after adding noise, so this also catches noise leaking into the clean data.
    assert np.array_equal(first_clean_gz, second_clean_gz)
    assert not np.allclose(first_noisy_gz, second_noisy_gz)


@pytest.mark.parametrize("noise_mgal", [0.0, -0.01, np.nan, np.inf])
def test_add_gaussian_noise_rejects_invalid_noise(noise_mgal: float) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        add_gaussian_noise(np.zeros(3), noise_mgal, seed=1)


def test_deeper_body_gives_smaller_and_broader_anomaly() -> None:
    shallow_gz = np.abs(simulate_block_gz((0.0, 0.0, -100.0)))
    deep_gz = np.abs(simulate_block_gz((0.0, 0.0, -250.0)))

    # Broader means more receivers see at least half of that body's own peak.
    shallow_count = np.count_nonzero(shallow_gz >= shallow_gz.max() / 2)
    deep_count = np.count_nonzero(deep_gz >= deep_gz.max() / 2)

    assert deep_gz.max() < shallow_gz.max()
    assert deep_count > shallow_count
