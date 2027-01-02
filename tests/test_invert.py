"""Tests for the L2 and IRLS inversions."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError, dataclass
from typing import cast, get_args

import numpy as np
import pytest
from numpy.typing import NDArray
from simpeg import directives, inversion, optimization, regularization
from simpeg.potential_fields import gravity

from l2_vs_irls_gravity_inversion.invert import (
    InversionResult,
    InversionSettings,
    Method,
    StopReason,
    _get_stop_reason,
    generate_tensor_mesh_inversion,
    make_regularization,
    run_inversion,
)
from l2_vs_irls_gravity_inversion.make_synthetic import (
    add_gaussian_noise,
    create_block_model,
    create_forward_simulation,
    generate_tensor_mesh,
    get_active_cells,
    make_survey,
)

METHODS: tuple[Method, ...] = get_args(Method)

# Off-centre in x and y, so that swapped axes are caught.
BLOCK_CENTER_XYZ = (100.0, -100.0, -200.0)
NOISE_MGAL = 0.01


@dataclass
class RecordedRun:
    """A finished inversion, with the SimPEG objects it really used."""

    result: InversionResult
    simpeg_inversion: inversion.BaseInversion
    starting_model: NDArray[np.float64]


def make_test_survey() -> gravity.survey.Survey:
    """Make a survey with 100 m spacing, which keeps the inversions fast."""
    return make_survey(-400.0, 400.0, 100.0, -400.0, 400.0, 100.0, 5.0)


def make_noisy_block_gz() -> NDArray[np.float64]:
    """Simulate noisy gz in mGal for a 200 m block on the 25 m forward mesh."""
    mesh = generate_tensor_mesh()
    active_cells = get_active_cells(mesh)
    model = create_block_model(
        mesh, active_cells, BLOCK_CENTER_XYZ, (200.0, 200.0, 200.0), 0.4
    )
    clean_gz = create_forward_simulation(make_test_survey(), mesh, active_cells, model)
    return add_gaussian_noise(clean_gz, NOISE_MGAL, seed=1)


# Run each method once and share the results, because inversions are the slow part.
@pytest.fixture(scope="module")
def recorded_runs() -> Iterator[dict[Method, RecordedRun]]:
    gz_mgal = make_noisy_block_gz()
    original_run = inversion.BaseInversion.run
    captured: list[tuple[inversion.BaseInversion, NDArray[np.float64]]] = []

    # Save the setup on the way in, then run the inversion as normal.
    def record_and_run(
        self: inversion.BaseInversion, starting_model: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        captured.append((self, starting_model.copy()))
        return original_run(self, starting_model)

    runs: dict[Method, RecordedRun] = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(inversion.BaseInversion, "run", record_and_run)
        for method in METHODS:
            result = run_inversion(
                make_test_survey(), generate_tensor_mesh_inversion(), gz_mgal, method
            )
            runs[method] = RecordedRun(result, *captured[-1])
    yield runs


def test_inversion_mesh_has_50_m_cells_over_the_forward_core() -> None:
    mesh = generate_tensor_mesh_inversion()
    x_edges, y_edges, z_edges = (np.unique(mesh.nodes[:, axis]) for axis in range(3))

    # Same core as the 25 m forward mesh: 800 m x 800 m, down to 400 m depth.
    core_edges = np.arange(-400.0, 401.0, 50.0)
    assert np.allclose(x_edges[np.abs(x_edges) < 400.1], core_edges)
    assert np.allclose(y_edges[np.abs(y_edges) < 400.1], core_edges)
    assert np.allclose(z_edges[z_edges > -400.1], np.arange(-400.0, 1.0, 50.0))
    assert z_edges.max() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("method", "norms"), [("l2", [2, 2, 2, 2]), ("irls", [0, 1, 1, 1])]
)
def test_make_regularization_uses_norms_for_method(
    method: Method, norms: list[int]
) -> None:
    mesh = generate_tensor_mesh_inversion()
    reg = make_regularization(
        mesh, get_active_cells(mesh), np.zeros(mesh.n_cells), method
    )

    assert np.allclose(reg.norms, norms)


def test_make_regularization_differs_only_in_norms() -> None:
    mesh = generate_tensor_mesh_inversion()
    reference_model = np.full(mesh.n_cells, 0.1)
    l2, irls = (
        make_regularization(mesh, get_active_cells(mesh), reference_model, method)
        for method in ("l2", "irls")
    )

    assert type(l2) is type(irls) is regularization.Sparse
    assert np.allclose(l2.multipliers, irls.multipliers)
    assert np.allclose(l2.reference_model, reference_model)
    assert np.allclose(irls.reference_model, reference_model)
    for name in ("reference_model_in_smooth", "gradient_type", "irls_scaled"):
        assert getattr(l2, name) == getattr(irls, name)


def test_inversion_settings_cannot_be_changed_after_creation() -> None:
    settings = InversionSettings()
    name = "max_irls_cycles"

    with pytest.raises(FrozenInstanceError):
        setattr(settings, name, 50)


def test_inversion_settings_reach_simpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every value differs from its default, so a hard-coded setting would be caught.
    settings = InversionSettings(
        norms_irls=(1, 2, 2, 2),
        alpha_s_scale=2.0,
        alpha_x=3.0,
        alpha_y=4.0,
        alpha_z=5.0,
        beta0_ratio=6.0,
        beta_seed=7,
        cooling_factor=3.0,
        cooling_rate=2,
        chifact_start=1.5,
        f_min_change=1e-3,
        max_irls_cycles=8,
        lower_bound_gcc=0.01,
        upper_bound_gcc=0.5,
        starting_density_gcc=0.02,
        reference_density_gcc=0.03,
        max_iterations=9,
        max_line_search=10,
        cg_max_iterations=11,
        cg_tolerance=0.1,
    )
    captured: list[tuple[inversion.BaseInversion, NDArray[np.float64]]] = []

    # Look at the setup without spending time on a real inversion.
    def record_only(
        self: inversion.BaseInversion, starting_model: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        captured.append((self, starting_model))
        self.invProb.opt.iter = 0  # a real run sets this
        return starting_model

    monkeypatch.setattr(inversion.BaseInversion, "run", record_only)
    mesh = generate_tensor_mesh_inversion()
    run_inversion(make_test_survey(), mesh, np.zeros(81), "irls", settings)

    simpeg_inversion, starting_model = captured[0]
    reg = simpeg_inversion.invProb.reg
    optimizer = simpeg_inversion.invProb.opt
    update_irls, _, starting_beta, _ = simpeg_inversion.directiveList.dList

    assert np.allclose(reg.norms, [1, 2, 2, 2])
    assert reg.alpha_s == pytest.approx(2.0 / 50.0**2)
    assert (reg.alpha_x, reg.alpha_y, reg.alpha_z) == pytest.approx((3.0, 4.0, 5.0))
    assert np.allclose(reg.reference_model, 0.03)
    assert np.allclose(starting_model, 0.02)
    assert optimizer.lower is not None
    assert optimizer.upper is not None
    assert np.allclose(optimizer.lower, 0.01)
    assert np.allclose(optimizer.upper, 0.5)
    assert (optimizer.maxIter, optimizer.maxIterLS, optimizer.cg_maxiter) == (9, 10, 11)
    assert optimizer.cg_rtol == pytest.approx(0.1)
    assert update_irls.cooling_factor == pytest.approx(3.0)
    assert update_irls.cooling_rate == 2
    assert update_irls.chifact_start == pytest.approx(1.5)
    assert update_irls.f_min_change == pytest.approx(1e-3)
    assert update_irls.max_irls_iterations == 8
    assert starting_beta.beta0_ratio == pytest.approx(6.0)
    assert starting_beta.random_seed == 7


def test_padding_cells_change_only_the_padding() -> None:
    mesh = generate_tensor_mesh_inversion(padding_cells=5)

    # 16 core cells across and 8 down, plus 5 padding cells per side but none on top.
    assert mesh.shape_cells == (26, 26, 13)
    assert np.allclose(mesh.h[0][5:-5], 50.0)
    assert np.allclose(mesh.h[2][5:], 50.0)


def test_make_regularization_rejects_unknown_method() -> None:
    mesh = generate_tensor_mesh_inversion()

    with pytest.raises(ValueError, match="method must be"):
        make_regularization(
            mesh, get_active_cells(mesh), np.zeros(mesh.n_cells), cast(Method, "L2")
        )


@pytest.mark.parametrize(
    ("gz_mgal", "message"),
    [
        (np.zeros(80), "one value per receiver"),  # the test survey has 81 receivers
        (np.full(81, np.nan), "nan or infinite"),
        (np.full(81, np.inf), "nan or infinite"),
    ],
)
def test_run_inversion_rejects_invalid_data(
    gz_mgal: NDArray[np.float64], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run_inversion(
            make_test_survey(), generate_tensor_mesh_inversion(), gz_mgal, "l2"
        )


@pytest.mark.parametrize("method", METHODS)
def test_run_inversion_uses_the_agreed_setup(
    recorded_runs: dict[Method, RecordedRun], method: Method
) -> None:
    run = recorded_runs[method]
    problem = run.simpeg_inversion.invProb
    misfit = problem.dmisfit.objfcts[0]

    assert isinstance(problem.opt, optimization.ProjectedGNCG)
    assert problem.opt.lower is not None
    assert problem.opt.upper is not None
    assert np.allclose(problem.opt.lower, 0.0)
    assert np.allclose(problem.opt.upper, 1.0)
    assert np.allclose(misfit.data.standard_deviation, 0.01)
    assert np.allclose(misfit.data.dobs, make_noisy_block_gz())
    assert misfit.simulation.engine == "choclo"
    assert misfit.simulation.mesh.h[0].min() == pytest.approx(50.0)
    assert np.allclose(run.starting_model, 1e-6)
    assert np.allclose(problem.reg.objfcts[0].reference_model, 0.0)


def test_both_methods_use_the_same_optimizer_and_directives(
    recorded_runs: dict[Method, RecordedRun],
) -> None:
    l2, irls = (recorded_runs[method].simpeg_inversion for method in ("l2", "irls"))

    for name in ("maxIter", "maxIterLS", "cg_maxiter", "cg_rtol"):
        assert getattr(l2.invProb.opt, name) == getattr(irls.invProb.opt, name)

    l2_directives, irls_directives = l2.directiveList.dList, irls.directiveList.dList
    assert [type(d) for d in l2_directives] == [type(d) for d in irls_directives]
    assert directives.UpdateSensitivityWeights in [type(d) for d in l2_directives]

    # The stopping rule, leaving out cooling_factor because it changes during a run.
    l2_rule, irls_rule = l2_directives[0], irls_directives[0]
    for name in (
        "chifact_start",
        "chifact_target",
        "cooling_rate",
        "irls_cooling_factor",
        "f_min_change",
        "max_irls_iterations",
        "misfit_tolerance",
    ):
        assert getattr(l2_rule, name) == getattr(irls_rule, name)


def test_both_methods_share_an_identical_smooth_stage(
    recorded_runs: dict[Method, RecordedRun],
) -> None:
    l2, irls = (
        recorded_runs[method].simpeg_inversion.invProb.l2model
        for method in ("l2", "irls")
    )

    # Exact on purpose: until IRLS turns sparse, nothing at all may differ.
    assert np.array_equal(l2, irls)


def test_irls_started_is_true_only_for_the_sparse_run(
    recorded_runs: dict[Method, RecordedRun],
) -> None:
    l2, irls = recorded_runs["l2"].result, recorded_runs["irls"].result

    assert not l2.irls_started
    assert irls.irls_started
    assert not np.allclose(l2.model_gcc, irls.model_gcc, atol=1e-3)


def test_irls_started_is_false_when_data_is_never_fitted() -> None:
    # Real noise is twice what the inversion assumes, so it cannot fit the data.
    gz_mgal = add_gaussian_noise(np.zeros(81), 2 * NOISE_MGAL, seed=1)
    result = run_inversion(
        make_test_survey(), generate_tensor_mesh_inversion(), gz_mgal, "irls"
    )

    assert result.stop_reason == "target_misfit_not_reached"
    assert not result.irls_started


@pytest.mark.parametrize("method", METHODS)
def test_run_inversion_recovers_a_plausible_block(
    recorded_runs: dict[Method, RecordedRun], method: Method
) -> None:
    result = recorded_runs[method].result
    cell_centers = generate_tensor_mesh_inversion().cell_centers
    densest_xy = cell_centers[result.model_gcc.argmax(), :2]

    assert result.method == method
    assert result.model_gcc.min() >= 0.0
    assert result.model_gcc.max() <= 1.0
    # The block is 200 m wide, so its densest cell should be within 100 m of the middle.
    assert np.all(np.abs(densest_xy - np.array(BLOCK_CENTER_XYZ[:2])) < 100.0)


@pytest.mark.parametrize("method", METHODS)
def test_misfit_over_noise_matches_simpeg(
    recorded_runs: dict[Method, RecordedRun], method: Method
) -> None:
    run = recorded_runs[method]
    phi_d = run.simpeg_inversion.invProb.phi_d

    # SimPEG's misfit is the sum of squared (residual / noise) over 81 receivers.
    assert run.result.misfit_over_noise == pytest.approx(np.sqrt(phi_d / 81), rel=1e-4)
    assert 0.8 < run.result.misfit_over_noise < 1.1


@pytest.mark.parametrize("method", METHODS)
def test_run_inversion_is_repeatable(
    recorded_runs: dict[Method, RecordedRun], method: Method
) -> None:
    repeat = run_inversion(
        make_test_survey(),
        generate_tensor_mesh_inversion(),
        make_noisy_block_gz(),
        method,
    )

    # Exact on purpose: a repeat run must match to the last digit.
    assert np.array_equal(repeat.model_gcc, recorded_runs[method].result.model_gcc)


@pytest.mark.parametrize(
    ("start_iteration", "cycles", "asked_to_stop", "expected"),
    [
        (None, 0, False, "target_misfit_not_reached"),
        (10, 25, True, "max_irls_cycles"),
        (10, 5, True, "settled"),
        (10, 5, False, "optimizer_stopped"),
    ],
)
def test_get_stop_reason(
    start_iteration: int | None, cycles: int, asked_to_stop: bool, expected: StopReason
) -> None:
    update_irls = directives.UpdateIRLS(max_irls_iterations=25)
    update_irls.metrics.start_irls_iter = start_iteration
    update_irls.metrics.irls_iteration_count = cycles
    optimizer = optimization.ProjectedGNCG()
    optimizer.stopNextIteration = asked_to_stop

    assert _get_stop_reason(update_irls, optimizer) == expected
