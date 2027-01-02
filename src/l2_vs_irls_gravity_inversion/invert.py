from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from discretize import TensorMesh
from numpy.typing import NDArray
from simpeg import (
    data,
    data_misfit,
    directives,
    inverse_problem,
    inversion,
    maps,
    optimization,
    regularization,
)
from simpeg.potential_fields import gravity

from l2_vs_irls_gravity_inversion.make_synthetic import DEFAULT_SEED, get_active_cells

Method = Literal["l2", "irls"]
StopReason = Literal[
    "settled", "max_irls_cycles", "target_misfit_not_reached", "optimizer_stopped"
]

# What both inversions are told about the data, even when the real noise is larger
ASSUMED_NOISE_MGAL = 0.01


@dataclass(frozen=True)
class InversionSettings:
    """
    Every setting of an inversion. Both methods share all of them except the norms.

    The defaults are SimPEG tutorial values, to be tuned on the practice bodies.

    Attributes:
        norms_l2: The L2 norms. Norm 2 gives smooth models.
        norms_irls: The IRLS norms. Lower norms give compact, blocky models.
        alpha_s_scale: The weight on small densities, before dividing by cell width
            squared.
        alpha_x: The weight on smoothness in x.
        alpha_y: The weight on smoothness in y.
        alpha_z: The weight on smoothness in z.
        beta0_ratio: How strongly the first iteration favours the regularization.
        beta_seed: The random seed for estimating the starting beta.
        cooling_factor: How much beta is divided by until the data is fitted.
        cooling_rate: The number of iterations between each cooling.
        chifact_start: The misfit, relative to the noise, that starts the second stage.
        f_min_change: The smallest change in the model that counts as still changing.
        max_irls_cycles: The most second-stage cycles before the run is cut off.
        lower_bound_gcc: The lowest density allowed in g/cc.
        upper_bound_gcc: The highest density allowed in g/cc.
        starting_density_gcc: The density of every cell at the start in g/cc.
        reference_density_gcc: The density the inversion prefers in g/cc.
        max_iterations: The most iterations the optimizer can run.
        max_line_search: The most step sizes the optimizer tries per iteration.
        cg_max_iterations: The most inner solver steps per iteration.
        cg_tolerance: How accurately the inner solver works.
        padding_cells: The number of padding cells on each side of the inversion mesh.
    """

    norms_l2: tuple[int, int, int, int] = (2, 2, 2, 2)
    norms_irls: tuple[int, int, int, int] = (0, 1, 1, 1)
    alpha_s_scale: float = 1.0
    alpha_x: float = 1.0
    alpha_y: float = 1.0
    alpha_z: float = 1.0
    beta0_ratio: float = 10.0
    beta_seed: int = DEFAULT_SEED
    cooling_factor: float = 2.0
    cooling_rate: int = 1
    chifact_start: float = 1.0
    f_min_change: float = 1e-4
    max_irls_cycles: int = 25
    lower_bound_gcc: float = 0.0
    upper_bound_gcc: float = 1.0
    # Just above the lower bound, because the solver gets stuck if it starts on it
    starting_density_gcc: float = 1e-6
    reference_density_gcc: float = 0.0
    max_iterations: int = 100
    max_line_search: int = 20
    cg_max_iterations: int = 10
    cg_tolerance: float = 1e-2
    padding_cells: int = 8


DEFAULT_SETTINGS = InversionSettings()


@dataclass
class InversionResult:
    """
    One finished inversion, with the checks needed to trust it.

    Attributes:
        method: The inversion method, "l2" or "irls".
        model_gcc: The recovered density of each active cell in g/cc.
        predicted_gz_mgal: The gz that the recovered model produces in mGal.
        misfit_over_noise: The RMS difference between predicted and observed gz,
            divided by the assumed noise.
        irls_started: True only if an IRLS run entered its sparse stage.
        stop_reason: Why the inversion ended.
        n_iterations: The number of iterations run.
    """

    method: Method
    model_gcc: NDArray[np.float64]
    predicted_gz_mgal: NDArray[np.float64]
    misfit_over_noise: float
    irls_started: bool
    stop_reason: StopReason
    n_iterations: int


def generate_tensor_mesh_inversion(
    padding_cells: int = DEFAULT_SETTINGS.padding_cells,
) -> TensorMesh:
    """
    Generate the 50 m inversion mesh, with its top at flat ground (z = 0 m).

    Args:
        padding_cells: The number of padding cells on each side and below.

    Returns:
        TensorMesh: The tensor mesh.
    """
    # Cell width in m, the 50 m inversion case
    dh = 50.0

    # 800 x 800 x 400 m core, plus padding cells per side (none on top) growing 1.3x
    hx = [(dh, padding_cells, -1.3), (dh, 16), (dh, padding_cells, 1.3)]
    hy = [(dh, padding_cells, -1.3), (dh, 16), (dh, padding_cells, 1.3)]
    hz = [(dh, padding_cells, -1.3), (dh, 8)]

    # "CCN" centres x and y on 0 and puts the top of the mesh at z = 0
    mesh = TensorMesh([hx, hy, hz], "CCN")

    return mesh


def make_regularization(
    mesh: TensorMesh,
    active_cells: NDArray[np.bool_],
    reference_model: NDArray[np.float64],
    method: Method,
    settings: InversionSettings = DEFAULT_SETTINGS,
) -> regularization.Sparse:
    """
    Build the regularization, the only part that differs between L2 and IRLS.

    Args:
        mesh: The inversion mesh.
        active_cells: A boolean array of active cells.
        reference_model: The density the inversion prefers in g/cc.
        method: The inversion method, "l2" (smooth) or "irls" (sparse).
        settings: The inversion settings.

    Returns:
        regularization.Sparse: The regularization with the norms for the method.
    """
    # Catches typos such as "L2", since type hints are not checked when the code runs
    if method not in get_args(Method):
        raise ValueError("method must be 'l2' or 'irls'.")

    # The norms are the only thing that depends on the method
    norms = settings.norms_l2 if method == "l2" else settings.norms_irls

    return regularization.Sparse(
        mesh,
        active_cells=active_cells,
        norms=list(norms),
        # Dividing by cell width squared balances small densities against smoothness
        alpha_s=settings.alpha_s_scale * mesh.h[0].min() ** -2,
        alpha_x=settings.alpha_x,
        alpha_y=settings.alpha_y,
        alpha_z=settings.alpha_z,
        reference_model=reference_model,
        reference_model_in_smooth=False,
    )


def _get_stop_reason(
    update_irls: directives.UpdateIRLS, optimizer: optimization.ProjectedGNCG
) -> StopReason:
    """Work out why an inversion ended."""
    progress = update_irls.metrics

    # The second stage only begins once the model fits the data
    if progress.start_irls_iter is None:
        return "target_misfit_not_reached"

    # Cut off at the limit, so the model may still have been changing
    if progress.irls_iteration_count == update_irls.max_irls_iterations:
        return "max_irls_cycles"

    # UpdateIRLS sets this flag when the model has almost stopped changing
    if optimizer.stopNextIteration:
        return "settled"

    return "optimizer_stopped"


def run_inversion(
    survey: gravity.survey.Survey,
    mesh: TensorMesh,
    gz_mgal: NDArray[np.float64],
    method: Method,
    settings: InversionSettings = DEFAULT_SETTINGS,
) -> InversionResult:
    """
    Recover a density model from gz data with L2 or IRLS.

    Args:
        survey: The gravity survey the data was recorded on.
        mesh: The inversion mesh, which must be coarser than the forward mesh.
        gz_mgal: The observed (noisy) gz data in mGal.
        method: The inversion method, "l2" (smooth) or "irls" (sparse).
        settings: The inversion settings, which must be the same for both methods.

    Returns:
        InversionResult: The recovered model and how the inversion ended.
    """
    # Catches data that was made with a different survey
    if gz_mgal.shape != (survey.nD,):
        raise ValueError("gz_mgal must have one value per receiver.")

    # One bad reading would spread through the misfit and ruin the whole model
    if not np.all(np.isfinite(gz_mgal)):
        raise ValueError("gz_mgal must not contain nan or infinite values.")

    active_cells = get_active_cells(mesh)
    n_active = int(active_cells.sum())

    # Model values are already densities, so pass them straight through
    density_map = maps.IdentityMap(nP=n_active)

    # Keep the sensitivities in memory, because every iteration uses them again
    simulation = gravity.simulation.Simulation3DIntegral(
        survey=survey,
        mesh=mesh,
        active_cells=active_cells,
        rhoMap=density_map,
        store_sensitivities="ram",
        engine="choclo",
    )

    # Measure how well a model fits the data, relative to the assumed noise
    data_object = data.Data(
        survey, dobs=gz_mgal, standard_deviation=np.full(survey.nD, ASSUMED_NOISE_MGAL)
    )
    misfit = data_misfit.L2DataMisfit(data=data_object, simulation=simulation)

    # Both methods keep density within the same bounds
    optimizer = optimization.ProjectedGNCG(
        maxIter=settings.max_iterations,
        lower=settings.lower_bound_gcc,
        upper=settings.upper_bound_gcc,
        maxIterLS=settings.max_line_search,
        cg_maxiter=settings.cg_max_iterations,
        cg_rtol=settings.cg_tolerance,
    )

    reference_model = np.full(n_active, settings.reference_density_gcc)
    reg = make_regularization(mesh, active_cells, reference_model, method, settings)
    problem = inverse_problem.BaseInvProblem(misfit, reg, optimizer)

    # One stopping rule for both: fit the data first, then iterate until it settles
    update_irls = directives.UpdateIRLS(
        cooling_factor=settings.cooling_factor,
        cooling_rate=settings.cooling_rate,
        chifact_start=settings.chifact_start,
        f_min_change=settings.f_min_change,
        max_irls_iterations=settings.max_irls_cycles,
    )

    # Stops the model from piling density up near the receivers
    sensitivity_weights = directives.UpdateSensitivityWeights(every_iteration=False)

    # The starting beta is random without a fixed seed, so runs would not repeat
    starting_beta = directives.BetaEstimate_ByEig(
        beta0_ratio=settings.beta0_ratio, random_seed=settings.beta_seed
    )
    preconditioner = directives.UpdatePreconditioner(update_every_iteration=True)

    # UpdateIRLS must come before the preconditioner, or SimPEG raises an error
    directive_list = [update_irls, sensitivity_weights, starting_beta, preconditioner]

    starting_model = np.full(n_active, settings.starting_density_gcc)
    model = inversion.BaseInversion(problem, directive_list).run(starting_model)

    # Compare what the recovered model predicts with the readings it was given
    predicted = simulation.dpred(model)
    rms_misfit = np.sqrt(np.mean((predicted - gz_mgal) ** 2))

    # Both methods have a second stage, but only IRLS turns sparse in it
    stop_reason = _get_stop_reason(update_irls, optimizer)
    irls_started = method == "irls" and stop_reason != "target_misfit_not_reached"

    return InversionResult(
        method=method,
        model_gcc=model,
        predicted_gz_mgal=predicted,
        misfit_over_noise=float(rms_misfit / ASSUMED_NOISE_MGAL),
        irls_started=irls_started,
        stop_reason=stop_reason,
        n_iterations=optimizer.iter,
    )
