import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, get_args

import numpy as np
from discretize import TensorMesh
from numpy.typing import NDArray
from simpeg.potential_fields import gravity

from l2_vs_irls_gravity_inversion.invert import (
    ASSUMED_NOISE_MGAL,
    InversionResult,
    InversionSettings,
    Method,
    generate_tensor_mesh_inversion,
    run_inversion,
)
from l2_vs_irls_gravity_inversion.make_synthetic import (
    DEFAULT_SEED,
    add_gaussian_noise,
    create_block_model,
    create_forward_simulation,
    generate_tensor_mesh,
    get_active_cells,
    make_survey,
)

# Set one seed for the experiment, each run adds its own number
BASE_SEED = DEFAULT_SEED
PRACTICE_RUN_NUMBERS = range(5)
PRACTICE_OUTPUT_DIR = Path("results/practice")

# One line per tuning attempt, such as "cycles_50": InversionSettings(max_irls_cycles=50)
PRACTICE_ATTEMPTS: dict[str, InversionSettings] = {
    "tutorial_settings": InversionSettings(),
}

# Limits every body must meet, decided before any body was drawn
MIN_TOP_DEPTH_M = 50.0
MAX_BOTTOM_DEPTH_M = 350.0
MIN_PEAK_SNR = 5.0

# A body below this SNR counts as weak, and at least one practice body must be
WEAK_SNR_LIMIT = 10.0

DrawOutcome = Literal[
    "accepted", "top_too_shallow", "bottom_too_deep", "snr_too_low", "skipped_for_quota"
]


@dataclass
class Body:
    """A buried block. Z is positive upward, so center_xyz has a negative z."""

    center_xyz: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    density_gcc: float


@dataclass
class Draw:
    """One body from the generator, and whether it was used."""

    body: Body
    outcome: DrawOutcome
    peak_snr: float | None


@dataclass
class AcceptedBody:
    """The body a run uses, with every draw it took to get there, in order."""

    body: Body
    peak_snr: float
    draws: list[Draw]
    outcome_counts: dict[DrawOutcome, int]


def make_experiment_survey() -> gravity.survey.Survey:
    """Make the survey every run uses: 800 m x 800 m, 50 m spacing, 5 m high."""
    return make_survey(-400.0, 400.0, 50.0, -400.0, 400.0, 50.0, 5.0)


def calculate_peak_snr(clean_gz_mgal: NDArray[np.float64]) -> float:
    """Return the strongest noise-free reading divided by the assumed noise."""
    return float(np.abs(clean_gz_mgal).max() / ASSUMED_NOISE_MGAL)


def draw_body(rng: np.random.Generator) -> Body:
    """
    Draw one random body from the ranges in AGENTS.md.

    Args:
        rng: The seeded generator for this run.

    Returns:
        Body: The next body in the generator's sequence.
    """
    # These steps keep every block face on a 25 m cell edge
    size_x, size_y, size_z = rng.choice([100.0, 150.0, 200.0], size=3)
    x, y = rng.choice(np.arange(-75.0, 76.0, 25.0), size=2)
    depth = rng.choice(np.arange(100.0, 301.0, 25.0))
    density_gcc = rng.uniform(0.2, 0.8)

    return Body(
        (float(x), float(y), -float(depth)),
        (float(size_x), float(size_y), float(size_z)),
        float(density_gcc),
    )


def _check_body(
    body: Body, survey: gravity.survey.Survey, mesh: TensorMesh, must_be_weak: bool
) -> Draw:
    """Decide whether a body can be used, from its depth and clean data only."""
    half_height = body.size_xyz[2] / 2
    depth = -body.center_xyz[2]

    # Check depth first, because it is free and the simulation is not
    if depth - half_height < MIN_TOP_DEPTH_M:
        return Draw(body, "top_too_shallow", None)
    if depth + half_height > MAX_BOTTOM_DEPTH_M:
        return Draw(body, "bottom_too_deep", None)

    active_cells = get_active_cells(mesh)
    model = create_block_model(
        mesh, active_cells, body.center_xyz, body.size_xyz, body.density_gcc
    )
    clean_gz = create_forward_simulation(survey, mesh, active_cells, model)
    peak_snr = calculate_peak_snr(clean_gz)

    if peak_snr < MIN_PEAK_SNR:
        return Draw(body, "snr_too_low", peak_snr)
    if must_be_weak and peak_snr >= WEAK_SNR_LIMIT:
        return Draw(body, "skipped_for_quota", peak_snr)
    return Draw(body, "accepted", peak_snr)


def draw_accepted_body(
    seed: int,
    survey: gravity.survey.Survey,
    mesh: TensorMesh,
    must_be_weak: bool = False,
) -> AcceptedBody:
    """
    Draw bodies until one can be used, and keep a log of every draw.

    Args:
        seed: The seed of this run.
        survey: The gravity survey.
        mesh: The 25 m forward mesh.
        must_be_weak: If True, skip bodies with a peak SNR of WEAK_SNR_LIMIT or more.

    Returns:
        AcceptedBody: The first body that can be used, with all draws in order.
    """
    # The extra 1 keeps body draws separate from the noise, which uses the plain seed
    rng = np.random.default_rng([seed, 1])
    counts: dict[DrawOutcome, int] = dict.fromkeys(get_args(DrawOutcome), 0)
    draws = []

    while True:
        draw = _check_body(draw_body(rng), survey, mesh, must_be_weak)
        draws.append(draw)
        counts[draw.outcome] += 1

        if draw.outcome == "accepted" and draw.peak_snr is not None:
            return AcceptedBody(draw.body, draw.peak_snr, draws, counts)


def draw_practice_bodies(
    base_seed: int, survey: gravity.survey.Survey, mesh: TensorMesh
) -> list[AcceptedBody]:
    """
    Draw the 5 practice bodies, making sure at least one is weak.

    Args:
        base_seed: The seed of the experiment, which each run adds its number to.
        survey: The gravity survey.
        mesh: The 25 m forward mesh.

    Returns:
        list[AcceptedBody]: One body per practice run, in run order.
    """
    bodies: list[AcceptedBody] = []
    for run_number in PRACTICE_RUN_NUMBERS:
        # Only the last run has to be weak, and only if none of the others were
        is_last = run_number == PRACTICE_RUN_NUMBERS[-1]
        has_weak = any(body.peak_snr < WEAK_SNR_LIMIT for body in bodies)
        bodies.append(
            draw_accepted_body(
                base_seed + run_number,
                survey,
                mesh,
                must_be_weak=is_last and not has_weak,
            )
        )
    return bodies


def make_dataset(
    body: Body, survey: gravity.survey.Survey, mesh: TensorMesh, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """
    Simulate the gz data for one body, with and without noise.

    Args:
        body: The buried block.
        survey: The gravity survey.
        mesh: The 25 m forward mesh.
        seed: The seed of this run, used for the noise.

    Returns:
        tuple: The clean gz in mGal, the noisy gz in mGal, and the RMS SNR.
    """
    active_cells = get_active_cells(mesh)
    model = create_block_model(
        mesh, active_cells, body.center_xyz, body.size_xyz, body.density_gcc
    )
    clean_gz = create_forward_simulation(survey, mesh, active_cells, model)
    noisy_gz = add_gaussian_noise(clean_gz, ASSUMED_NOISE_MGAL, seed=seed)

    # A typical reading over the whole survey, where peak SNR uses only the strongest
    rms_snr = float(
        np.linalg.norm(clean_gz) / (ASSUMED_NOISE_MGAL * np.sqrt(survey.nD))
    )
    return clean_gz, noisy_gz, rms_snr


def run_dataset(
    noisy_gz: NDArray[np.float64],
    survey: gravity.survey.Survey,
    inversion_mesh: TensorMesh,
    settings: InversionSettings,
) -> list[InversionResult]:
    """
    Invert one dataset with both methods.

    Args:
        noisy_gz: The noisy gz data in mGal, which both methods share.
        survey: The gravity survey.
        inversion_mesh: The 50 m inversion mesh.
        settings: The inversion settings, which both methods share.

    Returns:
        list[InversionResult]: The L2 result, then the IRLS result.
    """
    methods: tuple[Method, ...] = get_args(Method)
    return [
        run_inversion(survey, inversion_mesh, noisy_gz, method, settings)
        for method in methods
    ]


def run_practice_attempt(
    attempt_name: str,
    settings: InversionSettings,
    output_root: Path = PRACTICE_OUTPUT_DIR,
    base_seed: int = BASE_SEED,
) -> Path:
    """
    Run both methods on the 5 practice bodies and save every run.

    Args:
        attempt_name: The name of this tuning attempt, used as its folder name.
        settings: The inversion settings to try.
        output_root: The folder that holds all practice attempts.
        base_seed: The seed of the experiment, which each run adds its number to.

    Returns:
        Path: The folder the runs were saved in.
    """
    # Check before running, so old results are safe and no time is wasted
    attempt_dir = output_root / attempt_name
    if attempt_dir.exists():
        raise FileExistsError(f"{attempt_dir} already exists. Use a new attempt name.")

    survey = make_experiment_survey()
    forward_mesh = generate_tensor_mesh()
    inversion_mesh = generate_tensor_mesh_inversion(settings.padding_cells)

    runs: list[tuple[dict[str, object], dict[str, NDArray[np.float64]]]] = []
    accepted_bodies = draw_practice_bodies(base_seed, survey, forward_mesh)
    for run_number, accepted in zip(PRACTICE_RUN_NUMBERS, accepted_bodies, strict=True):
        seed = base_seed + run_number
        clean_gz, noisy_gz, rms_snr = make_dataset(
            accepted.body, survey, forward_mesh, seed
        )

        for result in run_dataset(noisy_gz, survey, inversion_mesh, settings):
            name = f"run_{run_number:03d}_{result.method}"
            record: dict[str, object] = {
                "name": name,
                "attempt_name": attempt_name,
                "run_number": run_number,
                "method": result.method,
                "irls_started": result.irls_started,
                "stop_reason": result.stop_reason,
                "n_iterations": result.n_iterations,
                "misfit_over_noise": result.misfit_over_noise,
                "noise_seed": seed,
                "body_seed": [seed, 1],
                "true_noise_mgal": ASSUMED_NOISE_MGAL,
                "assumed_noise_mgal": ASSUMED_NOISE_MGAL,
                "rms_snr": rms_snr,
                **asdict(accepted),
                "settings": asdict(settings),
                "arrays_file": f"{name}.npz",
            }
            arrays = {
                "model_gcc": result.model_gcc,
                "predicted_gz_mgal": result.predicted_gz_mgal,
                "clean_gz_mgal": clean_gz,
                "noisy_gz_mgal": noisy_gz,
            }
            runs.append((record, arrays))

    # Save to a temporary folder first, so a failed save never leaves half an attempt
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root, prefix=".unfinished_") as temporary_dir:
        unfinished_dir = Path(temporary_dir) / attempt_name
        unfinished_dir.mkdir()
        for record, arrays in runs:
            path = unfinished_dir / f"{record['name']}.json"
            path.write_text(json.dumps(record, indent=2) + "\n")

            # The full model has thousands of values, too many for a readable JSON file
            np.savez_compressed(
                path.with_suffix(".npz"),
                model_gcc=arrays["model_gcc"],
                predicted_gz_mgal=arrays["predicted_gz_mgal"],
                clean_gz_mgal=arrays["clean_gz_mgal"],
                noisy_gz_mgal=arrays["noisy_gz_mgal"],
            )

        # Every file is saved, so move the folder to its real place
        unfinished_dir.rename(attempt_dir)
    return attempt_dir


def main() -> None:
    """Run the practice attempt named on the command line."""
    parser = argparse.ArgumentParser(description="Run one practice tuning attempt.")
    parser.add_argument("attempt_name", choices=PRACTICE_ATTEMPTS)
    attempt_name = parser.parse_args().attempt_name

    attempt_dir = run_practice_attempt(attempt_name, PRACTICE_ATTEMPTS[attempt_name])
    print(f"Saved to {attempt_dir}")


# Importing this file, such as in a test, must not start the real runs
if __name__ == "__main__":
    main()
