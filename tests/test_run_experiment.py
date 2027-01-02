"""Tests for drawing bodies and running practice attempts."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from discretize import TensorMesh
from numpy.typing import NDArray
from simpeg.potential_fields import gravity

from l2_vs_irls_gravity_inversion import run_experiment
from l2_vs_irls_gravity_inversion.invert import (
    InversionResult,
    InversionSettings,
    Method,
)
from l2_vs_irls_gravity_inversion.make_synthetic import generate_tensor_mesh
from l2_vs_irls_gravity_inversion.run_experiment import (
    PRACTICE_ATTEMPTS,
    Body,
    DrawOutcome,
    _check_body,
    draw_accepted_body,
    draw_body,
    draw_practice_bodies,
    make_dataset,
    make_experiment_survey,
    run_dataset,
    run_practice_attempt,
)

# Far from the real seeds (737 and up), so tests never preview a real body.
TEST_SEED = 5000
TEST_BODY = Body((25.0, -50.0, -200.0), (200.0, 150.0, 100.0), 0.5)


@pytest.fixture(scope="module")
def survey() -> gravity.survey.Survey:
    return make_experiment_survey()


@pytest.fixture(scope="module")
def mesh() -> TensorMesh:
    return generate_tensor_mesh()


@pytest.fixture
def inversion_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Method, NDArray[np.float64], InversionSettings]]:
    """Replace the slow inversion with a fake one that records what it was given."""
    calls: list[tuple[Method, NDArray[np.float64], InversionSettings]] = []

    def fake_inversion(
        survey: gravity.survey.Survey,
        mesh: TensorMesh,
        gz_mgal: NDArray[np.float64],
        method: Method,
        settings: InversionSettings,
    ) -> InversionResult:
        calls.append((method, gz_mgal.copy(), settings))
        return InversionResult(
            method=method,
            model_gcc=np.full(mesh.n_cells, 0.1),
            predicted_gz_mgal=gz_mgal,
            misfit_over_noise=1.0,
            # The first IRLS run never turns sparse, so both outcomes get saved.
            irls_started=method == "irls" and len(calls) > 2,
            stop_reason="settled",
            n_iterations=3,
        )

    monkeypatch.setattr(run_experiment, "run_inversion", fake_inversion)
    return calls


def test_experiment_survey_matches_the_agreed_layout(
    survey: gravity.survey.Survey,
) -> None:
    locations = survey.receiver_locations

    assert survey.nD == 289
    assert np.allclose(np.unique(locations[:, 0]), np.arange(-400.0, 401.0, 50.0))
    assert np.allclose(np.unique(locations[:, 1]), np.arange(-400.0, 401.0, 50.0))
    assert np.allclose(locations[:, 2], 5.0)


def test_draw_body_stays_in_range_and_on_cell_edges() -> None:
    rng = np.random.default_rng(TEST_SEED)
    bodies = [draw_body(rng) for _ in range(500)]
    centers = np.array([body.center_xyz for body in bodies])
    sizes = np.array([body.size_xyz for body in bodies])
    densities = np.array([body.density_gcc for body in bodies])

    assert np.allclose(np.unique(sizes), [100.0, 150.0, 200.0])
    assert np.allclose(np.unique(centers[:, :2]), np.arange(-75.0, 76.0, 25.0))
    assert np.allclose(np.unique(-centers[:, 2]), np.arange(100.0, 301.0, 25.0))
    assert densities.min() >= 0.2
    assert densities.max() <= 0.8

    faces = np.concatenate([centers - sizes / 2, centers + sizes / 2])
    assert np.allclose(faces % 25.0, 0.0)


def test_draw_body_follows_the_generator_it_is_given() -> None:
    first_rng = np.random.default_rng(TEST_SEED)
    second_rng = np.random.default_rng(TEST_SEED)
    first = [draw_body(first_rng) for _ in range(3)]

    # The same seed repeats the sequence, and each draw moves on to a new body.
    assert first == [draw_body(second_rng) for _ in range(3)]
    assert first[0] != first[1]


@pytest.mark.parametrize(
    ("center_z", "height", "density_gcc", "must_be_weak", "outcome"),
    [
        (-100.0, 150.0, 0.5, False, "top_too_shallow"),  # top at 25 m
        (-300.0, 150.0, 0.5, False, "bottom_too_deep"),  # bottom at 375 m
        (-300.0, 100.0, 0.2, False, "snr_too_low"),
        (-100.0, 100.0, 0.5, False, "accepted"),  # top at exactly 50 m
        (-300.0, 100.0, 0.8, False, "accepted"),  # bottom at exactly 350 m
        (-100.0, 100.0, 0.5, True, "skipped_for_quota"),
        (-300.0, 100.0, 0.8, True, "accepted"),
    ],
)
def test_check_body_gives_the_right_outcome(
    survey: gravity.survey.Survey,
    mesh: TensorMesh,
    center_z: float,
    height: float,
    density_gcc: float,
    must_be_weak: bool,
    outcome: DrawOutcome,
) -> None:
    body = Body((0.0, 0.0, center_z), (100.0, 100.0, height), density_gcc)
    draw = _check_body(body, survey, mesh, must_be_weak)

    assert draw.outcome == outcome
    # Bodies that fail the depth limits are never simulated, so they have no SNR.
    is_depth_failure = outcome in ("top_too_shallow", "bottom_too_deep")
    assert (draw.peak_snr is None) == is_depth_failure


def test_draw_accepted_body_logs_every_draw_in_order(
    survey: gravity.survey.Survey, mesh: TensorMesh
) -> None:
    accepted = draw_accepted_body(TEST_SEED, survey, mesh, must_be_weak=True)
    rng = np.random.default_rng([TEST_SEED, 1])

    assert len(accepted.draws) > 1
    assert [draw.body for draw in accepted.draws] == [
        draw_body(rng) for _ in accepted.draws
    ]
    assert [draw.outcome for draw in accepted.draws].count("accepted") == 1
    assert accepted.draws[-1].outcome == "accepted"
    assert accepted.draws[-1].body == accepted.body
    assert sum(accepted.outcome_counts.values()) == len(accepted.draws)
    for outcome, count in accepted.outcome_counts.items():
        assert count == sum(draw.outcome == outcome for draw in accepted.draws)


@pytest.mark.parametrize(
    ("base_seed", "needs_quota"),
    [
        (5000, False),  # one of the first four bodies is already weak
        (5020, True),  # none of the first four are, so the last one must be
    ],
)
def test_practice_bodies_include_a_weak_one(
    survey: gravity.survey.Survey,
    mesh: TensorMesh,
    base_seed: int,
    needs_quota: bool,
) -> None:
    bodies = draw_practice_bodies(base_seed, survey, mesh)
    peak_snrs = [body.peak_snr for body in bodies]

    assert len(bodies) == 5
    assert min(peak_snrs) >= 5.0
    assert min(peak_snrs) < 10.0
    assert (min(peak_snrs[:4]) >= 10.0) == needs_quota
    assert (bodies[4].outcome_counts["skipped_for_quota"] > 0) == needs_quota
    assert all(body.outcome_counts["skipped_for_quota"] == 0 for body in bodies[:4])


def test_make_dataset_adds_seeded_noise_to_clean_data(
    survey: gravity.survey.Survey, mesh: TensorMesh
) -> None:
    clean_gz, noisy_gz, rms_snr = make_dataset(TEST_BODY, survey, mesh, TEST_SEED)
    other_clean_gz, other_noisy_gz, _ = make_dataset(TEST_BODY, survey, mesh, 5001)

    # The noise uses the plain seed, at the 0.01 mGal noise level.
    expected_noise = np.random.default_rng(TEST_SEED).normal(0.0, 0.01, 289)
    assert np.allclose(noisy_gz - clean_gz, expected_noise, rtol=0.0, atol=1e-12)
    assert np.all(clean_gz < 0.0)
    assert rms_snr == pytest.approx(np.sqrt(np.mean(clean_gz**2)) / 0.01)

    # A new seed changes the noise but not the body.
    assert np.array_equal(clean_gz, other_clean_gz)
    assert not np.allclose(noisy_gz, other_noisy_gz)


def test_run_dataset_gives_both_methods_the_same_data_and_settings(
    survey: gravity.survey.Survey,
    mesh: TensorMesh,
    inversion_calls: list[tuple[Method, NDArray[np.float64], InversionSettings]],
) -> None:
    noisy_gz = np.arange(289, dtype=np.float64)
    settings = InversionSettings(max_irls_cycles=50)
    results = run_dataset(noisy_gz, survey, mesh, settings)

    assert [result.method for result in results] == ["l2", "irls"]
    assert [method for method, _, _ in inversion_calls] == ["l2", "irls"]
    for _, given_gz, given_settings in inversion_calls:
        assert np.array_equal(given_gz, noisy_gz)
        assert given_settings == settings


def test_practice_attempt_saves_every_run_with_its_settings(
    tmp_path: Path,
    inversion_calls: list[tuple[Method, NDArray[np.float64], InversionSettings]],
) -> None:
    settings = InversionSettings(max_irls_cycles=50, padding_cells=5)
    attempt_dir = run_practice_attempt("cycles_50", settings, tmp_path, TEST_SEED)

    assert attempt_dir == tmp_path / "cycles_50"
    assert len(inversion_calls) == 10
    names = [f"run_{run:03d}_{method}" for run in range(5) for method in ("l2", "irls")]
    expected_files = [
        f"{name}{suffix}" for name in names for suffix in (".json", ".npz")
    ]
    assert sorted(path.name for path in attempt_dir.iterdir()) == sorted(expected_files)

    for index, name in enumerate(names):
        record = json.loads((attempt_dir / f"{name}.json").read_text())
        arrays = np.load(attempt_dir / record["arrays_file"])
        seed = TEST_SEED + index // 2

        # Saving to JSON turns tuples into lists, so compare after the same round trip.
        assert record["settings"] == json.loads(json.dumps(asdict(settings)))
        assert record["attempt_name"] == "cycles_50"
        assert record["run_number"] == index // 2
        assert record["noise_seed"] == seed
        assert record["body_seed"] == [seed, 1]
        assert record["method"] == name[8:]
        assert record["irls_started"] == (name.endswith("irls") and index // 2 > 0)
        assert record["draws"][-1]["outcome"] == "accepted"
        assert record["draws"][-1]["body"] == record["body"]
        assert record["peak_snr"] == pytest.approx(
            np.abs(arrays["clean_gz_mgal"]).max() / 0.01
        )
        assert np.array_equal(arrays["noisy_gz_mgal"], inversion_calls[index][1])
        # 16 core cells across and 8 down, plus the 5 padding cells in the settings.
        assert arrays["model_gcc"].size == 26 * 26 * 13


def test_practice_attempt_never_overwrites_results(
    tmp_path: Path,
    inversion_calls: list[tuple[Method, NDArray[np.float64], InversionSettings]],
) -> None:
    old_result = tmp_path / "tutorial_settings" / "run_000_l2.json"
    old_result.parent.mkdir()
    old_result.write_text("old result")

    with pytest.raises(FileExistsError, match="Use a new attempt name"):
        run_practice_attempt(
            "tutorial_settings", InversionSettings(), tmp_path, TEST_SEED
        )
    assert old_result.read_text() == "old result"
    assert inversion_calls == []


def test_practice_attempt_saves_nothing_if_a_run_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_inversion(*args: object) -> InversionResult:
        raise RuntimeError("inversion failed")

    monkeypatch.setattr(run_experiment, "run_inversion", failing_inversion)

    with pytest.raises(RuntimeError, match="inversion failed"):
        run_practice_attempt("broken", InversionSettings(), tmp_path, TEST_SEED)
    assert not (tmp_path / "broken").exists()


def test_failed_save_leaves_nothing_and_can_be_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inversion_calls: list[tuple[Method, NDArray[np.float64], InversionSettings]],
) -> None:
    saved_paths: list[Path] = []

    # Fail partway through, after some files have already been written.
    def failing_save(path: Path, **arrays: NDArray[np.float64]) -> None:
        if len(saved_paths) == 3:
            raise OSError("disk full")
        saved_paths.append(path)

    with monkeypatch.context() as patch:
        patch.setattr(np, "savez_compressed", failing_save)
        with pytest.raises(OSError, match="disk full"):
            run_practice_attempt("retry", InversionSettings(), tmp_path, TEST_SEED)
    assert list(tmp_path.iterdir()) == []

    attempt_dir = run_practice_attempt(
        "retry", InversionSettings(), tmp_path, TEST_SEED
    )
    assert len(list(attempt_dir.iterdir())) == 20
    assert list(tmp_path.iterdir()) == [attempt_dir]


def test_first_practice_attempt_uses_the_default_settings() -> None:
    assert PRACTICE_ATTEMPTS["tutorial_settings"] == InversionSettings()
