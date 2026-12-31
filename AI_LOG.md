# AI Log

A record of work done with AI coding assistants on this project: what was asked, what was changed, and how it was verified. Newest entries first.

## 2026-12-31 — Forward simulation, noise and physics tests

- **Tool**: Claude Code
- **Request**: Explain where to set the noise and its seed, give the seed a fixed default, and add tests for sign, no-body data, determinism and depth.
- **Changes**:
  - The author wrote `create_forward_simulation`. The assistant found that it needed a density map (`rhoMap`) to run and drafted `add_gaussian_noise`; the author added both.
  - The assistant fixed an undefined variable in `add_gaussian_noise`, added `DEFAULT_SEED`, and tidied the docstrings.
  - The assistant added nine tests, listed them in `TESTS.md`, and ticked the three physics invariant checks there.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`. Compared simulated `gz` for one block with choclo's exact prism formula.

## 2026-12-31 — Empty model and survey step check

- **Tool**: Claude Code
- **Request**: Review the new `create_empty_model` and its test, review the changes to `make_survey`, and add a test for its new step check.
- **Changes**:
  - The author added `create_empty_model` for the no-body false-alarm runs, with a test, and made `make_survey` reject ranges that are not a whole number of steps.
  - The assistant restored the `height_m <= 0` check, because the edited `height_m > 0` rejected every valid height. It also fixed a missing import and an undefined variable in the new test, and an error message typo.
  - The assistant added `test_make_survey_rejects_uneven_step` and listed both new tests in `TESTS.md`.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2026-12-31 — Inline comments to match updated guidelines

- **Tool**: Claude Code
- **Request**: Check the source code against the author's new inline comment rules in `CODING_GUIDELINES.md` and add comments where needed.
- **Changes**:
  - The author added the inline comment rules to `CODING_GUIDELINES.md` and mesh alignment notes to two docstrings.
  - The assistant added one-line comments to `make_synthetic.py` and `tests/test_make_synthetic.py`, shortened multi-line comments to one line, and removed two import comments. No code logic changed.
- **Verification**: Confirmed the parsed code is the same before and after, ignoring docstrings. `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2026-12-30 — Block and gradual-edge density models

- **Tool**: Claude Code
- **Request**: Review the block model code in `make_synthetic.py` and help implement the block and gradual-edge model functions.
- **Changes**:
  - The author started `create_block_model` and changed `generate_tensor_mesh` to return only the mesh.
  - The assistant completed `create_block_model`, added `create_gradual_model`, and moved the active cells into `get_active_cells`. A gradual body has the same total mass as a sharp block of the same size and density.
  - The author then simplified the functions, replacing a per-axis loop in `_validate_body` with a single depth check.
  - The assistant added `_validate_mass` to both models, because without the loop, bodies that did not fit the mesh cells were accepted with the wrong mass. It also moved the size, density and depth checks to the start of `create_block_model`.
  - The assistant added tests, updated the mesh tests to match, and listed them in `TESTS.md`.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`. Simulated both models once to confirm a dense body gives negative `gz`.

## 2026-12-30 — Forward mesh review and tests

- **Tool**: Claude Code
- **Request**: Review `generate_tensor_mesh` in `make_synthetic.py`, define its active cells without topography, and write its tests.
- **Changes**:
  - Marked every mesh cell active, because the ground is flat at the top of the mesh (`z = 0`), and returned the active cells with the mesh.
  - Removed a check on undefined size arguments and added the missing imports.
  - Added four mesh tests to `tests/test_make_synthetic.py` and listed them in `TESTS.md`.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2026-12-30 — Survey function review and tests

- **Tool**: Claude Code
- **Request**: Review `make_survey` in `make_synthetic.py`, write its tests, and fix the remaining failures.
- **Changes**:
  - The author wrote `make_survey` and, after review, fixed an undefined receiver list, a single height used for all receivers, a missing height check, and a return annotation that stopped the file importing. The author also removed the unused seed and imports.
  - The assistant fixed the two remaining bugs: `make_survey` rejected grids centred on zero, and it used the step size as the number of receivers. It also added type hints.
  - The assistant added `tests/test_make_synthetic.py` and listed its tests in `TESTS.md`.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2026-12-30 — Inversion notebook results cross-check

- **Tool**: Claude Code
- **Request**: Check that `TESTS.md` and `README.md` match the inversion notebook, review its warnings, and commit the notebook's IRLS run.
- **Changes**:
  - Committed the working notebook with its SimPEG 0.26.0 IRLS outputs; the committed copy still had the tutorial's saved 0.25.0 outputs in the IRLS half.
  - Widened the L2 re-run `phi_d` range in `TESTS.md` to 255 to 263 over six re-runs, and stated that half-peak centres are density-weighted.
- **Verification**: Compared the recorded values with the saved run and with three new re-runs of the notebook code outside the repo. The notebook's code is unchanged from the tutorial, and its warnings do not affect the results.

## 2026-12-29 — IRLS inversion notebook check

- **Tool**: Claude Code
- **Request**: Verify the IRLS half of the inversion notebook and update `TESTS.md`.
- **Changes**: Recorded the IRLS check (pass) and a report-only L2 vs IRLS table in `TESTS.md`, with the reasons the tutorial comparison is not fair.
- **Verification**: Compared the saved run's log and plots with the tutorial's saved outputs. Re-ran the notebook code outside the repo three times to measure both recovered models against the true model.

## 2026-12-29 — L2 inversion notebook check

- **Tool**: Claude Code
- **Request**: Verify the first half (L2) of the inversion notebook against expected outputs and record pass/fail and results.
- **Changes**:
  - Recorded the L2 check in `TESTS.md`: pass, with recovered depth too shallow and density too low.
  - Ignored downloaded and generated data folders in `notebooks/working/` in `.gitignore`.
  - Shortened local file paths in the working notebook's saved outputs to remove personal information.
- **Verification**: Compared the saved run's misfit, iterations and plots with the tutorial's saved outputs. Re-ran the L2 cells outside the repo three times to measure the recovered bodies against the true model. The IRLS half has not been run or checked.

## 2026-12-29 — Forward notebook sign check

- **Tool**: Claude Code
- **Request**: Check the forward simulation notebook results against the sign convention, record min/max values, and ignore its generated data files.
- **Changes**:
  - Recorded the sign check and min/max `gz` values in `TESTS.md`.
  - Added `notebooks/working/fwd_gravity_anomaly_3d_outputs/` to `.gitignore`.
  - Excluded `notebooks/working/` from `ruff` in `pyproject.toml`: the working copies keep the tutorials' original code style.
- **Verification**: Re-ran the notebook code outside the repo; both output files matched the saved ones byte for byte. Simulated each body separately to confirm its sign.

## 2026-12-28 — Repository hygiene

- **Tool**: Claude Code
- **Request**: Fix setup gaps found while reviewing `AGENTS.md` and `CODING_GUIDELINES.md`.
- **Changes**:
  - Added `tests/test_package.py` (smoke test) so `uv run pytest -q` collects at least one test.
  - Filled in `TESTS.md` with implemented tests and planned milestone checks.
  - Created this `AI_LOG.md`.
  - Added `.env` to `.gitignore` (for the Gemini API key).
  - Removed the personal email from `authors` in `pyproject.toml`.
  - Scoped `ruff` and `pyrefly` to project code in `pyproject.toml`: excluded the three unmodified SimPEG tutorial notebooks, which had 15 lint errors and 1 type error before this change.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.
