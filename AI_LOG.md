# AI Log

A record of work done with AI coding assistants on this project: what was asked, what was changed, and how it was verified. Newest entries first.

## 2027-01-01 — First practice run (`tutorial_settings`)

- **Tool**: Claude Code
- **Request**: Check the first practice run.
- **Author**: Ran `tutorial_settings` on the 5 practice bodies.
- **Assistant**: Checked all 20 files. The bodies, draws and data match a fresh calculation from the seeds, L2 and IRLS share the same data and settings, and rerunning one IRLS inversion gave an identical model.
- **Tuning notes, not results**:
  - Every `misfit / noise` was between 0.96 and 1.02. IRLS turned sparse in all 5 runs, but stopped at the 25-cycle limit each time.
  - Counting the whole mesh, total mass was 1.05 to 2.37 times the true mass for L2, and 1.05 to 2.20 for IRLS. Counting only the 800 m x 800 m x 400 m core, it was 0.52 to 1.00 for L2 and 0.76 to 1.01 for IRLS. Much of the extra mass is in the padding cells.
  - Peak density was 1% to 23% of the true value for L2 and 3% to 29% for IRLS.
- **Still to decide**: Whether scores use the whole mesh or only the core. This must be fixed before tuning, and be the same for both methods.

## 2027-01-01 — Practice-body script (`run_experiment.py`)

- **Tool**: Claude Code
- **Request**: Work with the author on a script that draws the practice bodies, runs both methods and saves every run, then write its tests.
- **Author**:
  - Decided the body ranges, the SNR bands concern, the practice quota, the need for separate body and noise seeds, and the log of every draw.
  - Started `run_experiment.py`: the constants, `Body`, `draw_body` and `make_dataset`.
  - Specified the settings object, the settings snapshot in every JSON, and attempt folders that are never overwritten.
- **Assistant**:
  - Checked the body ranges with random draws, suggested the depth limits, and wrote the agreed rules into `AGENTS.md` with the author.
  - Fixed the author's first draft, including a generator created without a seed, which would have made every run different.
  - Wrote `draw_accepted_body`, `draw_practice_bodies`, `run_dataset`, `run_practice_attempt`, `main` and `InversionSettings`, which also holds the number of padding cells.
  - Wrote `tests/test_run_experiment.py` and the new settings tests in `tests/test_invert.py`, and updated `TESTS.md`.
  - Updated `README.md` with the new script, how bodies are chosen, and the body ranges.
- **Status**: No practice or hidden body has been drawn. All body draws in tests and trial runs used unrelated seeds of 5000 and up.
- **CodeRabbit review**: All three comments were valid and fixed by the assistant. A failed save no longer leaves half an attempt behind, the save test now covers an IRLS run that never turned sparse, and the seed statement above is more precise.
- **Verification**: Inversion results for one test body were identical before and after adding the settings object. A full trial attempt ran from start to finish in a temporary folder. Broke a copy of the script in six ways to confirm that the tests notice. `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2027-01-01 — Roles in the review workflow

- **Tool**: Claude Code
- **Request**: Write the author's workflow into `AGENTS.md`, and check the repo after the first pull request was merged.
- **Changes**:
  - The author defined who does what: the assistant creates branches, writes and checks code, and handles review comments; the author opens, reviews and merges every pull request.
  - The assistant added these steps to `AGENTS.md` and matched the summary in `CODING_GUIDELINES.md`.
  - After CodeRabbit's free review limit was reached on this pull request, the author decided to wait for its reviews only on major changes to `src/` and `tests/`. The assistant added this rule to `AGENTS.md`.
- **Verification**: Pull request 2 is merged, and its checks passed on GitHub (Linux). The author's `main` ruleset is active and requires a pull request, passing checks and resolved comments. `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2027-01-01 — CI checks and code review process

- **Tool**: Claude Code
- **Request**: Advise on adding CodeRabbit and a review step before code reaches `main`, explain how to set up GitHub Actions and CodeRabbit, and check the result.
- **Changes**:
  - The author decided to add the review process, and wrote the review rules in `AGENTS.md` and `CODING_GUIDELINES.md` from the assistant's suggestions. They apply to all work after `invert.py` (commit `f0f28da`).
  - The author added `.github/workflows/checks.yml`, which runs the tests, formatting, linting and type checks on every pull request, and `.coderabbit.yaml`. The assistant drafted both files.
- **Verification**: Confirmed that both config files are valid YAML. `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check` and `uv lock --check` pass locally. The workflow had not yet run on GitHub when this was written.

## 2027-01-01 — Tests for `invert.py`

- **Tool**: Claude Code
- **Request**: Verify the code, the new README limitation and any open notes, and add tests for `invert.py` that cover the main checks in `TESTS.md`.
- **Changes**:
  - The author added a limitation to `README.md` for the underestimated-noise runs. The assistant reworded it to say it is based on early trial runs, and updated the README to show that `invert.py` is built.
  - The assistant added `tests/test_invert.py`, listed its tests in `TESTS.md`, and ticked the checks they cover. Saving `irls_started` to run JSON files, and the sensitivity weighting comparison, are not built yet and stay unticked.
  - The author added a `pytest` filter to `pyproject.toml` for a harmless Numba warning about Python's hash method, which the project does not rely on.
- **Still open**: the questions listed under "Experiment settings decided before `invert.py`", and the settings to tune on the practice bodies (25-cycle limit, `alpha` values, `beta0_ratio`, `f_min_change`, padding).
- **Verification**: Broke a copy of `invert.py` in six ways to confirm that the tests catch unfair or wrong behaviour. `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2026-12-31 — First version of `invert.py`

- **Tool**: Claude Code
- **Request**: Review the author's `invert.py` template, explain how to change only the regularization between L2 and IRLS, and complete the code.
- **Changes**:
  - The author started `invert.py`: the 50 m inversion mesh, the `make_regularization` and `run_inversion` structure, and the first draft of the simulation setup. The author then asked the assistant to clarify the design and help fix and finish the code.
  - The author's fair-comparison notes (same mesh, data, bounds, optimizer, starting model and stopping rule) corrected the assistant's first draft, which gave L2 its own stopping rule.
  - The assistant completed `make_regularization` and `run_inversion`. Both methods now use the same `Sparse` regularization and stopping rule, and only the norms differ.
  - The assistant added input checks and an `InversionResult` that records `irls_started`, the stop reason and the misfit.
- **Checks** (trial runs on untuned settings, not project results):
  - L2 and IRLS reached an identical model at the end of their shared smooth stage for three test blocks.
  - A starting model of exactly 0 g/cc never moved off the lower bound, so the starting model is `1e-6`.
  - Total mass was often well above the true value for both methods, with some of it placed too deep. To look at during tuning, starting with the deep padding cells.
- **Author's review**: Confirmed `misfit_over_noise` as the RMS residual divided by the assumed noise, and that it should not be held to the `0.8–1.1` target in the underestimated-noise runs. The 25-cycle limit, `alpha` values, `beta0_ratio` and `f_min_change` must be settled on the practice bodies before the lock. Suggested trying 4 to 6 padding cells if runs are slow, and a test that the inversion mesh core has 50 m cells.
- **Changes after review**: The assistant simplified `_get_stop_reason`, added comments to the input checks, and fixed the assumed noise at `0.01 mGal` instead of taking it as an argument. Results for one test block were identical before and after.
- **Underestimated-noise finding**: The underestimated-noise test may not compare the methods. In trial no-body runs (3 seeds each at true noise of 0.015 and 0.02 mGal), neither method could fit the data to the assumed noise, so IRLS never entered its sparse stage and gave the same result as L2. All 6 datasets gave false alarms (peaks of 0.047 to 0.105 g/cc), with `misfit_over_noise` of 1.24 to 1.89. At the correct noise, all 3 seeds stayed below 0.01 g/cc for both methods.
- **Status**: Reviewed by the author. Tests were added in the next entry above.
- **Verification**: `uv run pytest -q` (existing tests only), `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

## 2026-12-31 — Shorter README and separate notebook observations

- **Tool**: Claude Code
- **Request**: Shorten the run instructions and the edge-sharpness limitation in `README.md`, and check all pending changes.
- **Changes**:
  - The author moved the tutorial observations from `README.md`, and the L2 vs IRLS table from `TESTS.md`, into the new `notebooks/OBSERVATIONS.md`, and removed a repeated SNR bullet and the "Reporting" and "Random seeds" settings rows from the README (both rules stay in `AGENTS.md`).
  - The assistant shortened the two README sections, and fixed headings and references between the files after the move.
- **Verification**: Confirmed the moved table is unchanged. `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`, `uv lock --check`.

## 2026-12-31 — Plain-language README

- **Tool**: Claude Code
- **Request**: Make `README.md` easy to follow for someone new to geophysics and to this project.
- **Changes**: The assistant rewrote the introduction and experiment design in plain language, added "Key Terms" and "How the Project Works" sections, and expanded "Layout". It moved the run instructions below the experiment design and replaced the results placeholder. The experiment rules and recorded numbers are unchanged.
- **Verification**: Compared the tutorial numbers with `TESTS.md` and the experiment settings with `AGENTS.md`.

## 2026-12-31 — Experiment settings decided before `invert.py`

- **Tool**: Claude Code
- **Request**: Review the author's new experiment settings in `AGENTS.md` and `README.md`, check the wording and that the documents agree, and add a short summary to the README.
- **Changes**:
  - The author set the SNR floor, SNR bands, RMS SNR, survey layout, body widths, seed scheme and noise levels, and added the edge-sharpness limitation.
  - The assistant reworded these for clarity, corrected "underestimated noise (`1.5x` and `2x` true noise)" to say that the true noise is larger than the assumed noise, added the settings table to `README.md`, and added planned checks to `TESTS.md`.
- **Checks** (planning numbers, not project results):
  - Sharp and gradual versions of 11 test bodies were compared over the whole survey. The total difference (root sum of squares over all receivers) was below 1 times the noise in every case, which supports the edge-sharpness limitation.
  - `add_gaussian_noise` with the same seed already gives the same noise pattern scaled to each noise level.
- **Open questions for the author** (deferred: the author will work on `invert.py` first and decide before `score.py`): the base seed, and run numbers for gradual-edge and no-body runs; how the 16 underestimated-noise runs divide into seeds and noise levels; body depth, density and position ranges; SNR band limits; what happens to a body that fails the SNR floor.

## 2026-12-31 — Signal-to-noise (SNR) planning notes and noise check fix

- **Tool**: Claude Code
- **Request**: Record the author's SNR note and what was found about it, and make `add_gaussian_noise` reject `nan` and infinite noise.
- **Status**: Decided; see the "Experiment settings" entry above. The author raised the SNR question after the forward simulation was working, to settle it before writing `invert.py`. Nothing below is implemented yet.
- **Author's note**: Record peak `|clean gz| / 0.01` for every synthetic. If the practice bodies land near 1 to 2, recovery scores measure noise luck, not regularization. Body size, depth and density ranges must give peaks comfortably above the noise before settings are locked. Report the ratio, and don't tune it away silently.
- **Findings** (planning numbers, not project results):
  - The tutorial's peak of about 0.019 mGal says little about this project, because its bodies are much smaller than the ones planned here.
  - Peak SNR for cubes centred under the survey, simulated with this repo's code (receivers 5 m high, 50 m apart, over 800 m x 800 m; noise `0.01 mGal`):

    | Cube width | Centre depth | 0.1 g/cc | 0.2 g/cc | 0.4 g/cc | 0.8 g/cc |
    | --- | --- | --- | --- | --- | --- |
    | 50 m | 100 m | 0.8 | 1.5 | 3.0 | 6.0 |
    | 50 m | 200 m | 0.2 | 0.4 | 0.8 | 1.6 |
    | 50 m | 300 m | 0.1 | 0.2 | 0.4 | 0.7 |
    | 100 m | 100 m | 5.8 | 11.5 | 23.0 | 46.1 |
    | 100 m | 200 m | 1.6 | 3.2 | 6.3 | 12.7 |
    | 100 m | 300 m | 0.7 | 1.4 | 2.9 | 5.7 |
    | 200 m | 100 m | 32.9 | 65.8 | 131.5 | 263.0 |
    | 200 m | 200 m | 12.0 | 24.1 | 48.2 | 96.3 |
    | 200 m | 300 m | 5.7 | 11.3 | 22.7 | 45.3 |

  - 50 m cubes are mostly too weak, and are only one inversion cell wide. 100 m cubes work when shallow or dense. 200 m cubes are above 5 at every setting tried.
  - Peak SNR is a cautious measure: the inversion uses every receiver, so a peak SNR of 2 is risky rather than hopeless.
  - Soft edges may not be recoverable: a 200 x 200 x 100 m body centred at 200 m depth has almost the same peak `gz` with 50 m gradual edges as with sharp ones (within 0.02%).
- **Assistant's suggestions, for the author to decide**:
  - Set a minimum peak SNR before running any inversion, and commit it with the locked settings. At least 5 was suggested; this is a judgement call, not a standard.
  - Apply the same rule to practice and hidden bodies using clean data only, and never drop a body after seeing how well it was recovered.
  - Cover a range of about 5 to 50, to show where trust in the result breaks down.
  - Save the peak SNR in every run JSON, and report it with the scores and the number of bodies the rule rejected.
  - Add a small `calculate_peak_snr(clean_gz, noise_mgal)` function with a test.
  - Describe the chosen rule under "Experiment Design" in `README.md`, and leave "Results" empty until the hidden test set has run.
- **Changes**: `add_gaussian_noise` now rejects `nan` and infinite noise, with two new test cases.
- **Verification**: `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyrefly check`.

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
