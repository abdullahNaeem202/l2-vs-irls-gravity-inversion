# AGENTS.md

Guidance for AI coding agents working on `l2-vs-irls-gravity-inversion`. Read through `CODING_GUIDELINES.md` before writing any code. Before committing, ensure `uv run pytest -q`, `uv run ruff format --check .`, `uv run ruff check .`, and `uv run pyrefly check` pass, and update `TESTS.md` as milestone checks are implemented.

## What This Project Is

This project does a deep dive into understanding the effects of using L2 and IRLS (Iteratively Reweighted Least Squares) norm regularization in gravity inversion applications.
The main project question is: "When a gravity inversion shows a buried target, how far can we trust the depth, size, and density — and does sparse regularization (IRLS) fix smooth (L2) bias without increasing false alarms?"

## Environment and Dependencies

- **Python**: `3.12` (version is pinned in `.python-version`); do not downgrade versions.
- **Runtime dependencies**:
  - `simpeg>=0.26.0`
  - `choclo>=0.5.0`
  - `numba<0.62` (pinned `<0.62`: `llvmlite` 0.50 had no wheel for macOS 26 on arm64 on this machine and source build failed)
  - `jupyterlab>=4.7.0`
  - `plotly>=7.3.0`
  - `pytest>=9.2.0`
- **Dev dependencies** (`[dependency-groups] dev`):
  - `ruff` (linting and formatting)
  - `pyrefly` (static type checking)
- **Dependency hygiene**: Always add runtime packages with `uv add <package>` and dev tools with `uv add --dev <package>` (never use `pip` or `conda`). Commit `pyproject.toml` and `uv.lock` together. A fresh clone of this repository and `uv sync` must reproduce all figures and pass tests.

## Hard Rules for a Fair L2 vs IRLS Comparison

- **Scope**: 3D surface gravity (`gz` component only) using `Simulation3DIntegral` with `engine="choclo"`. Do not add gradiometry, other geophysical methods, or joint/PGI inversion.
- **Conventions**: Z is positive upward, so a dense body produces a **negative** `gz` anomaly. Model units: `g/cc`; data units: `mGal`.
- **Fair comparison**: Switching between L2 and IRLS must change **only** the regularization. Both methods must share the exact same data, mesh, assumed noise (`0.01 mGal`), starting/reference model, optimizer (`ProjectedGNCG`), and bounds (`0` to `1.0 g/cc`).
  - Do **not** copy the tutorial notebooks' L2→IRLS switches (switching tensor→tree mesh, reassigning uncertainties, leaving L2 unbounded while bounding IRLS, or changing optimizers).
- **Silent IRLS failure guard**: Record an `irls_started` boolean on every run JSON (whether IRLS entered its sparse stage, e.g. `"Reached starting chifact with l2-norm regularization: Start IRLS steps..."`). Never compare L2 against an IRLS run that silently never left L2.
- **Depth-weighting comparison**: Compare sensitivity weighting on vs. off by removing `UpdateSensitivityWeights` from this project's own setup. Do **not** copy the `[0, 2, 2, 2]` IRLS norms from `weighting_strategies.ipynb`; keep `[0, 1, 1, 1]`.

## Project Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                          PHYSICS PIPELINE                               │
│                                                                         │
│  ┌──────────────────────┐        ┌───────────────────────────────────┐  │
│  │  make_synthetic.py   │        │             invert.py             │  │
│  │  (25 m forward mesh) │───────▶│  (50 m mesh, ProjectedGNCG,       │  │
│  │  • 5 practice bodies │  gz    │   0–1.0 g/cc, 0.01 mGal noise)    │  │
│  │  • 20 hidden blocks  │ (mGal) │  Runs BOTH methods per dataset:   │  │
│  │  • 10 gradual-edge   │        │   ├── L2 (smooth)                 │  │
│  │  • 46 no-body cases  │        │   └── IRLS (sparse, [0,1,1,1])    │  │
│  └──────────────────────┘        └─────────────────┬─────────────────┘  │
│                                                    │                    │
│                                                    ▼                    │
│                                  ┌───────────────────────────────────┐  │
│                                  │       Saved Run JSON Files        │  │
│                                  │  (model metrics + irls_started)   │  │
│                                  └────────┬────────────────┬─────────┘  │
│                                           │                │            │
│                                           ▼                │            │
│  ┌─────────────────────────────────────────────┐           │            │
│  │                  score.py                   │           │            │
│  │  depth, width, peak density, excess mass,   │           │            │
│  │  centre, misfit/noise, overshoot, false     │           │            │
│  │  alarms ──▶ Side-by-Side & 3D Plotly Figs   │           │            │
│  │         ──▶ README.md (repo results only)   │           │            │
│  └─────────────────────────────────────────────┘           │            │
└────────────────────────────────────────────────────────────┼────────────┘
                                                             │ read-only
                                                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   LLM LAYER (Gemini API, single wrapper)                │
│         Never touches physics or computes/invents reported numbers      │
│                                                                         │
│  ┌───────────────────┐   ┌────────────────────────┐   ┌──────────────┐  │
│  │    report.py      │   │      run_tools.py      │   │  RAG (later) │  │
│  │  Single-run brief │   │  • get_run             │   │  SimPEG docs │  │
│  │  (Python inserts  │   │  • compare_runs        │   │  Chroma +    │  │
│  │   all numbers)    │   │    (L2 vs IRLS)        │   │  bge-small   │  │
│  └───────────────────┘   └────────────────────────┘   └──────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

## Experiment Design & Locking

- **Discretization**: Simulate forward data on `25 m` cells; invert on `50 m` cells.
- **Lock before testing**: Tune settings only on the 5 practice bodies, commit the locked settings, and then run the hidden set **once**. Lock the survey geometry together with these settings, because SNR depends on receiver spacing and height. Report notable results alongside the SNR floor.
- **Hidden test set**: 20 blocks + 10 gradual-edge bodies. Run both L2 and IRLS on every dataset and save every run as JSON.
- **False-alarm tests**: 30 no-body runs at correct noise (`0.01 mGal`) and 16 no-body runs with underestimated noise (true noise `1.5x` and `2x` the assumed `0.01 mGal`). A false alarm is any no-body run with recovered peak density `> 0.01 g/cc`.
- **Signal-to-Noise Ratio (SNR) Rule**: Every body must have a peak SNR of at least 5, where peak SNR = `max|clean gz| / 0.01 mGal`. Apply this floor **identically** to practice and hidden bodies, before any inversion, and record the peak SNR in every run JSON. No-body runs are exempt because their clean `gz` is zero. The floor is based on the planning numbers in `AI_LOG.md`: 50 m cubes were mostly below it, 100 m cubes passed only when shallow or dense, and 200 m cubes always passed. Body widths will therefore range from 100 m to 200 m. 
- **Body Ranges**: Draw practice and hidden bodies from the **same ranges**: each side 100m - 200m wide, centre depth of 100 - 300m, density of 0.2 - 0.8 g/cc, and horizontal centre within +- 75m in x and y. The top must be at least 50 m deep and the bottom must be at most 350 m deep, so gradual edges fit. Sides are 100, 150, or 200 m and centres are multiples of 25 m in x, y, and depth, so faces line up with the 25 m cells. 
- **SNR Bands**: Report scores in SNR bands. Part of the project question is "how far can we trust...", so showing where trust breaks down as SNR falls is a notable result.  
- **Body Generation**: Never hand-pick or type in a body. Every practice and hidden body is drawn by the same seeded generator from the ranges above, with separate run numbers for each set.
- **Practice Quota**: At least one of the 5 practice bodies must be weak, meaning a peak SNR of at least 5 and below 10, so that tuning includes a hard case. Runs 0–3 each use their first accepted body. If one of those is weak, run 4 also uses its first accepted body. If none are, run 4 skips accepted bodies, in draw order, until it reaches a weak one. This rule was fixed before any practice body was drawn. Hidden bodies have no quota.
- **Rejection Decision**: Decided on clean data before any inversion. Reject a body only if it breaks the top or bottom limits, or if its peak SNR is below 5, never because its recovery looks bad. The only other reason to pass over a body is the practice quota. Replace it with the **next draw** from the same seeded generator, not a hand-picked or adjusted body. **Record every draw in order** in each run JSON, with its peak SNR (if it was simulated) and one outcome: accepted, top too shallow, bottom too deep, SNR below 5, or skipped for quota. Also record the count of each outcome and the final body. 
- **RMS SNR**: Record `||clean gz|| / (0.01 * sqrt(N))` in every run JSON alongside peak SNR, where `N` is the number of receivers (289 for the survey below).
- **Survey Layout**: Use an 800 m x 800 m survey area with 50 m receiver spacing and 5 m receiver height, locked with the settings. The SNR floor was chosen using this geometry, so changing the geometry means checking the floor again.
- **Experimental Seeds**: The base seed is decided as `737`. Each dataset's seed is `base + run_number`, where `run_number` is 0–4 for practice bodies and starts at 100 for hidden bodies. Noise uses `default_rng(seed)` and body draws use `default_rng([seed, 1])`, so changing one never shifts the other. Record both in every run JSON. L2 and IRLS always use the same dataset for the same body.
- **Noise Levels**: For the underestimated-noise test, generate one standard-normal noise realization per seed and scale it to true noise of 0.01, 0.015, and 0.02 mGal. The inversion assumes 0.01 mGal in all cases.

## Scoring & Reporting Honesty

- Compute depth error, width, peak density, total excess mass, horizontal centre, and `misfit / noise` identically for both methods, and explicitly report IRLS density overshoot (`> 100%` true density).
- **Provisional targets**:
  - Total mass within 25% (≥18/20 blocks, both methods)
  - Horizontal centre within 25 m (≥18/20 blocks, both methods)
  - `misfit / noise` in `0.8–1.1` (≥18/20 blocks, both methods)
  - IRLS depth closer than L2 (≥15/20 blocks)
  - False alarms at correct noise: no worse for IRLS than L2
  - Peak density, width, and overshoot: report-only
- **No fabricated or borrowed results**: All numbers in `README.md` must come from this repo's own runs. Never cite planning/trial numbers as results. Report failures honestly — a clear "no" is still an answer.

## LLM Layer Rules

- **Minimal stack**: Use Google's Gemini API (`google-genai`, free tier) with plain Python functions. Do **not** introduce agent frameworks, fine-tuning, a web UI, or MCP.
- **Build order**: (1) `report.py` (single-run report), (2) `run_tools.py` (`get_run`, `compare_runs`), (3) 10-question tool evaluation, (4) RAG over SimPEG user tutorials (fixed commit) + v0.26.0 user guide using Chroma + `bge-small-en-v1.5` (30 retrieval + 5 "don't know" questions).
- **Separation of concerns**: The LLM never touches physics or computes/invents reported numbers; Python code computes and inserts all numbers.
- **Provider isolation**: Keep LLM API calls behind one small wrapper function so switching providers touches only one file.
- **Data & keys**: Send only project data to the API. Store API keys in `.env` (gitignored). Save evaluation outputs in the repo so readers can inspect them without an API key.

## Verification and Workflow

- **Privacy**: Do not store any personal or private information anywhere in the repository.
- **Required documents**: Keep `CODING_GUIDELINES.md`, `TESTS.md`, and `AI_LOG.md` up to date at all times.
- **Commands**:
  - `uv sync` — reproduce the environment on a fresh clone
  - `uv run ruff format --check .` — check formatting
  - `uv run ruff check .` — run linter
  - `uv run pyrefly check` — run static type checker
  - `uv run pytest -q` — run the test suite
  - `uv run jupyter lab` — launch notebooks

## Code Reviews 

- **Workflow for every change**:
  1. The author says what to build.
  2. The AI assistant creates a branch from the latest `main`.
  3. The assistant writes the code and tests, or fixes the author's code. The author may also add code to the branch, so pull before each round of work and never overwrite the author's changes.
  4. The assistant runs all the checks, updates `TESTS.md` and `AI_LOG.md`, and pushes the branch.
  5. **The author opens the pull request.** GitHub Actions and `CodeRabbit` then run by themselves.
  6. The assistant reads the comments, fixes the valid ones, and explains any it would skip. Anything touching physics, fair-comparison rules, or locked settings goes to the author first.
  7. **The author reviews, makes the final decision, and merges.** The assistant never opens or merges a pull request.
- **DO NOT** push code directly to `main`. Instead work on a branch and open a pull request. Branch names should concretely and efficiently describe the main task that was completed (eg. `inversion-l2-irls`). 
- Merge **only** when all 4 checks pass and every `CodeRabbit` comment is fixed or answered. 
- **When to wait for `CodeRabbit`**: Its free reviews are limited, so wait for one only on major changes to `src/` or `tests/` (such as scoring or the practice-body runs), and always on the commit that locks the settings. Small fixes and documentation-only pull requests can be merged once the checks pass.
  - If the limit is reached on a major change, wait for it to reset, then comment `@coderabbitai review`.
  - The assistant says whether a change is major when it pushes the branch, and pushes review fixes together to use fewer reviews.
- Treat the comments made by `CodeRabbit` as suggestions. **The author should always make the final decision and the rules laid out in this file win any conflict**. 
- **DO NOT** change physics, fair-comparison rules, or locked settings just because a review comment mentions it. flag it to the author first. 
- The commit that locks the settings must be reviewed and merged before the hidden set is run. 
- **NOTE**: These rules apply to all work after `invert.py` (commit `f0f28da`), up to the finish of release 1 and for future work. 

