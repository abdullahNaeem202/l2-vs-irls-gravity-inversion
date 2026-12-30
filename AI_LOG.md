# AI Log

A record of work done with AI coding assistants on this project: what was asked, what was changed, and how it was verified. Newest entries first.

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
