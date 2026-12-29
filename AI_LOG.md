# AI Log

A record of work done with AI coding assistants on this project: what was asked, what was changed, and how it was verified. Newest entries first.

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
