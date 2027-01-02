# Coding Guidelines

How code should be written and structured throughout this project. The goal is to have code that reads well, type-checks cleanly, and maintains a consistent style on someone else's editor.

## Formatting and Linting

- Use `ruff` for both formatting and linting across `src/` and `tests/`.
- Run `uv run ruff format .` and `uv run ruff check .` before committing; keep zero lint errors and no unformatted diffs.

## Naming

- Use `snake_case` for local variables, functions, fields
- Use `PascalCase` for classes and types
- Use `UPPER_SNAKE_CASE` for constants
- Function names should say what the function does and returns, e.g., `calculate_gradient` or `run_simulation`, `is_/has_` for booleans.

## Inline Comments 
- Write short # comments inside function bodies, in the same way a teammate would leave read notes for someone else working on the same project. Someone new to Python or the physics interpretation of simPEG should be able to skim the comments and follow along with the code. 
- Put a **one-line** comment above any line or block of code that is not obvious from the code itself: this could be a formula, magic value, units, workarounds/ordering requirements. 
- Put a **one-line** summary above groups of lines that do one step together and are grouped. 
- Keep the length of each comment to one line in plain English, and say specifically *why* or *what this step is for*, in the same way a person would talk, not the way a spec or a textbook would read. 
- Do not include multi-line paragraph comments, and ASCII diagrams in code. If the explanation needs more than one line, it belongs in `AGENTS.md` (not in the source code). 
- Do not verbosely explain code that already reads itself clearly or put a comment on every single line of code. 

## Type Annotations

- Annotate all function parameters and return types in `src/` (including return type `-> None`). Skip redundant annotations on obvious local variables.
- Use built-in annotation syntax from Python 3.12, e.g. `list[str]` not `List[str]`, and `X | None` not `Optional[X]`.
- Use `Literal[...]` for fixed string options (e.g., `method: Literal["l2", "irls"]`) so invalid values are caught at type-check time.
- Avoid `Any` in your own code. When interacting with untyped SimPEG objects, isolate them behind thin typed wrappers or use a narrow, commented `# pyrefly: ignore[...]` rather than disabling checks file-wide.
- Run `uv run pyrefly check` and keep `src/` passing with zero errors before committing.

## Errors and Results

- Fail fast on invalid inputs: validate parameters (e.g., positive noise floor, valid density bounds, non-empty arrays, supported regularization method) and raise specific built-in exceptions (`ValueError`, `FileNotFoundError`, `TypeError`) with clear messages.
- Never silently swallow exceptions with bare `except:` or `except Exception: pass`. If an inversion or API call fails, either let it raise or record the error explicitly.
- Never return `None` to hide a failed computation or silent fallback. Return a typed result object (e.g., `@dataclass`) that captures status and diagnostic flags explicitly—such as `irls_started: bool` and final `misfit / noise`—so downstream code cannot mistake an unstarted IRLS run for a valid sparse inversion.
- Keep units (`g/cc`, `mGal`, `m`) and sign conventions explicit in field names or docstrings (e.g., `noise_mgal`, `peak_density_gcc`, `depth_error_pct`) so results are unambiguous when serialized to JSON.
- Separate computation from I/O: physics and scoring functions should return data structures rather than printing or writing files directly, making them easy to test and reuse.

## Tests

- Place all tests in `tests/` using `pytest`, mirroring the module names in `src/` (e.g., `src/.../invert.py` → `tests/test_invert.py`).
- Test physics invariants and fair-test rules from `AGENTS.md` first, not just happy paths:
  - Sign convention: a dense body produces a negative `gz` anomaly.
  - Fair comparison: L2 and IRLS share identical data, mesh, noise, starting model, optimizer, and bounds—only regularization differs.
  - Silent failure guard: `irls_started` is recorded accurately on every IRLS run.
  - Scoring symmetry: depth, width, peak density, excess mass, horizontal centre, and `misfit / noise` are computed identically for both methods.
- Make synthetic data and tests deterministic: always pass an explicit random seed (e.g., `np.random.default_rng(seed)`) when generating noise so a fresh clone reproduces identical results.
- Use `pytest.approx` or `np.allclose` for floating-point comparisons, never exact `==`.
- Keep unit tests fast (small meshes or mocked I/O) so `uv run pytest -q` runs in seconds; mark slow end-to-end inversion tests with `@pytest.mark.slow` if needed.
- Every bug fix or new feature should add or update a test, and `uv run pytest -q` must pass (with `TESTS.md` updated as milestones are completed) before committing.
- tests are typed code too: use `assert()` to narrow optional types rather than adding `# pyrefly: ignore` comments.

## Pull Requests and Code Review

The author will be using `CodeRabbit` for code review in this project. This means that the full workflow will be as follows: 

`Author's request -> assistant's branch, code and tests -> author opens the PR -> GitHub Actions and CodeRabbit -> assistant fixes or explains -> author decides and merges`

The full steps are under "Code Reviews" in `AGENTS.md`.

- keep each PR small and to one change, say exactly what changed, why the change was needed, and how it was verified. 
- Read your own diff before asking for a review. 
- *Fixes*: The AI assistant can fix a review comment made by `CodeRabbit` or mention to the author the reason for not implementing it. Never ignore any fixes silently. 
- Add a test when a review (`CodeRabbit` or author) finds a real bug. 

## Sources

- [PEP 8 — Style Guide for Python Code](https://peps.python.org/pep-0008/) (python.org)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) (Google)
- [Python `typing` Documentation (PEPs 484, 585, 604)](https://docs.python.org/3/library/typing.html) (python.org)
- [Ruff Documentation](https://docs.astral.sh/ruff/) (Astral)
- [Pyrefly Documentation](https://pyrefly.org/en/docs/) (Meta)
- [NumPy Typing (`numpy.typing`)](https://numpy.org/doc/stable/reference/typing.html) (NumPy)
- [NumPy Random Generator](https://numpy.org/doc/stable/reference/random/generator.html) (NumPy)
- [pytest Documentation](https://docs.pytest.org/en/stable/) (pytest)
- [SimPEG Documentation](https://docs.simpeg.xyz/) (SimPEG)
- [SimPEG User Tutorials](https://simpeg.xyz/user-tutorials/) (SimPEG)
- [CodeRabbit](https://www.coderabbit.ai)
