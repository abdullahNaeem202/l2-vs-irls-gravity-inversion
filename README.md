# L2-vs-IRLS Gravity Inversion (SimPEG)

A gravity inversion on a synthetic dataset turns surface gravity readings into a 3D density model. Many 3D Density models fit the same readings but may differ in recovered depth, size, and density due to differences in regularization.

- **Smooth (L2) Regularization** prefers gradual changes, so sharp bodies can be recovered as blurred versions of the actual target.
- **Sparse (IRLS) Regularization** prefers compact and blocky bodies.

## Project Question 

When a gravity inversion shows a buried target, how far can an analyst trust its depth, size, and density - and does sparse (Iteratively Re-weighted Least Squares) regularization help recover more accurate models than standard L2 regularization without increasing false alarms?

## How to Run the Analysis 

Clone this repository and enter the project directory: 

```bash 
git clone https://github.com/abdullahNaeem202/l2-vs-irls-gravity-inversion.git
cd l2-vs-irls-gravity-inversion
```

Install dependencies with `uv`:

```bash
uv sync 
```

Run tests, formatting, linting, and type checks: 

```bash
uv run pytest -q
uv run ruff format --check .
uv run ruff check . 
uv run pyrefly check 
```

Launch the exploration notebooks included in `notebooks/`

```bash
uv run jupyter lab 
```

## Experiment Design 

In order to keep the comparison between L2 and IRLS regularization fair, switching methods will change **only** the regularization. Both methods will share the exact same synthetic data, inversion mesh, assumed noise, starting/reference model, optimizer, and density bounds. 

- **Discretization**: Forward data will be simulated on `25m` cells and inverted on `50m` cells. 
- **Locked Settings**: Hyperparameters will be tuned on 5 practice bodies and locked in a commit before running the hidden test set **once**. 
- **Full Test Suite**: L2 and IRLS will be tested on 20 hidden synthetic bodies and 10 gradual-edge bodies. There will also be 46 no-body false alarm runs, consisting of 30 at correct noise (`0.01 mGal`) and 16 with underestimated noise (`1.5x` and `2x` true noise). A false alarm is any no-body run with a peak density of `> 0.01 g/cc`. 
- **Silent IRLS Guard**: Every run JSON will record `irls_started` so IRLS runs that never leave the L2 stage are explicitly flagged. 

## Layout 

- **notebooks/** - simPEG Exploration notebooks (references, working copies with results alongside them in `working/`)
- **tests/** - Checks that must pass before results are trusted - check `TESTS.md` for tracked and completed tests. 


## Results 

[placeholder]

## Limitations 

- **Synthetic data only**: Results measure regularization bias on controlled 3D surface gravity (`gz`) models with simple geometries, not field survey data.
- **Method-specific**: Error magnitudes from surface gravity do not transfer directly to other geophysical methods (e.g., gradiometry, magnetics, or muon tomography).
