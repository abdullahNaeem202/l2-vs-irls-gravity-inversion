# L2-vs-IRLS Gravity Inversion (SimPEG)

Rocks that are denser than their surroundings pull slightly harder on a gravity meter at the surface. **Gravity inversion** works backwards from those surface readings to estimate what is buried below: a 3D model of underground density.

The catch is that many different underground models fit the same readings equally well. A small, dense body can look almost the same from the surface as a larger, less dense one. To choose between them, an inversion needs an extra preference for what the ground should look like, called **regularization**. This project compares two common choices:

- **Smooth (L2)** prefers density that changes gradually, so a sharp-edged body tends to come out blurred.
- **Sparse (IRLS)** prefers compact, blocky bodies with little density elsewhere. IRLS stands for Iteratively Reweighted Least Squares.

Everything here uses synthetic (computer-made) data. Because we create the buried body ourselves, we know the right answer and can measure how close each method gets. The inversions use [SimPEG](https://simpeg.xyz/), an open-source geophysics library.

## Project Question

When a gravity inversion shows a buried target, how far can an analyst trust its depth, size, and density? And does sparse (IRLS) regularization recover more accurate models than standard smooth (L2) regularization, without creating more false alarms?

A **false alarm** is when an inversion shows a body that isn't really there.

## Key Terms

| Term | Meaning |
| --- | --- |
| **Density (`g/cc`)** | Grams per cubic centimetre. Here it always means how much denser a body is than the rock around it |
| **`gz` (`mGal`)** | The vertical part of the gravity signal, measured in milligals. 1 mGal is about a millionth of Earth's gravity. Upward is positive in this project, so a dense body gives **negative** `gz` |
| **Forward simulation** | Calculating the surface readings that a known underground model would produce |
| **Inversion** | The reverse: estimating the underground model from the surface readings |
| **Mesh and cells** | The ground is split into 3D blocks called cells, and each cell has one density value |
| **Noise** | Small random errors in the readings. A noise of `0.01 mGal` is the typical size of an error (the standard deviation), not the maximum |
| **Signal-to-noise ratio (SNR)** | How strong the body's signal is compared with the noise. Peak SNR uses the single strongest reading, and RMS SNR uses a typical (root-mean-square) reading over the whole survey |

## How the Project Works

1. **Make the data** (`make_synthetic.py`, built): place a body of known size, depth, and density underground, simulate the surface readings, and add random noise.
2. **Invert the data** (`invert.py`, built but not yet tuned): run L2 and IRLS on exactly the same readings and save every run.
3. **Score the results** (`score.py`, planned): compare each recovered body with the true one on depth, size, density, and position, and count the false alarms.
4. **Explain the results** (planned): use a language model to write readable summaries of saved runs. All reported numbers come from the Python code, never from the language model.

## Experiment Design

For a fair comparison, switching methods changes **only** the regularization. Both methods share the same data, mesh, assumed noise, starting model, solver, and allowed density range.

- **Two cell sizes**: Data will be simulated on fine `25 m` cells but inverted on coarser `50 m` cells. Using the same mesh for both would make the problem unrealistically easy.
- **Settings locked before testing**: Settings will be tuned on 5 practice bodies only, then locked in a commit. The hidden test set, which plays no part in the tuning, will then be run **once**.
- **Hidden test set**: 20 sharp-edged blocks and 10 bodies whose density fades out gradually at the edges.
- **False-alarm tests**: 46 datasets with no buried body at all. In 30 of them, the inversion is told the correct noise level (`0.01 mGal`). In the other 16, the real noise is `1.5x` or `2x` larger than the inversion assumes. Any recovered density above `0.01 g/cc` counts as a false alarm.
- **Check that IRLS really ran**: IRLS starts with a smooth L2 stage before switching to its sparse stage. Every saved run will record whether that switch happened (`irls_started`), so an L2 result is never mistaken for an IRLS one.

### Experimental Settings at a Glance

These settings are fixed before the hidden test set is run. The full rules are in `AGENTS.md`, and the planning numbers behind them are in `AI_LOG.md`.

| Setting | Value | Why |
| --- | --- | --- |
| **Survey** | 800 m x 800 m, with a reading every 50 m, 5 m above ground (289 readings) | Signal strength depends on the layout, so it stays the same for every run |
| **Assumed noise** | `0.01 mGal` in every inversion | Both methods are told the same thing about the data |
| **Minimum signal** | Peak SNR of at least 5 | With a weaker signal, scores could reflect luck with the noise rather than the method |
| **Body width** | 100 m to 200 m | 50 m bodies were mostly too weak to pass the minimum signal rule |
| **Underestimated noise** | Real noise of `0.015` and `0.02 mGal`, while the inversion still assumes `0.01 mGal` | Tests whether noisier data than expected creates false bodies |

## How to Run the Project

Clone this repository and enter the project directory:

```bash
git clone https://github.com/abdullahNaeem202/l2-vs-irls-gravity-inversion.git
cd l2-vs-irls-gravity-inversion
```

Install dependencies with [`uv`](https://docs.astral.sh/uv/), a Python package manager:

```bash
uv sync
```

Run the tests (`TESTS.md` lists the other checks to run before committing changes):

```bash
uv run pytest -q
```

Launch the exploration notebooks in `notebooks/`:

```bash
uv run jupyter lab
```

## Layout

- **`src/l2_vs_irls_gravity_inversion/`** - The project's code. So far this is `make_synthetic.py`, which creates the synthetic data, and `invert.py`, which runs the L2 and IRLS inversions.
- **`tests/`** - Automated checks that must pass before results are trusted.
- **`notebooks/`** - SimPEG tutorial notebooks used for learning. My own runs of them are in `working/`, and my notes are in `OBSERVATIONS.md`.
- **`TESTS.md`** - What each test checks, and which checks are still to come.
- **`AGENTS.md`** and **`CODING_GUIDELINES.md`** - The full experiment rules and the code style.
- **`AI_LOG.md`** - A record of work done with AI coding assistants.

## Results

No results yet: the inversion runs have not started.

I first worked through SimPEG's tutorial notebooks to get a sense of how the method works. My notes and notable findings are in `notebooks/OBSERVATIONS.md` and are **not** project results.

## Limitations

- **Synthetic data only**: Results come from simple, computer-made bodies, not field surveys. Real ground is more complicated.
- **Surface gravity only**: The size of the errors found here does not carry over directly to other geophysical methods, such as gravity gradiometry, magnetics, or muon tomography.
- **Edge sharpness is hard to recover**: At this noise level, sharp and gradual edges can give almost identical surface readings. If IRLS shows sharper edges than L2 on a gradual body, that comes from its preference for blocky shapes, not from the data, so read edge-dependent scores such as width with care.
- **Underestimated noise runs may not separate the methods**: In early trial runs with real noise 1.5x and 2x larger than assumed, neither method could fit the data. IRLS never reached its sparse stage, so it gave the same model as L2, and both showed false alarms. These runs show what happens when noise is underestimated, not which method handles it better.
