# Tests

The test suite and milestone checks for this project. Run everything with:

```bash
uv run pytest -q
uv run ruff format --check .
uv run ruff check .
uv run pyrefly check
```

All four must pass before committing (see `AGENTS.md`).

## Implemented

| Test file | Test | What it checks |
| --- | --- | --- |
| `tests/test_package.py` | `test_package_imports` | Package imports and exposes `main` (skeleton smoke test) |
| `tests/test_make_synthetic.py` | `test_make_survey_places_receivers_at_requested_spacing` | Receiver x and y positions match the requested limits and step sizes |
| `tests/test_make_synthetic.py` | `test_make_survey_has_one_receiver_per_grid_point` | Receiver count matches the grid, with no repeated locations |
| `tests/test_make_synthetic.py` | `test_make_survey_puts_all_receivers_at_positive_height` | Every receiver sits at `z = +height_m` (Z positive upward) |
| `tests/test_make_synthetic.py` | `test_make_survey_measures_only_gz` | The survey records the `gz` component only |
| `tests/test_make_synthetic.py` | `test_make_survey_rejects_invalid_input` | Reversed or empty limits and non-positive steps or height raise `ValueError` |
| `tests/test_make_synthetic.py` | `test_make_survey_rejects_uneven_step` | An x or y range that is not a whole number of steps raises `ValueError` |
| `tests/test_make_synthetic.py` | `test_generate_tensor_mesh_has_25_m_cells_throughout_core` | Core cells are 25 m across 800 m x 800 m and down to 400 m depth |
| `tests/test_make_synthetic.py` | `test_generate_tensor_mesh_is_centred_with_top_at_ground` | Mesh is centred on x = y = 0 with its top at `z = 0` |
| `tests/test_make_synthetic.py` | `test_generate_tensor_mesh_padding_grows_outward` | Padding grows by 1.3x at the sides and below, with none above the core |
| `tests/test_make_synthetic.py` | `test_get_active_cells_matches_flat_ground` | Every cell is active, matching `active_from_xyz` for flat ground at `z = 0` |
| `tests/test_make_synthetic.py` | `test_create_block_model_fills_only_the_block` | For a block aligned with cell edges: cells inside have its density, all others are zero, and the volume is exact |
| `tests/test_make_synthetic.py` | `test_create_gradual_model_fades_linearly_across_each_face` | Density fades linearly across each face, and is half the peak at the face |
| `tests/test_make_synthetic.py` | `test_create_gradual_model_has_same_mass_as_block` | For a body aligned with cell edges: total mass equals that of a sharp block of the same size and density |
| `tests/test_make_synthetic.py` | `test_create_models_reject_invalid_body` | Bodies partly above ground, or with invalid size or density, raise `ValueError` |
| `tests/test_make_synthetic.py` | `test_create_block_model_rejects_block_outside_mesh` | A block that covers no mesh cells raises `ValueError` |
| `tests/test_make_synthetic.py` | `test_create_gradual_model_rejects_invalid_edge` | Edges that are zero, wider than the body, or reach the surface raise `ValueError` |
| `tests/test_make_synthetic.py` | `test_create_block_model_reports_invalid_size` | A zero-width block raises an error about its size, not its position |
| `tests/test_make_synthetic.py` | `test_create_block_model_rejects_wrong_mass` | Blocks whose mass the mesh cells cannot match (off the cell edges, or in the padding) raise `ValueError` |
| `tests/test_make_synthetic.py` | `test_create_gradual_model_rejects_wrong_mass` | Gradual bodies in the padding or outside the mesh raise `ValueError` |
| `tests/test_make_synthetic.py` | `test_create_empty_model_is_all_zeros` | The no-body model has one zero density per active cell |
| `tests/test_make_synthetic.py` | `test_forward_simulation_uses_choclo_on_the_25_m_mesh` | Forward data comes from `Simulation3DIntegral` with `engine="choclo"` on the 25 m mesh |
| `tests/test_make_synthetic.py` | `test_dense_body_gives_negative_gz_everywhere` | A dense body gives negative noise-free `gz` at every receiver |
| `tests/test_make_synthetic.py` | `test_no_body_clean_data_is_exactly_zero` | With no body, noise-free `gz` is exactly zero |
| `tests/test_make_synthetic.py` | `test_no_body_noisy_data_is_only_the_noise` | With no body, noisy data equals the noise drawn for that seed |
| `tests/test_make_synthetic.py` | `test_add_gaussian_noise_has_requested_size` | Noise has the requested standard deviation and a mean near zero |
| `tests/test_make_synthetic.py` | `test_same_seed_gives_identical_noisy_data` | The same seed, or the default seed, gives identical noisy data |
| `tests/test_make_synthetic.py` | `test_different_seed_changes_only_the_noise` | Different seeds change the noisy data but not the noise-free data |
| `tests/test_make_synthetic.py` | `test_add_gaussian_noise_rejects_invalid_noise` | Zero, negative, `nan` or infinite noise raises `ValueError` |
| `tests/test_make_synthetic.py` | `test_deeper_body_gives_smaller_and_broader_anomaly` | The same body placed deeper gives a smaller, broader `gz` anomaly |

## Manual Notebook Checks

One-off checks of the SimPEG tutorial notebooks, not run by `pytest`. These are not project results.

### Forward simulation sign check (`notebooks/working/fwd_gravity_anomaly_3d.ipynb`), 2026-12-29: pass

Z is positive upward, so a dense body should give negative `gz` and a light body positive `gz`. Values are noise-free `dpred` in mGal over 289 receivers. The single-body rows come from re-running the simulation with only that body in the model.

| Model | Min `gz` (mGal) | Max `gz` (mGal) | Expected sign | Result |
| --- | --- | --- | --- | --- |
| Both bodies (as in notebook) | `-0.011910` at x=30, y=0 | `+0.018925` at x=-30, y=0 | negative near sphere, positive near block | pass |
| Dense sphere only (`+0.2 g/cc`, centre x=35) | `-0.013975` | `-0.000200` | negative everywhere | pass |
| Light block only (`-0.2 g/cc`, centre x=-35) | `+0.000329` | `+0.020160` | positive everywhere | pass |

The saved `gravity_data.obs` includes added noise (seed 737, 2% of peak), so its range differs: `-0.012083` to `+0.019114` mGal.

### L2 inversion check (`notebooks/working/inv_gravity_anomaly_3d.ipynb`, up to "Plot the Recovered Model"), 2026-12-29: pass

L2 recovers two smooth bodies with the right signs and horizontal positions, but too shallow and much too weak. "Produced" values are from the saved notebook run (SimPEG 0.26.0); "expected" values are the original tutorial's saved outputs (SimPEG 0.25.0). Body peaks were measured in a separate re-run of the same cells, because the notebook only plots the model; its plots match.

| Check | Expected | Produced | Result |
| --- | --- | --- | --- |
| Floor uncertainty | `0.00037204` mGal | `0.00037204` mGal | pass |
| Iterations to reach target misfit | 8 | 8 | pass |
| Final data misfit `phi_d` | below target 289 (tutorial: 258) | 258 (0.89 of target) | pass |
| Dense body | positive density near x=35 | peak at x=32.5 | pass |
| Light body | negative density near x=-35 | peak at x=-27.5 | pass |

Six separate re-runs gave a range of `phi_d` from about 255 to 263, because the starting beta estimate is random.

Recovered vs true bodies (report-only). True bodies are those defined in the notebook's "Plot True, L2 and IRLS Models" section, the same as in the forward notebook.

| Body | True density (g/cc) | Recovered peak (g/cc) | True centre z (m) | Recovered peak z (m) |
| --- | --- | --- | --- | --- |
| Dense sphere | `+0.2` | `+0.032` (16%) | 60 | 83 |
| Light block | `-0.2` | `-0.038` (19%) | 60 | 83 |

Fit is weakest directly over the bodies: the largest residual is 5.3 times the assumed noise.

### IRLS inversion check (`notebooks/working/inv_gravity_anomaly_3d.ipynb`, IRLS half), 2026-12-29: pass

IRLS entered its sparse stage and matches the tutorial. "Produced" values are from the saved notebook run (SimPEG 0.26.0); "expected" values are the original tutorial's saved outputs (SimPEG 0.25.0).

| Check | Expected | Produced | Result |
| --- | --- | --- | --- |
| Sparse stage started ("Start IRLS steps...") | yes | yes, after iteration 12 | pass |
| Total iterations | 37 | 37 | pass |
| Final data misfit `phi_d` | 312 (target 289) | 313 (1.08 of target) | pass |
| Data misfit and model plots | tutorial plots | match by eye | pass |

Both runs stopped at the limit of 25 IRLS cycles, not because the sparse model had settled.

#### L2 vs IRLS in this notebook (report-only, not a fair comparison)

The tutorial changes more than the regularization between methods: mesh (tensor to tree), uncertainties (reduced at 9 of 289 data for IRLS), optimizer, and bounds (none for L2, -1 to 1 g/cc for IRLS). These differences cannot be credited to IRLS alone and are not project results.

Measured in three separate re-runs of the notebook code, which agreed closely; values are from the first. "Half-peak" means cells with at least half the body's peak density; half-peak centres are density-weighted averages of those cells' positions.

| Measure | Body | True | L2 | IRLS |
| --- | --- | --- | --- | --- |
| Peak density (g/cc) | Dense | `+0.2` | `+0.032` (16%) | `+0.038` (19%) |
| Peak density (g/cc) | Light | `-0.2` | `-0.038` (19%) | `-0.044` (22%) |
| Height of peak, z (m) | Dense | 60 (centre) | 83 | 58 |
| Height of peak, z (m) | Light | 60 (centre) | 83 | 53 |
| Half-peak centre, z (m) | Dense | 60 | 74 | 66 |
| Half-peak centre, z (m) | Light | 60 | 72 | 63 |
| Half-peak volume (m3) | Dense | 11,000 | 19,900 | 42,800 |
| Half-peak volume (m3) | Light | 18,000 | 32,500 | 71,800 |

IRLS bodies have sharper edges and better depths, but are about four times the true volume and still far too weak.

## Planned Milestone Checks

Tick each item and list its test(s) above once implemented.

### Physics invariants (`make_synthetic.py`)
- [x] Dense body produces a **negative** `gz` anomaly (Z positive upward)
- [x] Forward data simulated on `25 m` cells with `Simulation3DIntegral`, `engine="choclo"`
- [x] Noise generation is deterministic for a given seed

### Fair comparison (`invert.py`)
- [ ] L2 and IRLS share identical data, mesh (`50 m`), noise (`0.01 mGal`), starting/reference model, optimizer (`ProjectedGNCG`), and bounds (`0`–`1.0 g/cc`); only regularization differs
- [ ] IRLS norms are `[0, 1, 1, 1]`
- [ ] `irls_started` is recorded accurately on every run JSON
- [ ] Sensitivity weighting on/off differs only by `UpdateSensitivityWeights`

### Scoring (`score.py`)
- [ ] Depth error, width, peak density, total excess mass, horizontal centre, and `misfit / noise` computed identically for both methods
- [ ] IRLS density overshoot (`> 100%` true density) reported
- [ ] False alarm = no-body run with recovered peak density `> 0.01 g/cc`

### LLM layer
- [ ] `report.py`: all numbers inserted by Python, none generated by the LLM
- [ ] `run_tools.py`: `get_run`, `compare_runs`
- [ ] 10-question tool evaluation (outputs saved in repo)
- [ ] RAG: 30 retrieval + 5 "don't know" questions (outputs saved in repo)
