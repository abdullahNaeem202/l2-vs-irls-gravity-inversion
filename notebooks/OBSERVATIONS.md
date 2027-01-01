# Initial Observations From Tutorial Notebooks (Not Project Results)

I ran SimPEG's gravity inversion tutorial to learn the basics of the method. It has two buried bodies, one denser and one lighter than the surrounding rock, both centred at z = 60 m. Here z is height, so a larger z is closer to the surface.

| | L2 (smooth) | IRLS (sparse) |
| --- | --- | --- |
| **Sharpness** | Blurred, with density fading gradually into the background | Clearer edges and a near-zero background |
| **Size** | About 1.8x the true volume | About 4x the true volume |
| **Depth of the strongest density** | z = 83 m, about 23 m too shallow | z = 53–58 m, 2–7 m too deep |
| **Peak density** | 16–19% of the true value | 19–22% of the true value |

IRLS gave sharper bodies at better depths, but both methods strongly underestimated density. This was **not a fair comparison**: the tutorial also changes the mesh, the assumed data errors, the solver, and the allowed density range between methods, so the differences cannot be credited to IRLS alone. The full measurements are in the table below, and the pass/fail checks of these notebooks are in `TESTS.md`.

- **Sharper doesn't mean the right size**: size here counts the cells with at least half of the peak density. By that measure the IRLS bodies were larger than the L2 ones, which is why I avoid calling IRLS "more compact" here.
- **Depth depends on how you measure it**: using the centre of those same cells instead of the strongest point, L2 is 12–14 m too shallow and IRLS is 3–6 m too shallow. IRLS is closer either way.

## Full L2 vs IRLS Measurements (Report-Only, Not a Fair Comparison)

From `notebooks/working/inv_gravity_anomaly_3d.ipynb`.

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
