# Schwarzschild models of the flattened omega Cen mock

First end-to-end models with the cluster builder `model_cluster.build_model_cluster_pm` (package root). The data
are the flattened, rotating mock with a 2e4 Msun BH (`data/mocks_flat/`, truth in `truth/`), rotated so that the
projected major axis is X (`makeRotationMatrix(0, 132, 0)`).

## Pipeline

| step | script | output |
|---|---|---|
| MGE of the mock star counts | `fit_mge_counts.py` (astro312) | `data/mocks_flat/mge_counts_<TAG>.json`, `figures/mge_counts_<TAG>.png` |
| dict_data: bins, maps, surface density, ICs | `make_dict_data.py [N_ORB [KIND [INC [N_REAL [N_BOOT [SEED]]]]]]` | `data/mocks_flat/dict_<TAG>_<KIND>_N<N>_i<INC>[_s<SEED>].npz` |
| the hybrid fit's dict: the maps with the 10" central hole (their stars are fitted individually) | `make_dict_data.py 5000 gauss 132 1 20 20261022 10` (maps from `ocen_dynamics/mocks_flat/rotated_maps.py TAG RT 10`) | `data/mocks_flat/dict_<TAG>_gauss_N5000_i132_r10.npz`: 234 PM + 169 LOS bins; `{pm,los}_num_per_bin` are the fractional pixel areas outside the hole; `Sigma_{pm,los}_mge` the MGE in the same areas (use as the 2-D target); `gh_rcut` [kpc] for `model_cluster.build_model_cluster_pm_star_sym_rcut` (checks: `../discrete_test/check_r10_dict.py`) |
| the same mock with the PM rotation kept (no local correction) | `make_dict_data.py 5000 gauss_raw` (maps from `ocen_dynamics/mocks_flat/raw_pm_maps.py`) | `data/mocks_flat/dict_<TAG>_gauss_raw_N5000_i132.npz`: differs from the gauss dict only in the PM arrays (v0_pm has the rotation) |
| one model (two passes) | `run_model.py DICT [ML= M_bh= M_rem= a_rem= batch= maxiter= twopass=1 out=]` | `results/flat_mock/<out>.npz` |
| scan in M/L and M_bh | `scan.py DICT [grid=full\|mbh]` | `results/flat_mock/scan_<dict>[_mbh].json` |
| solver convergence | `solver_check.py DICT`, `solver_compare.py NAME [iters= rho= rho_iters=]` | `results/flat_mock/solver_check.log`, `bvls_<dict>.npy` |
| starting radii of the library | `plot_ic_radii.py [DICT]` (NumPy only) | `figures/ic_radii_<dict>.png` |
| data vs model maps (Sigma, V, sigma, h3, h4) for LOS, PM_R, PM_T | `plot_datavsmodel.py RESULT_NPZ` (no JAX) | `figures/datavsmodel_<result>_{los,pmR,pmT}.png` |
| chi2_kin(M_bh) scan on Colab (GPU) | `SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb`, built by `build_mbh_scan_nb.py`, CPU smoke test `test_mbh_scan_nb.py` | `results/flat_mock/mbh_scan_<dict>.{json,png}` |

All runs use float32 (`astro312` environment locally: JAX 0.7.2, mgefit, vorbin), with a memory guard
(`MEM_LIMIT_GB`, default 6) that stops the process if its RSS exceeds the limit.

**Where to run (2026-10-23).** Results are run on the GPU (Colab); the laptop CPU is for smoke tests only.
- On a GPU, run_model.py and scan.py integrate every orbit in one vmap (`n_orb_batch=None`), as the N-body
  notebooks do. On a CPU they use lax.map batches of 128 orbits; `batch=all|N` overrides either.
- A different batch shape changes the columns of sensitive (mostly inner) orbits by up to tens of per cent,
  while the same shape reproduces bitwise (docs/devlog_omegacen.md, 2026-10-23). Keep one setting per chain.
- Defaults since 2026-10-23: 3-D errors 2% of each ring's mass (was 5%); 500 ADMM iterations (was 2000).
  At the truth, 500 iterations give a kinematic chi2 of 1794.5 against 1792.3 for 2000.
- The scan below was run on the CPU with the earlier 5% and 2000 iterations. The data-vs-model maps at the
  truth (`truth_N5000_sig2_it500`, new defaults) are in `figures/datavsmodel_*` and docs/devlog_omegacen.md.

## Model

- **Photometry (MGE).**
  - Data: the mock's HST-footprint counts for R < 150" and the wide sample beyond, cross-normalised
    (k = Sigma_HST / Sigma_wide = 0.972). Inside 12" the counts are averaged over angle.
  - Fit: `mge_fit_sectors_regularized` gives 7 Gaussians with q' = 0.900–0.922, which can be deprojected at any
    inclination >= 25.8 deg from the axis.
  - Against the true density at i = 132: total mass within 0.5%; equator within 0–11% at 0.3–47 pc; minor axis
    2–18% high (beyond 7 pc +9 to +18%: the counts do not pin the intrinsic flattening).
  - Below 0.2 pc (8") the MGE has no cusp: 0.2–0.7 of the truth. Projected counts cannot see it; there the
    stellar mass is ~50 Msun against the 2e4 Msun BH.
- **Potential.** M/L x MGE (spline of the unit-M/L potential, 0.001 pc–1 kpc) + Plummer remnants + Plummer-softened
  point mass (0.001 pc). The truth values of the mock are used for the remnants and the inclination.
- **Light unit.** Wide-sample stars. The truth M/L is M_star / 300,000 = 9.322 Msun per star.
- **Orbits.**
  - Initial conditions: 5000 orbits (one realisation each). Positions: half from the MGE light, half
    log-uniform in r over 0.003–50 pc (`plot_ic_radii.py`: 965 orbits start inside 0.1 pc and 1547 inside
    0.99 pc, where the stars and remnants enclose M_bh; the light alone would give 0.02 and 19). Velocities: isotropic Gaussian with the spherical Jeans dispersion of
    the current potential, capped at 0.9 v_esc.
  - Integration: DOPRI5 with rtol 1e-6 and 4000 steps, 50 T_circ(E).
  - 3-D constraint: Fourier m = 0 log rings, 18 x 18 over 0.05–50 pc in R and |z|. Errors: 2% of each ring's
    mass (5% before 2026-10-23), with the floor below.
  - Observables: LOS in 184 bins; PM radial and tangential in 240 bins.
- **Fit.**
  - Solver: column-scaled bootstrap ADMM, 20 bootstraps; 500 iterations by default (2000 before 2026-10-23).
  - 3-D errors: 2% of each ring's mass (5% before), with a floor of 0.05 of the mean orbit mass.
  - 2-D density: in the PM bins, with Poisson errors.
  - Kinematics: GH h1–h4 for the LOS; h2–h4 for each PM component. PM h1 is dropped because the HST
    PMs are locally corrected.
  - Two passes: pass 2 centres the PM GH basis on the model's mean PM from pass 1.

## Results (gauss maps = noise-free truth + Gaussian noise from the data's errors)

Cost on the laptop (Apple M5 Pro, CPU): ~45 s per pass for 5000 orbits (integration ~25 s, 20-bootstrap solve
~20 s), peak RSS 1.24 GB.

**Solver.** The package's `solve_nnls_admm_bootstrap` does not converge on a cluster library: at the truth it gives chi2 25,486
after 200 iterations, 15,842 after 1000 and 7,856 after 4000. The exact float64 optimum (scipy bvls) is 3,084.6.
The orbit columns span orders of magnitude in norm. With unit-norm columns (`nnls.solve_nnls_admm_bootstrap_scaled`)
the same ADMM gives 3,704 / 3,085.0 / 3,084.7 after 1000 / 1500 / 2000 iterations.

**At the truth** (two passes, final errors): chi2 kin 1764 for 2176 rows; 2-D 205 for 240 bins; 3-D 24 for
324 rings. Valid orbits: 99.8%.

**Plane-of-sky rotation.** PM h1 is not fitted, yet the model recovers the mock's true mean tangential PM
from the LOS kinematics and the PM shapes:

| R | 60–120" | 120–200" | 200–400" |
|---|---|---|---|
| model | -4.5 | -5.3 | -5.6 km/s |
| truth | -4.5 | -5.6 | -6.0 km/s |

**Second pass.** It lowers the tangential-PM chi2:
- h2: 235 -> 170;
- h3: 202 -> 163;
- h4: 257 -> 229.

**M_bh with the GH maps alone.** At the true M/L, Delta chi2_kin (no BH minus 2e4) is 18 (seed 1) and 7 (seed 7).
Delta chi2_total is 36 and 25. The library noise in chi2_kin is ~5–10 for 5000 orbits. As expected
(PLAN.md section 1), the binned GH data favour the BH only weakly; the central-star term is the next step.

**Scan** (`scan.py`, seed 1, final settings; `results/flat_mock/scan_N5000_floor.log`):

| M/L / truth | M_bh | chi2 kin | 2-D | 3-D | total |
|---|---|---|---|---|---|
| 0.85 | 2e4 | 1949.3 | 232.5 | 37.3 | 2219.2 |
| 0.92 | 2e4 | 1825.1 | 207.2 | 29.1 | 2061.3 |
| **1.00** | **2e4** | **1763.9** | 204.9 | 24.1 | **1992.9** |
| 1.08 | 2e4 | 1816.5 | 191.8 | 24.4 | 2032.8 |
| 1.15 | 2e4 | 1873.2 | 207.7 | 34.2 | 2115.0 |
| 1.00 | 0 | 1781.6 | 211.9 | 35.2 | 2028.8 |
| 1.00 | 1e4 | 1799.8 | 199.8 | 19.1 | 2018.7 |
| 1.00 | 4e4 | 1808.2 | 194.7 | 25.7 | 2028.7 |

- **M/L.** A parabola puts the minimum at 1.017x (kinematic chi2) and 1.020x (total) the truth. The Delta chi2 = 1
  half-width is 1.1–1.3%, before library noise.
- **M_bh.** The truth is lowest, but 1e4 comes out worse than 0. Between models whose potentials differ, the
  library noise in chi2 is ~15–20, as large as the BH signal in the GH maps.
- **Next.** Larger libraries and several seeds per model, then the central-star term.
