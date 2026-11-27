# Schwarzschild modelling of omega Cen with SchwarMAX: plan and decisions

Recorded 2026-10-21. This is the plan of the `SchwarMAX-OmegaCen/` workstream. Rules: `docs/DEVELOPMENT.md`
(add-only package: existing functions unchanged, new features in new functions; work on `developing-code`;
stage explicit paths; regression gate before touching the package). The upstream analysis (data maps,
DF mocks, significance tests) lives in `python_script/ocen_dynamics/`; paths below of the form
`ocen_dynamics/...` refer to it.

## 1. Why a central individual-star term

- Binned Gauss–Hermite moments cannot tell no BH from a 2e4 Msun BH. In every bin the model difference
  is below 1 sigma of the data error (`ocen_dynamics/mocks/results/significance_summary.json`): central 15", 30 bins of
  ~180 stars, max |Δ/err| = 1.02 (h4, tangential PM, central bin); sqrt(sum z^2) = 0.8–0.9 (sigma),
  1.0–1.1 (h4); full field (238 bins) every |Δ/err| < 0.9.
- The information is in a few stars in the high-velocity tail inside ~3" (`ocen_dynamics/mocks/results/tail_counts.json`):
  0–1" (27 clean stars): 3 beyond the no-BH escape speed (2.68 mas/yr); no BH expects 0.00002
  (0/1000 mock observations), 2e4 BH expects 1.1 (P(>=3) = 0.095). Model-independent check: the 3–10"
  rate of such stars (3/2204) predicts 0.04 inside 1", P(>=3) ~ 1e-5.
- GH-fit errors are large: sigma(h4) ~ 0.05 for 180 stars, 0.022 for 440 (free h4; `ocen_dynamics/maps/gh.py`).
  Errors are sampling-dominated, not measurement-dominated.

## 2. Likelihood (decided)

Hybrid, each star used once:

    maximise  ln L = sum_{i: R_i < 5"} ln P(v_i | x_i)  -  ½ chi2_GH(R > 5")  -  ½ chi2_density  -  (lambda/2)|w|^2,
    subject to w >= 0

- `P(v_i | x_i) = a_i·w + eps_i`. `a_ik` is orbit k's time-weighted (dt), kernel-smoothed density at star i's
  position and proper motion (kernel width^2 = e_i^2 + h_v^2 in velocity; h_x in position), divided by the
  projected density at x_i. Using the observed Sigma(x_i) there keeps the problem convex (the density rows
  force Sigma_model ~ Sigma_obs); 2–3 outer passes with the model's own Sigma(x_i) remove the approximation.
- `eps_i`: outlier / field / escaper floor, calibrated from the 3–10" rate (~1.4e-3 per star). Without it a
  star no orbit can produce makes -ln P infinite.
- 635 clean stars inside 5" (27 < 1", 104 < 2", 227 < 3", 2431 < 10"), from `ocen_dynamics/fast_stars/scripts/catalogue.py`
  (`clean()` cuts, all magnitudes).
- Outside 5": GH h1–h4 about per-bin base Gaussians (SchwarMAX convention) in the PM Voronoi bins
  (238, F625W < 19 hq members) and LOS bins (181, hq MUSE), with bootstrap errors (`ocen_dynamics/maps/results/gh_bootstrap_*.ecsv`).
- **BH position free (decided from centre_test, 2026-10-21).** Fit the BH/system centre (x0, y0) as two
  parameters. The star term re-measures R_i, mu_R, mu_T about the trial centre; no re-integration is needed.
  - Fixed at AvdM10 it costs dlnL ~5.5 at 2e4 Msun and biases M_bh high.
  - The data prefer ~0.3–0.5" NW of AvdM10 (`docs/devlog_omegacen.md`).
  - **How:** the model never moves. BH, stars, remnants, potential and library stay at the model origin.
    A trial centre shifts the observations: subtract (x0, y0) from every observed position, then
    re-measure each central star's R, position angle and (mu_R, mu_T). The PM vectors and the velocity zero
    point are unchanged (the BH's own motion is ~0.1 km/s).
  - **Why one common centre is enough** (centre_test and the discussion of 2026-10-21):
    - The BH wanders by ~0.3–0.5" (Brownian; 0.1 km/s; oscillation period 0.56–0.68 Myr in the core, the
      same for every BH mass).
    - The ratio P_BH / P_star(r) = sqrt(M_bh / M_core(<r)) is 100–350 at 1" for 5e3–6e4 Msun, so stars bound
      to the BH follow it adiabatically.
    - In the BH frame, the core's uniform field cancels and its harmonic part is symmetric about any
      point. The non-symmetric remainder is 5e-8 / 2e-6 / 7e-5 of the BH's pull at 0.27" / 1" / 3".
    - 55–65% of the stars seen at R <= 3" are core stars at r > 1 pc, whose projected density changes by
      1e-5 across 0.4".
    - Shifting the whole model by 0.4" changes the PM-bin masses by <= 0.3% (< 0.06 Poisson sigma) and sigma
      by ~0.01 km/s.
    - So an axisymmetric model centred on the BH is exact to far below the data errors. No BH orbit or 3-D
      (non-axisymmetric) library is needed.
    - Empirical check: the 227 clean stars inside 3" have mean PM (0.6 +- 1.5, 0.6 +- 1.5) km/s relative to
      the cluster, so the BH has no fast bulk motion.
  - **Implementation note.** SchwarMAX bins samples during integration. Keep the GH bins outside 5" at one
    reference centre (insensitive to shifts <= 1"). Make the star term re-evaluable after integration by
    one of:
    - storing, per orbit, the samples that fall inside ~6" in the compact spherical form (ln R, mu_R, mu_T)
      — preferred, since the BH dominates and the region is nearly spherical; or
    - accumulating the star term on a small grid of trial centres (e.g. 5x5 over +-1") in the same pass.
- Open experiment: with axisymmetry, apply many random azimuthal images per orbit sample (not only the
  fourfold bar images) to get enough samples per orbit for a velocity histogram / KDE at each star.

## 3. Solver (decided)

ADMM with an extra split s = A w + eps (A: stars x orbits), scaled form:

    w <- cho_solve(UᵀU + λI + ρ_z I + ρ_s AᵀA,  Uᵀy + ρ_z (z - u) + ρ_s Aᵀ(s - eps - t))   # factorised once per library
    z <- max(0, w + u)                                                                       # (with over-relaxation)
    v <- A w + eps + t
    s <- [v + sqrt(v^2 + 4 m / ρ_s)] / 2                                                     # exact prox of -m ln s
    u <- u + w - z ;  t <- t + A w + eps - s

- m_i = bootstrap multiplicity of star i (1 for the data): the existing vmapped bootstrap carries over.
- Stop on primal/dual residuals (log terms need more than the fixed 200 iterations); warm-start from plain NNLS.
- Prototype / cross-check without new solver code: sequential NNLS (Newton). -ln s ≈ ½(s/s0 - 2)^2 + const, so
  each star is a least-squares row with design a_i/s0 and target 2; re-solve 5–10 times updating s0.
  Both must reach the same optimum.
- Poisson rows (if central speed histograms are used instead of stars): prox s = [(ρv-1)+sqrt((ρv-1)^2+4ρn)]/(2ρ).
- AIC / m_eff (Thomas & Lipka 2022) applies to the total -2 ln L; the star term may need its own
  calibration factor from the mocks if the chi2 part is jackknife-rescaled.

## 4. Mock data (truth known)

Two equilibrium DF models of the ocen_dm family (spherical, non-rotating, mass follows light, no DM halo).
Truth: `data/mocks_df/truth/truth_<model>.json` and `truth_<model>_profiles.ecsv` (r, rho, M(<r) per component,
Phi, v_esc, sigma_r, sigma_t, beta).

| | `base` (no BH) | `ibh20000` (BH) |
|---|---|---|
| status | repo base fit (2026-10-13) | interpolated in log M_bh between the 8,200 and 40,000 Msun fits; not a fit |
| M_star [Msun] | 2.997e6 | 2.796e6 |
| J0, alpha | 56.0, 0.805 | 56.9, 0.809 |
| b_out, J_a, b_outer, J_outer | 0.767, 65.5, -0.327, 312 | 1.261, 84.1, -0.262, 241 |
| remnants (Plummer) M, a | 2.73e5, 2.18 pc | 4.10e5, 3.34 pc |
| M_bh [Msun] | 0 | 2.0e4 |
| DM halo | none | none |
| distance [kpc] | 5.356 | 5.360 |
| M_total(<1 pc), (<3 pc), (<10 pc) | 3.2e4, 3.47e5, 1.69e6 | 4.1e4, 3.23e5, 1.69e6 |
| beta at 1, 3, 10, 30 pc | 0.02, 0.09, 0.15, -0.08 | 0.02, 0.10, 0.18, -0.04 |
| central v_esc | 68.1 km/s | (Kepler) |

Products, copied into `data/mocks_df/` (git-ignored; built in `ocen_dynamics/mocks/`, which needs the ocen_dm repo):
- `mock_<model>_kinematics.fits`: 131,082 rows = real stars of the PM-map, MUSE and clean<30" samples
  (real positions, flags, errors); model velocities (true and with each star's errors); v_LOS includes
  v_sys = 232.7 km/s. Built by `ocen_dynamics/mocks/make_mocks.py` (seed 20261020).
- `mock_<model>_counts.fits`: 139,498 positions from the model density in the F625W < 19 footprint.
- `inner_realisations.npz`, `tail_realisations_3_10.npz`: 1000 realisations of the clean
  stars inside 3" and 3–10" (observed |mu|).
- Noise-free GH maps of both models: `gh_bins_*.ecsv` (238 PM bins), `gh_zoom_*.ecsv` (central 15").

Limitations: spherical and non-rotating (the data rotate: LOS up to ~8 km/s; the HST PMs carry no mean
motion); single tracer (the faint central stars are hotter than both models at 3–10"); kinematic positions
are the real stars' positions (use the counts mock for the density); the BH model is interpolated.

## 5. What SchwarMAX needs for omega Cen

From reading the package (README, nnls.py, integrates.py, jeans.py, model.py signatures, LLM_GUIDE §5):

1. **Scales and units.** Units are kpc, Msun, Gyr; integrator defaults dt_min = 1e-5, dt_max = 0.1 (Gyr).
   omega Cen spans ~1e-3–100 pc; an orbit at 0.01 pc around a 2e4 Msun BH has a period of ~600 yr, far below
   dt_min. Needed: per-orbit integration time = fixed number of its own periods, per-orbit step bounds, or
   pc–Myr units. Check float64 (no global `jax_enable_x64` in the package modules) for Kepler orbits.
2. **Potential.** Axisymmetric MGE of the stars (to be fitted to the HST + Gaia counts) x M/L; dark remnants
   (Plummer or a second MGE); BH point mass (small softening or regularised integration); optional cored/NFW
   halo; pattern speed 0. The `*_acc` builders take callables, so this is mostly user-side.
3. **Initial conditions.** Currently positions from an analytic disc (`dict_data['w0']`) and axisymmetrised
   Jeans velocities. Needed: positions from the cluster's deprojected density with central oversampling
   (populate the BH sphere of influence, ~0.2 pc ~ 8"), plus low-angular-momentum orbits for the tail.
4. **Symmetry.** Fourfold bar images are hard-coded (`tile(dt, 4)`). For axisymmetry add random azimuthal
   images per sample (add-only option).
5. **Observables.**
   - LOS: existing GH machinery; MUSE bins need their own bin mapping.
   - **PM (done 2026-10-21; use `integrates.*_chunked_fourier_dopri5_pm` = Fourier 3-D block + PM; tests in `pm_test/`):** new GH accumulators for the two sky-plane components (radial/tangential from each sample's projected
     position), per-bin base Gaussians, mas/yr <-> km/s with the distance as a parameter. Decide how to treat
     the HST local-mean removal: drop PM h1 and correct h2 for the model's mean motion per bin, or add the
     Gaia rotation curve to the data (as ocen_dm does).
   - Several bin sets: one Voronoi mapping is shared by all channels now; need density, PM, LOS mappings.
   - 3-D density cells on a log-spaced grid (current Rzphi grid is linear; Fourier rings allow power spacing).
   - Central star term: per-star kernel accumulator (sky-pixel -> nearby-star lookup), outlier floor.
6. **Solver.** New ADMM function with the log split (section 3); sequential-NNLS prototype first.
7. **Parameters.** Replace the 12 bar parameters with: M/L (or M_star), M_rem, a_rem, M_bh, [rho20, r_s],
   inclination, distance; PA fixed from photometry. Keep AIC / m_eff and bootstrap.
8. **Inputs.** `utils.load_data_bootstrap` reads one line-of-sight channel (keys `surface_density`, `V_mean`, `V_sigma`,
   `h1`..`h4`, `v0`, `s`, errors, `bin_mapping`, `orientation`) and hard-codes galaxy grids (R 0–10 kpc, z ±3 kpc).
   omega Cen needs a new loader: several channels with their own bin mappings, the central star table,
   cluster-scale grids.

## 5b. Integrator test (2026-10-21; details in docs/devlog_omegacen.md)

- **The existing BS2(3) integrator is valid for omega Cen.** The step itself needs no change; the settings do.
- **Settings to use:** no dt_min floor (or ~1e-8 of each orbit's period), rtol = 1e-6, ~20000 steps per orbit
  (~50 periods), and a timescale that is not floored at 2 pc.
- **Scaled-down galaxy defaults lose every orbit inside 3 pc.** At rtol = 1e-4, ~8% of each orbit's time lands
  in the wrong radius.
- **To add to the builder (as new keywords or a new builder):** dt_min, dt_max, atol, rtol, N_step_per_orb,
  N_dynamical_time, the timescale dR (or an energy-based period), and the IC jitter scales.

- **Cost vs accuracy (rtol_scan.py).** For |dE/E| <= 1e-4 over 20 periods, use Dormand–Prince 5(4) at rtol ~1e-7:
  ~520 force evaluations per period, 97% of orbits (94% of the fast stars) within the target.
  - That is ~1,700–3,800 steps for 20 periods, against 5,000 BS23 steps (15,000 evaluations) now.
  - Bin with 4 Hermite sub-samples per step.
  - BS23 needs rtol <= 1e-6 (>1,100 evaluations per period) and still misses the fast stars.
- **float32 only (GPU; user requirement).** The rtol 1e-7 figures above are float64.
  - In float32, adaptive DOPRI5 for omega Cen bottoms out at a median drift of ~1e-4, with 96–99% of orbits
    within 1e-3; the fast stars stay above 1e-4.
  - The galaxy default holds in float32.
  - **Library test (library_test/, 12,000 DF orbits; `docs/devlog_omegacen.md`).**
    - float32 DOPRI5 at rtol 1e-6 with 4000 steps (24,000 force evaluations) is adequate. Every observable
      differs from an exact library by < 0.3 data errors per bin, without bias.
    - That difference is smaller than between two equally valid exact libraries, and the same as float64 at
      the same rtol.
    - Do not tighten rtol in float32: at 3e-7 orbits stall, are dropped as invalid, and bias the centre.
    - No new integrator is needed for omega Cen.
  - **Star-term caveat.** The projection noise of the library (1–5 in total ln L between equally valid
    libraries) is the limiting factor. Size the library and images for it.

## 5c. Cluster builder (done 2026-10-22; `flat_mock/README.md`, `docs/devlog_omegacen.md`)

- **Code.** `model_cluster.py` (package root, new module) contains:
  - `deproject_cluster_mge`;
  - `make_cluster_potential`: M/L x the MGE spline + Plummer remnants + softened BH, all traced parameters;
  - `sample_cluster_ic_positions`, `cluster_initial_velocities`: isotropic Jeans velocities and T_circ(E);
  - `build_model_cluster_pm`: the Fourier PM integrator in `jax.lax.map` batches, the Fourier m = 0 log rings,
    LOS + PM GH rows stacked into the bootstrap ADMM.
- **Solver.** `nnls.solve_nnls_admm_bootstrap_scaled`, the column-scaled ADMM (new). The plain ADMM does not
  converge on a cluster library.
- **Workstream scripts:** `flat_mock/fit_mge_counts.py`, `make_dict_data.py`, `run_model.py`, `scan.py`.
- **First result on the flattened mock (5000 orbits, laptop CPU).**
  - ~45 s and 1.2 GB per pass.
  - M/L is recovered.
  - GH maps alone favour the true 2e4 Msun BH over none by Delta chi2_kin 7–18 (library noise ~5–10).
- **PM h1 and the two passes.** PM h1 is dropped, because the HST PMs are locally corrected. Pass 2 centres
  the PM GH basis on the model's own mean PM.
- **Still to add:** inclination and distance as parameters (an outer loop: new deprojection, new spline), the BH
  position (data shift), the central-star term, and the real data's MGE (HST + Gaia counts).

## 6. Next steps

Status of the hybrid model (2026-11-20): `discrete_test/README.md` (status) and
`SESSION_RECORD_2026-11-04_to_11-20.md` (changes, decisions, open items).

1. Prepare inputs: Voronoi maps (PM, LOS) with h1–h4 about per-bin base Gaussians + bootstrap errors; the
   central star table; counts/MGE; the same products for both mocks.
2. Fit the spherical, non-rotating mocks first (any inclination is valid for a spherical truth): recovery of
   M_bh, M/L, remnants and beta(r) with (a) GH only, (b) GH + central stars; false detection on the no-BH mock.
3. Then the axisymmetric, rotating fit to the real data.
