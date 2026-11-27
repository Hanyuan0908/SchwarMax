# discrete_test — the individual-star (discrete) term on the flattened mock

Tests of the hybrid likelihood's central term: the line-of-sight velocity distribution P(v_k | X_k, Y_k) of each
star inside 10", from an orbit library, inside a Schwarzschild fit judged by the AIC. Mock:
`v2_cz1.2_k0.85_j70` (flattened, rotating, M_bh = 2e4 Msun, i = 132 deg; `../data/mocks_flat/`, truth in its
README). All runs on the laptop CPU, float32. The day-by-day record is in `../../docs/devlog_omegacen.md`
(2026-10-27 to 2026-10-29); this file is the summary.

## Stars and settings

- `star_data.py` → `../data/discrete_test/stars_v2_cz1.2_k0.85_j70_R10.npz`. 2431 clean mock stars at R < 10"
  (635 inside 5", 27 inside 1"); 86 of them also have a line-of-sight velocity.
  - Proper motions: the oMEGACat-style corrected ones (`pmX_corr`, `pmY_corr`) in km/s, median error 1.76.
  - The mean plane-of-sky rotation inside 10" is <= 0.6 km/s (`ocen_dynamics/mocks_flat/central_rotation.py`),
    so no mean-PM iteration is needed.
- Outlier floor: 1.4e-3 x a uniform density over |v| < 100 km/s in the measured components.
- Kernel width f_h = 0.1 (chosen below); velocity smoothing xi = 0 (xi = 3 km/s also tested).
- The GH bins of these tests still contain the stars inside 10" (rebinning is listed under "Still needed").

## What P(v | X, Y) is and how it is collected

P(v_k | X_k, Y_k) = sum_j w_j a_jk / sum_j w_j m_jk.
- m_jk: orbit j's surface density at the star's exact sky position. a_jk: the same, times the Gaussian
  probability of the star's measured velocity (errors, plus xi).
- Both are integrals along the star's line of sight, so the unknown depth is marginalised. They are accumulated
  during the integration (`integrates_star.py`), like the GH sums; no trajectories are stored.
- Each dense sample stands for its whole azimuthal ring (axisymmetry). The line of sight crosses the plane
  z = z_s once, at (R*, phi*), so the phi-average is exact and there is no N_img. A sample counts if
  |R* - R_s| ~ h = f_h R_s, and its velocity is projected at phi*.
- A finite set of azimuthal copies is a noisier version of the same estimate.
- Checks (`validate_kernel.py`):
  - geometry vs the exact projection: 0.3–3%;
  - vs 2000 random azimuths per sample: within the noise (3–9%);
  - P integrates to 0.99–1.01 over velocity;
  - sigma_R and sigma_T within 0.5 km/s of the model's own GH sigma.

## Results

### 1. Smoothness at 5000 orbits (2026-10-28; `run_all.sh`, `analyse_star_test.py`, `followup_bias_nnls.py`)

- Orbits per star (n_eff with the fitted weights): median 26–34 (xi 0), 47–64 (xi 3). Stars in the velocity
  tails have 1–10.
- Time-sampling noise: 0.01–0.03 per star in ln P; 1.7–5.3 in ln L.
- Orbit-sampling bias (Jensen, from a bootstrap over orbits): ln L is low by 37–68 (xi 0) and 20–28 (xi 3).
- Library noise between IC seeds: ~10–14 in ln L.
- Kernel density bias ~2 f_h^2 (kernel / binned density 1.05, 1.07, 1.14 for f_h = 0.05, 0.1, 0.2). It cancels in P.
  Chose f_h = 0.1: 0.2 smears the 1e4 signal, 0.05 is noisier.
- An IRLS that fixes the denominator m.w maximises sum ln A_k, i.e. it also fits the star positions, and does
  not converge. The star rows must linearise ln(A/M) fully.

### 2. Symmetry copies, twin columns, 500 tail orbits (2026-10-28; `test_sym.py`, `run_all_sym.sh`, `analyse_sym.py`)

- The exact copies of an orbit in a static, axisymmetric, z-symmetric potential are 4 images per sample:
  - I and the z-mirror M;
  - TP = (v_R, v_z) -> (-v_R, -v_z) with v_phi kept;
  - MTP.
- Reversing v_phi (P or T alone) gives the counter-rotating orbit. It is used as a free extra column (the
  twin), with its own GH sums, from the same integration.
- 500 tail orbits: 0.3–10", speed flat in 0.3–0.9 v_esc (`model_cluster.sample_cluster_ic_tail`,
  `cluster_tail_velocities`). 5500 integrations give 11000 columns (`build_model_cluster_pm_star_sym`).
- Checks:
  - the GH outputs are identical to the old integrator's;
  - the old 2-image kernel is reproduced to 1.4e-7;
  - the twin equals an integration of the mirrored ICs exactly.
- Cost: 1040–1270 s per library on the laptop, peak 3.7 GB.
- Effects (truth, xi 0; base -> all):
  - time noise 4.2 -> 2.1;
  - orbits offered per star (equal weights) 50 -> 125, fast stars 109 -> 275;
  - GH fit chi2_kin 1796 -> 1716 (the twins take 50% of the weight);
  - tail columns: 1.4% of the weight but 16% of the fast stars' P.
- But the orbits used per star with the GH-only weights stayed ~32. The NNLS puts 90% of the weight in ~500 columns.

### 3. Regularisation (2026-10-28; `analyse_sym.py lam=100`)

lambda = 100 (log10 lambda = 2) against 1:
- weights' n_eff 482 -> 3433;
- orbits per star 32 -> 91 (fast stars 16 -> 70);
- bias 51 -> 18.5;
- chi2_kin +208.

The bias-corrected ln L is the same at both (-21860.0 vs -21860.1), which validates the correction. In a
SchwarMAX fit lambda is a free parameter chosen by the AIC.

### 4. The joint solver (2026-10-29; `../../nnls_star.py`, `admm_test.py`)

The objective is 1/2 chi2 + 1/2 (lambda/N)|w|^2 - sum_k mu_k ln(A_k/M_k + eps_k).
- Method: majorise-minimise on the concave -ln-denominator term (its tangent each outer pass); inner ADMM with the
  split s = b~.w and the exact prox of -mu ln s (PLAN sec. 3).
- One Cholesky serves a batch (the data fit, GH perturbations, star multiplicities).
- Against the IRLS (truth, all, lambda 100, half A):
  - F 23038.0 vs 23043.2;
  - KKT satisfied (the IRLS does not satisfy it);
  - 2x iterations change w by 0.07%;
  - 125 s vs 603 s.
- mu = 0 gives F 1254.0 vs 1256.8 for the existing GH solver.
- lambda = 1 converges slowly: AIC within +-3–5 between 10x200 and 20x300 iterations.
- The star rows are normalised at w0 + 0.1 mean(w0). Without the floor, a star at the outlier floor broke the
  float32 Cholesky (NaN).

### 5. m_eff of the discrete term (2026-10-29; `analyse_aic.py`, `meff_cv_check.py`)

- m_eff_star = sum_k d ln P_k / d mu_k: each star's self-influence (how far it pulls the fit towards its own
  velocity), the discrete analogue of Thomas & Lipka's (2022) GH m_eff.
- AIC = chi2_kin - 2 ln L_star + 2 (m_eff_kin + m_eff_star). m_eff_kin uses perturbations around the data,
  with the density as a hard constraint.
- Poisson-bootstrap estimate: m_eff_star 93 (lambda 100), 115 (lambda 1). m_eff_kin 186 / 285 in the joint fit
  (GH-only fit 201 / 312).
- K-fold CV over the stars: 121 / 154, the same for K = 5 and 10. That is ~1.3x the bootstrap, so the bootstrap
  derivative underestimates the optimism. Use 5-fold CV (also cheaper: 5 refits).

### 6. AIC over 4 IC seeds and 4 BH masses (2026-10-29; `run_seeds_sym.sh`, `analyse_aic.py`, `summarise_aic.py`)

Libraries: seeds 0, 7, 1, 2 (new dicts `_s1`, `_s2`) at M_bh = 1e4, 2e4, 3e4, and seed 0 at 0.
`../results/discrete_test/aic_sym.json`, `aic_sym_summary.txt`.

- AIC of the same model between seeds: std 11–15 (hybrid), 5–14 (GH-only).
- Delta AIC vs the truth (paired seeds; mean, seed scatter in brackets):
  - lambda 100, hybrid (bias-corrected): 1e4 +38 (10), 3e4 +18 (21), 0 +134 (1 seed);
  - lambda 100, hybrid (raw ln L): 1e4 +33 (8), 3e4 +17 (18), 0 +139;
  - lambda 100, GH-only: 1e4 +17 (7), 3e4 +9.5 (4), 0 +54;
  - lambda 1, hybrid (bias-corrected): 1e4 +17 (15), 3e4 +17 (17), 0 +106; GH-only: +10 (10), +5 (18), +35.
- So the truth is preferred on average throughout. The stars double the separation from 1e4 and from no BH, but
  add scatter to the 3e4 comparison.
- Which lambda the AIC prefers:
  - with the bias-corrected ln L, lambda 1 in 13 of 13 libraries (mean +44);
  - with the raw ln L, lambda 100 in 11 of 13 (mean -12); GH-only mildly 100.
  - CV m_eff_star would add ~28 against lambda 1.

## Decisions

- Taken:
  - kernel: f_h = 0.1; xi = 0; R < 10"; the ring kernel; all 4 images + twins + 500 tail orbits;
  - solver: the ADMM log-split; lambda free (no scan);
  - AIC: the RAW ln L in the AIC (2026-11-04, the user did not object);
  - m_eff_kin: Thomas & Lipka around the fit (as the N-body and NGC 1512 fits), with the 2-D density hard;
  - m_eff_star: 10-fold CV.
- Planned for the real fit (user, 2026-11-04): inclination free; the centre (BH position) test comes later.

## Status of the hybrid MCMC

1. DONE (2026-11-04): GH maps without the discrete stars, and the dict.
   - Maps: `ocen_dynamics/mocks_flat/rotated_maps.py TAG RT 10`. Dict: `../flat_mock/make_dict_data.py ... 10` →
     `dict_<TAG>_gauss_N5000_i132_r10.npz`.
   - Model side: `integrates_star.*_sym_rcut` and `model_cluster.build_model_cluster_pm_star_sym_rcut` leave out
     the model's light at sky radius < gh_rcut, so it matches the data. `test_rcut.py`: gh_rcut = 0 is identical
     to the sym integrator.
   - `check_r10_dict.py`: data side and model side consistent (see the devlog, 2026-11-04).
2. PARTLY DONE (2026-11-04): the two-stage AIC (`../../nnls_star.solve_logsplit_aic`, `aic_terms`, `cv_folds`;
   `aic_two_stage_test.py`).
   - Stage A: the fit + K CV folds. Stage B: Thomas & Lipka mocks around the fit (+ a zero-noise control).
   - One Cholesky, 168 s on CPU for 22 right-hand sides.
   - Truth, lambda 100: the fit identical to the single-stage one; m_eff_star (CV) 119.9; m_eff_kin 206.0 +- 3.5
     (control base 205.1). lambda 1 (M_bh 3e4): 154 / 326.
   - DONE (2026-11-04): the jitted model `../../model_cluster_hybrid.make_cluster_hybrid_aic`.
     - It covers the deprojection and potential, pass 1, pass 2 with the stars, the two-stage solve and the AIC.
       The inclination and log10 lambda are traced.
     - `test_hybrid_model.py`, `test_hybrid_ics.py`.
3. PARTLY DONE (2026-11-04): GPU speed (see the devlog, 2026-11-04 later).
   - L4, XLA star kernel: 236 s per model (`../results/discrete_test/l4_hybrid_timing_v1_xla_kernel.txt`).
   - Fix: the fused Pallas kernel `../../star_kernel_pallas.py`, used on the GPU.
     - Checked on the CPU: `test_star_fused.py`, `test_hybrid_fused.py` (star columns rel. 1.3e-7, AIC equal).
   - Notebook `SchwarMAX_OmegaCen_hybrid_timing.ipynb` (`build_hybrid_nb.py`, smoke test `test_hybrid_nb.py`).
   - L4 with the fused kernel (`../results/discrete_test/l4_hybrid_timing_v2_fused_kernel.txt`): 45.9 s per model.
     - Solve 22.5 s (7.5 ms per ADMM iteration, 3000 iterations), star term 9.4 s, pass 2 without the stars 8.8 s,
       pass 1 6.4 s.
     - 900 iterations: 6.9 s, AIC -0.5.
     - Several models per call: 53 s per model with 2, 41 s with 4; 6 don't fit (21.5 GB).
     - Pass 1 costs 1.35 ms per step for 1100 orbits and 1.59 ms for 5500: the integration is latency-bound.
   - Speed options (2026-11-04, defaults unchanged):
     - `nnls_star.solve_logsplit_aic_lin(linsolve='inv')`: K^-1 formed once, one matrix product per iteration.
     - `make_cluster_hybrid_aic(linsolve, star_sort, pass1_N_max)`, `star_skip` as a threshold, `model_batch`.
   - Laptop checks:
     - `solver_speed_test.py` (full library sym_truth_s0, lambda 100, against 3000 iterations): 'inv' at 3000
       iterations AIC 0.00, ln L -0.01 (and 3.7x faster on the CPU: 111 s vs 409 s).
       - 900: AIC -0.04, ln L -1.0. 600: +0.4, -2.1. 300: -2.1, -6.3 (fit objective +4.2 above converged).
         150: -3.2, -5.9.
     - `skip_fraction.py` (330 orbits): share of (sample, tile) pairs whose velocity work the kernel skips.
       - Threshold 30: 33% in input order, 41% in compact sky tiles.
       - 12.5: 54% / 61%. 8: 61% / 68%.
   - Notebook `SchwarMAX_OmegaCen_hybrid_speed.ipynb` (`build_hybrid_speed_nb.py`, smoke test
     `test_hybrid_speed_nb.py`): times each option on the L4 against the baseline and picks the combined settings.
   - L4 run 2026-11-05 (`../results/discrete_test/l4_hybrid_speed_v3.txt`; devlog 2026-11-05):
     - Baseline 46.9 s; picked settings 39.9 s (AIC +0.61).
     - 'chol' at 900 iterations is fine: 6.9 s, AIC −0.5.
     - 'inv' is wrong on the GPU (χ²_kin +137) because of TF32 matmuls.
     - Star term 8.56 → 7.24 s (tiled, threshold 12.5).
     - Pass 1 at 500 steps: 1.43 s, AIC +0.85.
     - Only pass 1 amortises under vmap.
   - Round 2 (2026-11-05; devlog): solve in full float32 (`solve_precision='highest'`), the kernel's tile-level skip
     (`star_skip=('tile', thr)`; `test_star_tile_skip.py`), and a pass-2 profile.
     - Notebook `SchwarMAX_OmegaCen_hybrid_speed2.ipynb` (`build_hybrid_speed2_nb.py`, smoke test
       `test_hybrid_speed2_nb.py`).
     - L4 (`../results/discrete_test/l4_hybrid_speed2.txt`): 18.9 s for one model, 16.8 s per model with 4 per
       call (baseline 47.1 s).
       - Settings: 'inv' in full float32 at 900 iterations, tile skip 8, pass 1 at 500 steps.
       - AIC −0.10, ln L −1.35 against the converged baseline, measured at the truth only.
4. READY (2026-11-05): the grid. `make_cluster_hybrid_aic(lambdas=...)` solves each library at several λ
   (`test_hybrid_lambdas.py`). The notebook is `SchwarMAX_OmegaCen_hybrid_grid.ipynb` (`build_hybrid_grid_nb.py`, smoke
   test `test_hybrid_grid_nb.py`): by default a 1024-point Sobol design for the emulator (extensible to more points),
   resumable, one JSON line per model and the best-λ weights on Drive.
5. To do: the BH-mass check of the speed settings against the converged ones, the IC set as a mixture of
   inclinations, the emulator fixes and an adaptive design, the MCMC.
   - DONE (2026-11-06): the 1024-point Sobol run; the temperature S^2 = sigma_dAIC = 34.3; a design-weighted posterior
     (the GP emulator is not reliable yet). See the devlog.
   - Session record of 2026-11-04 → 11-20 (changes, decisions, what was discussed but not changed):
     `../SESSION_RECORD_2026-11-04_to_11-20.md`.

6. IMPLEMENTED (2026-11-20), check on the L4 pending: m_eff_star by the model-centred star bootstrap,
   `make_cluster_hybrid_aic(meff_star='boot_centred')` (cross-validation stays the default). Check notebook
   `SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb`; see the devlog, 2026-11-20.

7. READY (2026-11-20), not yet run on the L4: history matching with a GP emulator and the new pipeline.
   - Pipeline: bootstrap m_eff_star, 6 × 100 stage B, the AIC terms in full float32.
   - Notebook `SchwarMAX_OmegaCen_hybrid_hm.ipynb` (`build_hybrid_hm_nb.py`, smoke test `test_hybrid_hm_nb.py`).
   - Code `emulator_hm.py`, synthetic test `test_emulator_hm.py`.
   - See the devlog, 2026-11-20 (later).

## Reproduce

- Laptop, astro312 env. ONE heavy JAX job at a time: three in parallel filled the swap on 2026-10-28.
- Libraries (~1 GB each) go to `~/schwarmax_scratch/discrete_test` (env DISCRETE_SCRATCH); summaries to
  `../results/discrete_test/`.
- Order:
  1. `star_data.py`
  2. `validate_kernel.py`
  3. `run_all.sh` + `followup_bias_nnls.py`
  4. `test_sym.py`
  5. `run_all_sym.sh` (+ `analyse_sym.py lam=100 configs=base,all`)
  6. `admm_test.py`
  7. `run_seeds_sym.sh`
  8. `run_queue_aic.sh` (`analyse_aic.py`, `meff_cv_check.py`)
  9. `summarise_aic.py`
