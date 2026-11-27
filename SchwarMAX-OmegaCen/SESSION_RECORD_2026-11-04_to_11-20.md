# Session record: the hybrid ω Cen model, 2026-11-04 → 2026-11-20

What this Claude Code session changed, what it decided, and what was discussed but left unchanged. The measurements
behind every number are in `../docs/devlog_omegacen.md` (entries 2026-11-04 … 2026-11-20) and in the files named.

- Scope: from the jitted hybrid model (GH maps outside 10″ + 2431 discrete stars inside) to the model-centred star
  bootstrap.
- Earlier in the same session (2026-10-20 → 11-03), recorded elsewhere:
  - the fast-star DF study (`ocen_dynamics/fast_stars/README.md`);
  - integrator and float32 tests, the cluster builder, the flattened mock (devlog 2026-10-21 … 10-27; `PLAN.md`
    §5b–5c);
  - discrete-star kernels, twins, tail orbits, the ADMM log-split solver (devlog 2026-10-28 … 10-29;
    `discrete_test/README.md` §1–6).
- **Nothing was committed.** Every package change is add-only: new functions, or new options whose defaults keep the
  old behaviour.

## 1. Changes made

### 1.1 Package code (`SchwarMAX/`, uncommitted)
- `star_kernel_pallas.py` (new, 11-04): the fused Pallas/Triton star kernel, one program = one orbit × 128 stars, the
  accumulators in registers. 11-05: tile-level skip `skip=('tile', thr)` from per-tile centre and radius rows; a
  `CompilerParams` fallback for older jax.
- `integrates_star_fused.py` (new, 11-04): the integrator that calls the fused kernel.
- `integrates_star.py` (add-only, 11-04): the `*_sym_rcut` integrators, with a central hole R < gh_rcut in the GH and
  density channels.
- `model_cluster.py` (add-only, 11-04): `build_model_cluster_pm_star_sym_rcut` and its `_fused` variant.
- `model_cluster_hybrid.py` (new, 11-04): `make_cluster_hybrid_aic`, θ = (M_bh, ML, M_rem, a_rem, inc_deg,
  log10_lambda) → the hybrid AIC in one jit. Stages `pass1`, `pass2`, `pass2_one_star`, `solve`, `model_batch`,
  `objective`. Options, all defaulting to the earlier behaviour:
  - 11-04: `star_kernel`, `star_skip`, `star_interpret`, `linsolve`, `star_sort` (`_tile_order`), `pass1_N_max`,
    `model_batch`;
  - 11-05: `solve_precision`, `pass2_N_max`, the `objective` stage, `lambdas` (several λ per library);
  - 11-20: `meff_star` ('cv' default, or 'boot_centred'), `star_rings`, `n_draw_star`, `boot_seed`; `_ring_density`;
    later the same day `aic_precision` (the AIC terms in full float32; default None = unchanged).
- `nnls_star.py` (add-only):
  - 11-04: the two-stage AIC (`solve_logsplit_aic`, `aic_terms`, `cv_folds`, …) and `solve_logsplit_aic_lin`
    (`linsolve='inv'` or `'chol'`);
  - 11-05: the `precision` option, `logsplit_fit_objective`;
  - 11-06: `solve_logsplit_realisations` (refits to data realisations, for σ_ΔAIC);
  - 11-20: `centring_weights`, `solve_logsplit_aic_boot`, `aic_terms_boot`.
- `model.py`: feature tags only: `cluster_star_rcut`, `cluster_hybrid_aic`, `cluster_star_fused`,
  `cluster_hybrid_speed`, `cluster_hybrid_speed2`, `cluster_hybrid_lambdas`, `cluster_hybrid_sigma`,
  `cluster_hybrid_meff_boot`, `cluster_hybrid_aic_precision`.

### 1.2 Workstream scripts and notebooks (`SchwarMAX-OmegaCen/discrete_test/`)
- Checks of the model and kernels: `test_rcut.py`, `check_r10_dict.py`, `aic_two_stage_test.py`,
  `test_hybrid_model.py`, `test_hybrid_ics.py`, `test_star_kernel_pallas.py`, `test_star_fused.py`,
  `test_hybrid_fused.py`, `test_star_tile_skip.py`, `skip_fraction.py`, `solver_speed_test.py`,
  `test_hybrid_lambdas.py`, `test_realisations.py`, `test_meff_boot_pipeline.py`, `test_emulator_hm.py` (synthetic
  history-matching test, 11-20).
- Colab notebooks, each with its builder and CPU smoke test (`build_*_nb.py`, `test_*_nb.py`):
  - `SchwarMAX_OmegaCen_hybrid_timing.ipynb`, `_hybrid_speed.ipynb`, `_hybrid_speed2.ipynb`: speed;
  - `_hybrid_grid.ipynb`: the Sobol design run;
  - `_sigma_daic.ipynb`: the AIC temperature;
  - `_meff_compare.ipynb`, `_meff_bootstrap.ipynb`: the m_eff estimators;
  - `_meff_boot_pipeline.ipynb` (11-20): the check of the new bootstrap option, **not yet run on the L4**;
  - `_hybrid_hm.ipynb` (11-20, later): the new pipeline with history matching and the fixed emulator, **not yet run
    on the L4**.
- Analysis: `emulator_sobol.py` (GP emulator, emcee, the design-weighted corner), `emulator_hm.py` (the history
  matching and the fixed emulator, 11-20), `corner_meff_compare.py`,
  `best_model_figures.py` (GH maps and PM histograms of the best model).

### 1.3 Results
- L4 runs, `results/discrete_test/`: `l4_hybrid_timing_v1_xla_kernel.txt`, `l4_hybrid_timing_v2_fused_kernel.*`,
  `l4_hybrid_speed_v3.*`, `l4_hybrid_speed2.*`, `l4_sigma_daic_sobol_v1.ipynb`, `l4_meff_compare_sobol_v1.ipynb`,
  `l4_meff_bootstrap_sobol_v1.ipynb`; laptop logs `test_*.log`, `skip_fraction.*`, `solver_speed_test*`.
- The Sobol run: `ocen_dynamics/results/sobol_v1_20261106/sobol_v1/` (1024 models: `results.jsonl`, `grid.json`, the
  best-λ weights, `profiles.png`).
- Analysis products, `results/grid/sobol_v1/`: `sigma_daic_summary.json`, `emulator_cv.json`, `posterior_*`,
  `corner_*.png`, `corner_meff_compare.json`, `best_model_*`, `meff_compare.jsonl`. (`meff_bootstrap.jsonl` is on
  Drive only; its numbers are in the executed notebook.)
- Page for colleagues (private): https://claude.ai/artifact/W2zbVutgMzzcEWM9Q6oHC9.

### 1.4 Docs and memory
- `docs/devlog_omegacen.md`: entries 2026-11-04 … 2026-11-08 and 2026-11-20.
- `discrete_test/README.md`: status items 1–6 of the hybrid MCMC.
- `ocen_dynamics/CLAUDE.md` (new): the working rules (catch up and restate after compaction; back every claim).
- Auto-memory `float32_gpu_only.md`: the TF32 lesson.

## 2. Decisions taken, with the evidence

- **Speed settings (round 2):**
  - the `'inv'` solve in full float32 (`solve_precision='highest'`);
  - 900 ADMM iterations (6 × 100 in stage A, 3 × 100 in stage B);
  - tile skip at 8, stars in compact sky tiles, pass 1 at 500 steps.
  - L4: 18.9 s for one model, 16.8 s per model with 4 per call, from 47.1 s (237 s with the first XLA kernel).
  - AIC −0.10 and ln L −1.35 against the converged baseline, **measured at the truth model only**.
- **TF32:** on the L4, JAX matmuls default to TF32. The `'inv'` solve was wrong (χ²_kin +137) until run at
  `'highest'`.
- **Pass 1 stays**, at 500 steps (1.43 s, AIC +0.85). The PM GH rows are centred on the model's own mean PM, because
  the data PMs have each bin's mean removed. Without it, the χ² at the truth was worse by 132 (flat mock).
- **The counter-rotating twins stay.** Each twin is the reflection y → −y of the same integration, so dropping them
  saves no integration. A library without retrograde orbits can't fit a mildly rotating cluster.
- **Free parameters:** M_bh, M/L, M_rem, a_rem, i; λ chosen per model from log10 λ ∈ {0, 1, 1.5, 2, 2.5, 3}, all on one
  library.
- **Design:** 1024 scrambled Sobol points (seed 20261105, extensible by prefix):
  - log-uniform M_bh 10²–10⁵ (10² acts as no BH);
  - log-uniform M_rem 10^4.5–10^6.2 and a_rem 0.5–2 × truth;
  - M/L 0.85–1.15 × truth;
  - i 95–154°, one side only (you judged i and 180° − i indistinguishable).
  - The AIC and the plain −2 ln L are both saved.
  - Run: 1024/1024 models, 33.0 s each, 9.4 h. Best AIC 46008.1 (#766). The 20 best all pick log10 λ = 2 or 2.5.
- **Temperature:** one joint S² = σ_ΔAIC = 34.3 (8 best models, 28 pairs, 32 realisations).
  - Separate GH and star temperatures were rejected on 11-20. The two parts are 21.7 and 24.9, correlated +0.04, so
    splitting would narrow the posterior by ~20% in width while the rescaled noise grows to 1.43: overconfidence.
- **Posterior:** the design points weighted by exp(−ΔAIC/2S²), ESS 71. Every truth lies inside its 16–84% range.
  - The GP emulator is not used: CV rms ~60 within 100 of the minimum, and a spurious minimum at the box edge.
  - With and without m_eff, the weighted posteriors are almost the same (log M_bh median 3.86 / 3.72).
- **m_eff_kin:** Thomas & Lipka stays (the reference on the GH maps).
- **m_eff_star:** the model-centred bootstrap is chosen.
  - 40-model test: mean 88.6, noise 1.9, spread 6.3, slope against the star misfit −0.218. Cross-validation: 122.4,
    3.2, 11.2, −0.377.
  - Implemented as an option; cross-validation stays the default until the L4 check (§5).

## 3. Discussed but left unchanged

Each item: what was said, the evidence, and what would decide it.

- **Discretise only inside 5″** (11-20).
  - Not established. The BH and no-BH models' histograms differ visibly only in the 0–2″ tails, but that is a
    figure, not a measured split of the signal.
  - ln L_star depends on all parameters, measured over the 187 plausible models (ΔAIC < 340). R² of ln L_star against
    log M_bh alone, linear in the 5 parameters, and quadratic:
    - at λ = 100: 0.09, 0.40, 0.71;
    - at each model's best λ: 0.08, 0.32, 0.56.
  - Speed: an estimate of ~20% (star term 5.4 s → ~1.4 s of 18.9 s), from the measured stage times.
  - Would need GH maps with a 5″ hole, and a star file with R_MAX = 5.
  - Decider, proposed, not run: ln L_star summed ring by ring (0–2, 2–5, 5–10″) for #766 against #15 (the best no-BH
    model) and a few more pairs.
- **Why the cluster model is slower than the galaxy model** (11-20).
  - From the settings in the code, the cluster bins ~5× more sample-channels:
    - galaxy: 7500 orbits × 4 copies, 1800 steps, 2 samples per step, 1 channel;
    - cluster: 5500 orbits, 4000 steps, 4 samples per step, 3 channels, ×2 for the twins.
  - Its throughput is about the galaxy's.
  - Levers, all untested: 2 samples per step for the GH binning (the star kernel keeps 4); the twins' GH maps by
    reflection (needs a symmetric pixel grid); fewer steps for the outer orbits.
  - Estimate: pass 2 8.8 s → 2–3 s, a model ~19 s → 10–12 s.
  - Decider, offered, not built: an L4 run timing pass 2 with each item switched off.
- **Dropping the twin columns** (5500 instead of 11,000 columns).
  - Estimated 18.9 → ~14 s per model.
  - Proposed test, not run: the same libraries with and without the twin columns; solve time, AIC pieces, and the
    BH-mass ΔAIC on two IC seeds.
- **Dropping pass 1** via per-orbit PM velocity histograms (one integration plus a second solve). Proposed, not
  tested.
- **Emulator fixes and the adaptive design (history matching): IMPLEMENTED later on 11-20** at your request, going
  straight to the run without the bootstrap check (`emulator_hm.py`, `SchwarMAX_OmegaCen_hybrid_hm.ipynb`; devlog
  2026-11-20 later).
  - The emulator: targets capped at 3 T, a quadratic mean, rotated axes, noise sd ≥ 5, length scales ≥ 0.05, and its
    sd calibrated by cross-validation.
  - The waves: 256 points first, then waves of 230 points in the region plus 26 anywhere in the box.
  - The posterior: summed over 2¹⁸ Sobol points, emcee, and the design-weighted models.
  - The new run starts from scratch, because the 1024 `sobol_v1` points use cross-validation.
- **The BH-mass check of the speed settings** against converged ones (so far only at the truth).
- **An IC set mixing inclinations.** ICs drawn at i = 132° favour nearby models by ~15 in AIC
  (`test_hybrid_ics.py`).
- **The MCMC notebook.**
- **The BH centre (x0, y0) as two free parameters.** Decided in `PLAN.md` §2 (2026-10-21) and costs ΔlnL ~5.5 at
  2e4 Msun if fixed; not in `make_cluster_hybrid_aic`.
- **The Gaia − HST mean-PM channel** in the PM h1 rows: deferred by you on 10-23.
- **The edge-on caveat** (listed as a later item on 11-04, not examined).
  - In the star kernel, a ring's density at a star's sky position is K_h / (2π R* |n_z|), with n_z = cos i the line
    of sight's z-component. It diverges edge-on (i = 90°).
  - The design starts at i = 95°, where |n_z| = 0.087, a factor 11.5 (computed, not tested for accuracy).
- **Radius-dependent flattening of the mock:** offered on 10-22, unanswered.
- **The regression gate** before any commit: not run (nothing committed).
- **`ocen_dynamics/mocks_flat/pm_correction_effect.py`:** I offered to delete it (10-28); unanswered, still there.
- **The star m_eff coupling to misfit:** you judged it probably unavoidable. The model-centred bootstrap weakens the
  slope (−0.218 against −0.377) but doesn't remove it.

## 4. Issues found (not from this session's changes)

- **`nnls.py` in the working tree** (uncommitted, 2026-11-19, not ours).
  - It replaces the division floor `+ 1e-8` with `+ 1e-12 max|σ|` in the existing ADMM solvers. Pass 1 and pass 2
    use them, so the starting weights of the two-stage solve change.
  - On the 50 + 5 test library: AIC +9.1, χ²_kin +10.2.
  - With the committed `nnls.py` first on the import path, the cv path reproduces the 2026-11-05 reference in all five
    numbers to 0.01.
  - Runs with the new file are not like-for-like with the Sobol run.
- **`model_batch` against a single model at the same θ:** −126 (cv path) and −123 (boot path) in AIC on the 55-orbit
  library.
  - It's the vmap rounding-order chaos of 11-04: one orbit and its twin differ by ~60%.
  - Not measured on the full library.
- **`aic_terms` at the default matmul precision:** in both m_eff paths the model evaluates them in TF32 on the L4.
  The check notebook measures the effect.
- **The bootstrap's shortcut under-converges on the tiny library.**
  - Base and replicas are started from the fit and run 3 × 100 iterations. That gave −1.27 on average against the
    test's method on the same draws; 6 × 100 gave −0.07.
  - The full library is checked on the L4.

## 5. Next run

(Superseded later on 11-20: you chose to run `SchwarMAX_OmegaCen_hybrid_hm.ipynb` directly. Upload `model.py`,
`model_cluster_hybrid.py`, `nnls_star.py`; its section 5 compares wave 0 with `sobol_v1`. The check below stays
available.)

- Upload `model.py`, `nnls_star.py`, `model_cluster_hybrid.py` to the package folder on Drive. Keep the Drive
  `nnls.py` as it is, for comparability with the Sobol run (the notebook prints which one it loads).
- Run `discrete_test/SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb`: the first 12 of the 40 test models, 3 keys each,
  about 12 minutes plus compilation (an estimate). Resumable.
- It reports:
  - the pipeline against the test's method, and 6 × 100 stage B, on the same draws;
  - the noise;
  - stage = direct call;
  - the boot path against the cv path;
  - TF32 in the AIC terms;
  - mean, spread and slope across models;
  - the solve times.
- Then: decide the m_eff_star default and the stage-B iterations, and build the adaptive design with it.
