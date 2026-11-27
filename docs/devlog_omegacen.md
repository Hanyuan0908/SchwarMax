# Dev log: SchwarMAX-OmegaCen

## 2026-10-21: workstream created

- New folder `SchwarMAX-OmegaCen/` with `README.md`, `PLAN.md` and a local `.gitignore` (`data/`).
  No change to the shared package or to the root `.gitignore`. Nothing committed.
- `PLAN.md` records the decisions:
  - **Likelihood:** a hybrid of ln P(v|x) for the 635 clean stars inside 5", Gauss–Hermite χ² outside, and density.
  - **Solver:** ADMM with a split for the log term (closed-form update). Sequential-NNLS prototype first.
  - **Package additions needed:**
    - cluster scales and units;
    - Plummer remnants and a black hole in the potential;
    - centrally oversampled initial conditions;
    - azimuthal images for axisymmetry;
    - proper-motion Gauss–Hermite channels;
    - several bin mappings;
    - a log-spaced 3-D grid;
    - a central-star accumulator;
    - a new loader.
- Mock data copied into `data/mocks_df/` (64 MB): two spherical, non-rotating DF models of omega Cen
  (no BH; 2e4 Msun BH) with truth tables. They were built in `python_script/ocen_dynamics/mocks/`.

## 2026-10-21: orbit integrator tested at cluster scales

`SchwarMAX-OmegaCen/integrator_test/` (`make_reference.py`, `test_integrator.py`). The new module
`SchwarMAX-OmegaCen/cluster_integrator.py` is a workstream-only per-orbit-scaled copy of the BS2(3) step. The shared
package is untouched.

**Set-up.**
- Potential: omega Cen DF model with a 2e4 Msun BH. Its JAX interpolation matches AGAMA to 5e-10 in force.
- Orbits: 158, drawn from the DF at 0.002–50 pc, including the fastest stars near the BH. Their circular
  periods span 30 yr to 15 Myr.
- Scoring: against exact quantities from the potential (time-averaged radial distribution, apsidal angle)
  and AGAMA DOP853 at accuracy 1e-12.

| setting | valid | max dE/E (median) | L1 radial distr. (binned / interpolated) |
|---|---|---|---|
| build_model_acc defaults (dt_min 1e-5 Gyr, atol 1e-7, rtol 1e-4, dR 1e-3 kpc) | 8% | — | — |
| same, globally shrunk (dt_min 1e-7, atol 1e-10, dR 1e-6) | 59% | 2e-3 | 0.06 / 0.03 |
| same, floors removed (dt_min, atol 1e-14; dR 1e-6) | 96% | 6e-3 | 0.08 / 0.05 |
| per-orbit scaled, rtol 1e-4 | 94% | 7e-3 | 0.08 / 0.06 |
| per-orbit scaled, rtol 1e-5 | 99% | 4e-4 | 0.022 / 0.007 |
| per-orbit scaled, rtol 1e-6, 20000 steps | 99% | 8e-5 | 0.007 / 0.004 |
| AGAMA reference | 100% | 3e-7 | 0.002 |

**Findings.**
- **Default settings fail.** Every orbit inside 3 pc stalls at dt_min with err_norm > 1, is flagged invalid,
  and is zeroed in the library without warning.
- **Global shrinking is not enough.** dt_min stays longer than the periods of BH-dominated orbits.
- **Removing the floors works.** The package integrator then behaves exactly like the per-orbit version:
  trajectories are identical bit for bit. So no new integrator is needed.
- **Accuracy is set by rtol.** rtol = 1e-4 gives ~1% energy drift and ~8% of each orbit's time in the wrong
  radial bin. rtol 1e-6 needs ~300–700 accepted steps per circular period, so ~20000 steps for 50 periods;
  this costs 0.4 s for 158 orbits on CPU.
- **Scoring caveat.** Taking dt by differencing `t_traj` (`jnp.cumsum`) does not give exact zeros for
  rejected steps. Take acceptance from the unchanged state instead.

**Still galaxy-scale in `build_model_acc`.**
- dt_min/dt_max, atol, rtol and N_step_per_orb are hard-coded.
- `estimate_orbital_timescale` uses dR = 1e-3 kpc and floors R at 2 pc.
- The initial-condition jitter uses d_scale = 0.1 kpc and v_scale clipped to 1–15 km/s.

## 2026-10-21: cost vs accuracy, BS2(3) vs Dormand–Prince 5(4)

**Set-up.**
- Script: `SchwarMAX-OmegaCen/integrator_test/rtol_scan.py`; figure `figures/rtol_scan.png`.
- Scheme added: `cluster_integrator.integrate_dopri5_scaled_traj` (workstream only; 6 force evaluations per
  attempted step, step factor err^-1/5).
- Orbits and potential as before; per-orbit scaled tolerances.
- Scoring: energy drift after 20 circular periods, and the cost in force evaluations per period (including rejected steps).

| scheme, rtol | force evals / period (median) | max dE/E after 20 periods: median, p90 | orbits <= 1e-4 | fast stars <= 1e-4 | L1 radial (dt-weighted ends / 4 Hermite sub-samples) |
|---|---|---|---|---|---|
| BS23 1e-4 | 305 | 2.5e-3, 3.2e-2 | 0% | 0% | 0.063 / 0.030 |
| BS23 1e-5 | 574 | 2.8e-4, 4.8e-3 | 25% | 0% | 0.022 / 0.009 |
| BS23 3e-6 | 809 | 8.3e-5, 1.4e-3 | 53% | 0% | 0.014 / 0.006 |
| BS23 1e-6 | 1132 | 2.7e-5, 4.8e-4 | 74% | 0% | 0.010 / 0.004 |
| DOPRI5 1e-6 | 351 | 2.7e-5, 2.5e-4 | 79% | 33% | 0.075 / 0.016 |
| DOPRI5 1e-7 | 522 | 1.5e-6, 1.6e-5 | 97% | 94% | 0.041 / 0.010 |
| DOPRI5 1e-8 | 720 | 9.0e-8, 1.3e-6 | 100% | 100% | 0.027 / 0.007 |

**Findings.**
- For |dE/E| <= 1e-4 over 20 periods, DOPRI5 at rtol 1e-7 is ~2x cheaper than BS23 at rtol 1e-6, and far more
  accurate. No BS23 tolerance in the scan reaches the target for the fast stars.
- **Step budget.** DOPRI5 1e-7 takes ~87 attempted steps per period (fast stars ~190), so 20 periods need
  ~1,700–3,800 steps.
- **Binning.** DOPRI5 steps are long, so dt-weighted endpoint binning is poor. 4 cubic-Hermite sub-samples per
  step, from the stored x and v, fix it at no extra force cost.
- **Time averaging.** With sub-sampling, the time-averaged distribution is limited by the finite number of
  periods, not by the integrator.

## 2026-10-21: Dormand–Prince 5(4) with dense output added to the package (not committed)

**What was added.**
- `integrates.py`, appended after all existing code, which is unchanged:
  - `integrate_adaptive_barred_chunked_dopri5`, `integrate_adaptive_batch_chunked_dopri5`, and their vmaps
    `_integrate_adaptive_chunked_dopri5_vmap` and `_integrate_adaptive_batch_chunked_dopri5_vmap`;
  - the tableau `_DP5_A/_DP5_B/_DP5_E` and the 4th-order continuous extension `_DP5_DENSE_P` (scipy RK45.P).
- `model.py`: one feature entry, `'dopri5_dense'`, in `SCHWARMAX_FEATURES`.
- `git diff` removes no line from either file.

**How it differs.**
- The functions are drop-in counterparts of the BS2(3) chunked integrator, with the same arguments plus `n_sub`
  (static, default 4), and the same outputs.
- The binning, 4-fold images, GH sums, T-normalisation and validity code were copied from the original source
  text.
- Only the step changes. Each step gives n_sub dense-output states at x = (j + 1/2)/n_sub, each with weight
  dt/n_sub, instead of one end state with weight dt.
- The coefficient tables are tuples, turned into arrays inside the function, so they take the precision in
  force at trace time.

**Validation.** `SchwarMAX-OmegaCen/integrator_test/compare_dopri5_package.py` compares new with old on the same
ICs, grids and rotation, against old at rtol 1e-7.

- Cases: (A) a rotating barred potential (NFW + MN + logarithmic bar, Omega 40/Gyr, 300 orbits);
  (B) omega Cen with a 2e4 Msun BH (158 orbits).
- Totals: summed over orbits and bins, new/old = 1.0000 (surface density, h0) and 0.9999–1.0006 (Rzphi).
- Per orbit (median, rtol 1e-7): 1.4–2.0% (A) and 1.6–3.1% (B). This is below the floor from integrating a
  different length of time (old with half the steps): 3.4–8.7% and 3.5–6.1%.
- Summed over orbits: 0.3–0.8% (A) and 0.4–1.7% (B), against floors of 1.1–2.2% and 1.0–3.4%.
- No systematic difference.

**Regression gate.** `SchwarMAX-Nbody/test_regression_projected.py` PASSED (all four notebooks, |dlogL| < 1e-5).

**Settings guidance** (rtol_scan.py, dense_output_test.py).
- At the same cost per period (DOPRI5 rtol 1e-6, 351 force evaluations per period, vs BS23 rtol 1e-4, 305),
  the energy error is ~100x smaller (2.7e-5 vs 2.5e-3 after 20 periods).
- For <= 1e-4 on essentially all orbits, use rtol 1e-7: ~87 steps per period for omega Cen, ~110 in case A.
- n_sub = 4 costs ~6% more than 1 in the integrator.

**Not done yet.** No builder uses the new functions; `build_model_acc*` still call the BS2(3) path.

## 2026-10-21: more periods for the same force budget (rtol_budget_scan.py, ej_conservation.py)

Galaxy test potential (rotating log bar), against production (BS23 rtol 1e-4, 5000 steps, 15,000 force
evaluations): 41 periods, max |dE_J/E_J| median 1.0e-3, p90 2.3e-3, worst 8.4e-3.

| DOPRI5 setting (n_sub 4) | force evals | periods | max dE_J/E_J: median / p90 / worst |
|---|---|---|---|
| rtol 3e-5, 2500 steps | 15,000 | 73 (1.8x) | 1.6e-4 / 5.4e-4 / 5.5e-3 |
| rtol 5e-5, 2500 steps | 15,000 | 79 (1.9x) | 3.6e-4 / 1.4e-3 / 1.0e-2 |
| rtol 6e-5, 2500 steps | 15,000 | 83 (2.0x) | 4.8e-4 / 2.1e-3 / 2.4e-2 |
| rtol 6e-5, 2300 steps | 13,800 | 76 (1.85x) | 4.5e-4 / 2.0e-3 / 2.2e-2 |
| rtol 1e-4, 2500 steps | 15,000 | 91 (2.2x) | 8.8e-4 / 4.2e-3 / 3.9e-2 |

- **Galaxy:** twice the periods at the same cost is possible, but only the median E_J improves (2–3x); the
  tails match or exceed production.
- **omega Cen:** loosening rtol hurts fast. At rtol 1e-5 the median drift is 1.5e-3 and the worst 0.2, so keep
  rtol 1e-6–1e-7 and pay for more periods with more steps.

## 2026-10-21: galaxy default fixed; Fourier counterparts added

- **Defaults and guard.** The new functions default to rtol = 2e-5, with N_max = 1800 recommended for
  galaxies. They raise a ValueError when N_max is not a multiple of chunk_size.
- **Fourier counterparts.** `integrate_adaptive_barred_chunked_fourier_dopri5`,
  `integrate_adaptive_batch_chunked_fourier_dopri5` and their vmaps were generated from the Fourier source
  text; only the step and the sampling change.
- **Validation.** `validate_galaxy_default.py` runs the rotating-bar stand-in with the builders' atol and dt
  bounds, through both package paths:
  - force evaluations: 10,800 vs 15,000;
  - periods completed: 47.5 vs 41.3;
  - E_J drift (median / p90 / worst): 6.1e-5 / 2.0e-4 / 1.0e-3 vs 1.0e-3 / 2.3e-3 / 8.4e-3;
  - library vs BS2(3) at rtol 1e-7: closer than production on both paths. Fourier ring coefficients: 6.2% per
    orbit and 2.5% summed, vs 14% and 5.3%.
- **Regression gate** passed again.
- **Note for the projected workstream** added in `devlog_projected.md`.

## 2026-10-21: float32 (GPU) check

The user runs SchwarMAX on GPU in float32 only, so every setting must hold in float32. The scripts
`float32_check.py` and `float32_normscale.py` integrate entirely in float32 (`jax_enable_x64` off), then
measure E_J in float64 with NumPy copies of the potentials. Each run uses 4000 steps; drift is max
|dE_J/E_J|.

- **Galaxy default** (DOPRI5, rtol 2e-5, 1800 steps) holds in float32: 48 periods, drift 6.2e-5 / 2.0e-4 /
  1.5e-3, against production BS2(3) at 1.0e-3 / 2.4e-3 / 7.3e-3. Kahan summation changes nothing.
- **omega Cen with a 2e4 Msun BH** (158 orbits, 18 fast) does not reach 1e-4 in float32:

| float32 scheme | periods (median / p10) | drift median / p90 / worst | <=1e-4 | <=1e-3 | fast <=1e-4 |
|---|---|---|---|---|---|
| DOPRI5 component scale, rtol 1e-6 | 56 / 23 | 2.0e-4 / 5.7e-4 / 4.1e-3 | 30% | 96% | 6% |
| DOPRI5 component scale, rtol 3e-6 | 79 / 32 | 5.2e-4 / 2.6e-3 / 3.0e-2 | 2% | 71% | 0% |
| + Kahan, rtol 1e-7 (step collapse) | 11 / 2.4 | 2.1e-5 / 1.6e-4 / 4.3e-4 | 80% | 100% | 6% |
| + Kahan, rtol 3e-7 | 28 / 7.1 | 7.0e-5 / 2.9e-4 / 9.4e-4 | 64% | 100% | 6% |
| norm scale (radius, speed), rtol 1e-6 | 78 / 31 | 3.8e-4 / 1.3e-3 / 3.9e-2 | 4% | 83% | 0% |
| norm scale, rtol 3e-7 | 59 / 23 | 1.8e-4 / 4.2e-4 / 7.2e-3 | 28% | 97% | 0% |
| norm scale, rtol 1e-7 | 36 / 12 | 7.6e-5 / 3.0e-4 / 2.8e-3 | 63% | 99% | 0% |
| norm scale + Kahan, rtol 1e-7 | 35 / 13 | 7.3e-5 / 2.7e-4 / 2.7e-3 | 65% | 99% | 17% |
| (float64 reference: component scale, rtol 1e-7) | 45 / 19 | 3.1e-6 / 1.6e-5 / 2.0e-4 | 96% | 100% | 94% |

- **Component error scaling at tight rtol.** In float32 the error estimate of near-zero components is rounding
  noise, so steps collapse: only 11 periods at rtol 1e-7. Scaling by the radius and the speed
  (`integrate_dopri5_normscale_traj`) avoids the collapse. On the galaxy it is worse at the same cost
  (rtol 2e-5: 8.0e-4 median), so the galaxy default keeps component scaling.
- **Compensated (Kahan) state summation** barely helps. The floor is the error control near float32 precision
  plus drift that grows over many periods, not rounding in the state update.
- **Conclusion.** In float32, adaptive RK for omega Cen gives median ~1e-4 and ~1e-3 for 96–99% of orbits; the
  fast (BH-plunging) orbits stay above 1e-4. The float64 recommendation (rtol 1e-7) is not usable on GPU.
- **Options** (awaiting the user):
  1. Measure whether ~1e-3 drift matters for the time-averaged library in float32 (cheap check).
  2. Prototype a float32-friendly time-transformed (logH) symplectic leapfrog, possibly with Yoshida 4th-order
     composition (Mikkola & Tanikawa 1999; Preto & Tremaine 1999): bounded energy error, exact Kepler orbits,
     fixed fictitious-time steps (no rejections, GPU lockstep).

## 2026-10-21: is the float32 library good enough for the omega Cen data? (library_test/)

**Question.** Can the package's DOPRI5 integrator at the best float32 tolerance be used for omega Cen, given the data
errors? The float32 energy floor (~1e-4 median) matters only if it changes the model's predictions.

**Test** (`SchwarMAX-OmegaCen/library_test/`; all in the ocen_bar environment).
- `make_ics.py`: 12,000 orbits drawn from the `ibh20000` DF (2e4 Msun BH), with defensive importance sampling
  in radius (half from the mass profile, half log-uniform in 0.001-99 pc; effective sample size 7,864;
  2,503 orbits start inside 0.1 pc). The weighted library reproduces the DF.
- `lib_float32.py`: the package step (`cluster_integrator.integrate_dopri5_dense_traj`, identical to
  `integrates.*_chunked_dopri5`) entirely in float32. Settings: 4000 steps, 4 dense samples per step,
  atol and dt_min 1e-14, dt_max 3e-3 Gyr, dt_init T_circ(E)/100, the package's validity cut.
  `--f64` runs the same in float64.
- `lib_reference.py`: an exact float64 library, DOPRI5 at rtol 1e-10 landing exactly on the float32 sample
  times. It has the same weights and the same random projections (2 random rotations per sample), so the two
  differ only through the integration. Reference drift: median 2e-9, worst 3e-6.
  - A second reference with an independent rotation seed is the **control**: an equally valid exact library.
- `compare.py` measures each difference in units of the data errors. The channels: GH V, sigma, h1–h4 (about
  the base Gaussian, as SchwarMAX fits them) in the 238 PM bins, the 30 central bins and the 181 MUSE bins;
  mass per bin; tail fractions; and the individual-star ln P(mu | R) for the 635 clean stars inside 5", both
  data and mock.
  - Context: the library's Monte Carlo noise (half split) and the BH signal (2e4 minus no BH,
    significance tables).
- `plot_library_test.py` -> `figures/library_test_rtol1e-06_N4000.png`.

| float32 run (4000 steps) | valid | periods median / p10 | drift median / p99 / worst | GH: max per-bin abs(z); max sqrt(sum z^2) (zoom) | max abs(mean z) | mass, max rel. | star term: rms dlnP per star, data / mock |
|---|---|---|---|---|---|---|---|
| rtol 3e-7 | 99.1% | 39 / 14 | 7e-5 / 6e-4 / 9e-3 | 0.42; 1.27 (1.16) | **0.20 (bias)** | 2.2e-2 | 0.067 / 0.072 |
| **rtol 1e-6** | 99.99% | 74 / 36 | 2e-4 / 1.4e-3 / 4e-2 | 0.28; 0.68 (0.55) | 0.016 | 1.8e-2 | 0.074 / 0.084 |
| rtol 3e-6 | 99.96% | 102 / 53 | 6e-4 / 7e-3 / 0.24 | 0.36; 0.95 (0.64) | 0.028 | 1.4e-2 | 0.086 / 0.078 |
| float64, rtol 1e-6 | 99.99% | 86 / 46 | 9e-5 / 1.3e-3 / 4e-2 | 0.19; 0.50 (0.44) | 0.024 | 8e-3 | 0.072 / 0.069 |
| control (re-drawn projections, exact) | | | | 0.59; 1.63 (1.23) | | 1.8e-2 | 0.093 / 0.108 |
| library noise (12,000 orbits, half split) | | | | 0.54; 3.53 | | | 0.083 / 0.076 |
| BH signal (2e4 Msun minus no BH) | | | | 1.02; 5.2 (1.12 zoom) | | | |

**Findings.**
- **float32 at rtol 1e-6 is good enough.** In every channel the float32-minus-exact difference is below 0.3 data
  errors per bin and has no mean offset. It is smaller than the difference between two equally valid exact
  libraries (the control) in 11 of 12 channel rows, and equal in the twelfth. It is also smaller than the
  library's own Monte Carlo noise.
  - The differences are projection noise. Phase drift (~0.1 rad after 74 periods) moves samples along their
    orbits, which re-randomises the projection. The orbits themselves (E, L to ~2e-4) barely change.
  - Float64 at the same rtol gives the same level of difference, so float32 costs nothing here except ~15% fewer
    periods for the same steps (74 vs 86).
- **The tightest tolerance is the worst in float32.** At rtol 3e-7, 105 near-circular orbits at ~0.3 pc stall
  (step collapse in the component error norm), complete fewer than 5 periods and are dropped by the validity
  cut. They hold 0.05% of the mass, all inside the central bins, so the central sigma and h4 shift by ~0.1 data
  errors on average.
- **rtol 3e-6** gives more periods, but its drift reaches 0.24; its library is still unbiased. rtol 1e-6
  (24,000 force evaluations per orbit) is the choice.
- **Fast stars.** The expected numbers of stars above 2.0–3.5 mas/yr in 0–1", 1–3" and 3–5" change by at most
  0.13 (rtol 1e-6), against a library noise of up to 0.7.
- **Caveat for the star term (not about precision).** Two equally valid exact libraries give star ln L that
  differ by 1–5 in total and by 0.2–0.4 per star inside 1". With 12,000 orbits and 2 projections per sample,
  that noise is comparable to the BH-mass signal of the star term. The production library needs many more
  projections per sample (azimuthal images), more orbits, or a smoother kernel; check this before fitting.
- The per-run step sizes (`*_dts.npy`, 200–380 MB each) were deleted after the references were built; rerun
  `lib_float32.py` to regenerate them.

## 2026-10-21: an inner "wall" near the BH? (analysis only, nothing changed)

- **Scales** (D = 5.36 kpc): 1" = 0.026 pc. The innermost observed star (clean or not) is at R = 0.27" =
  0.007 pc, and it is the fastest (4.4 mas/yr, ~112 km/s). The BH sphere of influence (M_*+rem = M_bh) is
  ~1 pc (37").
- **The integrator does resolve r ~ 0.001 pc.** DOPRI5 is scale-free: orbits with r_peri < 1e-4 pc had a median
  float32 drift of 1e-3 and completed 35 periods.
- **The slow orbits are the eccentric ones, not the close ones.** Orbits with r_peri/r_apo < 0.01 complete
  12–17 periods in 4000 steps (p10–median). They have r_apo ~4 pc and r_peri ~0.01 pc, i.e. they are the
  fast-star orbits, and no wall below the innermost star touches them.
- **Wasted orbits.** In the test, 4.4% of the orbits (weight 8e-8) had r_apo < 0.007 pc and are invisible to
  every observable; this came from seeding down to 0.001 pc.
- **Soft core of radius h.** Time inside h for orbits reaching the innermost star (weighted mean / max):

  | h | weighted mean | max |
  |---|---|---|
  | 1e-4 pc | 3e-4 | 9e-4 |
  | 1e-3 pc | 1e-3 | 3e-2 |
  | 3e-3 pc | 1e-3 | 0.17 |
- **Recommendation.**
  - Seed no orbit with r_apo below ~R_min/2 (~0.0035 pc).
  - Optionally soften the BH inside h ~ 0.001 pc (0.04", one WFC3 pixel) with a compact kernel, exactly
    Keplerian outside h. That changes no observable, bounds the speed, and guards against r_peri -> 0 orbits,
    which become common in axisymmetric potentials, where L is not conserved.
  - Never remove small-pericentre orbits: they produce the fast stars.

## 2026-10-21: where is the BH? (centre_test/)

Question: are the kinematics inside ~1" usable when the BH position is uncertain by ~1"?
- The AvdM10 centre is quoted at +-1". Häberle+24 put the minimum-mass position 0.4" NW of it and their
  acceleration-fit position 0.77" NE.
- The expected Brownian wander of a 2–4e4 Msun BH in this core is ~0.3–0.5" per axis.
- Offsets below are from AvdM10, x east, y north.

Scripts: `centre_test/bh_position.py` and `plot_bh_position.py`; figure `figures/bh_position.png`; results
`results/bh_position*.json` and `*_maps*.npz`.

**1. Model-free minimum mass** binding the robust fast stars A, C, D (clean, R < 3", v_2D - 3 err > 62 km/s):

| assumed BH position | offset | minimum mass |
|---|---|---|
| AvdM10 centre | 0 | 14,700 Msun |
| best | (-0.30", +0.25") | 8,600 Msun (reproduces Häberle's 8,200 with fewer stars) |
| Häberle acceleration fit | (+0.65", +0.42") | 28,200 Msun |

M_min < 2e4 only within 1.3 arcsec^2; < 4e4 within 6.4 arcsec^2.

**2. Star term of the 2e4 Msun library versus centre offset** (227 clean stars within 3"; R, mu_R, mu_T
recomputed about each trial centre; 0.15" grid):

| library | best offset | AvdM10 vs best | acceleration fit vs best |
|---|---|---|---|
| reference | (-0.30", +0.45") | -5.7 | -11.4 |
| control seed | (-0.30", +0.15") | -6.1 | -9.6 |
| both combined | (-0.30", +0.45") | -5.4 | -9.9 |

- Robust across library realisations: x ~ -0.3", the AvdM10 penalty (dlnL ~ -5.5, i.e. 2 dlnL = 11, p ~ 0.004
  for 2 parameters) and the acceleration-fit penalty (dlnL ~ -10).
- Not robust: y (+0.15" to +0.45"), and the min-mass point (0.0 to -4.9).
- The surface is jagged at the 3–7 unit level between neighbouring cells: library projection noise in the
  kernel P(mu | R) of the few inner fast stars. Localisation is good to ~0.3", not 0.15".

**Conclusion.**
- The inner stars are informative and determine the BH position and mass jointly. The data prefer a BH
  ~0.3–0.5" north-west of AvdM10, among the fast stars and at Häberle's min-mass point.
- Fixing the centre at AvdM10 would cost dlnL ~5.5 at fixed mass and push the mass up. The acceleration-fit
  position is disfavoured.
- Fit the BH position (x0, y0) as free parameters with the star term. Caveats: the result is conditional on
  M = 2e4 Msun, the spherical DF-family library, no separate faint-star tracer, and 3 robust fast stars.

## 2026-10-21: BH wander and a common centre (discussion; recorded in PLAN.md §2)

- The BH's oscillation in the core has a period of 0.56–0.68 Myr, set by the core density alone. Stars at 1"
  orbit 100–350 times faster for M_bh = 5e3–6e4 Msun, so they follow the BH adiabatically.
- In the BH frame, the non-symmetric part of the core force is <= 7e-5 of the BH's pull out to 3".
- Most stars seen at small R are core stars far along the line of sight, and their projected density is flat
  across 0.4".
- Conclusion: model the BH at rest at the centre of an axisymmetric model, and fit the centre's sky position
  (x0, y0) by shifting the observations. No re-integration, no BH orbit.
- The 227 clean stars inside 3" show no bulk motion: (0.6 +- 1.5, 0.6 +- 1.5) km/s.

## 2026-10-21: proper-motion channels in the integrator (step 1 of the GH-only plan)

**Added to the shared package** (add-only; `git diff` removes no line):
- `integrates.integrate_adaptive_barred_chunked_dopri5_pm` and `integrate_adaptive_batch_chunked_dopri5_pm`,
  with their vmaps `_integrate_adaptive_chunked_dopri5_pm_vmap` and
  `_integrate_adaptive_batch_chunked_dopri5_pm_vmap`.
- `model.SCHWARMAX_FEATURES += 'pm_gh'`.

**How the new functions work.**
- They were generated from the source text of the DOPRI5 chunked functions. The line-of-sight path is
  unchanged and returned first, so the new functions are drop-in supersets.
- New arguments (after `n_sub`):
  - `num_PMbin` (STATIC), `pm_bin_mapping` and `num_per_PMbin`: the proper-motion Voronoi bins, on the same
    XY pixel grid as `bin_mapping`;
  - `v0_pm` and `s_pm`, of shape (2, num_PMbin): per-component base Gaussians;
  - `pm_polar` (STATIC, default True).
- With `pm_polar=True` the components are radial and tangential about the projected origin:
  v_R = (X v_X + Y v_Y)/R and v_T = (X v_Y - Y v_X)/R. With `pm_polar=False` they are along the projected
  X and Y axes. Units are km/s.
- Extra outputs: `pm_surface_density` (num_PMbin,) and `pm_h` of shape (2, num_PMbin, 5) = sw_k / T, the
  same un-normalised GH sums as the line-of-sight channel. In the batch function they are averaged over
  realisations like the rest.
- The 11 proper-motion sums use one `segment_sum` per chunk.
- **Bin mappings must keep the trailing -1 sentinel** (length nX*nY + 1). `assign_regular_grid` sends samples
  off the grid to index nX*nY, and without the sentinel JAX clamps them into the last pixel's bin.

**Tests** (`SchwarMAX-OmegaCen/pm_test/`):
1. `test_pm_binning.py` (rotating bar, Omega 40, example Voronoi bins, tilted view; float64 and float32):
   - line-of-sight outputs identical to the parent, element by element;
   - proper-motion outputs equal to an independent NumPy computation from the same dense samples: 1e-13
     (mass) and 3e-10 (h0..h4) in float64, 6e-4 per orbit and 1e-4 summed in float32;
   - polar and Cartesian modes both pass.
2. `omegacen_pm_maps.py` and `compare_with_mock.py`: 12,000 DF orbits of the 2e4 Msun model, randomly
   oriented, float32 with the omega Cen settings, in the 238 HST PM bins (24 s on CPU). The library h1..h4
   of v_R, v_T and v_LOS were compared with the same linear estimator on the DF mock stars (true velocities
   at the real star positions).
   - Bin-averaged differences agree within the noise. Two independent library realisations (seeds) scatter
     by ~0.01 in h2 (~1% in sigma) and <= 0.005 in h1, h3, h4.
   - The least-squares GH fits of the truth table are not the same estimator (histogram fit, free amplitude):
     comparing sigma with them is off by 1–4% in either convention.
3. `time_pm.py`: 1,600 omega Cen orbits x 4000 steps, float32, CPU: 2.49 s (line of sight) vs 3.35 s
   (+ proper motions), i.e. +35%.

Regression gate: see the next entry.
- Regression gate (`SchwarMAX-Nbody/test_regression_projected.py`) after the proper-motion addition: PASSED (all
  notebooks reproduce their pinned logL; |diff| <= 2e-6, tolerance 0.01).

## 2026-10-21: proper motions on the Fourier 3-D block (the omega Cen path)

The first proper-motion functions were built on the regular-grid DOPRI5 integrator, whose 3-D target is a
linear Rzphi grid. The N-body workstream's builder uses the Fourier block instead: log- or power-spaced rings
in R and |z|, even harmonics up to mmax, and close_inner. That block is the one omega Cen needs.

**Added** (add-only; `git diff` removes no line of integrates.py):
- `integrate_adaptive_barred_chunked_fourier_dopri5_pm` and `integrate_adaptive_batch_chunked_fourier_dopri5_pm`,
  with their vmaps.
- They were generated from the Fourier DOPRI5 source text with the same proper-motion block. The arguments
  are the parent's plus `num_PMbin`, `pm_bin_mapping`, `num_per_PMbin`, `v0_pm`, `s_pm` and `pm_polar`.
- The outputs are the parent's 10 (8 for the batch), then `pm_surface_density` and `pm_h`.
- The regular-grid `*_dopri5_pm` docstring now points to this version. The `'pm_gh'` feature comment covers
  both.

**Tests** (`pm_test/`):
- `test_pm_fourier.py`, float64 and float32:
  - Fourier 3-D, surface density, line-of-sight GH, valid and T identical to the parent, element by element;
  - proper-motion outputs identical to `*_chunked_dopri5_pm`, which was checked against NumPy;
  - the batch wrapper's proper motions equal the average over valid realisations (1e-11 in float64). This
    uses regular NFW orbits: in the chaotic bar, the batch's different compilation already moves the
    parent's own line-of-sight outputs by 0.2–1% in float32.
- `omegacen_fourier_rings.py`: 12,000 DF orbits of the 2e4 Msun model, float32, with the omega Cen settings.
  The block uses mmax = 0, 20 x 20 log rings over 0.001–50 pc and close_inner.
  - Mass in the box: library 0.9800, model 0.9806.
  - Beyond 1 pc, ring masses match the model to <= 2–5%. Inside 1 pc, two independent libraries scatter by
    +-5–15% around 1, which is library noise.
  - The innermost cylinders (R < 0.003 pc, a column through the whole cluster) are 0.6–0.9 in both
    libraries: rare passages of heavy outer orbits. Oversample the centre more strongly in the production
    initial conditions.
- Regression gate after the Fourier proper-motion addition: PASSED.

## 2026-10-22: cluster-scale MGE potential (mge_model.py, add-only)

**Decision.** Both the mocks and the data use an MGE of the light, deprojected (axisymmetric, m = 0), as the
stellar potential. The potential is Upsilon x Phi_MGE + Plummer remnants + a point-mass BH, centred on the
BH. The 3-D density target is the Fourier block with m = 0 and close_inner.

**Grid extent.** The box R, |z| < 36 pc holds 95% of the model light (40 pc: 96%; 50 pc: 98%). Use log rings
0.01–50 pc, 20 x 20. The HST PM map reaches +-9 pc.

**Added to `mge_model.py`:**
- `mge_potential_cluster`: the exact 1-D quadrature with the nodes on [0, min(1, 8 sigma/r)] per point and
  Gaussian. The original's fixed [0, 1] is 2% low at r = 1000 sigma and wrong by 98% at 1e4 sigma.
- `get_phi_m_exact_cluster`: no 1 pc floor on Rmin/Zmin, and a node at R = 0. The original starts its R
  nodes at Rmin, so points nearer the axis than Rmin come back as the fill value 0: 100% wrong, at any r.
- `make_mge_funcs_cluster`: m = 0 spline over 0.001–300 pc, plus optional analytic extra components (Plummer,
  BH).
- Deprojection: `deproject_mge(..., R0=0)` makes every Gaussian oblate axisymmetric; no change needed.

**Tests** (`mge_test/`):
- `fit_true_mge.py` (astro312, mgefit 6.2.6): `mge_fit_1d` of the true projected light.
  - 2e4 Msun model: 20 Gaussians, sigma 0.002–33 pc (the BH cusp needs the small ones).
  - No-BH model: 9 Gaussians.
  - Sigma(R) within 1.1% over 0.003–90 pc; total light to 1e-4.
- `test_mge_potential.py` (float64), on the 2e4 Msun model's MGE:
  - MGE vs the true model: 3-D density within 3.3% at 0.003 pc and <= 0.2% beyond 0.02 pc; stellar potential
    within 1.8%.
  - Spline vs direct quadrature, 4000 random points over 0.001–200 pc, m = 0, 80 x 60 nodes:
    - spherical: Phi 3e-8 to 4e-5; acceleration median 4e-5 to 3e-4, p99 <= 1e-3, except 0.85% at
      0.001–0.01 pc;
    - flattened (q' = 0.88 at i = 48 deg, intrinsic q 0.77): acceleration median ~4e-4, p99 <= 1e-3, except
      1.6% at 0.001–0.01 pc, where the BH's force is ~1e3 times the stars';
    - the galaxy-scale `get_phi_m_exact` fails inside 1 pc and near the axis at all r.
  - Cost: ~30 ns per acceleration evaluation (vectorised, CPU).
- Regression gate after the MGE additions: PASSED (all notebooks).

## 2026-10-22: a flattened, rotating mock with a BH (ocen_dynamics/mocks_flat/)

New test data for this workstream: AGAMA, outside the ocen_dm repository. Details in `ocen_dynamics/mocks_flat/README.md`.

**Model.**
- DoublePowerLaw DF fitted to the ibh20000 density and sigma_r/sigma_t, flattened (J_z weight x 1.2: intrinsic q
  0.79–0.88) and rotating (rotFrac 0.85, Jphi0 70). Self-consistent stars, with Plummer remnants 4.1e5 / 3.34 pc
  and a 2e4 Msun point mass.
- Viewed at i = 132 deg. The sense is set by the data's tangential-PM h3; the line of nodes is at PA 284 deg.

**Mock.** The 131k real stars at their real positions and errors, plus HST-like locally corrected PMs, an HST
counts mock and a wide counts sample for the MGE.

**Against the data** (same bins and estimator): sigma within 2–4% in all three components; h3/h4 and the LOS
rotation (3.0/5.0/6.4/7.3 vs 2.6/4.7/6.7/7.3 km/s) match. Fast stars inside 1" are 1.5 above the escape speed per
realisation, against 3 observed (the spherical ibh20000 mock: 1.1).

**Gotchas.**
- AGAMA's `Potential.export` drops the parameters of analytic components (Plummer, point mass).
- A density-only DoublePowerLaw fit cuts off the central velocity tail.
- The Staeckel actions are approximate at 0.03–0.3 pc around the BH.
- Truth files: `ocen_dynamics/mocks_flat/truth/truth_flat_v2_cz1.2_k0.85_j70{.json,_profiles.ecsv}`; the mock and its truth are copied to `SchwarMAX-OmegaCen/data/mocks_flat/` (git-ignored). M_star 2.797e6, M_rem 4.10e5 (3.34 pc), M_bh 2.0e4 Msun; i = 132 deg.
- Rotated to the model frame (PA -> 0): `mock_flat_v2_cz1.2_k0.85_j70_rot_*.fits` (X along the major axis, Y minor; pmX, pmY), modelled with makeRotationMatrix(alpha=0, beta=132, gamma=0); copied to `SchwarMAX-OmegaCen/data/mocks_flat/`.
- **Model-frame maps** (`rotated_maps.py`, `gauss_noise_maps.py`). One 4" grid over +-420". PM: 240 Voronoi bins of ~434 stars; LOS: 184 bins of ~168 stars; this matches the original data maps.
  - Map sets: data, mock (star-level noise), truth (noise-free) and gauss (truth + N(0, data error)).
  - Error maps hold the data and mock bootstrap errors.
  - Mock and data errors agree to 0-7% in median.
  - Caveats:
    - The bootstrap errors of the locally corrected PM V are ~1.7x too large; this holds for the data too.
    - h4 has a -0.2 to -0.5 error estimator bias.
  - Files are in `SchwarMAX-OmegaCen/data/mocks_flat/maps_rot/`.
- **PM components and the tangential sign** (2026-10-22).
  - oMEGACat gives per-star pmra/pmdec. The radial/tangential maps are ours.
  - `integrates.*_pm` with `pm_polar=True` gives v_T positive from +X towards +Y, i.e. towards decreasing position angle on the sky. This is -mu_T of `ocen_dynamics/maps/omegacat_maps.py` (V and h3 flip sign).
  - The first PM test used a non-rotating mock, so it could not see this.
  - The model-frame maps are now in R/T with the integrator's sign (`*_pmRT.ecsv`, default) and also in X/Y (`*_pmXY.ecsv`). The first X/Y-only `*_pm.ecsv` files are superseded.
  - Use R/T: the anisotropy is in sigma_R vs sigma_T at all position angles.

## 2026-10-22: the cluster Schwarzschild builder, first models of the flattened mock

**Package (add-only).**
- `model_cluster.py` (new module) contains:
  - `deproject_cluster_mge`;
  - `make_cluster_potential`: M/L x the unit-M/L MGE spline (0.001 pc–1 kpc) + Plummer remnants + Plummer-softened
    point-mass BH, with traced parameters (ML, M_bh, M_rem, a_rem);
  - `sample_cluster_ic_positions`: half from the light, half log-uniform in r;
  - `cluster_initial_velocities`: isotropic Jeans velocities, capped at 0.9 v_esc, and T_circ(E);
  - `build_model_cluster_pm`:
    - integration: the Fourier PM integrator in `jax.lax.map` batches (memory set by the batch);
    - 3-D target: Fourier m = 0 log rings;
    - kinematic rows: LOS and two PM components stacked into the bootstrap ADMM.
- `nnls.solve_nnls_admm_bootstrap_scaled` (new): the same ADMM on unit-norm columns.
- Feature tags: `mge_cluster`, `admm_scaled`, `cluster_builder`.
- Existing functions are unchanged. The regression gate has not been run (no commit).

**Workstream (`SchwarMAX-OmegaCen/flat_mock/`, see its README).**
- Scripts: `fit_mge_counts.py`, `make_dict_data.py`, `run_model.py`, `scan.py`, `solver_check.py`,
  `solver_compare.py`.

**Findings.**
- **MGE of the mock counts.**
  - Data: HST counts inside 150" and the wide sample outside, k = 0.972; inside 12" the counts are averaged
    over angle.
  - Fit: regularised (`mge_fit_sectors_regularized`), 7 Gaussians, q' 0.90–0.92; any inclination >= 25.8 deg
    from the axis is allowed.
  - The unregularised fit put q' = 0.75 on noisy inner Gaussians: +20–36% on the inner equator.
  - Against the truth: equator 0–11% at 0.3–47 pc; axis up to 18% high; no cusp inside 0.2 pc.
- **The plain ADMM does not converge on a cluster library.**
  - At the truth (5000 orbits, 3220 rows) it gives chi2 25,486 / 15,842 / 7,856 after 200 / 1000 / 4000
    iterations.
  - The exact float64 optimum (scipy bvls) is 3,084.6.
  - Scaled: 3,085.0 after 1500 iterations, 3,084.7 after 2000.
- **3-D error floor.** The log (R, |z|) cells at R < 0.16 pc, |z| > 23 pc are needles holding ~1/20 of an
  orbit. With 5% errors they made 3-D chi2 swing 880 -> 1740 between seeds. A floor of 0.05 x the mean orbit
  mass, added in quadrature, gives 3-D chi2 19–37 for 324 rings.
- **PM mean motion.**
  - PM h1 is dropped.
  - The model still recovers the true sky-plane rotation (V_T -4.5 / -5.3 / -5.6 vs -4.5 / -5.6 / -6.0 km/s).
  - The second pass (v0_pm = the model's mean) lowers the tangential h2 / h3 / h4 chi2 from 235 / 202 / 257 to
    170 / 163 / 229.
- **Scan (gauss maps, true inclination and remnants).**
  - M/L: minimum at 1.02x the truth.
  - M_bh: chi2_kin is 1782 / 1800 / 1764 / 1808 at 0 / 1e4 / 2e4 / 4e4. The truth is lowest, but library noise
    (~15–20 between potentials) is as large as the GH-only BH signal.
- **Cost.** Laptop CPU: ~45 s per pass for 5000 orbits; peak RSS 1.24 GB.

## 2026-10-23: cluster builder defaults for the GPU; starting radii; batch-size sensitivity

**Changes (model_cluster.py and flat_mock/ only; still uncommitted):**
- `n_orb_batch=None` is the new default: every orbit in one vmap, through
  `integrates._integrate_adaptive_batch_chunked_fourier_dopri5_pm_vmap`. This is how build_model_acc_fourier
  runs its dopri5 library in the N-body notebooks. An integer keeps the lax.map batches for the laptop.
  run_model.py and scan.py choose by backend: all orbits on a GPU, 128 per batch on a CPU (`batch=all|N`).
- `sigma_frac_3d` 0.05 -> 0.02 (user): the A_0 error of the galaxy notebooks (SIG_FRAC_A0). The floor of
  0.05 x the mean orbit mass is kept.
- `nnls_maxiter` 2000 -> 500 (user: speed for the MCMC). NOT shown converged: at 5000 orbits (3-D at 5%) the
  scaled ADMM was +620 above the exact optimum after 1000 iterations. solver_check.py (bvls + scaled ADMM at
  250/500/1000/2000, timed) and solver_compare.py (penalty rho x 0.1-10 at 500 iterations) are ready for
  the GPU.
- New: `flat_mock/plot_ic_radii.py` -> `figures/ic_radii_<dict>.png`.
  - N5000: N(<0.1 pc) = 965 against 0.02 from the light alone; N(<0.99 pc) = 1547 against 19. 0.99 pc is
    where the stars and remnants enclose M_bh.
  - The median starting radius is 5.95 pc (light alone: 10.8). 97 orbits start beyond the 3-D rings (50 pc).

**CPU smoke tests only (user: results on the GPU).** 200-orbit dict, two passes, 500 iterations: about 5 s
and <= 0.77 GB with either path. The solver scripts run. At 200 orbits the scaled ADMM reaches the bvls
optimum within 250 iterations: the slow convergence is a property of large libraries.

**Finding: an orbit's library column depends on the batch shape.**
- Same batch size: bitwise identical between runs. One batch of all orbits equals the full vmap bitwise.
- lax.map batches of 64 against one vmap of 200: the median orbit agrees to 1e-7, but 76 of 200 differ by
  more than 1e-3 in column norm (up to 51%):
  - start r < 0.1 pc: 22 of 32 differ (median 2e-3);
  - 0.1-1 pc: 19 of 21 (median 2e-2);
  - 1-10 pc: 27 of 83;
  - beyond 10 pc: 8 of 64;
  - all 8 leftover orbits after the last full batch, which lax.map runs as their own differently compiled
    vmap.
- The order of the orbits is intact and the valid flags are identical, so this is float32 rounding
  amplified by the orbits, not a bug.
- Consequences: keep one batch setting through a chain, and compare CPU and GPU runs only statistically.
  The inner orbits carry per-orbit noise of a few per cent, which is likely part of the chi2 noise between
  libraries (15-20).
- Open: is it chaos, or the step sequence and end time? Do inner orbits reach T_total within N_max? A
  float64 and N_max check on the GPU would separate these; averaging n_real > 1 copies would smooth it.

## 2026-10-23: data vs model at the truth (CPU, full scale; user-approved)

- **Runs:** `run_model.py <dict N5000 gauss> twopass=1` at the truth, with 3-D errors of 2% and the floor,
  on the CPU in batches of 128. Results: `results/flat_mock/truth_N5000_sig2_it{500,2000}.npz`.
- **The ADMM converges in 500 iterations at the truth.**
  - Kinematic chi2: 1794.5 after 500 iterations, 1792.3 after 2000. 2-D: 209.4 / 209.2. 3-D: 26.1 / 26.5.
  - Wall time for two passes, including compilation: 61 s against 99 s. Peak RSS 1.00 / 1.24 GB.
  - Valid orbits: 99.76%.
  - The earlier stall (+620 after 1000 iterations) was measured before the 3-D floor existed. The floor-less
    needle rings had made the system badly conditioned.
- **New:** `flat_mock/plot_datavsmodel.py RESULT`, the layout of SchwarMAX-Nbody/plot_datavsmodel_aic.py:
  - rows Sigma, V, sigma, h3, h4; columns Model, Data, Residuals ((data - model)/error, +-5);
  - one figure per direction (los, pmR, pmT): `figures/datavsmodel_truth_N5000_sig2_it500_{los,pmR,pmT}.png`;
  - the model output gains `surface_density_los` (not fitted), so the LOS figure has Sigma in its own bins.
- **chi2 / bins at the truth (500 iterations):**

  | | Sigma | V | sigma | h3 | h4 |
  |---|---|---|---|---|---|
  | LOS (184) | 183, not fitted | 180 | 152 | 157 | 163 |
  | PM_R (240) | 209 | 249, not fitted | 196 | 184 | 195 |
  | PM_T (240) | 209 | 8196, not fitted | 171 | 167 | 230 |

  - The residual maps show no structure.
  - The plotted chi2 of V and sigma equal the fitted h1 and h2 chi2 exactly, a check of the error conversion.
- **PM_T V is expected to fail.** The mock's PM maps are locally corrected like oMEGACat (data V_T is about
  0), while the model rotates at -2 to -6 km/s. PM_R V is consistent with 0 (chi2 249 for 240 bins).

## 2026-10-23: where the mean proper motion can come from; error maps

**The HST PMs carry no plane-of-sky rotation, corrected or not; Gaia does.**
- Measured with `ocen_dynamics/maps/pm_rotation_check.py` on the oMEGACat II `astrometry.fits`.
- Method: mean pm_R and pm_T in annuli about the AvdM10 centre, each set with its own median removed.
  pm_T is counter-clockwise in (east, north), the same sense as the integrator's +X -> +Y. km/s at 5.43 kpc.

  | R ["] | Gaia <pm_T> | HST uncorrected | HST corrected |
  |---|---|---|---|
  | 60-100 | -3.73 +- 0.48 | +0.33 | +0.08 |
  | 100-150 | -6.18 +- 0.31 | +0.53 | +0.19 |
  | 150-250 | -6.50 +- 0.17 | +0.43 | +0.18 |
  | 250-400 | -6.65 +- 0.25 | +0.44 | +0.18 |

  HST errors are 0.02-0.05.
- Even the uncorrected HST PMs are flat at about +0.4 km/s. The HST reference frame is built from the
  cluster's own stars, which absorbs the rotation, and the local correction removes what is left.
- The mock (truth -4.5 / -5.6 / -6.0 km/s) has Gaia's sign and amplitude.
- Consequence: fitting PM h1 to the HST maps would impose a false zero rotation, so dropping it was right
  for the HST data.
- The rotation is real information, chiefly on the inclination together with the LOS rotation. It has to
  come from Gaia: about 30,000 Gaia stars with PMs inside 400".
- Proposed, not built:
  - per PM bin, the Gaia mean PM, after removing the bulk motion and the perspective contraction
    -v_sys R/D (about -0.3 km/s at 300");
  - into the PM h1 rows as h1 = (V_Gaia - v0)/(sqrt2 s), with error e_V/(sqrt2 s) and a systematics floor;
  - use_pm_h1=True; h2-h4 stay HST;
  - no integrator change;
  - the mock gets the same, from its uncorrected PMs plus Gaia-like noise per bin.

**Error maps.** New `flat_mock/plot_error_maps.py` -> `figures/errors_<dict>.png`: 3 directions x
(eV, esigma, eh3, eh4), each pixel showing its bin's error.
- These are the real data's bootstrap errors in the rotated bins, reused by the gauss maps.
- Medians:
  - LOS: 1.61 / 1.36 km/s, 0.051 / 0.054;
  - PM_R: 1.02 / 0.79 km/s, 0.022 / 0.023;
  - PM_T: 0.92 / 0.70 km/s, 0.022 / 0.022.

## 2026-10-23: why the HST PMs have no mean motion (literature) and the Gaia - HST rotation

**Sources.** Section numbers are those of the arXiv versions.
- Häberle et al. 2024, ApJ 970, 192 (oMEGACat II, arXiv:2404.03722):
  - Sec. 5.2: PMs are measured relative to well-measured cluster stars. In the final iteration the
    six-parameter transformations are fitted per star to its 100 closest reference stars.
  - Sec. 5.3, a-posteriori corrections, against CTE and residual distortion: the mean of the 150 closest
    cluster stars within Delta m < 0.5 and 600 UVIS px (24"). The paper states: "this local approach ...
    also removes any signature of rotation from the proper motions".
  - Sec. 8.1: rotation recovered from Gaia minus HST, 30,364 stars; Appendix F gives the table.
  - Sec. 8.2: i = 43.9 +- 1.3 deg and PA = 104 +- 1 deg, from <v_los> = 4.74 D tan i <mu_y'>.
  - Sec. 9.1.2: recommended use of the local corrections.
- Häberle et al. 2025 (oMEGACat VI, arXiv:2503.04903), which produced our catalog_and_selections.fits:
  - Sec. 2.1: it uses the corrected PMs.
  - Sec. 3.4 and 4.4: the PMs have zero mean motion by construction.

**Reproduced** (`ocen_dynamics/maps/gaia_minus_hst.py`, gaia_hq_flag == 1): the same 30,364 stars.
- <pm_T> of Gaia - HST(corrected) in 30" annuli agrees with Appendix F within the errors, e.g.
  -0.2498 +- 0.0098 vs 0.2556 +- 0.0093 mas/yr at 120-150" (the sign is convention).
- Beyond 150": 6.6-7.4 km/s.
- <pm_R> is consistent with 0 (+-0.4 km/s).
- Per-star scatter of Gaia - HST beyond 120": 0.69 mas/yr = 17.8 km/s. The crowded-field Gaia errors
  dominate, so the gain over Gaia alone (about 20 km/s) is modest.

**Revised proposal for the mean PM.** Per PM bin, use Gaia - HST(corrected) per star, as in Sec. 8.1, and
put its mean into the PM h1 rows. There are about 126 stars per bin, so roughly 1.6 km/s per bin.

## 2026-10-23: size of the a-posteriori PM correction (relevant to the central-star term)

`ocen_dynamics/maps/pm_err_check.py` (HST hq stars, km/s at 5.43 kpc):

| R ["] | N | raw error | corrected error | rms of correction | correction radius ["] |
|---|---|---|---|---|---|
| 0-5 | 651 | 0.47 | 1.86 | 2.04 | 5.5 |
| 5-30 | 19,429 | 0.43 | 1.75 | 2.18 | 5.7 |
| 30-100 | 178,931 | 0.45 | 1.66 | 2.12 | 6.2 |
| 100-200 | 390,845 | 0.86 | 1.68 | 2.00 | 8.0 |
| 200-400 | 434,471 | 0.98 | 1.59 | 1.70 | 10.7 |

- The correction is about 2 km/s rms, roughly the noise expected from the median of 150 neighbours each
  moving at about 20 km/s. In the centre it mostly adds noise; oMEGACat II Sec. 9.1.2 describes the same
  trade-off.
- The noise is shared by neighbours of similar magnitude within about 5".
- For the star term: it is negligible against sigma of about 20 km/s and the 40-100 km/s fast stars.
  Uncorrected PMs (0.47 km/s errors) are a valid alternative inside 5".
- In both cases the model's velocity distribution at each star must be re-centred on its own local mean,
  the discrete version of the second GH pass.

## 2026-10-23: Colab notebook for the M_bh chi2 scan

**What it does.** `flat_mock/SchwarMAX_OmegaCen_flatmock_Mbh_scan.ipynb` (built by `build_mbh_scan_nb.py`)
scans chi2_kin against M_bh, with everything else at the truth.
- chi2_kin = LOS h1-h4 + PM_R and PM_T h2-h4, 2176 rows. No 3-D or 2-D term in chi2.
- The NNLS still uses the 3-D target (2% plus the floor) and the 2-D surface density, at 1% of Sigma
  instead of the file's Poisson errors.
- Two passes, bootstrap 0 only, 500 ADMM iterations, all orbits in one vmap.
- Results are saved after every model and resume only if the settings match.

**Colab set-up.** Cell 2 reuses the jax 0.7.2 + CUDA 12 block of the N-body DOPRI5 notebook verbatim,
without the blackjax/emcee pip line.

**Feature check.** New feature tag `cluster_vmap` in model.SCHWARMAX_FEATURES. The notebook requires it,
because an older model_cluster.py would run n_orb_batch=None one orbit at a time.

**Memory.** XLA's compiled temp-buffer estimate for 5000 orbits (CPU compile) is 0.86 GB in one vmap and
0.29 GB in batches of 1250.

**CPU smoke test** (`test_mbh_scan_nb.py`): 200 orbits, M_bh 0 / 1e4 / 2e4, about 9 s, 0.67 GB. The resume
run computes nothing. PASS. Not yet run on the GPU.
- Added to the M_bh notebook (same day):
  - The scan saves each model's maps and weights to `<RUN_TAG>_maps/Mbh_*.npz`.
  - New cells 11-12: residual maps (data - model)/error for PLOT_MBH (LOS V, sigma, h3, h4; PM sigma, h3,
    h4), one figure per direction, plus the cumulative chi2(<R) relative to REF_MBH per direction.
  - The test checks that the per-bin residuals reproduce the scan's chi2_kin exactly. PASS on the CPU.
- M_bh notebook, chi2 scaling (user, same day):
  - Delta chi2_kin is now shown in units of sqrt(2 N_obs), the 1 sigma level of Tahmasebzadeh et al. 2022
    (ApJ 941, 109, Sec. 3.2.1: Delta chi2 = sqrt(2 n_GH N_kin), after Zhu et al. 2018).
  - N_obs = 4 x 184 (LOS) + 2 x 3 x 240 (PM, h1 dropped) = 2176, so sqrt(2 N_obs) = 66.0.
  - The earlier CPU library noise (15-20) is about 0.25-0.3 sigma, and the GH-only BH signal at 5000 orbits
    (7-18) is below 1 sigma.
- M_bh notebook, Drive layout:
  - Cell 2 accepts SchwarMAX-OmegaCen/ with the package source copied in (the user's Colab layout) as well as
    the package root with SchwarMAX-OmegaCen/ inside.
  - WS is the folder that holds data/mocks_flat.
  - `test_mbh_scan_nb.py --layout workstream|package`: both PASS.

## 2026-10-23: first GPU M_bh scan (Colab) and the 2-D target

**Run.** The executed notebook is copied to `results/flat_mock/colab_Mbh_scan_executed_2026-10-23.ipynb`.
- Colab GPU: 10 models in 139 s, about 12 s each after compilation (CPU: about 45 s per model).
- 2-D target: the star counts at 1%.
- Truth: chi2_kin 2242.3. The best grid point is 2.5e4 (Delta 0.57 sigma, sigma = sqrt(2N) = 66).
- Within 1 sigma: 2.5e3 to 4e4. The parabola gives 2.3e4 +- 2.6e4. 0 and 5e4 are at 1.6 and 1.4 sigma.

**"V_los dominates" (user).**
- Per bin it is ordinary: 190 / 184 at the truth; the PM blocks are 0.97-1.10 per bin.
- No unfittable offset: the weighted mean of the data is -0.01 +- 0.11 km/s.
- It dominates the change between models because it is the only LOS map with strong signal:
  - chi2 against zero: V_los 1753 / 184, LOS h3 175 / 184 (pure noise), LOS h4 230;
  - PM h3 and h4: 243-529 / 240.
- The LOS difference between M_bh = 0 and the truth builds up across the field, mostly beyond 100"
  (2.6 pc), well outside the BH's 1 pc (38"). That is a change of the whole library with the potential, not
  the BH's central signature.
- CPU (one vmap) vs GPU at the same settings: 2215.5 vs 2242.3. The 27 difference comes from different
  float rounding alone.

**The 2-D target at 1% must be smooth.** CPU, truth, one vmap:

| 2-D target | chi2_kin | 3-D chi2 | model vs counts (Poisson errors) |
|---|---|---|---|
| counts, Poisson errors (~4.3%) | 1789.7 | 25.1 | 208 / 240 |
| counts at 1% | 2215.5 | 97.2 | 100 / 240 (fits the noise) |
| MGE projected into the bins, at 1% | 1813.1 | 22.8 | 255 / 240 (= the MGE itself) |
| as above, plus the LOS normalisation from the MGE | 1812.6 | 22.8 | |

- The counts carry 4.3% Poisson noise per bin. At 1% the model is forced to fit it, which costs 426 in
  chi2_kin (6.5 sigma) and strains the 3-D fit.
- The MGE matches the counts to exactly their Poisson noise (rms 4.33% vs 4.29%), so it is the same
  information without the noise. DYNAMITE-type models build their aperture constraints the same way.
- Notebook default is now `TARGET_2D = 'mge'`: the dict's deprojected MGE projected back onto the sky, equal to
  the JSON MGE to 5e-16.
- RUN_TAG gets `_2d-mge`, so the counts-at-1% results stay separate.
- Tests PASS in both layouts.

## 2026-10-26 — Mock maps with the PM rotation kept (pre-correction PMs)

The user asked for both versions of the mock PMs, before and after the oMEGACat-style local correction. The
goal is to test later whether the Schwarzschild model recovers omega Cen's plane-of-sky rotation.

- **Star level.** This was already saved in `mock_flat_<TAG>[_rot]_kinematics.fits`: true, observed (before
  the correction) and corrected PMs (pmra / pmra_corr; pmX / pmX_corr).
- **Maps.** New `ocen_dynamics/mocks_flat/raw_pm_maps.py` writes `maps_rot_<TAG>_{mock,truth,gauss}_raw_*.ecsv`.
  - They pair with the corrected maps: the same bins, stars, bootstrap seeds, truth realisations and Gaussian
    draws.
  - The gauss_raw errors are V from the mock_raw bootstrap; sigma, h3 and h4 are the gauss maps' data errors.
  - Checks: the same code on the corrected PMs reproduces the existing mock and truth maps with zero
    difference, and gauss gives back the same draws.
  - Copied to `data/mocks_flat/maps_rot/`. Dict `dict_<TAG>_gauss_raw_N5000_i132.npz` differs from the gauss
    dict only in v0/s/h3/h4/eh1/eh2_pm.
- **pm_T V of truth_raw:** -6.20 km/s median beyond 100" (Gaia: -6.2 to -6.7).
- **Noise check:** (mock_raw - truth_raw)/err has V std 1.02 / 1.04 (pm_R / pm_T), against 0.60 / 0.64 for
  the corrected maps.
- **The correction's effect on sigma, h3 and h4 in the noise-free truth (20 realisations):**
  - rms 0.08-0.15 error per bin; sigma -0.04 km/s median;
  - 17.6 in chi2 over 240 bins x (sigma, h3, h4) x 2. This is what a model that fits the raw moments pays
    against the corrected gauss maps.
  - It corrects the ~148 from a one-realisation estimate on 2026-10-23. Most of that was the realisation
    noise of the correction itself.

## 2026-10-27 — Plane-of-sky rotation inside 5" is negligible (mock)

`ocen_dynamics/mocks_flat/central_rotation.py` → `plots/central_rotation_<TAG>.png` and
`output/central_rotation_<TAG>.json`. Noise-free Monte Carlo of the mock's model.

- **Projected mean pm_T:**
  - |<pm_T>| <= 0.4 km/s inside 5" (-0.37 at 5"), against sigma_T 20–27 km/s;
  - -0.55 at 9", -2.0 at 30", -4.6 at 94", -6.2 at 220–300".
  - <pm_R> ~ 0 everywhere.
- **Systematic part of the local correction for the 635 central clean stars:** |E[m_k]| median 0.26 km/s, 95%
  0.41, max 0.49 (Monte Carlo noise 0.09 per component). The median PM error is 1.8 km/s.
- Ignoring it costs ~(0.3/20)^2/2 per star, about 0.1 in ln L over 635 stars. That is far below the 1–5
  library noise.
- So the hybrid scheme needs no iteration on the mean PM for discrete stars inside 5" (up to ~10" it is still
  <= 0.6 km/s).
  - Outside, the binned PM h2–h4 are centred on the model's own bin mean (existing two-pass).
  - Caveat: this is the mock's rotation. Check the model's own predicted mean PM inside 5" in each fit.

## 2026-10-28 — Discrete-star kernels on the fly; smoothness test at 5000 orbits (CPU)

Code (new, uncommitted, add-only): `integrates_star.py` (DOPRI5-PM integrator + per-star a_jk, m_jk accumulated in
the chunk loop), `model_cluster.build_model_cluster_pm_star`, feature tag `cluster_star`. Workstream
`SchwarMAX-OmegaCen/discrete_test/` (README in the module docstrings; `run_all.sh`, `analyse_star_test.py`,
`followup_bias_nnls.py`). Results: `results/discrete_test/{analysis,followup}_truth_s0.json`, `run_all.log`.
Libraries (~1 GB each): `~/schwarmax_scratch/discrete_test/`.

- **Kernel.** Each dense sample (and its z-mirror) stands for its whole azimuthal ring (infinite phi copies, no
  N_img). Star k's LOS meets the plane z = z_s at (R*, phi*); density K_h(R* - R_s)/(2 pi R* |n_z|), h = f_h R_s,
  times N(v rotated to phi*; v_k, e_k^2 + xi^2). P(v_k|x_k) = (w @ a_k)/(w @ m_k). Even/odd steps kept apart.
- **Validation.** Geometry vs exact projection 0.3–3%; vs brute-force random phi 3–9% (noise). P(v|x)
  integrates to 0.99–1.01; sigma_R, sigma_T within 0.5 km/s of the model's GH sigma.
- **Cost (CPU, 5000 orbits, 2431 stars, 3 f_h x 2 xi):** ~20 min per library, peak RSS 2.5 GB.
- **Test.** Stars: clean, R < 10" (2431; 86 with v_los). Libraries: truth (default ICs and seed 7), M_bh 0, 1e4,
  3e4 (default ICs), f_h 0.05/0.1/0.2, xi 0/3 km/s. Weights = each library's GH-only NNLS.
  - n_eff = orbits per star, (sum u)^2/sum u^2 with u = w a: median 26–34 (xi 0), 47–64 (xi 3), flat in R;
    10th percentile 11–18 (xi 0), 21–33 (xi 3). Tail stars (rms speed > 1.5 sigma) have 1–10.
  - Time-sampling noise: 0.01–0.03 per star in ln P, 1.7–5.3 in ln L. Small.
  - Orbit-sampling bias of ln L (bootstrap over orbits, Var/2 per star): 37–68 at xi 0, 20–28 at xi 3.
    The truth's ln L rises with smoothing for this reason (xi 0 -> 3: +28 at f_h 0.1).
  - Seed: truth_s7 - truth_s0 = +9 to +14 after the bias correction, nearly the same for every kernel: mostly
    the GH weight solution, not kernel noise.
  - Signal (bias corrected, vs truth): M_bh 0: -34 to -40 (xi 0), -5 to -8 (xi 3); 1e4: -13 (xi 0, f_h <=
    0.1), +2 to +11 otherwise; 3e4: +3 to +10 everywhere. The M_bh 0 penalty is a net of +113 from slow stars
    and -163 from stars faster than 15 km/s rms (xi 0); smoothing a Gaussian by 3 km/s changes the contrast by
    only ~4%, so the xi 0 / xi 3 difference is kernel noise in the tails.
  - Density: kernel / model's own PM-bin density 1.05 / 1.07 / 1.14 for f_h 0.05 / 0.1 / 0.2. The f_h part is
    ~2 f_h^2 (radial smoothing bias); the ~4% at f_h -> 0 is stars sampling the denser part of each bin
    (MGE star-weighted/bin mean 1.02–1.04). It cancels in P(v|x).
- **NNLS with the stars (IRLS, fitted on half A, scored on half B, f_h 0.1).**
  - analyse_star_test.nnls_test held M_k fixed; its fixed point maximises sum ln A_k (fits star positions too):
    chi2_kin rose for 8 passes and the objective did not descend. Superseded.
  - followup_bias_nnls.nnls_full linearises ln(A/M) fully (row (a_k - r_k m_k)/(M_k s_k), target 1). The
    objective chi2 - 2 ln L_A descends every pass. After 8 passes: ln L_B +152 (xi 0), +96 (xi 3); A - B gap
    51 / 12 (time-noise overfitting); chi2_kin +63 / +37; chi2 of the density rows +38 / +27.
  - The A/B split shares stars, so it does not test overfitting of the data's Poisson noise (a star split
    would).
- **Conclusion.** 5000 orbits are not enough for the discrete term to separate 1e4 / 2e4 / 3e4: model-to-model
  noise ~10–14 in ln L, set by the velocity tails. Needed: N >~ 50k on GPU and/or ICs oversampled inside ~20",
  plus the bootstrap bias correction. f_h 0.1 is the choice (f_h 0.2 smears the 1e4 signal; 0.05 is noisier).

## 2026-10-28 (later) — Symmetry copies, twin columns and 500 tail orbits; smoothness test again

Code (new, add-only): `integrates_star.py` *_sym functions; `model_cluster.py` `sample_cluster_ic_tail`,
`cluster_tail_velocities`, `build_model_cluster_pm_star_sym`; tag `cluster_star_sym`. Workstream:
`discrete_test/{test_sym,run_sym_test,analyse_sym}.py`, `run_all_sym.sh`. Results:
`results/discrete_test/analysis_sym_sym_truth_s0.json`, `run_all_sym.log`, `analysis_sym.log`.

- **Exact copies.** In a static, axisymmetric, z-symmetric potential, the symmetries that keep E and L_z are the
  rotations (the ring), M (z, v_z -> -z, -v_z), TP ((v_R, v_z) -> (-v_R, -v_z), v_phi kept) and MTP. So there are
  4 images per sample (the kernel had I, M). P or T alone flip L_z: they give the counter-rotating orbit, used as
  a free extra column (the twin) with its own GH sums from the same integration. No other copy is exact.
- **Tail orbits.** 500 extra ICs at r 0.3–10" (log-uniform), speed flat in 0.3–0.9 v_esc (rescales with M/L,
  M_bh). About 1240 dict orbits already start inside 10" (the log-uniform half), so this is ~+30% fast inner orbits.
- **Checks (`test_sym.py`).** The integrated orbit's GH outputs are identical; 2 x flip-0 kernel = the old kernel to
  1.4e-7; the twin = the old integrator on mirrored ICs, exactly. Base configuration reproduces the 2026-10-27
  ln L (-21920.0 vs -21919.8).
- **Cost (CPU):** 1040–1270 s per library (5500 orbits, 11000 columns, f_h 0.1, xi 0/3), peak 3.7 GB.
- **Results (truth; xi 0 / xi 3; base -> all = flips + twins + tail):**
  - time-sampling noise sigma(ln L): 4.2 -> 2.1 / 2.05 -> 1.23 (flips alone: 2.9 / 1.5);
  - orbits offered per star (equal weights): median 50 -> 125, fast stars 109 -> 275 (xi 0);
  - orbits used per star (fitted weights): 32 -> 32 / 52 -> 50; fast stars 13 -> 16 / 25 -> 27;
  - orbit-sampling bias of ln L: 54 -> 51 / 24 -> 26 (unchanged);
  - why: the GH-only NNLS is sparse. 90% of the weight is in ~410 of 5000 columns (base) and ~570 of 11000 (all).
    The library offers more, the fit uses few;
  - twins improve the GH fit itself: chi2_kin 1796 -> 1716 (1.2 in sqrt(2N) units), 50% of the weight;
  - tail columns carry 1.4% of the weight but 16% of the fast stars' P.
- **M_bh (bias-corrected Delta ln L vs truth 2e4, xi 0 / xi 3):**
  - base: 0: -34 / -3; 1e4: -10 / +6; 3e4: +6 / +10;
  - all: 0: -36 / -15; 1e4: -3 / -0.4; 3e4: -20 / -16. Peaks at the truth for both xi.
  - Seed (s7 - s0): base +14 / +11, all -2 / -3. One draw each, so the noise is still to be measured with
    repeated seeds.
- **NNLS with stars (full linearisation + backtracking).**
  - The fixed half step diverged on 11000 columns; with backtracking, "all" stops after 3–4 passes (no descent
    left): held-out gain +127 / +73, A - B gap 19 / 7 (base at 3 passes: 35 / 11), chi2_kin +49 / +31.
  - The IRLS is a test device; the real solver is the ADMM log split.
- **Conclusion.** Flips and twins do what they can: half the time noise, 2.5x the orbits per star, a better GH
  fit. The orbits the fit actually uses per star are set by the sparsity of the weights, not the library size.
  Next: spread the weights (regularisation strength scan on these libraries, refits only); repeated seeds for
  the M_bh curve.

## 2026-10-28 (evening) — One larger regularisation, lambda = 100 (refits of the sym libraries)

User: try a larger regularisation, no scan (in a SchwarMAX fit log10 lambda is a free parameter chosen by
AIC_p = chi2_kin + 2 m_eff; prior -1..4 in the N-body fits). Chose lambda = 100. The penalty (lambda/N) sum w^2 is
~14 lambda in chi2 units at the lambda = 1 solution, so 100 makes it comparable to chi2_kin.
`analyse_sym.py lam=100 configs=base,all` → `results/discrete_test/analysis_sym_sym_truth_s0_lam100.json`, `analysis_sym_lam100.log`.

- **Truth, "all" (11000 columns), lambda 1 -> 100 (xi 0 / xi 3):**
  - weights' n_eff 482 -> 3433 (base 357 -> 1712);
  - orbits per star 32 -> 91 / 50 -> 151, fast stars 16 -> 70 / 27 -> 109 (base at 100: 64 / 98, fast 40 / 65);
  - orbit-sampling bias 51 -> 18.5 / 26 -> 8.9; time noise 2.1 -> 1.5 / 1.23 -> 0.75;
  - cost: chi2_kin 1716 -> 1924 (+208, 3.1 in sqrt(2N) units); chi2 of the density rows 224 -> 257.
- **The bias correction checks out:** the bias-corrected ln L is the same at lambda 1 and 100 (all, xi 0:
  -21860.0 vs -21860.1; base: -21866.1 vs -21869.6). The rise of the raw ln L with lambda is all noise bias.
- **M_bh (all, bias-corrected Delta ln L vs truth, xi 0 / xi 3):** 0: -48 / -20; 1e4: +2 / +7; 3e4: -22 / -14;
  seed (s7 - s0) +5 / +5 (base: +14 / +13). So 0 and 3e4 are out, 1e4 and 2e4 are not separated.
- **NNLS with stars:** monotone for all 8 passes for both configs (at lambda 1 "all" stalled). "all": held-out
  gain +109 / +61, A - B gap 23 / 6, chi2_kin +30 / +16.
- The value of lambda the fit would pick needs m_eff for the cluster builder (not implemented; model.py has
  build_model_acc_meff for the galaxy builders): lambda 100 pays if m_eff drops by more than ~104.

## 2026-10-29 — ADMM log-split solver, m_eff of the discrete term, AIC over 4 IC seeds

Code (new): `nnls_star.py` (`solve_nnls_admm_logsplit`, `meff_terms`, `meff_draws`). Workstream:
`discrete_test/{admm_test,analyse_aic,meff_cv_check,summarise_aic}.py`, `run_seeds_sym.sh`, `run_queue_aic.sh`.
New dicts `dict_<TAG>_gauss_N5000_i132_s{1,2}.npz`. 8 more sym libraries (seeds 7, 1, 2 at 1e4 / 2e4 / 3e4).
Results: `results/discrete_test/aic_sym.json`, `aic_sym_summary.txt`, `meff_cv_check.log`.

- **Solver.** Objective 1/2 chi2 + 1/2 (lambda/N)|w|^2 - sum mu_k ln(A_k/M_k + eps_k). ln(A/M + eps) = ln(b.w) -
  ln(m.w), b = a + eps m.
  - Majorise-minimise on the concave ln(m.w); ADMM with the split s = b~.w and the exact log prox (PLAN sec. 3);
    one Cholesky per library for a whole batch (data fit, GH perturbations, star bootstraps).
  - Check (`admm_test.py`, truth, all, lambda 100, half A): F 23038.0 vs IRLS 23043.2; KKT satisfied (IRLS: no);
    2x iterations change w by 0.07%; 125 s vs 603 s. mu = 0: F 1254.0 vs the scaled GH solver 1256.8.
  - Gotcha: rows normalised at the start need a uniform floor (w_ref = w0 + 0.1 mean w0). A star at the outlier
    floor (b.w ~ 3e-8) gave NaN in the float32 Cholesky (M_bh 3e4, lambda 1).
  - lambda 1 converges slowly: AIC within +-3-5 between 10x200 and 20x300 iterations; lambda 100 is converged.
- **m_eff of the stars.** m_eff_star = sum_k d ln P_k / d mu_k, the self-influence of each star (the GDF analogue
  of Thomas & Lipka's GH m_eff). Estimated by Poisson-bootstrap multiplicities: 93 (lambda 100), 115 (lambda 1).
  - 5- and 10-fold CV over stars give the same optimism (121 / 121, 154 / 155): about 1.3x the bootstrap value,
    and independent of the training fraction. So the bootstrap derivative underestimates the out-of-sample
    optimism (concave response). Use K-fold CV (K = 5) for m_eff_star.
  - m_eff_kin (perturbations around the data, density hard): 186 (lambda 100), 285 (lambda 1); GH-only fit
    201 / 312. The stars take ~15-30 of the GH freedom.
- **Noise.** AIC of the truth between 4 IC seeds: std 11-15 (hybrid), 5 (GH-only, lambda 100) to 14 (lambda 1).
- **M_bh (paired Delta AIC vs 2e4 over 4 seeds; mean, seed scatter):**
  - lambda 100, hybrid AIC_c: 1e4 +38 (10); 3e4 +18 (21); 0 +134 (1 seed). Raw AIC: +33 (8); +17 (18); +139.
  - lambda 100, GH-only: 1e4 +17 (7); 3e4 +9.5 (4); 0 +54.
  - lambda 1, hybrid AIC_c: +17 (15); +17 (17); +106. GH-only: +10 (10); +5 (18); +35.
  - So the truth is preferred on average; the stars double the separations, but add scatter for 3e4.
- **lambda.** AIC_c (bias-corrected ln L) prefers lambda 1 in 13/13 libraries (mean +44). Raw AIC prefers lambda
  100 in 11/13 (mean -12); GH-only mildly 100 (-6). With CV m_eff_star, lambda 1 pays ~28 more.
  - Revised recommendation: raw ln L in the AIC. It scores the finite library as it predicts, so the noise of
    sparse weights counts against them. At lambda ~100 the bias is nearly the same for every model (21-29), so
    the correction moves Delta AIC(M_bh) by <= 5.
- **Not done / caveats.** Only lambda 1 and 100 (user: no scan; in the MCMC log10 lambda is free). xi 0 only.
  M_bh 0 has one seed. The GH bins still include the stars inside 10" (must be rebinned before real use).

## 2026-11-04 — Two-stage AIC solver; GH maps and dict with the 10" hole (step 1 of the hybrid MCMC)

**m_eff conventions (confirmed with the papers).** Lipka & Thomas 2021 sec. 3.1 and Thomas & Lipka 2022 sec. 4
make bootstrap data around the best fit, l_fit + N(0, Dl), refit them, and take
m_eff = mean_k sum_i (bootfit - fit)(bootdata - fit)/Dl^2. That is what model.build_model_acc_meff does. The
hybrid fit uses it for the GH rows; for the stars it uses K-fold CV, since a star cannot be redrawn without new
kernels (= a new integration).

**Two-stage solver** (`nnls_star.solve_logsplit_aic`, `aic_terms`, `cv_folds`; `discrete_test/aic_two_stage_test.py`).
- Stage A: the fit + K CV folds. Stage B: n_gh mocks around the fit (kinematic rows; 2-D density hard as
  ERR_DEN_MEFF = 0 in the N-body demo; 3-D target unchanged; all stars in) + a zero-noise control.
- One Cholesky for both stages: 168 s on the laptop CPU for 1 + 10 and 1 + 10 right-hand sides.
- Truth, lambda 100: the fit identical to the converged single-stage fit; m_eff_star (CV) 119.9 (10-fold before:
  120.9); m_eff_kin 206.0 +- 3.5 around the fit (control base 205.1; around the data 186.2).
- M_bh 3e4 / seed 0 / lambda 1: no NaN; m_eff_star 154; m_eff_kin 326 (around the data 284).
- Gotcha: the global row-normalisation floor of 2026-10-29 slowed the ADMM 3-5x. The new functions floor only rows
  below 1% of their uniform-weight value; solve_nnls_admm_logsplit is unchanged.

**Central hole, data side** (`ocen_dynamics/mocks_flat/rotated_maps.py TAG RT 10`, `gauss_noise_maps.py TAG_r10`).
- 364 PM-map and 89 LOS stars inside 10" leave the maps. PM 234 bins (450 stars median), LOS 169 (193).
- Pixels entirely inside are -1; pixels cut by the circle keep their outer part.

**Dict** (`flat_mock/make_dict_data.py 5000 gauss 132 1 20 20261022 10` → `dict_<TAG>_gauss_N5000_i132_r10.npz`).
- Counts at R < 10" left out of Sigma; `{pm,los}_num_per_bin` = fractional pixel areas outside the hole (8 x 8
  sub-pixels); `Sigma_{pm,los}_mge` = the MGE over the same areas; `gh_rcut` [kpc].

**Model side** (`integrates_star.*_sym_rcut`, `model_cluster.build_model_cluster_pm_star_sym_rcut`, tag `cluster_star_rcut`).
- Samples at sky radius < gh_rcut get bin -1 in the GH and surface-density sums (original and twin); the 3-D block
  and the star kernels are unchanged. `discrete_test/test_rcut.py`: gh_rcut = 0 equals the sym integrator exactly.

**Checks** (`discrete_test/check_r10_dict.py`, `results/discrete_test/check_r10_dict.json`).
- Data side: the bins lose exactly the 364 / 89 stars; area left out 316.0 arcsec^2 vs pi 10^2 = 314.2;
  counts / MGE 1.007 (rms 4.3%, Poisson 4.2%).
- GH fit at the truth (2-D target = MGE at 1%): chi2 per bin and channel 0.62–0.98 with the hole against
  0.69–0.92 for the full maps. 3-D 23.9 vs 19.8; 2-D 11.3 vs 15.3.

**User decisions:** raw ln L in the AIC; Thomas & Lipka m_eff_kin; inclination free in the real fit; the centre
test later.

## 2026-11-04 (later) — The jitted hybrid model; a fused GPU kernel for the star term

**Model** (`model_cluster_hybrid.make_cluster_hybrid_aic`, tag `cluster_hybrid_aic`). One jit:
- the MGE deprojection at the traced inclination and the potential;
- pass 1 (GH only, for v0_pm);
- pass 2 (library + stars);
- the two-stage solve and the AIC.

The ICs are fixed and the 2-D surface-density target is fixed (the MGE over the bin areas, 1%). The viewing
matrix and the 3-D target follow the inclination.
- `discrete_test/test_hybrid_model.py` (1000 + 100 orbits, CPU): no recompile across i = 120, 132, 145; 2-D
  chi2 41–48 at every i.
  - Jitted vs eager at 132: AIC −19.6. Same chain; the float rounding order differs and chaotic orbits amplify it.
- `discrete_test/test_hybrid_ics.py`: i = 145 is worse by ≥ 90 in AIC whichever inclination the ICs came from.
  ICs drawn at 132 favour nearby models by ~15.

**L4, first version (XLA star kernel)**: 236 s per model (`results/discrete_test/l4_hybrid_timing_v1_xla_kernel.txt`).
- Pass 2: 188 s, of which the star term was 160 s.
- `_star_chunk_sym` under the orbit vmap materialises (orbits x block x stars) temporaries: 46 GB for one vmap.
  That forced n_orb_batch = 1100 onto every stage (pass 1 too).

**Fused kernel** (`star_kernel_pallas.py`, `integrates_star_fused.py`, `model_cluster.build_model_cluster_pm_star_sym_rcut_fused`; tag `cluster_star_fused`).
- JAX Pallas (Triton): one program = one orbit x 128 stars; the accumulators stay in registers; a loop over the
  chunk's samples. Nothing of size samples x stars is stored.
- The velocity part of a sample is skipped when every star of the tile is beyond 30 in the radial exponent.
- `make_cluster_hybrid_aic(star_kernel='auto')` uses it on a GPU and the XLA kernel otherwise.

Checks (CPU, the Pallas interpreter):
- `test_star_fused.py`, integrator level: GH identical, star_a rel. L1 1.9e-7, star_m 1.1e-7.
- `test_hybrid_fused.py`, full model (10 + 2 orbits): star columns rel. 1.3e-7, design identical, AIC equal.
- The model and vmap(model) lower for CUDA with one Triton call each (jax 0.7.2, as on Colab).
- vmap over models vs single calls: one orbit and its twin differ by ~60%, the other columns agree. This is
  identical for both kernels: the rounding-order chaos, not the kernel. Same θ twice in the vmap gives
  identical results.

Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_timing.ipynb` (`build_hybrid_nb.py`):
- one model, stage timing, solver iterations (6/100 + 3/100 against 10/200 + 5/200: AIC +4 on the CPU smoke
  test), several models per vmapped call;
- the orbit batch is chosen from the compile-time memory estimate.

CPU smoke test (`test_hybrid_nb.py`, 200 + 20 orbits): all cells run, peak RSS 3.2 GB.

## 2026-11-04 (night) — L4 with the fused kernel; speed options and their laptop checks

**L4, fused kernel** (`results/discrete_test/l4_hybrid_timing_v2_fused_kernel.txt`): 45.9 s per model, was 237 s.
- AIC 45990.3, against 45990.1 with the XLA kernel.
- Solve 22.5 s: 7.5 ms per ADMM iteration × 3000, plus ~0.2 s for everything else.
- Star term 9.4 s (was 160 s); pass 2 without the stars 8.8 s; pass 1 6.4 s.
- Pass 1 costs 1.35 ms per step for 1100 orbits and 1.59 ms for 5500: the integration is latency-bound.
- 2 models per call: 53 s per model; 4 models: 41 s per model; 6 don't fit (21.5 GB).

**Options** (all add-only; defaults reproduce the above):
- `nnls_star.solve_logsplit_aic_lin(linsolve='inv')`: K^-1 is formed once per solve (cho_solve against the
  identity), so each ADMM iteration is one matrix product instead of two triangular solves.
- `make_cluster_hybrid_aic`:
  - `linsolve`;
  - `star_sort`: the stars in compact sky tiles (`_tile_order`), with the outputs put back in input order;
  - `star_skip` as a threshold;
  - `pass1_N_max`;
  - `stages['model_batch']`: passes 1 and 2 vmapped, the solve run one model at a time.

**Laptop checks:**
- `discrete_test/solver_speed_test.py` (sym_truth_s0, λ = 100, 11000 columns, against 3000 iterations):
  - 'inv' at 3000 iterations: AIC 0.00, ln L −0.01, |Δw|/|w| 1.9e-3; 111 s vs 409 s on the CPU.
  - 900 iterations: AIC −0.04, ln L −1.0.
  - 600: AIC +0.4, ln L −2.1.
  - 300: AIC −2.1, ln L −6.3, with F still 4.2 above converged.
  - 150: AIC −3.2, ln L −5.9.
  - On the 220-orbit smoke-test library the shifts are larger: 900 iterations +4.1, 300 +8.7. Convergence
    depends on the library, so the L4 notebook measures it on the full one.
- `discrete_test/skip_fraction.py` (330 orbits): the fraction of (sample, tile) pairs whose velocity work the kernel
  skips:
  - threshold 30: 33% in input order, 41% in compact sky tiles;
  - threshold 12.5: 54% / 61%;
  - threshold 8: 61% / 68%.
  - A per-star skip could reach at most 46% / 67% / 74%.
  - The radial part is always computed, so the gain is partial. (My guess that the skip "rarely" fired was wrong.)
- Pass 1 with fewer steps (smoke test, 220 orbits): v0_pm moves by 0.4 / 0.7 / 1.1 km/s rms at 2000 / 1000 / 500
  steps, but χ²_kin moves by +17.7 / +43 / +88. Probably not usable; to be confirmed on the full library.
- A whole-model jit and the separately jitted stages differ by −9.8 in AIC on the smoke test (−9.83 in the earlier
  smoke test). This is the float-rounding chaos again, so every comparison has to use the same compiled
  structure.

**Notebook** `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_speed.ipynb` (`build_hybrid_speed_nb.py`;
CPU smoke test `test_hybrid_speed_nb.py`, peak RSS 3.7 GB).
- Sections: A baseline; B solver; C star kernel; D pass 1; E stages under vmap; F combined settings, picked by
  printed rules from B–D, then 2–8 models per call.

## 2026-11-05 — L4 speed tests (`results/discrete_test/l4_hybrid_speed_v3.txt`, `..._summary.json`)

**Baseline:** 46.9 s per model (whole-model jit).
- Stages: pass 1 6.29 s; pass 2 17.43 s (star term 8.56 s, the rest 8.88 s); solve 22.57 s.

**Solver.**
- 'chol' at 900 iterations: 6.90 s, AIC −0.48, ln L −1.12. Same behaviour as on the CPU (900: −0.04, −1.0).
- 'inv' is fast: 0.53 s once, then 2.8 ms per iteration against 7.5 ms (fitted from 150–3000 iterations).
- But 'inv' is WRONG on the GPU: χ²_kin +120 to +157, ln L −41 to −49, m_eff_kin −73 to −78 at every
  iteration count, even 3000. On the CPU it was exact.
- Cause: JAX float32 matmuls are TF32 on the L4 by default.
  - A CPU emulation (TF32 rounding of rhs and K^-1 in the x-update product only) gives χ²_kin +26 to +33,
    ln L −6.5 to −8.1, m_eff_kin −17: the same signs at 1/4–1/5 of the size.
  - The rest is probably TF32 in the other products (not verified).
- Fix to test: full float32 precision in solve_logsplit_aic_lin.

**Star kernel.**
- Star term:
  - skip off: 9.97 s;
  - baseline (input order, threshold 30): 8.56 s;
  - tiled, threshold 30: 8.55 s;
  - tiled, threshold 12.5: 7.24 s;
  - tiled, threshold 8: 6.88 s.
- With the CPU skip fractions, t ≈ R + V (1 − f) gives R ≈ 5.5 s for the radial part (never skipped) and
  V ≈ 4.5 s for the velocity part.
- Accuracy: tiled 12.5 max |Δ ln P| 9.5e-7; tiled 8 8.5e-5.
- Every variant, including skip off with identical columns (rel. 9.5e-17), moves the AIC by +0.36 to +0.55. That
  is the GPU solve's own reproducibility.

**Pass 1 with fewer steps** (full library), against 6.29 s:
- 2000 steps: 3.60 s, Δv0 rms 0.10 km/s, AIC −1.1.
- 1000 steps: 2.14 s, 0.17 km/s, AIC −1.1.
- 500 steps: 1.43 s, 0.27 km/s, AIC +0.85.
- So it is usable on the full library. The +18 to +88 of the 220-orbit smoke test were a small-library effect.

**vmap over models, per model at 1 / 2 / 4 models:**
- pass 1: 6.29 / 4.89 / 3.00 s;
- pass 2: 17.43 / 18.56 / 15.75 s;
- solve 'chol' 3000 iterations: 22.57 / 29.92 / 21.95 s;
- solve 'inv' 900 iterations: 3.08 / 3.28 / 3.27 s.
- Only pass 1 amortises. Pass 2 and the solve are throughput-bound.

**Picked settings** (baseline solver, tiled skip 12.5, pass 1 at 500 steps):
- 39.9 s per model against 46.9 s, AIC +0.61.
- 4 models per call: 37.8 s per model (17.3 GB). 6 models need 21.5 GB and don't fit.

## 2026-11-05 (later) — Round 2 options: solve in full float32, tile-level skip, pass-2 profile

**Code** (add-only options; defaults unchanged; feature tag `cluster_hybrid_speed2`):
- `nnls_star.solve_logsplit_aic_lin(precision='highest')`: every product of the solve in full float32.
- `nnls_star.logsplit_fit_objective`: the solver's objective F at given weights, comparable between solves of one
  library.
- `make_cluster_hybrid_aic(solve_precision, pass2_N_max)`, `stages['objective']`.
- `star_kernel_pallas`: `skip=('tile', thr)`. `pack_stars` adds per-tile rows: the centre c and
  rho = max |d_k,xy|, d_k = (alpha_k − c) − ((alpha_k,z − c_z)/n_z) n.
  - Parallel lines of sight cross every plane z at points that differ by d_k. So |R*_k − R*_c| ≤ rho, and
    |R*_c − R| − rho bounds every star's |R* − R| from below.
  - When that bound puts all stars of the tile beyond thr, the sample's whole work for the tile is skipped,
    radial part included.

**Laptop checks:**
- `skip_fraction.py`: the tile bound skips the whole work of 38.5% / 59.2% / 66.2% of (sample, tile) pairs at
  thresholds 30 / 12.5 / 8. The exact per-tile test gives 40.5% / 61.3% / 68.4%.
- `test_star_tile_skip.py` (Pallas interpreter, 24 orbits × 1000 samples, against no skip):
  - velocity skip at 12.5: rel. L1 a 9.7e-8, m 0;
  - tile skip at 12.5: a 1.4e-7, m 4.6e-8;
  - tile skip at 8: a 8.0e-6, m 4.9e-6.
- The tile-skip kernel lowers for CUDA, single and under the double vmap.
- Estimate, not measured: star term ≈ 5.45 s × (1 − f_tile) + 4.52 s × (1 − f_exact) ≈ 4.0 s at 12.5 and 3.3 s at
  8, against 7.24 s now.

**Notebook** `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_speed2.ipynb` (`build_hybrid_speed2_nb.py`;
smoke test `test_hybrid_speed2_nb.py` runs every cell).
- Sections: A baseline; B solver variants in full float32, with ΔF; C pass 2 at 1000 vs 4000 steps (all stars /
  one star), plus GPU kernel profiles of pass 1 and pass 2; D the tile skip; E the combined settings.
- The comparisons in B and D use one compiled solve.

## 2026-11-05 (afternoon) — L4 round 2 (`results/discrete_test/l4_hybrid_speed2.txt`, `..._summary.json`)

**Best speed:** picked settings 18.86 s for one model, against 47.09 s for the baseline model.
- Settings: 'inv' solve in full float32 at 900 iterations, stars in sky tiles, tile skip at 8, pass 1 at 500 steps.
- 2 models per call: 20.33 s per model; 4 models: 16.76 s per model (17.3 GB). The first L4 version took 237 s.

**Accuracy** against the converged baseline, same library:
- Picked settings, whole model: AIC −0.10, χ²_kin −0.68, ln L −1.35, m_eff_kin +0.42, m_eff_star −1.49.
- Solver (dF = objective minus the baseline's):
  - 'inv' full precision, 3000 iterations: dF +0.001, AIC +1.35.
  - 'chol' full precision, 3000 iterations: dF −0.041, AIC +0.53.
  - So the converged solve itself reproduces the AIC only to ~0.5–1.4, and the TF32 Cholesky baseline was fine.
  - 'inv' full precision at 900 iterations: dF +0.22, AIC +0.37, ln L −1.19 (3.66 s).
  - 600: dF +0.52, AIC +2.17 (2.65 s). 300: dF +4.09, ln L −6.3 (1.62 s).
  - 'chol' at 900: dF +0.24, AIC −0.53 (6.89 s).
  - 'inv' in full precision: 3.30 ms per iteration + 0.63 s once.
- Star kernel. Baseline star term 9.00 s in this run; velocity skip (tiled, 12.5) 7.82 s.
  - Tile skip 12.5: 6.10 s, dP 9.5e-7, AIC +0.20.
  - Tile skip 8: 5.41 s, dP 5.6e-5, AIC +0.34.
  - My estimate had been 4.0 / 3.3 s.

**Pass 2** (tiled, velocity skip 12.5): 16.55 s at 4000 steps and 5.43 s at 1000 steps with all stars; 8.64 / 3.48 s
with one star.
- Per step: 3.71 ms (all stars), 1.72 ms (one star). Fixed part 1.7 s.
- GPU trace: the integration loop is ~180–200 kernels, mostly tiny. MemcpyD2D runs ~90k times at ~1.1 µs, and
  dynamic-slice/update fusions ~13.7k times each at ~1.2 µs.
- The trace looks incomplete: the star kernel appears once, although 4 chunks ran. So its GPU-time totals (1.28 s
  for pass 2, 0.72 s for pass 1) are not the run's totals.

## 2026-11-05 (evening) — Several regularisations per library; the grid notebook

**`make_cluster_hybrid_aic(lambdas=(...))`** (feature tag `cluster_hybrid_lambdas`):
- The solve and the AIC run at every log10 λ of the list on ONE library, one after another (`lax.map`). Each λ needs
  its own factor, and the solve is bound by memory traffic, so a vmap over λ would only be larger, not faster.
- `theta['log10_lambda']` remains the reference λ for pass 1 (v0_pm) and for pass 2's GH-only start weights.
- Every λ-dependent output gets a leading λ axis, plus `AIC_best` and `log10_lambda_best`.
- `discrete_test/test_hybrid_lambdas.py` (50 + 5 orbits, CPU): each λ of (0, 1, 2, 3) equals a separate solve on the
  same library to max |Δ| 4.9e-4; the whole model and `model_batch` return (n_models, 4) arrays.
- Cost: one more solve per extra λ. That is 3.7 s per solve on the L4 at the 'inv'/900-iteration settings
  (measured), so with 4 λ about 28 s per model in 4-model calls (estimate).

**Grid notebook** `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_grid.ipynb` (`build_hybrid_grid_nb.py`;
CPU smoke test `test_hybrid_grid_nb.py`: a 3-model grid at 2 per call (one call padded), resume, results).
- Settings: round 2's (`l4_hybrid_speed2.txt`); LAMBDAS (0, 1, 2, 3); reference λ 100.
- Default grid of 567 models:
  - M_bh: 0, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4;
  - M/L, M_rem, a_rem: three values each around the truth;
  - i: 120, 132, 145.
- Alternatively a 256-point Sobol design.
- Output: one JSON line per model in `results/grid/<RUN_TAG>/results.jsonl` on Drive, the grid definition in
  `grid.json` (a changed grid is refused), and profiles of the best AIC along each parameter.
- (later) The grid notebook now defaults to a 1024-point scrambled Sobol design (seed 20261105; ~7.9 h on the L4 at
  ~28 s per model, an estimate).
  - Ranges: M_bh 0–5e4 Msun; M/L 0.85–1.15 × truth; M_rem 0–2 × truth; a_rem 0.5–2 × truth (log-uniform);
    i 95–154°.
  - Extensible: scipy's scrambled Sobol with one seed gives the N-point design as the first N points of a longer one
    (checked: 512 = the first 512 of 1024; discrepancy 7.2e-5 → 2.4e-5). So raising N_SOBOL keeps the models already
    run; any other change is refused.
  - The best-λ weights are saved per call (`weights_<index>.npz`).
  - Smoke test: 4 points at 3 per call, resume, then extended to 8 (only the 4 new ones run), results and weights.
- (later) The design, decided with the user:
  - log-uniform M_bh 10²–10⁵ (10² acts as no BH: GM/σ² ≈ 0.03–0.04″, against the innermost star at 0.265″ and none
    inside 0.1″);
  - log-uniform M_rem 10^4.5–10^6.2;
  - log-uniform a_rem 0.5–2 × truth; M/L 0.85–1.15 × truth; i 95–154°;
  - LAMBDAS (0, 1, 1.5, 2, 2.5, 3).
  - Estimate: ~35 s per model, ~10 h for 1024 points on the L4.
  - Saved per λ: AIC (T&L base), χ²_kin, ln L_star, m_eff_kin, m_eff_star, AIC and m_eff_kin with the control base,
    χ²_3d, χ²_2d, and the plain likelihood m2lnL = χ²_kin − 2 ln L_star (no m_eff). The best λ is saved under both
    scores, and the results cell compares the two.
  - Smoke test passed: 8 models, 6 λ, extension and resume.

## 2026-11-06 — The 1024-point Sobol run (L4; results in ocen_dynamics/results/sobol_v1_20261106/sobol_v1)

- **Complete:** 1024/1024 models; every value finite; valid_fraction ≥ 0.966 (median 0.993); 33.0 s per model,
  9.38 h in total.
- **λ:**
  - The 20 lowest-AIC models all pick log10 λ = 2 (17) or 2.5 (3); 75 of the best 100 pick 2; λ = 1000 is never
    picked.
  - The best models' AIC(λ) has an interior minimum: λ = 1 is +35 to +76, λ = 1000 +53 to +106.
  - 819 models pick λ = 1, the lower edge, but those are the poor ones (rank 500 is +1333 above the best).
  - Under the plain −2 ln L every model picks λ = 1, so only m_eff makes λ selectable.
- **Best AIC:** 46008.1 at M_bh 1.5 × truth, M/L 0.99 ×, M_rem 1.36 ×, a_rem 1.27 ×, i 120.9°. 2 models within 10,
  10 within 30, 45 within 100.
  - The truth model with the same settings scored 45989.7 in round 2, 18 below the best design point. The design is
    too sparse to resolve the minimum.
- **Lower envelopes** (AIC − min, 8 bins), jagged by ±20–30 from the sparse sampling:
  - M_rem: within +11 over 1.75e5–4.7e5, +249 at 4e4, +221 at 1.2e6.
  - i: +188 at 150°, +49 at 99°.
  - M_bh: no-BH-like masses (~150 Msun) +27, 2.7e4 0, 6.5e4 +57.
- **AIC against −2 ln L:** Spearman 0.999 over all 1024; 46 of the best 50 are the same, but the order at the top
  differs. The best by −2 ln L (M_bh 0.15 ×) is +23.9 by AIC; the best by AIC is +2.8 by −2 ln L.

## 2026-11-06 (later) — σ_ΔAIC of the hybrid model; a first posterior

**σ_ΔAIC** (`SchwarMAX_OmegaCen_sigma_daic.ipynb` on the L4; copy in `results/discrete_test/l4_sigma_daic_sobol_v1.ipynb`;
summary in `results/grid/sobol_v1/sigma_daic_summary.json`).
- Setup: the 8 best Sobol models (28 pairs), 32 matched realisations (GH noise + a Poisson bootstrap of the stars).
- **S² = 34.3** (median 35.2, range 17.8–46.0; each ±13%). The Gaussian floor √(2 N_kin) is 64.5.
- Single-model σ_AIC ≈ 957, almost all from the star bootstrap's total-count fluctuation. It is common to every
  model (ρ ≥ 0.999) and cancels in pairs.
- Per pair: GH part 10–31, star part 13–38.
- Rebuild check: realisation 0 against the grid gives Δχ²_kin −4.5 to +8.1 and Δ(−2 ln L) −7.0 to +8.8, an AIC rms of
  about 5. That is the noise of one AIC evaluation.

**Posterior.**
- `discrete_test/emulator_sobol.py`, GP mode 'raw' (trained on ΔAIC < 2000): CV rms 60 within 100 of the min (bias
  +22). Its posterior piles up at box edges (lowest M/L, largest a_rem, M_rem ~ 10⁶): emulator artefacts, not used.
- Emulator-free: the 1024 models weighted by exp(−ΔAIC/2S²), ESS 71
  (`results/grid/sobol_v1/corner_design_weighted.png`). Medians and 16–84%:
  - log M_bh 3.86 [2.71, 4.57] (truth 4.30);
  - M/L 9.67 [8.85, 10.40] (truth 9.32);
  - log M_rem 5.50 [5.35, 5.75] (truth 5.61);
  - log a_rem −2.52 [−2.69, −2.37] (truth −2.48);
  - i 121.8 [107.6, 138.3] (truth 132).
  - Every truth lies inside its 16–84% range.
- P(M_bh < 10³) = 0.22 (prior 0.33); P(M_bh > 10⁴) = 0.46 (prior 0.33). The same within ±0.01 for S² ±13%. So at this
  temperature the data shift the odds of a ≥10⁴ BH against no BH by only about 2.
- (later) Figures for colleagues (`results/grid/sobol_v1/`; page https://claude.ai/artifact/W2zbVutgMzzcEWM9Q6oHC9):
  - **Corners with and without m_eff** (`corner_meff_compare.py`, S² = 34.3 for both, since m_eff cancels in the
    realisation scatter).
    - Weighted design points: almost identical (log M_bh 3.86 / 3.72, log M_rem 5.50 / 5.50). In the real
      evaluations m_eff chooses λ but barely moves the five parameters.
    - Emulator: the two differ, mostly from the AIC emulator's box-edge artefact.
  - **GH maps of the best model #766** (`best_model_figures.py`): CPU rebuild of its GH design with the L4 weights,
    χ²_kin 1928 (L4 library 1906) for 2080 rows. Per map:
    - LOS V 170, σ 166, h3 156, h4 149 /169;
    - PM radial σ 234, h3 195, h4 216 /234;
    - PM tangential σ 216, h3 188, h4 240 /234.
  - **PM histograms** in 0–2/2–5/5–10″ (104/531/1796 stars): orbits re-integrated on the CPU, the 4 images and the
    twin projected and weighted.
    - In 0–2″ the BH model (3e4) has wings to ±90 km/s; the best no-BH model (#15, 366 Msun, ΔAIC +27) stops near
      ±60 km/s. The fastest stars (max |v_R| 66.9 km/s) sit at its edge.
- (later) Test of the m_eff schemes: `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_meff_compare.ipynb`
  (`build_meff_compare_nb.py`; smoke test `test_meff_compare_nb.py` runs every cell, including the resume).
  - 40 random models of the plausible region (ΔAIC < 340), all at λ = 100, with 3 repeats each of:
    m_eff_GH by bootstrap (Thomas & Lipka, 10 draws); m_eff_GH by 10-fold cross-validation over the 403 sky bins
    (each fold refitted without its bins' GH rows; ½ Σ (χ²_held-out − χ²_full)); m_eff_star by 10-fold
    cross-validation.
  - Reports, per scheme, the spread across models against the noise of one estimate, and the GH agreement between
    the two schemes.
  - Note from the smoke test (55-orbit library, K = 3): cross-validation 300–500 against bootstrap ~30. Expected
    there: the cross-validation optimism scales with the actual residuals (χ²/N ≈ 3 for that library) and with the
    held-out fraction, while the bootstrap measures the response to noise. The full library (χ²/N ≈ 0.9, K = 10)
    is the real test.
  - Added (user's point: the Thomas & Lipka bootstrap perturbs the MODEL, the star cross-validation resamples the
    DATA): a GH bootstrap around the data, with the same noise draws per repeat, refitted with
    `solve_logsplit_realisations`.
    - Three GH comparisons: centring (data against model bootstrap), scheme (cross-validation against data
      bootstrap), and both.
    - All m_eff products in full float32. Smoke test passed. Its centring ratio is 0.84, in the direction of the
      4 November measurements (186/206 and 284/326).

## 2026-11-07 — m_eff: bootstrap against cross-validation (L4; results/grid/sobol_v1/meff_compare.jsonl)

40 random plausible models at λ = 100, 3 repeats each. 38 models have all four estimates: the first 2 ran with the
earlier notebook, which is also why its summary cell failed. Analysis: scratchpad `meff_compare_analysis.py`.

**Per estimate** (mean | noise of one estimate | spread across models, noise removed):
- GH bootstrap around the model (the AIC now): 180.2 | 4.1 | 4.5.
- GH bootstrap around the data: 164.6 | 4.1 | 5.1.
- GH 10-fold cross-validation: 216.1 | 5.8 | 11.0.
- Star 10-fold cross-validation: 122.4 | 3.2 | 11.3.

**Centring does not matter:** the data bootstrap is 0.91 of the model bootstrap, but almost a constant offset (the
difference varies by 1.5 across models; correlation of the per-model values 0.94).

**The scheme does matter:**
- Cross-validation is 1.31 × the data bootstrap.
- Its per-model values are uncorrelated with the bootstrap's (−0.08); the difference varies by 12.9 across models.
- The excess tracks misfit: CV − bootstrap correlates +0.68 with χ²_kin (slope 0.081 per unit χ², 31 in m_eff over
  this sample's χ² range of 378). Worse fits get an extra penalty, counting the misfit twice.

**Penalty against its own misfit** (slope of 2 m_eff against the misfit term):
- GH bootstrap −0.048;
- GH cross-validation +0.115;
- star cross-validation −0.377 (correlation −0.75). The star penalty cancels 38% of the −2 ln L_star differences
  between these models (spread 45).
- Possible mechanism (a hypothesis, untested): stars at the outlier floor contribute nothing to the cross-validation
  optimism, and worse models have more of them.

**Scale:** an m_eff difference of 11–13 between models is 22–26 in ΔAIC, ≈ 0.3–0.4 in ln L at S² = 34.3.
- (later) Weight-based bootstraps, agreed with the user:
  - stars: a weight per star, never new x or v, so no new kernels;
  - the measurement errors are already in each observed v and each P_k. They are ~1% of the observed PM variance
    (errors 1.7–1.8 km/s median, dispersion 20–21 km/s, in all three rings), so resampling the stars carries the
    dominant noise.
  - The model-centred version uses two weights: ω_k = P_k(best fit) / p̂_ring(v_k) (ring-wise KDE of the observed
    (v_R, v_T), mean 1 per ring), then Poisson(ω_k) replicas, with
    m_eff = ⟨Σ (μ_k − ω_k)[ln P_k(replica) − ln P_k(base)]⟩, base = the fit with multiplicities ω.
  - Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_meff_bootstrap.ipynb` (`build_meff_bootstrap_nb.py`;
    smoke test `test_meff_bootstrap_nb.py` passed): the same 40 models, 3 repeats each of GH Thomas & Lipka, a GH
    per-bin Poisson bootstrap, star cross-validation, a star Poisson bootstrap and the model-centred star bootstrap.
    It reports noise, spread across models, the slope against the own misfit, and the pairwise agreement.

## 2026-11-08 — Weight-based bootstraps of m_eff (L4; results/discrete_test/l4_meff_bootstrap_sobol_v1.ipynb)

The same 40 models at λ = 100, 3 repeats. Reproducible: Thomas & Lipka and the star cross-validation match the
previous run to 0.06 and 0.61.

**Per estimate** (mean | noise | spread across models, noise removed | slope of 2 m_eff against the own misfit):
- GH Thomas & Lipka: 180.2 | 4.1 | 4.5 | −0.048.
- GH per-bin Poisson bootstrap: 155.5 | 3.5 | 6.8 | +0.077.
- Stars cross-validation: 122.4 | 3.2 | 11.2 | −0.377.
- Stars Poisson bootstrap: 95.7 | 2.0 | 7.2 | −0.280.
- Stars model-centred bootstrap: 88.6 | 1.9 | 6.3 | −0.218. Centring weights mild: max ω median 2.9 (largest 6.3),
  effective sample fraction 0.95.

**Families, from correlations of the per-model values across models:**
- GH per-bin bootstrap against GH cross-validation (previous run): **+0.97**.
- GH per-bin bootstrap against Thomas & Lipka: +0.05; against the Gaussian bootstrap around the data: −0.13.
- So on the GH maps the split is resampling (which data count: cross-validation, per-bin bootstrap) against
  parametric noise on the values (Thomas & Lipka, Gaussian around the data). The centre (model or data) does not
  matter.
- The three star estimators are all resampling-type and agree with each other: bootstrap against cross-validation
  0.94, centred against cross-validation 0.94, centred against plain 0.95.
- So reweighting cannot reproduce Thomas & Lipka's model-to-model behaviour for the stars. It gives the
  cross-validation family, with less noise, less spread and weaker coupling to misfit.
- A Thomas & Lipka-type (parametric) star m_eff needs new star velocities, which means new kernels.

## 2026-11-20 — The model-centred star bootstrap in the pipeline

Decisions with the user:
- Keep one temperature S² = σ_ΔAIC for the joint AIC. On the 28 calibration pairs the GH and star parts of σ_ΔAIC are
  21.7 and 24.9 (means), with correlation +0.04 between them over realisations. Separate temperatures would tighten the
  posterior by ~20% in width while the rescaled statistic's noise grows to √(2 + 2ρ) ≈ 1.43: overconfidence, not
  information.
- m_eff_star by the model-centred bootstrap (the 2026-11-08 test), cross-validation kept as the default.

**Code** (add-only):
- `nnls_star.centring_weights`, `solve_logsplit_aic_boot`, `aic_terms_boot`. Stage A = the data fit only (no CV folds).
  Stage B = control + Thomas & Lipka mocks (as before), plus the star base fit (multiplicities ω) and n_draw Poisson(ω)
  replicas, all started from the fit and solved in one batch.
- `model_cluster_hybrid._ring_density` (ring KDE of the observed (v_R, v_T), Scott's rule, from the data only, once).
- `make_cluster_hybrid_aic(meff_star='boot_centred', star_rings=((0,2),(2,5),(5,10)), n_draw_star=20,
  boot_seed=20261120)`. Feature tag `cluster_hybrid_meff_boot`.

**Laptop checks** (`discrete_test/test_meff_boot_pipeline.py`, 50 + 5 orbits, λ = 100, the grid's solver settings):
- The centring weights equal the test notebook's formulas to 2e-6 (ring densities to 5e-7).
- The boot path and the cv path agree on χ²_kin (0.04), ln L_star (0.01), m_eff_kin (0.00) on the same library.
- The whole model and `model_batch` run with the option.
- The pipeline's shortcut (base and replicas from the fit, 3 × 100 iterations) against the test's way (from the
  pass-2 weights, 6 × 100) on the same draws: 13.85 against 14.47 (one key). In the notebook smoke test
  (2 models × 2 keys, 3 replicas): −1.27 on average, all four pairs lower; with 6 × 100 stage-B iterations −0.07. So
  the shortcut under-converges on this tiny library; the full library is checked on the L4.

**Found on the way** (not from this change):
- The working-tree `nnls.py` (uncommitted, 2026-11-19, not ours) replaced the division floor `+ 1e-8` with
  `+ 1e-12 max|σ|` in the existing ADMM solvers. Pass 1 and pass 2 fit their weights with them, and the pass-2 weights
  start and scale the two-stage solve. On the 50 + 5 test library the cv path's AIC moves by +9.1 (χ²_kin +10.2).
  With the committed `nnls.py` first on the path, the cv path reproduces the 2026-11-05 reference
  (`test_hybrid_lambdas.log`) in all five numbers to 0.01. So runs after 2026-11-19 are not like-for-like with the
  Sobol run unless the Drive copy of `nnls.py` is the committed one.
- `model_batch` against the whole model at the same θ: −126 (cv path) and −123 (boot path) in AIC on this 55-orbit
  library: the vmap rounding-order chaos of 2026-11-04 (one orbit and its twin differ by ~60%), present in both paths.
- The model evaluates `aic_terms` at the default matmul precision (TF32 on the L4) in both paths; the check notebook
  measures the effect.

**Discussed, not changed** (details and evidence in `SchwarMAX-OmegaCen/SESSION_RECORD_2026-11-04_to_11-20.md` §3):
- Discretising only inside 5″: not established. ln L_star over the 187 plausible models (ΔAIC < 340), R² against
  log M_bh alone / linear in the 5 parameters / quadratic: 0.09 / 0.40 / 0.71 at λ = 100, 0.08 / 0.32 / 0.56 at each
  model's best λ. Speed gain ~20% (estimate: star term 5.4 s → ~1.4 s of 18.9 s). Proposed decider, not run: ln L_star
  ring by ring (0–2, 2–5, 5–10″) for #766 against #15.
- Cluster against galaxy cost: the cluster bins ~5× more sample-channels (5500 orbits × 4000 steps × 4 samples × 3
  channels × 2 for the twins, against 7500 × 4 copies × 1800 × 2 × 1) at about the same throughput. Untested levers:
  2 samples per step for the GH binning, twin maps by reflection, fewer steps for outer orbits (estimate: pass 2
  8.8 s → 2–3 s).

**Notebook** `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_meff_boot_pipeline.ipynb`
(`build_meff_boot_pipeline_nb.py`; smoke test `test_meff_boot_pipeline_nb.py` passed, log in
`results/discrete_test/test_meff_boot_pipeline_nb.log`): the first 12 of the test's 40 models, 3 keys each; pipeline vs
the test's way vs 6 × 100 stage B on the same draws, noise, stage = direct call, boot vs cv path, TF32 in the AIC
terms, mean / spread / slope, solve times.

## 2026-11-20 (later) — History matching with a GP emulator; the notebook of the new pipeline

User: go straight to the emulator run with the new pipeline. The bootstrap check notebook is not run first; wave 0
of the new notebook repeats 256 `sobol_v1` models instead, which checks part of it.

**Package** (add-only): `make_cluster_hybrid_aic(aic_precision=None | 'highest')` evaluates the AIC terms (`aic_terms`,
`aic_terms_boot`, χ²_3d, χ²_2d) under `jax.default_matmul_precision`. None keeps the old trace. Tag
`cluster_hybrid_aic_precision`.

**`SchwarMAX-OmegaCen/discrete_test/emulator_hm.py`** (new; the notebook embeds its source):
- Waves:
  - wave 0 is the first 256 points of the `sobol_v1` design;
  - each later wave puts 230 models in the region where the emulator cannot rule out ΔAIC < T at 3σ, from a fresh
    Sobol sequence;
  - plus 26 more of the box's sequence anywhere.
  - Only the latest emulator decides the region.
- Emulator (the fixes listed on 11-20):
  - every model used, with targets capped at 3 T;
  - a quadratic mean (weighted least squares), and GP axes rotated to the quadratic's Hessian eigenvectors;
  - Matérn 5/2 with length scales ≥ 0.05, noise sd ≥ 5;
  - 10-fold cross-validation with the fitted kernel. It scales the sd by the rms of the standardised errors when that
    is above 1, and raises I_cut until no held-out plausible model would have been cut.
- Posterior, three ways:
  - the emulator mean summed over 2¹⁸ Sobol points of the box (global, so it cannot sit in one basin);
  - emcee on the emulator mean, started from those, run to ≥ 50 τ;
  - the models weighted by exp(−ΔAIC/2S²) / (design density), without the emulator.
- T = 15 S². For a Gaussian posterior in 5 parameters, ΔAIC/S² ~ χ²₅, so 10 S² leaves 7.5% of the mass outside and
  15 S² leaves 1.0%.

**Synthetic test** (`test_emulator_hm.py`; logs `results/discrete_test/test_emulator_hm.log` for A and B,
`test_emulator_hm_C.log` for C). Settings as in the notebook, noise 6 per evaluation, 256 + 3 × 256 models, and the
exact posterior from 2¹⁸ points of the noise-free surface. The second-basin mass by the emulator, after waves 0/1/2/3:
- A, a local minimum 15 above the global one behind a barrier of ~125 (exact mass 0.244): 0.246 / 0.243 / 0.245 /
  0.246.
  - Medians within 0.01 posterior sd from wave 0.
  - emcee 0.235–0.251; the design-weighted posterior 0.176 → 0.240.
  - CV rms 10.1 → 6.4; standardised CV errors rms 0.93–0.98.
- B, a narrow well (width 0.08) 40 below the broad minimum, where the broad bowl is 418, inside T (exact 0.069):
  0.021 / 0.038 / 0.044 / 0.061. Plain Sobol of 1024 with the same emulator: 0.046.
- C, the same well where the broad bowl is 986, outside T (exact 0.059): 0.014 / 0.019 / 0.063 / 0.068.
  - The well's centre stayed inside the region at every wave, on the emulator's own uncertainty.
  - emcee 0.047–0.051 at waves 2–3, below the summed emulator posterior.
  - Plain Sobol of 1024 with the emulator: 0.027.
  - At wave 3, one held-out plausible model would have been cut, so I_cut went up to 3.8 by itself.
- The region settles at ~0.31 of the box at T = 15 S². In the plausible region, history matching gives about 3× the
  density of a plain Sobol design, not a strong zoom.
- Caveat: smooth quadratic bowls suit a quadratic-mean emulator. On the real surface the old emulator's CV rms was 60
  within 100 of the minimum. The notebook prints the real CV every wave.

**Notebook** `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_hm.ipynb` (`build_hybrid_hm_nb.py`; smoke test
`test_hybrid_hm_nb.py`).
- Pipeline:
  - `meff_star='boot_centred'` (20 replicas), 6 × 100 stage-B iterations, `aic_precision='highest'`;
  - otherwise the `sobol_v1` settings and λ list.
- Up to 1 + 4 waves of 256 models: ~37 s per model (an estimate), ~2.6 h per wave.
- Resumable: `design.json` is saved before a wave runs; `results.jsonl`, the emulators (`emulator_after_wave<k>.pkl`)
  and the posteriors (`posterior_wave<k>.json`, `corner_wave<k>.png`) are read back.
- Stops early when the CV rms is ≤ 10 for ΔAIC < 10 S² and the medians moved by ≤ 0.2 of the half width.
- Section 5 compares wave 0 with `sobol_v1` on the same 256 models.
- CPU smoke test (`results/discrete_test/test_hybrid_hm_nb.log`; 50 + 5 orbits, waves of 8, 3 per call): every cell
  runs, including:
  - 3 waves; a resume (every step read back, 0 s); extending to a 4th wave; the comparison cell against the local
    `sobol_v1` copy;
  - ~12 s per model on the CPU; peak RSS 1.68 GB.
- Found in the smoke test:
  - Pickling the `Emulator` object fails when the class is defined in a cell. It now pickles plain state
    (`Emulator.state` / `from_state`), and a rebuilt emulator predicts identically (max |Δ| 0).
  - The "averaged over the emulator sd" posterior, exp(−μ/2S² + sd²/8S⁴), collapses onto the most uncertain corner
    when the sd is large (e.g. log M_bh 2.008 [2.007, 2.009] after wave 1). It is printed as a diagnostic only and is
    not in the stopping rule.
- Default path unchanged: with the committed `nnls.py` first on the path, the cv path at log10 λ = 2 on the 50 + 5
  library still gives the 11-05 reference in all five numbers (AIC 50698.87, χ²_kin 6039.81, ln L −22273.44,
  m_eff_kin 31.12, m_eff_star 24.97).

## 2026-11-21 — The hm_v1 run (L4; results in SchwarMAX-OmegaCen/results/grid/hm_v1)

5 waves, 1280 models, ~39 s per model. The stopping rule did not fire.
- **The emulator over the waves:**
  - CV rms within ΔAIC < 100 went 224 → 112 → 76 → 57 → 53; bias at ΔAIC < T +120 → +10.
  - Noise sd 50 (the upper bound) at waves 0–1, then 14 at wave 4.
  - Its sd where the posterior is: median 180 → 55 (2S² = 68.6).
  - The region went 0.498 → 0.333 of the box.
- **Wave-4 posterior** (emulator; emcee and the design-weighted models, ESS 180, agree within ~0.1 in every median):
  - log M_bh 3.90 [2.69, 4.46];
  - M/L 9.65 [8.65, 10.46];
  - log M_rem 5.54 [5.34, 5.76];
  - log a_rem −2.53 [−2.71, −2.33];
  - i 122.9 [107.7, 139.2];
  - P(M_bh < 10³) 0.23, P(M_bh > 10⁴) 0.44.
  - The same widths as the `sobol_v1` 1024-model design-weighted posterior (log M_bh 3.86 [2.71, 4.57], P > 10⁴ 0.46).
    So the broad posterior is the likelihood at S² = 34.3, not the sampling.
- **The BH signal** (scratchpad `hm/constraint.py`, `hm/negmu.py`):
  - The best M_bh > 10⁴ model against the best M_bh < 10³ model at the same λ: ΔAIC +44.5 to +51.1 for every λ, i.e.
    1.3–1.5 S², a likelihood ratio of ~2.
  - In pieces: χ²_kin favours the no-BH model by 9–22; −2 ln L_star favours the BH by 35–59; 2Δm_eff adds 12–29
    against the no-BH model.
  - The best no-BH model (#859) has more concentrated remnants (a_rem 0.0026 kpc) than the best BH model (#827,
    0.0041; truth 0.0033).
  - Along log M_bh the evaluated models' lower envelope is +46 to +76 for log M_bh < 3.5, ~0 at 4.25–4.5, +89 at
    4.75–5.
  - Emulator slice at the true M/L, M_rem, a_rem, i: log M_bh 2.0 is +87 above the slice minimum (log M_bh 4.1), but
    the emulator sd there is 52–66.
- **Emulator check:**
  - It predicts AIC below the best model in 0.24% of the box, holding 14.5% of the emulator posterior; those points
    are ~0.15 from the nearest model, not at the edges.
  - In-sample rms 2.7 for ΔAIC < 100.
  - Clipping μ at 0 changes nothing material (P(M_bh < 10³) 0.23 → 0.24).
- **M/L and the remnants against the enclosed mass** (scratchpad `hm/mass.py`).
  - Units: M/L is in Msun per mock tracer star. The MGE's L counts stars of the 300,000-star wide sample (total
    298,595), so the truth 9.32 means M_star = 2.78e6 Msun.
  - Posterior (wave-4 emulator), half-width of the 16–84% range over the median, and median/truth:
    - M/L 9.4% (1.035); M_rem 52% (0.846);
    - projected M(<R): R = 30″ 18.5% (0.949), 100″ 5.4% (0.990), 300″ 5.5% (0.997), 1000″ 6.0% (1.016).
  - The 13 evaluated models within ΔAIC < S²: M(<100″) 3.4%, M(<300″) 2.8%, both within 1% of the truth.
  - So the mass profile over the data range is constrained without bias; the split into stars and remnants is not.
    The remnant Plummer (a = 129″ at the truth) is 27–35% of M(<30–100″). Posterior correlations: M/L–log M_rem −0.58,
    log M_rem–log a_rem +0.62.
  - Inside 10″ the mass is poorly constrained (posterior M(<2″) median 0.41 × truth, M(<10″) 0.58 ×): the no-BH tail.
  - Data extent: the PM and LOS bins reach R = 346″ (90% of the binned pixels within 292″, median 215″; the dict's
    grid, 210 × 210 over ±420″). The remnant Plummer is 18% of M(<300″) at the truth, so no part of the data is
    star-dominated.
- **Literature on M/L in ω Cen** (arXiv abstracts; 2408.00939 read in full):
  - van de Ven+2006 (astro-ph/0509228), Schwarzschild: M/L_V = 2.5 ± 0.1, mass follows light.
  - Watkins+2013 (1308.4789), discrete Jeans: 2.71 ± 0.05, constant M/L.
  - Bañares-Hernández+2024 (2408.00939): stars plus a free central Plummer (2–3e5 Msun, a = 1.5–2.2 pc) plus an IMBH;
    M_star 2.68 ± 0.05e6. Their LOS data (Reijns+2006, Sollima+2009) reach ~32′.
  - Multimass models (Sollima & Baumgardt 2017, 1708.09529; Dickson+2023, 2308.13037) tie the dark remnants to the
    stellar mass function through mass segregation.
  - BH–remnant degeneracy in ω Cen: Zocchi+2019 (1806.02157), ~5% of the mass in stellar-mass BHs; Baumgardt+2019
    (1907.10845), 4.6%.
- **The user's argument (decoupling).** The BH acts only inside ~10″, so the GH term's response to M_bh is model noise
  and should not set the M_bh uncertainty. σ_ΔAIC is the scatter between fixed libraries over paired realisations
  (galaxy notebook cell 18; ours the same); for almost identical models it measures the libraries' chaotic difference.
- **Step 1** (scratchpad `hm/step1_gh_mbh.py`, `.log`; 1280 hm_v1 models; emulators with unrotated axes):
  - GH part (χ²_kin + 2 m_eff_kin), at the best λ:
    - with M_bh: CV rms 57 (within 10 S² of the minimum, S²_GH = 21.7), bias +13, noise sd 22, M_bh length scale 0.61;
    - without M_bh: CV rms 166, bias +86, noise sd 50 (the upper bound).
    - At log10 λ = 2: 68 against 187.
  - Along log M_bh at the best model's other parameters, the GH part spans 172 (best λ) and 138 (λ = 100): +74 at 10²,
    +25 at 10^4.5, +194 at 10⁵, with emulator sd 23–91 along the slice.
  - Star part: CV rms 29 with M_bh against 103 without. Along the slice it spans 209–214: no BH (10²–10³) is +130 to
    +166 above 10^4.5 (sd 10–31), much more than the 40–55 after re-optimising the other parameters.
  - So in the model's output the GH AIC depends smoothly on M_bh; it is not noise. Two candidate causes:
    - the joint solve shares the orbit weights, so the stars pull the GH fit;
    - direct physics at large M_bh (G M_bh/σ² ≈ 1 pc ≈ 40″ at 10⁵ Msun).
- **Notebook** `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_split_aic.ipynb` (`build_split_aic_nb.py`, smoke test
  `test_split_aic_nb.py`). No package change.
  - A: σ_ΔAIC by component (GH; stars 0–2″, 2–5″, 5–10″) over the 32 realisations of the σ_ΔAIC notebook, for:
    - the 8 best hm_v1 models;
    - M_bh varied alone at the best model's and at the truth's other parameters, each with a near-twin (M_bh × 1.001);
    - a GH-only fit of every model (stars' weights 0) to separate the shared-weights coupling from direct physics.
  - B: the component AICs of the 646 hm_v1 models within 15 S², with the star m_eff split by ring (the rings add up to
    the total).
  - C: the factorised posterior (outer emulator without M_bh, inner emulator with it, temperatures from A) against the
    joint one.
  - Smoke test (50 + 5 orbits): every cell runs, with resume; peak RSS 1.04 GB. Component check: #827's GH + rings
    = 52352.4 against its AIC 52352.5.
- **Where M_bh enters the library at large radii** (scratchpad `hm/ic_mbh.py`; the package's IC functions, no
  integration; M_bh 1e2 against 2e4 at the truth's other parameters).
  - Jeans σ on the equator, ratio 2e4/1e2: 1.40 at 10″, 1.10 at 30″, 1.020 at 100″, 1.006 at 300″, 1.003 at 1000″.
    The outer ICs' speeds change by +3.8% (start radius 30–100″), +0.9% (100–300″), +0.4% (>300″).
  - The inner-start ICs change character. Fraction with a radial-orbit apocentre (Φ_eq(r) = E, an upper bound) beyond
    10″, no BH | BH:
    - main ICs starting at 0–1″ (583): 0.94 | 0.32;
    - main ICs starting at 1–10″ (655): 1.00 | 0.78;
    - tail ICs (500; speed 0.3–0.9 × the local v_esc, so it scales with M_bh): 1.00 | 0.48. Their median apocentre is
      268″ | 8″; beyond 100″: 0.94 | 0.30.
  - So ~5465 against ~4700 of the 5500 integrated orbits reach the GH region (×2 with the twins). Without a BH, ~16%
    more columns, all centrophilic, can shape the GH maps.
  - This fits the no-BH models' larger m_eff_kin (2Δm_eff_kin +11 to +20 at the same λ) and lower χ²_kin, and it is a
    model artefact: the library's coverage at large radii depends on M_bh.
  - Standard Schwarzschild grids (orbits launched on an energy grid log-spaced in r_circ(E)) keep the radial coverage
    fixed by construction.
- **The split-AIC notebook on the L4** (executed copy `results/discrete_test/SchwarMAX_OmegaCen_split_aic.ipynb`; the
  same copy in `discrete_test/`).
  - **A, the 8 best models (28 pairs).** Mean σ_ΔAIC: GH 17.9, stars 0–2″ 8.4, 2–5″ 10.2, 5–10″ 15.1, outer (GH +
    2–10″) 25.2, total 26.9. The cross-validation pipeline's calibration was 34.3.
  - **A, M_bh varied alone.** ΔAIC against the reference [GH, 0–2″, 2–5″, 5–10″, total], σ in brackets:
    - best model's other parameters (reference 2.75e4):
      - twin ×1.001: [+6.6, −0.1, −4.0, +6.1, +8.5] (σ total 7.8);
      - 1e2: [+110, +36 (24), +47, +50, +242 (40)]; GH-only Δχ²_kin +99.4 (joint +105.0);
      - 1e4: [+51, −5, +9, +50, +104]; GH-only +46.4;
      - 5e4: GH +54, GH-only +46.4; 1e5: GH +473, GH-only +369.
    - truth's other parameters (reference 2e4):
      - twin: [−2.2, +3.3, +0.2, −3.1, −1.8] (σ 8.8); GH-only −5.4;
      - 1e2: [+45 (17), +33 (23), +19, +27, +124 (34)]; GH-only +26.2 (joint +30.4);
      - 1e3: GH-only +30.9; 3e3: +25.3; 1e4: +9.1; 5e4: +74.6; 1e5: +452.7.
  - Readings:
    - **The model's own noise for a negligible change is small:** twin σ_ΔAIC total 8–9; GH-only Δχ² 2–5.
    - **The GH-only fit responds to M_bh** far beyond that: no BH costs +26 to +31 at the truth's other parameters and
      +99 to +105 at the best model's. Joint and GH-only agree, so the shared-weights coupling is small.
    - **The sign contradicts the IC-coverage hypothesis** (no BH → more columns → lower χ²): the no-BH χ² is higher. So
      coverage is not the main cause at fixed other parameters.
    - **Physics can produce an effect near 10–30″.** The model's own Jeans σ (2e4/1e2) is 1.40 at 10″ and 1.10 at 30″,
      so the BH changes the kinematics just outside the hole. Unresolved without the GH Δχ² per bin against radius.
    - **The 0–2″ stars:** ΔAIC +22 to +36 for no BH with σ 22–25. Their σ is large exactly for the BH / no-BH pairs
      (8–9 for 1e4 or 5e4 against the reference, 2 for the twin). The 2–10″ rings carry as much or more: +34 to +97 for
      no BH.
  - **B:** 646 models rebuilt, AIC against hm_v1 mean +0.2, rms 10.5; 19.2 s per model.
  - **C:**
    - CV rms: outer with M_bh 34.5, without 89.0 (noise at the bound 50); inner 4.2.
    - S²_in 16.3, S²_out 25.2, S²_tot 26.9.
    - log M_bh: joint 3.94 [2.87, 4.44], P(<1e3) 0.19, P(>1e4) 0.46; factorised (outer without M_bh) 3.81
      [2.68, 4.49], 0.24, 0.40; factorised with M_bh in the outer term 3.99 [3.06, 4.43], 0.15, 0.49.
    - So removing M_bh from the outer term widens the M_bh posterior. The inner stars alone do not constrain M_bh more
      tightly.
- **Where in radius the GH maps feel M_bh** (`discrete_test/gh_mbh_radial.py`; `results/discrete_test/gh_mbh_radial.{log,json,png}`;
  CPU rebuilds, hm_v1 settings, GH-only fits, ~78 s per model).
  - The CPU reproduces the L4: truth reference 1839.2 (L4 1840.7); best model's reference 1745.9 (L4 1741.4).
  - No BH (1e2) against the reference, GH-only Δχ²_kin:
    - truth's other parameters: +30.2 (twin +1.2);
    - best model's other parameters: +94.6 (twin −1.2).
  - It is spread over the field. Half of the increase lies inside 56″ (truth) and 77″ (best); 75% inside 127″ and
    160″.
  - **Truth set, by annulus** (10–20, 20–30, 30–50, 50–100, 100–200, 200–400″): +5.5, +2.2, +4.0, +10.0, −0.4, +8.9.
    - By GH order: h1 (= LOS V; PM h1 is not fitted) +25.3, h2 −2.8, h3 +2.6, h4 +5.0.
    - LOS +10.8 at 50–100″ and +12.3 at 200–400″; PM_R +7.1 inside 30″.
  - **Best set, by annulus:** +14.3, +8.7, +14.7, +18.0, +31.2, +7.7. By GH order: h1 +21.3, h2 +43.2, h3 +17.0,
    h4 +13.1.
  - **The no-BH model's σ is lower everywhere,** falling off with radius:
    - truth: −5.3%, −4.3%, −1.7%, −0.9%, −0.5%, −0.15%;
    - best: −5.8%, −4.8%, −2.4%, −1.7%, −1.0%, −0.25%.
    - That is the pattern of a missing central mass at fixed M/L and remnants: the BH's mass is part of M(<r) at every
      radius. Physics, and degenerate with M/L and the remnants once those are free.
  - **The truth set's LOS-V part** (+25 of +30, at 50–100″ and 200–400″) is not a dispersion effect. Its cause is
    unknown. Hypothesis, untested: the no-BH library has ~1700 more centrophilic orbits reaching 100–300″, and at λ = 100
    the regulariser spreads weight onto them, diluting the rotation.
- **BH against no BH with the other parameters free** (`discrete_test/daic_bh_pairs.py`; `results/discrete_test/daic_bh_pairs.{log,json}`,
  `_models.jsonl`).
  - Setup: the 3 best hm_v1 models with M_bh > 1e4 (#827, #948, #1043) and with M_bh < 1e3 (#859, #1247, #1271).
    CPU rebuilds, 20–31 min each, data fits within ~10 of hm_v1. The 32 realisations of the σ_ΔAIC notebook.
  - BH–noBH (9 pairs): |ΔAIC| 35–59 (mean 49.3), σ_ΔAIC 33.5–41.7 (mean 39.3), z = ΔAIC/σ 0.85–1.50 (mean 1.26).
    - σ by component: GH 22.3, 0–2″ 22.5, 2–5″ 14.2, 5–10″ 15.6.
  - Within a group: BH–BH σ 24.2 (0–2″ 6.2), noBH–noBH 19.9 (0–2″ 5.5).
  - So the 0–2″ stars' scatter is large only for BH/no-BH pairs: the preference rests on a few fast stars, which the
    Poisson bootstrap drops or keeps.
- **The temperature, by the variance-to-mean rule.**
  - For a proper likelihood, a model against the truth has Var(Δχ²) = 4 E(Δχ²) over data realisations. So
    T = σ²/(4|ΔAIC|) estimates the inflation of the AIC over a proper −2 ln L.
  - M_bh varied alone at the truth's other parameters (reference = the truth; |ΔAIC| ≫ the floor): T = 2.3, 3.4, 2.3,
    2.1 (no BH, 1e3, 3e3, 5e4).
  - At the best model's other parameters: 1.7, 1.9, 2.0, 1.4, 2.6. At 1e5: 0.65–0.73.
  - BH–noBH with the other parameters free: 6.1–12.2 (mean 8.1; 7.7 without the twin floor). This is an upper bound:
    neither model is the truth, so σ reflects their mutual distance.
  - So the AIC behaves like −2 ln L inflated by ~2–8. S² = 26.9 (the mean pairwise σ of the 8 best models) is not a
    temperature: σ scales like 2√D, and those pairs lie far apart. The user's 8.5 (the twin floor) matches the
    conservative upper end.
- **What a lower temperature does with the existing models** (equal weights, design density ignored):
  - S² 26.9: ESS 129, P(M_bh < 1e3) 0.19, P(> 1e4) 0.55;
  - S² 8.5: ESS 16.5, P 0.04 / 0.80;
  - S² 2: ESS 2.3, P 0.00 / 0.92.
  - At S² ≈ 8.5, the 1280 models and the emulator (CV rms 53 near the minimum, against 2S² = 17) cannot resolve the
    posterior. It needs dense sampling near the minimum.
- **The hm_v1 posterior at S² = 8** (user decision; scratchpad `hm/posterior_s2.py`, `.log`;
  `results/grid/hm_v1/posterior_S2_8.{json,png}`).
  - 6 models lie within 2S² = 16 of the minimum, 59 within 10 S².
  - Emulator refitted for this temperature (T = 120, cap 360): CV rms 64 (within 10 S²), bias +44, z rms 1.48, noise
    sd 30. Its sd where the posterior is: 36–47; the wave-4 emulator's: 84–91. Both are against 2S² = 16.
  - log M_bh [16, 84%] and P(M_bh > 1e4):
    - refit emulator: 3.77 [3.29, 4.13], 0.26 (emcee on it: 3.75, 0.25);
    - wave-4 emulator: 4.02 [3.86, 4.23], 0.58, with box-edge M/L and a_rem;
    - the models / design density (no emulator, ESS 14.8): 4.41 [3.97, 4.46], 0.81. Six models carry 58% of the
      weight (#827, #948, #660, #1043, #329, #1128).
  - The model-weighted posterior's other parameters (truth): M/L 9.56 [8.74, 10.34] (9.32); log M_rem 5.57
    [5.37, 5.65] (5.61); log a_rem −2.48 [−2.59, −2.39] (−2.48); i 117 [112, 131] (132).
  - Not resolved: the emulators' errors are 2–5 × 2S², and the evaluation noise (rebuild rms 10.5, twin σ 8–9) is
    about S². The three estimates disagree.
- **The M/L shift is a prior-volume effect** (scratchpad `hm/prior_ml.py`).
  - The hm_v1 posteriors were reweighted from the design's prior (uniform in M/L and log M_rem) to a prior uniform in
    M/L and in f_rem = M_rem / M_star (weight ∝ f_rem, the Jacobian). Truth: M/L 9.322, log M_rem 5.613, f_rem 0.147.
  - Emulator, S² 26.9: M/L 9.81 → 9.37; log M_rem 5.50 → 5.62; f_rem 0.108 → 0.151.
  - Models / design density, S² 26.9: M/L 9.56 → 9.12; S² 8: 9.56 → 9.20 (log M_rem 5.57 → 5.61).
  - Emulator, S² 8: M/L 9.60 → 9.11.
  - log M_bh moves by ≤ 0.06.
  - So the log-uniform M_rem prior, along the M/L–M_rem degeneracy, pushed M/L up.
- **Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_hm2.ipynb`** (`build_hybrid_hm2_nb.py`; smoke test
  `test_hybrid_hm2_nb.py`). The hm_v1 pipeline (checked against the seed run's settings), plus:
  - **Temperature:** S² = the near-twin floor, i.e. the mean σ_ΔAIC of the 4 best seed models against their twins
    (M_bh × 1.001) over the 32 realisations. Check: T = (σ² − σ_twin²)/(4|ΔAIC|) on each anchor's no-BH version.
    `S2_SOURCE` may also be a number.
  - **Prior:** uniform in f_rem (default; `PRIOR = 'design'` gives the old prior). M/L range 0.7–1.3 × the truth; both
    priors are printed.
  - **Seed:** the 1280 hm_v1 models, re-expressed in the new box. Their design density is converted from the seed
    run's own (box volume ratio 2).
  - **Waves:** of 256 at T = 15 S², cap 3T, with the stopping rule CV rms ≤ 2 S² and median shift ≤ 0.2.
  - Posterior three ways with the prior, plus f_rem quantiles. Progress bars (tqdm) for the runs, the temperature and
    emcee.
  - `emulator_hm.emcee_posterior` gained `log_prior` and `progress` (defaults unchanged).
  - **Wave-0 posterior restricted to the seed's box.** On the seed alone (S² 8, the widened box), the emulator puts 60%
    of the weight at M/L outside 0.85–1.15 × the truth, where no model lies: it extrapolates to AICs 30 below the best
    seed model with sd 39 (scratchpad `hm/wave0_box.py`). Inside the seed box: ESS 104, M/L 9.18, log M_bh 3.91.
  - **Smoke test** (50 + 5 orbits for the new models and the temperature, the local hm_v1 seed, waves of 8):
    - every cell runs: the temperature (read back on a re-run), 2 waves, the resume, the summary; tqdm bars;
    - peak RSS 2.38 GB;
    - with the restriction, the wave-0 emulator posterior's ESS went 2 → 45 and its sd at the posterior 332 → 61;
    - the seed check refuses a pipeline that differs from the seed's (the test exempts only the library size).

## 2026-11-22 — The hm2_v1 run (L4; results/grid/hm2_v1; executed copy results/discrete_test/l4_hybrid_hm2_v1.ipynb)

- **Temperature** (4 anchors, the best seed models):
  - near-twin σ_ΔAIC 7.8, 9.8, 6.2, 7.4 → S² = 7.84;
  - variance-to-mean check on the anchored no-BH pairs: T = 1.60, 1.71, 2.93, 1.57 (median 1.66);
  - no BH against the anchor at fixed other parameters: ΔAIC +242, +215, +76, +253 with σ 40, 40, 31, 41 (z 6.0,
    5.4, 2.5, 6.2).
  - So S² = 7.84 is conservative: about 4 × the inflation the M_bh-only pairs imply.
  - Rebuilt anchors match the seed AICs within 13.
- **Waves:** 3 waves of 256 models, 38.9 s per model; the stopping rule never fired.
  - New models within 2S² (15.7) of the minimum: 0, 1 (#1712, +7.5), 0. Within 10 S²: 4, 9, 13. No model beat #827.
  - Region 0.587 → 0.425 → 0.357 → 0.303 of the box.
  - Emulator: CV rms 57 → 59 → 66 → 64 (target ≤ 15.7); bias +38 → +47; noise sd 27 → 31; sd at the posterior 32–36.
- **Posterior after wave 3** (S² 7.84, prior uniform in f_rem):
  - emulator / emcee: log M_bh 3.98 [3.65, 4.27], M/L 10.46 [9.48, 11.05], log M_rem 5.37, f_rem 0.075, i 123,
    P(M_bh > 1e4) 0.47.
  - Over the waves its M/L drifted 9.33 → 9.99 → 10.23 → 10.46 and its f_rem 0.131 → 0.075, following the new
    models into the widened M/L range.
  - The models / design density (no emulator, ESS 20): log M_bh 4.36 [3.97, 4.46], M/L 9.30 [8.37, 10.02], log M_rem
    5.61 [5.49, 5.75], log a_rem −2.46 [−2.58, −2.39], f_rem 0.144 [0.107, 0.209], i 118.8 [111.8, 131.4];
    P(M_bh < 1e3) 0.04, P(> 1e4) 0.79.
    - Stable over the waves (log M_bh 4.41 → 4.36, M/L 9.20 → 9.30).
    - Every truth inside its range except i (132, at the 84% edge).
    - It rests on the ~7 models within 2S²; each model's AIC carries ~10 of evaluation noise (rebuild rms 10.5), ≈ 1.3 S².
- **Reading:** at S² ≈ 8 the posterior lives on a scale (~16 in AIC) far below the emulator's error (64). The
  emulator's uncertainty keeps the plausible region at 30% of the box, so history matching cannot zoom in. 768 more
  models neither improved the emulator nor added models near the minimum. The emulator posterior is not usable at
  this temperature.
- **Why the emulator fails** (scratchpad `hm/emu_diag.py`, `.log`). 10-fold CV on the hm2 models within 10 S² (84 of
  2048).
  - Evaluation noise of one AIC: near-twin differences +8.3, +1.8, −8.9, −5.6, +8.5, −1.8 (rms 6.5), i.e. ~4.6 per
    evaluation; ~7 from the GPU/CPU rebuilds (rms 10.5).
  - V0, the run emulator (all models, cap 3T, quadratic mean, rotated axes): CV rms 64.5, bias +48, noise sd 31,
    length scales 0.09–0.51.
  - V1/V2, trained only on ΔAIC < 150 (262 models), noise fitted or fixed at 7: CV rms 30.5, bias +23, noise sd 6.5.
    Length scales (unrotated): M_bh 0.04, M/L 0.11, M_rem 0.03, a_rem 10, i 0.05 of the box.
  - V3/V4, ΔAIC < 250 (537 models): CV rms 52–55. V5, AIC at fixed λ = 100: 50.8 (so the min over λ is not the cause).
  - Reading:
    - the global training set sets the GP's scales by the large-scale walls and calls the local structure "noise";
    - locally the surface is rough on 0.03–0.11 of the box, 2–4 × shorter than the posterior half-widths, which
      84 models in 5-D cannot interpolate;
    - hypothesis, untested: a library-realisation field (each θ gets its own library; the near-twin differs by only
      6.5, independent IC seeds by 11–15 in the 10-29 test);
    - part of the positive bias at the best models may be the winner's curse of noisy evaluations.
- **Literature** (arXiv abstracts):
  - GP surrogates of noisy, expensive log-likelihoods, trained where the posterior is, with posterior-targeted
    (batch) acquisition:
    - Järvenpää, Gutmann, Vehtari & Marttinen 2021 (1905.01252), hierarchical GP, batch designs;
    - Acerbi 2018, 2020 (1810.05558, 2006.08655; VBMC, noisy version);
    - El Gammal et al. 2022 (2211.02045; GPry: GP + SVM classifier for extreme values, active learning);
    - Kandasamy et al. 2017 (1702.01145; BAPE);
    - Gutmann & Corander 2016 (1501.03291; BOLFI);
    - Järvenpää & Corander 2021 (2104.03942).
  - History matching: Bower et al. 2010 (1004.0711), Vernon, Goldstein & Bower 2014 (1405.4976).
  - Schwarzschild calibration with multivariate outcomes: Chakraborty et al. 2024 (2404.03152).
- **The local emulator** (`discrete_test/emulator_local.py`, new; validation in scratchpad `hm/validate_local.py`, `.log`,
  on the 2048 hm2 models, S² 7.84). CV within 10 S² by actual / by prediction: rms, bias, z.
  - First version, a fitted positive-definite quadratic bowl as the mean: the centre ran out of the box (u = 28.9).
    Bounded to the box, it sat on the box edges, and its posterior followed the bowl (M/L 8.42, log M_rem 5.99,
    f_rem 0.40). Rejected.
  - **'spread' mean** (centre and axes from the models within 10 S², only an offset and a curvature ≥ 0 fitted),
    GP in the spread frame, length scales ≥ 0.5 spreads, noise 3–40:
    - t_train 15 (173 models): 19.3 / 20.9, bias +11.5 / +2.7, z 1.03 / 1.10, noise 14.5;
    - t_train 10: 15.6 / 15.5, bias +0.4 / −0.2, noise 9.7;
    - t_train 20: 25.6 / 26.4; t_train 30: 27.7 / 27.9;
    - ls_min 0.3 or 1.0: no change.
    - Against the run emulator's 64.5 / bias +48: three times better and unbiased by prediction.
  - **Trust region and acquisition.**
    - Without a trust region the posterior leaks to poorly sampled places (sd at the posterior median 18, 90% 37;
      P(M_bh < 1e3) 0.17).
    - With trust 1.0 spread: log M_bh 4.47 [3.43, 4.86], M/L 8.78 [7.36, 10.29], log M_rem 5.72 [5.44, 5.97],
      log a_rem −2.45, i 121 [110, 133], f_rem 0.20 [0.09, 0.41], P(M_bh > 1e4) 0.72. Every truth is inside; sd at
      the posterior median 14.
    - BAPE's variance rule picked points predicted 100 above the minimum. The IQR rule (exp(f) sinh(0.6745 s)) picks
      points 0.5–1.4 posterior widths from the centre, predicted 2–30 above the minimum.
  - Warm-started refit: 1.5 s (cold 5.4 s), the same fit.
- **Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_hm3.ipynb`** (`build_hybrid_hm3_nb.py`, smoke test
  `test_hybrid_hm3_nb.py`).
  - Seeded with hm2_v1: its box, prior, pipeline (checked) and S² 7.84.
  - Section 4: the library noise. The 8 best seed models are re-evaluated in a regrouped batch (evaluation noise) and
    with 2 new IC sets (positions seed 20261022 + 1000k, velocities + 1, tails 20261028 + 1000k). Common offsets are
    removed. The emulator's noise is then bounded to [0.7, 1.5] × the library noise.
  - Section 5: active learning in batches of 32 (IQR rule, kriging believer, trust 1.5) up to 512 models. After each
    batch: the emulator, its CV, the posterior (trust 1.0), and the stopping rule (sd at the posterior ≤ 0.5 S² and
    shift ≤ 0.2 σ).
  - Section 6: the final posterior with emcee as a check; the hm2 models' numbers for comparison.
  - Smoke test (50 + 5 orbits for the new models, the local hm2 seed): every cell runs, including the read-back of the
    library noise, 2 batches, the resume and the final posterior with emcee; peak RSS 1.84 GB.
  - Safeguard added: in the first smoke run the absurd noise bounds (the test's mixed AICs) made the GP's sd collapse
    to 0, and the stopping rule fired with the emulator uncalibrated (CV z rms 0.10). The rule now also needs ≥ 4
    batches and CV z rms within 0.7–1.5.
  - **Superseded the same day** by the fresh-start notebook below (the user: as a mock test, the method should run
    from the beginning, with S² and the design self-consistent). hm3 was never run.
- **Cost of hm2's 2048 models** (scratchpad `hm/budget.py`; the local emulator on hm2, S² 7.84). Fraction of the box
  within 2 / 5 / 10 / 15 S² of the minimum: 0.0003 / 0.003 / 0.030 / 0.35. hm2's models within 2 / 5 / 10 S²:
  7 / 18 / 84 of 2048; every earlier wave of 256 added 0–2 within 2 S² and 4–15 within 10 S².
- **Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_hybrid_al.ipynb`** (`build_hybrid_al_nb.py`; run tag
  al_v1; no models of earlier runs).
  - Box, prior and pipeline as in hm2_v1.
  - Section 4: 256 Sobol points.
  - Section 5: S² from the near-twin floor at the 4 best stage-0 models (with the no-BH check), and the library noise
    at the 8 best (2 new IC sets, plus the regrouped evaluation).
  - Section 6: active learning in batches of 32: 28 IQR points (kriging believer, trust 2.5) and 4 Sobol points of the
    box. The training window is 15 S², widened to ≥ 40 models. The posterior uses trust 2.0. The stopping rule
    (sd ≤ 0.5 S², shift ≤ 0.2 σ, CV z in 0.7–1.5, ≥ 4 batches) is followed by 2 confirmation batches; at most 512 new
    models.
  - Section 7: the final posterior, emcee, the convergence figure and cost.json.
  - Section 8: S² and the library noise re-measured at the final best models, and the posterior at the new S².
- **Dry runs on synthetic AICs** (`test_al_synthetic.py`: the notebook's own stage-0, active-learning and final cells;
  white noise of sd σ per evaluation; S² 7.84; logs `results/discrete_test/test_al_synthetic*.log`). Emulator time
  ≤ 2 s per batch on the laptop CPU.
  - Oracle 'fit40' (a LocalEmulator on hm2 within 40 S²), σ 14.5. Rejected as a test function: it is nearly flat along
    two directions and extrapolates a valley 40 below any hm2 model at the box corner (log M_bh 5.0, log M_rem 4.5);
    41% of its posterior lies > 1 spread from the run's models. The run ended 0.4–0.7 σ off after 768 models, and the
    rule never fired (sd 9.3). Lesson: active learning does not find a valley that neither the Sobol points nor the
    emulator point to.
  - Oracle 'gauss' (hm2's local-emulator posterior: centre and covariance, walls everywhere). Offsets (max over the 5
    parameters) and 16–84% width ratios against the exact answer:
    - trust 1.0, σ 14.5, full width: rule fired at 416 models; ≤ 0.10 σ; widths 0.89–1.04;
    - trust 1.0, σ 7: rule fired at 384; ≤ 0.09 σ; widths 0.82–0.96;
    - trust 1.0, σ 14.5, half width: rule fired at 480; ≤ 0.30 σ; widths 0.70–1.02 (tails cut). With the final
      emulator, trust 2 gave widths 0.87–1.18, and the medians did not move;
    - **trust 2.0 / 2.5 (adopted):**
      - half width: rule fired at 448 models; ≤ 0.24–0.29 σ; widths 0.86–1.24;
      - full width: rule fired at 512; ≤ 0.22 σ; widths 0.96–1.12.
  - The posterior mass at the trust edge was dropped as a diagnostic: 0.4–0.5 even when the posterior was right (in
    5-D most of the volume within a radius lies near it). It was replaced by the change of the medians and widths when
    the trust radius is widened 1.5×: ≤ 0.06 once the run settled.
  - Caveat: white noise on a smooth surface is optimistic. The real library noise is roughness at fixed parameters,
    so the real run may need more models (an estimate, not measured).
- **Smoke test of the al notebook** (`test_hybrid_al_nb.py`; CPU, 50 + 5 orbits; stage 0 of 8, 1 anchor, 2 models × 1
  IC set, batches of 4, 8 new models). Every cell runs: the read-backs of sections 4, 5 and 8, the resume of section
  6, the final posterior, emcee, both figures and cost.json. Peak RSS 1.88 GB. (Its numbers mean nothing at 55
  orbits. The regrouped evaluation was bit-identical on the CPU, 0.0.)

## 2026-11-23 — al_v1 on the L4 (from zero models)

Executed notebook `results/discrete_test/l4_hybrid_al_v1.ipynb`; results `results/grid/al_v1/`; diagnostics in the
scratchpad (`hm/diag_al_v1.py`, `diag_al_v1b.py`, read-only on the results).
- **Cost:** 768 models (256 Sobol + 448 acquired + 64 Sobol), 39.7 s per model, 8.5 h on the GPU; emulator 0.04 h.
  The stopping rule never fired.
- **Stage 0:** best model log M_bh 3.96, M/L 9.09, M_rem 5.3e5, a_rem 0.00365, i 139.5.
- **Temperature:**
  - stage 0: S² 8.45 (7.7–9.4), T 1.0–3.2;
  - final: 9.18 (6.4–10.9), T 1.15–3.3;
  - the posterior at 9.18 moves the medians by ≤ 0.1 σ.
- **Library noise per model:**
  - 13.7 (stage 0) and 11.3 (final); the regrouped evaluation 0.1;
  - the final emulator's fitted noise is 12.2, in agreement with the direct measurement;
  - the final best 8 models (13.5 AIC apart) do not keep their ranking with new ICs (rank correlation −0.26, −0.14);
  - their new-IC AICs are higher by 21.5 and 5.0 on average (selection bias).
  - The single-model rebuild differs from the batched run by +2.6 (stage-0 anchors) and +12.6 (final anchors) on
    average.
- **Design and emulator:**
  - 14 / 135 models within 2 / 5 S² of the best measured AIC (hm2: 7 / 18 of 2048);
  - CV within 10 S²: rms 14.5, bias −0.6, z 1.02.
- **Final posterior** (S² 8.45, trust 2.0):
  - log M_bh 4.10 [3.33, 4.57], M/L 8.62 [7.23, 10.39], log M_rem 5.70 [5.43, 5.93], log a_rem −2.41, i 122 [108, 137],
    f_rem 0.196 [0.090, 0.380]; every truth inside;
  - P(M_bh > 1e4) 0.56; emcee agrees;
  - medians moved ≤ 0.08 σ per batch over batches 9–16.
- **Why the sd at the posterior stayed at ~4 S² (target 0.5 S²):**
  - **Flat valley.** The emulator at the models (noise averaged): log M_bh 3.5–4.0 is +1.4 above the best and 4.5–5.0
    is +5.8; below 3.5 it is ≥ +69. M/L 7.5–10.5 is within 2.9, 6.5–7.5 is +11.3, above 10.5 is +17.6.
  - **One degeneracy valley.** The 77 models within 2 S² correlate: log M_bh with log a_rem +0.84 and log M_rem +0.64;
    M/L with log M_rem −0.93.
  - **Edge of the trust region.** With trust 2.0, 64% of the posterior lies 0.5–2 spreads from the nearest model,
    where the sd is 32–62 (8.8 near the models).
  - **Trust 1.0** gives sd 13.5 and log M_bh 4.18 [3.55, 4.56], i 122 [111, 133]; the medians are the same within
    0.1 σ.
  - The real GP length scales are 0.8–2.7 posterior σ, and the bowl is flat along 2 axes, so the smooth synthetic
    tests were optimistic.
- **With and without m_eff** (`discrete_test/corner_meff_compare_al.py`; `results/grid/al_v1/corner_meff_compare.png`,
  `meff_compare.json`; log `results/discrete_test/corner_meff_compare_al.log`).
  - S² 8.45 for both (the twin floor is the realisation scatter of χ²_kin − 2 ln L_star). Same emulator settings for
    both.
  - **λ:** without m_eff every one of the 768 models picks the smallest λ (log10 λ = 0). The AIC picks 0 / 1 / 1.5 / 2
    for 366 / 43 / 135 / 224 models.
  - **Emulators:**
    - no m_eff: noise 11.6, length scales 0.63–1.24, CV rms 15.6, z 1.02;
    - AIC: noise 12.2, length scales 0.78–2.67, CV rms 14.5, z 1.02;
    - sd at the posterior: 43.5 vs 34.6 (trust 2) and 26.8 vs 13.5 (trust 1).
  - **Posterior without m_eff** (trust 2): log M_bh 3.95 [3.06, 4.54], M/L 8.73 [7.25, 10.5], log M_rem 5.70
    [5.43, 5.96], log a_rem −2.46 [−2.65, −2.29], i 125 [108, 143]; P(< 1e3) 0.14, P(> 1e4) 0.47.
    - With m_eff: 4.10 [3.33, 4.57]; P 0.08 / 0.56.
    - The medians differ by ≤ 0.3 σ, and every truth is inside both.
  - **2 m_eff** among the 263 models within 10 S²: median 549, 16–84% [540, 655]. Its correlation with each parameter
    is |r| ≤ 0.12.
- **Initial conditions: the user's change** (Jeans-sampled tail ICs; speed cap 0.99 v_esc).
  - `model_cluster_hybrid.make_cluster_hybrid_aic` has two new options; the defaults keep the old behaviour. Feature
    tag `cluster_hybrid_ic_jeans`.
    - `v_max_frac` (default 0.9): passed to both passes' builders.
    - `tail_mode` (default 'shoot'). With 'jeans', the 500 tail ICs are appended to the main ICs in pass 2 only, so
      they get the isotropic-Jeans Gaussian velocities of `cluster_initial_velocities` from their own standard
      normals. The column order (main, tail, then twins) is unchanged.
    - No existing function changed (the builders already took `v_max_frac`).
  - **Regression** (scratchpad `hm/ic_jeans_check.py`, committed `nnls.py` first on the path, 50 + 5 library, log10 λ 2).
    - The default and the explicit old options both give the 11-05 reference exactly: AIC 50698.87, χ²_kin 6039.81,
      ln L −22273.44, m_eff_kin 31.12, m_eff_star 24.97.
    - The new options run: AIC 51086.07 (meaningless at 55 orbits).
  - **The ICs, full 5000 + 500, at the truth (M_bh 2e4) and with no BH (1e2).** "Reach" is the fraction whose
    radial-orbit apocentre bound (Φ_eq(r) = E) lies beyond 10″.
    - Main ICs starting inside 1″ reach beyond 10″: 0.32 (cap 0.9) → 0.60 (cap 0.99); with no BH, 0.94 for both.
    - Tail ICs starting at 0.3–1″ reach beyond 10″:
      - shoot: 0.10, with no BH 1.00;
      - Jeans with cap 0.99: 0.59, with no BH 0.97.
      So the M_bh dependence of the radial coverage shrinks but stays.
    - Fraction at the cap, at the truth:
      - main: 12.0% (0.9) and 8.8% (0.99);
      - Jeans tails: 33% (0.9) and 26% (0.99).
      Inside the sphere of influence the isotropic Gaussian with σ_J puts much of its mass above v_esc. The capped
      orbits sit exactly at the cap and are barely bound. The tails' median apocentre bound is 140″ (Jeans, 0.99),
      against 7.7″ for shoot.
- **Is the IC velocity moment right?** (scratchpad `hm/jeans_check.py`; truth parameters; the model's equator tables
  against the mock's `truth_..._profiles.ecsv`, σ_iso² = (σ_R² + σ_φ² + σ_z² + v̄_φ²)/3.)
  - **v_esc** model / truth: 0.97 at 0.003 pc (the BH's 0.001 pc Plummer softening), 1.00 from 0.01 to 10 pc. The
    potential is right.
  - **σ_J** model / truth:
    - 1.53 (0.12″), 1.50 (0.38″), 1.40 (1.15″), 1.18 (3.85″);
    - 0.96–1.02 from 11″ to 385″.
  - **Tracer log-slope** model / truth:
    - 0.00 / 1.52 (0.12″), 0.00 / 1.45 (0.38″), 0.00 / 1.32 (1.15″), 0.02 / 0.95 (3.85″);
    - the same beyond 100″.
    - The tracer is the MGE light, whose innermost Gaussian is σ = 21.4″ (392 of 298,595 counts), so it is flat
      inside ~4″, where the mock has a stellar cusp.
    - Near a point mass the isotropic Jeans solution is σ² ≈ GM/((1+γ) r), so γ 0 instead of ~1.5 gives σ ×1.58.
      That matches the measured ratio.
  - **The Gaussian's shape.** With the mock's own σ and v_esc, a Gaussian would still put 15.5% (0.12″), 13.6% (0.38″),
    9.2% (1.15″), 4.3% (3.85″) and 1–3% (beyond 10″) above v_esc. The mock's particles: 0 of 131,082 above v_esc;
    max 0.966, 99.9th percentile 0.917; 0.23% above 0.9 v_esc.
  - **The IC draws above v_esc** (no cap, M_bh 2e4):
    - main: 8.5% (inside 1″ 47.7%, 1–10″ 16.0%, 10–100″ 0.6%, beyond 100″ 1.3%);
    - tails: 25.2% (0.3–1″ 44.6%, 1–3″ 20.5%, 3–10″ 9.9%);
    - with no BH: 1.0% and 0.2%.
- **Bug check of the IC dispersion** (the user asked whether a bug causes ~50% above v_esc inside 1″; scratchpad
  `hm/jeans_bugcheck.py`, float64). No code bug was found.
  - **The table's integral:** the JAX equator table against an independent float64 quad of the same ν and g agrees to
    1.0000–1.0003 at 0.05–100″.
  - **The draws:** inside 1″, ⟨|n|²⟩/3 = 1.004 and ⟨speed²⟩/(3σ_J²) = 1.004. v_esc at the 3-D position equals the
    equator value at the same r (0.9999).
  - **The point-mass limit.** With the flat MGE tracer, σ_J² r / GM_bh = 1.005 (0.3″) and 1.043 (1″); the analytic
    limit is 1 (0.80 at 0.05″, from the BH's 0.001 pc softening).
    - So ⟨v²⟩ = 3σ_J² = 1.27–1.45 v_esc² inside 0.3″; analytically 1.5 v_esc², with 57% of a Gaussian above v_esc.
    - The Jeans second moment itself exceeds v_esc², whatever the shape of the velocity distribution.
  - **The mock's true stellar density as the tracer** (same integral, same potential):
    - σ is 0.93–0.99 of the mock's from 0.1″ to 100″ (0.81 at 0.05″);
    - ⟨v²⟩/v_esc² is 0.42–0.53 inside 1″;
    - a Gaussian puts 6.7–13% above v_esc inside 1″ and 1.3–2.5% at 3–100″.
- **IC tracer taper** (the user: keep the Gaussian; add a taper of the tracer inside the innermost MGE Gaussian).
  - **The MGE underestimates the inner density.** M/L × MGE / true stellar density: 0.004 (0.12″), 0.024 (0.38″),
    0.11 (1.15″), 0.46 (3.85″), 0.96 (11.5″).
  - **The counts barely see the cusp.** In projection the true surface density over the MGE's, normalised at 20″, is
    1.28 (0.5″), 1.18 (1″), 1.11 (2″), 1.04 (5″). The discrete stars' share of 0–10″ in the 0–2″ ring: observed 0.043
    (104 stars, ±10%), MGE 0.040, truth 0.045. So the counts can't fix the taper; its form comes from the BH instead.
  - **New function `model_cluster.tapered_ic_tracer`:** ν_MGE (1 + (r_b/r)^γ_in), with γ_in 1.5 and
    r_b = rb_factor × G M_bh / σ_0², where σ_0 is the no-BH central isotropic Jeans σ (15.8 km/s at the truth). It is
    pure MGE without a BH.
  - **Wiring, all options with the old behaviour as default:**
    - `ic_light_density_func=None` on `build_model_cluster_pm` (also in its jit `static_argnames`) and on the two
      `_sym_rcut` builders: the IC velocities and T_circ only; the density targets keep the light;
    - `make_cluster_hybrid_aic(ic_taper=dict(gamma_in=..., rb_factor=...))`;
    - feature tag `cluster_hybrid_ic_taper`.
  - **rb_factor choice** (scratchpad `hm/taper_check.py`). σ / mock at 0.12, 0.38, 1.15, 3.85, 11.5, 38.5″:
    - 0.5 (r_b 6.6″): 0.95, 0.95, 0.91, 0.87, 0.85, 0.93; slopes 1.50, 1.48, 1.40, 1.06, 0.58 (truth 1.52, 1.45, 1.32,
      0.95, 0.54);
    - 0.75 (10″): 0.95, 0.95, 0.89, 0.81, 0.79, 0.92;
    - 1.0 (13.3″): 0.95, 0.94, 0.88, 0.77, 0.74, 0.90.
    - 0.5 adopted.
  - **Package check** (scratchpad `hm/taper_pkg_check.py`, float32).
    - Regression: the default path gives the reference exactly with the committed `nnls.py`. A first run gave AIC
      50707.97 (+9.1) because `common` put the working-tree `nnls.py` first: the known nnls shift, not a regression.
    - The new options run.
    - At the 0.99 cap, truth M_bh. Main: 8.8% → 2.7% (inside 1″: 49% → 11%). Tails: 26.4% → 3.4% (0.3–1″: 46% → 7%).
    - At M_bh 1e5 (r_b 33″): main 12.9% → 4.0%, tails 43.8% → 9.6%.
    - At M_bh 1e2: identical to the MGE.
    - Main ICs from inside 1″ reaching beyond 10″: 0.60 → 0.21 with the BH, against 0.94 without one. Bound to the
      BH, as stars there should be.
- **A fixed taper against the BH-scaled one** (the user asked why not use the observed slope, i.e. an M_bh-independent
  taper; scratchpad `hm/fixed_taper_check.py`). Fixed r_b 6.64″ (the truth's value) for every M_bh. σ at 0.12,
  1.15, 3.85, 11.5″:
  - **M_bh 1e2:** flat MGE 19.5, 16.2, 16.0, 16.2 km/s; BH-scaled taper 18.4, 16.2, 15.9, 16.2; fixed taper 7.2, 4.9,
    9.1, 13.7. A cold centre for the no-BH models.
  - **M_bh 1e5:** at the 0.99 cap, main 4.0% (BH-scaled) against 5.5% (fixed); tails 9.6% against 14.8%.
  - At 2e4 they are identical by construction.
  - The observed counts inside 10″ are consistent with flat (shares above), so an "observed-slope" taper would be the
    flat MGE again.
- **The user's decision:** keep the new IC generator (Jeans speeds with the tracer taper, Jeans-sampled tail orbits,
  cap 0.99); run the designed test with it, and check whether it gives better constraints than the old one.
- **Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_noise_budget.ipynb`** (`build_noise_budget_nb.py`; smoke
  test `test_noise_budget_nb.py`; run tag noise_v1).
  - Variants:
    - old (al_v1's ICs);
    - new (`v_max_frac` 0.99, `tail_mode` 'jeans', `ic_taper` 1.5 / 0.5);
    - new_2x (10000 + 1000 orbits);
    - new_notwin (the new libraries without the twin columns; `drop_twins` slices the second half of every column
      axis).
  - Points: the truth, and al_v1's emulator best (#672).
  - By component (GH, 0–2″, 2–5″, 5–10″, total):
    - A, the near-twin floor over 32 realisations;
    - B, the library noise over 3 IC sets;
    - C, the BH signal at fixed other parameters (M_bh 1e2, 1e3, 3e3, 1e5);
    - D, the time per library.
    - λ is chosen by the AIC at each point and variant.
  - Smoke test (CPU; 50 + 5 orbits; BH grid 1e2, 1e5; IC sets 0, 1): every cell runs, with the resume and the figure.
    The twin drop halves the columns (110 → 55). Peak RSS 1.44 GB. The numbers mean nothing at 55 orbits.
- **The al notebook → al_v2:** `IC_OPTIONS` (the new generator) goes to `make_cluster_hybrid_aic` and into the pipeline
  record. RUN_TAG al_v2. Section 7 compares with al_v1's last posterior. The al_v1 executed notebook is kept as
  `results/discrete_test/l4_hybrid_al_v1.ipynb`.
- **`emulator_local.py` guards** (found by the al_v2 smoke test: with 6 training models the spread bowl's least squares
  overflowed, the frame went NaN and no posterior point survived the trust region).
  - log a is bounded to ±40.
  - If no point is within the trust region, the 1% nearest the models are kept, with a warning.
  - On al_v1's 768 models the refitted emulator matches the old one: max prediction difference 0.002 over 20000
    points, the same noise (12.1579).
- **More guards found by the al_v2 smoke test** (55-orbit libraries: 6 training models):
  - **`emulator_local`:**
    - a floor of 0.01 on the good models' spread (al_v1's smallest over its 17 batches was 0.0156, so it never binds
      there);
    - in `acquire`, the 1% nearest candidates if none lies within the trust radius.
    - The al_v1 final emulator, old against new module: max prediction difference 0.002; the same 8 acquisitions.
  - **`emulator_hm.emcee_posterior`:** a NaN autocorrelation time (a stuck chain) is replaced by the chain length.
  - The al_v2 smoke test then passed every cell, including the resumes, the final posterior and section 8. Peak RSS
    2.34 GB.
- **Runs:** the user wants the expensive tests on Colab; on the laptop only the CPU smoke tests.

## 2026-11-23 (later) — The noise budget on the L4 (noise_v1)

Executed copy `results/discrete_test/l4_noise_budget_v1.ipynb`; results `results/grid/noise_v1/` (64 rows). 15 s per
library (27 s for 2x).
- **Check:** 'old' at the truth reproduces the split-AIC notebook. Twin σ [4.0, 2.1, 4.1, 7.9, 8.7] against
  [4.0, 2.1, 4.1, 7.9, 8.8]; no-BH ΔAIC [45.5, 32.8, 19.1, 26.2, 123.5] against [45, 33, 19, 27, 124].
- **A, near-twin σ total** (components GH, 0–2″, 2–5″, 5–10″), truth / best:
  - old: 8.7 [4.0, 2.1, 4.1, 7.9] / 9.7 [3.5, 1.5, 6.6, 7.1];
  - new: 13.8 [9.4, 3.7, 4.3, 7.9] / 7.9 [3.8, 2.4, 3.8, 5.6];
  - new_2x: 5.9 [3.2, 1.7, 3.1, 5.4] / 5.7 [2.5, 2.3, 2.6, 4.7];
  - new_notwin: 11.8 / 7.1.
  - The SE of one σ from 32 realisations is ~13%; one twin pair per point.
  - The twin steps themselves (ΔAIC): old −1.7 / −9.5; new −43.9 (GH −60.2) / +2.5; new_2x −7.4 / −3.4;
    new_notwin −18.9 / −7.2.
- **B, sd of the reference AIC over 3 IC sets** (truth / best; the SE of an sd from 3 values is ~50%):
  - old 6.6 / 7.6; new 15.9 / 18.5; new_2x 12.2 / 22.8; new_notwin 19.6 / 12.6.
  - The 3-set mean AIC, truth / best: old 45931.8 / 45938.6; new 45921.9 / 45935.5; new_2x 45907.5 / 45905.1.
- **C, BH signal at fixed other parameters** (total ΔAIC for 1e2 / 1e3 / 3e3 / 1e5 against the reference):
  - truth: old +124 / +110 / +99 / +838; new +178 / +154 / +121 / +852; new_2x +134 / +84 / +62 / +793;
    new_notwin +193 / +184 / +148 / +888;
  - best: old +112 / +87 / +69 / +871; new +164 / +141 / +98 / +899; new_2x +160 / +125 / +74 / +855;
    new_notwin +156 / +153 / +109 / +908.
  - Pair scatter for no BH: old 33.7 / 30.5, new 38.3 / 33.4. In units of the pair scatter, no BH: old 3.7 / 3.7,
    new 4.6 / 4.9. At 3e3: old 3.3 / 2.5, new 3.8 / 4.0.
  - In the new libraries every component rises for no BH (truth: GH +15, 0–2″ +11, 2–5″ +5, 5–10″ +23).
- **λ:** 2.0 everywhere except new_notwin, 1.5.
- **Follow-up notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_noise_budget2.ipynb`** (`build_noise_budget2_nb.py`;
  smoke test `test_noise_budget2_nb.py`; run tag noise_v2; the user agreed).
  - Variants: old; c99 and c90 (the new generator with the cap at 0.99 or 0.9); c99_2x and c90_2x.
  - Temperature: 4 anchors (the truth, al_v1 #672, #709, #545) × 2 twins (M_bh × 1.001, × 0.999), i.e. 8 pairs, with
    the no-BH version of each anchor (T check).
  - Library noise: al_v1's 8 best models (by its emulator) × 3 IC sets, offsets removed. λ chosen among 1.5, 2, 2.5.
  - Estimate: ~1.5–2 h on the L4.
  - **Smoke test stopped** after 17 rows (the old variant complete with IC sets 0, 1; c99 started). The laptop thrashed:
    load 156, swap 8.1 → 9.3 GB. Swap already held 8.0 of 9.2 GB at the start. Libraries took 5–12 s at first, then
    27–45 s (old, IC set 1), then 322, 1098 and 3327 s (c99). The same c99 configuration took 6 s in the noise_v1
    smoke test and 15 s on the L4, so this was the laptop, not the code.
  - The summary cell was then run without any library build on the 17 saved rows: it works with partial variants.
    Fixed a sign format and the skipping of empty variants.

## 2026-11-23 (evening) — The noise budget, part 2 on the L4 (noise_v2)

Executed copy `results/discrete_test/l4_noise_budget_v2.ipynb`; results `results/grid/noise_v2/` (185 rows). 15 s per
library (27 s for 2x). λ 1.5–2.0.
- **S² = the mean near-twin σ over 8 pairs** (± SE; range):
  - old 9.0 ± 0.4 (6.8–10.3);
  - c99 9.5 ± 1.0 (6.3–14.1);
  - c90 8.7 ± 0.5 (7.4–11.5);
  - c99_2x 6.5 ± 0.2 (5.8–7.6);
  - c90_2x 7.1 ± 0.3 (6.3–8.6).
  - 2x lowers S² by 21–28%; 1/√2 scaling predicts 6.4.
  - Components, old → c99_2x: GH 4.9 → 3.2; 0–2″ 1.9 → 2.1; 2–5″ 4.6 → 3.3; 5–10″ 7.3 → 5.3.
- **Library noise** (8 models × 3 IC sets, offsets removed; SE ~19%): old 10.5, c99 13.1, c90 15.7, c99_2x 15.1,
  c90_2x 16.6.
  - With 2x the single terms are much noisier but anti-correlated. c99_2x: χ²_kin 29.0, 2 m_eff_kin 42.1,
    −2 ln L_star 27.6, 2 m_eff_star 20.5, against AIC 15.1. Old: 5.4, 2.4, 8.5, 3.1 against 10.5.
  - Set offsets for 2x: −31 / −20 and −36 / −16; for old: −3.5 / −11.4.
- **No BH at fixed other parameters** (mean over 4 anchors): old +124 (13.8 S²), c99 +157 (16.5 S²), c90 +150
  (17.2 S²), c99_2x +143 (22.1 S²), c90_2x +132 (18.5 S²). T 0.8–3.0 throughout.
- **Fit (mean AIC of the 8 models over 3 sets):** old 45930.8, c99 45932.7, c90 45939.7, c99_2x 45909.3,
  c90_2x 45916.5.
- **Twin steps (twin − ref).**
  - c99's −43.9 and −42.4 are both at the truth anchor: its reference library is the outlier. Over the 8 pairs, the
    twins' 2 m_eff_kin is lower by 46.6 on average and their χ²_kin higher by 31.6, so the reference's fit is far more
    flexible.
  - So the 0.99-cap guess is not supported: c90 also has steps of −17 and +18, and its S² and library noise are no
    better.
  - Both 2x variants have twin steps all slightly negative (mean −5.5, −4.7, from 4 anchors with shared ICs);
    unexplained.
- **al_v2 configuration (the user: "Let's try 2x orbits this time"):**
  - 10000 + 1000 orbits, the new IC generator at the 0.99 cap, 2 models per call (al_v1 used 4 with half the orbits:
    the same GPU memory per call);
  - SEC_PER_MODEL estimate 71 s (al_v1's 39.7 s × 1.8); everything else as al_v1.
  - `build_stages`: the dict's positions only when N_MAIN ≤ 5000. Otherwise new draws with set 0's seeds, as
    noise_v2's c99_2x. Checked with a stub pipeline (no compile): IC sets 0 and 1 give (10000, 3) positions equal to
    `sample_cluster_ic_positions(n=10000, seed 20261022 + 1000k)`, (1000, 3) tails, and the IC options are passed
    through. The old slicing `d['w0_pos'][:N_MAIN]` would have given 5000 silently.
  - The full CPU smoke test was not rerun: the laptop's swap is at 9.6 of 11.3 GB, and the earlier al_v2 smoke test
    covered every other cell. Upper estimate ~16 h on the L4; resumable.

## 2026-11-24 — Correction: the λ-grid vmap was never tested

- al_v2 (2x orbits) runs at 136 s per model in stage 0. noise_v2 predicts 27 s (library) + 6 × 17.5 s (solve with
  bootstrap m_eff per λ) = 132 s. My 71 s estimate wrongly scaled the whole model by the library's 1.8×.
- The statement of 2026-11-05 ("the solve is bound by memory traffic, so a vmap over λ would only be larger, not
  faster"; also in the `make_cluster_hybrid_aic` code comment) was reasoning, not a measurement: no vmap over λ was
  timed. I repeated it on 2026-11-23 as if established.
- The only related numbers are indirect:
  - the per-λ solve grows 3.8× for 2× columns (4.6 → 17.5 s);
  - batching models (pass 1 and pass 2 vmapped) gave 20.3 s against 16.8 s per model at 2 against 4 per call;
  - 4 models per call used 17.3 GB on the L4, and 6 did not fit (21.5 GB).
- A direct timing test was proposed to the user.
- **Notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_lambda_timing.ipynb`** (`build_lambda_timing_nb.py`; smoke
  test `test_lambda_timing_nb.py`; the user: "parallel at least 4 together ... throw the two useless lambda").
  - For a 5000 + 500 and a 10000 + 1000 library (new ICs, the truth), the pipeline's solve + AIC
    (`solve_logsplit_aic_boot` + `aic_terms_boot`, 'inv', 'highest') is timed in five configurations:
    - seq6 (the current loop over 6 λ);
    - seq4 (log10 λ 0, 1, 1.5, 2);
    - b2x2 (`lax.map` with batch_size 2);
    - vmap4 and vmap6.
  - Recorded for each: the median of 2 timed calls after compiling, XLA's `memory_analysis().temp_size_in_bytes`,
    the peak GPU memory, and out-of-memory caught per configuration. Every configuration is compared with seq6, and
    seq6 with the pipeline's own `stages['solve']`. The output goes to `results/discrete_test/lambda_timing.json`.
  - The CPU smoke test was not run. Another project's six `rescore_empirical_selection.py` processes were loading
    the laptop (swap 12.5 of 13.3 GB). A toy check of `lax.map(batch_size=2)` and `vmap` against the plain `lax.map`
    on a λ-dependent solve gave identical results (max diff 0), and `memory_analysis()` works in jax 0.7.2.
- The first Colab run of the timing notebook failed in the first library build: "Triton support is only enabled for
  Ampere GPUs (compute capability 8.0) and up, but got compute capability 7.5". The session was on a T4, not an L4
  (8.9). The fused Pallas star kernel needs ≥ 8.0.
  - The setup cell now prints the GPU and its compute capability and stops at once if it is below 8.0, with the Colab
    instruction. On the CPU the guard passes (platform cpu).
- **λ timing on the L4** (executed copy `results/discrete_test/l4_lambda_timing_v1.ipynb`; NVIDIA L4, cc 8.9). Solve +
  AIC per configuration (median of 2 calls), XLA temp memory, max |ΔAIC| against seq6:
  - **11000 columns** (library 14.9 s):
    - seq6 26.7 s (4.4 s per λ), 1.9 GB;
    - seq4 17.9 s (4.5);
    - b2x2 19.3 s (4.8), 3.2 GB, Δ 0.36;
    - vmap4 18.3 s (4.6), 5.7 GB, Δ 0.4;
    - vmap6 27.2 s (4.5), 8.4 GB, Δ 0.4.
  - **22000 columns** (library 26.9 s):
    - seq6 102.6 s (17.1 per λ), 6.5 GB;
    - seq4 68.3 s (17.1);
    - b2x2 81.2 s (20.3), 11.9 GB, Δ 2.9;
    - vmap4 out of memory (asked for 23.9 GB); vmap6 out of memory (35.6 GB).
  - seq6 against the pipeline's `stages['solve']`: max |ΔAIC| 0.0039 (x1), 0.0078 (x2).
  - **Measured now:** solving λ values side by side is not faster (x1: the same 4.5 s per λ). At 2x it does not fit,
    or (pairs) is slower and shifts the AIC by up to 2.9. The claim of 2026-11-05 holds, now with numbers.
  - Per model at 2x: 6 λ 129 s (al_v2 measured 136 s); 4 λ (0, 1, 1.5, 2) 95 s; 3 λ (1, 1.5, 2) ≈ 78 s
    (27 + 3 × 17.1).
- **One factor for every λ** (the user: "write diagonal constraints out of the matrix and treat different lambda just
  like different realisations ... benchmark that the performance of NNLS can't go down much").
  - New in `nnls_star.py` (add-only; feature tag `nnls_star_lambdas_shared` in `model.py`):
    - `_logsplit_factor_shared`: K = UsᵀUs + ρ_s BsᵀBs + ρ_z I with ρ_z = trace(UsᵀUs)/N, independent of λ;
    - `_logsplit_run_shared`: the ridge in the z-update, z = max(0, ρ_z u / (ρ_z + reg_b D²)), one reg per batch row;
    - `solve_logsplit_aic_boot_lambdas` (every λ in one batch, the same stages and bootstrap key per λ as
      `solve_logsplit_aic_boot`);
    - `solve_logsplit_realisations_shared`.
  - **CPU benchmark** (`discrete_test/test_shared_lambda_solver.py`; 500 + 50 orbits, 1100 columns, the truth, new ICs;
    log `results/discrete_test/test_shared_lambda_solver.log`, reference `..._500_50.json`):
    - **Same problem:** the long runs (20 × 1000 per stage) of the two solvers agree to F_A ≤ 0.003, AIC ≤ 0.17 and
      terms ≤ 0.09 at every λ.
    - **Distance of the AIC from the converged value** at log10 λ 0 / 1 / 1.5 / 2:
      - old at the pipeline budget (6 × 100): +4.50 / +4.38 / +3.26 / +3.60;
      - new at 6 × 100: +4.44 / +4.42 / +5.41 / +5.28 (slower at large λ);
      - new at 6 × 150: +2.52 / +2.75 / +2.63 / +2.77;
      - new at 6 × 200: +1.51 / +2.13 / +2.55 / +2.70;
      - new at 6 × 300: +1.07 / +1.43 / +1.03 / +1.08.
      - F_A distances follow (old +0.54 to +1.01; new150 +0.47 to +0.49).
    - **CPU time for 4 λ:** old 4.6 s; new100 2.6–3.8 s; new150 4.5 s; new200 5.9 s; new300 9.3 s.
    - **Realisation refits** at log10 λ 2 (33): shared − old chi2 − 2 ln L mean +0.30, sd 0.96; the scatter over
      the realisations 938.77 against 938.55.
    - Note: at the pipeline's budget both solvers stop 3–5 above the converged AIC on this library.
  - **L4 benchmark notebook `SchwarMAX-OmegaCen/discrete_test/SchwarMAX_OmegaCen_lambda_shared.ipynb`**
    (`build_lambda_shared_nb.py`; smoke test `test_lambda_shared_nb.py`):
    - 1x and 2x libraries; old at the pipeline budget; new at 100, 150, 200, 300 inner iterations; reference = new
      at 20 × 500;
    - time, projected per-model time, and the distance of the AIC and F_A from the reference per λ.
- **The shared-λ solver on the L4** (executed copy `results/discrete_test/l4_lambda_shared_v1.ipynb`; NVIDIA L4).
  Time for 4 λ; per model with the library; distance to the reference (new at 20 × 500), AIC and F_A at log10 λ
  0 / 1 / 1.5 / 2:
  - **11000 columns** (library 14.8 s):
    - old 17.4 s (32 s): AIC [+0.54, +2.34, +0.99, −2.87], F_A [+0.85, +0.83, +0.86, +0.09];
    - new100 7.0 s (22): AIC [+1.9, +6.1, +5.1, +4.9], F_A [+0.66, +0.69, +0.60, +0.65];
    - new150 10.2 s (25): AIC [+0.6, +1.9, +1.9, +2.5], F_A [+0.13, +0.07, +0.04, +0.06];
    - new200 13.3 s (28): AIC [+1.1, +1.7, +1.7, +1.6], F_A ≤ +0.05;
    - new300 19.7 s (34): AIC ≤ +1.0, F_A +0.01;
    - ref 106 s.
  - **22000 columns** (library 26.7 s):
    - old 67.4 s (94 s): AIC [+2.9, +2.8, +1.5, −1.8], F_A [+1.77, +0.91, −0.47, −0.27];
    - new100 25.4 s (52): AIC [+4.4, +6.5, +4.6, +3.9], F_A [+0.95, +0.99, +0.77, +0.78];
    - new150 36.2 s (63): AIC [+3.5, +4.4, +3.4, +3.9], F_A [+0.73, +0.77, +0.74, +0.83];
    - new200 47.0 s (74): AIC [+2.3, +0.9, +2.8, +2.1], F_A [+0.35, +0.18, +0.25, +0.22];
    - new300 68.7 s (95): AIC [+0.0, +0.8, +1.0, +1.5], F_A [+0.08, +0.01, +0.07, +0.07];
    - ref 363 s.
  - **Readings:**
    - Per iteration the shared solver is ~2.7x cheaper for 4 λ (new100 against old).
    - At large λ it converges much more slowly. At 22000 columns the old solver's F_A at log10 λ 1.5 and 2 is 0.47
      and 0.27 below even the 10000-iteration reference, so the reference is not converged there. The new solver
      matches the old one's accuracy at large λ only at ~300 inner iterations, which costs the same time (68.7 against
      67.4 s).
    - The good models choose log10 λ 1.5–2 (al_v1: 132 of 135 within 5 S²), exactly where it is weakest.
    - Guess, not tested: with the ridge only in the prox, the x-update does not see that curvature. ρ_z
      (= trace(UsᵀUs)/N ≈ 1, without the ridge) may be too small at large λ.
    - At the pipeline budget the old solver's AIC differs from the reference by up to ~3: a convergence error that
      adds to the model noise.
- **Fixing the shared solver's convergence** (the user: "mathematically identical, there should be numerical techniques";
  CPU, the same 1100-column library cached in the scratchpad `lib_500_50.npz`; distances = stage-A objective F_A
  above the converged old run; log10 λ 0 / 1 / 1.5 / 2; old at 6 × 100: 1.01 / 0.95 / 0.56 / 0.54).
  - **A per-column penalty P_j = ρ_z + κ λ_max D_j²/N**, κ 0–4: no change (≤ 0.01 in F_A).
  - **The ridge scale** (`hm/ridge_scale.py`):
    - column norms 0.025–22.7 (median 2.7);
    - λ D²/N at log10 λ 2: median 0.012, 99th percentile 12.3, maximum 149; 22 columns above 1;
    - so the per-λ solver's ρ_z = 1 + mean(λ D²/N) is 1.01 / 1.06 / 1.18 / 1.58, against the shared solver's 1.0;
    - 826 of the 1100 singular values of Us are above 1e-3 of the largest.
  - **A scalar penalty c ρ_z:**
    - c 1.6 at 6 × 100: 0.73 / 0.59 / 0.58 / 0.55;
    - c 3: 1.53 / 0.94 / 0.86 / 0.85;
    - c 10: 5.43 / 3.06 / 1.57 / 1.09 (the AIC then drops 20 below the converged value: m_eff unconverged).
  - **Adopted** (`pen_ref = 1`, now the default of `solve_logsplit_aic_boot_lambdas` and of
    `solve_logsplit_realisations_shared`): P = trace(UsᵀUs + λ_max D²/N)/N, the per-λ solver's ρ_z at the largest λ,
    adapting to the library.
    - At 6 × 100: 0.71 / 0.57 / 0.56 / 0.54, AIC +2.6 / +2.7 / +2.8 / +3.4 (old +4.5 / +4.4 / +3.3 / +3.6).
    - At 6 × 150: ~0.6 (the 6 outer passes limit, as for the old solver).
  - **L4 benchmark v2** (`SchwarMAX_OmegaCen_lambda_shared.ipynb` rebuilt; v1's executed copy kept as
    `results/discrete_test/l4_lambda_shared_v1.ipynb`): old; new100 and new150 with pen_ref 1; new100_p0 (v1's);
    references ref_old and ref_new at 20 × 300. Output `results/discrete_test/lambda_shared_v2.json`. The smoke test
    passed (tiny libraries).
- **L4 benchmark v2** (executed copy `results/discrete_test/l4_lambda_shared_v2.ipynb`). F_A − ref_old and AIC − ref_old at
  log10 λ 0 / 1 / 1.5 / 2; time for 4 λ:
  - **11000 columns** (library 15.4 s):
    - old 18.6 s: F [+0.87, +0.83, +0.87, +0.03], AIC [+0.7, +2.5, +1.3, −2.8];
    - new100 (pen_ref 1) 7.6 s: F [+8.26, +1.76, +0.43, +0.04], AIC [−25.5, −12.2, −4.5, −2.8];
    - new150 11.1 s: F [+4.5, +0.88, +0.34, +0.13];
    - new100_p0 7.5 s: F [+0.69, +0.69, +0.61, +0.60];
    - ref_new − ref_old: F [+0.10, +0.03, +0.04, 0.0], AIC [−1.9, −0.9, −0.2, +0.1].
  - **22000 columns** (library 27.4 s):
    - old 71.9 s: F [+0.87, +0.74, +0.91, +0.96], AIC [+2.0, +2.5, +2.7, −1.7];
    - new100 27.5 s: F [+5.63, −0.35, +0.45, +0.96], AIC [−44.6, −17.3, −5.6, −1.6];
    - new150 39.2 s: F [+0.61, −1.65, +0.07, +0.81];
    - new100_p0 27.5 s: F [−1.00, +0.44, +1.73, +1.91];
    - ref_new − ref_old: F [−6.6, −3.26, −0.85, 0.0]. So the old solver's long run (20 × 300) is not converged at small
      λ, and the old solver at its budget is ~7.5 / 4.0 / 1.8 / 1.0 above ref_new.
  - **Readings:**
    - At full size the best single shared penalty depends on λ. The penalty at λ_max (pen_ref 1) is right for log10 λ
      1.5–2 (new100 F +0.43 / +0.04 at x1, +0.45 / +0.96 at x2, against old +0.87 / +0.03 and +0.91 / +0.96). It is
      far too large for log10 λ 0–1 (F +8.3, +5.6; AIC −25 to −45, m_eff unconverged).
    - pen_ref 0 is good at λ 0 and poor at large λ.
    - The CPU library (1100 columns: ρ_z(λ_max) 1.58) did not show it. The full libraries' mean ridge at λ_max is
      larger (not measured: the notebook did not print it).

### 2026-11-24 (late): a penalty per λ with one shared factor — the proximal solver (benchmark v3 prepared)
- **v2 against the better long run** (min of ref_old, ref_new per λ; 22000 columns; log10 λ 0 / 1 / 1.5 / 2):
  - old 71.9 s: F +7.5 / +4.0 / +1.8 / +1.0, AIC +6.0 / +4.7 / +2.6 / −1.7;
  - new100 (shared, ρ at λ_max) 27.5 s: F +12.2 / +2.9 / +1.3 / +1.0, AIC −40.6 / −15.1 / −5.7 / −1.6;
  - new150 39.2 s: F +7.2 / +1.6 / +0.9 / +0.8, AIC −27.3 / −7.8 / −1.7 / +0.4;
  - new100_p0 (shared, ρ_0) 27.5 s: F +5.6 / +3.7 / +2.6 / +1.9, AIC +7.2 / +8.2 / +4.7 / +3.8.
  - A penalty that is too large biases the AIC low (the bootstrap refits barely move: m_eff too small); one too small
    biases it high (the fit unconverged). At 22000 columns nothing converges at log10 λ 0 within 6 × 100.
- **Separate ridge split** (`_logsplit_run_ysplit`, `solve_logsplit_aic_boot_lambdas_ysplit`; the ridge on y = D x,
  ρ_y at the grid middle, × 0.3–3): no change on the 1100-column CPU library (F 1.03 / 0.96 / 0.96 / 0.96 at 6 × 100,
  the same as the ρ_0 shared solver). The non-negativity penalty ρ_z sets the convergence, not the ridge's prox.
- **One eigendecomposition, ρ per λ** (`solve_logsplit_aic_boot_lambdas_eig`): converges as the per-λ solver at 1100
  columns (F 1.02 / 0.96 / 0.58 / 0.55 against 1.01 / 0.95 / 0.56 / 0.54), but the float32 eigh x-step has a relative
  error that grows with cond(K): 3.7e-3 at cond 1.4e4 (110 columns; +2.6 in F at the same penalty as Cholesky), 2.6e-4
  at cond 923 (1100 columns), against the Cholesky inverse 7.8e-7 and 3.6e-6 (float64 reference). One refinement step
  brings it to 2.6e-5 and 2.5e-6, at one more N × N product (three per iteration). Not pursued.
- **Proximal ADMM** (`_logsplit_run_prox`, `solve_logsplit_aic_boot_lambdas_prox`, feature `nnls_star_lambdas_prox`):
  one factor K̄ = G + ρ̄ I, ρ̄ = max ρ_λ; row of λ: x ← K̄⁻¹(rhs_λ + (ρ̄ − ρ_λ) x_prev), z/dual steps with ρ_λ.
  The same per-iteration cost as the shared solver.
  - Stage A, scratch test (F above the best long run): 110 columns 2.48 / 2.35 / 2.13 / 1.76 against one factor per λ
    at ρ_λ 2.45 / 2.33 / 2.13 / 1.76 (long runs identical); 1100 columns 1.15 / 0.60 / 0.52 / 0.54 against
    1.02 / 0.96 / 0.55 / 0.55.
  - Full AIC, 1100 columns, 6 × 100, against the old long run: prox AIC +2.75 / +2.38 / +2.98 / +3.44, the pipeline's
    +4.50 / +4.38 / +3.26 / +3.60; with 2 ρ_λ: AIC −2.8 / −1.4 / +1.2 / +4.0.
  - Notebook smoke test (220 columns): prox100 F 2.0 / 1.88 / 1.84 / 0.65, old 1.94 / 1.89 / 1.86 / 0.65; the two
    long runs agree to 0.01 in F, 0.4 in the AIC. 2 ρ_λ: F ≤ 0.3 but the AIC 2.3–4.8 too low (stage B slower).
  - The small libraries cannot choose the penalty for full size: on them the largest penalty is the fastest at every
    λ (110 columns, shared at ρ_max: 1.84 / 1.79 / 1.78 / 1.76), the opposite of v2 at 11000–22000 columns.
- **Benchmark v3** (`discrete_test/SchwarMAX_OmegaCen_lambda_shared.ipynb`, output `lambda_shared_v3.json`): old,
  prox100, prox150, prox100_x2, ref_old, ref_prox (20 × 300) at 11000 and 22000 columns; reference per λ = the lower F;
  prints ρ_λ.
- **Laptop numpy caution:** astro312's numpy uses OpenBLAS 0.3.32 (OpenMP). In a process running JAX, one float64
  `U.T @ U` (3106 × 1100) returned garbage (max error 8.5e152); the same call repeated, and in a clean process, was
  correct (6.7e-15). Reference checks here use einsum and OPENBLAS_NUM_THREADS=1.

### 2026-11-25: L4 benchmark v3 — the proximal shared-factor solver fails at full size
Executed copy `results/discrete_test/l4_lambda_shared_v3.ipynb`. Distances to the better long run per λ (log10 λ
0 / 1 / 1.5 / 2):
- **ρ_λ, first measured at full size:** 11000 columns 1.06 / 1.60 / 2.91 / 7.06; 22000 columns 1.10 / 2.00 / 4.17 /
  11.03 (a 7–10× spread; the CPU libraries 1.6× at 1100 columns and 4.4× at 110).
- **11000 columns** (library 14.8 s):
  - old 17.8 s: F +0.86 / +0.84 / +0.88 / +0.03, AIC +0.7 / +3.0 / +0.7 / −2.9;
  - prox100 7.3 s: F +14.3 / +3.9 / +1.4 / +0.04, AIC −30.6 / −13.2 / −4.6 / −3.0;
  - prox150 10.6 s: F +8.2 / +1.6 / +0.6 / +0.1, AIC −24.9 / −8.2 / −2.3 / −0.4;
  - prox100_x2 7.1 s: F +28.9 / +9.7 / +2.8 / +0.4, AIC −57.3 / −37.8 / −23.5 / −4.6.
- **22000 columns** (library 26.9 s):
  - old 68.7 s: F +6.3 / +4.3 / +1.7 / +0.97, AIC +10.1 / +6.5 / +2.5 / −1.7;
  - prox100 26.0 s: F +19.8 / +5.1 / +1.8 / +0.97, AIC −47.0 / −22.1 / −8.9 / −1.6;
  - prox150 37.0 s: F +12.4 / +2.8 / +1.1 / +0.8, AIC −33.7 / −12.7 / −4.9 / +0.3;
  - prox100_x2 26.0 s: F +37.3 / +12.0 / +4.2 / +1.4, AIC −78.2 / −47.1 / −26.0 / −5.8;
  - ref_old − ref_prox: F +5.5 / +3.5 / +0.8 / 0.0, AIC +8.4 / +3.9 / −0.4 / −0.05 (ref_prox the better long run at
    every λ).
- **Readings:**
  - With (ρ̄ − ρ_λ) up to 10 ρ_λ, the proximal term damps the x-step at small λ, and the result is worse than v2's single
    shared ρ_max (11000 columns, new100: F +8.3 / +1.8 / +0.4 / +0.04). The convergence is set by the penalty inside
    the factored matrix; one factor gives one effective penalty.
  - Measured so far: one shared ρ (v1, v2), the separate ridge split (CPU), the proximal per-λ ρ (v3), and the
    eigendecomposition (exact per-λ ρ, but a float32 x-step error that needs a refinement step; 2–3 N × N products per
    iteration). The shared-factor route gives no speed-up at equal accuracy.
  - The pipeline's solver at 22000 columns is unconverged at log10 λ 0–1 (AIC +10.1 / +6.5, above S² ≈ 6.5 at 2×
    orbits); at 1.5–2 its AIC error is +2.5 / −1.7.
- **Which λ the good models use (existing results):**
  - al_v1 (1× orbits, 768 models, grid 0–3), argmin λ counts for log10 λ 0 / 1 / 1.5 / 2: within 5 S² (149 models)
    1 / 3 / 31 / 114; within 15 S² (334) 7 / 13 / 100 / 214; 2.5 and 3 never within 50 S².
  - Keeping only log10 λ 1.5 and 2 raises the best AIC of 4 of the 149 models within 5 S² (max 2.6, median 1.9) and of
    20 of the 334 within 15 S² (max 8.8).
  - noise_v2 at 2× orbits (grid 1.5 / 2 / 2.5): all 37 models chose 2.0 (c99_2x).

### 2026-11-26: λ a free parameter of the model (al_v3 prepared)
- **Decision (the user):** emulate log10 λ with the physical parameters, uniform prior on [0, 3], as in the SchwarMAX
  paper's N-body example (`SchwarMAX-Nbody/build_example_aic_expdisc_nb.py`: log10_lambda the 12th parameter, uniform
  [−1, 4], sampled by emcee; its chain `emcee_aic_exp_field_den3_dp5_nsub2_noh3h4.h5`, second half: log10 λ 1.35,
  68% 0.29–1.84, 95% −0.69–2.16).
- **Why** (existing results): al_v1's 149 models within 5 S², AIC above their minimum over λ in S² at log10 λ
  0 / 1 / 1.5 / 2 / 2.5 / 3: median 2.6 / 1.4 / 0.4 / 0.0 / 2.1 / 10.9 (16–84%: 1.6–3.8 / 0.6–2.1 / 0.0–0.8 /
  0.0–0.1 / 1.6–2.9 / 10.0–12.4), so several λ carry weight and the minimum over a 0.5-dex grid discards that
  uncertainty. One solve per model: ~44 s (26.9 s library + 17.2 s solve, benchmark v3) against 136 s for 6 λ.
- **Code (add-only):** `model_cluster_hybrid.make_cluster_hybrid_aic(lambda_build=None)`: a fixed log10 λ for passes
  1–2 (v0_pm, the GH-only start weights), the solve at theta['log10_lambda']; feature `cluster_hybrid_lambda_build`.
  CPU check (50 + 5 orbits, truth): lambda_build 2 with θ λ 1.5 gives AIC 51797.152, the grid path lambdas=(1.5,)
  with θ λ 2 gives 51797.172 (libraries within 1e-4); lambda_build 2 at θ λ 2 gives 51789.387 against the default's
  51789.391; the libraries built at θ λ 1.5 and 2 are identical (difference 0).
- **Notebook** (`build_hybrid_al_nb.py`, RUN_TAG al_v3; al_v2's builder in the scratchpad): PARAMS = the 5 physical +
  log10_lambda (linear, [0, 3]); 6-D Sobol box; one λ per model (AIC_best = the model's AIC); the temperature twins and
  the no-BH versions solved at the anchor's own λ; N_NEW 1024; SEC_PER_MODEL 44; the GPU guard; a 3 × 3 convergence
  figure. CPU smoke test (`results/discrete_test/test_hybrid_al_nb_v3.log`): every cell ran, resumes and reads back;
  peak RSS 2.0 GB. The single-model rebuild differs from the batched run (+74.5 at 55 orbits), as before this change
  (al_v2 smoke +44.7 to +383; al_v1 on the L4 +2.6 / +12.6 on average).

### 2026-11-27: al_v3 results (λ free, 2× orbits) and the posterior with and without m_eff
Executed copy `results/discrete_test/l4_hybrid_al_v3.ipynb`; grid `results/grid/al_v3/`.
- **Run:** 1280 models (256 Sobol, 896 acquired, 128 more Sobol), 18.1 GPU h (50.7 s per model at stage 0), emulator
  0.16 h. The stopping rule never fired: sd at the posterior 13.7 (1.75 S²) against ≤ 0.5 S²; it fell from ~4.6 S²
  (256 models) to ~2.4 S² (800) to 1.75 S² (1280). The medians stayed stable after ~800 models (log M_bh 4.19–4.27,
  M/L 8.5–8.8, log10 λ 1.62–1.69 over batches 16–32). CV within 10 S²: rms 11.9, z 1.01.
- **Posterior** (S² 7.83, trust 2): log M_bh 4.26 [3.55, 4.62] (truth 4.30), M/L 8.68 [7.29, 10.32] (9.32),
  log M_rem 5.71 [5.43, 5.93] (5.61), log a_rem −2.44 [−2.60, −2.29] (−2.48), i 125 [112.5, 136.8] (132),
  f_rem 0.200 [0.089, 0.387] (0.147), log10 λ 1.68 [0.86, 2.35]; every truth inside; emcee agrees; P(M_bh < 1e3)
  0.05, P(> 1e4) 0.67. λ is uncorrelated with the physical parameters (corner).
- **Against al_v1** (1× orbits, minimum over 6 λ, 768 models, 8.5 GPU h): 16–84% widths log M_bh 1.24 → 1.07, i 28.4
  → 24.3, M/L 3.16 → 3.04, log M_rem 0.50 → 0.50, log a_rem 0.32 → 0.32; P(M_bh > 1e4) 0.56 → 0.67.
- **Temperature and noise:** S² 7.83 (stage-0 anchors, 6.3–10.0) → 5.85 (final anchors, 4.9–7.8); al_v1 8.45 → 9.18.
  Library noise 10.7 → 7.0 per model (al_v1 13.7 → 11.3); the emulator's fitted noise 10.0. At S² 5.85 (emulator
  refitted): log M_bh 4.33 [4.01, 4.65]. T on the no-BH pairs 1.24–2.77 (al_v1 1.0–3.3).
- **The final best models are partly lucky evaluations:** new ICs raise them by +20.7 and +37.3 on average (rank
  correlation with the run 0.12, 0.52; al_v1 +21.5, +5.0); the near-twin AIC on the data at the final anchors −20.4,
  +45.4, +29.1, −2.0 (stage-0 anchors −9.6 to +7.0). Rebuilt − run: +3.3, +11.0, +3.1, −4.0.
- **With / without m_eff** (`corner_meff_compare_al.py`, generalised to a free λ; `al_v3/corner_meff_compare.png`,
  `meff_compare.json`; the same S² 7.83; each score its own emulator, trust 2):
  - with: log M_bh 4.24 [3.55, 4.59], M/L 8.97 [7.37, 10.4], log M_rem 5.69 [5.41, 5.91], i 124 [113, 137],
    f_rem 0.181 [0.085, 0.361], log10 λ 1.68 [0.86, 2.39]; P(M_bh < 1e3) 0.05, P(> 1e4) 0.68 (emulator on 614 models,
    CV rms 11.9, z 1.01, sd at the posterior 13.7);
  - without (χ² − 2 ln L at the model's own λ): log M_bh 4.08 [2.75, 4.55], M/L 8.23 [7.03, 10.2], log M_rem 5.75
    [5.50, 5.97], i 126 [110, 141], f_rem 0.232 [0.110, 0.420], log10 λ 0.33 [0.09, 0.91]; P(M_bh < 1e3) 0.21,
    P(> 1e4) 0.54 (emulator on 94 models, CV rms 26.3, z 1.32, sd at the posterior 23.5: the design followed the
    with-m_eff posterior, so few models lie near the no-m_eff minimum at small λ, where the solver is also
    unconverged at 2× orbits);
  - 2 m_eff among the 442 models within 10 S²: median 601 [486, 714], correlation with log10 λ −0.97, with the
    physical parameters |r| ≤ 0.25: the m_eff term mostly sets λ.
