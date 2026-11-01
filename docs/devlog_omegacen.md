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
