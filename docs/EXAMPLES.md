# The examples

The notebooks teach the pipeline on a galaxy whose true structure is known. They are not a script that regenerates
the paper's figures. This page records what is in `examples/data/` and how the example chain was made.

## Data

| file in `examples/data/` | contents |
|---|---|
| `mock_Nbody_galaxy_beta65_gamma45_D50.pkl` | mock observation in 609 Voronoi bins: surface density and h₁–h₄ with errors. Viewing angles (code names) α = 25°, β = 65°, γ = 45°; distance 50 Mpc |
| `mock_Nbody_galaxy_beta65_gamma45_D50_GH.pkl` | the same bins with V and σ in the model's Gauss–Hermite basis; used only to plot the V and σ maps |
| `example_chain.h5` | a finished `emcee` chain, the input of `02_analyse_run.ipynb` |
| `Bar_model_TG21/model/t_t0_7` | the N-body snapshot the mock was made from (Tepper-García et al. 2021; 126 MB, Git LFS) |
| `Bar_model_TG21/model/t_t0_7.ini` | its AGAMA potential |

## The example chain

The settings of `example_chain.h5`, next to those quoted in the paper:

| | `example_chain.h5` | paper |
|---|---|---|
| walkers × steps | 32 × 700 | 32 × 1000 |
| noise realisations for m_eff | 9 | 30 |
| S² | about 17 (recomputed from the chain; it was not stored with it) | σ_ΔAIC between the two best minimiser models |
| orbits × perturbed copies | 7500 × 4 | 7500 × 4 |
| integrator | Dormand–Prince, rtol 2×10⁻⁵ | the same |
| surface-density error, in the fit / in the likelihood | 1% / 3% | the same |
| 3-D constraint | m ≤ 6; 2% of the ring mass for m = 0, 4% for the harmonics | the same |
| moves | 80% differential evolution, 20% snooker | – |

The chain's autocorrelation times are 33–74 steps, so it is about ten of the longest ones long. That is enough to show
every step of the analysis. For a measurement, run longer.

`01_run_model.ipynb` runs with the same settings, except that it measures S² itself, as the mean σ_ΔAIC over the pairs
of its five best minimiser models. Its constants (`EMCEE_STEPS`, `N_BOOT_MEFF`, `N_TOP`) are at the top of their cells.

The full notebook takes most of a day on an A100, nearly all of it in the MCMC: 32 × 700 evaluations at about 2 s each
are 12 hours, and the minimiser adds about half an hour.

## Ground truth

The "truth" values in the notebooks come from two places. The halo, the viewing angles, the pattern speed and M/L are
those of the N-body galaxy and its mock observation. The disc and bar shapes come from fitting this model's family of
densities directly to the N-body particles. An exponential disc and a T3 bar do not describe the N-body galaxy exactly,
so small offsets in the shape parameters are expected.
