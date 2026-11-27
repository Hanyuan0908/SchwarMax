# SchwarMAX-OmegaCen

Workstream: Schwarzschild models of the globular cluster omega Centauri with SchwarMAX, using HST proper
motions (oMEGACat), MUSE line-of-sight velocities and star counts, with a central black hole.

The plan, the decided likelihood and solver, the mock truth and the list of package additions are in
[`PLAN.md`](PLAN.md). The dev log is [`../docs/devlog_omegacen.md`](../docs/devlog_omegacen.md).

## Rules

From [`../docs/DEVELOPMENT.md`](../docs/DEVELOPMENT.md):
- the shared package at the repository root is add-only: existing functions keep their signatures,
  defaults and results; new behaviour goes into new functions or modules (registered in
  `model.SCHWARMAX_FEATURES`);
- this folder holds the workstream's scripts, notebooks, mock builders and tests;
- run `cd ../SchwarMAX-Nbody && python test_regression_projected.py` before any commit that touches the package;
- stage explicit paths only; never `git add -A`, `checkout`, `stash`, `reset` or `clean` (another agent
  works in this folder).

## Layout

| path | content |
|---|---|
| `PLAN.md` | design decisions and next steps |
| `data/` | inputs, git-ignored (see below) |
| `data/mocks_df/` | two equilibrium DF mocks of omega Cen and their truth |
| `cluster_integrator.py`, `integrator_test/` | orbit-integrator tests at cluster scale (float64 and float32) |
| `library_test/` | float32 orbit library vs an exact library, in units of the data errors (`make_ics.py` -> `lib_float32.py` -> `lib_reference.py` -> `compare.py`, `plot_library_test.py`) |
| `data/library_test/` | its initial conditions and library observables (git-ignored) |
| `flat_mock/` | Schwarzschild models of the flattened mock with `model_cluster.build_model_cluster_pm`: MGE of the counts, dict_data, runs, scans (see its README) |
| `data/mocks_flat/` | the flattened, rotating mock with a BH (built in `ocen_dynamics/mocks_flat/`), its truth, rotated maps, MGE and dict_data files |
| `discrete_test/` | the individual-star term: per-star kernels, symmetry copies, the ADMM log-split solver, m_eff of the stars and the AIC over IC seeds and BH masses (see its README for the results) |

## Mock data (`data/mocks_df/`, 64 MB, git-ignored)

Built outside this repository in `python_script/ocen_dynamics/mocks/` (`make_mocks.py`,
`model_distributions.py`, `tail_counts.py`; they need the ocen_dm repository and its DF code), then copied here.

| file | content |
|---|---|
| `mock_{base,ibh20000}_kinematics.fits` | 131,082 real oMEGACat stars (positions, sample flags, errors) with model velocities: true, and with each star's errors; `in_pm_map`, `in_los`, `in_clean30` flags |
| `mock_{base,ibh20000}_counts.fits` | 139,498 positions from the model density inside the HST F625W < 19 footprint |
| `inner_realisations.npz`, `tail_realisations_3_10.npz` | 1000 realisations of the observed \|mu\| of the clean stars inside 3" and at 3–10" |
| `gh_bins_*.ecsv`, `gh_zoom_*.ecsv` | noise-free Gauss–Hermite moments of both models in the 238 PM Voronoi bins and in 30 central bins |
| `truth/truth_*.json`, `truth/truth_*_profiles.ecsv` | parameters and intrinsic profiles (densities, enclosed masses, potential, escape speed, sigma_r, sigma_t, beta) |

`base` = no black hole (the ocen_dm base fit); `ibh20000` = 2e4 Msun black hole (interpolated between two
fits, not a fit). Both are spherical, non-rotating, have no dark-matter halo, and put the distance at
5.356 / 5.360 kpc. Coordinates: x east, y north in arcsec; proper motions in mas/yr; velocities in km/s.
