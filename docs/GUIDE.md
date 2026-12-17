# SchwarMAX guide

How to model your own galaxy, and the conventions you need to get right. Read it next to
[`examples/01_run_model.ipynb`](../examples/01_run_model.ipynb), which is a complete working case.

1. [The pieces of a fit](#1-the-pieces-of-a-fit)
2. [Conventions](#2-conventions)
3. [Your data](#3-your-data)
4. [Defining the model](#4-defining-the-model)
5. [The forward model](#5-the-forward-model)
6. [The likelihood](#6-the-likelihood)
7. [Sampling](#7-sampling)
8. [The potential of an arbitrary density](#8-the-potential-of-an-arbitrary-density)
9. [Drawing particles from a fit](#9-drawing-particles-from-a-fit)
10. [Troubleshooting](#10-troubleshooting)
11. [Other entry points](#11-other-entry-points)

---

## 1. The pieces of a fit

```
parameters θ ──► density, potential, acceleration     you write this            §4
                        │
data file ──────► build_model_acc_meff_fourier        orbits, projection,       §5
                        │                              orbit weights, m_eff
                        ▼
                 chi2 + 2 m_eff  ──► ln L              a few lines               §6
                        │
                        ▼
                 minimiser, then MCMC                                           §7
```

Everything is a pure function, so the likelihood can be compiled with `jax.jit` and batched with `jax.vmap`.

## 2. Conventions

**Units.** kpc, M☉ and Gyr inside the package, so velocities are in kpc/Gyr. Multiply by
`schwarmax.constants.KPCGYR_TO_KMS` (0.978) for km/s. The data (`V`, `σ`, `v0`, `s`) and the trajectories returned
by `orbit_traj` are in km/s. The pattern speed is in kpc/Gyr per kpc: multiply it by the same factor for km/s/kpc.

**Geometry.** The galaxy's plane is z = 0 and the bar lies along x. `utils.makeRotationMatrix(alpha, beta, gamma)`
takes **degrees** and returns the matrix that turns galaxy coordinates into sky coordinates (X, Y, line of sight):

| code name | meaning | name in the paper |
|---|---|---|
| `alpha` | position angle on the sky | γ |
| `beta` | inclination (0° is face-on) | β |
| `gamma` | angle of the bar in the disc plane | α |

> **`alpha` and `gamma` are swapped between the code and the paper.** The notebooks use the code's names.

The example samples the angles in radians and converts them to degrees inside `run_model`.

**Sense of rotation.** The orbit library rotates anticlockwise (L_z > 0), together with the bar. If your galaxy
turns the other way, mirror the data by changing the sign of `v0`, `V_data`, `h1_data` and `h3_data`, as the data
cell of the first notebook does. Getting this wrong does not raise an error. The usual signs are a large χ² in h₁ and
a negative `m_eff_kin`.

**Gauss–Hermite moments.** `v0` and `s` are the centre and width of the reference Gaussian of each bin, and the model
is fitted to h₁–h₄ about that Gaussian. `V` and `σ` are only reported. To convert model moments back, use
`ghmoments.h_to_V_sigma_GH`.

**Mass-to-light ratio.** `mass_to_light_ratio` converts the model's mass into the light that is compared with the
data. It must also set the stellar mass in your potential; a model in which it only rescales the data gives a biased
M/L. In the example the stellar mass follows from M/L and the light observed in the field (`stellar_masses`).

## 3. Your data

`utils.load_data_bootstrap(folder, filename, n_samples=7500)` reads a pickled dictionary and returns the `dict_data`
that every model function takes. `folder` must end in `/`. With N_b bins on an n_X × n_Y pixel grid, the file needs:

| key | shape | contents |
|---|---|---|
| `nX_nY` | 2 | number of pixels along X and Y |
| `X_minmax`, `Y_minmax` | 2 | edges of the field [kpc], centred on the galaxy |
| `X_regular_grid`, `Y_regular_grid` | n_X n_Y | pixel centres [kpc] |
| `bin_mapping` | n_X n_Y + 1 | Voronoi bin of each pixel; pixel (i, j) is entry i + n_X j; the last entry is −1 |
| `total_bins` | – | N_b |
| `num_per_bin` | N_b | pixels in each bin |
| `surface_density` | N_b | surface brightness [L☉ pc⁻²] |
| `v0`, `s` | N_b | reference Gaussian of each bin [km/s] |
| `h1` … `h4`, `h1_err` … `h4_err` | N_b | Gauss–Hermite moments about (`v0`, `s`), and their errors |
| `V_mean`, `V_sigma`, `V_mean_err`, `V_sigma_err` | N_b | velocity and dispersion [km/s], for plots |
| `orientation` | 3 | angles of a mock in degrees; any three numbers for real data |

If your kinematics are (V, σ, h₃, h₄) from pPXF, set `v0 = V`, `s = σ` and `h1 = h2 = 0`, with `h1_err = V_err/(√2 σ)`
and `h2_err = σ_err/(√2 σ)`.

The loader also sets things you may want to change afterwards in `dict_data`:

- the surface-density error used in the orbit-weight fit, 1%;
- the standard-normal draws used for the noise realisations (100 rows; row 0 is zero);
- `w0`, the starting positions of the `n_samples` orbits: an exponential disc with scale length 3 kpc (R < 12 kpc) and
  scale height 1.2 kpc (|z| < 5 kpc). **Replace `dict_data['w0']` if your galaxy has a very different size.** The orbits
  must cover the region you fit.

## 4. Defining the model

The forward model takes five functions. Write them so that they close over the parameters of the current sample,
**inside** the jitted likelihood, as `make_model_funcs` does in the first notebook.

| function | returns |
|---|---|
| `density(x, y, z, params_baryon)` | stellar mass density [M☉ kpc⁻³] |
| `potential(x, y, z, params_baryon, params_halo)` | total potential, bar included |
| `acceleration(x, y, z, params_baryon, params_halo)` | the three components of the total acceleration |
| `potential_axi(x, y, z, params_baryon, params_halo)` | azimuthal average (m = 0) of the potential |
| `density_axi(x, y, z, params_baryon)` | azimuthal average of the density |

The last two are used only for the starting velocities, which come from the axisymmetric Jeans equations.

- **Analytic components.** `potentials.NFW_potential`, the Dehnen & Aly (2023) bars and bulges `T0`–`T4` and `V0`–`V4`
  in `dehnen_bar`, and `potentials.MiyamotoNagai_*`. The example uses a T3 bar and a V4 bulge.
- **Anything else.** Give the density to a cylindrical spline (§8) and use `evaluate_phi`, `get_acc` and
  `evaluate_phi_axisymmetric`.
- **Multi-Gaussian expansions.** `mge_model.make_mge_funcs` and `get_phi_m_exact`; `deprojection` turns a projected MGE
  with a bar into intrinsic axis ratios. `likelihood.make_mge_logL` is a worked example.

Potentials add, so you can mix these freely. Three things matter for speed and memory:

- `acceleration` is called several hundred million times per model. Use a spline's own gradient (`get_acc`) and automatic
  differentiation only for analytic components.
- Average only the components that need it. A disc and a spherical halo are already axisymmetric, so `potential_axi`
  needs to average the bar alone.
- Do not compute that average with a loop over angles inside `density_axi` or `potential_axi`: the Jeans step
  differentiates through them. Tabulate the bar's average once and interpolate, as the example does.

`params_baryon` must contain `mass_to_light_ratio`, `Omega_bar` [kpc/Gyr per kpc], `alpha`, `beta` and `gamma` [degrees].
Everything else can live in the closures.

## 5. The forward model

```python
from schwarmax.model import build_model_acc_meff_fourier

out = build_model_acc_meff_fourier(density, potential, acceleration, potential_axi, density_axi,
                                   params_halo, params_baryon, dict_data, num_Vbin, **options)
```

**The options worth knowing** (the values in the last column are those of the example):

| option | meaning | example |
|---|---|---|
| `integrator`, `n_sub_dense` | `'dopri5'` is the Dormand–Prince integrator, with this many samples per step. The default, `'bs23'`, is the older third-order one | `'dopri5'`, 2 |
| `n_realizations` | perturbed copies averaged into each orbit | 4 |
| `n_boot_meff` | noise realisations used for m_eff | 9 |
| `regularization` | λ, the strength of the regularisation; may be sampled | free |
| `sigma_frac_m0`, `sigma_frac_3d` | tolerance on a ring's mass and on its harmonics, as fractions of the ring's mass (`sigma_scheme='a0'`) | 0.02, 0.04 |
| `mmax` | highest azimuthal harmonic of the 3-D density | 6 |
| `R_lo_f`, `R_hi_f`, `nR_f`, `pow_R` | radial range [kpc], number of rings, and their spacing (uniform in R^`pow_R`) | 0.2, 10, 15, 0.5 |
| `z_lo_f`, `z_hi_f`, `nZ_f`, `pow_z` | the same in \|z\| | 0.05, 5, 6, 0.5 |
| `close_inner` | start the first ring and layer at zero instead of `R_lo_f`, `z_lo_f`; leave it on | `True` |
| `Rzphi_n_tot` | `nR_f * nZ_f * (1 + mmax)`, the number of 3-D constraints | 630 |
| `err_den_meff` | 0 treats the surface density as an exact constraint in m_eff | 0 |
| `v_sys` | systemic velocity [km/s] | 0 |
| `anisotropy_b` | σ_R²/σ_z² of the starting velocities | 1 |

**What comes back.** Row 0 of every map is the model of your data.

| key | contents |
|---|---|
| `surface_density`, `h1` … `h4` | model maps, in the units of the data |
| `V`, `sigma` | model velocity and dispersion [km/s] |
| `weights` | orbit weights |
| `m_eff_kin` | effective number of free orbit parameters, from h₁–h₄ |
| `chi2_boot_kin` | χ² of each noise realisation, for the temperature (§6) |
| `density_3d`, `density_3d_model` | target and model 3-D moments, in units of the mean mass per orbit |

## 6. The likelihood

Orbit weights can follow the noise in the data, and some potentials let them do so more than others, so χ² alone does
not rank models fairly. SchwarMAX uses the information criterion of Lipka & Thomas (2021) and Thomas & Lipka (2022):

$$\ln L = -\frac{\chi^2_{\rm kin} + 2\,m_{\rm eff} + \chi^2_{\Sigma}}{2\,S^2}$$

- **χ²_kin** compares h₁–h₄ with the data.
- **m_eff** is measured, not assumed. The best-fit maps are perturbed with noise, the weights are refitted, and m_eff
  is how much of the added noise the refit picks up.
- **χ²_Σ** compares the surface density. The example fits it to 1% but scores it at 3%.
- **S²** sets how large a difference in ln L is significant. Two models fitted to the same noise share most of it, so
  the relevant scale is the scatter of the *difference* between their criteria, σ_ΔAIC. The notebook measures it from
  the best models of the minimiser, each refitted to the same 24 noise realisations.

Measure S² for your own data. It depends on the number of bins and on the errors, and the width of the posterior
scales with it. Until you have measured it, √(2 N_kin) is a safe, broad choice.

## 7. Sampling

1. **Check the likelihood** at a reasonable starting point: finite, with χ² per bin of order one.
2. **Run the minimiser**, then measure S².
3. **Run the MCMC.** The notebook uses `emcee` with differential-evolution moves and evaluates walkers in batches on
   the GPU. The chain is written to disk at every step and can be resumed.

- `EMCEE_CHUNK` is the number of models evaluated together. Lower it if the GPU runs out of memory. It should divide
  a quarter of the number of walkers.
- Functions and sizes passed to the model (the five functions, `num_Vbin`, `n_realizations`, `mmax`, …) are static: changing
  them recompiles the model, which takes a few minutes. Changing parameter values does not.
- Do not switch on `jax_enable_x64` on a GPU. Single precision is accurate enough, and double precision is many times
  slower and needs more memory.
- Check the autocorrelation time before using a chain. A common rule is at least 50 autocorrelation times.

## 8. The potential of an arbitrary density

For a density that is symmetric under a half-turn about z, such as a bar, a disc or both, use `get_phi_m_even`:

```python
from schwarmax.CylindricalSpline import get_phi_m_even, evaluate_phi, evaluate_phi_axisymmetric, get_acc

#                       density, its parameters, NR, NZ, Rmin, Rmax, Zmin, Zmax, Mmax, Nphi, N_int
spline = get_phi_m_even(rho,     params,         50, 30, 1e-3, 50.,  0.02, 20.,  6,    32,   10000)

phi        = evaluate_phi(x, y, z, spline)
ax, ay, az = get_acc(x, y, z, spline)
```

`rho(x, y, z, params)` returns the density. The build takes a fraction of a second, so it can be repeated for every
sample. Its parameters may be traced and batched; the grid arguments are static.

- `Mmax = 0` is enough for an axisymmetric density. A bar needs 6 to 12, the most the kernel supports: for a narrow T3
  bar, stopping at 8 leaves errors of up to 4% in the force near the ends of the bar, and 12 brings them to about 1%.
  `Nphi` must be larger than 2 `Mmax`.
- Keep the first z node, `Zmin`, at 0.01 kpc or more. Closer nodes amplify single-precision noise in the vertical force.
- Outside the grid the spline returns **zero**. `Rmax` and `Zmax` must enclose every orbit.

Accuracy of the force with the settings above and `Mmax = 8`, measured against AGAMA for a thin disc with a peanut-shaped bar
and a bulge, over points distributed like the stellar mass:

| | median | 99th percentile |
|---|---|---|
| `get_phi_m_even` | 0.14% | 0.5% |
| `get_phi_m` | 1.0% | 14% |

`get_phi_m` is the general version, for densities with odd harmonics. It needs `N_int = 40000` or more for thin
components. The example uses it for its fairly thick exponential disc, where the rotation curve of the disc is accurate
to 4%; for a thinner disc, switch to `get_phi_m_even`.

## 9. Drawing particles from a fit

`orbit_traj.get_model_with_orbit_acc_fourier_dopri5` takes the same arguments as the forward model and also returns the
orbits (`y_traj`, `t_traj`) and their weights. `sample_orbit_particles` then draws equal-mass particles from them:

```python
from schwarmax.orbit_traj import get_model_with_orbit_acc_fourier_dopri5, sample_orbit_particles

fit   = get_model_with_orbit_acc_fourier_dopri5(*functions, params_halo, params_baryon, dict_data, num_Vbin, **options)
stars = sample_orbit_particles(fit['y_traj'], fit['t_traj'], fit['weights'], 1_000_000, mass_per_orbit=fit['mass_per_orbit'])
stars['xv'], stars['mass']         # (N, 6) in kpc and km/s; (N,) in solar masses
```

Positions are in the frame of the bar. Velocities are inertial, expressed along the bar's axes, so do not add the
bar's rotation. The second notebook uses these particles for the orbital circularity.

The weights are constrained only where the 3-D rings and the field cover the galaxy. If you need particles at larger
radii, extend the rings and the starting positions for this step.

## 10. Troubleshooting

| symptom | likely cause |
|---|---|
| χ² in h₁ is very large, or `m_eff_kin` is negative | the data and the library rotate in opposite senses (§2), or `v_sys` is missing |
| M/L is biased although the maps fit | M/L does not scale the stellar mass in the potential (§2) |
| ln L is NaN or −∞ for some samples | parameters outside the range where the potential is defined, or orbits leaving a spline's grid (§8) |
| poor fit at large radii only | the starting positions do not reach there (§3) |
| every sample is slow, as if compiling | the five functions are being rebuilt outside the jitted likelihood (§4) |
| `Unexpected PJRT_ExecuteOptions size` on Colab | jax and its CUDA plugin have different versions; run the notebook's first cell in a fresh session |
| an obscure error when reading `t_t0_7` | the snapshot is a Git LFS pointer; run `git lfs pull` |

## 11. Other entry points

These older builders are kept so that existing scripts can be ported, but new work should use
`build_model_acc_meff_fourier`.

| function | difference |
|---|---|
| `build_model_acc_fourier` | the same model without m_eff |
| `build_model_acc`, `build_model_acc_meff`, `get_model_with_orbit_acc`, `model_deltaChi2_jackknife_acc` | 3-D density in regular (R, z, φ) cells instead of Fourier moments |
| `build_model`, `get_model_with_orbit`, `model_deltaChi2_jackknife`, `likelihood.model_likelihood` | the first version: analytic disc and bar only, clockwise orbits, bootstrap likelihood |
