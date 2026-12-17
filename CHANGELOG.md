# Changelog

## 1.0.0

The version that accompanies the accepted paper. The code as it was at submission is available under the tag
`v0.9-submitted`.

### Changed: what you need to edit in older scripts

- **SchwarMAX is now an installable package.** Install it with `pip install -e .` and replace `from model import …`
  by `from schwarmax.model import …`, and likewise for the other modules.
- **`build_model_acc`, `get_model_with_orbit_acc` and `model_deltaChi2_jackknife_acc` take a new argument.**
  `density_func_axi`, the azimuthally averaged density, comes after `potential_func_axi`. For an axisymmetric model,
  pass the density itself again.
- **The example notebooks were replaced**, and data files moved from `example/` to `examples/data/`.

### Fixed

- The average over an orbit's perturbed copies divided by n + 0.1 instead of n. The orbit library was too small by
  2.4% with four copies and by 9% with one. The weights compensated, so maps and χ² were unaffected, but masses
  derived from the orbit weights were too high by 2.5% and 10%.

### Added

- **The model of the paper**, `build_model_acc_meff_fourier`:
  - a likelihood based on an information criterion, with the effective number of orbit parameters measured by refitting
    noise realisations;
  - the 3-D density constraint as Fourier moments in (R, |z|) rings (`fourier3d.py`);
  - a Dormand–Prince 5(4) integrator with dense output (`integrator='dopri5'`).
- **Particles from a fit**: `orbit_traj.py` returns the fitted orbits and draws particles from them.
- **`CylindricalSpline.get_phi_m_even`**, an accurate potential solver for barred densities.
- A test suite, and a new guide in `docs/`.
