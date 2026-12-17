# SchwarMAX

**A GPU-friendly Schwarzschild orbit-superposition modelling framework for barred galaxies, written in [JAX](https://github.com/jax-ml/jax).**

SchwarMAX recovers the mass distribution, orbital structure and bar pattern speed of a galaxy from
integral-field stellar kinematics: the surface density and the Gauss–Hermite moments h₁–h₄ in Voronoi bins.
A full model — orbit library, orbit-weight fit and likelihood — takes about 2 s on an NVIDIA A100, which makes it
practical to sample a 12-dimensional posterior with MCMC.

The method is described in

> **SchwarMAX: a GPU-friendly Schwarzschild orbit-superposition modelling framework**
> H.-Y. Zhāng, D. Chemaly, E. Vasiliev, V. Belokurov, N. W. Evans, J. Shen, accepted by MNRAS.

## How it works

For one set of galaxy parameters, SchwarMAX

1. **builds the potential** from any mix of analytic components and densities whose potential is solved numerically
   with a cylindrical spline;
2. **integrates an orbit library** in the frame rotating with the bar (Dormand–Prince 5(4) with dense output), from
   initial conditions drawn with the axisymmetric Jeans equations;
3. **projects the orbits** onto the sky and accumulates each orbit's light, Gauss–Hermite moments and 3-D density
   (Fourier moments in (R, |z|) rings);
4. **solves for non-negative orbit weights** that reproduce the data and the model's own 3-D density;
5. **scores the model** with an Akaike information criterion that charges for the flexibility of the orbit weights
   (Lipka & Thomas 2021; Thomas & Lipka 2022).

## Installation

```bash
git clone https://github.com/Hanyuan0908/SchwarMax.git
cd SchwarMax
pip install -e ".[examples]"          # CPU
pip install -e ".[examples,cuda]"     # NVIDIA GPU
```

SchwarMAX needs Python ≥ 3.11 and is tested with `jax==0.7.2`. A GPU is strongly recommended for sampling; a CPU is
enough for single models and for analysing a finished chain.

The N-body snapshot behind the example (126 MB) is stored with [Git LFS](https://git-lfs.com) and is needed only for
the comparisons in the second notebook: `git lfs install && git lfs pull`.

## Getting started

| notebook | what it does |
|---|---|
| [`examples/01_run_model.ipynb`](examples/01_run_model.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hanyuan0908/SchwarMax/blob/main/examples/01_run_model.ipynb) | Defines a barred-galaxy model, evaluates its likelihood on a mock observation, and samples the posterior. Start here. |
| [`examples/02_analyse_run.ipynb`](examples/02_analyse_run.ipynb) | Analyses a finished chain: corner plot, data against model, rotation curve, halo mass, bar strength and orbital circularity. Runs on the example chain in `examples/data/`. |

To model your own galaxy you change two things in the first notebook: the data file and the function that returns the
density and potential. Both are explained in the [guide](docs/GUIDE.md).

## Documentation

- [`docs/GUIDE.md`](docs/GUIDE.md) — data format, defining a model, the likelihood, sampling, conventions and pitfalls.
- [`docs/EXAMPLES.md`](docs/EXAMPLES.md) — the example data, and the settings the example chain was run with.
- [`CHANGELOG.md`](CHANGELOG.md) — what changed between versions, and how to port older scripts.

## Repository layout

| path | contents |
|---|---|
| `schwarmax/model.py` | the forward model: `build_model_acc_meff_fourier` and its variants |
| `schwarmax/orbit_traj.py` | the same model with the orbits kept, and particles drawn from them |
| `schwarmax/integrates.py` | orbit integrators with on-the-fly binning |
| `schwarmax/fourier3d.py` | the 3-D density constraint |
| `schwarmax/nnls.py` | the orbit-weight solver (ADMM) |
| `schwarmax/jeans.py` | orbit initial conditions |
| `schwarmax/CylindricalSpline.py` | potentials of arbitrary densities |
| `schwarmax/dehnen_bar.py`, `potentials.py`, `mge_model.py` | analytic and multi-Gaussian components |
| `schwarmax/deprojection.py`, `ghmoments.py`, `likelihood.py`, `utils.py` | deprojection, Gauss–Hermite tools, worked likelihoods, data loader and helpers |
| `examples/`, `tests/`, `docs/` | notebooks and data, test suite, documentation |

## Tests

```bash
pip install -e ".[test]"
pytest
```

The suite runs on a CPU in about five minutes, with up to 6 GB of memory. It executes the model cells of the first
notebook on a small orbit library.

## Citation

```bibtex
@article{Zhang2026SchwarMAX,
  author  = {{Zh{\=a}ng}, Han-Yuan and {Chemaly}, David and {Vasiliev}, Eugene and
             {Belokurov}, Vasily and {Evans}, N. Wyn and {Shen}, Juntai},
  title   = "{SchwarMAX: a GPU-friendly Schwarzschild orbit-superposition modelling framework}",
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2026},
  note    = {accepted}
}
```

The bar and bulge components are from Dehnen & Aly (2023), and the example galaxy from Tepper-García et al. (2021);
please cite them if you use these parts.

## License and contact

[MIT](LICENSE). Questions and bug reports: please open an issue, or write to HanYuan Zhang (hz420@cam.ac.uk) or
David Chemaly (dc824@cam.ac.uk).
