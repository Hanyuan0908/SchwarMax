# Dev log — the projected (line-of-sight) scheme, `SchwarMAX-Nbody/`

Append-only. History before 2026-10-20 is in the PHANGS workspace's `COLLAB_PROGRESS_LOG.md`
(entries 2026-10-15 to 2026-10-20(f)).

### 2026-10-20 — starting state

- **Source:** commit 90750f1 contains `build_model_acc_meff[_fourier]`, the Fourier 3-D block,
  `density_func_axi`, `get_model_with_orbit_acc_fourier`, and the fix to the realisation-average
  guard.
- **Mock tests (`SchwarMAX-Nbody/`):** three AIC notebooks, all with the stellar mass tied to M/L:
  - Miyamoto–Nagai disc + BlackJAX, tied to the 20 kpc box
  - exponential disc + emcee, tied to the 20 kpc box
  - exponential disc + emcee, tied to the IFU-field light
  - The builders reproduce the committed notebooks cell for cell.
- **Results so far:**
  - The box-tied exponential-disc chain (643 steps × 32 walkers) recovers M/L, Ω, h_z and the
    viewing angles.
  - It finds R_d 3.9 kpc (truth 6.5) and L_bar 3.7 kpc (truth 5.3).
  - Cause: the box tie fixes the light in a 20 kpc box. The exponential over-fills the truncated
    outer N-body disc, so the truth's shapes put 19% too little light in the IFU field.
  - With the field tie the truth's logL deficit falls from 59 to 10.
  - Next: run the field-tied chain (user, on Colab).
- **Regression gate pinned:** expdisc −272.49628 / −279.69803, field −192.75204 / −204.71582
  (CPU, jax 0.7.2).

### 2026-10-21 — the IFU-field-tied chain (`example/emcee_aic_exp_field.h5`)

- **Chain:** 700 steps × 32 walkers. τ = 31–45 (15.6 τ), burn-in 134, acceptance 0.21, R-hat
  1.10–1.22. log R_d was still creeping up over the last 300 steps.
- **Recovered well** (pull in parentheses):
  - M/L: +0.002 ± 0.043 (0.0)
  - log M_10kpc: 10.73 ± 0.08 (−0.3)
  - Ω: 24.5 ± 1.5 km/s/kpc, truth 24.6
  - inclination: 65.9 ± 1.4°
  - α: 25.1°
  - f_bar: 0.33 ± 0.09 (−0.6)
  - h_z: 0.82 kpc (+1.0)
- **R_d** is 8.3 kpc (+0.17 / −0.16 dex), truth 6.5 (+0.7). It is no longer biased low, but it sits on
  a tight R_d–f_bar ridge, and the truth lies on that ridge. With the field tie, the disc beyond the
  field is constrained only through that trade-off: total M★ is 9.9e10 (8.1–15.2) against the
  N-body's 6.4.
- **L_bar** is unchanged at 3.72 kpc, truth 5.34 (−2.4); the box-tied chain gave 3.68. **So the
  short bar does not come from the M/L tie.**
- **Structure:**
  - Inside the field, face-on Σ is within ±0.07 dex of the N-body at 2–7 kpc, better than the
    truth's own +0.16/+0.21 at 3–4.8 kpc.
  - M★(<R) is within 1–4% of the N-body at 2–7.3 kpc.
  - A₂/A₀ peaks at 0.37 at 2.3 kpc and falls to half by 4.2 kpc. The N-body peaks at 0.40 at
    3.3 kpc and falls to half by 5.4 kpc; the box chain gave 0.30 / 2.0 / 3.7. The amplitude is now
    right, but the profile is still about 1 kpc too far in, as L_bar says.
- **Script changes:**
  - `plot_corner_aic.py` and `compare_structure_aic_exp.py` now take the field notebook for
    `*_aic_exp_field*` chains. Their stellar-mass ties differ, so the derived masses would otherwise
    be wrong.
  - The structure script gains `--overlay NPZ=LABEL` and names its outputs after the chain. Re-run
    on the box chain, it reproduces the previous numbers exactly.

### 2026-10-21 — the field chain against the ORIGINAL L_bar truth (4.87 kpc)

- `--truth-lbar KPC` in `plot_corner_aic.py` / `compare_structure_aic_exp.py` replaces only the truth's
  L_bar; the outputs get a `_Ltruth<KPC>` suffix.
- With 4.87 kpc (published cell 7) the L_bar pull is −1.8 (vs −2.4 against 5.34).
- That hybrid truth's A₂/A₀ peaks at 0.37 at 2.6 kpc and falls to half by 4.8 kpc. The genuine
  original truth (the MN cell-7 model) falls to half by 4.8 kpc too, with a peak of 0.42 at 2.9 kpc.
- The chain: 0.37 / 2.3 / 4.2 kpc. The N-body: 0.40 / 3.3 / 5.4 kpc.

### 2026-10-21 — the exp notebooks' truth L_bar is now 4.87 kpc (user decision)

- Cell 10 of both exponential-disc notebooks now uses the published example's L_bar, 4.87 kpc,
  shared with the Miyamoto–Nagai notebook. The exp-family fit's other values are kept. Changed in
  `build_example_aic_expdisc_nb.py`, and both notebooks were rebuilt.
  - Only cells 9–10 changed. Rebuilding also drops 42 KB of Colab widget state and Colab cell
    metadata that the previously committed copies still carried.
  - The derived masses barely move: p_box and p_field change by under 1e-3, so the direct fit's
    M/L stays at +0.108 (box tie) and +0.016 (field tie).
- **Regression gate re-pinned:** the truth is its evaluation point, and the package is unchanged.
  - expdisc: −257.30835 / −282.28104 (was −272.49628 / −279.69803)
  - field: −180.9246 / −190.58885 (was −192.75204 / −204.71582)
  - logL at the truth itself rises by 15.2 (box tie) and 11.8 (field tie): the shorter-bar truth
    fits the mock better.
- **Where the 5.34 came from:** `fit_family_to_nbody.py` `exp_tied` uses run_model's ties
  (a_bar = L/5, b_bar = h_z, V4 mass = M_bar) and fits v_c,*(R) at 1%, face-on Σ(R) at 0.05 dex
  and A₂/A₀(R) at 0.02 jointly. A fit to the stellar v_c ALONE, with the same ties, gives
  L ≈ 3.25 kpc (2026-10-19 test). So the A₂/A₀ term is what lengthens the bar. The chains' 3.7 kpc
  sits between the potential-only and the A₂-matching answers.

### 2026-10-21 — why the field chain prefers a short bar: logL and data-vs-model at fixed points

- **Profile from the chain:** max logP per L_bar bin is nearly flat from 3.0 to 4.8 kpc (−78.4
  to −79.2), −80.8 at 4.8–5.5. The 99th percentile is 5.1 kpc. L_bar is weakly constrained; 4.87
  costs ~1.5–2.4 logP.
- **BUG (mine), fixed:** `plot_datavsmodel_aic.py` scored `*_aic_exp_field*` chains with the
  BOX-tied notebook (a different likelihood): its best fit came out 25 logL off. It now picks the
  field notebook, records the notebook in its cache, and treats a cache made with another
  notebook as stale. Also new: `--require NAME>=VALUE` (best fit within a range) and a full
  channel χ² including the orbits' 3-D mismatch. `compare_dvm_points.py` splits Δχ² by channel
  and deprojected radius.
- **Evaluation-path noise:** at 600 orbits, logL at a fixed θ differs by ~10 between serial and
  vmapped (batch 1/2/3) evaluation. It is not the NNLS: it is unchanged from 1000 to 3000
  iterations. Likely chaotic orbits under float32 program differences. At the production 7500
  orbits it is 0.1–0.7, within ~1 of the GPU chain. So compare points at 7500 orbits, never at 600.
- **Points on the field likelihood** (7500 orbits, CPU; each within 1.0 of the chain's logP):
  - A, best fit (L_bar 3.23): logL −69.05, 3-D mismatch 1813
  - C, best with L_bar ≥ 4.7 (L_bar 4.72, R_d 8.4): −70.62, 3-D mismatch 3673
  - D, truth (L_bar 4.87): −78.11, 3-D mismatch 7448
  - C − A by radius: Δχ² +272, almost all at deprojected R 1–4 kpc, in the surface density
    (+185) and h3 (+55); h1 improves (−27).
- **The decisive scan,** A with ONLY L_bar changed:

  | L_bar (kpc) | logL | χ²_den | 3-D mismatch | kinematics |
  |---|---|---|---|---|
  | 3.23 | −69.05 | 7676 | 1813 | |
  | 4.0 | −69.57 | 7840 | 2900 | |
  | 4.87 | −71.59 | 8067 | 4918 | flat (h1 −19, h2 +35, h3 +44, h4 −1) |

  The penalty comes from the orbits failing to build the long T3 bar's own 3-D density, which
  the NNLS pays for in the 2-D surface density. The ties are NOT shown to be the cause (the
  claim is withdrawn).
- **Next test:** can the library build a long bar at all? Fit the 3-D block alone at L_bar 3.23
  vs 4.87, with more orbits or wider seeding.

### 2026-10-21 — the 2-D vs 3-D density conflict is in A₀, at high |z| (user's hypothesis, confirmed)

- **Settings (field notebook):**
  - 2-D: the OBSERVED map in 609 bins, 1% in both the NNLS (`utils.py:619`) and logL; no m_eff
    charge.
  - 3-D: the PARAMETRIC density in 15 R rings (0–10 kpc, uniform in √R) × 6 |z| layers
    (0–5 kpc, uniform in √|z|) × 7 modes (A₀, c/s of m = 2, 4, 6) = 630 constraints.
    σ(A₀) = 2% A₀, σ(c_m, s_m) = 4% A₀ (scheme 'a0'; the 6% floor is unused).
- **New `compare_target_vs_nbody.py`** bins the N-body stars into the same cells with the package's
  binner and scores the target with the likelihood's errors. No orbits.
- **Result at the chain's best fit** (L_bar 3.23):
  - target vs N-body: χ² A₀ 64,312; m=2 742, m=4 224, m=6 54. The mismatch is the ring MASS,
    not the bar harmonics.
  - Cylindrical M(<R) agrees to 0.5–3% beyond 1 kpc.
  - 86% of the A₀ χ² is at |z| > 2.45 kpc. There the model holds 1.5e9 M☉ (2.7% of its box
    mass) against the N-body's 2.9e8 (0.5%): 4× at 2.45–3.6 kpc, 29× at 3.6–5 kpc. Two-thirds
    comes from the exponential disc's vertical tail, one-third from the T3 bar (b_bar = h_z tie);
    the V4 bulge adds ~nothing. The N-body's vertical profile drops ~10× per layer above 1.5 kpc,
    much steeper than exponential.
- **Longer bar** (L_bar 4.87, the rest fixed): A₀ χ² rises to 70,886, in-plane.
  - Ring mass at 0.65–1.83 kpc falls to 0.66–0.82 of the N-body's, and rises to 1.26–1.48 at
    2.35–5.1 kpc.
  - So the long T3 bar puts its mass too far out. That is the link between L_bar and the conflict.
  - The truth (L_bar 4.87, R_d 6.47) shows the same: 71k, rings 0.64–1.47.
- **On the sky:** the parametric projection misses the map by 0.085 dex rms, split as 0.055 dex
  axisymmetric (+5% at R<1, −6 to −7% at 1–2.5 kpc, +12% at 10–13, +34% beyond, i.e. the field
  corners) and 0.065 dex non-axisymmetric.
- **Options (not yet tested):**
  - a vertical profile that falls faster (sech² or Gaussian)
  - b_bar decoupled from h_z
  - 3-D errors that don't give near-empty high-|z| cells 2%-of-themselves weight (e.g. relative to
    the ring's total A₀, or a lower |z| limit)
  - the model's own projection as the 2-D target, as Jin+2025 / FORSTAND do

### 2026-10-21 — the bar the SKY MAP wants (no orbits): `fit_density_to_sky.py`

- **Setup:** the field notebook's exp family, projected and normalised as the likelihood does, fitted
  to the 609-bin map in log Σ at 1%. Angles fixed at the truth; b_bar = h_z and bulge = bar mass
  kept. Both starts (chain best fit, truth) converge to the same minimum.
- **Fits:**

  | fit | L_bar | a_bar | R_d | h_z | f_bar | rms |
  |---|---|---|---|---|---|---|
  | a_bar = L/5 | 3.05 | 0.61 | 5.06 | 0.83 | 0.425 | 0.0759 dex |
  | a_bar free | 2.93 | 0.91 | 5.15 | 0.79 | 0.422 | 0.0753 dex |

  For reference: the chain's best fit gives 0.0835 dex, the truth (L_bar 4.87) 0.1003.
- **Reading:**
  - The sky map by itself wants L_bar ≈ 3 kpc, which is what the chain found (3.2–3.7). The short
    bar is driven by the projected light, not by the orbits or the kinematics.
  - Freeing a_bar barely helps, and makes the bar SHORTER and FATTER, not long and concentrated.
    So the a_bar = L/5 tie is not the cause either.
- **In 3-D against the N-body** (|z| < 2.45 kpc), the sky-fit bars:
  - ring mass 0.81 at 1–2 kpc and 1.14 at 2.4–4.3 kpc
  - |A₂|/A₀ peak 0.28–0.31 at 2.1 kpc, half by 3.6 kpc; the N-body peaks at 0.40 at 3.3 kpc and
    is half by 5.1
- **Interpretation (hypothesis):** the N-body's long m=2 carries little MASS at 4–5 kpc (an
  elongated, low-density bar end), while a T3 bar can only make m=2 by putting mass there. The
  family cannot produce the N-body's A₂/A₀ extent while matching its light, so "L_bar truth" is
  ill-defined in this family.

### 2026-10-21 — CORRECTION: why the sky map prefers a short bar

- The previous entry's "the N-body's long m=2 carries little mass" was wrong; the user rightly
  rejected it. Measured in the plane (|z| < 0.8 kpc) from the Fourier coefficients, with
  ρ(φ) ∝ A₀ + 2Σ c_m cos mφ: along the bar (φ=0) vs across it (φ=90°).
  - **N-body:** along the bar the density is nearly FLAT from 2.4 to 5 kpc (2.7–3.2e9 per ring
    unit). Across it there is a DEEP gap: along/across = 4.2, 4.7, 3.7 at 2.35–4.31 kpc.
  - **Truth model (L_bar 4.87):** along 1.8–2.1× the N-body at 2.4–4.3 kpc, across 1.2–1.6×,
    ring mass 1.5–1.8×.
  - **Sky-fit model (L_bar 3.05):** along 0.6–0.9× beyond 2.9 kpc, across 1.4–2.0×, ring mass
    1.0–1.3×.
- **Reading:**
  - The N-body's m=2 comes largely from a DEFICIT across the bar. The exponential disc is
    axisymmetric and fills that gap.
  - A T3 bar can only build the contrast by ADDING mass along the bar, which overshoots the ring's
    light by 1.5–1.8×.
  - The sky map rejects that and settles for a short bar.
- **Matches Dattathri+2024's R_hole term** (a disc depleted perpendicular to the bar, inside
  corotation).
- **To test (no orbits):** a sky fit with γ_bar free (a flatter needle), and with a disc
  depleted across the bar.

### 2026-10-21 — does the short bar act like the N-body bar? No (`compare_bar_quadrupole.py`)

- **Measured** (user's question): the m=2 of the in-plane STELLAR potential |Φ₂|(R), and the m=2 of
  the face-on ⟨v_R⟩ in |z| < 0.8 kpc. The model's streaming comes from its orbits:
  get_model_with_orbit_acc_fourier at run_model's settings, points weighted by dt × NNLS weight.
  All three systems rotate anticlockwise in the bar frame, and all V₂ phases are 45–50° behind
  the bar.

  | | best fit (L_bar 3.23) | truth (L_bar 4.87) |
  |---|---|---|
  | Φ₂ vs N-body | 1.3–1.4× at 1.25–2.25 kpc; 0.70, 0.56, 0.48, 0.41× at 3.75, 4.25, 4.75, 5.75 kpc | 1.3–1.5× at 1.75–3.75 kpc; matches beyond 5 kpc |
  | V₂ | ~12 km/s at 1.75–2.75 kpc; 7.2, 2.6, 1.2 at 3.75, 4.25, 4.75 kpc | 12–13 km/s inside 3.75 kpc; 9.1, 6.0 at 4.25, 4.75 kpc |

  The N-body's V₂ is 15–18 km/s from 1.25 to 4.25 kpc and 9.8 km/s at 4.75 kpc.
- **Reading:**
  - The gap ACROSS the N-body bar is itself m=2 density, and it gravitates, so the N-body's bar
    potential extends further out.
  - The short best-fit bar is not an equivalent redrawing: its Φ₂ is too concentrated, and its
    orbits barely stream beyond 3.5 kpc.
  - The truth model's Φ₂ reaches the right distance but is too strong inside 4 kpc, yet its
    orbits stream LESS than the N-body there. The model orbits respond more weakly than the
    N-body's stars even to a stronger bar.
  - The LOS kinematics only weakly constrain the face-on v_R. The h1 χ² improved slightly with a
    longer bar (−19 to −27).
- Face-on ⟨v_R⟩ maps (`figures/vR_faceon_maps.png`, `compare_bar_quadrupole.py --plot-only`): all three
  show the same four-lobed bar quadrupole with the same orientation.
  - N-body: broad lobes centred ~3 kpc from the centre, reaching ~5 kpc, ±20–25 km/s.
  - Best fit: the same pattern SHRUNK, lobes centred ~2 kpc, confined inside ~3.5 kpc, ±15–20 km/s.
  - Truth: lobes reach about the N-body's size but are narrower and elongated along the bar.

### 2026-10-21 — the surface density at 3% in logL, 1% in the NNLS (user decision): `..._field_den3`

- **Rationale (the user's):** the NNLS keeps solving at 1%, so the orbits must still reproduce the
  light; if they don't, the kinematics lose their meaning. Only logL stops charging the parametric
  family's own density misfit at 1%: the orbit solutions miss the map by ~3.5% rms per bin, which
  no family member beats.
- **New notebook** `SchwarMAX_Nbody_AIC_expdisc_field_den3.ipynb`, RUN_TAG `aic_exp_field_den3`,
  built by `build_example_aic_expdisc_field_nb.py --den-logl 0.03`. It is a separate notebook so
  the 1% chain stays reproducible and a resumed run cannot mix likelihoods. The default build still
  reproduces the field notebook exactly.
- The analysis scripts now map `emcee_aic_exp<suffix>` to `SchwarMAX_Nbody_AIC_expdisc<suffix>.ipynb`.
- The gate gains a third entry (−57.335625 / −58.962715); the existing pins are unchanged.
  Smoke test: all six controls pass.
- **Predicted, exact** (the NNLS is unchanged, so only χ²_den's weight changes), from the 7500-orbit
  channel χ²:

  | point | logL at 1% | logL at 3% |
  |---|---|---|
  | best fit, L_bar 3.23 | −69.05 | −20.18 |
  | same, L_bar 4.0 | −69.57 | −19.64 |
  | same, L_bar 4.87 | −71.59 | −20.23 |
  | best long-bar sample (L_bar 4.72) | −70.62 | −20.57 |
  | truth (L_bar 4.87) | −78.11 | −21.86 |

  The L_bar penalty all but vanishes, and 4.0 kpc is now marginally best. A chain must confirm it,
  since the other parameters will move too.

## 2026-10-21 — A cheap notebook: the ΔAIC calibration and the MCMC only

- **Asked for:** a notebook that keeps only the ΔAIC calibration and the chain, starting from the
  previous minimisation's best fit.
- `SchwarMAX_Nbody_AIC_expdisc_field_den3_mcmc_only.ipynb`, built by
  `build_example_mcmc_only_nb.py` from the den3 notebook. 14 of its 19 cells are den3's, byte for
  byte, so the likelihood, the dAIC cell, emcee, the corner and `RUN_TAG = 'aic_exp_field_den3'` are
  unchanged. Changed:
  - cell 0: a header;
  - cell 10: defines the truth, but no longer evaluates it;
  - cell 11: the 27-evaluation scans become a note;
  - cells 12–13: the minimiser (968 evaluations) becomes a loader.
- **The loader** reads `minimiser_pos/val/minimisation_result_<PREV_TAG>.npy`, with
  `PREV_TAG = 'aic_exp_field'` (the 1% field run). It stops with a message if they are missing,
  checks NDIM, and checks that the result is the ensemble's argmax. Those `val` were computed
  under the **1%** likelihood. They only choose `best` and set the spread, which is all that
  cell 15 (step sizes) and cell 17 (the start ball and the prior box) use.
- The chain keeps den3's tag, so the analysis scripts map it to the full den3 notebook (the same
  likelihood). With `RESUME = True` it would continue a den3 chain already on Drive.
- **Tests:**
  - `test_example_mcmc_only_nb.py`:
    1. cell 13 stops without the files and loads the argmax with them;
    2. cell 15 runs on the loaded best (600 orbits, 3 realisations, 28 s, 2.4 GB);
    3. cell 17 centres its ball on the loaded best and writes `emcee_aic_exp_field_den3.h5`, not
       PREV_TAG's.
  - The existing harness on the cheap notebook passes all six controls. The gate has a fourth entry
    with den3's pins and passes on all four notebooks (the cheap one matches den3 to 3e-7).

## 2026-10-21 (from SchwarMAX-OmegaCen): shared package addition

- **Added:** `integrates.integrate_adaptive_barred_chunked_dopri5` / `integrate_adaptive_batch_chunked_dopri5`
  and their vmaps, plus the feature `'dopri5_dense'`.
- **What they are:** Dormand–Prince 5(4) with 4th-order dense output, as drop-in counterparts of the BS2(3)
  chunked integrator. The arguments are the same, plus `n_sub`.
- **Effect on existing code:** no existing function changed, and the regression gate passed.
- **Validation:** see docs/devlog_omegacen.md.

### 2026-10-21 — audit: the cheap notebook is the same likelihood as den3 (and den3 = field except χ²_den)

- **Text:** field → den3 changes two code lines (`ERR_DEN_LOGL` 0.01 → 0.03, `RUN_TAG`) and one
  markdown paragraph. den3 → cheap changes cells 0 and 9–13 only; none of them is in the likelihood.
  No notebook overrides `dict_data['XY_density_data_err']`, so the NNLS error is `utils.py:619`'s 1%.
- **Numbers** (field, den3 and cheap each in its own process, the same θ, 600 orbits, serial,
  at the truth and at logL_bar − 0.1):
  - All 40 run_model arrays are bitwise identical in the three: orbit weights, Σ and h1–h4 maps,
    the 3-D target and errors, the 3-D model, m_eff, the bootstrap χ².
  - The NNLS 2-D error / data is 0.010000 in all 609 bins. The 3-D block has 630 constraints,
    σ/A₀ = 0.0200 (m=0) and 0.0400 (m>0).
  - χ²_den(1%) / χ²_den(3%) = 9.000000.
  - logL rebuilt by hand matches `model_likelihood` to 1e-4: −174.5367 → −54.5298 at the truth.
- **The one intended difference:** the start. The field minimiser's best was optimised on the 1%
  surface. The field chain's first-step median puts it at L_bar ≈ 4.4, R_d ≈ 5.8, f_bar 0.43 (an
  estimate: the minimiser files are on Drive). The prior box is centred on it, so the cheap den3
  chain has exactly the field chain's prior box. ΔAIC (cell 15) uses only kinematic χ² and m_eff,
  so it does not depend on ERR_DEN_LOGL.
- **Fixed (cosmetic):** cell 9's markdown no longer refers to the scans or to chi2_report output.
  The loader prints i_true / i_fit like the original minimiser cell.

## 2026-10-21 — NOTE FOR THIS WORKSTREAM: a faster, more accurate integrator to try (from SchwarMAX-OmegaCen)

**What is new in `integrates.py`.**
- Dormand–Prince 5(4) with 4th-order dense output, as drop-in counterparts of the BS2(3) chunked integrators:
  - regular grid: `integrate_adaptive_barred_chunked_dopri5`, `integrate_adaptive_batch_chunked_dopri5`,
    `_integrate_adaptive_batch_chunked_dopri5_vmap`;
  - Fourier rings (the AIC path): `integrate_adaptive_barred_chunked_fourier_dopri5`,
    `integrate_adaptive_batch_chunked_fourier_dopri5`, `_integrate_adaptive_batch_chunked_fourier_dopri5_vmap`.
- Same arguments and outputs as the BS2(3) versions, plus `n_sub` as the LAST argument (static, default 4).
- Feature flag: `'dopri5_dense'`.
- No existing function changed; the regression gate passed.
- Nothing in `model.py` calls them yet.

**Settings for galaxies.**
- `rtol = 2e-5` (now the default of the new functions), `N_max = 1800`, `n_sub = 4`.
- Keep `atol = 1e-7`, `dt_min = 1e-5`, `dt_max = 0.3`, `dt_init = T_orb/100` and `T_total = 50 T_orb`.
- Do NOT reuse rtol = 1e-4: the same rtol means a different accuracy for a 5th-order step.
- `N_max` must be a multiple of `chunk_size`. The new functions raise a ValueError otherwise; the old ones
  silently run fewer steps. The builders' `chunk_size = 100` is fine.

**How to try it in `build_model_acc_fourier`** (model.py ~2210–2229; best in a copy, since builders are add-only):
1. Set `N_max = 1800` instead of `N_step_per_orb * N_dynamical_time` (5000), and `rtol = 2e-5`.
2. Leave `T_total_batch` and `dt_init_batch` as they are.
3. Call `_integrate_adaptive_batch_chunked_fourier_dopri5_vmap(...)` instead of
   `_integrate_adaptive_batch_chunked_fourier_vmap(...)`, with the same arguments plus `4` after
   `close_inner`.

**Measured on an analytic rotating-bar stand-in** (NFW + MN + logarithmic bar, Omega 40/Gyr, 300 orbits; the
builders' atol and dt bounds; CPU):

| | BS2(3) rtol 1e-4, 5000 steps (now) | DOPRI5 rtol 2e-5, 1800 steps |
|---|---|---|
| force evaluations per orbit | 15,000 | 10,800 |
| circular periods completed (median) | 41 | 47 |
| weighted samples per orbit (before the 4 images) | 3,922 | 5,528 |
| max \|dE_J/E_J\|: median / p90 / worst | 1.0e-3 / 2.3e-3 / 8.4e-3 | 6.1e-5 / 2.0e-4 / 1.0e-3 |
| library vs BS2(3) at rtol 1e-7, per orbit (median) | 1.5–5.6% | 1.3–3.6% |
| library summed over orbits | 0.6–1.8% | 0.6–1.4% |
| Fourier ring coefficients, per orbit / summed | 14% / 5.3% | 6.2% / 2.5% |

- Totals (surface density, h0) agree to 0.04%.
- CPU wall time was ~15% higher here: there are fewer force evaluations, but more samples to bin, and the
  analytic potential is cheap. With the CylSpline potential and on the GPU it should be cheaper, so please time
  it. `n_sub = 2` halves the binning.

**Worth checking on the N-body.**
1. The E_J drift distribution with the CylSpline potential.
2. Design-matrix agreement with the BS2(3) path at tight rtol.
3. logL at the truth and the chain's behaviour. The gate pins only the BS2(3) path; a DOPRI5 path needs its own
   pinned values.
4. GPU timing.

Scripts: `SchwarMAX-OmegaCen/integrator_test/{validate_galaxy_default,compare_dopri5_package,ej_conservation,rtol_budget_scan}.py`.
Details: `docs/devlog_omegacen.md`.

**float32 (the GPU precision) — checked 2026-10-21 (`float32_check.py`):** these settings hold. E_J drift
median / p90 / worst 6.2e-5 / 2.0e-4 / 1.5e-3 (production BS2(3): 1.0e-3 / 2.4e-3 / 7.3e-3), 48 periods.
Kahan summation changes nothing at this tolerance, so it is not needed. Star clusters with a central
black hole need different treatment in float32 (see `devlog_omegacen.md`).

### 2026-10-21 — the Dormand–Prince 5(4) integrator in the projected scheme (NOT committed yet)

- **Package (add-only):** `build_model_acc_fourier` and `build_model_acc_meff_fourier` gain STATIC
  `integrator='bs23'|'dopri5'`, `integrator_rtol=None`, `integrator_n_max=None`, `n_sub_dense=4`.
  - The default 'bs23' is the old path: the gate passes on all four notebooks to 1e-5.
  - 'dopri5' calls OmegaCen's `_integrate_adaptive_batch_chunked_fourier_dopri5_vmap` at its
    galaxy default: rtol 2e-5, N_max 1800, n_sub 4. ICs, T_total, dt_init, atol and the dt bounds
    are shared.
  - Feature tag `'integrator_fourier'`. Five existing lines are replaced (two decorators, two
    signature tails, the call line); none is deleted.
  - Uncommitted, because it imports OmegaCen's not-yet-committed `integrates.py` additions.
- **logL at the field chain's best fit** (max logP, L_bar 3.23; field notebook; 7500 orbits; CPU,
  serial; `compare_integrators.py`):

  | | logL 1% | logL 3% | χ²_kin (h1/h2/h3/h4) | 2 m_eff | χ²_den 1% | 3-D χ² | s/eval |
  |---|---|---|---|---|---|---|---|
  | BS2(3), rtol 1e-4, 5000 steps | −69.054 | −20.178 | 1482 (525/322/338/298) | 482 | 7676 | 1813 | 50 |
  | DOPRI5, rtol 2e-5, 1800 steps | −67.604 | −19.317 | 1375 (460/311/320/284) | 479 | 7583 | 1822 | 47 |

  BS2(3) reproduces the earlier −69.05 exactly. DOPRI5 is +1.45 (+0.86 at 3%), mostly in h1; sum(w)
  agrees to 0.1%. Data vs model with DOPRI5 (`plot_datavsmodel_aic.py --integrator dopri5`):
  `figures/datavsmodel_aic_exp_field_bestfit_dopri5_delivered.png`. Its maps are indistinguishable
  from the BS2(3) figure; every channel's χ² is slightly lower.
- **FLOAT32 TRAP** (`diagnose_integrator_orbits.py`; 600 seeds × 4 realisations, the library's own
  ICs at the best fit):

  | setting | float32 valid | float32 median periods | float64 valid | float64 median periods |
  |---|---|---|---|---|
  | BS2(3), 1e-4, 5000 steps | 99.2% | 46 | 100% | 52 |
  | DOPRI5, 2e-5, 1800 steps | 99.6% | 45 | 100% | 57 |
  | DOPRI5, 1e-6, 5000 steps | 84.5% | 41 (p10 2.6) | 100% | 75 |
  | DOPRI5, 1e-7, 5000 steps | 39.5% | 2.7 | 99.9% | 35 |

  - rtol ≲ 1e-6 is at float32's resolution: the error estimate is roundoff, so steps stall and
    the orbits are zeroed. A "tight reference" at rtol 1e-7 therefore scored logL −104.95.
  - The notebooks and the GPU run float32, so do not go below rtol ~2e-5 there. OmegaCen's
    cluster guidance (rtol 1e-6–1e-7) holds only in float64.

### 2026-10-21 — a DOPRI5 notebook for Colab: `SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_mcmc_only.ipynb`

- Built by `build_example_mcmc_only_nb.py --integrator dopri5`. The default build still reproduces
  the BS2(3) cheap notebook byte for byte. The DOPRI5 notebook differs from it in three cells:
  - cell 0: header;
  - cell 2: also requires the features `'dopri5_dense'` and `'integrator_fourier'`, so a stale
    package on Drive fails at import;
  - cell 8: `INTEGRATOR = 'dopri5'` and `N_SUB_DENSE = 4`, passed to
    build_model_acc_meff_fourier, and `RUN_TAG = 'aic_exp_field_den3_dp5'`. A different integrator is
    a different likelihood, so it never resumes a BS2(3) chain.
- It still starts from the 1% field run's minimiser ensemble (PREV_TAG `aic_exp_field`).
- **Tests:**
  - harness controls 1–6 pass twice with identical control-5 values (−57.681004 / −56.368). The
    vmapped peak RSS is 4.3–5.1 GB, against 4.0–4.2 for BS2(3) (CPU; GPU not measured).
  - `test_example_mcmc_only_nb.py --nb` passes.
  - The gate has a 5th entry, the first pin of the DOPRI5 path, and passes on all five notebooks.
- **Scripts:**
  - The chain→notebook mapping (plot_corner_aic, compare_structure_aic_exp, plot_datavsmodel_aic)
    falls back to `<...>_mcmc_only.ipynb` when no full notebook exists.
  - `plot_datavsmodel_aic.py --integrator` now defaults to the notebook's own (cell-8
    `INTEGRATOR`, else bs23) and records in the cache the integrator actually used.
- NOT committed: the notebook needs model.py's integrator option, which imports OmegaCen's
  uncommitted integrates.py additions.

### 2026-10-21 — DOPRI5 now at 2 samples per step; how AGAMA samples orbits

- **Speed:** n_sub 4 ran at 117 s/step on Colab, against 105 for BS2(3). Likely cause: it bins 44%
  more samples per orbit.
- **n_sub at the field best fit** (7500 orbits, CPU): logL(3%) −19.32 / −19.44 / −19.61 for n_sub
  4 / 2 / 1, at 47 / 41 / 41 s per evaluation. n_sub 1 inflates m_eff (262 vs 240).
- **Production is n_sub 2:** `SchwarMAX_Nbody_AIC_expdisc_field_den3_dp5_nsub2_mcmc_only.ipynb`,
  RUN_TAG `aic_exp_field_den3_dp5_nsub2`, built by `build_example_mcmc_only_nb.py --integrator dopri5
  --nsub 2`. The n_sub 4 notebook is removed (`--nsub 4` rebuilds it).
- **Gate:** the DOPRI5 entry is re-pinned to −59.50556 / −57.69824 (two identical runs). All five
  notebooks pass.
- **AGAMA** (src/galaxymodel_target.h, `RuntimeFncTarget::processTimestep`): Schwarzschild targets take
  10 equally spaced dense-output points per ODE step, each weighted dt/10. That is our scheme, with 10
  points instead of 2. Uniform-in-time `samplingInterval` is used only for returned trajectories.
- **Incident:** two back-to-back 7500-orbit CPU runs (~9 GB each) caused memory pressure. macOS
  reaped tccd/sandboxd, and after they restarted every Terminal process was denied Dropbox access
  until Terminal was restarted. Keep heavy runs on Colab.

### 2026-10-21 — temperature = mean pairwise σ_ΔAIC of the best minimiser models (user decision)

- **Measured first** (`daic_pair_compare.py`; field chain, BS2(3), 7500 orbits, 24 paired realisations):
  - the two best posterior models: σ_ΔAIC 23.4 (ρ 0.938, |ΔAIC|/σ 0.36);
  - the old random-direction crossing from the same anchor: 18.1;
  - √(2N_kin) = 69.8; single-model σ_AIC 66.9 against a floor of 65.8.
  - The gap is ~1.4σ given ±15% per estimate. A plausible cause is that the posterior pair also
    differs in λ.
  - **The old cell 15 silently fell back to 69.8** when a scan step returned NaN (here s = 4).
- **New cells 14–15** (`build_example_mcmc_only_nb.py --daic pairwise`, now the default; cell text in
  `SchwarMAX-Nbody/_daic_cells.py`):
  - the N_TOP = 5 best distinct minimiser models, each evaluated on the same N_CAL = 24 realisations
    (5 evaluations);
  - all 10 pairs printed (separation, ΔlogL, ΔAIC, σ_ΔAIC, ρ);
  - `ADOPT = 'pairwise'` → S2 = the mean pairwise σ_ΔAIC;
  - a model with a non-finite AIC is left out, with a message.
- **Cell 17** records each chain's S2 in `<chain>.S2.json` and refuses to resume at a different S2,
  or one with no record.
- Both cheap notebooks rebuilt. `test_example_mcmc_only_nb.py` covers the pairwise cell and the
  guard; the gate passes on all five notebooks (pins unchanged: cells 15 and 17 are not in the
  pinned likelihood).
- **NOTE:** `orbit_batch` (blocked library integration) was tried and removed: no memory saving
  (8.84 GB peak) and changed float32 rounding.

- 2026-10-21 (SchwarMAX-OmegaCen): shared package, add-only:
  - `integrates.*_chunked_dopri5_pm` (and vmaps) add GH sums of the two sky-plane velocity components in their
    own bins; the line-of-sight outputs are returned first and are identical to `*_chunked_dopri5`;
  - feature tag `'pm_gh'`.
  - Nothing in this workstream calls them. Details: `docs/devlog_omegacen.md`.

### 2026-10-22 — the den3 + DOPRI5 (n_sub 2) chain: `emcee_aic_exp_field_den3_dp5_nsub2.h5`

- **Run:** 700 steps × 32 walkers; τ 33–74; burn-in 220; acceptance 0.20; **R-hat 1.12–1.21** (not
  converged).
- **Temperature:** no `.S2.json`, so recovered from the best sample. Criterion 2507.2 against chain
  logL −73.00 gives **S2 ≈ 17.2**: the user's measured σ_ΔAIC from the old scan cell, not
  √(2N_kin). Posteriors are ~2× narrower than at 69.8.
- **Parameters** (pull against the truth):
  - recovered well: M_10kpc (0.2), α (−0.2), Ω 25.1 ± 0.9 (truth 24.6), f_bar (−0.5), β 66.0° (+1.1)
  - **L_bar 4.23 kpc** (−1.5; the 1% field chain gave 3.72, −1.8)
  - R_d 9.5 kpc (+1.1), on the R_d–f_bar ridge through the truth
  - log M/L −0.041 ± 0.033 (−1.2); logC_halo 1.18 (+2.0); h_z (+1.6); γ 48.7° (+1.5)
  - log λ 1.77, against ~0.2 in the field chain
- **Data vs model** (7500 orbits, CPU): χ²/bin logSig 1.56 (3%), h1 0.68, h2 0.45, h3 0.50,
  h4 0.45; m_eff_kin 147 (240 before); 3-D χ² 4648 (1813 at the field best fit). Σ residual as before
  (field corner); the central σ is slightly over-predicted.
- **Structure vs N-body:**
  - M★(<R) is 7–11% LOW at 2–10 kpc; the 1% field chain was within 1–5%. That is the M/L pull.
  - The halo compensates: v_c,halo is +17–19% at 2–5 kpc. Total v_c is within 3% at 2–8 kpc,
    −8% at 12 kpc.
  - A₂/A₀ peaks at 0.41 at 2.6 kpc and halves by 4.2 kpc (N-body: 0.40 / 3.3 / 5.4).
- **Open:** the stellar/DM split moved toward DM relative to the 1% chain. Three things changed at
  once (density 3%, S2 69.8 → 17.2, DOPRI5), so the cause is not separated.

### 2026-10-22 — the best model (user decision) and its demonstration notebook

- **User decision:** the den3 + DOPRI5 (n_sub 2) + σ_ΔAIC configuration is THE model from now on.
- **`SchwarMAX-Nbody/example_schwarmax_aic.ipynb`**, built by `build_demo_notebook.py`: the whole
  pipeline end to end, with short user-facing markdown and comments. Cells:
  - set-up (jax pin; `--timeout`/`--retries` on pip; Drive folder `MyDrive/SchwarMAX` first);
  - model → data → likelihood → ground truth (with the likelihood there) → minimiser (or load its
    ensemble);
  - pairwise σ_ΔAIC → emcee (with the S2 resume guard) → corner and pulls.
  - RUN_TAG `aic_exp_demo`, so it never touches the existing chains. The analysis scripts map that
    tag to the notebook.
- The code is the best model's, statement for statement. Same 19-cell layout.
- **Tests:**
  - harness controls 1–6 pass, and its likelihood matches the dp5_nsub2 pins to 2e-6, so it is a
    6th gate entry with the same pins;
  - `test_example_demo_nb.py`: the minimiser runs, saves and reloads its ensemble; the pairwise
    cell adopts the mean over its pairs.
- Not executed: it carries no outputs until it is run on Colab.

### 2026-10-22 — the analysis companion: `SchwarMAX-Nbody/example_analysis_aic.ipynb`

- The AIC-pipeline counterpart of example/example_analysis.ipynb, built by `build_analysis_notebook.py`,
  with the same four sections, run on the best chain `emcee_aic_exp_field_den3_dp5_nsub2.h5`.
  - It executes the demo notebook's cells 4/6/8/10, so the model cannot drift.
  - **Committed EXECUTED** (nbconvert): every figure is embedded.
- **The sections:**
  1. corner, pulls and split R-hat;
  2. 5×3 data vs model with N-body contours;
  3. Σ, M★(<R), A₂/A₀, v_c (total/stars/halo), M_DM(<r) for 100 draws against the N-body and the
     truth;
  4. circularity P(λ_z | R) of the best-fit orbits against the N-body.
- **Caches** (example/, reused only when the best-fit θ matches):
  - `datavsmodel_bestfit_<RUN>.npz` (shared with plot_datavsmodel_aic.py);
  - `orbital_structure_<RUN>.npz` (git-ignored).
- **Section 4** (`N_ORBIT_TRAJ`, default all 7500) uses get_model_with_orbit_acc_fourier: BS2(3)
  trajectories and its own NNLS at the best fit. 7500 orbits needs ~17 GB (2500 peaked at 6.2 GB),
  so the committed run uses **2500**, made in a guarded process. The full 7500-orbit run would hit
  the memory guard on this machine. The display jitter of example_analysis is used (0.1 kpc, 10%
  v_c): mean |ΔP| 0.087 without it, **0.055** with it.
- Sections 1–3 reproduce plot_corner_aic.py / compare_structure_aic_exp.py exactly.

### 2026-10-22 — the analysis notebook restructured to example_analysis.ipynb's exact layout (user request)

- `example_analysis_aic.ipynb` (built by `build_analysis_notebook.py`) now follows the original cell
  for cell, with the same 30 cells and the same figures:
  - corner, 5×3 data vs model;
  - v_c band (5×3.5) and M_DM(<r) (5×3.5);
  - circularity 3-panel.
- One extra cell (user request): the bar strength A₂/A₀(R), posterior band against the N-body.
- The previous 6-panel structure figure is gone.
- **Departures, each commented in the cells:**
  - the 12-parameter layout with masses derived from M/L;
  - V and σ data from the `_GH` mock;
  - orbit-step weights w·dt/T (the original used w·dt);
  - λ_z signed by each system's net rotation;
  - the original's cosmetic corner-plot jitter on L_bar and M/L is dropped.
- **Section 4** uses the posterior MEDIAN, as the original does. Its cache is now
  `example/orbit_samples_<RUN>.npz` (the accepted, subsampled steps; git-ignored). It was made with
  2500 orbits in a guarded process (6.0 GB peak). The notebook re-integrates all 7500 when there is
  no cache.
- Executed with nbconvert: 0 errors, 6 figures, all inspected. Mean |ΔP| = 0.062.

### 2026-10-22 — `orbit_traj.py`: the digital-twin path on the Dormand–Prince integrator (user request)

- **Why.** Section 4 of the analysis notebook still ran the BS2(3) `get_model_with_orbit_acc_fourier`,
  not the integrator the fit uses. Its withtraj integrator bins the whole trajectory after the scan
  (no chunking), ~1.8 MB per orbit, so the committed run had to stop at 2500 orbits.
- **New module `orbit_traj.py`** (add-only; integrates.py and model.py untouched apart from one
  feature tag, `'twin_dopri5'`):
  - `integrate_adaptive_barred_withtraj_fourier_dopri5` is integrates'
    `integrate_adaptive_barred_chunked_fourier_dopri5` line for line, plus the trajectory.
    - **The trajectory is upsampled inside the integrator** (user's design). Every accepted step
      stores `n_traj` states at x = 1/n_traj … 1 from the step's own dense output; the last state
      is y_new itself.
    - Rejected steps get t = NaN. The binning is unchanged (n_sub samples per step, chunked).
  - `get_model_with_orbit_acc_fourier_dopri5` is `get_model_with_orbit_acc_fourier` on that
    integrator:
    - one realisation per orbit (no jitter averaging);
    - rtol 2e-5, N_max 1800, chunk 100;
    - forwards `anisotropy_b`, which the BS2(3) twin never passed;
    - returns `valid` as well.
  - `sample_orbit_particles` is the NGC1512 twin sampler (make_bestfit_package.py) as a function:
    - particles allocated multinomially in proportion to the weights;
    - uniform times over each orbit's own span;
    - a CubicSpline through the knots;
    - degenerate and short trajectories dropped before the allocation;
    - float32 de-duplication;
    - one random 4-fold bar image per particle;
    - particle mass sum(w)·mass_per_orbit/N.
- **UNITS.** y_traj velocities are in **km/s**, converted once, as the BS2(3) o_traj already did.
  - The old analysis section 4 treated them as kpc/Gyr.
  - The NGC1512 driver multiplies them by 0.97779 a second time, so shipped twin velocities are
    2.2% low. Reported, not changed.
- **Validation** (`SchwarMAX-Nbody/test_orbit_traj.py`, best fit of the dp5_nsub2 chain):
  1. **Maps vs `build_model_acc_fourier(integrator='dopri5', n_realizations=1)`:** weights and every
     map are **bit-identical** (max |diff| = 0).
  2. **Spline through the knots vs the dense output at left-out knots** (60 heaviest orbits):

     | knots used | max position error | max velocity error |
     |---|---|---|
     | 4 per step | 4.4e-4 kpc | 0.065 km/s |
     | step ends only | 1.3e-2 kpc | 2.8 km/s |

     So the upsampling buys ~30× (orbit scales ~1–2 kpc, ~270 km/s).
  3. **1e6 particles projected onto the Voronoi bins** (GH on the same v0, s and the model's
     normalisation) vs the model maps:
     - mean offsets h1 −0.0003, h2 +0.0010, h3 +0.0012, h4 −0.0007; logΣ −0.0005 dex;
     - rms at the shot-noise level (~835 particles per bin);
     - the particle χ²/bin vs data exceeds the model's by the shot-noise variance.
     - A unit error (2.2% in v) would show as a systematic h2 offset; none is seen.
- **Memory** (whole process, CPU, n_traj 4): 2500 orbits **3.9 GB** peak, against 6.0–6.2 GB for the
  BS2(3) path. 600 orbits at n_traj 8: 2.9 GB. ~0.5 MB per extra orbit, so 7500 is ~6.5 GB.
- **Analysis notebook section 4** now uses the new function at **all 7500 orbits** and 2e6 particles.
  - Cache: `example/orbit_particles_<RUN>.npz` (git-ignored).
  - The old `orbit_samples_*` cache was deleted.
  - The display jitter of example_analysis is kept, on the particles.

### 2026-10-23 — the demonstration notebook gains an Ω scan and a timing cell (user request)

- **`example_schwarmax_aic.ipynb` now has 22 cells** (built by `build_demo_notebook.py`). Cells 0–10 are
  unchanged, so the analysis scripts still address cells 4, 6, 8 and 10. Three new cells:
  - **cells 11–12: a scan in the bar pattern speed.** This is the published example_schwarmax.ipynb's
    cell 7 (a fixed-parameter scan at the truth) reduced to Ω, as asked:
    - log Ω from 1.10 to 1.70 in steps of 0.05, i.e. 13 models, Ω 12–49 km/s/kpc (truth 1.40);
    - every other parameter, λ included, held at θ_true;
    - the temperature is the provisional √(2N_kin);
    - evaluated serially with the single-θ function cell 10 has already compiled;
    - prints logL per point and the peak (refined by a parabola through the top three points), plots
      logL − max, and saves `example/omega_scan_<RUN_TAG>.npz` (git-ignored).
  - **cell 14: timing**, at the head of the optimisation section, before the minimiser. `jax.vmap`
    over N_TIME = 6 models (θ_true + 0.01 N(0,1)): one warm-up call (compilation, reported, not timed),
    then N_REPEAT = 2 timed calls. It prints the batch time and the average time per model.
- Text that named old cell numbers ("cell 15" for σ_ΔAIC, in cell 8's comment and the emcee resume
  guard) now names the cell by what it does. The header's step list includes the two new steps.
- **Tests now find cells by content, not by number:**
  - `test_example_aic_expdisc_nb.py`: the emcee cell is the one that sets `EMCEE_STEPS`, and the corner
    cell is the one after it, so 19- and 22-cell notebooks both work;
  - `test_example_demo_nb.py`: two new controls:
    - the scan cell on a 2-point grid: the point at the true Ω equals logL(θ_true) exactly;
    - the timing cell with 2 models.
- **Run here at 300 orbits** (5.7 GB free on the machine, under a 4.5 GB guard):
  - `test_example_demo_nb.py`: all 5 controls pass, peak 3.1 GB;
  - the harness on the demo and on the 19-cell dp5_nsub2 cheap notebook: all 6 controls pass on each,
    and control 5's vmapped logL is identical in the two (−108.75622, −109.95203).
- The 600-orbit gate was not re-run: cells 4–10 differ only by one comment line.
