# Delay-Dependent Nanoparticle Shape Dynamics (`SZ-21`)

Reproducible investigation of pump–probe delay-time-dependent morphological changes in gold pentagonal bipyramid nanoparticles (`Au bipyramids 30-100` and `Au bipyramids 20-70`, European XFEL SPB/SFX proposal `p010572`, 6.0 keV / $\lambda = 0.20664032\text{ nm}$, 800 nm / 1 ps optical pump, $100\,\mu\text{m} \times 14\,\mu\text{m}$ FWHM).

## Root Causes Limiting Prior Delay Analyses

1. **Severe MCMC Parameter-Bound Clipping Across the True Particle Population:**
   - All prior MCMC workflows (`au_bipyramids_selected_fivefold`, `au_bipyramids_selected_generalized_s4`, `au_bipyramids_pumped_full_pattern_16017_fivefold_20260914`) enforced `length >= 70.0 nm` and `tip_diameter <= 12.0 nm`.
   - Independent 3D `ModePhaser` electron-density reconstruction (`SZ-16`) and unclipped MCMC prove the ground-state `Au bipyramids 30-100` population has median length **$63.1\text{ nm}$ overall (`72.8 nm` side-on)** and median flat-tip diameter **$12.2\text{ nm}$**. Consequently, **`34.0%` of prior side-on generalized fits (`47.7%` of canonical bipyramid side-on fits) hit the `70.0 nm` floor** and **`26.2%` of prior five-fold fits hit the `12.0 nm` tip ceiling** (`0.01%` in our dimensionless `tip_ratio = D_tip / D_eq ∈ [0.02, 0.94]` parameterization).
2. **Outer Carrier-Gas Pixels & End-On Orientation Dilution:**
   - Evaluating all `55,367` GOOD detector pixels included `47,849` outer carrier-gas background pixels (`r > 250 px`), driving fitted orientations near end-on (`median |cos θ_z| = 0.917`), where axial length $L$, aspect ratio $L/D$, tip truncation, and transverse bending project along the beam ($q_z$) and are unobservable on 2D detector slices. Restricting MCMC to `r ∈ [31, 250]` (`7,518` coherent pixels) reduced end-on pileup (`median |cos θ_z| = 0.848` in `Au 30-100`, `0.761` in `Au 20-70`).
3. **Brightness-Gate Contaminant Enrichment & Untested Companion Sample (`Au bipyramids 20-70`):**
   - Requiring `good_photon_count > 4000` enriched `~47%` spherical synthesis byproducts ($D > 38\text{ nm}$) via $I \propto V^2$. Moreover, `Au bipyramids 20-70` (`94,060` hits across `118` runs, `5–200 mJ/cm²`, `1 ps → 92.5 ns`) had never been fitted or reconstructed, and early runs `r0045–r0067` exhibited a `mod12 == 4` X-ray bunch offset requiring `mod12 == 0 [ON]` vs `mod12 == 8 [OFF2]` pairing.

## Summary of Discovered Delay-Dependent Regimes

All effects are evaluated within-run (`ON − OFF` with run as the statistical unit) and benchmarked against internal `OFF1 (mod12==4) − OFF2 (mod12==8)` placebo controls:

1. **Regime I — Coherent Acoustic Phonon Eigenmodes (`1–50 ps`, `5–100 mJ/cm²`):**
   - **Size-scaled longitudinal extensional mode ($T_{\text{ext}} \propto L$):** `Au bipyramids 30-100` ($L \approx 63\text{ nm}$) exhibits coherent axial length oscillation at **`T = 36.5 ps` (`p = 2.04 × 10⁻⁵` at `5 mJ/cm²`)**, whereas shorter `Au bipyramids 20-70` ($L \approx 45\text{ nm}$) oscillates almost $2\times$ faster at **`T = 18.0 ps` (`p = 6.09 × 10⁻⁵` across `5–20 mJ/cm²`; placebo null `p > 0.35`)**.
   - **Transverse bending, radial breathing, and torsional twist (`10–25 ps`):** `Δ|θ_bend|` oscillates at **`T = 10.0 ps` (`p = 6.4 × 10⁻⁴` at `10 mJ/cm²`)** and **`T = 13.5–14.0 ps` (`p = 5.1 × 10⁻⁵` side-on / `1.4 × 10⁻³` orientation-adjusted at `100 mJ/cm²`)**; `DeformableBipyramid` outperforms `UnclippedFiveFoldBipyramid` more strongly on `ON` than `OFF` shots across `99` runs (`Δscore = +1.41 × 10⁻³`, `p = 0.00195`, placebo `p = 0.14`); `Au 20-70` shows `+2.51°` torsional twist increase at `10 mJ/cm²` (`p = 0.0045`, `≥ 15 ps`: `+3.70°`).
2. **Regime II — Thermal Waist Swelling, Tip Blunting & Irreversible Spheroidization (`15 ps → 92.5 ns`, `20–200 mJ/cm²`):**
   - **`Au bipyramids 30-100` (`20 mJ/cm²`, `34` runs):** Progressive equatorial waist swelling (`Spearman ρ = +0.446, p = 0.0083`, `+0.40 nm` at `≥ 15 ps`, placebo `p = 0.70`), rising tip-to-waist ratio (`ρ = +0.359, p = 0.037`), and independent paired 3D `NeoEMC + ModePhaser` waist expansion of **`+3.13 nm` (`4–10 ps`)** and **`+3.65 nm` (`50–1000 ps`, `2.86×` disjoint `OFF` 3D null floor)** plus unconstrained 3D `IA` cross-sectional triaxiality increase (`Δe_eq = +0.0725`).
   - **`Au bipyramids 20-70` (`100–200 mJ/cm²`, `1 ps → 92.5 ns`):** Crossing the Gibbs–Thomson surface/tip melting threshold produces monotonic axial shortening (`ΔL_5f`: `ρ = −0.714, p = 0.00128`, `−2.36 nm` at `≥ 15 ps`; `ΔL_deform`: `−2.45 nm`), aspect-ratio collapse (`ρ = −0.639, p = 0.0057`), conical-to-ellipsoidal barrel rounding (`Δprofile_power = +0.075, p = 0.0068`, placebo `p = 0.58`), and `200 mJ/cm²` tip blunting (`end_ratio`: `ρ = +0.956, p = 0.0028`).

## SZ-16–Powered Methodological & 3D Reconstruction Refinements

Incorporating the sub-4 nm methodology developed in `SZ-16` (`analysis/representative_3d_reconstruction/`) upgrades every stage of the time-resolved pipeline:

1. **Full-Beamtime Far-Field Background Decoupling (`r = [620, 820]` px) & Shot-Noise-Calibrated Friedel Dimer Rejection:**
   - Measuring background at `r = [620, 820]` px (`sbr_far >= 10`) instead of `r = [360, 580]` px removes self-penalization of bright focal-center monomer hits (`22,000–55,000` core photons), rescuing **`435` (`Au 30-100`) + `342` (`Au 20-70`) = `777` high-SNR focal-center monomers** (`61.92 M` total coherent core photons and `1.13 M` outer high-$q$ coherent photons across `6,287` `Au 30-100` and `4,600` `Au 20-70` verified monomers).
   - Simultaneously, enforcing centrosymmetric Friedel pair correlation (`friedel_cc >= 0.80`, `friedel_asym <= 0.25 + 2.2 / sqrt(N_pair)`) revealed that **`46.2%` (`13,138 / 28,434`) of initial `Au 30-100` hits and `35.1%` (`6,625 / 18,853`) of initial `Au 20-70` hits** contained non-centrosymmetric dimer/multi-particle interference or structured background.
2. **GPU 8-Model Anisotropic 3D `D5h-UDPR` Scorer (`score_3d_template_worker.py`):**
   - Scores every Stage-1 candidate across all `25,680` `600-cell` orientations (`qdiv = 8`, `r = [31, 300]` px) against an 8-model perturbation stencil of `SZ-16`'s sub-4 nm `True-D5h Uniform-Density` volume, eliminating 1-chain MCMC local-minimum orientation scatter (`corr(cos_theta_z_3d, cz_5f) = 0.670`) and pentagon-apothem `cos 36°` bias (`median D_3d = 29.62 nm`, `IQR = 2.37 nm`).
   - **Sharpened Acoustic Phonon Eigenmodes:** Purifying to `SZ-16` monomers + global `cos_theta_z_3d` + `cos(2 phi_xy)` detector-slit debiasing boosts the `Au 30-100` (`20 mJ/cm²`) `T = 23.5–24.0 ps` extensional/tip-coupled mode to **`R² = 0.57, p_osc = 4.52 × 10⁻⁵`** (`OFF1 − OFF2` placebo `p_osc = 0.37`), the `Au 30-100` (`5 mJ/cm²`) `T = 14.0 ps` flexural bending mode to **`R² = 0.59, p_osc = 3.73 × 10⁻⁵`**, the `Au 20-70` (`20 mJ/cm²`) `T = 20.5 ps` non-rigid deformability mode to **`R² = 0.86, p_osc = 1.65 × 10⁻⁴`** (placebo `p_osc = 0.17`), and reveals a **model-free outer high-$q$ (`r = [250, 480]` px, $d = 7.0 \to 3.66\text{ nm}$) coherent contrast oscillation** at **`T = 15.5 ps` (`p_osc = 1.40 × 10⁻³`)**.
   - **High-Fluence (`100–200 mJ/cm²`) Ground-State $D_{5h}$ Departure:** On `Au 30-100` (`100 mJ/cm²`), empirical 3D ground-state fit residual `monomer_fit_resid` drops monotonically with delay (`ρ = −0.581, p = 0.0114`; Friedel-clean `ρ = −0.615, p = 0.0066`, placebo `p = 0.59`) while non-rigid 180-simplex `DeformableBipyramid` log-likelihood gain `Δ(score_def − score_5f)` rises significantly for `Δt ≥ 15 ps` (`+3.15 × 10⁻³, p = 0.0062`, placebo `p = 0.85`). On `Au 20-70`, `100 mJ/cm²` `ΔD_end,def` (`ρ = −0.783, p = 0.0074`, `−1.53 nm` at `≥ 15 ps`) and `200 mJ/cm²` empirical `ΔD_3d` (`ρ = −0.956, p = 0.0028`, `−0.87 nm` at `≥ 15 ps`) track progressive high-fluence reshaping.
3. **Paired Wide-$q$ (`483³`, `r = [31, 480]` px, $d_{\min} = 3.66\text{ nm}$) True-$D_{5h}$ Pentagonal Uniform-Density (`D5h-UDPR`) 3D Reconstructions (`submit_sz16_udpr_delay_recons.py` & `evaluate_sz16_udpr_delay_series.py`):**
   - Replaces positivity-only `385³` `ModePhaser` (`CV_core = 45.9%`, `4.12×` central beamstop spike, and artificial 10-fold cylindrical waist from $\mathbf{r} \mapsto -\mathbf{r}$ inversion) with `SZ-16` `RAAR + ER` eroded-core uniform-density phase retrieval without spatial inversion (**`CV_core = 0.51%–1.00%`, `center/core = 0.996–1.008`** across all 24 volumes).
   - Tightens the disjoint `OFF_A − OFF_B` 3D noise floor on `Au 30-100` from **`±6.21 nm → 0.00 nm` in `L_0.5`** (`±0.10 nm` on `Au 20-70`), **`±5.14 nm → ±0.40 nm` in `L_area` (`12.8×`)**, **`±1.28 nm → ±0.24 nm` in `D_waist` (`5.4×`)**, and **`±0.22° → ±0.10°` in `α_facet`**, while certifying **`3.75 nm` (`CC_1/2 = 0.143`) / `4.17–4.48 nm` (`CC* = 0.50`)** Gold-Standard Split-Half 3D resolution on the `50–1000 ps` delay window (`124` monomers/half).
   - Directly resolves the **5-sided pentagonal waist (`m_5,OFF = 8.6%–10.5%`, $a/R = 0.81\text{–}0.85$)** across delay: tracking `4–30 ps` acoustic axial contraction (`ΔL_0.5 = −3.79 / −3.81 nm`, `Δα_facet = +0.34° / +0.38°`), `50–1000 ps` waist & distal-tip swelling (`ΔD_waist = +0.42 nm`, `ΔD_eq,0.5 = +0.29 nm`, `ΔD_tipzone = +0.58 nm`, `Δα_facet = +0.40°`) **with preserved 5-fold pentagonal faceting (`m_5: 8.6% → 10.2%`)**, `100 mJ/cm²` axial shortening (`−3.46 / −3.77 nm`), and `Au 20-70` (`100–200 mJ/cm²`, `1–5 ps`) ultrafast Gibbs–Thomson pentagonal corner rounding (`m_5: 8.82% OFF → 4.32% ON`, `Δm_5 = −4.50%`).

## Reproducible Execution (`analysis/delay_shape_dynamics/`)

```bash
# 1. Baseline unclipped GPU MCMC suite + within-run statistics + baseline 385^3 3D series (Figures 1–4)
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/submit_mcmc_suite.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/analyze_mcmc_dynamics.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/run_cz_adjusted_analysis.py
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/submit_delay_3d_recons.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/evaluate_3d_delay_series.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/plot_delay_figures.py

# 2. SZ-16 refinement suite: far-field Stage-1 rescue, 8-model 3D GPU scoring, delta MCMC, & refined dynamics
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/submit_sz16_refinement_suite.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/analyze_sz16_refined_dynamics.py

# 3. 24 parallel 483^3 (d_min = 3.66 nm) True-D5h Uniform-Density 3D delay reconstructions + Split Halves (Figures 5–6)
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/submit_sz16_udpr_delay_recons.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/evaluate_sz16_udpr_delay_series.py --config configs/current.toml
PYTHONPATH=.:src .venv/bin/python analysis/delay_shape_dynamics/plot_sz16_refined_figures.py --config configs/current.toml

# 4. Run unit tests & compile graduate-level pedagogical & technical Typst study note
PYTHONPATH=.:src .venv/bin/pytest tests/test_delay_shape_dynamics.py -q
/home/szsdk/.local/bin/typst compile analysis/delay_shape_dynamics/delay_shape_dynamics_note.typ analysis/delay_shape_dynamics/delay_shape_dynamics_note.pdf
```
