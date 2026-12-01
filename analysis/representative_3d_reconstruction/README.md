# Representative 3D Diffraction Intensity Reconstruction (SZ-16)

Reproducible dataset selection, NeoEMC 3D reconstruction, gold-standard split-half validation, and scientific visualization for ground-state gold pentagonal bipyramid nanoparticles (`Au bipyramids 30-100`, European XFEL SPB/SFX beamtime `p010572`, 6.0 keV / $\lambda = 0.20664032\text{ nm}$).

## Overview of Findings

1. **Root causes of prior 3D EMC failures (`pattern_14354`, `pattern_55634`):**
   - **Monster-outlier Poisson MLE dominance & under-tempering:** Prior 80-iteration runs stopped at $\beta = 1.71 \times 10^{-4}$ while retaining aggregate/cluster hits up to $5.3 \times 10^6$ photons ($\sim 10^3\times$ median). In Poisson MLE, a single $3 \times 10^5$-photon aggregate carries the weight of $\sim 250$ single-particle frames and locks onto discrete orientations while normal $\sim 1,200$-photon single-particle hits remain spherically blurred ($\beta \Delta \ln L \ll 1$), imprinting stationary detector-gap shadow streaks onto a featureless sphere. Conversely, starting at $\beta = 0.03$ on `qdiv = 4` prematurely froze patterns onto $15^\circ$ quaternion spokes.
   - **Inner-$q$ truncation (`r_min = 80`):** Discarding $r \in [31, 80)$ removed the $21\text{--}23\times$ SNR coherent core containing the oblate central lobe and the first four longitudinal layer lines, while retaining $r \in [250, 400]$ ($>10,000$ pixels of $\text{SNR} < 0.3\times$ carrier-gas background).
   - **Morphological, pump-state, and orientation biases:** Prior selections mixed laser-pumped deformed/melted particles ($\sim 38\%$) with ground-state particles, included $22\text{--}31\%$ spherical synthesis byproducts ($D > 38\text{ nm}$), and suffered $17\text{--}22\times$ polar orientation pileup near $\cos\theta_z \to 1$. Selecting only the brightest patterns (`Strategy B`) worsens this via $I \propto V^2 \propto R^6$ bias ($46.8\%$ spherical/cluster contaminants, $58.5\times$ polar imbalance).

2. **Chosen Representative Dataset (`sz16_representative_stratified_1000`, Strategy D):**
   - **1,000 unpumped ground-state single-particle hits across 123 runs**, drawn from a debiased clean pool (`Strategy C`, 1,916 frames across 125 runs) with:
     - Coherent signal window $r \in [31, 250]$ native pixels (`580–18,000` photons; median `1,280` photons, `q10 = 662`, `max/median = 13.9×`), preserving moderate single-particle hits without brightness bias.
     - Direct background & SBR gates (`SBR ≥ 9`, median `21.4`; outer `bg_per_pix ≤ 0.036`) and shot-noise-calibrated Friedel centrosymmetry across 1,843 mutually unmasked pixel pairs (`friedel_cc ≥ 0.82`, median `0.970`).
     - Intensity- and detector-gap-debiased fit-quality residual (eliminating both the $r = 0.911$ score-brightness correlation and the AGIPD1M `|q_x| < 28` central-slit penalty on horizontal particles) plus canonical bipyramid homogeneity ($D = 29.57\text{ nm}$, IQR $3.53\text{ nm}$; $L = 79.34\text{ nm}$; $0.0\%$ $D > 38\text{ nm}$ spheres).
     - **Exact uniform $S^2$ polar orientation coverage** (`[200, 200, 200, 200, 200]` across $|\cos\theta_z| \in [0, 1]$, `1.00×` imbalance) stratified jointly across in-plane azimuth $\phi_{xy}$ and photon-count quartiles, partitioned into two disjoint 500-frame split halves.

3. **3D Reconstruction & Split-Half Validation:**
   - Reconstructed on `255³` grid (`r = [31, 250]`, `0.506` voxels per native pixel, `sym_type = "IA"` Friedel inversion only — **no rotational point-group symmetry imposed**), annealing $\beta: 5\times 10^{-4} \to 0.0731$ and `qdiv: 6 → 12` (`10,860 → 86,520` orientations).
   - **Independent Split-Half reproducibility (`Half-1 N=500, seed=101` vs `Half-2 N=500, seed=202`):** Spherical-mean-subtracted anisotropic correlation $\text{CC}_{\text{aniso}, 1/2} = 0.86\text{--}0.94$ ($\text{CC}^* = 0.92\text{--}0.97$) across $d = 51 \to 21\text{ nm}$, out-of-sample $\text{CC}^* > 0.50$ to **$d = 12.0\text{ nm}$ full-period ($6.0\text{ nm}$ half-period)**, and $\text{CC}_{\text{aniso}, 1/2} \ge 0.143$ to **$d = 8.5\text{ nm}$ full-period ($4.3\text{ nm}$ half-period)**.

4. **Five-Fold Bipyramid Symmetry Refinement (`ID5` / `ID5H`):**
   - Added positivity-preserving GPU trilinear symmetrization (`--sym-type {IA,IC5,ID5,ID5H}` and `--sym-burnin-iters 20` in `run_neoemc_3d.py`), avoiding negative-intensity undershoots from upstream CPU tricubic interpolation near sharp detector mask edges.
   - **`ID5` (`D5` pentagonal dihedral + Friedel inversion = 20 operations, $10\times$ photon-pooling multiplicity over `IA`; twist-safe)** boosts empirical local voxel SNR by **`5.6×` median** (`8.1×` for 40-fold `ID5H`), eliminates outer-shell zero-photon pinholes (`24.5% → 0.00%` for $q \ge 0.09\text{ nm}^{-1}$), and raises independent split-half $\text{CC}_{\text{aniso}, 1/2}$ from `0.816 → 0.983` at low $q$ and **`0.280 → 0.823` out-of-sample across $d = 16.2 \to 8.5\text{ nm}$** (`0.664` for post-hoc symmetrized `IA`, proving an additional `+0.160` iterative E-step orientation-sharpening gain — reaching `+0.32` to `+0.37` at $d = 9 \to 7.5\text{ nm}$). Full-dataset $\text{CC}^*(q)$ stays above `0.60` (`> 0.50` threshold) all the way to the **$d = 7.28\text{ nm}$ full-period ($3.64\text{ nm}$ half-period)** detector-window boundary.
   - Two-stage `IA → ID5` (`--sym-burnin-iters 20`) and `ab initio` `ID5` converge to the identical oblate bipyramid solution ($\text{CC} = 0.9984$), while split-half testing of the weak equatorial $m=10$ azimuthal harmonic ($\text{CC}_{m=10, 1/2} = -0.135$) confirms that meridional layer lines, subsidiary rings, and $\pm 20.5^\circ$ pyramidal facet cones are genuinely resolved whereas fine 10-fold equatorial petals remain limited by $N=1,000$ photon statistics and $3.5\text{ nm}$ size polydispersity.

5. **Wide-$q$ Exploration & Resolution-Matched `ID5` Reconstruction (`r = [31, 375]`, `385³` Grid, $d_{\min} = 4.67\text{ nm}$):**
   - First probed the full circular detector field `r = [31, 450]` (`25,016` bin4 pixels, `461³`, $d_{\min} = 3.89\text{ nm}$), anchoring per-frame fluences (`--lock-selection-fluence`) to the high-SBR particle core and separating fluence-proportional coherent scattering ($\partial(I W)/\partial W$) from the $\sim 0.013\text{ ph/px}$ stationary carrier-gas background numerator. Independent 500-vs-500 split-half validation located the physical resolution limit at **$\text{CC}^* = 0.50 \implies d = 4.99\text{ nm}$ full-period ($2.50\text{ nm}$ half-period; $q = 0.200\text{ nm}^{-1}$)** and $\text{CC}_{1/2} = 0.143 \implies d = 4.01\text{ nm}$.
   - Then reconstructed natively in a **resolution-matched window just outside the $\text{CC}^* = 0.50$ ring**: **`r = [31, 375]` (`17,094` bin4 pixels) on a `385 × 385 × 385` grid** ($\Delta q = 0.00112\text{ nm}^{-1}$, $q_{\max} = 0.2140\text{ nm}^{-1}$, full-period $d_{\min} = 4.67\text{ nm}$), avoiding the ~8,000 pure-gas-background pixels at $r > 375\text{ px}$, further sharpening E-step orientation posteriors (`anisoCV = 3.45` vs `3.39`), cutting the HDF5 volume footprint in half, and packaging the final shareable deliverable in `share_bipyramid_id5_3d_recon/`.

6. **Phase-Retrieval-Assisted `ID5` Reconstruction (`ModePhaser` + Compact Patterson Support, `pr_optq375`):**
   - Adapted the GPU phase-retrieval-assisted EMC methodology from `Phaser/` (`ModePhaser` `DM + ER` shrinkwrap + shell-power-preserving confidence/trust proximal blending from `adaptive_regularization_study`) into `pr_assist.py` and `run_neoemc_3d.py --pr-assist`:
     - **Carrier-gas separation & missing-wedge weighting:** Separates coherent bipyramid scattering from the isotropic `~0.013 ph/px` carrier-gas floor (including a spherical-shell fallback along the polar $q_\parallel$ axis) while preserving the smooth Poisson gas rate during intermediate E-steps.
     - **Bessel/Guinier DC guard & peak-recentered `ModePhaser`:** Guards $I(\mathbf{0})/I_{\text{eq}}(r_{\min}) \in [1.35, 1.95]$ during the initial 70% of phasing steps and shifts the smoothed density maximum onto `(c, c, c)` before $D_5 + \mathcal{I}$ symmetrization (`1,500` real-space support voxels at `2.33 nm/vox`), preventing periodic split-dimer twin traps and recovering a connected centered gold bipyramid ($D \approx 27.4\text{ nm}$, $L \approx 67.6\text{ nm}$ core body) plus seamless central beamstop inpainting ($I(\mathbf{0}) = 87.8\text{ ph}$).
     - **Shell-power-preserving proximal blend + Patterson support filter:** Matches radial shell power on measured shells, blends with coverage/discrepancy trust control (`eff_alpha = 0.220`), and filters out-of-band 3D autocorrelation shot noise outside the maximum physical bipyramid chord.
   - **Quantitative gains over unassisted `optq375` `ID5` (`34/34` spherical shells improved):**
     - Boosts local 3D voxel SNR by an additional **`11.8×` median** on top of 20-fold `ID5` symmetry and sharpens E-step orientation contrast (`anisoCV = 3.54` vs `3.45`).
     - Lifts independent 500-vs-500 **3D voxel-by-voxel** split-half correlation across $q \ge 0.12\text{ nm}^{-1}$ ($d = 8.3 \to 4.9\text{ nm}$) by **`3.95×`** (`0.177 → 0.697` mean; `+0.670` peak gain at $d = 6.25\text{ nm}$ where `0.142 → 0.812`), reaching **$\text{CC}_{\text{voxel}, 1/2} = 0.383$ ($\text{CC}^* = 0.553 > 0.50$)** right at the $d = 4.89\text{ nm}$ outer shell (vs `0.043` / `0.083` unassisted).

7. **3D Bayesian Expanded Single-Particle Selection (`N = 3,158`, `18.83M` Photons) & Wider-$q$ Sub-4 nm Reconstruction (`r = [31, 480]`, `483³`, $d_{\min} = 3.66\text{ nm}$):**
   - Built a 5-model GPU 3D Poisson log-likelihood classifier (`select_highres_dataset.py`) scanning all `97,337` pulse-resolved unpumped hits against scaled 3D bipyramid templates (`D = 25.2, 29.6, 34.3, 42.0 nm`) + an isotropic shell null:
     - Decouples far-field carrier-gas background at `r = [620, 820]` px so bright focal-center monomer hits (`ph` up to `55,000`, $>40\times$ below AGIPD saturation) are never self-penalized by coherent diffraction in `r = [350, 500]` px, while dropping `< 700 ph` beam-halo hits that inject pure gas noise at high $q$.
     - Rescues **`921` canonical `~29.7 nm` bipyramids** where 1-chain parametric MCMC confused the pentagon apothem ($29.6\cos 36^\circ = 23.9\text{ nm}$) with the circumdiameter, while rejecting all `40–43 nm` isotropic spherical synthesis byproducts (`0.0%` $D > 38\text{ nm}$ spheres).
     - Expands the clean monomer dataset **`3.16×` (`1,000 → 3,158` frames across `125` runs)** and boosts total coherent photon budget **`5.51×` (`3.41M → 18.83M` core photons; `3.44×–3.84×` outer high-$q$ photons)** with natural `2.2×` photon balance across all 5 polar tilt quintiles.
   - Reconstructed out to **`r = [31, 480]` px (`29,120` bin4 pixels) on a `483 × 483 × 483` grid** ($q_{\max} = 0.2733\text{ nm}^{-1}$, full-period **$d_{\min} = 3.66\text{ nm}$ / $1.83\text{ nm}$ half-period**, real-space $\Delta x = 1.826\text{ nm/vox}$):
     - **Pure pattern-selection resolution gain (Unassisted `ID5`):** Meridional $\text{CC}^* = 0.50$ advances from **$4.99\text{ nm} \to 4.55\text{ nm}$** and $\text{CC}_{1/2} = 0.143$ advances from **$4.01\text{ nm} \to 3.80\text{ nm}$** ($1.90\text{ nm}$ half-period); 3D voxel $\text{CC}^* = 0.50$ advances from $7.40\text{ nm} \to 6.59\text{ nm}$.
     - **Combined selection + Phase-Retrieval-Assist (`PR-ID5` on `483³`):** Meridional $\text{CC}^*$ stays above `0.50` (`0.553`, $\text{CC}_{1/2} = 0.382$) **all the way to $d = 3.75\text{ nm}$ ($1.88\text{ nm}$ half-period)**; 3D voxel-by-voxel $\text{CC}^* = 0.50$ reaches **$4.73\text{ nm}$** and **3D voxel $\text{CC}_{1/2} = 0.143$ reaches $4.03\text{ nm}$ ($2.01\text{ nm}$ half-period)** with **`24.1×` median additional voxel SNR gain**, seamless $I(\mathbf{0}) = 99.3\text{ ph}$ beamstop inpainting, and `1.83 nm/vox` 3D real-space density ($27.4\text{ nm} \times 63.9\text{ nm}$).

8. **Uniform Real-Space Density Constraint (`UD-PR-ID5`, `--pr-uniform-density` on `483³`, $d_{\min} = 3.66\text{ nm}$):**
   - **Physical motivation & algorithm:** At $6.0\text{ keV}$ ($d_{\min} = 3.66\text{ nm}$), a gold pentagonal bipyramid has uniform bulk electron density $\rho(\mathbf{r}) = \rho_{\text{Au}}$ inside its faceted interior. Under positivity-only phase retrieval (`DM + ER`), the ~15,800 unmeasured low-$q$ voxels inside the central beamstop sphere ($r < 31\text{ px}$, $q < 0.0177\text{ nm}^{-1}$) admit low-frequency "loose modes" — producing a `2.73×` (`3.38×` all-support) central spike at `(0, 0, 0)` and `0.16×` mid-body hollowing (`CV_core = 19.45%`).
   - Added `--pr-uniform-density` to `pr_assist.py` / `run_neoemc_3d.py`: partitions the Shrinkwrap support $S$ (`2,919` voxels $= 17,765\text{ nm}^3$) via 18-connected binary erosion into an **interior bulk core** $S_{\text{core}}$ (`1,661` voxels $= 10,109\text{ nm}^3$) and a **1-voxel partial-volume faceted skin** $\partial S = S \setminus S_{\text{core}}$ (`1,258` voxels), enforcing soft-clamped flat-top homogeneity $\rho \to \rho_0$ on $S_{\text{core}}$ and $[0, (1+\delta)\rho_0]$ upper-bounded partial occupancy on $\partial S$ via Luke `RAAR` ($\beta = 0.87$) + `ER` + Fourier-probe $D_{5h}$ Shrinkwrap + center-of-mass recentering.
   - **Real-space & reciprocal-space gains (`N = 3,158`, `483³` Gold-Standard Split Halves):**
     - **Real-space homogeneity:** Interior bulk density variation drops **`28×` (`CV_core: 19.45% → 0.70%`, `p05–p95 = [0.978, 1.004] × ρ_bulk`)**, eliminating both the `2.73×` central spike (`→ 1.004×`) and mid-body trough while raising independent split-half 3D real-space density correlation **$\text{CC}(\rho_1, \rho_2): 0.9898 \to \mathbf{0.9971}$** and solving $I(\mathbf{0}) = 101.25\text{ ph}$ self-consistently without any Guinier DC clamp.
     - **Reciprocal-space sub-4 nm resolution jump:** Direct **3D voxel-by-voxel $\text{CC}^* = 0.50$ advances from $4.73\text{ nm} \to \mathbf{3.89\text{ nm}}$ ($1.95\text{ nm}$ half-period)**, **3D voxel $\text{CC}_{1/2}$ remains $\ge 0.309$ (`> 2×` the `0.143` cutoff) all the way to the outer $d = 3.75\text{ nm}$ ($1.88\text{ nm}$ half-period) shell** (where outer 3D voxel $\text{CC}^*$ jumps **`7.3×` from `0.079 → 0.579`**), and outer-shell meridional $\text{CC}^*$ jumps from **`0.553 → 0.835`** ($\text{CC}_{1/2} = 0.717$).

9. **True-$D_{5h}$ Equatorial Pentagon Fix & Multi-Sample Ground-State 3D Reconstructions (`Au bipyramids 20-70`, `Au bipyramids 30-100`, & `Au-Pd core-shell nanorods`):**
   - **True-$D_{5h}$ real-space symmetry (`fig12`–`fig13`):** Removed 3D spatial inversion $\mathbf{r} \mapsto -\mathbf{r}$ from real-space `ModePhaser` symmetrization (`D5 + z -> -z` only), sharpening the real-space pentagonal waist on `Au bipyramids 30-100` (`N = 3,158`) to **`m = 5 = 8.32%`** (`D_vertex = 25.45 nm`, `D_apothem = 20.59 nm`, `a/R = 0.809 = cos 36°`, `L_0.5 = 62.64 nm`, `CV_core = 0.65%`, 3D voxel `CC* = 0.50 @ 4.01 nm`, `CC_1/2 = 0.143 @ 3.75 nm`).
   - **Companion smaller bipyramid sample (`Au bipyramids 20-70`, `runs 24–152`, `N = 2,204`, `13.92M` photons, `fig14` & `share_bipyramid_20_70_id5_3d_recon/`):** Applied the identical `483³` (`d_min = 3.66 nm`) `IA → ID5` + True-$D_{5h}$ uniform-density pipeline, recovering **`D_vertex = 21.13 nm × L_0.5 = 45.37 nm`** (`CV_core = 0.33%`, split-half `CC(ρ₁, ρ₂) = 0.9970`, 3D voxel `CC* = 0.914` at `3.75 nm`).
   - **Larger core–shell nanorod/cuboid sample (`Au-Pd core-shell nanorods`, `runs 301–395`, `N = 3,052`, `42.54M` photons, `fig15` & `share_aupd_nanorod_3d_recon/`):** Unconstrained `IA` discovery revealed `{100}` 4-fold rectangular cuboid streaks (`m = 4 = 9.22%`, `m = 5 = 0.00%`); two-stage `IA → ID4H` coupled with two-level core–shell density bounds (`[0.64, 1.08] ρ_Au`) resolved a **`45.5 nm × 49.7 nm`** (`64,140 nm³`, `4.7×` larger volume than `30-100`) `Au@Pd` nanocuboid with a higher-$Z$ `Au` core (`1.00`) inside a lower-$Z$ `Pd` shell (`~0.67 = ρ_e(Pd)/ρ_e(Au)`), achieving 3D voxel `CC* = 0.50 @ 4.21 nm` (`CC_1/2 = 0.143 @ 3.75 nm`, split-half `CC(ρ₁, ρ₂) = 0.9739`).

## Reproducible Execution

From `/gpfs/exfel/u/scratch/SPB/202601/p010572/szsdk/XFEL10572`:

```bash
# 1. Select datasets & export comparison audit tables
.venv/bin/python analysis/representative_3d_reconstruction/select_dataset.py \
  --config configs/current.toml --per-cz-bin 200 --seed 20261118

# 2. Submit parallel Slurm GPU NeoEMC 3D reconstructions (Unconstrained IA + Split Halves + Controls)
.venv/bin/python analysis/representative_3d_reconstruction/submit_reconstructions.py \
  --config configs/current.toml

# 3. Generate dataset selection & pattern gallery figures
.venv/bin/python analysis/representative_3d_reconstruction/plot_selection_figures.py \
  --config configs/current.toml

# 4. Align principal axes, compute Split-Half FSC / CC_aniso, and render IA 2D/3D visualizations
.venv/bin/python analysis/representative_3d_reconstruction/evaluate_and_visualize.py \
  --config configs/current.toml

# 5. Submit five-fold symmetric GPU reconstructions (Two-Stage IA->ID5, Split Halves, Ab Initio ID5, IA->ID5H)
.venv/bin/python analysis/representative_3d_reconstruction/submit_fivefold_reconstructions.py \
  --config configs/current.toml

# 6. Evaluate five-fold SNR / Split-Half FSC gains (IA vs Post-Hoc ID5 vs Iterative ID5) & render Fig 5–6
PYTHONPATH=src:analysis/representative_3d_reconstruction .venv/bin/python \
  analysis/representative_3d_reconstruction/evaluate_fivefold_symmetry.py --config configs/current.toml

# 7. Submit resolution-matched wide-q (r=[31, 375], 385^3, d_min=4.67 nm) ID5 reconstructions + Split Halves
PYTHONPATH=src .venv/bin/python \
  analysis/representative_3d_reconstruction/submit_wideq_reconstructions.py \
  --config configs/current.toml --rmax 375.0 --grid-extent 385 --qdiv-max 12 --qdiv-interval 9 --tag optq375 --skip-freefl

# 8. Evaluate Split-Half resolution, render Fig 8, and update share_bipyramid_id5_3d_recon/
PYTHONPATH=src:analysis/representative_3d_reconstruction .venv/bin/python \
  analysis/representative_3d_reconstruction/evaluate_wideq_and_update_package.py --config configs/current.toml --tag optq375

# 9. Submit Phase-Retrieval-Assisted ID5 GPU reconstructions (ModePhaser + Patterson, 385^3) + Split Halves
PYTHONPATH=src .venv/bin/python \
  analysis/representative_3d_reconstruction/submit_wideq_reconstructions.py \
  --config configs/current.toml --rmax 375.0 --grid-extent 385 --qdiv-max 12 --qdiv-interval 9 \
  --tag pr_optq375 --skip-freefl --pr-assist --pr-num-support 1500 --pr-strength 0.22

# 10. Evaluate PR-assisted 3D voxel Split-Half gains, render Fig 9, and update share_bipyramid_id5_3d_recon/
PYTHONPATH=src:analysis/representative_3d_reconstruction .venv/bin/python \
  analysis/representative_3d_reconstruction/evaluate_pr_assist.py --config configs/current.toml

# 11. Run GPU 5-model 3D Bayesian pattern selection across all 97,337 unpumped hits (N=3,158 + Split Halves)
srun --partition=upex,allgpu --constraint="GPU,A100|V100" --ntasks=1 --cpus-per-task=8 --mem=64G --time=00:15:00 \
  bash -c 'source /etc/profile.d/modules.sh && module load maxwell openmpi/5.0.3 && PYTHONPATH=src:analysis/representative_3d_reconstruction .venv/bin/python analysis/representative_3d_reconstruction/select_highres_dataset.py --config configs/current.toml'

# 12. Submit 6 parallel wider-q (r=[31, 480], 483^3, d_min=3.66 nm) Unassisted & PR-Assisted ID5 GPU jobs
PYTHONPATH=src .venv/bin/python \
  analysis/representative_3d_reconstruction/submit_highres_reconstructions.py --config configs/current.toml

# 13. Evaluate high-resolution Split-Half gains, render Fig 10, and update share_bipyramid_id5_3d_recon/
PYTHONPATH=src:analysis/representative_3d_reconstruction .venv/bin/python \
  analysis/representative_3d_reconstruction/evaluate_highres_and_update_package.py --config configs/current.toml

# 14. Submit 3 parallel Uniform-Density Phase-Retrieval-Assisted (UD-PR-ID5) 483^3 GPU jobs (Full + Split Halves)
PYTHONPATH=src .venv/bin/python \
  analysis/representative_3d_reconstruction/submit_uniform_density_reconstructions.py --config configs/current.toml

# 15. Evaluate uniform-density real-space & reciprocal-space gains, render Fig 11, and update share_bipyramid_id5_3d_recon/
PYTHONPATH=src:analysis/representative_3d_reconstruction .venv/bin/python \
  analysis/representative_3d_reconstruction/evaluate_uniform_density_and_update_package.py --config configs/current.toml
```

## Key Output Artifacts

- **3D Intensity Volumes & Telemetry** (`/gpfs/exfel/u/scratch/SPB/202601/p010572/reconstruction/neoemc_3d/`):
  - `sz16_representative_stratified_1000/reconstruction.h5` & `reconstruction_canonical_aligned.h5` (`IA` baseline)
  - `sz16_rep1000_ia_to_id5/reconstruction.h5` (**recommended two-stage `IA → ID5` 20-fold volume**, symmetry axis on array axis 2)
  - `sz16_half1_ia_to_id5/reconstruction.h5`, `sz16_half2_ia_to_id5/reconstruction.h5` (independent 500-frame `IA → ID5` split halves)
  - `sz16_rep1000_id5_abinitio/reconstruction.h5` (`ab initio` `ID5` control), `sz16_rep1000_ia_to_id5h/reconstruction.h5` (`IA → ID5H` 40-fold volume)
  - `sz16_representative_half1_500/`, `sz16_representative_half2_500/`, `sz16_clean_unstratified_1916/`, `sz16_control_brightest_1000/`
- **Tables & Scientific Figures** (`analysis/representative_3d_reconstruction/outputs/`):
  - `selection_comparison_summary.csv`, `split_half_fsc_metrics.csv`, `validation_summary.json`
  - `split_half_fsc_id5_metrics.csv`, `fsc_comparison_ia_vs_id5.csv`, `fivefold_symmetry_summary.json`
  - `fig1_dataset_selection_and_strategies.png`
  - `fig2_representative_diffraction_gallery.png`
  - `fig3_convergence_and_validation.png`
  - `fig4_3d_reciprocal_space_visualization.png`
  - `fig5_fivefold_snr_and_fsc_comparison.png`
  - `fig6_fivefold_3d_slices_and_isosurfaces.png`
