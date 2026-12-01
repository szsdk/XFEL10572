# Gold-sample 2D EMC at SPB, proposal p010572

All 890,138 indexed gold hits received a winning model and a finite model-derived coordinate in each of two generations. Each sample has an independent registry. IDs and t-SNE axes have meaning only within that sample. All 22 candidate models won frames in each final registry.

| Sample key | Exact run label | Runs | Assigned | Largest population | Pump-on/off distance, pooled → same run weights |
| --- | --- | ---: | ---: | ---: | ---: |
| bp20 | Au bipyramids 20-70 | 118 | 94,060 | 10.1% | 1.77% → 2.39% |
| bp30 | Au bipyramids 30-100 | 128 | 155,973 | 13.7% | 1.56% → 0.87% |
| rods | Au-Pd core-shell nanorods | 87 | 432,696 | 17.1% | 2.03% → 0.54% |
| spheres | Au spheres | 49 | 207,409 | 14.6% | 1.75% → 1.80% |

The distance is half the sum of absolute differences between the pump-on and pump-off model fractions. The standardized comparison uses runs containing both states and weights each run by its combined number of labeled hits. The change for nanorods shows sensitivity to the acquisition mix. No single run supplied more than 4.6% of any occupied production model. Median photons inside the mask vary substantially by model, from 200 to 11,908 for nanorods alone. A pattern inherits its winner's position, so each map has 22 possible positions. Physical morphology, pump effects and kinetics require independent validation, including checks within fluence/delay and against brightness. This exploratory classification used one seed schedule and has no convergence or uncertainty estimate.

## Inputs and selection

The beamtime prefix is `/gpfs/exfel/u/scratch/SPB/202601/p010572`. The maintained `spb_pipeline.db` interface came from `szsdk/XFEL10572`, revision `02245f26`. `prepare.py` joins exact run labels from `vds/run_sample_info.parquet`, the full `emc/db.parquet` index and per-run hit rows from `vds/rNNNN_proc.parquet`. It checks every canonical ID against `(train_id << 12) | pulse_id`, contiguous local rows and each bin4 file header. The GPU source also checks shuffled rows across its selection directly against the corresponding run file and masks both detector and photon columns with the same Boolean array.

Pump, delay and fluence were pooled within each sample for unsupervised fitting. Pulse-level pump state comes from the frame metadata. The condition tables retain nulls. Unknown pump state counts were 0, 9, 6,805 and 5,853 in table order. Polystyrene, silver and all other sample labels were excluded. The zero-photon exclusion inside the mask removed zero gold hits. Full sorted run lists, counts by condition, pulse energies, metadata and local IDs are in the downloadable datasets.

The corrected `geom/det_260626_v3_bin4.h5` contains 65,536 aligned pixels. Mask value zero and native 3D coordinate norm ≤350 retain 14,850 pixels. We measured counts inside 250, inside 350 and over all good pixels for every frame. The 350 support retains 93.9–94.5% of aggregate good-pixel photons across cohorts. The fifth percentile of per-frame retention is only 34.8–35.6%, so the analysis can miss wide-angle distinctions in weaker frames. This supports a common bright-core comparison. Its optimum for resolving subtle features remains open.

The source projects the masked detector once with `pixel_space="real"` and checks that EMCClassify's subsequent default projection is idempotent. The usable radii are 6.22–70.04 projected pixels on a 143 × 143 model grid. The CLCC interval of 8–65 is contained within that support.

## Fit, score and validate

The production workflow uses the locked EMCClassify reconstruction, registry validation, likelihood, neighborhood selection and CLCC interfaces directly. Each sample starts with a seeded draw of 8,192 distinct hits, split into four disjoint shards of 2,048, four models per shard. Every selected hit is scored against all 16 initial models in batches of at most 4,096 frames. The second generation trains three models in each of two 2,048-hit t-SNE neighborhoods with jitter sigma 0.5. Every frame is scored against all six new models and the best competes with the previous winner. Model IDs are 0–15 then 16–21. Cumulative runner-up gaps describe the candidates saved for that merge.

Each fit runs 50 iterations on integer photons using the worker's Poisson model, fitted mean-one fluence updates, initial beta 0.001 and the installed annealing schedule. The in-plane grid starts at 260 angles and grows by two per iteration. Scoring uses 367 angles, beta 1 and per-model fluence scaling. The base seed is 333 with offsets of 1009 per generation and 23 per shard. CLCC uses 56 radial samples, 100 angular samples and the important models covering 90% of hits, with a minimum of two. t-SNE uses seed 333 and perplexity min(30, (finite models − 1)/3).

Before production, the validation used 512 pump-on and 512 pump-off hits from run 245 at nominal 20 mJ/cm² and 5 ps. It used two 512-frame shards with three models each, then one 512-frame neighborhood with two models and 12 iterations per fit. First job 26066154 failed after all three retry seeds produced unsupported-pixel NaNs. NeoEMC explicitly marks zero interpolation weight as NaN. The adapter now preserves the native model under `iterNNNN/native/`, requires finite intensity throughout the measured radial annulus, rejects infinity and negative intensity, then encodes unsupported NaNs as zero for the registry. EMCClassify's finite and ≥80% nonzero disk checks run on these arrays. The repeated control, job 26066157, passed for all eight cumulative models and 1,024 frames. Its balanced pump-on/off model fractions differed by a total variation of 5.27%.

Both generations passed checks for the exact expected model IDs, native/registered shape, assignment ID equality, finite winning scores, finite nonconstant CLCC features and model coordinates, and row-by-row equality of pattern coordinates to their winning model's coordinates. The viewer was run headlessly on real data. The four portable datasets were independently extracted, loaded and checked for metadata coverage, ROI membership and export identity. Browser interaction was not exercised.

## Reproduce on Maxwell

Use the attached local project's locked uv environment. The tracked baseline has the same tree as the source project's commit `79e4ce5`. The lock pins the SSH EMCClassify dependency at `0d6e194c` with GPU and viewer extras. Exact installed versions and Git resolutions are in `environment.txt`. From the task checkout root, with the shared assets and project environment linked, run:

```bash
source runtime/tsne_2d_emc/env.sh
.venv/bin/python runtime/tsne_2d_emc/prepare.py
env -u TMPDIR sbatch --job-name=cni137-control runtime/tsne_2d_emc/job.sh control
```

Check the control log for both verified generations before the four separate submissions:

```bash
for sample in bp20 bp30 rods spheres; do
    env -u TMPDIR sbatch --job-name="cni137-$sample" runtime/tsne_2d_emc/job.sh "$sample"
done
```

The recorded H200 jobs were 26066235–26066238 respectively. Exit states and nodes are in `slurm.psv`. Each execution has its own `assets/results/tsne_2d_emc/<sample>/job-<id>/` directory. Slurm logs are one level above the sample directories. Shared assets resolve to the beamtime's `szsdk/env/assets`. The selection, both generations of sorted registries, native models, training IDs, likelihood shards, winning assignments and HDF5 embeddings are retained there. Generate the figures, condition tables and portable datasets from the recorded jobs with:

```bash
.venv/bin/python runtime/tsne_2d_emc/report.py
```

Pass `--jobs CONTROL BP20 BP30 RODS SPHERES` with the five new job IDs to regenerate the report after another run. Report generation updates the comparison artifacts in the results directory.

## Inspect the results

The PDF has a control page and one page per sample. Each shows the model embedding colored by pump-on fraction, full occupancy, and the four most populated model images. Each sample archive includes both registry generations, both model and pattern embeddings, assignments, frame metadata, the condition-by-model table and a model summary. For example, from the project root:

```bash
source runtime/tsne_2d_emc/env.sh
.venv/bin/marimo run runtime/tsne_2d_emc/viewer.py -- \
    --workflow-root assets/results/tsne_2d_emc/bp30/job-26066236 --filter pump_laser_on
```

For downloaded artifacts, extract the selected viewer archive under `assets/` and pass its extracted sample folder as `--workflow-root`. The same option accepts the control. Use the run, pump, fluence and delay controls together, or add another selection-table column with `--filter COLUMN`. Browsing models and assignments only requires the archive and viewer environment. Measured frame previews use the original beamtime files.

## Input fingerprints

| File | SHA-256 |
| --- | --- |
| v3 bin4 geometry | d8ab2bf8eed39a6c070810e00e80d8d2657547e98c181cea7f940eb77ab211ed |
| EMC index | d8e7a7257052f058a1f12c10aa1d3fcb768588a4313215f18ee11f95029a8dbd |
| Run metadata | a2a50e721232a8c83273ababb321ed8d5007c9a8cb0506e01cc1053af8201b2d |
| uv.lock | 388aeab8fa78e0ed57109ff79c231694d1856e3ff3e56e3976ea9fc7cb1d3516 |

For the expanded five-generation study, see [the interactive viewer guide](VIEWER.md).
