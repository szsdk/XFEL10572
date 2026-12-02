# XFEL10572 reconstruction with sample-union masks

The shared result directory is `assets/results/tsne_2d_emc/cleanup-v2-r40-400/`. All paths below assume the project root and its shared `assets` and project uv environment links. The original CNI-137 classes are in the sibling `expanded-r40-400/` directory. CNI-146 revision `387aa1ccca84ca42e30d1f13918c556f2d79bc92` provides the sample-level adapter. The frozen manifest is `assets/results/bin4_cleanup/v2/release.json`, SHA-256 `20e0154447d07959faec3a846fa2f2f97348612115f686d3e518b1235b2454d9`. The expanded algorithm follows CNI-137 revision `be315bd`; the viewer extends CNI-142 revision `7d32779`. EMCClassify is the Git dependency at `0d6e194cfb005e30edd802c0ca6d8f9093e645ea` in the project uv.lock.

## Inputs and coverage

`prepare.py` verifies both indexes, the native and coarse detector files and selection for each sample, every selected bin4 EMC and run-local metadata source, and the sample-wise equality of all metadata against the frozen coverage table. `inputs.json` contains the checked fingerprints. All 897,891 frame IDs across 396 runs match both reviewed indexes. All 4,035 pulse-528 hits are included. Each sample has one fingerprint-checked detector across all observed pulse positions. The output selection and detector link to the approved version. Check `coverage.csv` for the actual run, pulse, frame and worker-column counts.

Use `clean_photons_40_400` for per-frame brightness. `photons_40_400` and `photons_all_good` are pre-cleanup counts retained as comparison metadata. Both EMC and scoring compute fluence from the actual masked photon array. The worker applies identical native row selection to the pattern columns, coordinates and corrections, then projects the selected detector to real-pixel coordinates. Valid native radii are 40 through 400 inclusive. CLCC evaluates projected radii 10 through 79. The reconstruction kernel and score use the same masked detector at every stage. Masked sites carry zero likelihood exposure.

| Sample | Frames | Measured pixels per frame | Annular recorded photon loss |
|---|---:|---:|---:|
| bp20 | 94,060 | 19,146 | 2.016% |
| bp30 | 155,973 | 18,942 | 2.568% |
| rods | 432,696 | 18,886 | 3.774% |
| spheres | 207,409 | 19,050 | 2.943% |
| polystyrene | 519 | 19,524 | 0% |
| agbe | 2,196 | 19,524 | 0% |
| agcube | 5,038 | 19,507 | 0.104% |

Each control is smaller than one 8,000-frame follow-up neighborhood. We measured its own complete radial scattering profile instead. `<control>/radial_by_run.csv` gives counts and retained pixel-frame exposure in 4-unit bins. `control-profiles.png` plots the pooled counts divided by pooled exposure. All frame totals were checked directly against the approved post-mask total. These are measured photon densities without fluence or geometrical correction. Silver nanocube has one run. The two other controls cover six polystyrene and seven silver behenate runs.

## Execution

To reproduce separately, use a fresh shared project assets tree for the outputs. Link `bin4_cleanup`, `run_resolution`, and the old `expanded-r40-400` baseline into that tree in their project-relative locations. The verified provenance includes absolute beamtime source locations. Preparation refuses to overwrite a sealed input manifest. Existing runs resume at the first unsubmitted stage using the job journal.

```bash
source runtime/tsne_2d_emc/env.sh
study=runtime/tsne_2d_emc/cleanup_v2
result=$(realpath -m assets/results/tsne_2d_emc/cleanup-v2-r40-400)
.venv/bin/python "$study/prepare.py"
MPLBACKEND=Agg .venv/bin/python "$study/controls.py"
for sample in bp20 bp30 rods spheres; do
    env -u TMPDIR sbatch --job-name="c148-$sample-pilot" --output="$result/%x-%j.log" "$study/job.sh" "$sample" pilot 0
done
# Once the four pilot summaries and Slurm exit codes have been checked
.venv/bin/python "$study/submit.py"
```

All four pilots completed with 8/8 registered and occupied models on 1,024 held-out hits each. The complete first G0 training shard per gold sample was excluded from its evaluation set. We checked detector projection, unchanged corrections, photon column order, held-out frame IDs, direct photon totals, scores and inherited model coordinates. Pilot Slurm IDs and source revision are in `pilot-jobs.txt`.

The production journal `jobs.jsonl` contains the exact 96 commands, Slurm IDs, predecessors and immutable code snapshot. Each fit/score array has eight lanes and a two-node concurrency cap per sample. Each lane uses one H200 node, 4 requested CPUs, 48 GiB and a six-hour limit on upex. Logs include the array and lane IDs. Seed 333 is offset by 1,009 per generation and 23 per fit shard. The initial 32 disjoint run-ordered shards reproduce the baseline frame lists exactly. Later generations use 128 neighborhoods of 8,000 distinct frames, sigma 0.5. Eighty iterations produce eight models per initial fit or four per later fit. Each batch scores up to 2,048 frames against all newly registered models, using 367 orientations and beta 1. Both preceding best candidates participate in the cumulative merge. Attempted cumulative counts are 256, 768, 1,280, 1,792 and 2,304.

Inspect Slurm accounting and logs when resuming. For a failed lane, rerun its recorded command with just the affected array index after resolving the error. Restore any cancelled descendants in dependency order, replacing old dependency IDs with successful recovery job IDs. Append replacement commands, IDs and outcomes to a separate recovery journal. Replaying a fit/score lane writes the same shard or score batch names. Preserve earlier native attempts before a recovery that changes code or inputs.

```bash
ids=$(jq -rs 'map(.job) | join(",")' "$result/jobs.jsonl")
sacct -X -j "$ids" -P -o JobID,JobName,State,ExitCode,Elapsed
```

## Verification and viewing

After all four final embeddings, `finish.sh` runs the matched-frame comparison and output verification. Each generation's registry is `<sample>/model_registry/iterNNNN.parquet`. The corresponding `iterNNNN/` contains the attempted-model quality tables, occupancy including zero assignments, all canonical winners and runners-up in `max_loglikeli.parquet`, and `loglikeli/cl.h5` with CLCC features and model/frame embeddings. `matched_classes.parquet` gives the cross-tabulation of both partitions on matched frames. Model IDs are local to the workflow and sample. The adjusted Rand index in `generation-comparison.csv` compares partitions independently of those labels.

G4 `matched-averages.pdf` pairs each of the three most occupied baseline classes with its largest overlapping cleaned class. Both images use projected radii 10–79, each divided by its own mean on that annulus. Each pair shares a power-0.3 scale and pooled 99.5th-percentile clipping. In-plane orientations remain arbitrary. The peak residual in `representatives.csv` is the maximum above a 3×3 local median at radii 12–77 on this normalized scale. It measures localized contrast, which includes real diffraction features. The measured-data isolated peak and radial loss statistics in the approved release give complementary artifact evidence. Compare partitions and matched patterns in light of both the changed support/fluence and stochastic reconstruction. Independent t-SNE axes do not establish structural change.

`overlays.pdf` shows run, pulse, pump and brightness by class. G4 condition counts retain null metadata. The cleaned viewer accepts a sample picker, generation, pulse, pump, run and other metadata filters. It reads a measured frame by run-local row with the fingerprinted sample detector. ROI selection exports use new filenames under assets. Run the viewer on CPU with:

```bash
source runtime/tsne_2d_emc/env.sh
.venv/bin/marimo run runtime/tsne_2d_emc/viewer.py -- --results-root assets/results/tsne_2d_emc/cleanup-v2-r40-400
```

To inspect a pilot independently, pass `--workflow-root assets/results/tsne_2d_emc/cleanup-v2-r40-400/bp30/pilot`. The validation script exercises each finished generation's marimo cell graph, exact frame coordinates, model and ROI selection, registry, occupancy, metadata joins and measured-frame rendering. It verifies no-overwrite exports and writes SHA-256 for the delivered artifacts to `artifacts.sha256`.
