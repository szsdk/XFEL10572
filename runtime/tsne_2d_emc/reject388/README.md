# XFEL10572 v2 masks with 388 confirmed frames removed

The filtered release and its new reconstructions share one root, `assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400/`. All commands below run from the project checkout with the project uv environment and shared assets linked. The source manifest records the pinned CNI-146, CNI-148 and CNI-149 inputs. The maintained worker, including real-space detector projection and masked-array fluence estimation, comes from CNI-148 revision `77bf212`. The project lock pins EMCClassify at `0d6e194cfb005e30edd802c0ca6d8f9093e645ea`.

## Load measured frames

```bash
source runtime/tsne_2d_emc/env.sh
export XFEL10572_STUDY=reject388
result=$(realpath assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400)
.venv/bin/python - <<'PY'
from pathlib import Path
import polars as pl
from xfel10572.emc_source import PatternSource
root = Path("assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400")
p = root / "bp20/selection.parquet"
batch = pl.read_parquet(p).head(8)
photons, detector, frame_ids = PatternSource(p).read(batch.select("frame_id"))
assert (photons.sum(axis=1) == batch["clean_photons_40_400"].to_numpy()).all()
PY
```

Each of the seven sample folders contains a selection plus its v2 native and bin4 detectors. `coverage.parquet` covers the complete reviewed index. `excluded.parquet` carries the 388 decisions, original metadata and native quadrant evidence. `conditions.csv` includes observed groups with zero retained frames and preserves null condition values. `unconfirmed-high-ratio.parquet` identifies the other review candidates above ratio 20. The filtered release retains all 8,986 bright controls and all 378 distinct matched controls.

All 396 runs still have hits. Agbe pulse positions 380 and 800 each lose their sole hit. Sixteen observed run/pulse/pump/delay/fluence groups have zero retained frames. Retained pump counts are 317,443 on, 559,652 off and 20,408 unknown.

The frame cut costs 1,057,576 annular photons and 7,381,168 pixel-frame exposures relative to v2. The permanent v3 mask costs 4,645,996 photons and 182,193,164 pixel-frame exposures. On matched retained frames, v2 restores 3,684,689 ASIC-72 photons over 182,113,856 pixel-frame exposures. Control profiles are measured from all 7,745 retained control frames with the v2 worker. The three run-resolved tables are in the individual control folders.

## Reproduce

Use a fresh output location under shared assets with the pinned input releases accessible at their documented paths. Preparation refuses to overwrite an existing result. From the project root, run

```bash
export XFEL10572_STUDY=reject388
source runtime/tsne_2d_emc/env.sh
study=runtime/tsne_2d_emc/cleanup_v2
result=$(realpath -m assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400)
.venv/bin/python runtime/tsne_2d_emc/reject388/prepare.py
MPLBACKEND=Agg .venv/bin/python "$study/controls.py"
MPLBACKEND=Agg .venv/bin/python runtime/tsne_2d_emc/reject388/cost.py
snapshot=$(PYTHONPATH="$study:$PYTHONPATH" .venv/bin/python -c 'from submit import freeze; import subprocess; print(freeze(subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))')
pilots=()
for sample in bp20 bp30 rods spheres; do
    pilots+=("$(env -u TMPDIR sbatch --parsable --export=ALL,XFEL10572_STUDY=reject388 --chdir="$snapshot" --job-name="c151-$sample-pilot" --output="$result/%x-%j.log" "$snapshot/$study/job.sh" "$sample" pilot 0)")
done
deps=$(IFS=:; echo "${pilots[*]}")
env -u TMPDIR sbatch --dependency="afterok:$deps" --kill-on-invalid-dep=yes --chdir="$snapshot" --output="$result/dispatch-%j.log" "$snapshot/runtime/tsne_2d_emc/reject388/dispatch.sh"
```

The dispatcher requires four successful pilot exits and each pilot's held-out validation summary. It journals the production graph in `jobs.jsonl` and the dependent comparison and viewer checks in `finish-job.txt`. Fit and score arrays use eight lanes with two active per sample. Seed offsets, scoring and cumulative merge follow the CNI-148 workflow. For recovery, use the exact recorded command and log for the affected lane, retain failed outputs before rerunning, and replace any cancelled descendant dependencies in order. Collect Slurm accounting and independent validation before interpreting results.

## Browse the new results

After the first cumulative registry, likelihood assignments and embedding exist, open the viewer with

```bash
source runtime/tsne_2d_emc/env.sh
.venv/bin/marimo run runtime/tsne_2d_emc/viewer.py -- --results-root assets/results/tsne_2d_emc/cleanup-v2-reject388-r40-400
```

Each sample and generation exposes its model registry, occupancy, frame-level assignments and inherited pattern coordinates. The final comparison matches old and new partitions by retained canonical ID. The model-245 report distinguishes the refitted slot from the model with the largest overlap with its old G4 winners. Fixed-aperture contrasts use the CNI-149 geometry. Rotation and population changes can shift those contrasts during refitting.

Once G4 training lists exist for all four cohorts, run `.venv/bin/python runtime/tsne_2d_emc/reject388/audit_training.py` from the project root with the environment above. The resulting `training-coverage.csv` counts rows and distinct retained IDs in each generation. Follow-up neighborhoods can share frames across fits.

Across all seven retained selections, 36,395 frames have at least one v2 isolated-peak flag and 394 have an isolated-strip flag. Sixteen high-ratio ASIC observations span 15 retained rod frames. All exceed the confirmation ceiling of 1.12 photons per occupied site. Fifteen also fall below the 1,500-site occupancy threshold. These diagnostic flags alone cannot distinguish detector artifacts from diffraction.
