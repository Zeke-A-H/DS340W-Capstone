# SceneAssembler

Assemble per-object TrAssembler predictions into a full CAD scene using the
existing dataset's annotated placement. This is the next stage after LlamaFT
structure prediction and TrAssembler geometry prediction. It runs on **CPU**;
no GPU allocation, model training, or new inference is required.

The default is **predicted object geometry with ground-truth localization and placement**.
A new [learned placement workflow](PLACEMENT.md) supports LlamaFT and TrAssembler
placement training and predicted-transform assembly. It still uses supplied boxes
and camera calibration, not automatic reconstruction from an unseen image. Existing source
predictions and checkpoints are never modified.

## Inputs and coordinate handling

For each scene, the tool reads:

- `data/scene_dataset_v2/manifest.json` and the scene's `scene.json`.
- Object predictions: `final.step`, `final.h5`, and `metadata.json`.
- The exact source-to-normalized scale recorded by scene TrAssembler preparation.
  If older metadata lacks it, the identical scale is recovered from the annotated
  reference CAD mesh bounds and marked `reference_cad_bounds` in the report.

TrAssembler scaled source coordinates by a positive scalar without centering.
The assembly therefore applies:

```text
normalized_to_scene = source_to_scene × inverse(source_to_normalized)
```

Scaling is undone before the annotation's scale, rotation, and translation are
applied. All objects share the annotation's Y-up, arbitrary-unit coordinate frame.
Shear, reflections, nonuniform scaling, invalid metadata, and invalid CAD topology
are rejected. OpenCascade transforms the native CAD geometry, not just its mesh.

## Audit inputs

From the project root, without starting a GPU session:

```bash
data/env-linux/bin/python SceneAssembler/assemble.py --check_inputs
```

The combined model is the default. This checks all 20 held-out scenes (five each
with 1, 2, 3, or 4 objects) and writes `input_audit.json` to the assembly output
root. Scene assembly does not require the missing reference symmetry labels;
those labels affect optional refinement in the previous stage only.

## Build scenes

For a single scene during development:

```bash
data/env-linux/bin/python SceneAssembler/assemble.py --scene_id 49780
```

For all held-out scenes, use a CPU batch allocation rather than a long login-node
process. The script has no GPU request and exits when assembly finishes:

```bash
mkdir -p logs
sbatch --account=read_crch_l1ejh6103 SceneAssembler/assemble.sbatch --overwrite
```

`--overwrite` is needed to replace the example assemblies already generated during
validation. It can replace only recognized SceneAssembler scene folders. It never
clears or overwrites TrAssembler predictions, dataset annotations, or checkpoints.
Without this flag, an existing scene output is an error.

Monitor the batch job:

```bash
tail -f logs/scenes-JOB_ID.log
squeue -j JOB_ID -o "%.18i %.12T %.12M %.12L"
```

To assemble predictions from the count-specific models instead:

```bash
sbatch --account=read_crch_l1ejh6103 SceneAssembler/assemble.sbatch --prediction_mode specialized
```

`combined` uses `data/output/trassembler_h5/scene/all_objects/<split>/`.
`specialized` routes each scene to `<N>_objects/<split>/`. Select a subset with
`--object_count 3`, `--scene_id 49763 49767`, or `--split train|val|test`.
Override a direct per-object input folder using `--predictions_dir`, or an assembly
output root using `--output_dir`. To regenerate any existing selection, add
`--overwrite` explicitly. `--no_preview` skips the CPU-rendered preview.

## Outputs

Run only one assembly job per output root at a time.

Default roots:

```text
data/output/scene_assemblies/combined/test/
data/output/scene_assemblies/specialized/test/
```

Each scene ID has:

```text
<scene_id>/
├── scene.step              # Combined native CAD, retaining separate solids
├── scene.obj               # Combined world-coordinate mesh with object groups
├── scene.glb               # Colored mesh scene with separate named object nodes
├── scene.h5                # Assembly container: object CAD vectors + placement matrices
├── scene.json              # Object identities, transforms, input provenance, status/errors
├── input.png               # Original scene image, when supplied by the manifest
├── preview.png             # Static colored 3D preview, when rendering succeeds
├── metrics.json            # Scene-level geometric comparison
└── objects/<object_id>/
    ├── placed.step         # Individual object CAD in scene coordinates
    └── placed.obj          # Individual object mesh in scene coordinates
```

Original normalized individual CAD files remain in the TrAssembler output folder.
The new placed copies allow inspecting objects independently in their assembled
positions. The scene STEP is a geometric compound of the predicted object solids,
not a fused solid, constraint-based mechanical assembly, or XDE named-component
hierarchy. The JSON/HDF5 and GLB preserve scene object identity explicitly.

`scene.h5` is a scene assembly container, not a single-object `vec` file. Each
object stores its original **normalized** prediction under `predicted_cad/`, and
both `source_to_scene` and `normalized_to_scene` transforms. Do not treat its
CAD vectors as already transformed world-coordinate vectors.

The root `summary.json` catalogs completed, partial, and failed generated scenes.
`input_audit.json` is a prerequisite report and does not certify CAD topology.
A generated file alone does not establish accurate reconstruction; consult the
manifest, metrics, and previews.

## Missing objects and errors

By default, a scene with any missing/failed/invalid object is marked `failed`, and
no whole-scene CAD is exported. Per-object results remain available for diagnosis.
The process exits nonzero if any requested scene fails.

To deliberately export incomplete scenes, add `--allow_partial`. Such scenes are
marked `partial`, include all failed object IDs/errors, and report their object
coverage. A scene with no usable objects still fails. Do not count partial scenes
as complete reconstructions in the paper. Preview/metric errors are recorded
separately and never silently represented as good scores.

## Evaluation

`metrics.json` contains `scene_cd_gt_diagonal`: symmetric mean Euclidean surface
Chamfer distance using 4096 points per mesh, in the shared scene coordinate frame,
divided by the ground-truth CAD scene bounding-box diagonal. **Lower is better.**
No independent recentering, scaling, or registration is applied to predictions.
This differs from the original per-object normalized CD and should be reported as
a distinct scene metric. Finite sampling means identical meshes can have a small
nonzero score. Sampling is seeded for reproducibility.

Report this alongside object coverage and complete-scene success rate. Placement
is supplied by annotations, so these scores do not measure predicted placement.
The comparison target is the packaged `cad.obj`, not the raw textured scene mesh.

Assembly preserves errors already present in reconstructed objects. It cannot
repair distorted parts, missing parts, incorrect proportions, or object geometry
that extends beyond its expected bounds.

## Validation

```bash
data/env-linux/bin/python SceneAssembler/check_assembly.py --check_cad
```

Checks inverse normalization, rotation/translation/scale composition, reference
bounds for all 50 test objects, existing scene artifacts, identity and coverage,
placed mesh consistency, and native STEP topology/solid preservation. Use
`--output_dir` to validate specialized assemblies. Checks are CPU-only; reading
and validating many CAD files can take time, so use a CPU allocation for large runs.

## Comparing original models and scene-trained models

`data/output/comparisons/` contains CSV, PNG, and LaTeX tables generated by:

```bash
data/env-linux/bin/python tools/report_results.py
```

- `category_comparison.*`: shared versus scene-size specialist geometry on the same 50 scene crops, grouped by chair, table, and storagefurniture (cabinet).
- `matched_test_comparison.*`: those two policies on identical objects within each source-scene size.
- `original_model_comparison.*`: original-trained category models on scene crops and, separately, isolated original tests. Unmeasured entries remain blank/dashes.
- `comparison_matches.csv`: scene `sample_id`, scene ID, original `reference_id`, category, count, and corresponding model metrics. For example `49761_1` maps to original chair `2289`. Isolated renderings and scene crops remain different image domains even when the reference CAD identity matches.
- `whole_scene_comparison.*`: combined-model assembly scores by scene size. `whole_scene_model_comparison.csv` also picks up original/specialist assemblies when available; compare equal `scene_id` and placement protocol.
- `comparison_status.json`: source paths, missing baselines, training completion, placement checkpoint availability, and limitations.

Original-model checkpoints and images can be checked without loading GPU models:

```bash
for category in chair table storagefurniture; do
    data/env-linux/bin/python tools/run_original_baseline.py "$category" --domain both --check_only
done
```

To evaluate the supplied original models on exactly the scene test crops:

```bash
for category in chair table storagefurniture; do
    sbatch --account=read_crch_l1ejh6103 tools/slurm-original-baseline.sbatch "$category" --domain scenes
done
```

Use `--domain original` for the separate original isolated test set, or `--domain both` for both domains in each category job. The script requests one V100, 64 GB host RAM, and a three-hour time limit; this is a cap, not a runtime estimate. Adjust `sbatch --mem=... --time=...` if needed. Follow progress with `tail -f logs/original-JOBID.log`. No training is performed. Outputs go to `data/output/baselines/original_on_scenes/` and `original_on_original/`, keeping existing results intact.

After all three scene-baseline jobs finish, assemble their objects and regenerate the tables:

```bash
sbatch --account=read_crch_l1ejh6103 SceneAssembler/assemble.sbatch --prediction_mode original
# After that CPU assembly job finishes:
data/env-linux/bin/python tools/report_results.py
```

The baseline uses direct sampling without reference symmetry/arc assistance or text retrieval, with sampler shift 0.5. Earlier scene prediction metadata does not record the inference options: verify that protocol or regenerate scene predictions before claiming a final controlled paper comparison. Segmentation coverage is reported explicitly. Whole-scene CD uses a shared frame and GT-diagonal normalization; object CD independently centers and normalizes each shape. These two CD columns must not be ranked against each other. Current scene assemblies use annotated placement; placement models have not yet been trained.

## Full-scene overlap and segmentation evaluation

Run the CPU evaluator on existing assemblies, then refresh tables:

```bash
data/env-linux/bin/python SceneAssembler/check_eval.py
data/env-linux/bin/python SceneAssembler/eval.py
data/env-linux/bin/python tools/report_results.py
```

Select a different assembly root with `--output_dir`, for example
`data/output/scene_assemblies/original/test`. This evaluation preserves the existing
Chamfer reports. It writes `scene_evaluation.json` in each scene folder, plus
`scene_evaluation.csv` and `scene_evaluation_summary.json` at the assembly root.
The combined-model table is exported as `data/output/comparisons/whole_scene_segmentation.*`.

The default grid pitch is the reference CAD scene bounding-box diagonal divided
by 64 (`--resolution 8..128`). Prediction and reference share a world-origin grid;
there is no independent alignment or normalization. Surface voxel overlap is
resolution-dependent and deliberately penalizes geometric displacement.

- **Semantic surface accuracy:** exact category-label-set matches over the union
  of predicted and reference foreground cells. Missing and excess geometry count
  as errors; empty background does not inflate accuracy. Touching/overlapping
  voxels retain all category labels, independent of object iteration order.
- **Semantic surface mIoU:** mean surface voxel IoU of categories present in either
  prediction or reference. Categories are supplied by the existing object pipeline;
  this does not evaluate an independent object/category detector.
- **Instance surface IoU:** surface voxel IoU between corresponding dataset object
  IDs; missing instances score zero. Scene means include every reference instance.
- **Instance volume IoU:** the same shared grid with voxel interiors filled, only
  for watertight meshes. Invalid/nonwatertight volumes are excluded, with errors
  and `volume_scored_objects` coverage saved. Coarse voxelization approximates
  geometry; use the same resolution for model comparisons.

Root summaries average scenes equally, with counts reported. These metrics use
annotated placement for current combined assemblies. They are separate from the
original paper's independently normalized, PointNet2-based object part metrics.

Whole-scene **part** evaluation requires verified part labels in the actual scene
frame. The existing per-object scores and partial source annotations do not by
themselves provide these. Without inputs, part scores remain null with an explicit
reason. To score independently prepared scene-frame labeled point clouds:

```bash
data/env-linux/bin/python SceneAssembler/eval.py --part_labels_dir /path/to/labels
```

For each scene, provide `SCENE_ID.npz` with nonempty `pred_points`/`gt_points` arrays
of shape N×3 and corresponding integer `pred_labels`/`gt_labels` arrays of shape N.
Use positive, globally consistent category-scoped part IDs (e.g. chair leg and
table leg must have separate IDs), in the same world coordinates as the assembly.
The evaluator computes voxel-label accuracy/mIoU, preserving multiple labels at
colliding cells. This point-cloud protocol depends on sampling density and is
explicitly distinct from the paper's object part protocol; it does not generate
or infer labels automatically.

`temporary_paper_comparison.*` and `temporary_paper_by_scene_type.*` retain their
historical filenames but contain only measured project results. Published paper
values have been removed from the PNG, CSV, and LaTeX exports.
`temporary_paper_provenance.json` records that published values are excluded.

**Isolated tests** use the original category-specific single-object renderings
(103 chairs, 332 tables, 31 cabinets; 466 inputs total). **Scene crops** use 50
object crops from 20 generated scenes. Crops use annotated visible bounding boxes
with 10% padding and square padding, retaining occluders and surrounding objects.
The original-checkpoint rows use the same pretrained models on these two input
domains. Scene-trained models are evaluated on the same 50 scene crops. This
provides a matched comparison between models on scene crops; isolated-versus-crop
overall means use different test populations and do not by themselves measure a
pure effect of scene complexity. All are per-object evaluations, separate from
whole-scene assembly.

The temporary comparison has two views: `temporary_paper_comparison.*` pools the
four scene-size specialist models, while `temporary_paper_by_scene_type.*` shows
1-, 2-, 3-, and 4-object specialist conditions separately. Both include the shared
all-scenes model. A specialist uses a separate LlamaFT/TrAssembler model trained
on crops from a particular source-scene object count, selected using that known
count at inference. The shared all-scenes model uses one LlamaFT/TrAssembler
model pair trained on pooled crops from all four counts. These rows evaluate
individual-object reconstruction from scene crops; they are not whole-scene
placement evaluations. Scene-type rows use different held-out objects.

Table exports automatically fit PNG text within its cell and check for collisions
between cells, category headings, and notes before saving. Each export directory
contains `layout_checks.json` with the checked cells, minimum font sizes, and
zero-overlap results. LaTeX tables use `\resizebox{\linewidth}{!}{...}` and require
`booktabs` and `graphicx`. Published, original-isolated rerun, and scene-crop rows
remain explicitly labeled; CSV includes CD and segmentation coverage where available.

## Shared all-scenes model on original isolated tests

```bash
data/env-linux/bin/python tools/run_shared_baseline.py chair --check_only
sbatch --account=read_crch_l1ejh6103 tools/slurm-shared-baseline.sbatch chair
```

Repeat for `table` and `storagefurniture`. These jobs perform inference/evaluation,
not training. The pooled LlamaFT `scene/all_objects/final` adapter and TrAssembler
`scene/scenes_None/2026-11-17_02-47-24` checkpoint are used for every category.
The category selects original test IDs, part-name vocabulary, and reference
annotations; it does not select a category-specific model. Geometry retains the
scene model's training statistics, bilinear 400×400 preprocessing, and base-name
part grouping. The adapter preserves scene command order. Retrieval, reference
symmetry and reference arc assistance are disabled; sampler shift is 0.5.

Each job runs a one-object end-to-end smoke test before the full category split.
Outputs are separate under `data/output/baselines/shared_on_original/`; smoke
outputs are in its `smoke/` subdirectory and never enter full-test tables.
`experiment.json` records checkpoints, timestamps, statistics/split hashes and
settings, refusing incompatible output reuse. This branch must not fall back to
original-category normalization statistics. Missing original reference meshes
and part annotations retain explicit metric coverage, as in the original-model
baseline. Progress is logged to `logs/shared-original-JOBID.log`.

Regenerate comparisons after completion using `tools/report_results.py`. The
original-model comparison contains a pending shared isolated-test row until
metrics exist. Both measured-results tables add the completed shared isolated row
once all three categories finish. This enables original-versus-shared comparisons
on the same original isolated test images, alongside their scene-crop comparisons.

## Combined scene table and stage examples

`whole_scene_results.png`, `.csv`, and `.tex` combine scene CD with semantic
surface accuracy/mIoU, instance surface IoU, instance volume IoU and volume
coverage, joined by scene-size condition. `whole_scene_per_scene_results.csv`
joins the same measurements by individual scene ID. The older separate tables
remain available. All values come from existing full-scene evaluation outputs.

Semantic metrics merge surfaces of all objects sharing a category (e.g. both
chairs). Instance metrics match each supplied object ID separately. Surface
IoU measures surface-cell overlap; volume IoU measures filled, watertight meshes.
These supplied-label overlap metrics do not test a category or instance detector.

Generate CPU-only stage illustrations from existing saved outputs:

```bash
data/env-linux/bin/python tools/render_stage_examples.py --scene_id 49764
```

Files appear in `data/output/examples/stage_comparison/`: one whole-scene gallery,
a gallery for each of its four individual objects, and separate stage panels.
Each gallery shows input image/crop, the actual LlamaFT part/command structure,
TrAssembler geometry, and reference CAD. LlamaFT's output is a discrete structure,
so its panel is a command diagram, not an invented geometric rendering using
placeholder dimensions. Its whole-scene diagram groups independent per-crop
predictions, rather than implying a jointly predicted scene program. TrAssembler
objects are shown with annotated scene transforms. Predicted/reference meshes
use matching views and bounds; colors identify instances. The source H5/mesh paths,
part commands and reference transforms are recorded in `examples_manifest.json`.
The explicitly selected four-object example illustrates outcomes and is not
claimed to be a statistically representative sample. No model inference or
training is performed by this visualization script.

## Assembly using the original models' scene crops

```bash
sbatch --account=read_crch_l1ejh6103 SceneAssembler/original.sbatch
```

This CPU-only job assembles all 20 scenes from the existing original-category
model predictions, evaluates scene overlap and refreshes the updated comparison
tables. It requests two CPUs and 8 GB RAM, and performs no inference or training.
Outputs are separate in `data/output/scene_assemblies/original/test/`. The same
reference transforms, source-scale inversion, scene IDs, CD sampling seeds and
voxel grid definition are used as for the shared-model assemblies.
`whole_scene_models_summary.*` compares both models by scene size and overall;
it is exported only after both evaluated populations match the complete scene
ID set. `whole_scene_model_comparison.csv` retains per-scene CD rows.

Original-model stage examples can also be rendered independently:

```bash
data/env-linux/bin/python tools/render_stage_examples.py --prediction_mode original --scene_id 49764
```

These are saved under `data/output/examples/stage_comparison_original/`, preserving
the shared-model examples. Both assembly conditions use annotated placement and
supplied object categories. Their differences reflect object reconstruction;
legacy shared inference-option provenance still needs verification for final
controlled paper claims.

Measured-only export sets now provide `object_model_comparison.*` and
`object_by_scene_size.*` as clear aliases of the historical temporary table
filenames. Partially completed shared isolated-test conditions are included:
measured category scores are shown, while pending categories remain blank/dashes.
CSV `status` and `table_index.json` distinguish those pending entries from zeros.
`table_index.json` describes each table's scope so individual-object results and
whole-scene assemblies are not confused. Export directories are snapshots and
must be regenerated when running jobs finish.

Shared-model isolated-object examples are available with:

```bash
data/env-linux/bin/python tools/render_stage_examples.py --input_domain isolated --category chair
```

This uses completed `shared_on_original` predictions and selects the lowest,
upper-middle, and highest CD among successful reconstructions with finite CD.
Failures and missing references are excluded from this illustrative selection,
not from reported coverage. Figures show the original isolated image, actual
LlamaFT structure, shared TrAssembler geometry, and the original `raw.obj`
evaluation reference. Prediction/reference are independently surface-centered
and scaled to unit vertex radius for display, with matching viewing angles/limits.
This is a visualization convention, not exact sampled-point CD normalization.
No scene transforms are applied. Separate stages and provenance are saved under
`data/output/examples/shared_isolated/CATEGORY/`. Table/cabinet examples require
completed metrics for those categories.

## Compact reference and model comparison figures

```bash
data/env-linux/bin/python tools/render_model_comparison.py
```

The current comparison set's `figures/` directory receives compact PNG figures.
The top shows the reference image and reference CAD once each; the bottom shows
each model's reconstructed mesh. Labels are Original Model, Complete Scene Model,
and the matching object-count specialist where applicable.
`49764_2_model_columns.*` compares original, shared, and 4-object specialist
pipelines on an identical chair crop. `49764_scene_model_columns.*` compares
original, complete-scene, and matching specialist mesh assemblies on the same complete input. The specialist preview applies the same annotated transforms to its per-object meshes; it does not add STEP assemblies or evaluation results. All CAD panels
share a camera and limits; individual predictions retain their existing common
normalization and are not independently aligned or scaled. The object reference
is the CAD-ified target; object CD scores elsewhere use `raw.obj` geometry.
Full scenes use annotated placement. Mesh previews use one common foreground
crop to reduce whitespace while preserving their relative sizes and positions.
The scene input is cropped around annotated foreground objects for display only;
the inference inputs are unchanged. `model_comparison_manifest.json`
records source meshes/checkpoints and the explicit sample selection. These are
illustrative cases; best/median/worst examples provide a separate view of spread.

Specialist examples across all scene sizes can be generated with:

```bash
data/env-linux/bin/python tools/render_specialist_examples.py
```

`figures/scene_specialists_examples.png` has columns for the 1-, 2-, 3-, and
4-object conditions and rows for the input scene, Original Model, Complete
Scene Model, matching scene-size specialist reconstruction, and reference CAD. The first held-out scene ID in each group is selected, rather
than selecting by reconstruction quality. These are different objects/scenes,
not a controlled object-count comparison. All placements are annotated, and
prediction/reference views and display crops match within each column. Source
predictions, checkpoint names and transforms are saved in its manifest JSON.
