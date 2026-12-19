# Img2CAD training on Penn State Roar

## 1. Connect and open the project

From a terminal on your computer, connect with your Penn State account using the [Roar SSH instructions](https://docs.icds.psu.edu/getting-started/connecting/).

```bash
ssh ejh6103@submit.hpc.psu.edu
```

After signing in, run this block **once per SSH session**. These paths and the Slurm account belong to the existing ejh6103 workspace. Other users need their own login, an accessible project copy and an authorized allocation.

```bash
cd /storage/work/ejh6103/Img2CAD || exit
mkdir -p logs
ACCOUNT=read_crch_l1ejh6103
export HF_HOME="$PWD/data/.cache/huggingface"
ls -l data/env-linux/bin/python
wc -l data/scene_dataset_v2/{train,val,test}_objects.jsonl
ls data/trassembler_data/scene/
```

Expect 380 training, 110 validation and 50 test crops. The prepared geometry folders are `all_objects` and `1_objects` through `4_objects`. Stay in the project root. The batch scripts use the submission directory and call [run-linux.sh](tools/run-linux.sh), which loads Miniforge and GCC and activates `data/env-linux`. LlamaFT uses the cached Meta Llama 3.2 11B Vision Instruct model. A fresh cache requires authorized access to those weights.

Submit jobs with `sbatch` from the login node. You can disconnect after submission. The wrappers default to account `open` unless overridden below. They request one V100 each, with up to eight hours for LlamaFT and five for TrAssembler. Check your allocation if Slurm rejects the account.

## 2. Choose what to train

| Goal | LlamaFT | TrAssembler |
|---|---|---|
| Shared CAD model | One structure adapter across scene sizes | One geometry model across scene sizes |
| Specialist CAD model | One adapter per source scene size | One geometry model per source scene size |
| Original isolated objects | One adapter per furniture category | One geometry model per category |
| Learned placement | Predict a transform as text | Regress a transform from image features |

For a first scene reconstruction, use the shared pair in section 3. Each model sees an individual object crop. A three-object specialist sees crops from scenes containing three objects. Training uses ground truth, so the two CAD stages can train independently. At inference, LlamaFT generates CAD commands first and TrAssembler fills in continuous geometry. Placement is optional.

**Protect existing runs.** This workspace already has shared and specialist checkpoints. LlamaFT reuses fixed directories and can replace `final/`. For a fresh experiment, append `--output_dir data/ckpts/llamaft_trial01` to the relevant training command and use the resulting adapter with `--adapter_path` at inference. Use a distinct root for each task. TrAssembler creates timestamped runs. Epoch counts below are example budgets.

## 3. Train shared CAD models

Run these short checks first. Inspect both logs using section 7 before submitting full training.

```bash
sbatch -A "$ACCOUNT" --time=00:30:00 tools/slurm-llama.sbatch \
  LlamaFT/finetune.py --category scene --smoke_test
sbatch -A "$ACCOUNT" --time=00:30:00 tools/slurm-trassembler.sbatch \
  TrAssembler/train.py dataset=scenes category=scene batch_size=1 fast_dev_run=true
```

LlamaFT checks two optimizer steps in a separate smoke directory. TrAssembler checks one training and validation batch. If prepared geometry data are missing, run section 4's preparation command without the count flag first.

```bash
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch \
  LlamaFT/finetune.py --category scene --nepochs 10
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/train.py dataset=scenes category=scene batch_size=1 max_epochs=100
```

- Structure adapter lives in `data/ckpts/llamaft/scene/all_objects/final/`.
- Geometry weights live in `data/ckpts/trassembler/scene/scenes_None/<timestamp>/checkpoints/last.ckpt`. Keep the run's configuration and normalization statistics with the weights.

## 4. Train a specialist for 1, 2, 3 or 4 objects

Set `N` to the desired count. Repeat for each count you want. **Skip preparation for existing prepared data.** It rewrites matching files. For a missing count, submit this job and wait for completion. For shared preparation, omit `--object_count "$N"`.

```bash
N=3
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/dataset.py --dataset scenes --object_count "$N"
```

Use the same count in both stages. LlamaFT uses command-line flags and TrAssembler training uses Hydra overrides.

```bash
N=3
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch \
  LlamaFT/finetune.py --category scene --object_count "$N" --nepochs 10
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/train.py dataset=scenes category=scene object_count="$N" batch_size=1 max_epochs=100
```

For 3, look under `data/ckpts/llamaft/scene/3_objects/final/` and `data/ckpts/trassembler/scene/scenes_3/<timestamp>/`.

## 5. Train by furniture category

Set `CAT` to `chair`, `table` or `storagefurniture`. Run only the command for the experiment you want.

```bash
CAT=chair
# Original isolated images, geometry
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/train.py dataset=original category="$CAT" batch_size=8 max_epochs=300

# Scene crops filtered by category, structure only
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch \
  LlamaFT/finetune.py --dataset scenes --category "$CAT" --nepochs 10
```

Original geometry uses existing `data/trassembler_data/<category>_pkl/` files and saves under `data/ckpts/trassembler/<category>/original_None/`. **Running TrAssembler/dataset.py with the original dataset deletes and rebuilds all three category PKL directories.** Back them up before any rebuild. Category-specific scene adapters go to `data/ckpts/llamaft_scenes/<category>/final/`. Scene geometry training requires `category=scene`.

**Original LlamaFT training is currently blocked by missing text labels.** The three local `data/llamaft_gt_labels/<category>/` folders were empty when checked. Restore the original CAD response files named `<id>.txt` matching train and validation IDs in `data/splits/` and images in `data/blender_renderings/`. The loader drops IDs without labels. Once restored, use a separate root to preserve downloaded adapters.

```bash
CAT=chair
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch \
  LlamaFT/finetune.py --dataset original --category "$CAT" --nepochs 10 \
  --output_dir data/ckpts/llamaft_original_retrain
```

## 6. Train a learned placement model

Choose one predictor for assembly. Both use the existing scene manifests, supplied boxes and camera calibration. Neither requires geometry PKL preparation. For a short check, append `--smoke_test` to LlamaFT or `fast_dev_run=true` to TrAssembler.

```bash
# Option A, LlamaFT
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch \
  LlamaFT/finetune.py --task placement --category scene --nepochs 10

# Option B, TrAssembler
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/train.py task=placement dataset=scenes category=scene \
  batch_size=4 max_epochs=100 lr=2e-4 limit_val_batches=1.0
```

Find the adapter in `data/ckpts/llamaft_placement/scene/all_objects/final/` or the regression run in `data/ckpts/trassembler_placement/scene/scenes_None/<timestamp>/`. Follow [placement prediction and evaluation](SceneAssembler/PLACEMENT.md) to generate and apply one transform per object.

## 7. Monitor and resume

Save the job ID printed by each submission. Replace 123456 with your ID and choose the matching log. Ctrl+C stops following the log and leaves the job running.

```bash
JOB=123456
squeue -u "$USER"
sacct -j "$JOB" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -f "logs/llama-$JOB.log"
# For TrAssembler use the following instead
tail -f "logs/trassembler-$JOB.log"
```

Look for `COMPLETED`, exit code `0:0` and the expected artifacts. For a timeout, keep the same dataset, count, task, batch size and output paths.

- **LlamaFT** — append `--resume_from_checkpoint` to the original command to select the latest Trainer checkpoint. Use `checkpoint-N/` for training state. The `final/` directory is for inference.
- **TrAssembler** — for shared geometry, replace the timestamp below with the interrupted run's directory. Epochs specify the total target. For placement, follow the [placement guide](SceneAssembler/PLACEMENT.md).

```bash
RUN="$PWD/data/ckpts/trassembler/scene/scenes_None/YOUR_TIMESTAMP"
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/train.py dataset=scenes category=scene batch_size=1 max_epochs=100 \
  resume_from_checkpoint="$RUN/checkpoints/last.ckpt" \
  mean_scale_stats_path="$RUN/mean_scale_stats.json" hydra.run.dir="$RUN"
```

## 8. Test the trained pair

For shared CAD, submit structure inference first. Wait for completion before submitting geometry evaluation. Replace the timestamp with the selected trained run. For a specialist, add `--object_count 3` to both commands and change `scenes_None` to `scenes_3` for count 3. Default prediction paths are reused, so preserve previous results before rerunning.

```bash
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch \
  LlamaFT/infer.py --category scene --split test --save_text
```

```bash
RUN="$PWD/data/ckpts/trassembler/scene/scenes_None/YOUR_TIMESTAMP"
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch \
  TrAssembler/eval.py --dataset scenes --model_dir "$RUN" --max_samples 1
```

Inspect `data/output/trassembler_h5/scene/all_objects/test/predictions.jsonl` and the object's `metadata.json`. Remove `--max_samples 1` for the full split. See [LlamaFT](LlamaFT/README.md) for adapter selection, [TrAssembler](TrAssembler/README.md) for metrics and [SceneAssembler](SceneAssembler/README.md) for scene assembly and baseline comparisons. The original, shared and isolated specialist baseline scripts evaluate existing checkpoints. They do not train models.
