# Img2CAD training on Penn State Roar

## 1. Connect over SSH and choose a workspace

From your computer, use your own Penn State user ID in the [Roar SSH login](https://docs.icds.psu.edu/getting-started/connecting/). You need a Roar account, a Slurm allocation that allows GPU jobs and access to the source repository.

```bash
ssh YOUR_PSU_ID@submit.hpc.psu.edu
```

**Choose A for an existing installation or B for an independent copy.** A professor with only a GitHub invitation should use B. Repository access does not grant access to the author's storage, compute allocation, model licenses or saved runs.

### A. Use an existing installation

The author's checkout is `/storage/work/ejh6103/Img2CAD`. Both this directory and its `data/` directory were owner-only when checked. A collaborator needs an authorized working copy with writable logs, caches and output paths. Do not share SSH credentials or a Hugging Face token. For read-only access, follow B and ask the owner for a copy of the prepared inputs listed below.

```bash
# Author's session. Substitute your own approved path and account in a lab copy.
cd /storage/work/ejh6103/Img2CAD || exit
ACCOUNT=read_crch_l1ejh6103
export HF_HOME="$PWD/data/.cache/huggingface"
mkdir -p logs
test -x data/env-linux/bin/python && echo "Found project Python"
wc -l data/scene_dataset_v2/{train,val,test}_objects.jsonl
ls data/trassembler_data/scene/
```

Expect 380 training, 110 validation and 50 test crops, plus `all_objects` and `1_objects` through `4_objects` for prepared geometry. Keep the author's cache path only in the author's own session. In a multi-user installation use a private `HF_HOME` and authenticate as in B. Confirm that the environment works at its installed path. Go to section 2 if the inputs are ready.

### B. Reproduce in your own Roar account

#### B1. Get the code

Replace `YOUR_ALLOCATION` with an account assigned to you. The SSH clone requires GitHub access and your own registered key. Alternatively use `https://github.com/Zeke-A-H/Img2CAD.git` with your GitHub credentials. For unpushed changes, obtain the corresponding source snapshot from the author.

```bash
cd "/storage/work/$USER" || exit
git clone git@github.com:Zeke-A-H/Img2CAD.git
cd Img2CAD || exit
git rev-parse HEAD
test -f GMFlow/requirements.txt && echo "Found GMFlow"
mkdir -p data logs
ACCOUNT=YOUR_ALLOCATION
export HF_HOME="$PWD/data/.cache/huggingface"
```

On **each reconnect**, return to the root and restore the shell settings before using any batch command.

```bash
cd "/storage/work/$USER/Img2CAD" || exit
ACCOUNT=YOUR_ALLOCATION
export HF_HOME="$PWD/data/.cache/huggingface"
```

#### B2. Install once on a compute node

Request an interactive shell from the login node. Wait for the shell prompt on the allocated node before running the installation block.

```bash
srun -A "$ACCOUNT" --partition=standard --gres=gpu:v100:1 --cpus-per-task=4 --mem=64G --time=04:00:00 --pty bash -l
```

```bash
cd "/storage/work/$USER/Img2CAD" || exit
module load miniforge/25.3.0-3 gcc/9.1.0
conda create -y -p "$PWD/data/env-linux" -c conda-forge python=3.10 pythonocc-core=7.8.1 pip
conda activate "$PWD/data/env-linux"
export CC="$(command -v gcc)" CXX="$(command -v g++)"
export CUDAHOSTCXX="$CXX" TORCH_CUDA_ARCH_LIST=7.0
export HF_HOME="$PWD/data/.cache/huggingface"
nvidia-smi
bash tools/setup-linux.sh
```

The setup script installs CUDA 11.8, PyTorch 2.5.1, GMFlow dependencies, CLIP and flow-matching. Stop on installation errors. The architecture setting targets the requested V100. For LlamaFT, obtain access to `meta-llama/Llama-3.2-11B-Vision-Instruct` with your own Hugging Face account. Run the following in the same allocation. Enter a read token at the prompt only. Skip login and the gated model download for a TrAssembler-only run.

```bash
hf auth login
bash tools/run-linux.sh tools/check-linux.py
hf download meta-llama/Llama-3.2-11B-Vision-Instruct --include '*.safetensors' '*.json' 'tokenizer.model'
```

Check `logs/linux-readiness.json` for GPU details and `llama_access`. The config check alone does not verify all weight files. DINOv2 and CLIP can fetch weights on first use and need network access or populated user caches. Type `exit` to release the interactive allocation and return to the login node.

#### B3. Choose prepared inputs or rebuild

**Prepared handoff.** For the same scenes, request the complete `data/scene_dataset_v2/` package including crops, labels, annotations and manifests, plus `data/splits/` and optionally `data/trassembler_data/scene/`. Preserve relative paths under your clone. For identical trained models, also request the selected adapters with processors, TrAssembler run directories including hidden `.hydra/`, statistics and checkpoints, and any placement runs. Exclude tokens and the author's Conda environment. For scene-only training with prepared inputs, skip to B5. Original-image experiments still require the original data.

**Independent rebuild.** Run these jobs from the login node in a fresh clone. The first downloads the original dataset. The second fetches published category adapters, geometry weights and PointNet2 evaluation weights for comparisons. It does not supply the project's trained scene or placement runs. Skip the second job if training from scratch without those evaluations.

```bash
sbatch -A "$ACCOUNT" --job-name=img2cad-data --cpus-per-task=2 --mem=8G --time=08:00:00 \
  --output=logs/data-%j.log --wrap='bash tools/run-linux.sh tools/download_dataset.py --download'
sbatch -A "$ACCOUNT" --job-name=img2cad-weights --cpus-per-task=2 --mem=8G --time=04:00:00 \
  --output=logs/weights-%j.log --wrap='bash tools/run-linux.sh tools/download_models.py'
```

Use section 7 to monitor. The dataset downloader checks tens of thousands of files and pauses between downloads. Resubmit the same data job after a timeout until the log confirms checksum verification. Save `data/dataset-manifest.json` and `data/ckpts/download-manifest.json` with the Git revision. The local dataset manifest recorded revision `200e960e7d89dcf97e7d6170456aa48a91db514e`. The downloader fetches the current revision on first use. Check for differences before claiming an exact reproduction.

#### B4. Recreate the project splits and render scenes

The published dataset has six train/test lists. The project uses nine train/validation/test lists. **Only run this block after the original download completes in a fresh clone.** It preserves the downloaded lists under `data/splits_published/`, shuffles each category independently with seed 42 and reproduces the local 70/20/10 counts. Rerunning the original downloader afterward can restore published splits over the project files.

```bash
data/env-linux/bin/python - <<'PY'
from pathlib import Path
import random, shutil
root = Path("data/splits")
backup = Path("data/splits_published")
if backup.exists() or list(root.glob("*_val_ids.txt")):
    raise SystemExit("Existing backup or validation split found. Check the workspace first.")
sizes = {"chair": (720, 205, 103), "table": (2327, 665, 332),
         "storagefurniture": (219, 62, 31)}
outputs = {}
for cat, counts in sizes.items():
    ids = sorted({int(x) for s in ("train", "test")
                  for x in (root / f"{cat}_{s}_ids.txt").read_text().split()})
    if len(ids) != sum(counts):
        raise SystemExit(f"Unexpected source count for {cat}")
    random.Random(42).shuffle(ids)
    for split, n in zip(("train", "val", "test"), counts):
        outputs[root / f"{cat}_{split}_ids.txt"] = "".join(f"{i}\n" for i in sorted(ids[:n]))
        ids = ids[n:]
shutil.copytree(root, backup)
for path, content in outputs.items():
    path.write_text(content)
PY
```

For scene experiments, submit the Blender job after the split step succeeds. It builds recipes, renders, packages, crops and validates 216 scenes. Resubmit after a timeout to resume. Wait for successful validation before training.

```bash
sbatch -A "$ACCOUNT" tools/slurm-scene-dataset.sbatch
```

#### B5. Prepare only the targets you need

```bash
wc -l data/scene_dataset_v2/{train,val,test}_objects.jsonl
# Shared geometry only
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch TrAssembler/dataset.py --dataset scenes
```

Expect 380/110/50 crops. For specialist geometry use section 4's preparation command for each desired count. Scene structure and both placement predictors use the scene package directly. For original geometry only, use the following **once in a fresh workspace**. It rebuilds all three category folders and deletes existing PKLs there.

```bash
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch TrAssembler/dataset.py --dataset original
```

Wait for the corresponding job to complete before training. Original LlamaFT labels are a separate dependency described in section 5.

### Batch conventions for both workflows

Stay in the project root. The wrappers use the submission directory and call [run-linux.sh](tools/run-linux.sh) to load Miniforge, GCC and `data/env-linux`. They request one V100 for up to eight hours for LlamaFT and five for TrAssembler. Submit from the login node. You can disconnect after submission. Replace the example account in any linked guide with your own allocation.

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

**Validation caveat.** The original TrAssembler loader in [model.py](TrAssembler/model.py) uses the category test IDs for validation. Treat those scores as validation results, not an independent final test. The scene loader uses separate train, validation and test splits.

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

For placement specialists, append `--object_count 3` or `object_count=3` respectively, substituting 1–4 as needed. To initialize LlamaFT placement from shared CAD weights, append `--init_adapter data/ckpts/llamaft/scene/all_objects/final` on the first run only. TrAssembler placement requires its own head and cannot start from a geometry checkpoint.

Find the adapter in `data/ckpts/llamaft_placement/scene/all_objects/final/` or the regression run in `data/ckpts/trassembler_placement/scene/scenes_None/<timestamp>/`. Follow [placement prediction and evaluation](SceneAssembler/PLACEMENT.md) to generate and apply one transform per object.

### Geometry fine-tuning versus resuming

For scene geometry, append both `+ckpt=/absolute/path/to/checkpoints/last.ckpt` and `mean_scale_stats_path=/absolute/path/to/mean_scale_stats.json` to the section 3 or 4 command to initialize from compatible weights. Use the source model's statistics. This starts a new optimizer. Use section 7 to continue an interrupted run instead.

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

### Test original category models

For a published pair, set `CAT` to the category you want. For your own retrained pair, add `--adapter_path "data/ckpts/llamaft_original_retrain/$CAT/final"` to inference and set `MODEL` to the timestamped geometry run. Wait for the first job before submitting the second. Remove the sample limits for full evaluation.

```bash
CAT=chair
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch LlamaFT/infer.py \
  --dataset original --category "$CAT" --split test --max_samples 1 --save_text
```

```bash
MODEL="data/ckpts/trassembler/$CAT"
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch TrAssembler/eval.py \
  --dataset original --category "$CAT" --model_dir "$MODEL" --max_samples 1
```

For a category adapter trained on scene crops, use `LlamaFT/infer.py --dataset scenes --category chair --split test --save_text` with the LlamaFT wrapper. See [cross-dataset evaluation](LlamaFT/README.md) for switching between original and scene adapters.

### Test placement and assemble scenes

Submit the predictor you trained. For count-specific placement, match the trained count and run directory. Use the [placement guide](SceneAssembler/PLACEMENT.md) for metrics and the assembly command with predicted transforms.

```bash
# LlamaFT placement
sbatch -A "$ACCOUNT" tools/slurm-llama.sbatch LlamaFT/infer.py \
  --task placement --category scene --split test --num_tokens 256 --save_text

# TrAssembler placement
sbatch -A "$ACCOUNT" tools/slurm-trassembler.sbatch TrAssembler/eval.py \
  --task placement --model_dir data/ckpts/trassembler_placement/scene/scenes_None/YOUR_TIMESTAMP
```

Once all held-out objects have been reconstructed, use this command for shared geometry with annotated transforms. Add `--prediction_mode specialized` for the four specialists or `--prediction_mode original` for published category predictions on scenes. Assembly combines existing geometry and transforms without training a third network.

```bash
sbatch -A "$ACCOUNT" SceneAssembler/assemble.sbatch
```

**Portability warning for baseline reports.** [run_shared_baseline.py](tools/run_shared_baseline.py) expects a specific November 2026 pooled run and specialist weights directly under `scenes_N/`. New Hydra runs add a timestamp. Point its model paths at the intended runs in your own checkout before using the shared or specialist isolated-image jobs. Check the adapter paths too if you changed output roots.

## 9. Other models and dependencies

| Component | Role and training coverage |
|---|---|
| Llama 3.2 11B Vision Instruct | Base model for the structure and placement adapters. This project fine-tunes adapters. It does not pretrain Llama. |
| DINOv2 and CLIP ViT-B/32 | Pretrained image features and part-text embeddings. No separate encoder training step is required. |
| Gaussian Mixture Flow | The CAD geometry model trains within TrAssembler. Its training command is in sections 3–5. |
| PointNet2 | Published category segmentation weights in `data/ckpts/partseg/` support `--eval_partseg`. The repository includes evaluation code and no standalone PointNet2 trainer. |
| SceneAssembler and baseline scripts | Assembly, transfer comparisons and metrics use existing predictions or checkpoints. See [SceneAssembler](SceneAssembler/README.md). |

### Optional standalone GMFlow experiments

These bundled examples train on synthetic checkerboards or ImageNet and are independent of the CAD pipeline. Use a GPU allocation and the [GMFlow environment and data instructions](GMFlow/README.md). Run from `GMFlow/` with that environment active. Choose one of the two checkerboard trainers on a single GPU.

```bash
cd GMFlow
python train_toymodel.py -k 64
# Alternative configuration-based trainer
python train.py configs/gmflow_checkerboard_k64.py --gpu-ids 0
```

For GM-DiT, obtain ImageNet training data and metadata and arrange them under `GMFlow/data/imagenet/` as shown in the linked guide. The following commands require **eight GPUs on one allocated node**. The single-V100 Img2CAD wrappers cannot run this configuration. Run from `GMFlow/` and wait for preprocessing to finish.

```bash
torchrun --nnodes=1 --nproc_per_node=8 tools/prepare_imagenet_dit.py
torchrun --nnodes=1 --nproc_per_node=8 tools/train.py configs/gmflow_imagenet_k8_8gpus.py --launcher pytorch --diff_seed
```
