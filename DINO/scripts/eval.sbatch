#!/bin/bash
#SBATCH -J DINO-COCO-ISA-EVAL
#SBATCH --output=slurm-%j_x.out
#SBATCH -c 8
#SBATCH --time=00-04:00:00
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=96GB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8

set -e
set -x

# Activate virtual environment
source $HOME/venvs/inhibition/bin/activate

# Load required modules
module load GCC/12.2.0
module load CUDA/12.1.1

# Environment variables
export LD_LIBRARY_PATH=/home4/p315895/venvs/inhibition/lib/python3.11/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$PYTHONPATH:/home4/p315895/afa_adapt/DINO/models/dino/ops
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1

# Set distributed evaluation variables
BASE_PORT=12346
export MASTER_PORT=$((BASE_PORT + SLURM_ARRAY_TASK_ID))
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

echo "MASTER_ADDR=$MASTER_ADDR"
echo "WORLD_SIZE=$WORLD_SIZE"

# Runtime variables
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SEED=4
SESSION_ID=$(openssl rand -hex 4)
DATASET_NAME="coco"

# Pretrained backbone weights paths
ISA_PRETRAINED_WEIGHTS="/scratch/p315895/checkpoints/ISA-ViT/ImageNet/ViT-S/inhibition/s32/inhibition_value/model_best.pth.tar"
NORMAL_PRETRAINED_WEIGHTS="/scratch/p315895/checkpoints/ISA-ViT/ImageNet/ViT-S/normal/s32/model_best.pth.tar"

# Trained DINO model weights paths
ISA_DINO_WEIGHTS="/scratch/p315895/checkpoints/ISA-ViT/COCO/ISA-DINO/s5/model_best.pth.tar"
NORMAL_DINO_WEIGHTS="/scratch/p315895/checkpoints/ISA-ViT/COCO/DINO/s4/model_best.pth.tar"

# Setup dataset directory
DATASET_DIR="$TMPDIR/dataset/${DATASET_NAME}"
mkdir -p "$TMPDIR/dataset"

# Dataset extraction
SECONDS=0
echo "Extracting ${DATASET_NAME}.tar"
mkdir -p "$TMPDIR/dataset/coco"
mkdir -p "$TMPDIR/dataset/coco-b"

tar -xf /scratch/p315895/datasets/${DATASET_NAME}.tar -C "$TMPDIR/dataset/coco"
tar --warning=no-unknown-keyword -xf /scratch/p315895/datasets/coco-b-full.tar \
    -C "$TMPDIR/dataset/coco-b" --strip-components=1

echo "Time taken to extract dataset: ${SECONDS} seconds"

# Common evaluation arguments
COMMON_ARGS="--config_file config/DINO/ISA-DINO-COCO.py \
             --dataset_file coco \
             --data_path ${DATASET_DIR} \
             --num_workers 8 \
             --amp \
             --accum_iter 2 \
             --warmup_epochs 0.5 \
             --strong_aug \
             --eval"

EXPERIMENT_NAME="${DATASET_NAME}_${TIMESTAMP}_s${SEED}"

# ----------------------
# Evaluation: ISA model
# ----------------------
torchrun --standalone --nproc_per_node=2 main.py \
    ${COMMON_ARGS} \
    --output_dir ./output/ISA/${EXPERIMENT_NAME} \
    --inhibition \
    --pretrain_model_path ${ISA_PRETRAINED_WEIGHTS} \
    --name "ISA-${EXPERIMENT_NAME}" \
    --wandb_tags ISA-DINO ${DATASET_NAME} Eval COCO-B-full s${SEED} \
    --resume ${ISA_DINO_WEIGHTS}

# -------------------------
# Evaluation: Normal model
# -------------------------
torchrun --standalone --nproc_per_node=2 main.py \
    ${COMMON_ARGS} \
    --output_dir ./output/Normal/${EXPERIMENT_NAME} \
    --pretrain_model_path ${NORMAL_PRETRAINED_WEIGHTS} \
    --name "Normal-${EXPERIMENT_NAME}" \
    --wandb_tags ViT-DINO ${DATASET_NAME} Eval COCO-B-full s${SEED} \
    --resume ${NORMAL_DINO_WEIGHTS}

echo "Completed eval"
