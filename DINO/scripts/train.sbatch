#!/bin/bash
#SBATCH -J DINO-COCO-ISA
#SBATCH --output=slurm-%j_x.out
#SBATCH --array=0
#SBATCH -c 8
#SBATCH --time=01-00:00:00
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=144GB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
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

# Clear Python cache
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete 2>/dev/null || true

# Set distributed training variables
BASE_PORT=12346
export MASTER_PORT=$((BASE_PORT + SLURM_ARRAY_TASK_ID))
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

echo "MASTER_ADDR=$MASTER_ADDR"
echo "WORLD_SIZE=$WORLD_SIZE"

# Runtime variables
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SEED=3
SESSION_ID=$(openssl rand -hex 4)
DATASET_NAME="coco"
PRETRAINED_WEIGHTS="/scratch/p315895/checkpoints/ISA-ViT/ImageNet/ViT-S/inhibition/s32/inhibition_value/model_best.pth.tar"

# Setup directories
echo "Current directory: $(pwd)"
mkdir -p ./logs

# Dataset extraction
DATASET_DIR="$TMPDIR/dataset/${DATASET_NAME}"
mkdir -p "$TMPDIR/dataset"

SECONDS=0
echo "Extracting ${DATASET_NAME}.tar"
mkdir -p "$TMPDIR/dataset/coco"
tar -xf /scratch/p315895/datasets/${DATASET_NAME}.tar -C "$TMPDIR/dataset/coco"
echo "Time taken to extract dataset: ${SECONDS} seconds"

# Common training arguments
COMMON_ARGS="--config_file config/DINO/ISA-DINO-COCO.py \
             --dataset_file coco \
             --data_path ${DATASET_DIR} \
             --num_workers 8 \
             --amp \
             --accum_iter 2 \
             --warmup_epochs 0.5 \
             --strong_aug"

EXPERIMENT_NAME="${DATASET_NAME}_${TIMESTAMP}_s${SEED}"

# Job array configuration
case ${SLURM_ARRAY_TASK_ID} in
    0) 
        torchrun --standalone --nproc_per_node=4 main.py \
            ${COMMON_ARGS} \
            --output_dir ./output/ISA/${EXPERIMENT_NAME} \
            --inhibition \
            --pretrain_model_path ${PRETRAINED_WEIGHTS} \
            --name "ISA-${EXPERIMENT_NAME}" \
            --wandb_tags ISA-DINO ${DATASET_NAME} s${SEED} \
            --seed 21
        ;;
esac
