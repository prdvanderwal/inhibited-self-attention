#!/bin/bash
#SBATCH -J ISA-ViT-S16-Eval
#SBATCH --output=slurm-%j_x.out
#SBATCH --array=0
#SBATCH -c 8
#SBATCH --time=00-04:00:00
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=48GB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8

set -e
set -x

# Load environment variables from .env
export $(grep -v '^#' $HOME/.env | xargs)

# Activate virtual environment
source "$VENV_PATH/bin/activate"

# Load modules
module load GCC/12.2.0
module load CUDA/12.1.1

# Environment variables
export LD_LIBRARY_PATH=$HOME/venvs/inhibition/lib/python3.11/site-packages/torch/lib:$LD_LIBRARY_PATH
export PYTHONPATH=$PYTHONPATH:$PYTHONPATHPROJECT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1

# Clear Python cache
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete 2>/dev/null || true

# Distributed training variables
BASE_PORT=12346
export MASTER_PORT=$((BASE_PORT + SLURM_ARRAY_TASK_ID))
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

echo "MASTER_ADDR=$MASTER_ADDR"
echo "WORLD_SIZE=$WORLD_SIZE"

# Runtime variables
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SEED=32
SESSION_ID=$(openssl rand -hex 4)

# Paths
TRAIN_SCRIPT="$HOME/inhibited-self-attention/eval.py"
DATASET_NAME="ImageNet"
DATASET_DIR="$TMP_DIR/dataset"

mkdir -p "$DATASET_DIR"

# Extract dataset
SECONDS=0
echo "Extracting ${DATASET_NAME}.tar"
tar -xf "${DATA_STORAGE}/${DATASET_NAME}.tar" -C "$DATASET_DIR"
tar -xf "${DATA_STORAGE}/imagenet_c.tar" -C "$DATASET_DIR"
echo "Time taken to extract dataset: ${SECONDS} seconds"

# Evaluation configuration
COMMON_ARGS="--data-path ${DATASET_DIR} \
             --torchvision-inception-crop \
             --dist-url env:// \
             --report-to wandb \
             --dataset_name in \
             --out_proj_bias \
             --seed ${SEED}"

EXPERIMENT_NAME="${DATASET_NAME}_${TIMESTAMP}_s${SEED}"

# Job array
case ${SLURM_ARRAY_TASK_ID} in

    0)
        torchrun --standalone --nproc_per_node=2 ${TRAIN_SCRIPT} ${COMMON_ARGS} \
            --wandb_tags "ISA-ViT-S/16" "${DATASET_NAME}" "Eval-IN-C" "${DATASET_NAME}" "s${SEED}" \
            --inhibition \
            --name "ISA-ViT-S_${EXPERIMENT_NAME}" \
            --resume_paths ${CHECKPOINT_ISA_VIT_S} \
            --multiple_seeds 32
        ;;
esac

echo "script finished"

END
