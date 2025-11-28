#!/bin/bash
#SBATCH -J ISA-ViT-S/16
#SBATCH --output=slurm-%j_x.out
#SBATCH --array=0-1
#SBATCH -c 8
#SBATCH --time=03-00:00:00
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=48GB
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8

# Load environment variables from .env
export $(grep -v '^#' $HOME/inhibited-self-attention/.env | xargs)

# Activate virtual environment
source "$VENV_PATH/bin/activate"

# Set distributed training variables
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
TRAIN_SCRIPT="$HOME/inhibited-self-attention/main.py"
DATASET_NAME="ImageNet"
DATASET_DIR="$TMPDIR/dataset/"


mkdir -p "$TMPDIR/dataset"

# Extract dataset
SECONDS=0
echo "Extracting ${DATASET_NAME}.tar"
tar -xf "${DATA_STORAGE}/${DATASET_NAME}.tar" -C "$TMPDIR/dataset"
echo "Time taken to extract dataset: ${SECONDS} seconds"

# Training configuration
COMMON_ARGS="${DATASET_DIR} --torchvision-inception-crop --dist-url env:// \
             --report-to wandb --dataset_name in --out_proj_bias \
             --seed ${SEED} --epochs 90"
EXPERIMENT_NAME="${DATASET_NAME}_${TIMESTAMP}_s${SEED}"

# Initialize job array
case ${SLURM_ARRAY_TASK_ID} in
0) srun python3 ${TRAIN_SCRIPT} ${COMMON_ARGS}  --wandb_tags ISA-ViT-S/16 ${DATASET_NAME} Train ${DATASET_NAME}} "s${SEED}" --inhibition --name "ISA-ViT-S_${EXPERIMENT_NAME}";; 
1) srun python3 ${TRAIN_SCRIPT} ${COMMON_ARGS}  --wandb_tags ViT-S/16 ${DATASET_NAME} Train ${DATASET_NAME}} "s${SEED}" --name "ViT-S_${EXPERIMENT_NAME}";; 
esac

echo "script finished"

<<'END'



