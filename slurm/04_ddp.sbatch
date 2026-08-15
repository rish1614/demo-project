#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Multi-GPU training with torchrun + DDP.
#
#   sbatch slurm/04_ddp.sbatch configs/exp003_augment.yaml
#
# Note that on Cholec-tinytools this is slower than scripts 01 and 02. A set of
# 1200 images does not require four devices, and the cost of NCCL initialisation
# and gradient reduction is incurred without benefit. This script is provided so
# that the mechanism is understood before a dataset requires it.
#
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=toolcls-ddp
#SBATCH --partition=public
#SBATCH --nodes=1                   # one node; multiple nodes require further configuration
#SBATCH --gres=gpu:2                # 2 GPUs on one node
#SBATCH --ntasks-per-node=1         # one task; torchrun creates the per-device processes
#SBATCH --cpus-per-task=16          # eight per device
#SBATCH --mem=64G
#SBATCH --constraint=v100           # WSAI-04 is the only node with more than three GPUs
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

CONFIG="${1:?usage: sbatch slurm/04_ddp.sbatch <config.yaml>}"
shift || true

module purge
module load conda/base
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/envs/toolcls}"

export CHOLEC_DATA_ROOT="${CHOLEC_DATA_ROOT:-$SLURM_SUBMIT_DIR/data/cholec-tinytools}"

NPROC="${SLURM_GPUS_ON_NODE:-2}"

# Derive the port from the job identifier, so that two jobs on the same node
# cannot both use the default port 29500.
MASTER_PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))

echo "─────────────────────────────────────────────────────────────"
echo "job        : $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "node       : $(hostname)"
echo "gpus       : $NPROC   master_port=$MASTER_PORT"
echo "config     : $CONFIG"
echo "─────────────────────────────────────────────────────────────"
nvidia-smi --query-gpu=index,name --format=csv,noheader || true

cd "$SLURM_SUBMIT_DIR"

# torchrun sets RANK, LOCAL_RANK, and WORLD_SIZE, and starts one process per
# device. This command must not be wrapped in srun when --ntasks-per-node=1,
# since that would start one torchrun per task, each creating NPROC further
# processes.
torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$NPROC" \
  --master_port="$MASTER_PORT" \
  src/train_ddp.py --config "$CONFIG" "$@"

echo "finished   : $(date)"
