#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Train one experiment.
#
#   sbatch slurm/02_train.sbatch configs/exp001_baseline.yaml
#   sbatch slurm/02_train.sbatch configs/exp003_augment.yaml
#
# Note that the configuration file is supplied as an argument rather than
# written into the script. A single job script therefore serves every
# experiment, so that the script itself does not change and does not require
# repeated modification and commitment.
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=toolcls
#SBATCH --partition=public
#SBATCH --gres=gpu:1                # students and interns may hold one GPU at a time
#SBATCH --constraint=v100           # v100, 1080ti, or k80; omit to accept any GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00             # the WSAI limit is two days; request what is required
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=END,FAIL        # optional; requires the address below
##SBATCH --mail-user=you@dsai.iitm.ac.in

set -euo pipefail
mkdir -p logs

CONFIG="${1:?usage: sbatch slurm/02_train.sbatch <config.yaml> [--set k=v ...]}"
shift || true

module purge
module load conda/base
# module load cuda/12.4

eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/envs/toolcls}"

export CHOLEC_DATA_ROOT="${CHOLEC_DATA_ROOT:-$SLURM_SUBMIT_DIR/data/cholec-tinytools}"

echo "─────────────────────────────────────────────────────────────"
echo "job        : $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "node       : $(hostname)   gpus=${SLURM_GPUS_ON_NODE:-0} cpus=${SLURM_CPUS_PER_TASK:-?}"
echo "config     : $CONFIG $*"
echo "git        : $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "started    : $(date)"
echo "─────────────────────────────────────────────────────────────"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$SLURM_SUBMIT_DIR"
python src/train.py --config "$CONFIG" "$@"

echo "finished   : $(date)"
# Afterwards, seff $SLURM_JOB_ID reports whether memory or CPUs were over-requested.
