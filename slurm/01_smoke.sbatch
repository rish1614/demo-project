#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# The preliminary check, submitted as a batch job. This should be run once after
# every change of environment.
#   sbatch slurm/01_smoke.sbatch
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=smoke
#SBATCH --partition=public          # the only partition on WSAI; also the default
#SBATCH --gres=gpu:1                # without this the job receives no GPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00             # short jobs are backfilled and start sooner
#SBATCH --output=logs/%x-%j.out     # logs/smoke-12345.out
#SBATCH --error=logs/%x-%j.err

# Terminate at the first error. Without -e, a failed module load would still
# proceed to python, which then fails some twenty lines later with an unrelated
# and misleading message.
set -euo pipefail

mkdir -p logs

# ── Environment ──────────────────────────────────────────────────────────────
# Always purge first. Modules inherited from the login shell cause version
# conflicts that become apparent only on the compute node.
module purge
module load conda/base
# module load cuda/12.4             # uncomment + match your node, see `module avail`

# conda activate requires the shell hook within a non-interactive job
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/envs/toolcls}"

# ── The location of the data, staged once on the login node ─────────────────
export CHOLEC_DATA_ROOT="${CHOLEC_DATA_ROOT:-$SLURM_SUBMIT_DIR/data/cholec-tinytools}"

# ── A header, so that the log remains intelligible some months later ────────
echo "─────────────────────────────────────────────────────────────"
echo "job        : $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "node       : $(hostname)"
echo "gpus       : ${SLURM_GPUS_ON_NODE:-none} / cpus: ${SLURM_CPUS_PER_TASK:-?}"
echo "submit dir : $SLURM_SUBMIT_DIR"
echo "data       : $CHOLEC_DATA_ROOT"
echo "git        : $(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "started    : $(date)"
echo "─────────────────────────────────────────────────────────────"
nvidia-smi || echo "WARNING: nvidia-smi failed. Confirm that --gres=gpu:1 was requested."

cd "$SLURM_SUBMIT_DIR"
python src/train.py --config configs/smoke.yaml

echo "finished   : $(date)"
