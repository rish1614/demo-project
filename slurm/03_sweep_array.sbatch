#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Run the entire experiment grid from a single submission, using a job array.
#
#   sbatch slurm/03_sweep_array.sbatch
#
# Slurm executes this script once per array index, with $SLURM_ARRAY_TASK_ID set
# to 0, 1, 2, and so on. Each task selects its own configuration from the list
# below.
#
# The advantages of an array over separate sbatch submissions:
#   - a single job identifier for monitoring, cancellation, and reporting, so
#     that scancel 12345 terminates every task;
#   - the scheduler backfills the tasks independently, so each begins as capacity
#     becomes available;
#   - adding a further experiment requires one additional line rather than a new
#     script.
#
# Concerning the one-GPU limit: students and interns may hold one GPU at a time,
# so these tasks execute sequentially rather than concurrently, and the later
# ones remain PENDING with the reason QOSMaxGRESPerUser. This is expected
# behaviour rather than an error. Writing --array=0-4%1 states it explicitly.
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=sweep
#SBATCH --partition=public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-4                 # five tasks; 0-4%1 limits concurrency to one
#SBATCH --output=logs/%x-%A_%a.out  # %A = array job id, %a = task index
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
mkdir -p logs

# The grid. Index N of this list is executed by array task N.
CONFIGS=(
  configs/exp001_baseline.yaml
  configs/exp002_class_weights.yaml
  configs/exp003_augment.yaml
  configs/exp004_augment_only.yaml
  configs/exp005_augment_long.yaml
)

CONFIG="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"

module purge
module load conda/base
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/envs/toolcls}"

export CHOLEC_DATA_ROOT="${CHOLEC_DATA_ROOT:-$SLURM_SUBMIT_DIR/data/cholec-tinytools}"

echo "─────────────────────────────────────────────────────────────"
echo "array task : $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
echo "config     : $CONFIG"
echo "node       : $(hostname)"
echo "─────────────────────────────────────────────────────────────"

cd "$SLURM_SUBMIT_DIR"
python src/train.py --config "$CONFIG"

# When every task has completed:
#   python scripts/collect_results.py
#   git add results/results.csv && git commit -m "results: 2x2 imbalance grid"

# ── Varying a single parameter without writing N configuration files ────────
# Where five learning rates are required rather than five distinct hypotheses,
# the --set option is appropriate:
#
#   #SBATCH --array=0-4
#   LRS=(0.01 0.005 0.001 0.0005 0.0001)
#   LR=${LRS[$SLURM_ARRAY_TASK_ID]}
#   python src/train.py --config configs/exp001_baseline.yaml \
#          --set train.lr=$LR --set run.name=lr_$LR
#
# The --set option should be reserved for scans over a single axis. Any setting
# that is to be retained should be promoted to a configuration file, so that it
# is recorded in version control with a name and a description.
