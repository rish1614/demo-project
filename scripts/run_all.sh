#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Run every experiment configuration in sequence, then aggregate the results.
#
#   bash scripts/run_all.sh
#
# This is the single-machine procedure, appropriate for a local workstation with
# a GPU, or within one interactive srun allocation. On the cluster the job array
# is preferable:
#
#   sbatch slurm/03_sweep_array.sbatch
#
# since that permits the scheduler to backfill the tasks independently, rather
# than holding a single allocation for the entire sequence.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CHOLEC_DATA_ROOT="${CHOLEC_DATA_ROOT:-$PWD/../cholec-tinytools}"

if [ ! -d "$CHOLEC_DATA_ROOT/train" ]; then
  echo "Dataset not found at $CHOLEC_DATA_ROOT" >&2
  echo "Run:  bash scripts/get_data.sh" >&2
  exit 1
fi

CONFIGS=(
  configs/exp001_baseline.yaml
  configs/exp002_class_weights.yaml
  configs/exp003_augment.yaml
  configs/exp004_augment_only.yaml
  configs/exp005_augment_long.yaml
)

echo "Data: $CHOLEC_DATA_ROOT"
echo "Running ${#CONFIGS[@]} experiments ..."
echo

for config in "${CONFIGS[@]}"; do
  echo "═══ $config ═══"
  python src/train.py --config "$config"
  echo
done

python scripts/collect_results.py
