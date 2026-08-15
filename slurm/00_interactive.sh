#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Reference commands for srun on the WSAI cluster. This file is not intended to
# be executed. Copy the required line into a terminal on 10.24.6.55.
# ─────────────────────────────────────────────────────────────────────────────

# ── An interactive shell on a GPU node ──────────────────────────────────────
# The --pty bash option is what makes the session interactive. Without it, srun
# executes a single command and exits.
srun -p public --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash

# Request a specific GPU generation using the node features:
#   k80,kepler   -> WSAI-01, WSAI-02   (2x Tesla K80,   12 GB each)
#   1080ti,pascal-> WSAI-03            (3x GTX 1080Ti,  11 GB each)
#   v100,volta   -> WSAI-04            (8x Tesla V100,  32 GB each)
srun -p public --gres=gpu:1 --constraint=v100 --cpus-per-task=8 --mem=32G \
     --time=02:00:00 --pty bash

# CPU-only work. WSAI-05 provides 40 cores and no GPU, so using it leaves the
# GPU nodes available to others:
srun -p public --cpus-per-task=8 --mem=16G --time=01:00:00 --pty bash

# ── Once the session has started on the compute node ────────────────────────
# Confirm that a GPU was allocated. Empty output indicates that --gres was omitted.
nvidia-smi

# Load the required software. Consult 'module avail' rather than assuming versions.
module purge
module load cuda/12.4          # select the version appropriate to the node
module load conda/base

# Verify that torch detects the GPU before submitting a job of two days
python -c "import torch; print(torch.__version__, torch.cuda.is_available(),
           torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# ── Run the preliminary check, which takes about 30 seconds ─────────────────
cd "$SLURM_SUBMIT_DIR" 2>/dev/null || cd ~/demo-project
export CHOLEC_DATA_ROOT=/storage/projects/<professor>/<project>/data/cholec-tinytools
python src/train.py --config configs/smoke.yaml

# ── Ending the session ──────────────────────────────────────────────────────
# The exit command, or Ctrl-D, releases the allocation. An idle allocation should
# not be retained, since other users are queued for the same device.
exit

# ── Executing a single command without an interactive shell ─────────────────
srun -p public --gres=gpu:1 --time=00:10:00 nvidia-smi
srun -p public --gres=gpu:1 --time=00:30:00 \
     python src/train.py --config configs/smoke.yaml
