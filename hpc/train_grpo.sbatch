#!/bin/bash
# Run GRPO of the tool student on the GPU, with the WebShop catalog in the same process.
# Submit from HPC3 (g17): sbatch hpc/train_grpo.sbatch checkpoints/<sft run>/checkpoint-<step> [--max-steps 2]

#SBATCH --job-name=train-grpo
#SBATCH --partition=gpuqm
#SBATCH --gres=gpu:a100:1                    # A100 nodes cs001-cs004; the P100s are too old for CUDA 13
#SBATCH --exclude=cs002                      # its GPUs give CUDA error 999 to new processes (Nov 2026)
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G                            # the catalog takes about 14 GB
#SBATCH --time=2-00:00:00
#SBATCH --output=hpc/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
apptainer exec --nv --env HF_HUB_OFFLINE=1 --env PYTHONUNBUFFERED=1 --env JAVA_HOME=$HOME/jdk \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/containers/python.sif \
  .venv/bin/python -m src.training.train_grpo "$@"
