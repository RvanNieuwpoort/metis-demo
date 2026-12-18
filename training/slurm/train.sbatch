#!/usr/bin/env bash
# Slurm job: train the RFI model on one GPU node (training/train_job.sh).
#
# Once, on the frontend (internet, no GPU needed), from the repository root:
#     FOR_GPU=1 training/prepare.sh
# Then submit, also from the repository root:
#     sbatch training/slurm/train.sbatch
#     sbatch --partition=gpu --time=08:00:00 training/slurm/train.sbatch   # override #SBATCH lines
#     BATCH=48 EXTRA="--no-compile" sbatch training/slurm/train.sbatch     # train_job.sh variables
#     STAGE=1 sbatch training/slurm/train.sbatch     # copy the dataset to node-local disk first
#     PATIENCE=20 sbatch training/slurm/train.sbatch # continue a run that stopped early
#   Variables only reach the job if they are on the sbatch line itself (or exported). If your
#   cluster does not pass your environment on, use: sbatch --export=ALL,PATIENCE=20 ...
# Follow it: squeue --me; tail -f slurm-rfi-train-<jobid>.out
#
# Time limit reached? Submit again: training continues from checkpoints/last.pth (per epoch).
# Or queue a follow-up job right away that starts when this one ends:
#     sbatch --dependency=afterany:<jobid> training/slurm/train.sbatch
#
#SBATCH --job-name=rfi-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
##SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-rfi-train-%j.out
#
# Site-specific: most clusters need some of these (ask your HPC documentation). Remove one '#'
# to enable a line:
#SBATCH --partition=gpu_h100
##SBATCH --account=<project>
##SBATCH --gres=gpu:A5000-Ada:1
##SBATCH --constraint=<feature>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f training/train_job.sh ]] || { echo "ERROR: submit from the repository root" >&2; exit 1; }

# If your cluster needs modules for Python, load them here (the PyTorch wheels bring their own
# CUDA libraries, so a CUDA module is normally not needed):
# module load Python/3.12

echo "job ${SLURM_JOB_ID:-?} on $(hostname) at $(date), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null \
  || echo "nvidia-smi not available on this node"
export REQUIRE_GPU=1
exec training/train_job.sh
