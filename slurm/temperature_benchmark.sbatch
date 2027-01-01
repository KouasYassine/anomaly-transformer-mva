#!/usr/bin/env bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/temperature_benchmarks/slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
dataset="${1:?Supply MSL, SMAP, PSM, or SWaT}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
exec "$HOME/miniconda3/envs/robotic/bin/python" -u -m src.experiments \
    --dataset "$dataset" --mode full --device cuda --batch-size 32 \
    --output results/temperature_benchmarks
