#!/bin/bash
# Smoke test: one case, 50 steps, physics-only then camera.  sbatch slurm/isaac_smoke.sbatch   (CASE=box:box_plain)
#SBATCH -J isaac_smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x_%j.out

set -uo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
. slurm/isaac_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
CASE=${CASE:-box:box_plain}
OUT=results/smoke_${SLURM_JOB_ID}.jsonl; mkdir -p results
echo "=== $CASE physics-only";  RUN benchmarks/isaac_bench.py --usd-index usd/book_scan/index.json --case $CASE --steps 50 --warmup 10 --out $OUT; echo "exit=$?"
echo "=== $CASE camera";        RUN benchmarks/isaac_bench.py --usd-index usd/book_scan/index.json --case $CASE --steps 50 --warmup 10 --camera --out $OUT; echo "exit=$?"
cat $OUT 2>/dev/null
