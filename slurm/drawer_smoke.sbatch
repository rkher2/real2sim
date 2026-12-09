#!/bin/bash
# Drawer benchmark smoke test (Isaac Lab 2.3.2): asset probe, then 16 envs x short run per asset, then one camera run
# with saved frames.   sbatch slurm/drawer_smoke.sbatch
#SBATCH -J drawer_smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
mkdir -p logs results
. slurm/isaaclab232_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
OUT=results/drawer_smoke_${SLURM_JOB_ID}.jsonl
echo "=== probe $(date +%T)"
RUN benchmarks/articulated_probe.py --out results/articulated_probe.json \
    --usd $PWD/articulated/drawer/usd/drawer_boxes.usda $PWD/articulated/drawer/usd/drawer_real_hi.usda; echo "exit=$?"
for A in boxes real_hi real_lo sektion; do
  echo "=== $A physics $(date +%T)"
  RUN benchmarks/isaac_drawer_bench.py --asset $A --num-envs 16 --steps 120 --warmup 30 --out $OUT; echo "exit=$?"
done
echo "=== real_hi camera + frames $(date +%T)"
RUN benchmarks/isaac_drawer_bench.py --asset real_hi --num-envs 16 --steps 60 --warmup 30 --camera --cam-px 256 --save-frames 4 --out $OUT; echo "exit=$?"
echo "=== sektion camera + frames $(date +%T)"
RUN benchmarks/isaac_drawer_bench.py --asset sektion --num-envs 16 --steps 60 --warmup 30 --camera --cam-px 256 --save-frames 4 --out $OUT; echo "exit=$?"
cat $OUT
