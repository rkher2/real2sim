#!/bin/bash
# Drawer benchmark smoke test (Isaac Lab 2.3.2): 16 envs x short run per asset, then camera runs with saved frames.
# (The asset probe that used to run first is benchmarks/articulated_probe.py -> results/articulated_probe.json.)
#   sbatch slurm/drawer_smoke.sbatch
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
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
OUT=results/drawer_smoke_${SLURM_JOB_ID}.jsonl
# each case in its own shell with a timeout: a Kit hang (startup or shutdown) costs 10 min, not the whole job
case_run() { timeout 10m bash -c ". slurm/isaaclab232_env.sh; RUN benchmarks/isaac_drawer_bench.py $* --out $OUT"; echo "exit=$?"; }
for A in boxes real_hi real_lo sektion; do
  echo "=== $A physics $(date +%T)"; case_run --asset $A --num-envs 16 --steps 120 --warmup 30
done
for A in real_hi sektion; do
  echo "=== $A camera + frames $(date +%T)"
  case_run --asset $A --num-envs 16 --steps 60 --warmup 30 --camera --cam-px 256 --save-frames 4
done
cat $OUT
