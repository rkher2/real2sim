#!/bin/bash
# Inspect Isaac's drawer/cabinet assets (Sektion) + PhysX mimic schema.   sbatch slurm/articulated_probe.sbatch
#SBATCH -J art_probe
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
. slurm/isaaclab232_env.sh   # Isaac Lab 2.3.2 / Isaac Sim 5.1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
RUN benchmarks/articulated_probe.py --out results/articulated_probe.json \
    --usd $PWD/articulated/drawer/usd/drawer_boxes.usda $PWD/articulated/drawer/usd/drawer_real_hi.usda
echo "exit=$?"
