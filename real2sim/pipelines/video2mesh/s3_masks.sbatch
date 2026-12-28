#!/bin/bash
# Stage 3: SAM 2 masks for every clip of one object (clicks in ~/scratch/scans/OBJ/clicks.json).
#   sbatch s3_masks.sbatch OBJ a b
#SBATCH -J v2m-masks
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o /oscar/scratch/rkher1/scans/baseball/logs/%x_%j.out
set -euo pipefail
P=/oscar/scratch/rkher1/gigatrap_real2sim/pipelines/video2mesh; PY=/oscar/scratch/rkher1/v2m/.venv/bin/python
OBJ=$1; shift; W=/oscar/scratch/rkher1/scans/$OBJ
cd /oscar/scratch/rkher1/v2m/sam2   # hydra finds configs/ relative to the sam2 package
for t in "$@"; do $PY $P/s3_masks.py $W/clip_$t $W/clicks.json $t; done
