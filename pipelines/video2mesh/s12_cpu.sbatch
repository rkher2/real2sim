#!/bin/bash
# Stages 1-2 (frames + COLMAP poses) for every clip of one object, CPU.
#   sbatch s12_cpu.sbatch OBJ "VIDEO1" ["VIDEO2"]   -> ~/scratch/scans/OBJ/clip_{a,b}/
#SBATCH -J v2m-poses
#SBATCH -p batch
#SBATCH -c 24
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o /oscar/scratch/rkher1/scans/baseball/logs/%x_%j.out
set -euo pipefail
P=/oscar/scratch/rkher1/gigatrap_real2sim/pipelines/video2mesh; PY=/oscar/scratch/rkher1/v2m/.venv/bin/python
OBJ=$1; shift; W=/oscar/scratch/rkher1/scans/$OBJ; tags=(a b c d); i=0
for V in "$@"; do
  C=$W/clip_${tags[$i]}; mkdir -p $C; i=$((i+1))
  $PY -I $P/s1_frames.py "$V" $C
  $PY -I $P/s2_poses.py $C --threads $SLURM_CPUS_PER_TASK | tail -n 40
done
