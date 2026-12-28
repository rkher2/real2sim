#!/bin/bash
# Build one USD per (collision, visual) case for the Isaac benchmark. CPU only.
# pxr comes from usd-core in $USDCORE (installed by slurm/isaaclab_install.sbatch).
# Submit from the repo root:   sbatch slurm/variants_to_usd.sbatch      (OBJ=book_scan by default)
#SBATCH -J variants_to_usd
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out

set -euo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
. slurm/isaac_env.sh
OBJ=${OBJ:-book_scan}
hostname
RUN_SIM benchmarks/variants_to_usd.py variants/$OBJ --object objects/$OBJ --out usd/$OBJ
ls -la usd/$OBJ
