#!/bin/bash
# Stage 6b only: LOD / texture / collision variants of a finished sim object (rerun after a failed s56 job).
#   sbatch s6_variants.sbatch OBJ          e.g. baseball  -> variants/OBJ_scan
#SBATCH -J v2m-variants
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /oscar/scratch/rkher1/scans/baseball/logs/%x_%j.out
set -euo pipefail
OBJ=$1; R=/oscar/scratch/rkher1/gigatrap_real2sim; PY=/oscar/scratch/rkher1/v2m/.venv/bin/python
cd $R
rm -rf variants/${OBJ}_scan.partial; [ -d variants/${OBJ}_scan ] && mv variants/${OBJ}_scan variants/${OBJ}_scan.partial
time $PY -I tools/make_variants.py objects/${OBJ}_scan --out variants/${OBJ}_scan --faces 20 5 1 --tex 2048 512 128
rm -rf variants/${OBJ}_scan.partial
ls variants/${OBJ}_scan; cat variants/${OBJ}_scan/manifest.json | head -40
