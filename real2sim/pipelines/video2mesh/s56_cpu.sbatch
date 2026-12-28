#!/bin/bash
# Stages 5-6 for a two-clip round object: merge/clean/scale/texture, then sim assets + LOD variants.
#   sbatch s56_cpu.sbatch OBJ DIAMETER_MM MASS_G      e.g. baseball 73.8 145.5
#SBATCH -J v2m-sim
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o /oscar/scratch/rkher1/scans/baseball/logs/%x_%j.out
set -euo pipefail
OBJ=$1; D=$2; M=$3; W=/oscar/scratch/rkher1/scans/$OBJ; R=/oscar/scratch/rkher1/gigatrap_real2sim
PY=/oscar/scratch/rkher1/v2m/.venv/bin/python; P=$R/pipelines/video2mesh
time $PY -I $P/s5_ball_merge.py $W --diameter-mm $D --name $OBJ
L=$(python3 -c "print(round($D/10, 3))")
cd $R
# new folders only (objects/baseball is the earlier primitive and is left alone)
[ -d objects/${OBJ}_scan ] || time $PY -I tools/scan_to_sim.py $W/merge/$OBJ.obj --mass-g $M --longest-cm $L \
     --name ${OBJ}_scan --out objects/${OBJ}_scan --pose 0
[ -d variants/${OBJ}_scan ] || time $PY -I tools/make_variants.py objects/${OBJ}_scan --out variants/${OBJ}_scan \
     --faces 20 5 1 --tex 2048 512 128
ls objects/${OBJ}_scan variants/${OBJ}_scan
