#!/bin/bash
# Isaac Lab throughput benchmark: one repeat (RUN_ID) of every case, physics-only and/or tiled camera.
# Isaac Lab v3.0.0-EA on the Isaac Sim 6.1 container (see slurm/isaac_env.sh, slurm/isaaclab_install.sbatch).
# Submit the 3 repeats in parallel, all on one card model, from the repo root:
#   for R in 0 1 2; do sbatch --constraint=a5000 --export=ALL,RUN_ID=$R,STAMP=$(date +%Y%m%d) slurm/isaac_bench.sbatch; done
#   python3 benchmarks/summarize.py results/isaac_book_scan_<STAMP>_run*.jsonl
#
# Matrix reductions (approved Nov 12 to cut runtime):
#   - visual-sweep cases (collision=box, visual!=box_plain): physics-only only on RUN_ID 0 (physics identical by construction)
#   - collision-sweep cases (hull/decomp:box_plain): no camera run (renders the same plain box as box:box_plain)
#   - box:scan_{20k,5k,1k}_t512 dropped (keep 128 and 2048 px ends); end-to-end decomp:scan_5k_t512 kept
#   - 600 timed steps (was 1200)
#SBATCH -J isaac_bench
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"     # 24 GB cards; override with --constraint=a5000 to pin one model
#SBATCH -c 4                                         # norm-gpu QOS: 12 CPUs / 2 GPUs per user -> 4 lets 2 jobs + video fit
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out

set -uo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
mkdir -p logs results
. slurm/isaac_env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

OBJ=${OBJ:-book_scan}; RUN_ID=${RUN_ID:-0}; STEPS=${STEPS:-600}; STAMP=${STAMP:-$(date +%Y%m%d)}
INDEX=usd/$OBJ/index.json
OUT=results/isaac_${OBJ}_${STAMP}_run${RUN_ID}.jsonl

[ -f "$INDEX" ] || RUN_SIM benchmarks/variants_to_usd.py variants/$OBJ --object objects/$OBJ --out usd/$OBJ

for CASE in $(python3 -c "import json;print(' '.join(json.load(open('$INDEX'))))"); do
  COL=${CASE%%:*}; VIS=${CASE#*:}
  case "$CASE" in box:scan_*_t512) echo "--- skip $CASE (512 px dropped)"; continue;; esac
  DO_PHYS=1; DO_CAM=1
  [ "$COL" = box ] && [ "$VIS" != box_plain ] && [ "$RUN_ID" != 0 ] && DO_PHYS=0
  [ "$COL" != box ] && [ "$VIS" = box_plain ] && DO_CAM=0
  if [ $DO_PHYS = 1 ]; then
    echo "=== run $RUN_ID  $CASE  physics-only  $(date +%T)"
    RUN benchmarks/isaac_bench.py --usd-index $INDEX --case $CASE --steps $STEPS --run $RUN_ID --out $OUT || echo "FAILED $CASE physics run $RUN_ID"
  fi
  if [ $DO_CAM = 1 ]; then
    echo "=== run $RUN_ID  $CASE  + tiled camera  $(date +%T)"
    RUN benchmarks/isaac_bench.py --usd-index $INDEX --case $CASE --steps $STEPS --run $RUN_ID --camera --out $OUT || echo "FAILED $CASE camera run $RUN_ID"
  fi
done
echo "done $(date +%T)"
