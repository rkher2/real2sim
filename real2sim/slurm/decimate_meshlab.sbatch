#!/bin/bash
# MeshLab decimation of the visual meshes (CPU). pymeshlab lives in a venv on scratch (created on first run).
#   sbatch slurm/decimate_meshlab.sbatch            (FACES=5000 default)
# then the videos:  sbatch --dependency=afterok:<this job> --export=ALL,OBJ_USD=usd/objects_decimated_meshlab5k,\
#   CONVERT_EXTRA="--visual-dir decimated_meshlab5k --suffix _decimated_meshlab5k",OUT=frames_side,TAG=_side slurm/isaac_video.sbatch
#SBATCH -J decimate_meshlab
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
set -euo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
FACES=${FACES:-5000}
VENV=/oscar/scratch/rkher1/isaac/meshlab_venv
module load python/3.11.11-5e66
[ -x $VENV/bin/python ] || { python3 -m venv $VENV && $VENV/bin/pip install -q --upgrade pip && $VENV/bin/pip install -q pymeshlab; }
$VENV/bin/python -c "import importlib.metadata as m, pymeshlab; print('pymeshlab', m.version('pymeshlab'))"
$VENV/bin/python tools/decimate_meshlab.py objects/book_scan objects/football objects/pencil objects/joycon_v3 \
    --faces $FACES --out decimated_meshlab${FACES%000}k
