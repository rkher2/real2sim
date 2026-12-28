#!/bin/bash
# Convert scanned objects (URDF + .obj meshes) to Isaac Sim USDs: objects/<name>/usd/<link>.usd + .json.
# Runs rl/build_object_usd.py inside the Isaac Lab 2.3.2 Apptainer image (oscar/setup_container.sbatch).
#
#   sbatch oscar/build_objects.sbatch objects/joycon_v3/joycon.urdf [objects/book/book.urdf ...]
#
#SBATCH -J build-objects
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a5000|a5500|geforce3090
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o oscar/logs/build-objects-%j.out

set -euo pipefail
REPO=$SLURM_SUBMIT_DIR
SCR=/oscar/scratch/$USER/isaaclab
SIF=$SCR/isaac-lab_2.3.2.sif
CACHE=$SCR/cache
mkdir -p "$CACHE"/{home,kit_cache,kit_data,kit_logs}
JOB_TMP=${TMPDIR:-/tmp}/isaac_$SLURM_JOB_ID
mkdir -p "$JOB_TMP/kit_data" "$CACHE/kit_logs/$SLURM_JOB_ID"   # per-job Kit config/logs: concurrent jobs sharing them can crash Kit at startup
trap 'rm -rf "$JOB_TMP"' EXIT

export APPTAINERENV_ACCEPT_EULA=Y APPTAINERENV_PRIVACY_CONSENT=Y APPTAINERENV_OMNI_KIT_ACCEPT_EULA=YES
export APPTAINERENV_PYTHONUNBUFFERED=1

for urdf in "$@"; do
    echo "[$(date +%T)] $urdf"
    apptainer exec --nv --cleanenv --containall --home "$CACHE/home" \
        -B "$REPO:$REPO" -B "$JOB_TMP:/tmp" \
        -B "$CACHE/kit_cache:/isaac-sim/kit/cache" -B "$JOB_TMP/kit_data:/isaac-sim/kit/data" \
        -B "$CACHE/kit_logs/$SLURM_JOB_ID:/isaac-sim/kit/logs" \
        --pwd "$REPO" "$SIF" /workspace/isaaclab/_isaac_sim/python.sh rl/build_object_usd.py "$urdf"
done
echo "[$(date +%T)] done"
