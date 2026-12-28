#!/bin/bash
# One-time: build the Isaac Lab 2.3.2 (Isaac Sim 5.1) Apptainer image on scratch, then check that the
# rsl-rl-lib version the repo pins (3.1.2) is what the container ships; if not, pip-install it into a
# side directory on scratch that train_lift.sbatch puts on PYTHONPATH.
#
#   sbatch oscar/setup_container.sbatch        (from the repo root)
#
#SBATCH -J isaaclab-build
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o oscar/logs/setup-%j.out

set -euo pipefail
SCR=/oscar/scratch/$USER/isaaclab
SIF=$SCR/isaac-lab_2.3.2.sif
mkdir -p "$SCR"

# Layer cache + build temp on scratch (the image is ~15 GB; home is nearly full). Removed at the end.
BUILD_TMP=$SCR/build_tmp_$SLURM_JOB_ID
mkdir -p "$BUILD_TMP"
export APPTAINER_CACHEDIR=$BUILD_TMP/cache
export APPTAINER_TMPDIR=$BUILD_TMP/tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$BUILD_TMP"' EXIT

if [ ! -f "$SIF" ]; then
    echo "[$(date +%T)] building $SIF"
    apptainer build "$SIF" docker://nvcr.io/nvidia/isaac-lab:2.3.2
fi
ls -lh "$SIF"

echo "[$(date +%T)] versions inside the container:"
apptainer exec --cleanenv "$SIF" /workspace/isaaclab/_isaac_sim/python.sh -c '
import importlib.metadata as m
for p in ("isaaclab", "isaaclab_rl", "isaaclab_tasks", "rsl-rl-lib", "torch", "tensordict"):
    try: print(f"  {p:16s}", m.version(p))
    except m.PackageNotFoundError: print(f"  {p:16s} MISSING")
'

RSL=$(apptainer exec --cleanenv "$SIF" /workspace/isaaclab/_isaac_sim/python.sh -c \
      'import importlib.metadata as m; print(m.version("rsl-rl-lib"))' 2>/dev/null || echo none)
if [ "$RSL" != "3.1.2" ]; then
    echo "[$(date +%T)] container has rsl-rl-lib $RSL; installing 3.1.2 into $SCR/pylib"
    apptainer exec --cleanenv "$SIF" /workspace/isaaclab/_isaac_sim/python.sh -m pip install \
        --no-deps --target "$SCR/pylib" rsl-rl-lib==3.1.2
fi
echo "[$(date +%T)] setup done"
