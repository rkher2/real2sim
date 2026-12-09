#!/bin/bash
# One-time: install Isaac Lab v3.0.0-EA (checkout at $ISAACLAB) against the Isaac Sim 6.1 container.
# Packages go to $PYUSER on scratch (persistent). Needs internet (pip). CPU node is enough.
#SBATCH -J isaaclab_install
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x_%j.out

set -euo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
. slurm/isaac_env.sh
hostname
[ -L "$ISAACLAB/_isaac_sim" ] || ln -s /isaac-sim "$ISAACLAB/_isaac_sim"
"${APPT[@]}" bash -c "
  set -e
  PIP_USER=0 /isaac-sim/python.sh -m pip install --target $USDCORE usd-core   # pxr for the CPU-only USD build
  /isaac-sim/python.sh -m pip install cmake           # avoids the installer's 'sudo apt-get install cmake'
  which cmake && cmake --version | head -1
  # 'core' only: the default 'all' adds teleop, whose imgui dep needs g++ (absent in the container) - not needed here
  cd $ISAACLAB && ./isaaclab.sh --install core
  echo '--- import check'
  cd $ISAACLAB && ./isaaclab.sh -p -c 'import torch, isaaclab, isaaclab_physx; print(\"torch\", torch.__version__, torch.__file__); print(\"isaaclab\", isaaclab.__file__)'
"
