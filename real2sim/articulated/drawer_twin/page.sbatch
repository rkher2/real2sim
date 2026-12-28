#!/bin/bash
# The drawer twin's live page on a GPU node, for dragging the drawer by hand.
#
#   cd /oscar/scratch/rkher1/robosimstudio/examples/live/twins/drawer && sbatch page.sbatch
#   then, on your laptop:   ssh -N -L 8080:<node>:8080 <you>@ssh.ccv.brown.edu     (<node>: from squeue --me)
#   and open http://localhost:8080   -- click the drawer front and drag the handle along +X.
# scancel the job when done; it stops by itself at the time limit.
#
#SBATCH -J drawer-page
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o run/page-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.12.8-zr3c
echo "[$(date +%T)] node $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
../../../../.venv/bin/python -m robosimstudio.machine | tail -1
./ctl up --port 8080 --renderer gl
echo "[$(date +%T)] page up on $(hostname):8080 -- tunnel to it; scancel $SLURM_JOB_ID to stop"
sleep $(( 2 * 3600 - 300 ))
./ctl quit || true
