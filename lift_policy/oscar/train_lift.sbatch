#!/bin/bash
# Train the lift-cube PPO policy inside the Isaac Lab 2.3.2 Apptainer image (oscar/setup_container.sbatch).
#
#   sbatch oscar/train_lift.sbatch                                      (from the repo root)
#   sbatch oscar/train_lift.sbatch --task Lift-Cube-Kuka-HandUMI-v0 --seed 1
#   sbatch oscar/train_lift.sbatch --num_envs 64 --max_iterations 2     # smoke test
#
# Extra args go straight to rl/train.py. Default task: Lift-Cube-Kuka-HandUMI-v0 (4096 envs, 1500 iters).
# Checkpoints: logs/rsl_rl/kuka_handumi_lift/<date_time>/ in the repo (small MLP checkpoints, a few MB each).
#
#SBATCH -J lift-kuka
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a5000|a5500|geforce3090
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o oscar/logs/train-%j.out

set -euo pipefail
REPO=$SLURM_SUBMIT_DIR
SCR=/oscar/scratch/$USER/isaaclab
SIF=$SCR/isaac-lab_2.3.2.sif
[ -f "$SIF" ] || { echo "no $SIF: run oscar/setup_container.sbatch first"; exit 1; }

# Writable dirs Isaac Sim needs (shader/kit caches persist on scratch so later runs start faster).
CACHE=$SCR/cache
mkdir -p "$CACHE"/{home,kit_cache,kit_data,kit_logs}   # ~/.cache/ov, GLCache, ComputeCache land in home/
JOB_TMP=${TMPDIR:-/tmp}/isaac_$SLURM_JOB_ID
mkdir -p "$JOB_TMP/kit_data" "$CACHE/kit_logs/$SLURM_JOB_ID"   # per-job Kit config/logs: concurrent jobs sharing them can crash Kit at startup
trap 'rm -rf "$JOB_TMP"' EXIT

TASK_ARGS=("$@")
[[ " $* " == *" --task "* ]] || TASK_ARGS=(--task Lift-Cube-Kuka-HandUMI-v0 "${TASK_ARGS[@]}")

export APPTAINERENV_ACCEPT_EULA=Y
export APPTAINERENV_PRIVACY_CONSENT=Y
export APPTAINERENV_OMNI_KIT_ACCEPT_EULA=YES
export APPTAINERENV_PYTHONUNBUFFERED=1
[ -d "$SCR/pylib" ] && export APPTAINERENV_PYTHONPATH=$SCR/pylib

echo "[$(date +%T)] node $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
echo "[$(date +%T)] rl/train.py ${TASK_ARGS[*]}"

apptainer exec --nv --cleanenv --containall \
    --home "$CACHE/home" \
    -B "$REPO:$REPO" \
    -B "$JOB_TMP:/tmp" \
    -B "$CACHE/kit_cache:/isaac-sim/kit/cache" \
    -B "$JOB_TMP/kit_data:/isaac-sim/kit/data" \
    -B "$CACHE/kit_logs/$SLURM_JOB_ID:/isaac-sim/kit/logs" \
    --pwd "$REPO" \
    "$SIF" /workspace/isaaclab/_isaac_sim/python.sh rl/train.py "${TASK_ARGS[@]}"

echo "[$(date +%T)] done"
