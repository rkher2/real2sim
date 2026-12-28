#!/bin/bash
# Evaluate a trained lift policy (success metrics) or record a video of it, inside the Isaac Lab 2.3.2
# Apptainer image (oscar/setup_container.sbatch). Same container setup as oscar/train_lift.sbatch.
#
#   sbatch oscar/eval_lift.sbatch                 # metrics: 2048 episodes -> <run>/eval.json
#   sbatch oscar/eval_lift.sbatch --video         # 3 episodes x 4 envs -> media/lift_<experiment>.mp4/.gif
#   sbatch oscar/eval_lift.sbatch --task <task> --run logs/rsl_rl/<exp>/<date_time> --video
#
# Extra args go straight to rl/eval.py. Default task: Lift-Cube-Kuka-HandUMI-v0, its latest run.
#
#SBATCH -J lift-eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a5000|a5500|geforce3090
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o oscar/logs/eval-%j.out

set -euo pipefail
REPO=$SLURM_SUBMIT_DIR
SCR=/oscar/scratch/$USER/isaaclab
SIF=$SCR/isaac-lab_2.3.2.sif
[ -f "$SIF" ] || { echo "no $SIF: run oscar/setup_container.sbatch first"; exit 1; }

CACHE=$SCR/cache
mkdir -p "$CACHE"/{home,kit_cache,kit_data,kit_logs}
JOB_TMP=${TMPDIR:-/tmp}/isaac_$SLURM_JOB_ID
mkdir -p "$JOB_TMP/kit_data" "$CACHE/kit_logs/$SLURM_JOB_ID"   # per-job Kit config/logs: concurrent jobs sharing them can crash Kit at startup
trap 'rm -rf "$JOB_TMP"' EXIT

ARGS=("$@")
[[ " $* " == *" --task "* ]] || ARGS=(--task Lift-Cube-Kuka-HandUMI-v0 "${ARGS[@]}")

export APPTAINERENV_ACCEPT_EULA=Y
export APPTAINERENV_PRIVACY_CONSENT=Y
export APPTAINERENV_OMNI_KIT_ACCEPT_EULA=YES
export APPTAINERENV_PYTHONUNBUFFERED=1
[ -d "$SCR/pylib" ] && export APPTAINERENV_PYTHONPATH=$SCR/pylib

echo "[$(date +%T)] node $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
echo "[$(date +%T)] rl/eval.py ${ARGS[*]}"

apptainer exec --nv --cleanenv --containall \
    --home "$CACHE/home" \
    -B "$REPO:$REPO" \
    -B "$JOB_TMP:/tmp" \
    -B "$CACHE/kit_cache:/isaac-sim/kit/cache" \
    -B "$JOB_TMP/kit_data:/isaac-sim/kit/data" \
    -B "$CACHE/kit_logs/$SLURM_JOB_ID:/isaac-sim/kit/logs" \
    --pwd "$REPO" \
    "$SIF" /workspace/isaaclab/_isaac_sim/python.sh rl/eval.py "${ARGS[@]}"

echo "[$(date +%T)] done"
