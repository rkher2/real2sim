# Isaac Lab 2.3.2 (Isaac Sim 5.1) Apptainer image - the one ~/setup_simulation uses. Source it inside a job:
#   . slurm/isaaclab232_env.sh ; RUN benchmarks/<script>.py --args ...
# (The Isaac Sim 6.1 image that slurm/isaac_env.sh points at was purged from scratch by Dec 8 2026.)
SCR=/oscar/scratch/rkher1/isaaclab
SIF=$SCR/isaac-lab_2.3.2.sif
CACHE=$SCR/cache
mkdir -p "$CACHE"/{home,kit_cache,kit_data,kit_logs}
JOB_TMP=${TMPDIR:-/tmp}/isaac_${SLURM_JOB_ID:-$$}
mkdir -p "$JOB_TMP/kit_data" "$CACHE/kit_logs/${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$JOB_TMP"' EXIT
export APPTAINERENV_ACCEPT_EULA=Y APPTAINERENV_PRIVACY_CONSENT=Y APPTAINERENV_OMNI_KIT_ACCEPT_EULA=YES APPTAINERENV_PYTHONUNBUFFERED=1
PWD_REAL=$(readlink -f "$PWD")
RUN() {
  apptainer exec --nv --cleanenv --containall \
    --home "$CACHE/home" \
    -B /oscar/scratch/rkher1:/oscar/scratch/rkher1 \
    -B "$JOB_TMP:/tmp" \
    -B "$CACHE/kit_cache:/isaac-sim/kit/cache" \
    -B "$JOB_TMP/kit_data:/isaac-sim/kit/data" \
    -B "$CACHE/kit_logs/${SLURM_JOB_ID:-$$}:/isaac-sim/kit/logs" \
    --pwd "$PWD_REAL" \
    "$SIF" /workspace/isaaclab/isaaclab.sh -p "$@"
}
