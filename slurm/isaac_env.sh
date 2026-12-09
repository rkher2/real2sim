# Shared Apptainer setup for Isaac Sim 6.1 + Isaac Lab v3.0.0-EA.  Source it:  . slurm/isaac_env.sh
# Same binds/env as ~/scratch/isaac/isaac.sh, plus a persistent pip user base on scratch (the .sif is read-only,
# so Isaac Lab and its deps are pip-installed with PIP_USER=1 into $PYUSER).
ISAAC=${ISAAC:-/oscar/scratch/rkher1/isaac}
SIF=${SIF:-$ISAAC/isaac-sim_6.1.0.sif}
ISAACLAB=${ISAACLAB:-/oscar/scratch/rkher1/IsaacLab}       # v3.0.0-EA, _isaac_sim -> /isaac-sim (container path)
PYUSER=${PYUSER:-$ISAAC/pyuser}
mkdir -p "$PYUSER" "$ISAAC/cache/pip"
APPT=(apptainer exec --nv --writable-tmpfs
      --env ACCEPT_EULA=Y,PRIVACY_CONSENT=Y,OMNI_KIT_ACCEPT_EULA=YES
      --env PIP_USER=1,PYTHONUSERBASE=$PYUSER,PIP_CACHE_DIR=$ISAAC/cache/pip
      --env PATH=$PYUSER/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
      -B /oscar/scratch/rkher1
      -B $ISAAC/cache/kit:/isaac-sim/kit/cache
      -B $ISAAC/cache/ov:/root/.cache/ov
      -B $ISAAC/cache/glcache:/root/.cache/nvidia/GLCache
      -B $ISAAC/cache/computecache:/root/.nv/ComputeCache
      -B $ISAAC/logs:/root/.nvidia-omniverse/logs
      -B $ISAAC/data:/root/.local/share/ov/data
      "$SIF")
PWD_REAL=$(readlink -f "$PWD")
# Plain Isaac Sim python + standalone usd-core (pxr). In Isaac Sim 6.x pxr only exists once Kit is running, so the
# CPU-only USD build uses usd-core from its own --target dir; it is NOT on the path for Isaac Lab runs (avoids two pxr).
USDCORE=${USDCORE:-$ISAAC/usdcore}
RUN_SIM() { "${APPT[@]}" bash -c "cd $PWD_REAL && PYTHONPATH=$USDCORE:\${PYTHONPATH:-} /isaac-sim/python.sh $*"; }
RUN()     { "${APPT[@]}" bash -c "cd $PWD_REAL && $ISAACLAB/isaaclab.sh -p $*"; }   # Isaac Lab
