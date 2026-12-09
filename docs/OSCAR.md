# Running on Brown's Oscar cluster

Everything here was run on Oscar. Scripts carry the author's scratch paths (`/oscar/scratch/rkher1/...`); change the
variables at the top of each script (or `sed` your `$USER` in) before submitting.

## Ground rules
- Never run Isaac, reconstruction, 2DGS or SAM 2 on a login node: everything heavy is an `sbatch` script.
- GPU jobs ask for a 24 GB card: `-p gpu --gres=gpu:1 --constraint="a5000|a5500|geforce3090"`.
  QOS `norm-gpu` allows 2 GPUs / 12 CPUs per user at once.
- Scratch (`/oscar/scratch/$USER`) is **purged** of files not accessed for ~30 days. The Isaac Sim 6.1 image used
  for the November book-scan benchmarks was lost this way; keep container images and venvs somewhere permanent
  (or rebuild them with the scripts below).
- Don't recurse over `/oscar/home/$USER`, `/oscar/scratch/$USER` or shared trees (`find`, `du`, `grep -r`): scan
  inside one project folder only.

## Environments

| What | Where | Built by | Used for |
|---|---|---|---|
| Isaac Lab 2.3.2 / Isaac Sim 5.1 Apptainer image (8.3 GB) | `/oscar/scratch/$USER/isaaclab/isaac-lab_2.3.2.sif` | `apptainer build ... docker://nvcr.io/nvidia/isaac-lab:2.3.2` (see `docs/LIFT_POLICY.md`) | drawer benchmark (`slurm/isaaclab232_env.sh`), lift policies |
| Isaac Sim 6.1 image + Isaac Lab v3.0.0-EA (pip user base) | `/oscar/scratch/$USER/isaac/` (**image purged**) | `slurm/isaaclab_install.sbatch`, `slurm/isaac_env.sh` | book-scan benchmarks, pelting videos (Nov 2026) |
| usd-core (CPU `pxr`) | `/oscar/scratch/$USER/isaac/usdcore` | `pip install --target ... usd-core` | building USD files on a login/CPU node: `PYTHONPATH=<usdcore> python build_drawer_isaac.py` |
| video2mesh venv (torch 2.7.1 cu128, pycolmap, SAM 2, 2DGS, CoACD, pymeshlab) | `/oscar/scratch/$USER/v2m/.venv` | `pipelines/video2mesh/env_install.sbatch` (GPU node; needs `uv`, `python/3.12.8`, `cuda/12.9.0`) | video → mesh, `scan_to_sim.py`, `make_variants.py` |
| MeshLab venv | `/oscar/scratch/$USER/isaac/meshlab_venv` | `slurm/decimate_meshlab.sbatch` (first run) | `tools/decimate_meshlab.py` |

### Isaac container binds
Isaac needs writable cache/log/data dirs; `slurm/isaaclab232_env.sh` binds persistent caches on scratch and a
per-job Kit data dir in `$TMPDIR` (concurrent jobs sharing one crash Kit at startup), runs with
`--cleanenv --containall`, and exposes `RUN script.py args...` (= `isaaclab.sh -p`). Accept-EULA variables are set
for you. Isaac assets (`ISAAC_NUCLEUS_DIR`) stream from NVIDIA's public S3 bucket; compute nodes can reach it.

### RoboSimStudio
For the drawer twin. Oscar's glibc (2.34) has no `open3d` wheel, which `newton[sim]` pulls in, and is too old for the
RTX path tracer. What worked (Dec 2026):
```bash
module load python/3.12.8-zr3c
git clone https://github.com/robosimstudio/robosimstudio && cd robosimstudio
echo "open3d; sys_platform == 'never'" > rss_overrides.txt   # skip open3d
uv venv && uv pip install --override rss_overrides.txt -e .
# Oscar's driver supports CUDA 12.9; stock warp-lang 1.20 wants 13 and silently falls back to CPU.
# Install the warp-lang 1.20.0+cu12 wheel from https://github.com/NVIDIA/warp/releases/tag/v1.20.0 instead:
uv pip install <url of the warp_lang-1.20.0+cu12 manylinux x86_64 wheel>
```
Check with `python -c "import warp as wp; wp.init()"`: it must list the CUDA device, not only the CPU.
The live page needs a GPU job (`articulated/drawer_twin/page.sbatch`); `videos.sbatch` renders the sim-vs-real clips.

## Known Isaac gotchas
- USD camera default near clip = 1 m slices small objects: set clipping range (0.01, 20).
- PhysX convex hulls are capped at 64 vertices (auto-reduced); `make_variants.py` pre-caps so results are reproducible.
- RTX denoiser (NGX/DLSS) fails to start in the container: renders are grainy.
- Isaac Lab 2.x quaternions are (w, x, y, z); Isaac Lab 3.0 switched to (x, y, z, w).
- Isaac Lab 2.3 `fix_root_link` only works if the articulation root is a rigid body (put
  `PhysicsArticulationRootAPI` on the root link, not on a parent Xform).
- Kit occasionally crashes at startup in its telemetry plugin (`std::regex_error`); rerunning works.
- Kit's shutdown (`app.close()`) can hang after a run has finished: write results first, then `os._exit(0)`,
  and wrap each case in `timeout` in the job script (see `slurm/drawer_smoke.sbatch`).
