#!/bin/bash
# COLMAP + OpenMVS reconstruction of one object's photos, CPU-only (no GPU needed; use many cores).
#   sbatch slurm/photogrammetry.sbatch /path/to/work_dir      (work_dir/raw/ holds the HEIC/JPG photos)
# The slow steps (SfM matching, DensifyPointCloud) scale with cores: ~1 h + ~3 h on 2 cores -> minutes on 32.
#SBATCH -J photogrammetry
#SBATCH -p batch
#SBATCH -c 32
#SBATCH --mem=96G            # OpenMVS's own fusion step needs > 7 GB; with this much RAM fuse_dmaps.py isn't needed
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
set -euo pipefail
WORK=$(realpath "$1"); P=$(dirname "$(realpath "$0")")/../pipelines/photogrammetry/joycon
cd "$WORK"
# env: micromamba env with pycolmap, openmvs (conda-forge), trimesh, scipy, opencv, pillow-heif, scikit-image
MAX_PX=${MAX_PX:-3200} python3 -I $P/convert.py raw images sheet.jpg
python3 -I $P/sfm.py raw images work
python3 -I $P/roi_box.py work/sparse/0 images dense          # object-specific colour thresholds: see docs/WORKFLOW.md
cd dense
InterfaceCOLMAP -i . -o scene.mvs --image-folder images
DensifyPointCloud scene.mvs -o scene_dense.mvs --resolution-level 0 --max-resolution ${MAX_PX:-3200} --max-threads $SLURM_CPUS_PER_TASK --ignore-mask-label 0
echo "dense cloud: $WORK/dense/scene_dense.ply  - continue with the clean-up steps in docs/WORKFLOW.md"
