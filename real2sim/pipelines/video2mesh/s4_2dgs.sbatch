#!/bin/bash
# Stage 4: 2DGS surface for one clip (masked, white background), then TSDF mesh at two resolutions.
#   sbatch s4_2dgs.sbatch /oscar/scratch/rkher1/scans/OBJ/clip_X     -> CLIP/2dgs/train/ours_30000/fuse_post.ply
#SBATCH -J v2m-2dgs
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o /oscar/scratch/rkher1/scans/baseball/logs/%x_%j.out
set -euo pipefail
module load cuda/12.9.0-cinr
C=$1; PY=/oscar/scratch/rkher1/v2m/.venv/bin/python; G=/oscar/scratch/rkher1/v2m/2dgs
cd $G
[ -f $C/2dgs/point_cloud/iteration_30000/point_cloud.ply ] || \
  { time $PY train.py -s $C/data_m -m $C/2dgs -w --depth_ratio 1 --quiet; }
# TSDF mesh twice: default voxel (2 x camera radius / 1024) and finer (/2048); render.py writes both to the same name
T=$C/2dgs/train/ours_30000
for R in 1024 2048; do
  [ -f $C/2dgs/mesh_$R/fuse_post.ply ] && continue
  time $PY render.py -s $C/data_m -m $C/2dgs -w --skip_train --skip_test --depth_ratio 1 --mesh_res $R
  mkdir -p $C/2dgs/mesh_$R && mv $T/fuse.ply $T/fuse_post.ply $C/2dgs/mesh_$R/
done
ls -la $C/2dgs/mesh_*/
