#!/bin/bash
# One-time: Python env for video2mesh (pycolmap, SAM 2, 2DGS + its CUDA rasterizer, CoACD/trimesh/mujoco), built on a GPU node.
#   sbatch env_install.sbatch          -> ~/scratch/v2m/.venv   (idempotent: skips what is already there)
#SBATCH -J v2m-install
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o /oscar/scratch/rkher1/scans/baseball/logs/%x_%j.out
set -euo pipefail
module load python/3.12.8-zr3c cuda/12.9.0-cinr
V=/oscar/scratch/rkher1/v2m; UV=/oscar/scratch/rkher1/uvtool/bin/uv; PY=$V/.venv/bin/python
export UV_CACHE_DIR=/oscar/scratch/rkher1/v2m/uvcache TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=8
cd $V
[ -x $PY ] || $UV venv --python "$(command -v python3.12)" .venv
$UV pip install --python $PY torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
$UV pip install --python $PY pycolmap open3d mediapy lpips scikit-image tqdm trimesh plyfile opencv-python-headless \
    coacd mujoco scipy pillow pymeshlab xatlas fast-simplification ninja setuptools wheel rtree networkx
# 2DGS CUDA extensions (simple-knn needs <cfloat> with newer compilers)
grep -q cfloat 2dgs/submodules/simple-knn/simple_knn.cu || sed -i '1i #include <cfloat>' 2dgs/submodules/simple-knn/simple_knn.cu
$UV pip install --python $PY --no-build-isolation 2dgs/submodules/diff-surfel-rasterization 2dgs/submodules/simple-knn
# SAM 2 (python only; its optional CUDA post-processing ext is not needed)
SAM2_BUILD_CUDA=0 $UV pip install --python $PY --no-build-isolation -e sam2
mkdir -p ckpt; [ -s ckpt/sam2.1_hiera_large.pt ] || curl -sSL -o ckpt/sam2.1_hiera_large.pt \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
$PY - <<'P'
import torch, pycolmap, open3d, sam2, diff_surfel_rasterization, simple_knn, coacd, mujoco, trimesh
print("torch", torch.__version__, "cuda ok:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("pycolmap", pycolmap.__version__, "open3d", open3d.__version__, "mujoco", mujoco.__version__)
P
echo INSTALL_OK
