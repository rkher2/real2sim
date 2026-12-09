#!/bin/bash
# Drawer twin videos on a GPU node (also confirms Warp now runs on CUDA: warp-lang 1.20.0+cu12 for the 12.9 driver).
#   cd /oscar/scratch/rkher1/robosimstudio/examples/live/twins/drawer && sbatch videos.sbatch
# Writes run/replay_a.mp4, run/replay_b.mp4, run/release_test.mp4 (sim, real time) and
#        run/sim2real_a.mp4, run/sim2real_b.mp4 (real clip | sim replay, side by side, same clock).
#SBATCH -J drawer-videos
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o run/videos-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; module load python/3.12.8-zr3c
PY=../../../../.venv/bin/python; FB=/oscar/rt/9.6/25/spack/x86_64_v3/ffmpeg-7.1-7dmqfgqukikx7nht5dqmgm673kako44o/bin
EVERY=2
nvidia-smi --query-gpu=name,driver_version --format=csv
$PY -c "import warp as wp; wp.init(); print('warp', wp.__version__, 'cuda devices:', wp.get_cuda_device_count())"
./ctl up --port 8080 --renderer gl
trap './ctl quit || true' EXIT
./ctl status | head -5
./ctl snapshot --camera front --note "filming camera"
RAW=$(./ctl eval "float(getattr(sim, 'control_hz', 50.0))" 2>&1 || true); echo "control_hz eval said: $RAW"
HZ=$(echo "$RAW" | grep -oE '[0-9]+(\.[0-9]+)?' | tail -1); HZ=${HZ:-50}
FPS=$(python3 -c "print($HZ/$EVERY)"); echo "control ${HZ} Hz, a frame every $EVERY steps -> ${FPS} fps of sim time"
for r in replay_a replay_b release_test; do
  ./ctl reset
  ./ctl play $r --record $r --camera front --every $EVERY --wait --wait-limit 1500
done
for c in a b; do   # real clip (left) | sim (right), both 720 px tall, sim retimed to its own clock
  $FB/ffmpeg -v error -y -i ref/clip_$c.mov -i run/replay_$c.mp4 -filter_complex \
    "[0:v]scale=-2:720,setpts=PTS-STARTPTS,fps=30[l];[1:v]setpts=N/($FPS*TB),scale=-2:720,fps=30[r];[l][r]hstack=inputs=2:shortest=1" \
    -an -c:v libx264 -pix_fmt yuv420p -crf 20 run/sim2real_$c.mp4
done
ls -la run/*.mp4
