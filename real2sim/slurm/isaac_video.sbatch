#!/bin/bash
# Pelting videos: 5x5 mosaic of the 25 tiled-camera views (256 px each), 300 frames = 5 s at 60 Hz, real time.
#   objects (default):  sbatch slurm/isaac_video.sbatch   (OUT=frames_side TAG=_side for a fresh set)
#       OBJECTS="book_scan football pencil joycon_v3" -> tools/object_to_usd.py -> usd/objects/index.json
#   benchmark variants: sbatch --export=ALL,INDEX=usd/book_scan/index.json,CASES="box:box_plain decomp:scan_5k_t512" slurm/isaac_video.sbatch
# Frames: frames/<case>/frame_XXXX.png (skipped if all present).
# Video: videos/<case>.mp4 (1280 px) + videos/web/<case>.mp4 (960 px, small); host ffmpeg module.
#SBATCH -J isaac_video
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a5000|a5500|geforce3090"
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x_%j.out

set -uo pipefail
cd /oscar/scratch/rkher1/gigatrap_real2sim
. slurm/isaac_env.sh
module load ffmpeg
mkdir -p videos/web
FRAMES=${FRAMES:-300}
OUT=${OUT:-frames}   # frame dir root; TAG = suffix for video names (e.g. OUT=frames_side TAG=_side)
TAG=${TAG:-}
OBJ_USD=${OBJ_USD:-usd/objects}          # MeshLab-decimated set: OBJ_USD=usd/objects_decimated_meshlab5k CONVERT_EXTRA="--visual-dir decimated_meshlab5k --suffix _decimated_meshlab5k"
CONVERT_EXTRA=${CONVERT_EXTRA:-}
INDEX=${INDEX:-$OBJ_USD/index.json}
if [ "$INDEX" = $OBJ_USD/index.json ]; then
  OBJECTS=${OBJECTS:-"book_scan football pencil joycon_v3"}
  RUN_SIM tools/object_to_usd.py $(for o in $OBJECTS; do echo objects/$o; done) --out $OBJ_USD $CONVERT_EXTRA || exit 1
  CASES=${CASES:-$(python3 -c "import json;print(' '.join(json.load(open('$INDEX'))))")}
fi
for CASE in $CASES; do
  C=${CASE/:/__}; D=$OUT/$C
  if [ "$(ls $D/frame_*.png 2>/dev/null | wc -l)" -lt "$FRAMES" ]; then
    echo "=== render $CASE"
    for TRY in 1 2; do      # one retry: a one-off RTX start-up crash was seen on Nov 12
      RUN benchmarks/isaac_video.py --usd-index $INDEX --case $CASE --frames $FRAMES --out-dir $OUT && break
      echo "render attempt $TRY failed for $CASE"
    done
  fi
  echo "=== encode $CASE"
  ffmpeg -y -loglevel error -framerate 60 -i $D/frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart videos/$C$TAG.mp4 \
    && ffmpeg -y -loglevel error -framerate 60 -i $D/frame_%04d.png -vf scale=960:960 -c:v libx264 -preset slow -pix_fmt yuv420p -crf 30 \
         -movflags +faststart videos/web/$C$TAG.mp4 \
    || echo "mp4 encode failed for $CASE"
done
ls -la videos videos/web
