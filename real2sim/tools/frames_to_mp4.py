#!/usr/bin/env python3
"""
frames_to_mp4.py - turn a folder of frame_0000.png, frame_0001.png, ... into an MP4.

Usage:
    python3 frames_to_mp4.py football_isaac            # writes football_isaac.mp4
    python3 frames_to_mp4.py football_isaac --fps 30

Uses imageio (pip install imageio imageio-ffmpeg) if available, otherwise a system ffmpeg
(on Oscar: module load ffmpeg).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("folder")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--out", default=None)
a = p.parse_args()

frames = sorted(glob.glob(os.path.join(a.folder, "frame_*.png")))
if not frames:
    sys.exit(f"No frame_*.png files in {a.folder}")
out = a.out or a.folder.rstrip("/") + ".mp4"

try:
    import imageio.v2 as imageio
    w = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    for f in frames:
        w.append_data(imageio.imread(f))
    w.close()
except ImportError:
    if not shutil.which("ffmpeg"):
        sys.exit("Need imageio (pip install imageio imageio-ffmpeg) or ffmpeg (module load ffmpeg).")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(a.fps), "-i",
                    os.path.join(a.folder, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", out], check=True)
print(f"Wrote {out} ({len(frames)} frames at {a.fps} fps)")
