"""Stage 1: video -> sharp frames. python s1_frames.py VIDEO OUT_DIR [--fps 3 --drop 0.3]
Writes OUT_DIR/frames/00000.jpg... (contiguous ints for SAM 2) + OUT_DIR/frames.json (kept frame -> video time, sharpness)."""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile
import cv2, numpy as np
FFMPEG = "/oscar/rt/9.6/25/spack/x86_64_v3/ffmpeg-7.1-7dmqfgqukikx7nht5dqmgm673kako44o/bin/ffmpeg"
ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--fps", type=float, default=3); ap.add_argument("--drop", type=float, default=0.3)
a = ap.parse_args()
dst = os.path.join(a.out, "frames")
if os.path.exists(os.path.join(a.out, "frames.json")):
    (print(f"skip: {dst} exists"), sys.exit(0))
tmp = tempfile.mkdtemp(dir=a.out)
subprocess.run([FFMPEG, "-v", "error", "-i", a.video, "-vf", f"fps={a.fps}", "-q:v", "2", f"{tmp}/%05d.jpg"], check=True)
fs = sorted(glob.glob(f"{tmp}/*.jpg"))
sharp = []
for f in fs:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2))
    sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
cut = np.quantile(sharp, a.drop)
os.makedirs(dst, exist_ok=True); meta = []
for f, s in zip(fs, sharp):
    if s < cut: continue
    i = len(meta); shutil.move(f, f"{dst}/{i:05d}.jpg")
    meta.append({"frame": i, "t_s": round((int(os.path.basename(f)[:5]) - 1) / a.fps, 3), "sharpness": round(s, 1)})
shutil.rmtree(tmp)
json.dump({"video": a.video, "fps": a.fps, "extracted": len(fs), "kept": len(meta), "frames": meta},
          open(os.path.join(a.out, "frames.json"), "w"), indent=1)
print(f"{a.video}: extracted {len(fs)}, kept {len(meta)} (dropped blurriest {a.drop:.0%})")
