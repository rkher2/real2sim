"""Stage 3: SAM 2 masks on the undistorted frames, prompted by clicks on frame 0 (given in ORIGINAL frame pixels).
python s3_masks.py CLIP_DIR CLICKS_JSON TAG   -> CLIP_DIR/data_m/ (RGBA PNGs, background white + alpha 0, for 2DGS -w),
CLIP_DIR/masks/*.png, masks.json (per-frame area, border contact), mask_check.jpg (10 frames overlaid)."""
import json, os, shutil, sys
import cv2, numpy as np, pycolmap, torch
from scipy import ndimage
from sam2.build_sam import build_sam2_video_predictor
clip, clicks_f, tag = sys.argv[1:4]
if os.path.exists(f"{clip}/masks.json"): (print("skip: masks.json exists"), sys.exit(0))
ck = json.load(open(clicks_f))[tag]
best = json.load(open(f"{clip}/poses.json"))["best_model"]
cd = next(iter(pycolmap.Reconstruction(f"{clip}/colmap/sparse/{best}").cameras.values()))
cu = next(iter(pycolmap.Reconstruction(f"{clip}/data/sparse/0").cameras.values()))
fx, fy, cx, cy, k1, k2, p1, p2 = cd.params
K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); dist = np.array([k1, k2, p1, p2])
P = np.array([[cu.params[0], 0, cu.params[2]], [0, cu.params[1], cu.params[3]], [0, 0, 1]])
def und(pts): return cv2.undistortPoints(np.array(pts, np.float64).reshape(-1, 1, 2), K, dist, P=P).reshape(-1, 2)
img_dir = f"{clip}/data/images"
names = sorted(os.listdir(img_dir), key=lambda n: int(n.split(".")[0]))
assert names[0] == f"{ck['frame']:05d}.jpg", "prompt frame is not the first undistorted image"
pts = np.concatenate([und(ck["pos"]), und(ck["neg"])]) if ck["neg"] else und(ck["pos"])
lab = np.array([1] * len(ck["pos"]) + [0] * len(ck["neg"]), np.int32)
print("click (undistorted px):", pts.round(1).tolist())
V = "/oscar/scratch/rkher1/v2m"
pred = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", f"{V}/ckpt/sam2.1_hiera_large.pt", device="cuda")
masks = {}
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    st = pred.init_state(video_path=img_dir, offload_video_to_cpu=True)
    pred.add_new_points_or_box(inference_state=st, frame_idx=0, obj_id=1, points=pts.astype(np.float32), labels=lab)
    for fi, _, logits in pred.propagate_in_video(st):
        masks[fi] = (logits[0, 0] > 0).cpu().numpy()
os.makedirs(f"{clip}/masks", exist_ok=True)
out = f"{clip}/data_m"; shutil.rmtree(out, ignore_errors=True); os.makedirs(f"{out}/images"); os.makedirs(f"{out}/sparse/0")
stats = []
for i, n in enumerate(names):
    m = masks[i]
    lbl, k = ndimage.label(m)
    if k > 1: m = lbl == (1 + np.argmax(ndimage.sum(m, lbl, range(1, k + 1))))
    m = ndimage.binary_fill_holes(m)
    rgb = cv2.imread(f"{img_dir}/{n}")
    rgb[~m] = 255
    a = (m * 255).astype(np.uint8)
    stem = n.split(".")[0]
    cv2.imwrite(f"{out}/images/{stem}.png", np.dstack([rgb, a]))
    cv2.imwrite(f"{clip}/masks/{stem}.png", a)
    border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    stats.append({"image": n, "area_frac": round(float(m.mean()), 5), "touches_border": border})
r = pycolmap.Reconstruction(f"{clip}/data/sparse/0")
for im in r.images.values(): im.name = im.name.rsplit(".", 1)[0] + ".png"
r.write(f"{out}/sparse/0")
af = np.array([s["area_frac"] for s in stats]); med = float(np.median(af))
odd = [s["image"] for s in stats if s["area_frac"] < 0.4 * med or s["area_frac"] > 2.5 * med or s["area_frac"] == 0]
# 10 evenly spaced frames, mask outline in green, for the spot check
tiles = []
for i in np.linspace(0, len(names) - 1, 10).astype(int):
    im = cv2.imread(f"{img_dir}/{names[i]}"); m = cv2.imread(f"{clip}/masks/{names[i].split('.')[0]}.png", 0)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, (0, 255, 0), 6)
    cv2.putText(im, names[i], (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 6)
    tiles.append(cv2.resize(im, (265, 474)))
cv2.imwrite(f"{clip}/mask_check.jpg", np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))
res = {"frames": len(names), "median_area_frac": med, "odd_frames": odd,
       "border_frames": [s["image"] for s in stats if s["touches_border"]], "per_frame": stats}
json.dump(res, open(f"{clip}/masks.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}, indent=1))
