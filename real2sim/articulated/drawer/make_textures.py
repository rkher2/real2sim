#!/usr/bin/env python3
"""make_textures.py - crop the drawer's surface textures out of the reference photos.

Each crop is a flat, unoccluded patch of one material, taken square-on. Shading across the patch (light falloff,
the shadow under the counter) is divided out with a heavily blurred copy, so the texture repeats without a bright
corner, and the mean colour is kept. Output is mirrored-repeat friendly (the USD material sets wrap = mirror).

Covered size (metres) per crop is written to textures/manifest.json; the builder uses it to scale UVs so the grain
is life size. The door/carcass laminate reuses laminate_front (the door crop in IMG_7263 is out of focus). Scale is from the 128 mm pull assumption (5.47 px/mm on IMG_7263; see the twin's REPORT.md) and is
approximate (+-15 %: perspective across the patch, and the maple patch's scale is read off the box's 455 mm width).

    python make_textures.py PHOTO_DIR OUT_DIR
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageFilter

PHOTOS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
# name: (photo, (x0, y0, x1, y1) in full-res px, covered size (u_m, v_m))
CROPS = {
    'laminate_front': ('IMG_7263.jpg', (2200, 1450, 2950, 2380), (0.137, 0.170)),   # drawer front, right of the pull
    'maple': ('IMG_7261.jpg', (700, 2560, 3150, 3640), (0.440, 0.195)),             # drawer bottom, top-down
}
SIZES = (2048, 512, 128)
man = {}
for name, (f, box, size_m) in CROPS.items():
    im = Image.open(os.path.join(PHOTOS, f)).convert('RGB').crop(box)
    a = np.asarray(im, np.float32)
    lum = a.mean(2, keepdims=True)
    blur = np.asarray(Image.fromarray(lum[..., 0].astype(np.uint8)).filter(ImageFilter.GaussianBlur(min(im.size) / 6)),
                      np.float32)[..., None]
    flat = np.clip(a / np.maximum(blur, 1) * lum.mean(), 0, 255).astype(np.uint8)
    man[name] = {'photo': f, 'crop_px': box, 'size_m': size_m, 'mean_rgb': [round(float(v) / 255, 3) for v in a.reshape(-1, 3).mean(0)],
                 'files': {}}
    for s in SIZES:
        h = max(1, round(s * im.size[1] / im.size[0]))
        p = os.path.join(OUT, f'{name}_{s}.png')
        Image.fromarray(flat).resize((s, h), Image.LANCZOS).save(p)
        man[name]['files'][str(s)] = os.path.basename(p)
json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
print(json.dumps(man, indent=1))
