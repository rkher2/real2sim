"""Convert HEIC photos to JPEG at reduced size (CPU-friendly), and make a contact sheet + sharpness report.
Usage: python3 convert.py RAW_DIR OUT_DIR SHEET.jpg"""
import sys, glob, os
import numpy as np
import cv2
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
register_heif_opener()

raw, out, sheet_path = sys.argv[1], sys.argv[2], sys.argv[3]
MAX = 1600                                   # long side in px
os.makedirs(out, exist_ok=True)
files = sorted(glob.glob(os.path.join(raw, '*.HEIC')) + glob.glob(os.path.join(raw, '*.heic')))
sharp, thumbs, sizes = [], [], set()
for f in files:
    im = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
    sizes.add(im.size)
    s = MAX / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    name = os.path.splitext(os.path.basename(f))[0] + '.jpg'
    im.save(os.path.join(out, name), quality=95)
    g = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    sharp.append((cv2.Laplacian(g, cv2.CV_64F).var(), name))
    t = im.copy(); t.thumbnail((160, 160)); thumbs.append(t)
print(f'converted {len(files)} photos; original sizes {sizes}; saved at long side {MAX}px')
v = np.array([s for s, _ in sharp])
print(f'sharpness (Laplacian variance): median {np.median(v):.0f}, min {v.min():.0f}, max {v.max():.0f}')
low = sorted(sharp)[:8]
print('least sharp:', ', '.join(f'{n} ({s:.0f})' for s, n in low))
cols = 20
rows = (len(thumbs) + cols - 1) // cols
S = Image.new('RGB', (cols * 160, rows * 160), 'white')
for i, t in enumerate(thumbs):
    S.paste(t, ((i % cols) * 160, (i // cols) * 160))
S.save(sheet_path, quality=80)
