"""Supplementary measurements for the report, using saved inputs and outputs."""

from pathlib import Path
import sys, json

sys.path.insert(0, "panorama_prepare")
import numpy as np
import cv2
from panorama import features, match, ransac, dlt, chain, canvas, warp
from collections import Counter


def frames(path):
    return [cv2.imread(str(p)) for p in sorted(Path(path).glob("frame_*.jpg"))]


imgs = frames("final_data/set1")
fs = list(map(features, imgs))
shape, ts = canvas(
    imgs, chain([ransac(match(x, y), seed=42)[0] for x, y in zip(fs, fs[1:])], 1)
)
mask = warp(imgs[0], ts[0], shape)[1]
for img, t in zip(imgs[1:], ts[1:]):
    nxt = warp(img, t, shape)[1]
    x = np.where(mask & nxt)[1]
    print("E6", x.min(), x.max(), (x.min() + x.max()) / 2)
    mask |= nxt
for name in ["0", "10", "50", "200", "full"]:
    img = cv2.imread("results_final/E6/" + name + ".jpg")
    print(
        name,
        "mean absolute BGR jump x1360 to 1361, rows 400:680",
        np.abs(img[400:680, 1360].astype(float) - img[400:680, 1361]).mean(),
    )
m = json.loads(Path("results_final/E7/manual_reference.json").read_text())
print(
    "E7 denominators",
    np.c_[m["last_image_probes"], np.ones(5)] @ np.array(m["H_last_to_first"])[2],
)
m = match(*map(features, frames("set2_frames")[:2]))
_, k, _ = ransac(m, 500, 3, 42, True, False)
print(
    "E9 raw consensus",
    len(m),
    k.sum(),
    Counter(map(tuple, m[k, 2:].astype(int).tolist())),
)
print("E9 coordinates", m[k].astype(int).tolist())
try:
    dlt(m[k])
except ValueError as exc:
    print("refit:", exc)
