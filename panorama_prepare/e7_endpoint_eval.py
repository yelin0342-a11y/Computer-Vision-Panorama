"""Supplementary independent end-frame reprojection evaluation; uses the original E7 settings."""

import argparse, json, csv
from pathlib import Path
import numpy as np
import cv2
from panorama import features, match, ransac, project, chain

p = argparse.ArgumentParser()
p.add_argument("--intervals", default="/content/final_data/intervals")
p.add_argument("--points", default="/content/endpoint_checkpoints.json")
p.add_argument("--out", default="/content/results_final/E7_endpoint")
a = p.parse_args()
cp = np.array(json.loads(Path(a.points).read_text())["endpoint_0-480"], float)
if cp.shape != (5, 4) or not np.isfinite(cp).all():
    raise ValueError("Five independent corresponding points required")
root = Path(a.intervals)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cache = {}
rows = []
detail = []
for interval in [5, 15, 30, 60]:
    folder = root / str(interval)
    records = json.loads((folder / "selection.json").read_text())["saved"]
    ids = [r["src_frame"] for r in records]
    Hs = []
    ns = []
    if ids[0] != 0 or ids[-1] != 480:
        raise ValueError("Expected common endpoint 0-480")
    for r, t in zip(records, records[1:]):
        for item in [r, t]:
            sid = item["src_frame"]
            if sid not in cache:
                cache[sid] = features(cv2.imread(str(folder / item["file"])), limit=800)
        m = match(cache[r["src_frame"]], cache[t["src_frame"]], 0.75)
        H, mask, s = ransac(m, 500, 3, 42)
        Hs.append(H)
        ns.append(s["inliers"])
    # chain maps first image into the last image coordinates when ref is last.
    H = chain(Hs, len(Hs))[0]
    pred = project(H, cp[:, :2])
    err = np.linalg.norm(pred - cp[:, 2:], axis=1)
    for i, e in enumerate(err):
        detail.append(
            dict(
                interval=interval,
                point=i,
                error_px=float(e),
                pred_x=float(pred[i, 0]),
                pred_y=float(pred[i, 1]),
                target_x=float(cp[i, 2]),
                target_y=float(cp[i, 3]),
            )
        )
    row = dict(
        interval=interval,
        pair_count=len(Hs),
        mean_inliers=float(np.mean(ns)),
        last_frame_error_px=float(err.mean()),
        max_error_px=float(err.max()),
    )
    rows.append(row)
    print(row, flush=True)
for name, data in [("stats", rows), ("per_point", detail)]:
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
(out / "stats.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
