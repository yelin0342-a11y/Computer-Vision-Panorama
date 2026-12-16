"""Supplementary measurements for the report, using saved inputs and outputs."""

from pathlib import Path
import sys, json

sys.path.insert(0, "panorama_prepare")
import numpy as np
import cv2
from panorama import features, match, ransac, dlt, chain, canvas, warp, errors, stitch, corners, project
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


# E3 and E8: checkpoints enter only after fitting.
cp=json.loads(Path("checkpoints.json").read_text())
Hs=[]
for i,(a,b) in enumerate(zip(fs,fs[1:])):
    H,_,_=ransac(match(a,b),seed=42)
    Hs.append(H)
    print("E3", i, errors(H,np.array(cp[f"{i}-{i+1}"],float)).tolist())
for ref in [0,1]:
    maps=chain(Hs,ref)
    pts=np.concatenate([project(H,corners(im)) for H,im in zip(maps,imgs)])
    size=np.ceil(pts.max(0))-np.floor(pts.min(0))+1
    print("E8",ref,size,np.prod(size))
    if ref==0:
        # Render a smaller output lattice, without changing any input or H estimate.
        preview,_=stitch(imgs,[np.diag([.125,.125,1.]) @ H for H in maps])
        print("E8 preview",preview.shape)
        cv2.imwrite("analysis/ref0_preview.jpg",preview)

# E9: frozen pre-fix solver for retrospective comparison only.
def normpts(p):
    c = p.mean(0)
    s = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return legacy_project(T, p), T


def legacy_project(H, p):
    t = np.column_stack([p, np.ones(len(p))]) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return t[:, :2] / t[:, 2:]


def legacy_dlt(m, normalize=True):
    """Solve A h = 0. Four pairs need the full right nullspace of an 8 by 9 matrix."""
    if len(m) < 4:
        raise ValueError("fewer than four correspondences")
    p, q = m[:, :2], m[:, 2:]
    T = U = np.eye(3)
    if normalize:
        p, T = normpts(p)
        q, U = normpts(q)
    x, y = p.T
    u, v = q.T
    z = np.zeros(len(p))
    o = np.ones(len(p))
    A = np.stack(
        [
            np.column_stack([-x, -y, -o, z, z, z, u * x, u * y, u]),
            np.column_stack([z, z, z, -x, -y, -o, v * x, v * y, v]),
        ],
        axis=1,
    ).reshape(-1, 9)
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("degenerate sample")
    _, _, vt = np.linalg.svd(A, full_matrices=len(A) < 9)
    H = np.linalg.inv(U) @ vt[-1].reshape(3, 3) @ T
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))



def probe(m,strict):
    rng=np.random.default_rng(42)
    best=(-1,-np.inf)
    record={}
    for j in range(500):
        z=m[rng.choice(len(m),4,replace=False)]
        if strict and min(len(np.unique(t,axis=0)) for t in np.hsplit(z,2))<4:
            continue
        try:
            H=legacy_dlt(z)
        except ValueError:
            continue
        if strict and np.linalg.matrix_rank(H)<3:
            continue
        e=np.linalg.norm(legacy_project(H,m[:,:2])-m[:,2:],axis=1)
        k=e<=3
        score=(int(k.sum()),-float(e[k].sum()))
        if score>best:
            best=score
            record=dict(raw_H=H.tolist(),rank=int(np.linalg.matrix_rank(H)),support=m[k].tolist())
    try:
        H=legacy_dlt(np.array(record["support"]))
        e=np.linalg.norm(legacy_project(H,m[:,:2])-m[:,2:],axis=1)
        k=e<=3
        record.update(refit_H=H.tolist(),inliers=int(k.sum()),distinct_targets=len(np.unique(m[k,2:],axis=0)),
                      denominators=(np.c_[corners(imgs[0]),np.ones(4)] @ H[2]).tolist())
    except ValueError as exc:
        record["failure"]=str(exc)
    return record

F=list(map(features,frames("set2_frames")))
records=[]
for i,(a,b) in enumerate(zip(F,F[1:])):
    matches=match(a,b)
    before=probe(matches,False)
    minimal=probe(matches,True)
    H,k,stats=ransac(matches,seed=42)
    records.append(dict(pair=i,matches=matches.tolist(),before=before,minimal=minimal,
                    unique_support=matches[k].tolist(),final_H=H.tolist()))
    print("E9",i,"old rank",before["rank"],"raw votes",len(before["support"]),
          "minimal",minimal.get("inliers"),"unique",int(k.sum()))
Path("analysis/E9_models.json").write_text(json.dumps(records,indent=2,allow_nan=False))
