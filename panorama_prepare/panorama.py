"""NumPy panorama components. OpenCV is used only for image I/O and color conversion."""

import numpy as np
import cv2


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255


def blur(a, sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-x * x / (2 * sigma * sigma))
    k = (k / k.sum()).astype(np.float32)
    h, w = a.shape
    p = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    b = sum(t * p[:, i : i + w] for i, t in enumerate(k))
    p = np.pad(b, ((r, r), (0, 0)), mode="reflect")
    return sum(t * p[i : i + h] for i, t in enumerate(k))


def gradients(a):
    gy, gx = np.gradient(a)
    return gx, gy


def harris(a, limit=800):
    gx, gy = gradients(a)
    xx = blur(gx * gx, 1.5)
    yy = blur(gy * gy, 1.5)
    xy = blur(gx * gy, 1.5)
    r = xx * yy - xy**2 - 0.04 * (xx + yy) ** 2
    mask = r > max(float(r.max()) * 0.004, 1e-12)
    p = np.pad(r, 2, constant_values=-np.inf)
    h, w = r.shape
    for dy in range(5):
        for dx in range(5):
            if (dy, dx) != (2, 2):
                mask &= r >= p[dy : dy + h, dx : dx + w]
    mask[:12] = mask[-12:] = False
    mask[:, :12] = mask[:, -12:] = False
    y, x = np.where(mask)
    ids = np.argsort(r[y, x])[::-1][:limit]
    return np.column_stack([x[ids], y[ids], np.ones(len(ids))])


def dog(a, limit=800, octaves=3):
    """Compare each interior DoG response with 8 + 9 + 9 neighbors. Return x, y and relative scale."""
    pts = []
    # Each sigma is additional blur on the octave input. The third level
    # seeds the next octave after decimation. s is a nominal grid factor,
    # not an estimate of the absolute optical blur.
    base = a
    for o in range(octaves):
        if min(base.shape) < 32:
            break
        sig = 1.6 * 2 ** (np.arange(6) / 3)
        g = [blur(base, s) for s in sig]
        d = np.diff(g, axis=0)
        h, w = base.shape
        for j in range(1, len(d) - 1):
            c = d[j, 1:-1, 1:-1]
            hi = c > 0.006
            lo = c < -0.006
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if (dz, dy, dx) == (0, 0, 0):
                            continue
                        b = d[j + dz, 1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
                        hi &= c > b
                        lo &= c < b
            y, x = np.where(hi | lo)
            v = np.abs(c[y, x])
            x = x + 1
            y = y + 1
            for xx, yy, vv in zip(x, y, v):
                pts.append((xx * 2**o, yy * 2**o, float(sig[j] / 1.6 * 2**o), vv))
        base = g[3][::2, ::2]
    if not pts:
        return np.empty((0, 3))
    p = np.asarray(pts)
    return p[np.argsort(p[:, 3])[::-1][:limit], :3]


def sample(a, x, y, mode="bilinear"):
    h, w = a.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    if mode == "nearest":
        return a[np.rint(y).astype(int), np.rint(x).astype(int)]
    ix = np.floor(x).astype(int)
    iy = np.floor(y).astype(int)
    jx = np.minimum(ix + 1, w - 1)
    jy = np.minimum(iy + 1, h - 1)
    u = x - ix
    v = y - iy
    if a.ndim == 3:
        u = u[..., None]
        v = v[..., None]
    return (
        (1 - u) * (1 - v) * a[iy, ix]
        + u * (1 - v) * a[iy, jx]
        + (1 - u) * v * a[jy, ix]
        + u * v * a[jy, jx]
    )


def describe(a, points, improvements=()):
    """Rotate a 16 by 16 sampling grid and accumulate 16 spatial histograms."""
    # Baseline: 36-bin orientation, rotated 16x16 grid, 4x4x8 hard histograms, L2 norm.
    # Optional E1b: scale-adapted sampling, Gaussian weighting, clipping/renormalization.
    gx, gy = gradients(a)
    coords = np.arange(16) - 7.5
    X, Y = np.meshgrid(coords, coords)
    X = X.ravel()
    Y = Y.ravel()
    cell = ((Y + 7.5).astype(int) // 4) * 4 + (X + 7.5).astype(int) // 4
    weight = np.exp(-(X * X + Y * Y) / 128)
    valid = []
    des = []
    h, w = a.shape
    for x, y, s in points:
        scale = s if "scale" in improvements else 1.0
        radius = 12 * scale
        if x < radius or y < radius or x >= w - radius or y >= h - radius:
            continue
        dx = sample(gx, x + X * scale, y + Y * scale)
        dy = sample(gy, x + X * scale, y + Y * scale)
        mag = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx) % (2 * np.pi)
        hist = np.bincount(
            np.floor(ang * 36 / (2 * np.pi)).astype(int) % 36, weights=mag, minlength=36
        )
        theta = (np.argmax(hist) + 0.5) * 2 * np.pi / 36
        u = x + scale * (X * np.cos(theta) - Y * np.sin(theta))
        v = y + scale * (X * np.sin(theta) + Y * np.cos(theta))
        dx = sample(gx, u, v)
        dy = sample(gy, u, v)
        mag = np.hypot(dx, dy)
        ang = (np.arctan2(dy, dx) - theta) % (2 * np.pi)
        if "gaussian" in improvements:
            mag *= weight
        bins = np.floor(ang * 8 / (2 * np.pi)).astype(int) % 8
        d = np.bincount(cell * 8 + bins, weights=mag, minlength=128)
        n = np.linalg.norm(d)
        if n < 1e-10:
            continue
        d = d / n
        if "clip" in improvements:
            d = np.minimum(d, 0.2)
            d /= max(np.linalg.norm(d), 1e-10)
        valid.append((x, y, s))
        des.append(d)
    return np.asarray(valid).reshape(-1, 3), np.asarray(des, dtype=np.float32).reshape(
        -1, 128
    )


def features(
    img, detector="sift", improvements=("scale", "gaussian", "clip"), limit=800
):
    a = gray(img)
    p = dog(a, limit) if detector == "sift" else harris(a, limit)
    return describe(a, p, improvements)


def match(f1, f2, ratio=0.75):
    p, d = f1
    q, e = f2
    if len(d) == 0 or len(e) < 2:
        return np.empty((0, 4))
    dist = np.maximum(
        0, (d * d).sum(1)[:, None] + (e * e).sum(1)[None, :] - 2 * d @ e.T
    )
    ix = np.argpartition(dist, 1, axis=1)[:, :2]
    vals = np.take_along_axis(dist, ix, axis=1)
    order = np.argsort(vals, axis=1)
    ix = np.take_along_axis(ix, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    good = (
        np.ones(len(d), bool) if ratio is None else vals[:, 0] < ratio**2 * vals[:, 1]
    )
    return np.column_stack([p[good, :2], q[ix[good, 0], :2]])


def normpts(p):
    c = p.mean(0)
    s = np.sqrt(2) / max(np.linalg.norm(p - c, axis=1).mean(), 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return project(T, p), T


def project(H, p):
    t = np.column_stack([p, np.ones(len(p))]) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pole = np.abs(t[:, 2]) <= 1e-12 * np.linalg.norm(H[2]) * np.sqrt(1 + np.sum(p**2,axis=1))
        t[pole, 2] = np.nan
        return t[:, :2] / t[:, 2:]


def dlt(m, normalize=True):
    """Solve A h = 0. Four pairs need the full right nullspace of an 8 by 9 matrix."""
    if len(m) < 4:
        raise ValueError("fewer than four correspondences")
    p, q = m[:, :2], m[:, 2:]
    if not np.isfinite(m).all():
        raise ValueError("nonfinite coordinates")
    if len(m) == 4:
        # Any repeated point also forces a zero-area triangle.
        for pts in (p,q):
            a,b,c,d = pts
            for x,y,z in ((a,b,c),(a,b,d),(a,c,d),(b,c,d)):
                u,v = y-x
                r,s = z-x
                if abs(u*s-v*r) <= 1e-9 * max(1.,u*u+v*v+r*r+s*s):
                    raise ValueError("collinear or repeated sample")
    elif min(len(np.unique(t,axis=0)) for t in (p,q)) < 4:
        raise ValueError("insufficient distinct points")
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
    if not np.isfinite(H).all() or np.linalg.cond(H) >= 1e12:
        raise ValueError("singular or ill-conditioned H")
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H))


def errors(H, m):
    return np.linalg.norm(project(H, m[:, :2]) - m[:, 2:], axis=1)


def support(e, m, tau, conflicts):
    mask = np.isfinite(e) & (e <= tau)
    # A coordinate votes once. Resolve collisions by increasing residual.
    if conflicts:
        ids = np.flatnonzero(mask)
        src, dst = set(), set()
        for i in ids[np.argsort(e[ids], kind="stable")]:
            a,b = tuple(m[i,:2]), tuple(m[i,2:])
            if a in src or b in dst:
                mask[i] = False
            else:
                src.add(a)
                dst.add(b)
    return mask


def ransac(m, iters=500, tau=3, seed=0, normalize=True, refit=True):
    """Select by support, then residual sum. Refit once and recompute support."""
    if len(m) < 4:
        raise ValueError("insufficient matches")
    rng = np.random.default_rng(seed)
    conflicts = any(len(np.unique(t,axis=0)) < len(m) for t in np.hsplit(m,2))
    best = None
    score = (-1, -np.inf)
    for i in range(iters):
        try:
            H = dlt(m[rng.choice(len(m), 4, replace=False)], normalize)
            e = errors(H, m)
            mask = support(e, m, tau, conflicts)
            n = int(mask.sum())
            s = (n, -float(e[mask].sum()))
            if s > score:
                best = (H, mask, i + 1)
                score = s
        except (ValueError, np.linalg.LinAlgError):
            continue
    if best is None or score[0] < 4:
        raise ValueError("RANSAC failed")
    H, mask, best_iter = best
    raw = H.copy()
    if refit:
        H = dlt(m[mask], normalize)
    e = errors(H, m)
    mask = support(e, m, tau, conflicts)
    if mask.sum() < 4:
        raise ValueError("fewer than four independent inliers after refit")
    return (
        H,
        mask,
        {
            "best_iteration": best_iter,
            "iterations": iters,
            "inliers": int(mask.sum()),
            "matches": len(m),
            "inlier_ratio": float(mask.mean()),
            "raw_H": raw.tolist(),
        },
    )


def chain(pair_H, ref):
    """pair_H[i] maps i to i+1. Return maps from each image into ref."""
    out = [None] * (len(pair_H) + 1)
    out[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        out[i] = out[i + 1] @ pair_H[i]
    for i in range(ref + 1, len(out)):
        out[i] = out[i - 1] @ np.linalg.inv(pair_H[i - 1])
    return out


def corners(img):
    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def check_domain(H, im):
    # The affine denominator takes its extrema at rectangle vertices.
    if not np.isfinite(H).all() or np.linalg.cond(H) >= 1e12:
        raise ValueError("singular or ill-conditioned H")
    c = corners(im)
    z = np.c_[c, np.ones(4)] @ H[2]
    eps = 1e-8 * np.max(np.abs(z))
    if z.min() <= eps and z.max() >= -eps:
        raise ValueError("projection pole in image")
    return z


def canvas(images, Hs):
    for im,H in zip(images,Hs):
        check_domain(H,im)
    pts = np.concatenate([project(H, corners(im)) for im, H in zip(images, Hs)])
    lo = np.floor(pts.min(0))
    hi = np.ceil(pts.max(0))
    if not np.isfinite(pts).all() or np.max(hi-lo) >= 20_000_000:
        raise ValueError("unstable/oversized canvas")
    w,h = map(int, hi-lo+1)
    if not np.isfinite(pts).all() or w < 1 or h < 1 or w * h > 20_000_000:
        raise ValueError("unstable/oversized canvas")
    T = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    return (h, w), [T @ H for H in Hs]


def warp(img, H, shape, direction="inverse", interp="bilinear"):
    """Return float RGB/BGR values and an independent geometric coverage mask."""
    check_domain(H, img)
    h, w = shape
    ih, iw = img.shape[:2]
    out = np.zeros((h, w, 3), np.float32)
    mask = np.zeros((h, w), bool)
    if direction == "inverse":
        yy, xx = np.indices((h, w))
        p = project(np.linalg.inv(H), np.column_stack([xx.ravel(), yy.ravel()]))
        x, y = p.T
        ok = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0)
            & (y >= 0)
            & (x <= iw - 1)
            & (y <= ih - 1)
        )
        out.reshape(-1, 3)[ok] = sample(img, x[ok], y[ok], interp)
        mask = ok.reshape(h, w)
    else:
        yy, xx = np.indices((ih, iw))
        p = project(H, np.column_stack([xx.ravel(), yy.ravel()]))
        good = np.isfinite(p).all(1)
        p = p[good]
        pix = img.reshape(-1, 3)[good].astype(np.float32)
        x, y = p.T
        if interp == "nearest":
            ix = np.rint(x).astype(int)
            iy = np.rint(y).astype(int)
            ok = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
            out[iy[ok], ix[ok]] = pix[ok]
            mask[iy[ok], ix[ok]] = True
        else:
            ix = np.floor(x).astype(int)
            iy = np.floor(y).astype(int)
            u = x - ix
            v = y - iy
            weight = np.zeros((h, w), np.float32)
            for dx, dy, z in [
                (0, 0, (1 - u) * (1 - v)),
                (1, 0, u * (1 - v)),
                (0, 1, (1 - u) * v),
                (1, 1, u * v),
            ]:
                X = ix + dx
                Y = iy + dy
                ok = (X >= 0) & (Y >= 0) & (X < w) & (Y < h) & (z > 1e-8)
                np.add.at(weight, (Y[ok], X[ok]), z[ok])
                np.add.at(out, (Y[ok], X[ok]), pix[ok] * z[ok, None])
            mask = weight > 0
            out[mask] /= weight[mask, None]
    return out, mask


def blend(a, ma, b, mb, band="full"):
    """Blend across the midpoint of the shared horizontal extent."""
    out = a.copy()
    out[mb & ~ma] = b[mb & ~ma]
    ov = ma & mb
    if ov.any():
        y, x = np.where(ov)
        left = x.min()
        right = x.max()
        mid = (left + right) / 2
        width = max(1, right - left) if band == "full" else int(band)
        alpha = (
            (x <= mid).astype(float)
            if width == 0
            else np.clip(0.5 + (mid - x) / width, 0, 1)
        )
        # Reverse transition if the second frame lies to the left.
        if np.where(mb)[1].mean() < np.where(ma)[1].mean():
            alpha = 1 - alpha
        out[y, x] = a[y, x] * alpha[:, None] + b[y, x] * (1 - alpha[:, None])
    return out, ma | mb


def stitch(images, Hs, band="full"):
    shape, Ts = canvas(images, Hs)
    out, mask = warp(images[0], Ts[0], shape)
    for im, T in zip(images[1:], Ts[1:]):
        b, mb = warp(im, T, shape)
        out, mask = blend(out, mask, b, mb, band)
    return np.clip(out, 0, 255).astype(np.uint8), mask
