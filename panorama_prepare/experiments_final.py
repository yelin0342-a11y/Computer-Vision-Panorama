import argparse, csv, json, itertools, traceback
from pathlib import Path
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from panorama import *

ALL = ["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]


def load(folder):
    paths = sorted(Path(folder).glob("frame_*.jpg")) + sorted(
        Path(folder).glob("frame_*.png")
    )
    if len(paths) < 2:
        raise ValueError(f"Need >=2 extracted frames in {folder}")
    ims = [cv2.imread(str(p)) for p in paths]
    if any(x is None for x in ims):
        raise ValueError("Unreadable frame")
    return ims


from test_pairs import downscaled_copy, rotated_copy, correct_matches


def transformed(im, kind, value):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    if kind == "scale":
        img, H = downscaled_copy(gray, value)
    else:
        img, H = rotated_copy(gray, value)

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), H


def truth(m, H, tol=2.0):
    idx = np.arange(len(m))
    pairs = np.column_stack([idx, idx])

    ok = correct_matches(m[:, :2], m[:, 2:], pairs, H, tol)

    return {
        "matches": len(m),
        "correct": int(ok.sum()),
        "precision": float(ok.mean()) if len(ok) else 0,
    }


def polyarea(p):
    x, y = p.T
    return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2


class Runner:
    def __init__(self, args):
        self.a = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.ims = {}
        self.cache = {}
        self.check = (
            json.loads(Path(args.checkpoints).read_text())
            if args.checkpoints and Path(args.checkpoints).exists()
            else {}
        )

    def images(self, key="set1"):
        if key not in self.ims:
            self.ims[key] = load(getattr(self.a, key))
        return self.ims[key]

    def feat(self, key, i, det="sift", imp=("scale", "gaussian", "clip")):
        k = (key, i, det, tuple(imp))
        if k not in self.cache:
            self.cache[k] = features(self.images(key)[i], det, imp, self.a.limit)
        return self.cache[k]

    def matches(
        self, key="set1", ratio=0.75, det="sift", imp=("scale", "gaussian", "clip")
    ):
        return [
            match(self.feat(key, i, det, imp), self.feat(key, i + 1, det, imp), ratio)
            for i in range(len(self.images(key)) - 1)
        ]

    def pairH(self, key="set1"):
        return [ransac(m, 500, 3, self.a.seed)[0] for m in self.matches(key)]

    def save(self, ex, rows, field=None):
        if not rows:
            raise ValueError("No results")
        folder = self.out / ex
        folder.mkdir(exist_ok=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (folder / "stats.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        (folder / "stats.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )
        if field:
            vals = [r.get(field) for r in rows]
            idx = [
                i
                for i, v in enumerate(vals)
                if isinstance(v, (int, float)) and np.isfinite(v)
            ]
            if idx:
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(idx, [vals[i] for i in idx], ".-", lw=1)
                ax.set(
                    xlabel="Row index in stats.csv (zero-based)", ylabel=field, title=ex
                )
                fig.tight_layout()
                fig.savefig(folder / "plot.png", dpi=150)
                plt.close(fig)

    def pic(self, ex, name, img):
        folder = self.out / ex
        folder.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / f"{name}.jpg"), np.clip(img, 0, 255).astype(np.uint8))

    def E1a(self):
        rows = []
        im = self.images()[0]
        for det in ["harris", "sift"]:
            f = self.feat("set1", 0, det, ())
            for scale in [1.5, 2, 3]:
                b, H = transformed(im, "scale", scale)
                m = match(f, features(b, det, (), self.a.limit))
                rows.append({"detector": det, "pair": f"down_{scale}", **truth(m, H)})
            for i, m in enumerate(self.matches(det=det, imp=())):
                cp = self.check.get(f"{i}-{i+1}")
                r = {"detector": det, "pair": f"{i}-{i+1}", "matches": len(m)}
                if cp is not None:
                    r.update(
                        {
                            f"proxy_{k}": v
                            for k, v in truth(m, dlt(np.asarray(cp, float))).items()
                            if k != "matches"
                        }
                    )
                rows.append(r)
        self.save("E1a", rows, "correct")

    def E1b(self):
        rows = []
        im = self.images()[0]
        options = ["scale", "gaussian", "clip"]
        variants = [
            ("baseline", ()),
            ("add_scale", ("scale",)),
            ("add_gaussian", ("scale", "gaussian")),
            ("full", tuple(options)),
        ] + [(f"remove_{x}", tuple(v for v in options if v != x)) for x in options]
        pairs = [
            (k, v, *transformed(im, k, v))
            for k, vs in [("scale", [1.5, 2, 3]), ("rotate", [15, 30, 90])]
            for v in vs
        ]
        for label, imp in variants:
            f = self.feat("set1", 0, "sift", imp)
            for kind, v, b, H in pairs:
                m = match(f, features(b, "sift", imp, self.a.limit))
                rows.append(
                    {"variant": label, "transform": kind, "value": v, **truth(m, H)}
                )
        self.save("E1b", rows, "precision")

    def E2(self):
        rows = []
        for ratio in [None, 0.6, 0.75, 0.9]:
            for i, m in enumerate(self.matches(ratio=ratio)):
                row = {"ratio": str(ratio), "pair": i, "matches": len(m), "draws": 500 if len(m)>=4 else 0}
                try:
                    H, mask, s = ransac(m, 500, 3, self.a.seed)
                    p = s["inlier_ratio"]
                    n = (
                        int(np.ceil(np.log(0.01) / np.log1p(-(p**4))))
                        if 0 < p < 1
                        else (1 if p == 1 else None)
                    )
                    row.update(
                        inliers=s["inliers"],
                        inlier_ratio=p,
                        best_iteration=s["best_iteration"],
                        estimated_iterations_99pct=n,
                    )
                except ValueError as e:
                    row["failure"] = str(e)
                rows.append(row)
        self.save("E2", rows, "inlier_ratio")

    def E3(self):
        rows = []
        for i, m in enumerate(self.matches()):
            cp = np.asarray(self.check.get(f"{i}-{i+1}", []), float)
            if cp.shape != (5, 4):
                raise ValueError(f"Missing 5 manual points for {i}-{i+1}")
            for normalized, refit in itertools.product([False, True], repeat=2):
                row = {"pair": i, "normalized": normalized, "refit": refit}
                try:
                    H, _, stats = ransac(m, 500, 3, self.a.seed, normalized, refit)
                    e = float(errors(H, cp).mean())
                    row.update(
                        mean_check_error_px=e if np.isfinite(e) else None,
                        inliers=stats["inliers"],
                    )
                except (ValueError, np.linalg.LinAlgError) as exc:
                    row["failure"] = str(exc)
                rows.append(row)
        self.save("E3", rows, "mean_check_error_px")

    def E4(self):
        rows = []
        summary = []
        for i, m in enumerate(self.matches()):
            for it, tau in itertools.product([20, 100, 500], [1, 3, 10]):
                vals = []
                for j in range(10):
                    try:
                        _, mask, s = ransac(m, it, tau, self.a.seed + j)
                        n = s["inliers"]
                        vals.append(n)
                        rows.append(
                            {
                                "pair": i,
                                "iterations": it,
                                "tau": tau,
                                "run": j,
                                "inliers": n,
                            }
                        )
                    except ValueError as e:
                        rows.append(
                            {
                                "pair": i,
                                "iterations": it,
                                "tau": tau,
                                "run": j,
                                "failure": str(e),
                            }
                        )
                summary.append(
                    {
                        "pair": i,
                        "iterations": it,
                        "tau": tau,
                        "successful_runs": len(vals),
                        "mean_inliers": float(np.mean(vals)) if vals else None,
                        "variance_inliers": float(np.var(vals)) if vals else None,
                    }
                )
        self.save("E4", summary, "variance_inliers")
        self.save("E4_runs", rows, "inliers")

    def E5(self):
        ims = self.images()
        Hs = self.pairH()
        rows = []
        for i, H in enumerate(Hs):
            shape, Ts = canvas(ims[i : i + 2], [H, np.eye(3)])
            _, valid = warp(ims[i], Ts[0], shape, "inverse", "bilinear")
            for direction, interp in itertools.product(
                ["forward", "inverse"], ["nearest", "bilinear"]
            ):
                im, mask = warp(ims[i], Ts[0], shape, direction, interp)
                rows.append(
                    {
                        "pair": i,
                        "direction": direction,
                        "interpolation": interp,
                        "holes_in_inverse_footprint": int((valid & ~mask).sum()),
                    }
                )
                if i == 0:
                    self.pic("E5", f"{direction}_{interp}", im)
        self.save("E5", rows, "holes_in_inverse_footprint")

    def E6(self):
        rows = []
        ims = self.images()
        Hs = chain(self.pairH(), len(ims) // 2)
        for band in [0, 10, 50, 200, "full"]:
            im, mask = stitch(ims, Hs, band)
            self.pic("E6", str(band), im)
            rows.append(
                {
                    "band_px": band,
                    "valid_pixels": int(mask.sum()),
                    "seam_visibility_manual": "results_final/E6/observations.md",
                    "ghosting_manual": "results_final/E6/observations.md",
                }
            )
        self.save("E6", rows, "valid_pixels")

    def E7(self):
        # Independent manual reference, not exact ground truth: same start/end for all intervals.
        rows = []
        root = Path(self.a.intervals)
        base = load(root / "60")
        manual = []
        for i in range(len(base) - 1):
            cp = np.asarray(self.check.get(f"E7ref_{i}-{i+1}", []), float)
            if cp.shape != (5, 4):
                raise ValueError(f"Missing manual reference points E7ref_{i}-{i+1}")
            manual.append(dlt(cp))
        reference = chain(manual, 0)[-1]
        # Fixed probes in last image; not claimed to be observable points in first image.
        h, w = base[-1].shape[:2]
        probes = np.array(
            [
                [w * 0.25, h * 0.25],
                [w * 0.75, h * 0.25],
                [w * 0.5, h * 0.5],
                [w * 0.25, h * 0.75],
                [w * 0.75, h * 0.75],
            ]
        )
        target = project(reference, probes)
        if not np.isfinite(target).all():
            raise ValueError("Invalid manual reference projection")
        feature_cache = {}
        match_cache = {}
        ref_folder = self.out / "E7"
        ref_folder.mkdir(exist_ok=True)
        (ref_folder / "manual_reference.json").write_text(
            json.dumps(
                {
                    "method": "chain normalized DLT from 5 manually selected points per 60-frame pair; proxy not exact ground truth",
                    "H_last_to_first": reference.tolist(),
                    "last_image_probes": probes.tolist(),
                    "reference_projection": target.tolist(),
                },
                indent=2,
            )
        )
        for interval in [5, 15, 30, 60]:
            folder = root / str(interval)
            records = json.loads((folder / "selection.json").read_text())["saved"]
            ids = [r["src_frame"] for r in records]
            Hs = []
            ns = []
            failures = 0
            for i, (r, t) in enumerate(zip(records, records[1:])):
                a, b = r["src_frame"], t["src_frame"]
                row = {"interval": interval, "pair": i, "src_first": a, "src_second": b}
                try:
                    for item in (r, t):
                        sid = item["src_frame"]
                        if sid not in feature_cache:
                            feature_cache[sid] = features(
                                cv2.imread(str(folder / item["file"])),
                                limit=self.a.limit,
                            )
                    if (a, b) not in match_cache:
                        m = match(feature_cache[a], feature_cache[b])
                        match_cache[a, b] = ransac(m, 500, 3, self.a.seed)
                    H, mask, stats = match_cache[a, b]
                    Hs.append(H)
                    ns.append(stats["inliers"])
                    row.update(inliers=stats["inliers"], matches=stats["matches"])
                except (ValueError, np.linalg.LinAlgError) as exc:
                    row["failure"] = str(exc)
                    failures += 1
                rows.append(row)
            summary = {
                "interval": interval,
                "pair_count": len(ids) - 1,
                "failed_pairs": failures,
                "common_last_src_frame": ids[-1],
                "mean_inliers": float(np.mean(ns)) if ns else None,
            }
            if not failures:
                try:
                    C = chain(Hs, 0)
                    predicted = project(C[-1], probes)
                    error = float(np.linalg.norm(predicted - target, axis=1).mean())
                    summary["last_frame_error_px"] = (
                        error if np.isfinite(error) else None
                    )
                    summary["status"] = (
                        "manual-chain proxy"
                        if np.isfinite(error)
                        else "nonfinite projection"
                    )
                except (ValueError, np.linalg.LinAlgError) as exc:
                    summary["status"] = str(exc)
            else:
                summary["status"] = "broken chain"
            rows.append(summary)
            print("E7 interval", interval, summary, flush=True)
        self.save("E7", rows, "inliers")
        summ = [r for r in rows if "pair_count" in r]
        self.save("E7_summary", summ, "last_frame_error_px")
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        x = [r["interval"] for r in summ]
        for a, field, label in [
            (ax[0], "mean_inliers", "Mean inliers (successful pairs)"),
            (ax[1], "last_frame_error_px", "Last-frame error vs manual chain (px)"),
        ]:
            a.plot(
                x,
                [
                    r.get(field, np.nan) if r.get(field) is not None else np.nan
                    for r in summ
                ],
                "o-",
            )
            a.set(xlabel="Frame interval", ylabel=label, xticks=x)
            a.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(ref_folder / "interval_comparison.png", dpi=160)
        plt.close(fig)

    def E8(self):
        rows = []
        ims = self.images()
        pair = self.pairH()

        for ref in [0, len(ims) // 2]:
            Hs = chain(pair, ref)
            pts = np.concatenate([project(H, corners(im)) for im, H in zip(ims, Hs)])

            row = {"reference": ref}

            if not np.isfinite(pts).all():
                row["status"] = "nonfinite projection"
                rows.append(row)
                continue

            w, h = (np.ceil(pts.max(0)) - np.floor(pts.min(0)) + 1).astype(int)

            row.update(
                canvas_width=int(w), canvas_height=int(h), canvas_area=int(w) * int(h)
            )

            for i in [0, len(ims) - 1]:
                row[f"stretch_frame_{i}"] = polyarea(
                    project(Hs[i], corners(ims[i]))
                ) / polyarea(corners(ims[i]))

            try:
                im, _ = stitch(ims, Hs)
                self.pic("E8", f"ref_{ref}", im)
                row["status"] = "success"
            except (ValueError, np.linalg.LinAlgError) as e:
                row["status"] = str(e)

            rows.append(row)

        self.save("E8", rows, "canvas_area")

    def E9(self):
        rows = []
        for key in ["set1", "set2"]:
            if not Path(getattr(self.a, key)).exists():
                rows.append({"set": key, "failure": "input not available"})
                continue
            ims = self.images(key)
            Hs = []
            for i, m in enumerate(self.matches(key)):
                row = {"set": key, "pair": i, "matches": len(m)}
                try:
                    H, mask, s = ransac(m, 500, 3, self.a.seed)
                    z = np.c_[corners(ims[i]),np.ones(4)] @ H[2]
                    row.update(H=H.tolist(), z_min=float(z.min()), z_max=float(z.max()))
                    row.update(
                        inliers=s["inliers"],
                        inlier_ratio=s["inlier_ratio"],
                        mean_inlier_error_px=float(errors(H, m[mask]).mean()),
                    )
                    a, b = ims[i : i + 2]
                    show = np.concatenate([a, b], axis=1).copy()
                    w = a.shape[1]
                    for j, (x, y, u, v) in enumerate(m[:150]):
                        cv2.line(
                            show,
                            (round(x), round(y)),
                            (round(u) + w, round(v)),
                            (0, 180, 0) if mask[j] else (0, 0, 220),
                            1,
                        )
                    self.pic("E9", f"{key}_pair_{i}", show)
                    try:
                        check_domain(H,a)
                        pair_img, _ = stitch([a, b], [H, np.eye(3)])
                        Hs.append(H)
                        self.pic("E9", f"{key}_stitch_pair_{i}", pair_img)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        row["warp_failure"] = str(exc)
                except (ValueError, np.linalg.LinAlgError) as e:
                    row["failure"] = str(e)
                    show = np.concatenate(ims[i:i+2],axis=1)
                    for x,y,u,v in m:
                        cv2.line(show,(round(x),round(y)),(round(u)+ims[i].shape[1],round(v)),(0,0,220),1)
                    self.pic("E9",f"{key}_pair_{i}",show)
                rows.append(row)
            if len(Hs) == len(ims) - 1:
                try:
                    im, _ = stitch(ims, chain(Hs, len(ims) // 2))
                    self.pic("E9", key + "_panorama", im)
                except (ValueError, np.linalg.LinAlgError) as e:
                    rows.append({"set": key, "failure": str(e)})
        self.save("E9", rows, "inlier_ratio")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["all"] + ALL, default="all")
    p.add_argument("--set1", default="data/set1/frames")
    p.add_argument("--set2", default="data/set2/frames")
    p.add_argument("--intervals", default="data/intervals")
    p.add_argument("--checkpoints", default="data/checkpoints.json")
    p.add_argument("--out", default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=800)
    a = p.parse_args()
    r = Runner(a)
    failed = {}
    for e in ALL if a.experiment == "all" else [a.experiment]:
        try:
            print("Running", e, flush=True)
            getattr(r, e)()
            print("Saved", e, flush=True)
        except Exception as exc:
            failed[e] = str(exc)
            traceback.print_exc()
    (r.out / "run_status.json").write_text(json.dumps({"failed": failed}, indent=2))
    raise SystemExit(1 if failed else 0)
