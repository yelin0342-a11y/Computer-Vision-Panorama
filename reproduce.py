"""Run a single comparison or the full series from the repository root."""

import argparse, subprocess, sys, json
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--experiment",
    required=True,
    choices=["all", "E1a", "E1b"] + ["E" + str(i) for i in range(2, 10)],
)
parser.add_argument("--out", type=Path, default=Path("reproduced"))
a = parser.parse_args()
out = (root / a.out).resolve() / a.experiment
out.mkdir(parents=True, exist_ok=False)


def run(script, *args):
    subprocess.run(
        [sys.executable, root / "panorama_prepare" / script, *args],
        cwd=root,
        check=True,
    )


run(
    "experiments_final.py",
    "--experiment",
    a.experiment,
    "--set1",
    "final_data/set1",
    "--set2",
    "set2_frames",
    "--intervals",
    "final_data/intervals",
    "--checkpoints",
    "checkpoints.json",
    "--out",
    out,
)
if a.experiment in ("E7", "all"):
    end = out / "E7_endpoint"
    run(
        "e7_endpoint_eval.py",
        "--intervals",
        "final_data/intervals",
        "--points",
        "endpoint_checkpoints.json",
        "--out",
        end,
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((end / "stats.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    x = [r["interval"] for r in rows]
    for ax, key, label in zip(
        axes,
        ["mean_inliers", "last_frame_error_px"],
        ["Mean inliers per pair", "Endpoint error (px)"],
    ):
        ax.plot(x, [r[key] for r in rows], "o-")
        ax.set(xticks=x, xlabel="Frame interval", ylabel=label)
    fig.tight_layout()
    fig.savefig(end / "comparison.png", dpi=160)
    plt.close(fig)
    print("Final E7:", end / "stats.csv")
run("summarize_results.py", out)
