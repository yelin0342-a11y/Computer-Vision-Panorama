"""Create labeled comparison figures from actual saved CSV files, without inventing missing values."""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("results")
a = p.parse_args()
root = Path(a.results)
for ex in ("E1a", "E1b", "E2", "E4", "E9"):
    f = root / ex / "stats.csv"
    if not f.exists():
        continue
    df = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    folder = f.parent
    if ex == "E1a":
        df = df[df["pair"].str.startswith("down_")]
        df.pivot(index="pair", columns="detector", values="correct").reindex(
            ["down_1.5", "down_2", "down_3"]
        ).plot.bar(ax=ax, rot=0)
        ax.set(ylabel="Correct matches (2 px)", xlabel="Downscale factor")
    elif ex == "E1b":
        df["condition"] = df["transform"] + " " + df["value"].astype(str)
        order = [
            "baseline",
            "add_scale",
            "add_gaussian",
            "full",
            "remove_scale",
            "remove_gaussian",
            "remove_clip",
        ]
        df.pivot(index="variant", columns="condition", values="precision").reindex(
            order
        ).plot.bar(ax=ax, rot=25)
        ax.set(ylabel="Precision", xlabel="Descriptor variant", ylim=(0, 1.05))
        ax.legend(fontsize=8, ncol=2)
    elif ex == "E2":
        df["ratio"] = df["ratio"].astype("string").fillna("off")
        df.pivot(index="ratio", columns="pair", values="inlier_ratio").plot.bar(
            ax=ax, rot=0
        )
        ax.set(
            ylabel="Inlier ratio (missing = failure)",
            xlabel="Ratio threshold",
            ylim=(0, 1),
        )
        ax.legend(title="Pair")
    elif ex == "E4":
        for (pair, tau), g in df.groupby(["pair", "tau"]):
            ax.plot(
                g["iterations"],
                g["mean_inliers"],
                "o-",
                label=f"pair {pair}, tau={tau}",
            )
        ax.set(
            xlabel="RANSAC iterations",
            ylabel="Mean inliers (successful runs only)",
            xticks=[20, 100, 500],
        )
        ax.legend(fontsize=7, ncol=3)
    elif ex == "E9":
        df = df.dropna(subset=["pair"])
        df.pivot(index="pair", columns="set", values="inlier_ratio").plot.bar(
            ax=ax, rot=0
        )
        ax.set(
            ylabel="Inlier ratio (missing = failure)",
            xlabel="Adjacent frame pair",
            ylim=(0, 1),
        )
    ax.set_title(ex + " comparison")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
