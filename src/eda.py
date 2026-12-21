"""Step 2: exploratory data analysis plots.

Run:  python -m src.eda
Makes: figures/eda_*.png, results/eda_summary.json
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.common import load_config, load_split, save_json

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
NEG, POS = "#4C72B0", "#C44E52"


def example_grid(cfg, X, y, n=8):
    fig, axes = plt.subplots(2, n, figsize=(n * 1.1, 2.6))
    rng = np.random.default_rng(cfg["seed"])
    for row, label in enumerate([0, 1]):
        idx = rng.choice(np.where(y == label)[0], n, replace=False)
        for ax, i in zip(axes[row], idx):
            ax.imshow(X[i]); ax.axis("off")
        axes[row, 0].set_title(cfg["class_names"][label], loc="left", fontsize=9,
                               color=[NEG, POS][label], fontweight="bold")
    fig.suptitle("Example 50x50 patches per class", fontweight="bold")
    fig.tight_layout()
    fig.savefig(cfg["fig_dir"] / "eda_examples.png"); plt.close(fig)


def class_counts(cfg, df):
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    xs = np.arange(3)
    ax.bar(xs - 0.2, counts[0], 0.4, color=NEG, label=cfg["class_names"][0])
    ax.bar(xs + 0.2, counts[1], 0.4, color=POS, label=cfg["class_names"][1])
    for i, s in enumerate(counts.index):
        share = counts.loc[s, 1] / counts.loc[s].sum()
        ax.text(i, counts.loc[s].max() * 1.02, f"{share:.0%} positive", ha="center", fontsize=8)
    ax.set_xticks(xs, [f"{s}\n({df[df.split == s].group.nunique()} patients)" for s in counts.index])
    ax.set_ylabel("patches available")
    ax.set_title("Class balance survives the patient-level split", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "eda_class_counts.png"); plt.close(fig)
    return counts


def per_patient(cfg, df):
    g = df.groupby("group")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    axes[0].hist(g.size(), bins=30, color="#777")
    axes[0].set_xlabel("patches per patient"); axes[0].set_ylabel("patients")
    axes[0].set_title("Patients contribute very different amounts", fontsize=9)
    axes[1].hist(g["label"].mean(), bins=20, color=POS)
    axes[1].set_xlabel("share of a patient's patches that are IDC-positive")
    axes[1].set_title("Cancer share varies by patient", fontsize=9)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "eda_patients.png"); plt.close(fig)


def color_hist(cfg, X, y):
    means = X.reshape(len(X), -1, 3).mean(axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.4), sharey=True)
    for c, (ax, name) in enumerate(zip(axes, ["red", "green", "blue"])):
        bins = np.linspace(0, 255, 40)
        ax.hist(means[y == 0, c], bins=bins, color=NEG, alpha=0.6, density=True, label="negative")
        ax.hist(means[y == 1, c], bins=bins, color=POS, alpha=0.6, density=True, label="positive")
        ax.set_xlabel(f"mean {name} intensity")
    axes[0].set_ylabel("density"); axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("IDC-positive patches are darker and more purple, but the classes overlap",
                 fontweight="bold", fontsize=9)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "eda_color.png"); plt.close(fig)


def slide_map(cfg, df, group, ax, probs=None):
    """Rebuild a patient's slide from its patches using the x/y in the filenames."""
    part = df[df["group"] == group]
    s = 50
    w, h = part["x"].max() + s, part["y"].max() + s
    scale = 0.2                     # 50 px -> 10 px tiles, no gaps
    canvas = np.full((int(h * scale) + 1, int(w * scale) + 1, 3), 255, np.uint8)
    t = int(s * scale)
    for _, r in part.iterrows():
        with Image.open(r["path"]) as im:
            tile = np.asarray(im.convert("RGB").resize((t, t)))
        y0, x0 = int(r["y"] * scale), int(r["x"] * scale)
        canvas[y0:y0 + t, x0:x0 + t] = tile
    ax.imshow(canvas)
    overlay = np.zeros((*canvas.shape[:2], 4))
    for _, r in part.iterrows():
        y0, x0 = int(r["y"] * scale), int(r["x"] * scale)
        if probs is None:
            if r["label"] == 1:
                overlay[y0:y0 + t, x0:x0 + t] = [0.77, 0.31, 0.32, 0.45]
        else:
            p = probs.get(r["name"], np.nan)
            if not np.isnan(p):
                overlay[y0:y0 + t, x0:x0 + t] = [0.77, 0.31, 0.32, 0.75 * p]
    ax.imshow(overlay); ax.axis("off")


def slides(cfg, df):
    train = df[df["split"] == "train"]
    share = train.groupby("group")["label"].mean()
    picks = share[(share > 0.15) & (share < 0.6)].index[:2].tolist() or share.index[:2].tolist()
    fig, axes = plt.subplots(1, len(picks), figsize=(3.6 * len(picks), 3.4))
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, picks):
        slide_map(cfg, df, g, ax)
        ax.set_title(f"Patient {g} (red = pathologist-marked IDC)", fontsize=8)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "eda_slides.png"); plt.close(fig)


def main():
    cfg = load_config()
    df = pd.read_csv(cfg["cache_dir"] / "index.csv", dtype={"group": str})
    X, y, _ = load_split(cfg, "train")
    example_grid(cfg, X, y)
    counts = class_counts(cfg, df)
    per_patient(cfg, df)
    color_hist(cfg, X, y)
    slides(cfg, df)
    summary = {
        "patients": int(df["group"].nunique()),
        "patches": int(len(df)),
        "positive_share": float(df["label"].mean()),
        "available_per_split": {s: {"neg": int(counts.loc[s, 0]), "pos": int(counts.loc[s, 1]),
                                    "patients": int(df[df.split == s].group.nunique())}
                                for s in counts.index},
        "cached_per_split": {s: int(df[(df.split == s) & df.used].shape[0]) for s in ["train", "val", "test"]},
    }
    save_json(summary, cfg["results_dir"] / "eda_summary.json")
    print("EDA figures written to", cfg["fig_dir"])
    print(summary)


if __name__ == "__main__":
    main()
