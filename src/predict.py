"""Live demo: score images the models have never seen, with both the baseline and the network.

Examples:
  python -m src.predict path/to/patch.png another.png      # any image files (resized to 50x50)
  python -m src.predict --tiles path/to/big_photo.jpg      # cut a large image into 50x50 tiles
                                                           # and show a heat map of P(IDC)
  python -m src.predict --random-test 8                    # 8 random held-out test patches

Makes: figures/demo.png (and figures/demo_tiles.png with --tiles)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.common import load_config, load_json, load_split
from src.predictors import load_by_name


def load_patch(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))


def tiles_from_image(path, size, max_side=1000):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        arr = np.asarray(im)
    rows, cols = arr.shape[0] // size, arr.shape[1] // size
    tiles = [arr[r * size:(r + 1) * size, c * size:(c + 1) * size] for r in range(rows) for c in range(cols)]
    return arr[:rows * size, :cols * size], np.stack(tiles), rows, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--tiles", help="a large image to cut into patches")
    ap.add_argument("--random-test", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    roles = load_json(cfg["results_dir"] / "test_results.json")["roles"]
    models = {role: load_by_name(cfg, name) for role, name in roles.items()}
    size = cfg["image_size"]

    if args.tiles:
        canvas, X, rows, cols = tiles_from_image(args.tiles, size)
        fig, axes = plt.subplots(1, 3, figsize=(11, 4))
        axes[0].imshow(canvas); axes[0].set_title("input"); axes[0].axis("off")
        for ax, (role, f) in zip(axes[1:], models.items()):
            p = f(X).reshape(rows, cols)
            ax.imshow(canvas)
            ax.imshow(np.kron(p, np.ones((size, size))), cmap="Reds", alpha=0.55, vmin=0, vmax=1)
            ax.set_title(f"{role}: P(IDC) per 50x50 tile"); ax.axis("off")
            print(f"{role:8s}: {np.mean(p >= 0.5):.0%} of tiles flagged as IDC")
        fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "demo_tiles.png", dpi=150)
        print("Saved", cfg["fig_dir"] / "demo_tiles.png")
        return

    labels = None
    if args.random_test:
        X, y, _ = load_split(cfg, "test")
        idx = np.random.default_rng().choice(len(X), args.random_test, replace=False)
        X, labels = X[idx], y[idx]
        names = [f"test #{i}" for i in idx]
    else:
        if not args.images:
            raise SystemExit("Give image paths, --tiles IMAGE, or --random-test N")
        X = np.stack([load_patch(p, size) for p in args.images])
        names = [p.split("/")[-1][:22] for p in args.images]

    probs = {role: f(X) for role, f in models.items()}
    n = len(X)
    fig, axes = plt.subplots(1, n, figsize=(1.7 * n, 2.4))
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        ax.imshow(X[i]); ax.axis("off")
        truth = "" if labels is None else f"truth: {cfg['class_names'][labels[i]]}\n"
        ax.set_title(f"{truth}base {probs['baseline'][i]:.2f} | net {probs['network'][i]:.2f}", fontsize=7)
        line = f"{names[i]:24s} baseline P(IDC)={probs['baseline'][i]:.2f}  network P(IDC)={probs['network'][i]:.2f}"
        if labels is not None:
            line += f"  truth={cfg['class_names'][labels[i]]}"
        print(line)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "demo.png", dpi=150)
    print("Saved", cfg["fig_dir"] / "demo.png")


if __name__ == "__main__":
    main()
