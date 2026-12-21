"""Step 4: train the CNN from scratch, twice, and let the loss curves decide (Lecture 16).

  v1 "plain":       no augmentation, no dropout, no early stopping  -> shows what the curves look like
  v2 "regularized": flips/rotations + dropout 0.3 + early stopping   -> the change made because of v1

Run:  python -m src.train_cnn            (add --quick for a 2-epoch smoke test)
Makes: models/cnn_v1.pt, models/cnn_v2.pt, results/cnn_history.json, figures/cnn_loss_curves.png
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.common import binary_metrics, load_config, load_split, save_json, set_seed
from src.nets import (TinyVGG, channel_stats, count_params, fit, get_device, overfit_one_batch,
                      predict_proba, to_tensor)

RUNS = {
    # v1 only needs enough epochs to show the curves; capped at 12 to save time
    "v1_plain":       {"dropout": 0.0, "aug": False, "patience": None, "weight_decay": 0.0, "max_epochs": 12},
    "v2_regularized": {"dropout": 0.3, "aug": True,  "patience": "cfg", "weight_decay": 0.0, "max_epochs": None},
}


def plot_curves(cfg, histories):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, (name, h) in zip(axes, histories.items()):
        ep = range(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], "-o", ms=3, label="train", color="#4C72B0")
        ax.plot(ep, h["val_loss"], "--o", ms=3, label="validation", color="#C44E52")
        best = min(range(len(h["val_loss"])), key=lambda i: h["val_loss"][i]) + 1
        ax.axvline(best, color="#333", lw=1, ls=":")
        ax.text(best, ax.get_ylim()[1] if ax.get_ylim()[1] else 1, f" lowest val (epoch {best})",
                fontsize=7, va="top")
        ax.set_title(name.replace("_", " "), fontweight="bold")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss"); axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "cnn_loss_curves.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 epochs, for checking the code runs")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    c = cfg["cnn"]
    epochs = 2 if args.quick else c["epochs"]
    print(f"Device: {device}")

    Xtr, ytr, _ = load_split(cfg, "train")
    Xva, yva, _ = load_split(cfg, "val")
    mean, std = channel_stats(Xtr)                         # normalization from TRAIN only
    torch.save({"mean": mean, "std": std}, cfg["model_dir"] / "cnn_norm.pt")
    xtr, xva = to_tensor(Xtr, mean, std), to_tensor(Xva, mean, std)
    ttr, tva = torch.from_numpy(ytr).long(), torch.from_numpy(yva).long()

    size = cfg["image_size"]
    sanity = overfit_one_batch(lambda: TinyVGG(0.0, size), xtr, ttr, device)
    print(f"Sanity check, loss after overfitting one batch of 32: {sanity:.4f} (should be near 0)")

    histories, summary = {}, {"sanity_one_batch_loss": sanity}
    for name, r in RUNS.items():
        set_seed(cfg["seed"])
        model = TinyVGG(r["dropout"], size)
        patience = c["patience"] if r["patience"] == "cfg" else None
        print(f"\nTraining {name} ({count_params(model):,} parameters) ...")
        t0 = time.time()
        run_epochs = min(epochs, r["max_epochs"]) if r["max_epochs"] else epochs
        h = fit(model, xtr, ttr, xva, tva, device, run_epochs, c["lr"], c["batch_size"],
                patience=patience, weight_decay=r["weight_decay"], aug=r["aug"], seed=cfg["seed"])
        h["train_seconds"] = time.time() - t0
        prob = predict_proba(model, xva, device)
        h["val_metrics"] = binary_metrics(yva, prob)
        h["params"] = count_params(model)
        h["settings"] = r
        histories[name] = h
        torch.save(model.state_dict(), cfg["model_dir"] / f"cnn_{name}.pt")
        print(f"{name}: best epoch {h['best_epoch']}, val acc {h['val_metrics']['accuracy']:.3f}, "
              f"val ROC-AUC {h['val_metrics']['roc_auc']:.3f}, {h['train_seconds'] / 60:.1f} min")

    summary["runs"] = histories
    summary["device"] = str(device)
    save_json(summary, cfg["results_dir"] / "cnn_history.json")
    plot_curves(cfg, histories)


if __name__ == "__main__":
    main()
