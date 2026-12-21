"""Step 6: pick each model on VALIDATION, then use the TEST set once for both. Makes every
result figure and table in the report.

Run:  python -m src.evaluate
Makes: results/test_results.json, results/comparison_table.md/.csv, results/test_probs.npz,
       figures/test_confusion.png, test_roc_pr.png, test_mistakes.png, test_slide_maps.png,
       figures/val_model_selection.png
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_curve

from src.common import binary_metrics, load_config, load_json, load_split, save_json
from src.eda import slide_map
from src.predictors import load_by_name

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
COLORS = {"baseline": "#8C8C8C", "network": "#C44E52"}


def choose_models(cfg):
    """Everything here uses validation numbers only."""
    b = load_json(cfg["results_dir"] / "baseline_val.json")
    cnn = load_json(cfg["results_dir"] / "cnn_history.json")["runs"]
    candidates = {f"baseline:{k}": v for k, v in b.items() if k != "chosen"}
    candidates.update({f"cnn:{k}": v["val_metrics"] for k, v in cnn.items()})
    rpath = cfg["results_dir"] / "resnet_history.json"
    if rpath.exists():
        candidates["resnet:feature_extraction"] = load_json(rpath)["val_metrics"]
    baseline = f"baseline:{b['chosen']}"
    nets = {k: v for k, v in candidates.items() if not k.startswith("baseline")}
    network = max(nets, key=lambda k: nets[k]["roc_auc"])

    names = list(candidates)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [candidates[n]["accuracy"] for n in names], 0.4, label="accuracy", color="#4C72B0")
    ax.bar(xs + 0.2, [candidates[n]["roc_auc"] for n in names], 0.4, label="ROC-AUC", color="#DD8452")
    ax.set_xticks(xs, [n.replace(":", "\n").replace("_", " ") for n in names], fontsize=7)
    ax.set_ylim(0.5, 1.0); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Validation set: picking the baseline and the network", fontweight="bold")
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "val_model_selection.png"); plt.close(fig)
    return baseline, network, candidates


def train_seconds(cfg, name):
    if name.startswith("baseline"):
        return load_json(cfg["results_dir"] / "baseline_val.json")[name.split(":")[1]]["train_seconds"]
    if name.startswith("cnn"):
        return load_json(cfg["results_dir"] / "cnn_history.json")["runs"][name.split(":")[1]]["train_seconds"]
    h = load_json(cfg["results_dir"] / "resnet_history.json")
    return h["extract_seconds"] + h["head_seconds"]


def pretty(name):
    return {"baseline:raw_pixels": "Logistic regression (raw pixels)",
            "baseline:color_features": "Logistic regression (color features)",
            "cnn:v1_plain": "CNN from scratch (plain)",
            "cnn:v2_regularized": "CNN from scratch (augment + dropout + early stop)",
            "resnet:feature_extraction": "ResNet-18 features + head"}.get(name, name)


def plot_confusions(cfg, res, names):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for ax, n in zip(axes, names):
        cm = np.array(res[n]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        ax.set_xticks([0, 1], ["pred neg", "pred IDC"]); ax.set_yticks([0, 1], ["true neg", "true IDC"])
        ax.set_title(pretty(n), fontsize=8, fontweight="bold")
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "test_confusion.png"); plt.close(fig)


def plot_curves(cfg, y, probs, roles):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for role, n in roles.items():
        fpr, tpr, _ = roc_curve(y, probs[n])
        prec, rec, _ = precision_recall_curve(y, probs[n])
        m = binary_metrics(y, probs[n])
        axes[0].plot(fpr, tpr, color=COLORS[role], lw=2, label=f"{role} (AUC {m['roc_auc']:.3f})")
        axes[1].plot(rec, prec, color=COLORS[role], lw=2, label=f"{role} (AP {m['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], ":", color="#999")
    axes[1].axhline(y.mean(), ls=":", color="#999", label=f"always IDC ({y.mean():.2f})")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate (recall)", title="ROC curve")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall curve")
    for ax in axes:
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "test_roc_pr.png"); plt.close(fig)


def plot_mistakes(cfg, X, y, probs, roles, n=6):
    fig, axes = plt.subplots(4, n, figsize=(n * 1.05, 4.9))
    row = 0
    for role, name in roles.items():
        p = probs[name]
        for kind, mask, order in [("false positives", (y == 0) & (p >= 0.5), -1),
                                  ("missed cancers", (y == 1) & (p < 0.5), 1)]:
            idx = np.where(mask)[0]
            idx = idx[np.argsort(order * p[idx])][:n]       # most confident mistakes first
            for k in range(n):
                ax = axes[row, k]; ax.axis("off")
                if k < len(idx):
                    ax.imshow(X[idx[k]]); ax.set_title(f"p={p[idx[k]]:.2f}", fontsize=6)
            axes[row, 0].text(-6, 25, f"{role}\n{kind}", ha="right", va="center", fontsize=7,
                              fontweight="bold", color=COLORS[role])
            row += 1
    fig.suptitle("Most confident test mistakes (p = predicted probability of IDC)", fontweight="bold", fontsize=9)
    fig.tight_layout(rect=(0.08, 0, 1, 0.96)); fig.savefig(cfg["fig_dir"] / "test_mistakes.png"); plt.close(fig)


def plot_slides(cfg, roles, predictors):
    """Every patch of two test patients, scored by both models and placed back on the slide."""
    df = pd.read_csv(cfg["cache_dir"] / "index.csv", dtype={"group": str})
    test = df[df["split"] == "test"]
    share = test.groupby("group")["label"].mean()
    size = test.groupby("group").size()
    ok = share[(share > 0.15) & (share < 0.6) & (size < 2500)].index.tolist() or share.index.tolist()
    picks = ok[:2]
    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3 * len(picks)))
    axes = np.atleast_2d(axes)
    for r, g in enumerate(picks):
        part = df[df["group"] == g]
        X = np.stack([np.asarray(Image.open(p).convert("RGB").resize((cfg["image_size"],) * 2))
                      for p in part["path"]])
        slide_map(cfg, df, g, axes[r, 0])
        axes[r, 0].set_title(f"Patient {g}: pathologist (truth)", fontsize=8)
        for c, (role, name) in enumerate(roles.items(), start=1):
            probs = dict(zip(part["name"], predictors[name](X)))
            slide_map(cfg, df, g, axes[r, c], probs=probs)
            axes[r, c].set_title(f"{role}: predicted P(IDC)", fontsize=8, color=COLORS[role])
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "test_slide_maps.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pretrained", action="store_true", help="testing only")
    args = ap.parse_args()
    cfg = load_config()

    baseline, network, val = choose_models(cfg)
    roles = {"baseline": baseline, "network": network}
    print(f"Chosen on validation -> baseline: {baseline} | network: {network}")

    X, y, meta = load_split(cfg, "test")
    predictors, probs, res = {}, {}, {}
    for role, name in roles.items():
        predictors[name] = load_by_name(cfg, name, pretrained=not args.no_pretrained)
        t0 = time.time()
        probs[name] = predictors[name](X)
        res[name] = binary_metrics(y, probs[name])
        res[name]["predict_seconds"] = time.time() - t0
        res[name]["train_seconds"] = train_seconds(cfg, name)
    res["always_negative"] = binary_metrics(y, np.zeros(len(y)))

    rows = []
    for role, name in list(roles.items()) + [("reference", "always_negative")]:
        m = res[name]
        rows.append({"role": role, "model": pretty(name) if name != "always_negative" else "Always 'no cancer'",
                     "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "roc_auc": m["roc_auc"],
                     "train_min": m.get("train_seconds", 0) / 60})
    table = pd.DataFrame(rows)
    table.to_csv(cfg["results_dir"] / "comparison_table.csv", index=False)
    md = table.copy()
    for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        md[c] = md[c].map(lambda v: f"{v:.3f}" if v == v else "n/a")
    md["train_min"] = md["train_min"].map(lambda v: f"{v:.1f}")
    lines = ["| " + " | ".join(md.columns) + " |", "|" + "---|" * len(md.columns)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in md.itertuples(index=False)]
    (cfg["results_dir"] / "comparison_table.md").write_text("\n".join(lines) + "\n")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    save_json({"roles": roles, "test": res, "validation": val, "n_test": int(len(y)),
               "test_positive_share": float(y.mean()), "test_patients": int(len(set(meta["group"])))},
              cfg["results_dir"] / "test_results.json")
    np.savez_compressed(cfg["results_dir"] / "test_probs.npz", y=y, baseline=probs[baseline],
                        network=probs[network], path=meta["path"])

    plot_confusions(cfg, res, [baseline, network])
    plot_curves(cfg, y, probs, roles)
    plot_mistakes(cfg, X, y, probs, roles)
    plot_slides(cfg, roles, predictors)
    print("Test figures written to", cfg["fig_dir"])


if __name__ == "__main__":
    main()
