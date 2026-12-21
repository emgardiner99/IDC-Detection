"""Step 5: transfer learning with a pretrained ResNet-18 (Lecture 17), feature extraction.

The ImageNet-pretrained backbone is frozen and turns every patch into 512 numbers once.
A new PyTorch head (dropout + Linear 512 -> 2) is trained on those features with early stopping.
Fine-tuning the backbone is left out on purpose: on a laptop CPU it would take hours.

Pretrained weights: torchvision ResNet18_Weights.IMAGENET1K_V1 (ImageNet-1k, 1.28M photos,
1,000 everyday-object classes), downloaded automatically the first time (~45 MB).

Run:  python -m src.train_resnet          (add --quick for a smoke test)
Makes: cache/resnet_features.npz, models/resnet_head.pt, results/resnet_history.json,
       figures/resnet_loss_curves.png
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.common import binary_metrics, load_config, load_split, save_json, set_seed
from src.nets import batches, fit, get_device, predict_proba

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def make_backbone(pretrained=True):
    """ResNet-18 with its 1,000-class head replaced by Identity -> outputs 512 features."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Identity()
    for p in model.parameters():
        p.requires_grad = False                          # frozen: feature extraction
    return model.eval()


def prepare_for_resnet(X, size):
    """uint8 [N,H,W,3] -> ImageNet-normalized float [N,3,size,size]."""
    x = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-1] != size:
        x = nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def extract(backbone, X, size, device, batch_size=256):
    feats = []
    with torch.inference_mode():
        for b in batches(len(X), batch_size, shuffle=False):
            feats.append(backbone(prepare_for_resnet(X[b.numpy()], size).to(device)).cpu())
    return torch.cat(feats).numpy()


def make_head(dropout=0.2):
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="testing only: random weights if the download is not possible")
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    r = cfg["resnet"]
    print(f"Device: {device}")

    feat_path = cfg["cache_dir"] / "resnet_features.npz"
    t0 = time.time()
    backbone = make_backbone(pretrained=not args.no_pretrained).to(device)
    feats, labels = {}, {}
    for split in ["train", "val", "test"]:
        X, y, _ = load_split(cfg, split)
        feats[split] = extract(backbone, X, r["input_size"], device)
        labels[split] = y
        print(f"  extracted {split}: {feats[split].shape}")
    extract_seconds = time.time() - t0
    np.savez_compressed(feat_path, **{f"F_{s}": feats[s] for s in feats},
                        **{f"y_{s}": labels[s] for s in labels})
    print(f"Feature extraction took {extract_seconds / 60:.1f} min")

    ftr, fva = torch.from_numpy(feats["train"]), torch.from_numpy(feats["val"])
    ttr, tva = torch.from_numpy(labels["train"]).long(), torch.from_numpy(labels["val"]).long()
    set_seed(cfg["seed"])
    head = make_head()
    t1 = time.time()
    h = fit(head, ftr, ttr, fva, tva, device, 2 if args.quick else r["head_epochs"], r["head_lr"],
            batch_size=256, patience=r["patience"], weight_decay=1e-4, seed=cfg["seed"])
    h["head_seconds"] = time.time() - t1
    h["extract_seconds"] = extract_seconds
    h["val_metrics"] = binary_metrics(labels["val"], predict_proba(head, fva, device))
    h["trainable_params"] = sum(p.numel() for p in head.parameters())
    h["backbone_params"] = sum(p.numel() for p in backbone.parameters())
    h["pretrained"] = not args.no_pretrained
    torch.save(head.state_dict(), cfg["model_dir"] / "resnet_head.pt")
    save_json(h, cfg["results_dir"] / "resnet_history.json")
    print(f"ResNet head: best epoch {h['best_epoch']}, val acc {h['val_metrics']['accuracy']:.3f}, "
          f"val ROC-AUC {h['val_metrics']['roc_auc']:.3f}")

    fig, ax = plt.subplots(figsize=(4, 3))
    ep = range(1, len(h["train_loss"]) + 1)
    ax.plot(ep, h["train_loss"], "-o", ms=3, label="train", color="#4C72B0")
    ax.plot(ep, h["val_loss"], "--o", ms=3, label="validation", color="#C44E52")
    ax.axvline(h["best_epoch"], color="#333", lw=1, ls=":")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    ax.set_title("ResNet-18 features + new head", fontweight="bold"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(cfg["fig_dir"] / "resnet_loss_curves.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
