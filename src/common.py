"""Shared helpers: config, paths, seeding, metrics, loading the cached splits."""
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    """Read config.yaml and turn output folders into absolute paths."""
    path = Path(path or os.environ.get("PROJECT_CONFIG") or ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ["data_dir", "cache_dir", "fig_dir", "results_dir", "model_dir"]:
        p = Path(cfg[key])
        cfg[key] = p if p.is_absolute() else ROOT / p
    for key in ["cache_dir", "fig_dir", "results_dir", "model_dir"]:
        cfg[key].mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed):
    """Make numpy, random and torch repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_split(cfg, split):
    """Return (images uint8 [N,H,W,3], labels [N], meta dict) for train/val/test."""
    data = np.load(cfg["cache_dir"] / f"{split}.npz", allow_pickle=False)
    meta = {k: data[k] for k in ["group", "x", "y_pos", "path"]}
    return data["X"], data["y"], meta


def binary_metrics(y_true, prob, threshold=0.5):
    """Accuracy, precision, recall, F1, ROC-AUC and the confusion matrix."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score,
                                 average_precision_score)
    y_true = np.asarray(y_true)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if len(set(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, prob)) if len(set(y_true)) > 1 else float("nan"),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
