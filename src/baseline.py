"""Step 3: the first-half baseline, logistic regression (Lectures 9 and 17).

Two versions are compared on the VALIDATION set; the better one goes to the final test:
  A) raw pixels: every patch flattened to 50*50*3 = 7,500 standardized numbers
  B) hand-made color features: mean, std and an 8-bin histogram of each RGB channel (30 numbers)

Run:  python -m src.baseline
Makes: models/baseline.joblib, results/baseline_val.json
"""
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import binary_metrics, load_config, load_split, save_json, set_seed


def pixel_features(X):
    return X.reshape(len(X), -1).astype(np.float32) / 255.0


def color_features(X):
    flat = X.reshape(len(X), -1, 3).astype(np.float32)
    feats = [flat.mean(axis=1), flat.std(axis=1)]
    for c in range(3):
        hist = np.stack([np.histogram(row, bins=8, range=(0, 255))[0] for row in flat[:, :, c]])
        feats.append(hist / flat.shape[1])
    return np.concatenate(feats, axis=1)


FEATURES = {"raw_pixels": pixel_features, "color_features": color_features}


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    Xtr, ytr, _ = load_split(cfg, "train")
    Xva, yva, _ = load_split(cfg, "val")

    results = {}
    for name, featurize in FEATURES.items():
        t0 = time.time()
        Ftr, Fva = featurize(Xtr), featurize(Xva)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        model.fit(Ftr, ytr)
        seconds = time.time() - t0
        prob = model.predict_proba(Fva)[:, 1]
        m = binary_metrics(yva, prob)
        m["train_seconds"] = seconds
        m["n_features"] = int(Ftr.shape[1])
        results[name] = m
        joblib.dump(model, cfg["model_dir"] / f"baseline_{name}.joblib")
        print(f"{name:15s} val acc {m['accuracy']:.3f}  recall {m['recall']:.3f}  "
              f"ROC-AUC {m['roc_auc']:.3f}  ({seconds:.0f}s, {m['n_features']} features)")

    best = max(results, key=lambda k: results[k]["roc_auc"])
    results["chosen"] = best
    print(f"Chosen baseline (best validation ROC-AUC): {best}")
    save_json(results, cfg["results_dir"] / "baseline_val.json")


if __name__ == "__main__":
    main()
