"""Step 1: index every image, split BY PATIENT into train/val/test once, and cache the subsets.

Run:  python -m src.prepare
Makes: cache/index.csv (every image + its split), cache/{train,val,test}.npz
"""
import re
import time

import numpy as np
import pandas as pd
from PIL import Image

from src.common import load_config, set_seed


def build_index(cfg):
    """Find every image and read group (patient), x, y and label from its filename."""
    pattern = re.compile(cfg["filename_regex"])
    rows, skipped = [], 0
    for path in sorted(cfg["data_dir"].glob(cfg["image_glob"])):
        m = pattern.match(path.name)
        if not m:
            skipped += 1
            continue
        rows.append({"path": str(path), "name": path.name, "group": m["group"],
                     "x": int(m["x"]), "y": int(m["y"]), "label": int(m["label"])})
    if not rows:
        raise SystemExit(f"No images matched in {cfg['data_dir']}. Check data_dir in config.yaml.")
    df = pd.DataFrame(rows)
    # The Kaggle download contains the same patches twice (a second copy in
    # IDC_regular_ps50_idx5/). Keep one copy of each filename.
    before = len(df)
    df = df.drop_duplicates("name").reset_index(drop=True)
    print(f"Found {before:,} files, {before - len(df):,} duplicates removed, {skipped} non-matching skipped")
    return df


def split_by_group(df, fractions, seed):
    """Assign each patient to exactly one split, so test patients are never seen in training."""
    groups = np.array(sorted(df["group"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(fractions["train"] * n))
    n_val = int(round(fractions["val"] * n))
    assign = {g: "train" for g in groups[:n_train]}
    assign.update({g: "val" for g in groups[n_train:n_train + n_val]})
    assign.update({g: "test" for g in groups[n_train + n_val:]})
    df["split"] = df["group"].map(assign)
    return df


def subsample(part, max_n, seed):
    """Random subset of max_n images that keeps the split's class ratio."""
    if max_n is None or len(part) <= max_n:
        return part
    frac = max_n / len(part)
    pieces = [g.sample(n=int(round(len(g) * frac)), random_state=seed)
              for _, g in part.groupby("label")]
    return pd.concat(pieces)

def load_images(paths, size):
    """Read PNGs as RGB uint8 arrays, resized to size x size (edge patches can be smaller)."""
    X = np.empty((len(paths), size, size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BILINEAR)
            X[i] = np.asarray(im)
    return X


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    t0 = time.time()

    df = build_index(cfg)
    df = split_by_group(df, cfg["split_fractions"], cfg["seed"])
    df["used"] = False

    for split in ["train", "val", "test"]:
        part = df[df["split"] == split]
        sub = subsample(part, (cfg.get("max_per_split") or {}).get(split), cfg["seed"])
        sub = sub.sample(frac=1, random_state=cfg["seed"])          # shuffle order
        df.loc[sub.index, "used"] = True
        X = load_images(sub["path"].tolist(), cfg["image_size"])
        np.savez_compressed(cfg["cache_dir"] / f"{split}.npz", X=X, y=sub["label"].to_numpy(),
                            group=sub["group"].to_numpy().astype(str), x=sub["x"].to_numpy(),
                            y_pos=sub["y"].to_numpy(), path=sub["path"].to_numpy().astype(str))
        print(f"{split:5s}: {part['group'].nunique():3d} patients, {len(part):7,} patches available, "
              f"{len(sub):6,} cached ({sub['label'].mean():.1%} positive)")

    df.to_csv(cfg["cache_dir"] / "index.csv", index=False)

    # Leakage check: no patient may appear in two splits
    per_group = df.groupby("group")["split"].nunique()
    assert (per_group == 1).all(), "A patient appears in more than one split!"
    print(f"No patient overlap between splits. Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
