"""PyTorch building blocks: the CNN, augmentation, and train / evaluate loops (Lectures 13, 14, 16)."""
import copy
import time

import numpy as np
import torch
from torch import nn


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TinyVGG(nn.Module):
    """Three [conv-ReLU-(conv-ReLU)-maxpool] blocks then a small classifier (Lectures 14 & 16).

    50x50x3 -> 25x25x16 -> 12x12x32 -> 6x6x64 -> 2,304 -> 64 -> 2 logits.
    No activation after the last layer: CrossEntropyLoss wants raw logits (Lecture 16 bug).
    """

    def __init__(self, dropout=0.0, size=50):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        side = size // 2 // 2 // 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * side * side, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def to_tensor(X, mean, std):
    """uint8 [N,H,W,3] -> normalized float [N,3,H,W]."""
    x = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    return (x - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)


def augment(x):
    """Random flips and 90-degree rotations. Tissue has no 'up', so the label never changes."""
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=[3])
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=[2])
    k = int(torch.randint(0, 4, (1,)))
    return torch.rot90(x, k, dims=[2, 3]) if k else x


def batches(n, batch_size, shuffle, generator=None):
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]


def predict_proba(model, x, device, batch_size=256):
    """Probability of the positive class for every row of a prepared tensor."""
    model.eval()
    out = []
    with torch.inference_mode():
        for b in batches(len(x), batch_size, shuffle=False):
            logits = model(x[b].to(device))
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


def run_epoch(model, x, y, loss_fn, device, batch_size, optimizer=None, aug=False, generator=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only measures."""
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, correct = 0.0, 0
    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for b in batches(len(x), batch_size, shuffle=train, generator=generator):
            xb, yb = x[b], y[b]
            if aug:
                xb = augment(xb)
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)                          # 1. forward
            loss = loss_fn(logits, yb)                  # 2. loss
            if train:
                optimizer.zero_grad()                   # 3. zero old gradients
                loss.backward()                         # 4. backprop
                optimizer.step()                        # 5. update weights
            total_loss += loss.item() * len(b)
            correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / len(x), correct / len(x)


def fit(model, xtr, ytr, xva, yva, device, epochs, lr, batch_size, patience=None,
        weight_decay=0.0, aug=False, seed=42, log=print):
    """Train with Adam; early stopping on validation loss if patience is set (Lecture 16)."""
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if weight_decay \
        else torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_seconds": []}
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, xtr, ytr, loss_fn, device, batch_size, opt, aug=aug, generator=g)
        vl, va = run_epoch(model, xva, yva, loss_fn, device, batch_size)
        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc", "epoch_seconds"],
                        [tl, ta, vl, va, time.time() - t0]):
            hist[k].append(v)
        flag = ""
        if vl < best_loss:
            best_loss, best_state, best_epoch, bad = vl, copy.deepcopy(model.state_dict()), epoch, 0
            flag = " *best"
        else:
            bad += 1
        log(f"  epoch {epoch:2d}  train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}"
            f"  ({hist['epoch_seconds'][-1]:.0f}s){flag}")
        if patience and bad >= patience:
            log(f"  early stop: no val improvement for {patience} epochs")
            break
    hist["best_epoch"] = best_epoch
    hist["stopped_epoch"] = len(hist["train_loss"])
    if patience:
        model.load_state_dict(best_state)                # keep the best, not the last
    return hist


def overfit_one_batch(model_fn, x, y, device, steps=150, lr=0.003):
    """Sanity check from Lecture 16: a working model should drive loss on one batch to ~0."""
    model = model_fn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    xb, yb = x[:32].to(device), y[:32].to(device)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    return float(loss.item())


def channel_stats(X):
    flat = X.reshape(-1, 3).astype(np.float64) / 255.0
    return torch.tensor(flat.mean(0), dtype=torch.float32), torch.tensor(flat.std(0), dtype=torch.float32)
