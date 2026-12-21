"""Load any trained model as a function: uint8 images [N,H,W,3] -> P(positive)."""
import joblib
import torch

from src.baseline import FEATURES
from src.nets import TinyVGG, get_device, predict_proba, to_tensor


def load_baseline(cfg, name):
    model = joblib.load(cfg["model_dir"] / f"baseline_{name}.joblib")
    featurize = FEATURES[name]
    return lambda X: model.predict_proba(featurize(X))[:, 1]


def load_cnn(cfg, run):
    device = get_device()
    norm = torch.load(cfg["model_dir"] / "cnn_norm.pt")
    dropout = 0.3 if "regularized" in run else 0.0
    model = TinyVGG(dropout, cfg["image_size"])
    model.load_state_dict(torch.load(cfg["model_dir"] / f"cnn_{run}.pt", map_location="cpu"))
    model.to(device)
    return lambda X: predict_proba(model, to_tensor(X, norm["mean"], norm["std"]), device)


def load_resnet(cfg, pretrained=True):
    from src.train_resnet import extract, make_backbone, make_head
    device = get_device()
    backbone = make_backbone(pretrained).to(device)
    head = make_head()
    head.load_state_dict(torch.load(cfg["model_dir"] / "resnet_head.pt", map_location="cpu"))
    head.to(device)
    size = cfg["resnet"]["input_size"]

    def predict(X):
        F = torch.from_numpy(extract(backbone, X, size, device))
        return predict_proba(head, F, device)
    return predict


def load_by_name(cfg, name, pretrained=True):
    """Names: 'baseline:raw_pixels', 'baseline:color_features', 'cnn:v1_plain',
    'cnn:v2_regularized', 'resnet:feature_extraction'."""
    kind, sub = name.split(":")
    if kind == "baseline":
        return load_baseline(cfg, sub)
    if kind == "cnn":
        return load_cnn(cfg, sub)
    return load_resnet(cfg, pretrained)
