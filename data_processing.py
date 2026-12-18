import os
import sys
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_imgs" / "cancer_data"

CELL_TYPES = {
    "nv": "Melanocytic nevi",
    "mel": "Melanoma",
    "bkl": "Benign keratosis-like lesions ",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratoses",
    "vasc": "Vascular lesions",
    "df": "Dermatofibroma",
}


def load_img(path, S=128):
    """Load image as rgb and shrink height while kepping 4:3 ratio"""
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (S * 4 // 3, S), interpolation=cv2.INTER_AREA)


def split_by_lesion(y, groups, n_splits, seed):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, held = next(sgkf.split(np.zeros(len(y)), y, groups))
    return rest, held


def load_metadata():
    """metadata + img paths +  split train/val/test by lession_id"""
    data = pd.read_csv(DATA_DIR / "HAM10000_metadata.csv", encoding="utf-8")
    images = {os.path.splitext(os.path.basename(x))[0]: x for x in glob(os.path.join(DATA_DIR, "*", "*.jpg"))}

    data["cell_type"] = data["dx"].map(CELL_TYPES.get)
    data["path"] = data["image_id"].map(images.get)
    data["cell_type_id"] = pd.Categorical(data["cell_type"]).codes
    data["age"] = data["age"].fillna(data["age"].mean())

    y = data["cell_type_id"].values
    groups = data["lesion_id"].values
    trval_idx, test_idx = split_by_lesion(y, groups, n_splits=5, seed=42)
    tr, va = split_by_lesion(y[trval_idx], groups[trval_idx], n_splits=5, seed=42)
    train_idx, val_idx = trval_idx[tr], trval_idx[va]

    data["split"] = "train"
    data.loc[val_idx, "split"] = "val"
    data.loc[test_idx, "split"] = "test"
    return data, y, train_idx, val_idx, test_idx


def channel_stats(X, idx, chunk=512):
    """mean and std of channels computed by portions"""
    s=np.zeros(3)
    s2=np.zeros(3)
    n=0
    for i in range(0, len(idx), chunk):
        x = X[idx[i:i + chunk]].astype(np.float64) / 255
        s += x.sum(axis=(0, 2, 3))
        s2 += (x**2).sum(axis=(0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s/n
    std = np.sqrt(s2/n - mean**2)
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


def build_dataset(S, data, y, train_idx, val_idx, test_idx):
    N, W = len(data), S * 4 // 3
    X = np.empty((N, 3, S, W), dtype=np.uint8)

    for i, p in enumerate(data["path"]):
        X[i] = load_img(p, S).transpose(2, 0, 1)

    mean, std = channel_stats(X, np.sort(train_idx))
    print(f" mean {mean.numpy().round(3)}  std {std.numpy().round(3)}")

    out = ROOT / f"ham_{S}.pt"
    torch.save({
        "X": torch.from_numpy(X),
        "y": torch.tensor(y, dtype=torch.long),
        "train_idx": torch.tensor(train_idx), "val_idx": torch.tensor(val_idx), "test_idx": torch.tensor(test_idx),
        "mean": mean, "std": std,
        "classes": list(pd.Categorical(data["cell_type"]).categories),
    }, out)


if __name__ == "__main__":
    #one time only
    sizes = [128, 224]
    data, y, train_idx, val_idx, test_idx = load_metadata()

    for S in sizes:
        build_dataset(S, data, y, train_idx, val_idx, test_idx)
    data.to_csv(ROOT / "ham_meta_split.csv", index=False)
