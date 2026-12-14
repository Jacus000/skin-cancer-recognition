import math
import torch
from augmentation import Augmentations

class TensorLoader:
    def __init__(self, d, split, batch_size=64, shuffle=False, augment=None, random_crop=False, sample_weights=None, device="cpu", S=128):
        if isinstance(d, str):
            d = torch.load(d)
        idx = d[f"{split}_idx"]
        self.X = d["X"][idx].to(device)
        self.y = d["y"][idx].to(device)
        self.dataset = self.y
        self.mean = d["mean"].to(device)[None, :, None, None]
        self.std  = d["std"].to(device)[None, :, None, None]
        self.sample_weights = None if sample_weights is None else sample_weights.to(device)
        self.batch_size, self.shuffle, self.S = batch_size, shuffle, S
        self.augment, self.random_crop = augment, random_crop

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    def __iter__(self):
        n, dev = len(self.y), self.y.device
        if self.sample_weights is not None:
            idx = torch.multinomial(self.sample_weights, n, replacement=True)
        elif self.shuffle:
            idx = torch.randperm(n, device=dev)
        else:
            idx = torch.arange(n, device=dev)
        for i in range(0, n, self.batch_size):
            b = idx[i:i + self.batch_size]
            x = self.X[b].float() / 255
            x = (Augmentations.random_crop_w(x, self.S) if self.random_crop
                 else Augmentations.center_crop_w(x, self.S))
            if self.augment is not None:
                x = self.augment(x)
            yield (x - self.mean) / self.std, self.y[b]