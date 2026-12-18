import torch
import augmentation

class TensorLoader:

    def __init__(self, d, split, batch_size=64, shuffle=False, device="cpu", S=128):
        idx = d[f"{split}_idx"]
        self.X = d["X"][idx].to(device)
        self.y = d["y"][idx].to(device)
        self.mean = d["mean"].to(device)[None, :, None, None]
        self.std = d["std"].to(device)[None, :, None, None]
        self.batch_size, self.shuffle, self.S = batch_size, shuffle, S
        self.aug = False
        self.sample_weights = None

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
            if self.aug:
                x = augmentation.flip_transpose(augmentation.random_crop_w(x, self.S))
            else:
                x = augmentation.center_crop_w(x, self.S)
            yield (x - self.mean) / self.std, self.y[b]
