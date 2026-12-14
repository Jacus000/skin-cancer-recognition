import torch

class Augmentations:
    def __init__(self, flips=True, transpose=True):
        self.flips, self.transpose = flips, transpose

    @staticmethod
    def random_crop_w(x, S):
        """random width cuts 170 -> S.  Different transformation for every sampel"""
        B, C, H, W = x.shape
        off = torch.randint(0, W - S + 1, (B,), device=x.device)
        idx = (off[:, None] + torch.arange(S, device=x.device))[:, None, None, :].expand(B, C, H, S)
        return x.gather(3, idx)

    @staticmethod
    def center_crop_w(x, S):
        off = (x.shape[3] - S) // 2
        return x[..., off:off + S]

    def __call__(self, x):
        """random reflections and transposition = all together give 8 rotations of a square"""
        B = x.shape[0]
        m = lambda: (torch.rand(B, device=x.device) < 0.5)[:, None, None, None]
        if self.flips:
            x = torch.where(m(), x.flip(3), x)
            x = torch.where(m(), x.flip(2), x)
        if self.transpose:
            x = torch.where(m(), x.transpose(2, 3), x)
        return x