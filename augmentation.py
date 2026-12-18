import torch


def random_crop_w(x, S):
    """Random width cut W -> S different offset for every sample in the batch."""
    B, C, H, W = x.shape
    off = torch.randint(0, W - S + 1, (B,), device=x.device)
    idx = (off[:, None] + torch.arange(S, device=x.device))[:, None, None, :].expand(B, C, H, S)
    return x.gather(3, idx)


def center_crop_w(x, S):
    off = (x.shape[3] - S) // 2
    return x[..., off:off + S]


def flip_transpose(x):
    """Random reflections and transposition each with p = 1/2 together 8 rotations/reflections of a square"""
    B = x.shape[0]
    m = lambda: (torch.rand(B, device=x.device) < 0.5)[:, None, None, None]
    x = torch.where(m(), x.flip(3), x)
    x = torch.where(m(), x.flip(2), x)
    x = torch.where(m(), x.transpose(2, 3), x)
    return x
