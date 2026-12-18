import torch
from torch import nn


def _per_block(value, n):
    return list(value) if isinstance(value, (list, tuple)) else [value] * n


ACTIVATIONS = {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.1), "gelu": nn.GELU, "silu": nn.SiLU}
POOLING = {"max": lambda: nn.MaxPool2d(2), "avg": lambda: nn.AvgPool2d(2), "stride": None, "none": None}


class ConvNet(nn.Module):
    def __init__(self, num_classes=7, channels=(32, 64, 128, 256), kernel_sizes=3, convs_per_block=1, pooling="max", 
                batch_norm=False, bn_position="before_act", conv_dropout=0.0, head="gap", hidden=(256,), fc_dropout=0.0,
                activation="relu", input_size=128):
        super().__init__()
        n = len(channels)
        act = ACTIVATIONS[activation]
        blocks, c_in = [], 3
        for c_out, k, pool, bn, drop in zip(channels, _per_block(kernel_sizes, n), _per_block(pooling, n),
                                            _per_block(batch_norm, n), _per_block(conv_dropout, n)):
            layers = []
            for j in range(convs_per_block):
                stride = 2 if pool == "stride" and j == convs_per_block - 1 else 1
                bn_before = bn and bn_position == "before_act"
                layers.append(nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=not bn_before))  # BN ma własny bias
                if bn_before:
                    layers += [nn.BatchNorm2d(c_out), act()]
                elif bn:
                    layers += [act(), nn.BatchNorm2d(c_out)]
                else:
                    layers.append(act())
                c_in = c_out
            if POOLING[pool] is not None:
                layers.append(POOLING[pool]())
            if drop > 0:
                layers.append(nn.Dropout2d(drop))
            blocks.append(nn.Sequential(*layers))
        self.features = nn.Sequential(*blocks)

        if head == "gap":
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            d_in = c_in
        else:   # flatten
            self.pool = nn.Flatten()
            with torch.no_grad():
                d_in = self.features(torch.zeros(1, 3, input_size, input_size)).numel()

        fc = []
        for h in hidden:
            fc += [nn.Linear(d_in, h), act()]
            if fc_dropout > 0:
                fc.append(nn.Dropout(fc_dropout))
            d_in = h
        fc.append(nn.Linear(d_in, num_classes))
        self.classifier = nn.Sequential(*fc)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
