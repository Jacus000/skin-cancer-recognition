import torch

from torch import nn
from pathlib import Path
import sys

DATA_DIR = Path(__file__).resolve() / 'data_imgs'

class ConvolutionalNN(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


if __name__ == "__main__":
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    print(device)