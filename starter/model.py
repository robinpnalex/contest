"""Edit Starter here. Both practice and final training use it by default."""

from networks import NAMES as NAMES
from networks import Dual, Forensic, Grid8, K, Res
from torch import nn


class Starter(nn.Module):
    """The first convolution and pool reduce a 64×64 patch to 16×16."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 32, 7, 2, 3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
            Res(32, 64, 1),
            Res(64, 96, 2),
            Res(96, 128, 2),
        )
        self.head = nn.Linear(128, sum(K))

    def forward(self, x):
        return self.head(self.f(x).mean((2, 3)))


# Each head predicts one edit. Training splits the 17 logits into groups of 6, 5 and 6.
ARCHS = {"starter": Starter, "forensic": Forensic, "grid8": Grid8, "dual": Dual}
