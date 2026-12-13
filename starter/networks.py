"""Shared convolution blocks and three alternative CNNs for comparison."""

import torch
import torch.nn as nn

K = [6, 5, 6]  # classes per question: resize, filter, jpeg
NAMES = ["resize", "filter", "jpeg"]


def cbr(i, o, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)
    )


class Res(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.a = cbr(i, o, stride)
        self.b = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = (
            nn.Identity()
            if (stride == 1 and i == o)
            else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
        )

    def forward(self, x):
        return torch.relu(self.b(self.a(x)) + self.skip(x))


class Forensic(nn.Module):
    """Keeps full resolution in the first layers (fine traces survive), downsamples late,
    pools both the mean and the spread of each feature map."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            cbr(3, 32),
            cbr(32, 32),
            Res(32, 48, 2),
            Res(48, 64, 2),
            Res(64, 96, 2),
            Res(96, 128, 1),
            Res(128, 160, 2),
        )
        self.head = nn.Linear(320, sum(K))

    def forward(self, x):
        z = self.f(x)
        return self.head(torch.cat([z.mean((2, 3)), z.std((2, 3))], 1))


class HighPass(nn.Module):
    """Fixed layer: subtracts a 3x3 blur, leaving only the fine detail where edit traces live."""

    def forward(self, x):
        return torch.cat([x, x - nn.functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)], 1)


class Grid8(nn.Module):
    """Pixel-unshuffle by 8: each 8x8 JPEG block becomes one 'pixel' with 8*8*channels values,
    so every output location sees one whole JPEG block, perfectly aligned. Lossless and cheap."""

    def __init__(self, w=160):
        super().__init__()
        self.hp = HighPass()
        self.f = nn.Sequential(
            nn.PixelUnshuffle(8),
            nn.Conv2d(6 * 64, w, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=True),
            Res(w, w, 1),
            Res(w, w, 1),
            Res(w, w, 1),
            Res(w, w, 1),
        )
        self.head = nn.Linear(2 * w, sum(K))

    def forward(self, x):
        z = self.f(self.hp(x))
        return self.head(torch.cat([z.mean((2, 3)), z.std((2, 3))], 1))


class Dual(nn.Module):
    """Two branches: Grid8 (block-aligned, for JPEG) + a pixel-unshuffle-by-2 residual net
    (lossless early downsampling, for resize/filter traces). Features concatenated."""

    def __init__(self):
        super().__init__()
        self.hp = HighPass()
        self.g = nn.Sequential(
            nn.PixelUnshuffle(8),
            nn.Conv2d(384, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            Res(128, 128, 1),
            Res(128, 128, 1),
        )
        self.p = nn.Sequential(
            nn.PixelUnshuffle(2),
            cbr(24, 64),
            Res(64, 64, 1),
            Res(64, 96, 2),
            Res(96, 128, 2),
            Res(128, 128, 1),
        )
        self.head = nn.Linear(512, sum(K))

    def forward(self, x):
        h = self.hp(x)
        a = self.g(h)
        b = self.p(h)
        return self.head(
            torch.cat([a.mean((2, 3)), a.std((2, 3)), b.mean((2, 3)), b.std((2, 3))], 1)
        )
