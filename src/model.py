"""Compact U-Net for wall/floor/other. All weights are randomly initialised."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Depthwise-separable residual block: ~8x fewer multiply-adds than two 3x3 convs."""

    def __init__(self, cin, cout, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cin, 3, padding=dilation, dilation=dilation, groups=cin, bias=False),
            nn.BatchNorm2d(cin), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, groups=cout, bias=False),
            nn.BatchNorm2d(cout), nn.Conv2d(cout, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class WallFloorNet(nn.Module):
    def __init__(self, w=32, classes=3):
        super().__init__()
        c = [w, w * 2, w * 4, w * 6, w * 8]
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.SiLU())
        self.enc = nn.ModuleList([Block(c[i], c[i + 1]) for i in range(4)])
        # dilated convs at 1/32 scale widen the receptive field to the whole room
        self.context = nn.Sequential(Block(c[4], c[4], 2), Block(c[4], c[4], 4))
        self.dec = nn.ModuleList([Block(c[i + 1] + c[i], c[i]) for i in range(3, -1, -1)])
        self.head = nn.Conv2d(c[0], classes, 1)

    def forward(self, x):
        size = x.shape[-2:]
        feats = [self.stem(x)]
        for block in self.enc:
            feats.append(block(F.max_pool2d(feats[-1], 2)))
        y = self.context(feats.pop())
        for block in self.dec:
            skip = feats.pop()
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = block(torch.cat([y, skip], 1))
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)
