"""Pointwise bottleneck shared by the raw-feature control and PRG-Fusion."""

from torch import nn


def make_adapter(c, hid):
    groups = 8 if hid % 8 == 0 else 1
    block = nn.Sequential(
        nn.Conv2d(c, hid, 1, bias=False),
        nn.GroupNorm(groups, hid),
        nn.SiLU(inplace=True),
        nn.Conv2d(hid, c, 1, bias=True),
    )
    nn.init.zeros_(block[-1].weight)
    nn.init.zeros_(block[-1].bias)
    return block
