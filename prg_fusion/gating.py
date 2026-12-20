"""Deviation descriptors and the two-logit reliability gate."""

import torch
from torch import nn


def make_gate(channels):
    return nn.Sequential(nn.Conv2d(channels, 16, 1), nn.SiLU(), nn.Conv2d(16, 2, 1))


def ood_features(x, mu, std, spatial_std, gate_type="ood_only"):
    """Return local, frame-mean, and frame-standard-deviation shifts in that order."""
    if gate_type != "dglobal_only":
        local = ((x - mu) / (std + 1e-4)).abs().mean(1, keepdim=True).log1p()
        if gate_type == "dlocal_only":
            return local
    mean = ((x.mean((2, 3), keepdim=True) - mu) / (std + 1e-4)).abs().mean(1, keepdim=True)
    spatial = x.std((2, 3), keepdim=True, unbiased=False)
    spread = ((spatial - spatial_std) / (spatial_std + 1e-4)).abs().mean(1, keepdim=True)
    global_stats = torch.cat((mean.log1p(), spread.log1p()), dim=1).expand(-1, -1, *x.shape[2:])
    return global_stats if gate_type == "dglobal_only" else torch.cat((local, global_stats), dim=1)
