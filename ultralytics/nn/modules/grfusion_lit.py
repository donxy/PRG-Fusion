"""Frozen FLIR interface controls used in the Table VIII comparison."""
import torch
from torch import nn
from torch.nn import functional as F

from .grfusion import GRFusion


CHANNELS = {3: 192, 4: 384, 5: 576}
MOMENT_TERMS = {}


class LiteratureFusion(GRFusion):
    """Use the same optimizer whitelist and FP32 interface as GRFusion."""

    def __init__(self, native, variant, prior=None):
        nn.Module.__init__(self)
        self.layer = native.layer
        self.variant = variant
        self.last = (0.5, 0.5, 0.0)
        c = CHANNELS[self.layer]
        if variant == "film":
            self.modulation = nn.Sequential(nn.Linear(2 * c, c // 4), nn.SiLU(), nn.Linear(c // 4, 2 * c))
            terminal = self.modulation[-1]
        else:
            # Identical bottleneck to GRFusion-OOD, including the bias-free first projection.
            self.adapter = nn.Sequential(
                nn.Conv2d(c, c // 4, 1, bias=False), nn.GroupNorm(8, c // 4),
                nn.SiLU(), nn.Conv2d(c // 4, c, 1),
            )
            terminal = self.adapter[-1]
        nn.init.zeros_(terminal.weight)
        nn.init.zeros_(terminal.bias)

        if variant == "moment":
            self.visual_gate = nn.Conv2d(2 * c, 2, 1)
            nn.init.zeros_(self.visual_gate.weight)
            nn.init.zeros_(self.visual_gate.bias)
            self.register_buffer("clean_mean", prior["mean"].float().clone())
            self.register_buffer("clean_std", prior["std"].float().clone())
        else:
            self.native = native

    def _apply(self, fn, recurse=True):
        probe = fn(next(self.parameters()).new_empty(0))
        if probe.dtype != torch.float32:
            fn = lambda value: value.to(device=probe.device, dtype=torch.float32)
        return nn.Module._apply(self, fn, recurse=recurse)

    def forward(self, inputs):
        dtype = inputs[1].dtype
        with torch.cuda.amp.autocast(enabled=False):
            ir, rgb, native_weight = (x.float() for x in inputs)
            if self.variant == "moment":
                weights = self.visual_gate(torch.cat((rgb, ir), 1)).softmax(1)
                mix = weights[:, :1] * rgb + weights[:, 1:] * ir
                out = mix + self.adapter(mix)
                if self.training and torch.is_grad_enabled():
                    var, mean = torch.var_mean(out, dim=(0, 2, 3), unbiased=False)
                    std = (var + 1e-8).sqrt()
                    MOMENT_TERMS[self.layer] = F.mse_loss(mean, self.clean_mean) + F.mse_loss(std, self.clean_std)
                    with torch.no_grad():
                        self.last = (float(weights[:, 0].mean()), float(weights[:, 1].mean()),
                                     float((weights[:, 0] - weights[:, 1]).abs().mean()))
            else:
                mix = self.native((ir, rgb, native_weight))
                if self.variant == "film":
                    pooled = torch.cat((rgb.mean((2, 3)), ir.mean((2, 3))), dim=1)
                    gamma, beta = self.modulation(pooled).chunk(2, dim=1)
                    out = (1 + gamma[:, :, None, None]) * mix + beta[:, :, None, None]
                else:
                    out = mix + self.adapter(mix)
        return out.to(dtype)
