# Ultralytics YOLO, AGPL-3.0
"""Base module retained for the raw-feature control and original checkpoints."""

import torch
import torch.nn as nn

from prg_fusion.recalibration import make_adapter

# Keep temporary features outside the modules copied by EMA.
FEATS = {}


class GRFusion(nn.Module):
    def __init__(self, c, mode="full", r=4, layer=-1):
        """Use 'gate' for weighting alone or 'full' to include the adapter."""
        super().__init__()
        self.mode = mode
        self.layer = layer
        hid = max(c // r, 8)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * c, hid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, 3, 1, 1, groups=hid, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hid, 2, 1, bias=True),
        )
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.zeros_(self.gate[-1].bias)

        if mode == "full":
            self.rec = make_adapter(c, hid)
        self.last = (0.5, 0.5, 0.0)

    def _apply(self, fn):
        # Preserve the original FP32 values when a parent model calls half().
        probe = fn(self.gate[0].weight.new_empty(0))
        if probe.dtype != torch.float32:
            return super()._apply(lambda t: t.to(device=probe.device, dtype=torch.float32))
        return super()._apply(fn)

    def forward(self, x):
        x_ir, x_rgb = x[0], x[1]
        orig_dtype = x_rgb.dtype
        with torch.cuda.amp.autocast(enabled=False):
            x_rgb, x_ir = x_rgb.float(), x_ir.float()
            w = torch.softmax(self.gate(torch.cat([x_rgb, x_ir], 1)), 1)
            w_rgb, w_ir = w[:, :1], w[:, 1:]
            f = w_rgb * x_rgb + w_ir * x_ir
            u = (w_rgb - w_ir).abs()
            if self.mode == "full":
                f = f + u.detach() * self.rec(f)
        with torch.no_grad():
            self.last = (float(w_rgb.mean()), float(w_ir.mean()), float(u.mean()))
        if self.training and torch.is_grad_enabled():
            FEATS[self.layer] = f
        return f.to(orig_dtype)


def keep_bn_eval(self, mode=True):
    """Keep frozen batch normalization statistics fixed during adaptation."""
    nn.Module.train(self, mode)
    for m in self.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
    return self
