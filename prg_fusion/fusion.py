"""P3–P5 fusion at the native M²D-LIF interface. Input order is IR, RGB, legacy weight."""

import torch
from torch import nn

from ultralytics.nn.modules.grfusion import GRFusion

from .gating import make_gate, ood_features


class PRGFusion(GRFusion):
    def __init__(self, priors, layer, gate_type="ood_only"):
        super().__init__(priors["mu_rgb"].shape[1], mode="full", layer=layer)
        if gate_type != "feat_ood":
            del self.gate
        self.gate_type = gate_type
        in_channels = {"dlocal_only": 2, "dglobal_only": 4}.get(gate_type, 6)
        self.ood_head = make_gate(in_channels)
        nn.init.zeros_(self.ood_head[-1].weight)
        nn.init.zeros_(self.ood_head[-1].bias)
        for name in ("mu_rgb", "std_rgb", "std_sp_rgb", "mu_ir", "std_ir", "std_sp_ir"):
            self.register_buffer(name, priors[name].detach().float().clone())

    def _apply(self, fn, recurse=True):
        # The inherited conversion checks the visual gate, which can be absent here.
        probe = fn(self.mu_rgb.new_empty(0))
        if probe.dtype != torch.float32:
            return nn.Module._apply(
                self, lambda t: t.to(device=probe.device, dtype=torch.float32), recurse=recurse
            )
        return nn.Module._apply(self, fn, recurse=recurse)

    def forward(self, x):
        ir, rgb = x[:2]
        dtype = rgb.dtype
        with torch.cuda.amp.autocast(enabled=False):
            rgb, ir = rgb.float(), ir.float()
            d_rgb = ood_features(rgb, self.mu_rgb, self.std_rgb, self.std_sp_rgb, self.gate_type)
            d_ir = ood_features(ir, self.mu_ir, self.std_ir, self.std_sp_ir, self.gate_type)
            logits = self.ood_head(torch.cat((d_rgb, d_ir), dim=1))
            if self.gate_type == "feat_ood":
                logits = logits + self.gate(torch.cat((rgb, ir), dim=1))
            w_rgb, w_ir = torch.softmax(logits, dim=1).split(1, dim=1)
            mixed = w_rgb * rgb + w_ir * ir
            u = (w_rgb - w_ir).abs()
            out = mixed + u.detach() * self.rec(mixed)
        with torch.no_grad():
            self.last = (float(w_rgb.mean()), float(w_ir.mean()), float(u.mean()))
        return out.to(dtype)
