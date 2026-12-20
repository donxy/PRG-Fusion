"""FLIR transfer interfaces. Expect paired RGB and IR features in this order."""

import torch
from torch import nn

from prg_fusion.gating import ood_features


class Prior(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        for side in ("rgb", "ir"):
            for key in ("mu", "std", "std_sp"):
                default = torch.zeros if key == "mu" else torch.ones
                self.register_buffer(f"{key}_{side}", default(1, channels, 1, 1))
        self.gate = nn.Sequential(nn.Conv2d(6, 16, 1), nn.SiLU(), nn.Conv2d(16, 2, 1))
        hidden = out_channels // 4
        self.adapter = nn.Sequential(
            nn.Conv2d(out_channels, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, out_channels, 1),
        )
        for last in (self.gate[-1], self.adapter[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        self.stats = None
        self.observe = False
        self.record = False
        self.weight_sum = None
        self.weight_n = 0

    @torch.no_grad()
    def capture(self, pair):
        if self.stats is None:
            self.stats = {side: (0, 0, 0, 0, 0) for side in ("rgb", "ir")}
        for side, x in zip(self.stats, pair):
            var, mu = torch.var_mean(x.float(), (0, 2, 3), unbiased=False)
            mu, var = mu.double(), var.double()
            spread = x.float().std((2, 3), unbiased=False).sum(0).double()
            n = x.shape[0] * x.shape[2] * x.shape[3]
            a, b, c, d, e = self.stats[side]
            self.stats[side] = (
                a + mu * n,
                b + (var + mu.square()) * n,
                c + spread,
                d + n,
                e + len(x),
            )

    @torch.no_grad()
    def finish(self, distributed=False):
        for side, stats in self.stats.items():
            a, b, c, n, k = stats
            counts = a.new_tensor([n, k])
            if distributed:
                for value in (a, b, c, counts):
                    torch.distributed.all_reduce(value)
            n, k = counts.tolist()
            if k != 4129:
                raise RuntimeError(f"Prior saw {k} images")
            mu = a / n
            for key, val in [
                ("mu", mu),
                ("std", (b / n - mu.square()).clamp_min(0).sqrt().clamp_min(1e-4)),
                ("std_sp", c / k),
            ]:
                if not bool(val.isfinite().all()):
                    raise FloatingPointError(f"Nonfinite {key}_{side}")
                getattr(self, f"{key}_{side}").copy_(val.reshape(1, -1, 1, 1))
        self.stats = None
        self.observe = False

    def weights(self, pair):
        parts = [
            ood_features(
                x,
                getattr(self, f"mu_{side}"),
                getattr(self, f"std_{side}"),
                getattr(self, f"std_sp_{side}"),
            )
            for side, x in zip(("rgb", "ir"), pair)
        ]
        rgb, ir = self.gate(torch.cat(parts, 1)).softmax(1).split(1, 1)
        if self.record:
            total = rgb.detach().mean((1, 2, 3)).sum()
            self.weight_sum = total if self.weight_sum is None else self.weight_sum + total
            self.weight_n += len(rgb)
        return rgb, ir

    def residual(self, fused, weights):
        return fused + (weights[0] - weights[1]).abs().detach() * self.adapter(fused)


class Nonlinear(nn.Module):
    def __init__(self, native, channels, out_channels):
        super().__init__()
        self.i, self.f, self.type = native.i, native.f, native.type
        if hasattr(native, "np"):
            self.np = native.np
        self.native = native
        self.prg = Prior(channels, out_channels)

    def forward(self, pair):
        with torch.autocast("cuda", enabled=False):
            pair = [x.detach().float() for x in pair]
            if self.prg.observe:
                self.prg.capture(pair)
                return self.native(pair)
            weights = self.prg.weights(pair)
            fused = self.native([2 * w * x for w, x in zip(weights, pair)])
            return self.prg.residual(fused, weights)


def priors(model):
    return {name: m for name, m in model.named_modules() if isinstance(m, Prior)}


class SelectionWithPRG(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native
        self.levels = nn.ModuleDict({f"P{j}": Prior(259, 259) for j in range(2, 7)})
        self.captured = {}
        for name in ("selection_gate", "rgb_expert", "ir_expert"):
            getattr(native, name).register_forward_hook(self.capture(name))

    def capture(self, name):
        def hook(module, inputs, output):
            self.captured[name] = output

        return hook

    def forward(self, vis, ir, common, img_vis, img_ir):
        with torch.autocast("cuda", enabled=False):
            with torch.no_grad():
                native, mi_vis, mi_ir = self.native(vis, ir, common, img_vis, img_ir)
                weights = self.captured["selection_gate"].softmax(2)
                thresholded = torch.where(weights < 0.05, torch.zeros_like(weights), weights)
                rgb = torch.where(
                    thresholded[:, :, 1] == 0,
                    torch.ones_like(thresholded[:, :, 0]),
                    thresholded[:, :, 0],
                )
                ir = torch.where(
                    thresholded[:, :, 0] == 0,
                    torch.ones_like(thresholded[:, :, 1]),
                    thresholded[:, :, 1],
                )
                left = self.captured["rgb_expert"]
                right = self.captured["ir_expert"]
                self.captured.clear()
            result = []
            for index, (prg, a, b, c) in enumerate(zip(self.levels.values(), left, right, common)):
                pair = (
                    rgb[index, :, None, None, None] * a.detach(),
                    ir[index, :, None, None, None] * b.detach(),
                )
                if prg.observe:
                    prg.capture(pair)
                    result.append(native[index])
                    continue
                w = prg.weights(pair)
                fused = 0.7 * c.detach() + 0.3 * (2 * w[0] * pair[0] + 2 * w[1] * pair[1])
                result.append(prg.residual(fused, w))
            return tuple(result), mi_vis, mi_ir


def attach(model, architecture):
    """Attach to a native detector before moving it to the training device."""
    layouts = {
        "ICAFusion": (20, (256, 512, 1024), "TransformerFusionBlock"),
        "C2DFF-Net": (32, (64, 128, 256), "PolarizedSelfAttention_Channel"),
    }
    model.requires_grad_(False).eval()
    if architecture == "RSDet":
        model.selection_fusion = SelectionWithPRG(model.selection_fusion)
    else:
        start, widths, expected = layouts[architecture]
        for i, width in enumerate(widths, start):
            native = model.model[i]
            if type(native).__name__ != expected or len(native.f) != 2:
                raise ValueError(f"Unexpected {architecture} fusion site {i}")
            model.model[i] = Nonlinear(native, width, width)
    return priors(model)


def load_transfer(model, architecture, checkpoint):
    """Restore only PRG tensors on a matching, already loaded native detector."""
    modules = attach(model, architecture)
    states = torch.load(checkpoint, map_location="cpu", weights_only=True)["prg"]
    if states.keys() != modules.keys():
        raise ValueError(f"Expected {list(modules)}, got {list(states)}")
    for name, mod in modules.items():
        mod.load_state_dict(states[name], strict=True)
    return model.eval()
