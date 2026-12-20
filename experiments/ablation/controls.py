"""Ablations using the same frozen detector, optimizer and clean priors."""

import torch
from torch import nn

from prg_fusion import engine as v
from ultralytics.nn.modules.grfusion import GRFusion
from ultralytics.nn.modules.grfusion_lit import LiteratureFusion
from ultralytics.nn.modules.grfusion_v3 import FrozenPriorGRFusion
from ultralytics.utils.loss import v8OBBLoss


class ZeroResidual(nn.Module):
    def forward(self, mixed):
        return 0.0


class GateOnly(FrozenPriorGRFusion):
    def __init__(self, prior, level, mode):
        super().__init__(prior, level, mode)
        self.rec = ZeroResidual()


class EqualMix(torch.nn.Module):
    def forward(self, x):
        return 0.5 * x[0] + 0.5 * x[1]


def build(ds, kind):
    native = v.native_model(ds)
    type(native).train = v.keep_bn_eval
    prior = (
        v.load_prior(ds)["levels"]
        if kind not in ("raw", "raw_adapter", "film", "adapter", "fixed")
        else None
    )
    for old in v.lif_layers(native):
        if kind.startswith("p") and old.layer != int(kind[1:]):
            continue
        if kind in ("raw", "raw_adapter"):
            m = GRFusion(
                {3: 192, 4: 384, 5: 576}[old.layer],
                mode="gate" if kind == "raw" else "full",
                layer=old.layer,
            )
        elif prior is None:
            m = LiteratureFusion(old, "adapter" if kind == "fixed" else kind)
            if kind == "fixed":
                m.native = EqualMix()
        else:
            cls = GateOnly if kind == "gate" else v.PRGFusion
            m = cls(
                prior[old.layer],
                old.layer,
                kind if kind in ("feat_ood", "dlocal_only", "dglobal_only") else "ood_only",
            )
        for key in ("i", "f", "type"):
            setattr(m, key, getattr(old, key))
        m.np = sum(p.numel() for p in m.parameters())
        native.model[old.i] = m
    return native


class Trainer(v.InterfaceTrainer):
    def get_model(self, *a, **kw):
        model = super().get_model(*a, **kw)
        self._mods = [m for m in model.model if isinstance(m, GRFusion)]
        if self.args.task == "obb":
            assert type(self._crit.base) is v8OBBLoss and self.args.dfl == 0
        return model
