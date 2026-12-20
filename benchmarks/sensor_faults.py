"""Six evaluation conditions, applied to IR-first BGR pairs before channel reversal."""

import numpy as np
import torch

from ultralytics.nn.modules.block import LIFAdd

_ORIG_LIFADD_FORWARD = LIFAdd.forward


def _make_oracle_forward(w_rgb):
    def _fwd(self, x):
        x_ir, x_rgb, weight = x[0], x[1], x[2]
        w = torch.full_like(weight, float(w_rgb))
        if self.layer == 4:
            w = self.pool_layer4(w)
        elif self.layer == 5:
            w = self.pool_layer5(w)
        return w * x_rgb + (1.0 - w) * x_ir

    return _fwd


def set_oracle(w_rgb):
    """Restore native LIF for None or set a constant visible weight."""
    LIFAdd.forward = _ORIG_LIFADD_FORWARD if w_rgb is None else _make_oracle_forward(w_rgb)


SCENARIOS = ("clean", "rgb_blackout", "ir_blackout", "bright_rgb", "bad_ir", "low_contrast_ir")


def _degrade(im, name, rng):
    if name == "clean":
        return im
    out = im.copy()
    if name == "bright_rgb":
        rgb = out[..., 3:6].astype(np.float32) * 2.4 + 12.0
        rgb += rng.normal(0.0, 14.0, rgb.shape)
        out[..., 3:6] = np.clip(rgb, 0, 255).astype(np.uint8)
    elif name == "bad_ir":
        ir = out[..., 0:3].astype(np.float32)
        h, w = ir.shape[:2]
        col = np.sin(np.arange(w) * 2 * np.pi / 6.0) * 35.0
        row = np.sin(np.arange(h) * 2 * np.pi / 9.0) * 25.0
        ir += col[None, :, None] + row[:, None, None]
        ir = ir * 1.6 + 70.0
        out[..., 0:3] = np.clip(ir, 0, 255).astype(np.uint8)
    elif name == "low_contrast_ir":
        ir = out[..., 0:3].astype(np.float32)
        ir = 128.0 + (ir - 128.0) * 0.18  # Reduce contrast to 18%
        ir += 60.0  # Thermal offset
        ir += rng.normal(0.0, 6.0, ir.shape)
        out[..., 0:3] = np.clip(ir, 0, 255).astype(np.uint8)
    elif name == "rgb_blackout":
        out[..., 3:6] = 0
    elif name == "ir_blackout":
        out[..., 0:3] = 0
    else:
        raise ValueError(name)
    return out
