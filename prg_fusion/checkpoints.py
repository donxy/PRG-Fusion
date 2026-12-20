"""Restore an interface using the corresponding unmodified M²D-LIF detector."""

from hashlib import sha256
from pathlib import Path

import torch

from .fusion import PRGFusion
from .prior import lif_layers


def load_model(dataset, path=None, interface=False):
    path = (
        Path(path)
        if path
        else Path("release", "interface" if interface else "full", dataset + ".pt")
    )
    base = Path("checkpoint", dataset + ".pt") if interface else path
    if interface:
        package = torch.load(path, map_location="cpu", weights_only=True)
        if package["dataset"] != dataset or package["format_version"] != 1:
            raise ValueError("Interface dataset or format mismatch")
        if sha256(base.read_bytes()).hexdigest() != package["native_sha256"]:
            raise ValueError(f"Base checkpoint differs from the paper checkpoint: {base}")
    # Original detectors serialize Python modules. Only use trusted full and native files.
    checkpoint = torch.load(base, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval()
    if interface:
        for old in lif_layers(model):
            state = package["levels"][old.layer]
            mod = PRGFusion(state, old.layer)
            mod.load_state_dict(state, strict=True)
            for name in ("f", "i", "type"):
                setattr(mod, name, getattr(old, name))
            mod.np = sum(p.numel() for p in mod.parameters())
            model.model[old.i] = mod
    if model.model[-1].nc != {"DroneVehicle": 5, "FLIR": 3, "LLVIP": 1}[dataset]:
        raise ValueError("Detector classes do not match dataset")
    return model.eval()
