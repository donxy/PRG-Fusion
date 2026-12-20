"""Export trained interface tensors and priors from a trusted local full checkpoint."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

from prg_fusion.fusion import PRGFusion


def export(dataset, full, native, output):
    checkpoint = torch.load(full, map_location="cpu", weights_only=False)
    model = checkpoint["model"]
    if model.model[-1].nc != {"DroneVehicle": 5, "FLIR": 3, "LLVIP": 1}[dataset]:
        raise ValueError("Detector classes do not match dataset")
    layers = {m.layer: m for m in model.model if isinstance(m, PRGFusion)}
    if sorted(layers) != [3, 4, 5] or any(m.gate_type != "ood_only" for m in layers.values()):
        raise ValueError("Expected the three deviation-only PRG interfaces")
    params = sum(p.numel() for m in layers.values() for p in m.parameters())
    if params != 260214:
        raise ValueError(f"Unexpected interface size {params}")
    state = {
        k: {n: x.detach().cpu().clone() for n, x in m.state_dict().items()}
        for k, m in layers.items()
    }
    base = torch.load(native, map_location="cpu", weights_only=False)
    frozen = (base.get("ema") or base["model"]).float().state_dict()
    trained = model.state_dict()
    if not frozen.keys() <= trained.keys() or any(
        not torch.equal(value, trained[key]) for key, value in frozen.items()
    ):
        raise ValueError("Frozen weights differ from the supplied native checkpoint")
    data = dict(
        format_version=1,
        dataset=dataset,
        levels=state,
        parameters=params,
        native_sha256=sha256(native.read_bytes()).hexdigest(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    saved = torch.load(output, map_location="cpu", weights_only=True)
    for level, tensors in state.items():
        for key, value in tensors.items():
            if not torch.equal(value, saved["levels"][level][key]):
                raise ValueError(f"Tensor mismatch at P{level}/{key}")
    print(dataset, params, output.stat().st_size, "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["DroneVehicle", "FLIR", "LLVIP"])
    cli.add_argument("--full", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    export(args.dataset, args.full, Path("checkpoint") / (args.dataset + ".pt"), args.output)
