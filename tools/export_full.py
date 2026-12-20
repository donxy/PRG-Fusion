"""Prepare a trusted PRG training checkpoint for inference without optimizer state or run metadata."""

import argparse
from pathlib import Path

import torch

from prg_fusion.fusion import PRGFusion


def export(dataset, source, output):
    if output.exists():
        raise FileExistsError(output)
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    model = ckpt["model"].eval()
    if model.model[-1].nc != {"DroneVehicle": 5, "FLIR": 3, "LLVIP": 1}[dataset]:
        raise ValueError("Dataset and detector do not match")
    if sorted(m.layer for m in model.model if isinstance(m, PRGFusion)) != [3, 4, 5]:
        raise ValueError("Expected PRG at P3, P4 and P5")
    obb = dataset == "DroneVehicle"
    yaml_file = "model_yaml_obb/yolov8_LIF_obb.yaml" if obb else "model_yaml/yolov8-LIF.yaml"
    model.yaml["yaml_file"] = "configs/models/" + yaml_file
    model.pt_path = f"release/full/{dataset}.pt"
    args = dict(
        task="obb" if obb else "detect",
        data=f"configs/datasets/{dataset}.yaml",
        imgsz=640,
        ch=6,
        model=model.pt_path,
    )
    model.args = args
    package = dict(model=model, ema=None, train_args=args, version=ckpt.get("version"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(package, stream)
    loaded = torch.load(output, map_location="cpu", weights_only=False)["model"].state_dict()
    original = ckpt["model"].state_dict()
    if original.keys() != loaded.keys() or any(
        v.dtype != loaded[k].dtype or not torch.equal(v, loaded[k]) for k, v in original.items()
    ):
        raise ValueError(f"Exported state mismatch in {output}")
    print(dataset, len(loaded), "state entries preserved")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["DroneVehicle", "FLIR", "LLVIP"])
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    export(args.dataset, args.source, args.output)
