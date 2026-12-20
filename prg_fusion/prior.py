"""Clean training priors and detector construction."""

import json
from pathlib import Path

import torch

from benchmarks import metrics as runtime
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.modules.block import LIFAdd

ROOT = Path("runs")
LEVELS = (3, 4, 5)


def protocol(dataset):
    return (
        f"configs/datasets/{dataset}.yaml",
        f"checkpoint/{dataset}.pt",
        "obb" if dataset == "DroneVehicle" else "detect",
    )


def save_json(path, value):
    partial = path.with_suffix(".partial")
    partial.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    partial.replace(path)


def native_model(dataset):
    return YOLO(protocol(dataset)[1]).model.float().requires_grad_(False).eval()


def lif_layers(model):
    mods = [m for m in model.model if isinstance(m, LIFAdd)]
    if sorted(m.layer for m in mods) != list(LEVELS):
        raise RuntimeError("Expected one native LIF input pair at each of P3, P4 and P5")
    return mods


def clean_dataset(dataset, split):
    data_path, _, task = protocol(dataset)
    data = check_det_dataset(data_path)
    args = get_cfg(overrides=dict(imgsz=640, rect=False, task=task, cache=False))
    # Validation preprocessing disables augmentation on the selected split.
    return runtime.build_yolo_dataset(args, data[split], 8, data, mode="val", stride=32)


def attach_inputs(model, fn):
    return [
        m.register_forward_pre_hook(lambda mod, inp: fn(mod.layer, inp[0]))
        for m in lif_layers(model)
    ]


@torch.no_grad()
def collect(dataset, indices=None, output_path=None):
    model = native_model(dataset).cuda()
    data = clean_dataset(dataset, "train")
    selection = data
    if indices is not None:
        selection = torch.utils.data.Subset(data, indices)
        selection.collate_fn = data.collate_fn
    loader = runtime.build_dataloader(selection, 8, 4, shuffle=False)
    totals = {}
    seen = 0

    def update(layer, inputs):
        for name, x in zip(("ir", "rgb"), inputs[:2]):
            x = x.float()
            n, _, h, w = x.shape
            count = n * h * w
            var, mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)
            var, mean = var.double().cpu(), mean.double().cpu()
            spatial = x.std((2, 3)).sum(0).double().cpu()
            first, second, spread, pixels = totals.get((layer, name), (0, 0, 0, 0))
            totals[layer, name] = (
                first + mean * count,
                second + (var + mean.square()) * count,
                spread + spatial,
                pixels + count,
            )

    hooks = attach_inputs(model, update)
    try:
        for batch in loader:
            img = batch["img"].cuda().float().div_(255)
            model(img)
            seen += len(img)
            if seen == len(selection) or seen % 512 == 0:
                print(f"{dataset} clean train prior {seen}/{len(selection)}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    if seen != len(selection):
        raise RuntimeError(f"Partial prior: {seen}/{len(selection)}")
    levels = {layer: {} for layer in LEVELS}
    for (layer, modality), (first, second, spread, pixels) in totals.items():
        mean = first / pixels
        std = (second / pixels - mean.square()).clamp_min(0).sqrt().clamp_min(1e-4)
        values = (mean, std, spread / seen)
        if not all(torch.isfinite(x).all() for x in values):
            raise RuntimeError(f"Nonfinite clean prior for P{layer} {modality}")
        for stat, value in zip(("mu", "std", "std_sp"), values):
            levels[layer][f"{stat}_{modality}"] = value.float().view(1, -1, 1, 1)
    path = output_path or ROOT / f"{dataset}_prior.pt"
    torch.save(
        dict(
            dataset=dataset,
            split="train",
            imgsz=640,
            images=seen,
            levels=levels,
            spatial_correction=1,
            checkpoint=protocol(dataset)[1],
        ),
        path.with_suffix(".partial"),
    )
    path.with_suffix(".partial").replace(path)


def load_prior(dataset):
    result = torch.load(ROOT / f"{dataset}_prior.pt", map_location="cpu", weights_only=True)
    if (result["dataset"], result["split"], result["imgsz"], result["checkpoint"]) != (
        dataset,
        "train",
        640,
        protocol(dataset)[1],
    ):
        raise ValueError("Clean prior provenance does not match the run")
    if "spatial_correction" not in result:
        # The first collection pass used population spatial variance on square inputs.
        for layer, stats in result["levels"].items():
            pixels = (result["imgsz"] // (2**layer)) ** 2
            for modality in ("ir", "rgb"):
                stats[f"std_sp_{modality}"].mul_((pixels / (pixels - 1)) ** 0.5)
        result["spatial_correction"] = 1
    return result
