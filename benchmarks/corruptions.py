#!/usr/bin/env python3
"""Evaluate WiSE-OD corruptions on one member of registered RGB/IR val pairs."""

import json
import os

import cv2
import numpy as np
import torch
from imagecorruptions import corrupt

from prg_fusion import engine
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.base import BaseDataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.obb import OBBValidator

from . import metrics as hooks
from .sensor_faults import set_oracle

OPS = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)
MODALITIES = ("rgb", "ir")
THRESHOLDS = (0.25, 0.001)
ROOT = engine.ROOT / "wiseod_c"


def make_loader(op, modality, severity):
    channels = {"rgb": (slice(3, 6),), "ir": (slice(0, 3),), "both": (slice(3, 6), slice(0, 3))}[
        modality
    ]

    def load(self, i, rect_mode=True):
        rgb, ir = cv2.imread(self.im_files[i]), cv2.imread(self.la_files[i])
        if rgb is None or ir is None or rgb.shape != ir.shape:
            raise ValueError(f"Invalid paired image: {self.im_files[i]}")
        # Apply the corruption in native image coordinates before resizing or padding.
        pair = cv2.merge((ir, rgb))
        np.random.seed(i)  # independent of worker scheduling, identical inputs across models
        for channel in channels:
            selected = cv2.cvtColor(pair[..., channel], cv2.COLOR_BGR2RGB)
            pair[..., channel] = cv2.cvtColor(
                corrupt(selected, corruption_name=op, severity=severity), cv2.COLOR_RGB2BGR
            )
        h, w = pair.shape[:2]
        if rect_mode:
            ratio = self.imgsz / max(h, w)
            if ratio != 1:
                from math import ceil

                shape = (min(ceil(w * ratio), self.imgsz), min(ceil(h * ratio), self.imgsz))
                pair = cv2.resize(pair, shape, interpolation=cv2.INTER_LINEAR)
        elif (h, w) != (self.imgsz, self.imgsz):
            pair = cv2.resize(pair, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        return pair, (h, w), pair.shape[:2]

    return load


def validator(data, model, args, threshold, directory):
    validator_type = OBBValidator if args.task == "obb" else DetectionValidator
    val = validator_type(args={**vars(args), "conf": threshold}, save_dir=directory)
    val.device, val.data, val.training = torch.device("cuda:0"), data, False
    val.init_metrics(model)
    return val


def publish_case(path, artifact):
    """Allow independent evaluator processes to publish complete cases safely."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        os.link(tmp, path)
    except FileExistsError:
        existing = json.loads(path.read_text())
        if (
            existing["protocol"] != artifact["protocol"]
            or existing["results"] != artifact["results"]
        ):
            raise RuntimeError(f"Overlapping evaluations disagree: {path}")
    finally:
        tmp.unlink()


@torch.inference_mode()
def run(
    dataset,
    stage,
    smoke,
    cases=None,
    workers=4,
    *,
    severity=None,
    modalities=MODALITIES,
    operators=OPS,
    output_dir=None,
    specs=None,
    loader_factory=make_loader,
):
    if severity is None:
        severity = 5 if dataset == "LLVIP" else 2
    rect = dataset != "LLVIP"
    cfg, _, task = engine.protocol(dataset)
    if task == "obb":
        engine.ops.nms_rotated = engine.bounded_rotated_nms
    directory = output_dir or ROOT / dataset / stage
    directory.mkdir(parents=True, exist_ok=True)
    args = get_cfg(
        overrides=dict(
            data=cfg,
            imgsz=640,
            rect=rect,
            batch=8,
            workers=workers,
            task=task,
            cache=False,
            half=False,
            plots=False,
            save=False,
            verbose=False,
        )
    )
    data = check_det_dataset(cfg)
    ds = hooks.build_yolo_dataset(args, data["val"], 8, data, mode="val", rect=rect, stride=32)
    if not specs:
        raise ValueError("Provide explicit model specifications")
    models = {}
    for _, path, _ in specs:
        if path not in models:
            models[path] = YOLO(str(path)).model.cuda().float().eval().fuse(verbose=False)
    manifest = dict(
        dataset=dataset,
        split="val",
        imgsz=640,
        rect=rect,
        severity=severity,
        seed="val index",
        library="imagecorruptions==1.1.2",
        operators=list(operators),
        modalities=list(modalities),
        thresholds=list(THRESHOLDS),
    )
    for modality in modalities[:1] if smoke else modalities:
        for op in operators[:1] if smoke else operators:
            if cases and f"{modality}:{op}" not in cases:
                continue
            path = directory / f"{modality}_{op}.json"
            if not smoke and path.is_file():
                saved = json.loads(path.read_text())
                if saved["protocol"] != manifest or set(saved["results"]) != {x[0] for x in specs}:
                    raise RuntimeError(f"Existing result protocol mismatch: {path}")
                continue
            metrics = {
                name: [
                    validator(data, models[weight], args, conf, directory) for conf in THRESHOLDS
                ]
                for name, weight, _ in specs
            }
            BaseDataset.load_image = loader_factory(op, modality, severity)
            loader = None
            try:
                loader = hooks.build_dataloader(ds, 8, workers, shuffle=False)
                for idx, batch in enumerate(loader):
                    metrics[specs[0][0]][0].preprocess(batch)
                    for name, weight, oracle in specs:
                        set_oracle(oracle)
                        pred = models[weight](batch["img"])
                        raw = pred[0] if isinstance(pred, (tuple, list)) else pred
                        if idx == 0 and (
                            raw.dtype != torch.float32 or not torch.isfinite(raw).all()
                        ):
                            raise RuntimeError(f"Invalid FP32 decoding: {name} {modality} {op}")
                        for val in metrics[name]:
                            val.update_metrics(val.postprocess(raw.clone()), batch)
                    if smoke or idx == 0 or (idx + 1) % 64 == 0:
                        print(dataset, modality, op, f"{idx + 1}/{len(loader)}", flush=True)
                    if smoke:
                        break
                results = {}
                for name, weight, oracle in specs:
                    stats = {}
                    for conf, val in zip(THRESHOLDS, metrics[name]):
                        if not smoke and val.seen != len(ds):
                            raise RuntimeError(
                                f"Incomplete validation: {name} {val.seen}/{len(ds)}"
                            )
                        values = val.get_stats()
                        stats[str(conf)] = {
                            key: float(values[f"metrics/{key}(B)"]) for key in ("mAP50", "mAP50-95")
                        }
                    results[name] = dict(checkpoint=str(weight), oracle=oracle, scores=stats)
                if not smoke:
                    publish_case(
                        path,
                        dict(
                            protocol=manifest,
                            operator=op,
                            modality=modality,
                            images=len(ds),
                            results=results,
                        ),
                    )
                print("COMPLETED", dataset, modality, op, results, flush=True)
            finally:
                if loader is not None:
                    loader.iterator._shutdown_workers()
                BaseDataset.load_image = hooks._ORIG_LOAD
                set_oracle(None)
