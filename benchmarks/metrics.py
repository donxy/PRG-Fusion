"""M²D-LIF frozen training and validation hooks."""

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import ultralytics.data.augment as _aug
from benchmarks.sensor_faults import SCENARIOS, _degrade
from ultralytics.data.base import BaseDataset
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.block import LIFAdd
from ultralytics.nn.modules.grfusion import FEATS, GRFusion
from ultralytics.utils import __version__
from ultralytics.utils import loss as _loss

ROOT = "runs"
SCENARIO = "clean"
EVAL_RNG = np.random.default_rng(0)
EVAL_PER_IMAGE = False
_ORIG_LOAD = BaseDataset.load_image


class _NoAlb:
    """Keep the six paired channels together."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, labels):
        return labels


_aug.Albumentations = _NoAlb
_aug.PairedAlbumentations = _NoAlb

# Move the loss projection to the same device as the predictions.
_orig_bd = _loss.v8DetectionLoss.bbox_decode


def _bd(self, anchor_points, pred_dist):
    self.proj = self.proj.to(pred_dist.device)
    return _orig_bd(self, anchor_points, pred_dist)


_loss.v8DetectionLoss.bbox_decode = _bd


# ---------------- Evaluation conditions ----------------
def _patched_load(self, i, rect_mode=True):
    im, hw0, hw1 = _ORIG_LOAD(self, i, rect_mode)
    if SCENARIO != "clean" and not getattr(self, "augment", False):
        rng = np.random.default_rng(i) if EVAL_PER_IMAGE else EVAL_RNG
        im = _degrade(im, SCENARIO, rng)
    return im, hw0, hw1


class GRFTrainer(DetectionTrainer):
    def __init__(self, overrides, prepared, amp_scale=128.0, square_eval=False, **kw):
        self._prepared = prepared
        self.amp_scale = amp_scale
        self.square_eval = square_eval
        self.batch_count = 0
        self.update_count = 0
        self.grad_min = math.inf
        self.grad_max = 0.0
        self.optimizer_grad_norm = None
        # BaseTrainer re-enables requires_grad for layers outside its freeze list.
        frozen_layers = [
            i for i, layer in enumerate(prepared.model) if not isinstance(layer, GRFusion)
        ]
        super().__init__(overrides={**overrides, "freeze": frozen_layers}, **kw)

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        self.ema.ema.criterion = None
        for key in self.label_loss_items(prefix="val"):
            self.metrics.pop(key, None)
        self.scaler = torch.cuda.amp.GradScaler(
            init_scale=self.amp_scale, growth_interval=10000, enabled=self.amp
        )
        print(f"AMP enabled={self.amp} initial_scale={self.scaler.get_scale():g}", flush=True)

    def build_optimizer(
        self, model, teacher_model, distill_loss, name, lr, momentum, decay, iterations
    ):
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        fusion = [p for m in model.modules() if isinstance(m, GRFusion) for p in m.parameters()]
        if not fusion or {id(p) for p in self.trainable} != {id(p) for p in fusion}:
            raise RuntimeError("The optimizer must contain exactly the GRFusion parameters")
        # Keep the fork's policy of excluding bias and normalization from weight decay.
        no_decay = {
            id(p)
            for m in model.modules()
            for name, p in m.named_parameters(recurse=False)
            if name == "bias" or isinstance(m, nn.GroupNorm)
        }
        groups = [
            {"params": [p for p in self.trainable if id(p) in no_decay], "weight_decay": 0.0},
            {"params": [p for p in self.trainable if id(p) not in no_decay], "weight_decay": decay},
        ]
        count = sum(p.numel() for p in self.trainable)
        print(f"AdamW GRFusion parameters={count:,} ({count / 1e6:.3f}M), lr={lr:g}", flush=True)
        return torch.optim.AdamW(groups, lr=lr, betas=(momentum, 0.999))

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        self.optimizer_grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.trainable, max_norm=1.0, error_if_nonfinite=True)
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        self.ema.update(self.model)
        self.update_count += 1

    def on_train_epoch_start(self, *a, **k):
        # Check clean validation AP every two epochs.
        self.args.val = (self.epoch + 1) % 2 == 0
        if (
            getattr(self.model, "criterion", None) is None
            and getattr(self, "_crit", None) is not None
        ):
            self.model.criterion = self._crit

    def on_train_batch_end(self, *a, **k):
        FEATS.clear()
        norm = self.optimizer_grad_norm
        self.optimizer_grad_norm = None
        if norm is None:
            norms = [p.grad.detach().norm() for p in self.trainable if p.grad is not None]
            norm = float(torch.stack(norms).norm()) / self.scaler.get_scale() if norms else 0.0
        loss = self._crit.last_loss
        gates = [m.last[0] for m in self._mods]
        if not all(math.isfinite(x) for x in [loss, norm, *gates]) or norm <= 0:
            raise RuntimeError(
                f"Invalid numerics at step={self.batch_count}: "
                f"loss={loss} grad_norm={norm} w_rgb={gates}"
            )
        self.grad_min = min(self.grad_min, norm)
        self.grad_max = max(self.grad_max, norm)
        if self.batch_count < 2:
            lr = self.optimizer.param_groups[0]["lr"]
            print(
                f"step={self.batch_count} loss={loss:.6f} grad_norm={norm:.6g} "
                f"lr={lr:.2e} w_rgb={gates}",
                flush=True,
            )
        self.batch_count += 1

    def final_eval(self):
        return

    def on_train_epoch_end(self, *a, **k):
        # Exclude the training criterion from the checkpoint.
        self.model.criterion = None
        print(
            f"NUMERICS epoch={self.epoch + 1} batches={self.batch_count} "
            f"updates={self.update_count} grad_norm_min={self.grad_min:.6g} "
            f"grad_norm_max={self.grad_max:.6g} invalid=0",
            flush=True,
        )

    def validate(self):
        # Standalone validation uses FP32 and the trained model. AutoBackend fuses its input in place.
        validator = self.get_validator()
        validator.args.half = False
        validator.args.conf = 0.25
        metrics = validator(model=deepcopy(self.model).eval())
        fitness = metrics.pop("fitness")
        if not self.best_fitness or self.best_fitness < fitness:
            self.best_fitness = fitness
        self.validated_epoch = self.epoch
        return metrics, fitness

    def save_model(self):
        import pandas as pd

        # Save the same raw model evaluated by validate(), without the training criterion.
        checkpoint = {
            "epoch": self.epoch,
            "best_fitness": self.best_fitness,
            "model": deepcopy(self.model).cpu(),
            "ema": None,
            "updates": None,
            "optimizer": self.optimizer.state_dict(),
            "train_args": vars(self.args),
            "train_metrics": {**self.metrics, "fitness": self.fitness},
            "train_results": pd.read_csv(self.csv, skipinitialspace=True).to_dict(orient="list"),
            "version": __version__,
        }
        torch.save(checkpoint, self.last)
        if (
            getattr(self, "validated_epoch", None) == self.epoch
            and self.best_fitness == self.fitness
        ):
            torch.save(checkpoint, self.best)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val":
            batch_size = min(batch_size, self.batch_size)
            if self.square_eval:
                dataset = build_yolo_dataset(
                    self.args,
                    dataset_path,
                    batch_size,
                    self.data,
                    mode="val",
                    rect=False,
                    stride=self.stride,
                )
                return build_dataloader(
                    dataset, batch_size, self.args.workers, shuffle=False, rank=rank
                )
        return super().get_dataloader(dataset_path, batch_size, rank, mode)


def eval_model(
    model,
    data,
    imgsz,
    name,
    mode,
    batch=8,
    workers=0,
    clean_only=False,
    rect=True,
    oracle=None,
    conf=0.25,
    output_name="eval.json",
):
    global SCENARIO, EVAL_RNG, EVAL_PER_IMAGE
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.models.yolo.obb import OBBValidator
    from ultralytics.nn.modules.head import OBB

    layers = [m for m in model.model if isinstance(m, GRFusion)]
    lif = mode == "lif"
    if lif and not any(isinstance(m, LIFAdd) for m in model.model):
        raise RuntimeError("Baseline requires a native LIF checkpoint")
    if not lif and not layers:
        raise RuntimeError("No PRG-Fusion modules found. Check the supplied weights.")
    mods = [(m.layer if m.layer >= 0 else level, m) for level, m in enumerate(layers, start=3)]
    rec = {lid: [] for lid, _ in mods}
    collecting = False

    def start_batch(validator):
        nonlocal collecting
        collecting = True

    def record_gate(mod, inputs, output):
        if collecting:
            rec[levels[id(mod)]].append(mod.last)

    levels = {id(m): lid for lid, m in mods}
    hooks = [m.register_forward_hook(record_gate) for _, m in mods]

    rows = []
    save_dir = Path(ROOT, name)
    save_dir.mkdir(parents=True, exist_ok=True)
    vargs = dict(
        data=data,
        imgsz=imgsz,
        batch=batch,
        device="",
        workers=workers,
        rect=rect,
        plots=False,
        save=False,
        verbose=False,
        half=False,
        conf=conf,
    )
    validator_type = OBBValidator if isinstance(model.model[-1], OBB) else DetectionValidator
    if validator_type is OBBValidator:
        vargs["task"] = "obb"
    BaseDataset.load_image = _patched_load
    EVAL_PER_IMAGE = workers > 0 or not rect
    try:
        for sc in SCENARIOS[:1] if clean_only else SCENARIOS:
            SCENARIO = sc
            EVAL_RNG = np.random.default_rng(0)
            collecting = False  # AutoBackend warms up with an uninitialized torch.empty().
            for values in rec.values():
                values.clear()
            validator = validator_type(args=vargs, save_dir=save_dir)
            validator.add_callback("on_val_batch_start", start_batch)
            r = validator(model=model)
            per = {}
            for lid, values in rec.items():
                arr = np.array(values)
                if len(arr) != len(validator.dataloader) or not np.isfinite(arr).all():
                    raise RuntimeError(f"Invalid gate statistics in {sc} at P{lid}")
                per[f"P{lid}"] = {
                    key: round(float(value), 4)
                    for key, value in zip(("w_rgb", "w_ir", "u"), arr.mean(axis=0))
                }
            m50 = float(r["metrics/mAP50(B)"])
            m5095 = float(r["metrics/mAP50-95(B)"])
            rows.append({"scenario": sc, "mAP50": m50, "mAP50-95": m5095, "gate": per})
            w_rgb = {key: stats["w_rgb"] for key, stats in per.items()}
            print(f"EVAL {sc:18s} mAP50-95={m5095:.4f} | {w_rgb}", flush=True)
    finally:
        SCENARIO = "clean"
        EVAL_PER_IMAGE = False
        BaseDataset.load_image = _ORIG_LOAD
        for hook in hooks:
            hook.remove()

    out = {
        "name": name,
        "mode": mode,
        "data": data,
        "imgsz": imgsz,
        "rect": rect,
        "batch": batch,
        "workers": workers,
        "conf": conf,
        "oracle_w_rgb": oracle,
        "rows": rows,
    }
    partial = save_dir / (output_name + ".partial")
    with partial.open("w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=False)
    partial.replace(save_dir / output_name)
    return rows
