import torch

from benchmarks import metrics as hooks
from benchmarks.sensor_faults import set_oracle
from ultralytics import YOLO
from ultralytics.models.yolo.obb import OBBTrainer
from ultralytics.nn.modules.grfusion import keep_bn_eval
from ultralytics.utils import ops

from .fusion import PRGFusion
from .prior import ROOT, lif_layers, load_prior, native_model, protocol, save_json

CONFS = (("025", 0.25), ("0001", 0.001))
_NMS_ROTATED = ops.nms_rotated


def bounded_rotated_nms(boxes, scores, threshold=0.45):
    """Compute the same column maxima as OBB Fast NMS without the dense NxN tensor."""
    if len(boxes) <= 1024:
        return _NMS_ROTATED(boxes, scores, threshold)
    order = scores.argsort(descending=True)
    boxes = boxes[order]
    indices = torch.arange(len(boxes), device=boxes.device)
    kept = []
    for start in range(0, len(boxes), 256):
        stop = min(start + 256, len(boxes))
        overlap = ops.batch_probiou(boxes[:stop], boxes[start:stop])
        overlap.masked_fill_(indices[:stop, None] >= indices[None, start:stop], 0)
        kept.append(overlap.amax(dim=0) < threshold)
    return order[torch.cat(kept)]


class DetectionFP32:
    def __init__(self, base, obb):
        self.base = base
        self.obb = obb
        self.last_loss = float("nan")

    def __call__(self, preds, batch):
        with torch.cuda.amp.autocast(enabled=False):
            if self.obb:
                feats, angle = preds
                inputs = ([feat.float() for feat in feats], angle.float())
            else:
                inputs = [feat.float() for feat in preds]
            loss, items = self.base(inputs, batch)
        self.last_loss = float(loss.detach())
        return loss, items


def degrade_training_batch(img):
    """Sample clean, two blackouts, or mild noise/photometric jitter only."""
    out = img.clone()
    for sample in out:
        r = float(torch.rand(()))
        if r < 0.5:
            continue
        if r < 0.75:
            modality = sample[3:6] if r < 0.625 else sample[:3]
            modality.zero_()
            continue
        mod = sample[3:6] if float(torch.rand(())) < 0.5 else sample[:3]
        contrast = 0.7 + 0.6 * float(torch.rand(()))
        brightness = (60 * float(torch.rand(())) - 30) / 255
        noise = (5 + 20 * float(torch.rand(()))) / 255
        delta = (mod - 0.5) * (contrast - 1) + brightness + torch.randn_like(mod) * noise
        headroom = torch.where(delta >= 0, 1 - mod, mod)
        # Smoothly bound perturbations by available headroom, without a saturation clip.
        mod.add_(delta * (headroom / (delta.abs() + headroom + 1e-8)))
    return out


class InterfaceTrainer(hooks.GRFTrainer):
    def setup_model(self):
        # The native checkpoint has already supplied the frozen model weights.
        # The fork would otherwise restore its original optimizer even without resume.
        self.model = self.get_model()
        return None

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self._prepared.to(self.device)
        model.nc = self.data["nc"]
        model.names = self.data["names"]
        model.args = self.args
        self._mods = [m for m in model.modules() if isinstance(m, PRGFusion)]
        self._crit = model.criterion = DetectionFP32(
            model.init_criterion(), self.args.task == "obb"
        )
        return model

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        batch["img"] = degrade_training_batch(batch["img"])
        return batch

    def get_validator(self):
        if self.args.task == "obb":
            return OBBTrainer.get_validator(self)
        return super().get_validator()


def build_student(dataset, gate_type):
    model = native_model(dataset)
    type(model).train = keep_bn_eval
    priors = load_prior(dataset)["levels"]
    for old in lif_layers(model):
        fusion = PRGFusion(priors[old.layer], old.layer, gate_type)
        for attr in ("f", "i", "type"):
            setattr(fusion, attr, getattr(old, attr))
        fusion.np = sum(p.numel() for p in fusion.parameters())
        model.model[old.i] = fusion
    return model


def train(
    job,
    confs=CONFS,
    trainer_cls=InterfaceTrainer,
    extra_overrides=None,
    clean_only=False,
    evaluate_after=True,
    output_root=ROOT,
    student_builder=build_student,
    config_overrides=None,
):
    name, dataset, epochs, gate_type = job
    output_root.mkdir(parents=True, exist_ok=True)
    if (output_root / name).exists():
        raise FileExistsError(output_root / name)
    data, checkpoint, task = protocol(dataset)
    if task == "obb":
        ops.nms_rotated = bounded_rotated_nms
    seed = (extra_overrides or {}).get("seed", 0)
    torch.manual_seed(seed)
    model = student_builder(dataset, gate_type)
    overrides = dict(
        model=checkpoint,
        data=data,
        task=task,
        epochs=epochs,
        imgsz=640,
        batch=8,
        device="",
        optimizer="AdamW",
        lr0=3e-4,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=0.0,
        warmup_bias_lr=3e-4,
        amp=True,
        workers=4,
        project=str(output_root),
        name=name,
        exist_ok=True,
        plots=False,
        cache=False,
        close_mosaic=0,
        mosaic=0.0,
        mixup=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        save_period=-1,
        seed=0,
        val=False,
    )
    overrides.update(extra_overrides or {})
    trainer = trainer_cls(overrides, model, amp_scale=128.0, square_eval=dataset == "LLVIP")
    config = dict(
        gate_type=gate_type,
        prior=str(ROOT / f"{dataset}_prior.pt"),
        amp_scale=128.0,
        epochs=epochs,
        clip_grad_norm=1.0,
        seed=seed,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        corruption={
            "clean": 0.5,
            "rgb_blackout": 0.125,
            "ir_blackout": 0.125,
            "noise_plus_photometric": 0.25,
        },
    )
    config.update(config_overrides or {})
    save_json(output_root / name / "interface_config.json", config)
    trainer.add_callback("on_train_epoch_start", trainer.on_train_epoch_start)
    trainer.add_callback("on_train_batch_end", trainer.on_train_batch_end)
    trainer.add_callback("on_train_epoch_end", trainer.on_train_epoch_end)
    trainer.train()
    if evaluate_after:
        evaluate(
            name,
            dataset,
            "full",
            output_root / name / "weights/last.pt",
            confs=confs,
            clean_only=clean_only,
            output_root=output_root,
        )


def evaluate(
    name,
    dataset,
    mode,
    checkpoint,
    oracle=None,
    confs=CONFS,
    clean_only=False,
    output_root=ROOT,
    model=None,
):
    hooks.ROOT = str(output_root)
    set_oracle(oracle)
    try:
        model = (YOLO(str(checkpoint)).model if model is None else model).eval()
        for suffix, conf in confs:
            print(f"EVAL SET {name} conf={conf} checkpoint={checkpoint}", flush=True)
            hooks.eval_model(
                model,
                protocol(dataset)[0],
                640,
                name,
                mode,
                batch=8,
                workers=4,
                rect=dataset != "LLVIP",
                oracle=oracle,
                conf=conf,
                clean_only=clean_only,
                output_name=f"eval_conf{suffix}.json",
            )
    finally:
        set_oracle(None)
