"""Detect objects in a registered visible/thermal pair. Save annotated RGB and pixel coordinates."""

import json
from pathlib import Path

from .common import checkpoint_args, parser, setup


def main():
    cli = parser(__doc__)
    checkpoint_args(cli)
    cli.add_argument("--rgb", type=Path, required=True)
    cli.add_argument("--ir", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("runs/pair"))
    cli.add_argument("--conf", type=float, default=0.25)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh --output directory")
    setup()
    import cv2
    import numpy as np
    import torch

    from prg_fusion.checkpoints import load_model
    from prg_fusion.engine import bounded_rotated_nms
    from ultralytics.utils import ops

    rgb, ir = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in (args.rgb, args.ir)]
    if rgb is None or ir is None or ir.shape != rgb.shape:
        cli.error("Both files must be readable, registered and the same size")
    model = load_model(args.dataset, args.weights, args.interface).to(args.device)
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    x, y = (640 - nw) // 2, (640 - nh) // 2
    # Dataset.load_image merges IR and visible BGR. Format then reverses the channel axis.
    pair = np.full((640, 640, 6), 114, dtype=np.uint8)
    pair[y : y + nh, x : x + nw] = cv2.resize(np.concatenate((ir, rgb), axis=2), (nw, nh))
    tensor = (
        torch.from_numpy(pair[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(args.device).float()
        / 255
    )
    rotated = args.dataset == "DroneVehicle"
    if rotated:
        ops.nms_rotated = bounded_rotated_nms
    with torch.inference_mode():
        pred = ops.non_max_suppression(
            model(tensor), args.conf, 0.7, nc=len(model.names), rotated=rotated, multi_label=True
        )[0].cpu()
        ops.scale_boxes(
            (640, 640), pred[:, :4], rgb.shape, ratio_pad=((scale, scale), (x, y)), xywh=rotated
        )
        if rotated:
            points = ops.xywhr2xyxyxyxy(torch.cat((pred[:, :4], pred[:, -1:]), dim=1))
        else:
            points = pred[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
        rows = []
        for row, poly in zip(pred, points):
            label = model.names[int(row[5])]
            rows.append(dict(label=label, confidence=float(row[4]), polygon=poly.tolist()))
            pts = poly.round().int().numpy()
            cv2.polylines(rgb, [pts], True, (142, 180, 14), 2, cv2.LINE_AA)
            cv2.putText(
                rgb,
                label,
                tuple(pts[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (142, 180, 14),
                1,
                cv2.LINE_AA,
            )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "detections.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    if not cv2.imwrite(str(args.output / "detections.png"), rgb):
        raise OSError("Image write failed")
    print(args.output, len(rows), "detections")


if __name__ == "__main__":
    main()
