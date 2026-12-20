# Guide to the reported results

| Paper question | Code and evidence |
|---|---|
| What changes under sensor failure? | Compare Native and PRG-Fusion in the three [CSV files](../results). [Evaluation](evaluation.md) covers both confidence thresholds. |
| How are clean statistics estimated? | [Prior collector](../prg_fusion/prior.py) and [dataset splits](datasets.md) |
| How do deviations control fusion? | [Descriptors](../prg_fusion/gating.py), [feature mixing](../prg_fusion/fusion.py) and [bottleneck](../prg_fusion/recalibration.py) |
| Which components matter? | [Control modules](../experiments/ablation/controls.py) and [training variants](training.md#controls) |
| Does the interface transfer? | [External integration modules](../experiments/cross_backbone/interfaces.py) and the requirements below |
| How is robustness to common corruptions measured? | [Evaluation protocol](evaluation.md#common-corruptions) |

The CSV files contain the original native and PRG-Fusion evaluation records, with AP values in [0, 1]. Multiply by 100 for percentages. The mean uses all six conditions before rounding. The six condition keys are `clean`, `rgb_blackout`, `ir_blackout`, `bright_rgb`, `bad_ir` and `low_contrast_ir`. The reference interface uses seed 0 and the last epoch. These files contain the main runs only.

## Cross-backbone integration

These interfaces wrap external native detectors. Load the original FLIR model first in its own environment. Call the wrapper before moving the assembled detector to its final device. For instance, with an ICAFusion model in `model`:

```python
from experiments.cross_backbone.interfaces import load_transfer

model = load_transfer(model, "ICAFusion", "release/transfer/icafusion.pt")
model = model.cuda().eval()
```

| Detector | Wrapped sites | FLIR interface file |
|---|---|---|
| ICAFusion | TransformerFusionBlock 20–22 | `icafusion.pt` |
| RSDet | selection fusion at P2–P6 | `rsdet.pt` |
| C2DFF-Net | CGSA 32–34 | `c2dff.pt` |

The integration code expects the original layer names, paired input order and feature widths. Preserve each detector’s input normalization, label mapping, loss and native decoder. Load C2DFF-Net in isolation from the bundled Ultralytics fork. External source trees, their full training pipelines and their native weights are outside this repository.

## Scope of verification

The reference CSVs were extracted from saved evaluations. Reconstructing the three M²D-LIF models from the native detectors and compact files reproduced all full checkpoint state entries exactly on CPU. This check covers stored parameters and buffers. End-to-end training, inference and numerical reproduction with the reorganized entry points remain unverified.
