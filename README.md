# PRG-Fusion
**Efficient Adaptation for Fault-Tolerant RGB–Thermal Object Detection in Aerial Remote Sensing**

Xiaoyu Dong · Bin Kong · Weiwei Yu · Wei Zhang · Xiao Xu

[Quick start](#quick-start) · [Results](#results) · [Model zoo](#model-zoo) · [Reproduction guide](docs/reproduction.md) · [Citation](CITATION.cff)

What happens when one sensor fails in flight? On DroneVehicle, infrared blackout lowers the frozen detector’s oriented-box AP to **20.65**. PRG-Fusion restores it to **44.60** by training **260,214 parameters** at the fusion sites. Clean AP changes from 70.79 to 70.12.

![Aerial vehicle detection under thermal blackout and comparisons across sensor conditions](assets/teaser.png)

## Method

Prior-Guided Recalibration and Gating for Multimodal Fusion (PRG-Fusion) estimates clean feature statistics once per modality and pyramid level. A [reliability gate](prg_fusion/gating.py) compares incoming features with those statistics. The [fusion module](prg_fusion/fusion.py) uses the resulting weights to mix the two streams and scales a learned [recalibration branch](prg_fusion/recalibration.py) by the absolute weight difference. The detector stays frozen.

![Frozen M²D-LIF detector with PRG interfaces at P3, P4 and P5](assets/arch.png)

<details>
<summary>How gate weighting and feature recalibration affect detections</summary>

![Reliability estimation and fixed-gate comparison](assets/mechanism.png)

</details>

## Results

AP (%) at confidence 0.25, averaged over overlap thresholds 0.50 through 0.95. Mean gives equal weight to all six conditions. DroneVehicle uses oriented boxes and ProbIoU. FLIR-aligned and LLVIP use horizontal boxes and IoU.

| Dataset | Fusion | Clean | RGB off | IR off | RGB glare | IR stripes | Low IR contrast | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [DroneVehicle](results/DroneVehicle.csv) | Native | 70.79 | 63.60 | 20.65 | 63.69 | 33.98 | 54.84 | 51.26 |
| | PRG-Fusion | 70.12 | 65.23 | **44.60** | 65.15 | 33.53 | 55.05 | **55.61** |
| [FLIR-aligned](results/FLIR.csv) | Native | 46.12 | 42.28 | 23.76 | 39.56 | 16.57 | 35.71 | 34.00 |
| | PRG-Fusion | 46.25 | 45.45 | **30.11** | 46.44 | 19.38 | 39.86 | **37.92** |
| [LLVIP](results/LLVIP.csv) | Native | 68.23 | 63.98 | 0.00 | 68.56 | 30.53 | 61.66 | 48.83 |
| | PRG-Fusion | 68.41 | 66.60 | **35.07** | 68.95 | 39.17 | 63.17 | **56.90** |

<details>
<summary>Qualitative comparisons under sensor degradation</summary>

![Paired visible and thermal inputs and detection outputs](assets/qualitative.png)

</details>

## Quick start

From the repository root, print the archived results with standard Python. No dataset or GPU is needed.

```bash
python -m tools.results
python -m tools.results --confidence 0.001
```

For detection, follow [installation](docs/installation.md) and [checkpoint setup](#model-zoo). Provide an aligned pair of the same size. The example uses the prepared DroneVehicle validation view.

```bash
python -m tools.inference DroneVehicle --interface \
  --rgb datasets/DroneVehicle_train_val/images/val/00751.jpg \
  --ir datasets/DroneVehicle_train_val/images_ir/val/00751.jpg
```

The command writes an annotated image and polygon coordinates to `runs/pair/`. Omit `--interface` to load the full checkpoint.

## Model zoo

The code is available now. We plan to release checkpoints and precomputed clean priors upon paper acceptance. The interface files include the trained gate, adapter and clean priors. Each requires its matching [native M²D-LIF detector](https://github.com/Zhao-Tian-yi/M2D-LIF#weights). A full checkpoint can run on its own.

| Dataset key | Native detector | Compact interface | Full model |
|---|---|---|---|
| DroneVehicle | `checkpoint/DroneVehicle.pt` | `release/interface/DroneVehicle.pt` | `release/full/DroneVehicle.pt` |
| FLIR | `checkpoint/FLIR.pt` | `release/interface/FLIR.pt` | `release/full/FLIR.pt` |
| LLVIP | `checkpoint/LLVIP.pt` | `release/interface/LLVIP.pt` | `release/full/LLVIP.pt` |

Each compact file is approximately 1.03 MiB. See [file checksums](results/SHA256SUMS) and [verification instructions](docs/installation.md).

## Reproduce the study

1. [Prepare the paired datasets](docs/datasets.md) and check the splits and label order.
2. [Collect clean priors and train](docs/training.md) the interface or a control.
3. [Evaluate](docs/evaluation.md) both confidence thresholds and the 14 corruptions.
4. [Map results to experiments](docs/reproduction.md), including cross-backbone integration.

## Citation and acknowledgements

See [CITATION.cff](CITATION.cff) for authorship and [NOTICE.md](NOTICE.md) for attribution. This work builds on [M²D-LIF](https://github.com/Zhao-Tian-yi/M2D-LIF) and its Ultralytics fork.
