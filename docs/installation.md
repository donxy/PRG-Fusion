# Installation and checkpoint verification

Run commands from the repository root on Linux. The paper environment used Python 3.8.20, PyTorch 2.4.1, torchvision 0.19.1 and CUDA 11.8. The detector is the local M²D-LIF fork under `ultralytics/`. Keep it first on the Python import path.

```bash
conda env create -f environment.yml
conda activate prg-fusion
python -m tools.results
```

For an existing Python 3.8 environment, install the matching PyTorch build before the other dependencies.

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install 'setuptools<81' -r requirements.txt
```

The single-pair tool accepts `--device cpu`. Training, prior collection and dataset benchmarks use CUDA. Select one GPU with `CUDA_VISIBLE_DEVICES` before launching them. The original experiments used an RTX 2080 Ti.

## Checkpoints

Extract each weight bundle from the repository root to preserve the paths under `release/`.

Use [the upstream detector weights](https://github.com/Zhao-Tian-yi/M2D-LIF#weights) for training and compact interfaces. Rename the file for the matching dataset as shown in the [model zoo](../README.md#model-zoo). The compact loader compares the detector SHA-256 with the digest recorded at export. If the digest differs, check the source and dataset of the detector.

Only load full checkpoints from a trusted source. Full and native checkpoints include Python objects. Compact files use the tensor-only loader. Check the files you have, then compare both forms if both are installed.

```bash
sha256sum --check --ignore-missing results/SHA256SUMS
python -m tools.verify_weights DroneVehicle
```

The first command skips absent files. The second requires the full, native and compact DroneVehicle files and checks every state entry on CPU. It does not score detections.

To export the interface from a new PRG-Fusion run, keep the exact native checkpoint used to train it in `checkpoint/`.

```bash
python -m tools.export_interface DroneVehicle \
  --full runs/DroneVehicle_prg_s0/weights/last.pt --output runs/dv_interface.pt
```

## Prepare a full inference checkpoint

The optional full export removes optimizer state, training history and original machine paths. It checks the saved model state against the source. Use a new output file for each export.

```bash
python -m tools.export_full DroneVehicle \
  --source runs/DroneVehicle_prg_s0/weights/last.pt --output runs/dv_full.pt
```
