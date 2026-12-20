# Evaluation

Use the [paper splits](datasets.md) and [checkpoint paths](installation.md). All dataset commands below use one visible CUDA device. Each evaluation writes to a new directory. Use `--output` to select a different one.

```bash
python -m tools.evaluate DroneVehicle --baseline native
python -m tools.evaluate DroneVehicle --interface
python -m tools.evaluate FLIR --weights runs/FLIR_prg_s0/weights/last.pt
python -m tools.evaluate LLVIP
```

The default is a full checkpoint. Additional `--baseline` values are `equal`, `rgb` and `ir` with fixed visible weights of 0.5, 1 and 0. The [six conditions](../benchmarks/sensor_faults.py) are clean, visible blackout, infrared blackout, visible glare, infrared stripes with saturation and low infrared contrast. The latter two faults were held out during training.

The evaluator uses FP32, batch 8, four workers, image size 640, rectangular batches for DroneVehicle and FLIR, and square batches for LLVIP. The output files are `eval_conf025.json` and `eval_conf0001.json`. Compare AP with the archived CSV at the same confidence.

```bash
python -m tools.results --dataset DroneVehicle --method PRG-Fusion \
  --compare runs/eval/DroneVehicle/interface --confidence 0.25
```

## Common corruptions

```bash
python -m tools.corruptions FLIR --case ir:gaussian_noise --output runs/one_case
python -m tools.corruptions FLIR
```

The full command applies [14 operators](../benchmarks/corruptions.py) independently to RGB and IR before resizing. The default severity is 2 on FLIR and DroneVehicle and 5 on LLVIP. Each of the 28 files contains both confidence settings. The seed is the validation index. For each modality, average the 14 AP50 values for mPC50 and the 14 AP50–95 values for mPC50–95.

## Single-pair inference

The [example](../README.md#quick-start) writes a visualization and a JSON list with a label, confidence and four corners in original-image pixels for each detection. The demo letterboxes a single pair to 640 × 640. Use the dataset evaluator for paper metrics.
