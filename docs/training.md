# Training PRG-Fusion

Start with [prepared views](datasets.md) and a native detector in `checkpoint/`. Collect statistics from the clean training split only. The collector stores channel means, global standard deviations and mean within-image spatial standard deviations for P3, P4 and P5.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m tools.collect_prior DroneVehicle
python -m tools.train DroneVehicle
```

To reuse archived statistics instead, place the matching `release/priors/DroneVehicle_prior.pt` at `runs/DroneVehicle_prior.pt` and skip collection. The native detector and split must match. Replace DroneVehicle with FLIR or LLVIP for the other datasets. The collector and trainer reject existing destinations.

| Dataset | Epochs | Seed | Task | Last checkpoint |
|---|---:|---:|---|---|
| DroneVehicle | 6 | 0 | OBB, DFL coefficient 0 | `runs/DroneVehicle_prg_s0/weights/last.pt` |
| FLIR | 20 | 0 | HBB | `runs/FLIR_prg_s0/weights/last.pt` |
| LLVIP | 12 | 0 | HBB | `runs/LLVIP_prg_s0/weights/last.pt` |

The [experiment presets](../configs/experiments) select the schedule. The [trainer](../prg_fusion/engine.py) uses 640-scale inputs, batches of eight with an effective batch of 64, AdamW at 0.0003, cosine decay, gradient clipping at 1.0 and frozen batch normalization. Each pair has a 50% probability of remaining clean, 25% of losing one stream and 25% of a mild photometric or noise perturbation. The paper evaluates the final epoch.

Read `args.yaml`, `interface_config.json` and `results.csv` in the output directory for actual settings and epoch metrics. The public runner executes the configured schedule directly. The original DroneVehicle run also included a validation check after the first epoch that allowed training to continue. That check did not update weights.

## Controls

Use `--seed 1` or `--seed 2` for additional runs. For example, `python -m tools.train FLIR --variant gate` trains the deviation gate without the adapter.

| Variant | Interface |
|---|---|
| prg | Deviation gate plus recalibration |
| gate | Deviation gate only |
| raw, raw_adapter | Raw feature gate without or with recalibration |
| feat_ood | Hybrid feature and deviation gate |
| adapter, fixed | Bottleneck on native fusion or on an equal mixture |
| film | Feature-wise affine modulation |
| dlocal_only, dglobal_only | Local or global deviations |
| p3, p4, p5 | Adapt one level and keep the remaining native fusions |

The controls share the public training schedule. Historical controls that used a separate alignment loss or another optimization schedule require their own implementation.
