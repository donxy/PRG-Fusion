# Paired datasets

Obtain the images from the dataset providers and the matching [M²D-LIF labels](https://github.com/Zhao-Tian-yi/M2D-LIF#datasets). Files are read with OpenCV. The two modalities must be registered, have equal dimensions and share the exact filename, including the extension.

| Key | Training pairs | Evaluation pairs | Evaluation split | Labels |
|---|---:|---:|---|---|
| DroneVehicle | 17,990 | 1,469 | validation | oriented polygons |
| FLIR | 4,129 | 1,013 | aligned test | horizontal boxes |
| LLVIP | 12,025 | 3,463 | test | horizontal boxes |

The prepared tree has a directory per dataset with `images/{train,val}`, `images_ir/{train,val}` and `labels/{train,val}`. The ground-based test sets map to local `val`. [Dataset YAMLs](../configs/datasets) resolve against `./datasets` or the absolute directory in `PRG_DATASETS`. The loader finds infrared files by replacing `images` with `images_ir`. Keep that string out of the parent path. Use real split directories with file-level links. Keep source images mounted.

## FLIR-aligned and LLVIP

Set `RAW` to the directory containing the source trees. Both need `images/visible`, `images/infrared` and `labels/visible` with split subdirectories. FLIR uses train/val and LLVIP uses train/test. Use empty destination paths that do not exist yet.

```bash
python -m tools.prepare_dataset flir --src "$RAW/FLIR" --dst datasets/FLIR
python -m tools.prepare_dataset llvip --src "$RAW/LLVIP" --dst datasets/LLVIP
```

The default FLIR conversion maps person/car/bicycle/dog to car/person/bicycle and drops dog. Pass `--no-remap` if the three-class labels already use the detector order. LLVIP uses one person class.

## DroneVehicle

The paper uses 640 × 512 cropped views and official labels normalized to that crop. For the original 840 × 712 images, use the following commands with a writable working copy. Skip the crop loop if those directories already exist. The label root contains `DroneVehicle_train_val_labels/labels/{train,val}`.

```bash
for split in train val; do
  for camera in img imgr; do
    dir="$RAW/DroneVehicle/$split/$split$camera"
    python -m tools.prepare_dataset crop --src "$dir" --dst "${dir}_crop" --box 100
  done
done
python -m tools.prepare_dataset dv --src "$RAW/DroneVehicle" \
  --labels "$RAW/official_labels" --dst datasets/DroneVehicle_train_val
```

Check pair counts before collecting priors. The separate DroneVehicle test split is outside the reported main protocol.

## Check the prepared views

```bash
python -m tools.check_dataset DroneVehicle
python -m tools.check_dataset FLIR
python -m tools.check_dataset LLVIP
```

The checker requires a visible file, same-name infrared file and corresponding label file for each pair. It compares the number and sorted filenames with [the paper split fingerprints](../configs/splits.json). Extra infrared files are ignored. Different naming conventions change the fingerprint even if the image content matches. The check reads file metadata only.
