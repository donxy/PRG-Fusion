"""Check paired filenames and split membership without decoding images."""

import hashlib
import json
import os
from pathlib import Path

from .common import parser


def inventory(view, split):
    visible = view / "images" / split
    infrared = view / "images_ir" / split
    labels = view / "labels" / split
    for folder in (visible, infrared, labels):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    names = sorted(
        p.name
        for p in visible.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    )
    if not names:
        raise ValueError(f"No visible images in {visible}")
    for name in names:
        for f in (visible / name, infrared / name, labels / (Path(name).stem + ".txt")):
            if not f.is_file():
                raise FileNotFoundError(f)
    return {
        "pairs": len(names),
        "filenames_sha256": hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest(),
    }


def main():
    cli = parser(__doc__)
    args = cli.parse_args()
    reference = json.loads(Path("configs/splits.json").read_text())[args.dataset]
    view = (
        Path(os.environ.get("PRG_DATASETS", "datasets")).expanduser().resolve()
        / reference["directory"]
    )
    for split in ("train", "val"):
        actual = inventory(view, split)
        if actual != reference[split]:
            raise ValueError(f"{view}/{split} expected {reference[split]}, found {actual}")
        print(args.dataset, split, actual["pairs"], "paired names and label files matched")


if __name__ == "__main__":
    main()
