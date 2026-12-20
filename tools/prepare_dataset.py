"""Build paired views without modifying the source images or annotations."""

import argparse
import glob
import os
from multiprocessing import Pool

# FLIR: map four source classes to three detector classes and ignore dog
FLIR_REMAP = {0: 1, 1: 0, 2: 2, 3: None}


def _create_dir(d):
    os.makedirs(d, exist_ok=False)


def link_files(src, dst, ext=None):
    """Keep split directories real and link their individual files."""
    if not os.path.isdir(src):
        raise FileNotFoundError(src)
    _create_dir(dst)
    n = 0
    for p in sorted(glob.glob(os.path.join(src, "*"))):
        if ext and not p.lower().endswith(ext):
            continue
        if not os.path.isfile(p):
            continue
        os.symlink(p, os.path.join(dst, os.path.basename(p)))
        n += 1
    return n


def copy_labels(src, dst, remap=None):
    if not os.path.isdir(src):
        raise FileNotFoundError(src)
    _create_dir(dst)
    n = 0
    for p in sorted(glob.glob(os.path.join(src, "*.txt"))):
        out = []
        with open(p) as f:
            for ln in f:
                f = ln.split()
                if not f:
                    continue
                c = int(float(f[0]))
                if remap is not None:
                    c = remap.get(c)
                    if c is None:
                        continue
                out.append(" ".join([str(c)] + f[1:]))
        with open(os.path.join(dst, os.path.basename(p)), "w") as f:
            f.write("\n".join(out) + ("\n" if out else ""))
        n += 1
    return n


def report(view):
    for s in ("train", "val"):
        d_img = os.path.join(view, "images", s)
        if not os.path.isdir(d_img):
            continue

        def stem(p):
            return os.path.splitext(os.path.basename(p))[0]

        rgb = {stem(p) for p in glob.glob(d_img + "/*")}
        ir = {stem(p) for p in glob.glob(os.path.join(view, "images_ir", s) + "/*")}
        lb = {stem(p) for p in glob.glob(os.path.join(view, "labels", s) + "/*.txt")}
        print(
            "  %-6s RGB=%d IR=%d LABEL=%d | pairs=%d | unlabeled=%d | unmatched labels=%d"
            % (
                s,
                len(rgb),
                len(ir),
                len(lb),
                len(rgb & ir),
                len((rgb & ir) - lb),
                len(lb - (rgb & ir)),
            )
        )


def crop_one(args):
    src, dst, box = args
    import cv2

    out = os.path.join(dst, os.path.basename(src))
    if os.path.exists(out):
        return 0
    im = cv2.imread(src)
    if im is None:
        return -1
    h, w = im.shape[:2]
    if not cv2.imwrite(out, im[box : h - box, box : w - box]):
        raise OSError(out)
    return 1


def main():
    ap = argparse.ArgumentParser(description="Prepare paired dataset views")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("crop", help="Crop image borders")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--box", type=int, default=100)
    p.add_argument("--workers", type=int, default=12)

    p = sub.add_parser("flir", help="FLIR view")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument(
        "--no-remap", action="store_true", help="Input labels already use car/person/bicycle"
    )

    p = sub.add_parser("llvip", help="LLVIP view")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)

    p = sub.add_parser("dv", help="DroneVehicle view (cropped images and official YOLO labels)")
    p.add_argument("--src", required=True)
    p.add_argument("--labels", required=True, help="official label root")
    p.add_argument("--dst", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument(
        "--subset",
        default="train_val",
        choices=["train_val", "test"],
        help="train_val uses train + val, test uses val",
    )

    a = ap.parse_args()
    a.src = os.path.abspath(a.src)
    if not os.path.isdir(a.src):
        ap.error("Missing source directory")
    if os.path.lexists(a.dst):
        ap.error("Choose an unused destination directory")
    if a.cmd == "dv" and not os.path.isdir(a.labels):
        ap.error("Missing label directory")

    if a.cmd == "crop":
        os.makedirs(a.dst, exist_ok=True)
        files = sorted(glob.glob(os.path.join(a.src, "*")))
        with Pool(a.workers) as pool:
            res = pool.map(crop_one, [(f, a.dst, a.box) for f in files], chunksize=32)
        if -1 in res:
            raise ValueError("Unreadable source image")
        print("Cropped %d | existing %d | failed %d" % (res.count(1), res.count(0), res.count(-1)))
        return

    if a.cmd == "flir":
        for s in ("train", "val"):
            link_files(f"{a.src}/images/visible/{s}", f"{a.dst}/images/{s}")
            link_files(f"{a.src}/images/infrared/{s}", f"{a.dst}/images_ir/{s}")
            copy_labels(
                f"{a.src}/labels/visible/{s}",
                f"{a.dst}/labels/{s}",
                None if a.no_remap else FLIR_REMAP,
            )
        print("FLIR view:", a.dst)
        report(a.dst)
        return

    if a.cmd == "llvip":
        for view_s, src_s in (("train", "train"), ("val", "test")):
            link_files(f"{a.src}/images/visible/{src_s}", f"{a.dst}/images/{view_s}")
            link_files(f"{a.src}/images/infrared/{src_s}", f"{a.dst}/images_ir/{view_s}")
            copy_labels(f"{a.src}/labels/visible/{src_s}", f"{a.dst}/labels/{view_s}")
        print("LLVIP view:", a.dst)
        report(a.dst)
        return

    if a.cmd == "dv":
        if a.subset == "test":
            a.splits = ["val"]
        lb_root = os.path.join(
            a.labels,
            "DroneVehicle_train_val_labels"
            if a.subset == "train_val"
            else "DroneVehicle_test_labels",
            "labels",
        )
        for s in a.splits:
            link_files(f"{a.src}/{s}/{s}img_crop", f"{a.dst}/images/{s}", ext=".jpg")
            link_files(f"{a.src}/{s}/{s}imgr_crop", f"{a.dst}/images_ir/{s}", ext=".jpg")
            copy_labels(
                os.path.join(lb_root, s if a.subset == "train_val" else "val"),
                f"{a.dst}/labels/{s}",
            )
        print("DroneVehicle view:", a.dst)
        report(a.dst)
        return


if __name__ == "__main__":
    main()
