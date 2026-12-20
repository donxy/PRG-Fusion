"""Print saved six-condition AP and optionally compare evaluation JSON with the reference CSV."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--confidence", choices=["0.25", "0.001"], default="0.25")
    cli.add_argument("--compare", type=Path, help="Directory containing evaluation JSON")
    cli.add_argument("--dataset", choices=["FLIR", "DroneVehicle", "LLVIP"])
    cli.add_argument("--method", choices=["PRG-Fusion", "Native"])
    args = cli.parse_args()
    if args.compare and not (args.dataset and args.method):
        cli.error("Specify --dataset and --method with --compare")
    print(
        "Dataset        Model         Clean   RGB off    IR off    Glare  Stripes   Low IR    Mean"
    )
    for ds in [args.dataset] if args.dataset else ["DroneVehicle", "FLIR", "LLVIP"]:
        with open(f"results/{ds}.csv") as f:
            rows = list(csv.DictReader(f))
        for method in [args.method] if args.method else ["Native", "PRG-Fusion"]:
            ref = {
                r["condition"]: 100 * float(r["AP50_95"])
                for r in rows
                if r["method"] == method and r["confidence"] == args.confidence
            }
            if list(ref) != [
                "clean",
                "rgb_blackout",
                "ir_blackout",
                "bright_rgb",
                "bad_ir",
                "low_contrast_ir",
            ]:
                raise ValueError(f"Incomplete or reordered reference for {ds}")
            print(
                f"{ds:14} {method:10}",
                *(f"{v:8.2f}" for v in ref.values()),
                f"{mean(ref.values()):7.2f}",
            )
            if args.compare:
                file = args.compare / (
                    "eval_conf025.json" if args.confidence == "0.25" else "eval_conf0001.json"
                )
                record = json.loads(file.read_text())
                scores = {r["scenario"]: 100 * r["mAP50-95"] for r in record["rows"]}
                if scores.keys() != ref.keys() or record["conf"] != float(args.confidence):
                    raise ValueError("Expected all six conditions and matching confidence")
                print(
                    "Δ AP (pp)".ljust(25),
                    *(f"{scores[k] - v:+8.3f}" for k, v in ref.items()),
                    f"{mean(scores.values()) - mean(ref.values()):+7.3f}",
                )


if __name__ == "__main__":
    main()
