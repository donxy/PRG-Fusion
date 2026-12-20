"""Train a frozen-detector interface and evaluate its last epoch."""

import json
from pathlib import Path

from .common import parser, setup


def main():
    cli = parser(__doc__)
    cli.add_argument(
        "--variant",
        choices=[
            "prg",
            "raw",
            "raw_adapter",
            "gate",
            "adapter",
            "fixed",
            "film",
            "p3",
            "p4",
            "p5",
            "feat_ood",
            "dlocal_only",
            "dglobal_only",
        ],
        default="prg",
    )
    cli.add_argument("--seed", type=int)
    args = cli.parse_args()
    setup()
    from experiments.ablation import controls
    from prg_fusion import engine

    ds = args.dataset
    config = json.loads(Path(f"configs/experiments/{ds}.json").read_text())
    if config["dataset"] != ds:
        raise ValueError("Dataset mismatch")
    seed = args.seed if args.seed is not None else config["seed"]
    extra = dict(seed=seed)
    if "dfl" in config:
        extra["dfl"] = config["dfl"]
    name = f"{ds}_{args.variant}_s{seed}"
    kwargs = {}
    if args.variant != "prg":
        kwargs.update(trainer_cls=controls.Trainer, student_builder=controls.build)
    kind = config["gate_type"] if args.variant == "prg" else args.variant
    engine.train(job=(name, ds, config["epochs"], kind), extra_overrides=extra, **kwargs)


if __name__ == "__main__":
    main()
