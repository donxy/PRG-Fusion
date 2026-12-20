"""Run the six paper conditions at both confidence thresholds."""

from pathlib import Path

from .common import checkpoint_args, parser, setup


def main():
    cli = parser(__doc__)
    checkpoint_args(cli)
    cli.add_argument("--baseline", choices=["native", "equal", "rgb", "ir"])
    cli.add_argument("--output", type=Path)
    cli.add_argument("--clean-only", action="store_true")
    args = cli.parse_args()
    if args.baseline and (args.weights or args.interface):
        cli.error("Baselines use checkpoint/<dataset>.pt")
    setup()
    from prg_fusion import engine as e
    from prg_fusion.checkpoints import load_model

    ds = args.dataset
    if ds == "DroneVehicle":
        e.ops.nms_rotated = e.bounded_rotated_nms
    output = args.output or Path("runs/eval") / ds / (
        args.baseline or ("interface" if args.interface else "full")
    )
    if output.exists():
        cli.error("Use a fresh --output directory")
    if args.baseline:
        model = e.native_model(ds)
        oracle = {"native": None, "equal": 0.5, "rgb": 1.0, "ir": 0.0}[args.baseline]
    else:
        model = load_model(ds, args.weights, args.interface)
        oracle = None
    e.evaluate(
        output.name,
        ds,
        "lif" if args.baseline else "full",
        args.weights,
        model=model,
        oracle=oracle,
        clean_only=args.clean_only,
        output_root=output.parent,
    )


if __name__ == "__main__":
    main()
