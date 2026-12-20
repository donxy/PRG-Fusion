"""Evaluate the 14 corruptions on one modality at a time with a full checkpoint."""

from pathlib import Path

from .common import parser, setup


def main():
    cli = parser(__doc__)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--severity", type=int, choices=range(1, 6))
    cli.add_argument("--case", action="append", help="Example: ir:gaussian_noise")
    args = cli.parse_args()
    setup()
    from benchmarks.corruptions import MODALITIES, OPS, run

    ds = args.dataset
    weights = args.weights or Path("release/full", ds + ".pt")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if args.case and set(args.case) - {f"{m}:{o}" for m in MODALITIES for o in OPS}:
        cli.error("Unknown case")
    output = args.output or Path("runs/corruptions") / ds
    if output.exists():
        cli.error("Use a fresh --output directory")
    run(
        ds,
        "prg",
        False,
        cases=args.case,
        severity=args.severity,
        output_dir=output,
        specs=(("prg", weights, None),),
    )


if __name__ == "__main__":
    main()
