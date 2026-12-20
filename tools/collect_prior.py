"""Estimate clean training statistics at all three native fusion sites."""

from .common import parser, setup


def main():
    args = parser(__doc__).parse_args()
    setup()
    from prg_fusion.prior import ROOT, collect

    ROOT.mkdir(exist_ok=True)
    dest = ROOT / (args.dataset + "_prior.pt")
    if dest.exists():
        raise FileExistsError(dest)
    collect(args.dataset)


if __name__ == "__main__":
    main()
