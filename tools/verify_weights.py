"""Compare restored and full model state on CPU without evaluating any images."""

from .common import parser


def main():
    args = parser(__doc__).parse_args()
    import torch

    from prg_fusion.checkpoints import load_model

    full = load_model(args.dataset)
    compact = load_model(args.dataset, interface=True)
    a, b = full.state_dict(), compact.state_dict()
    if a.keys() != b.keys() or full.names != compact.names:
        raise ValueError("Model or class names differ")
    for k, x in a.items():
        if b[k].dtype != x.dtype or not torch.equal(b[k], x):
            raise ValueError(f"Mismatch in {k}")
    print(args.dataset, len(a), "state entries matched exactly")


if __name__ == "__main__":
    main()
