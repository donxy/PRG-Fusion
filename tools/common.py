"""Paths are relative to the repository root."""

import argparse
import os
from pathlib import Path


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("dataset", choices=("DroneVehicle", "FLIR", "LLVIP"))
    return cli


def setup():
    import torch

    from ultralytics.data import utils

    utils.DATASETS_DIR = Path(os.environ.get("PRG_DATASETS", "datasets")).expanduser().resolve()
    torch.set_num_threads(2)


def checkpoint_args(cli):
    cli.add_argument(
        "--weights",
        type=Path,
        help="Trusted checkpoint path (default: release/<type>/<dataset>.pt)",
    )
    cli.add_argument(
        "--interface",
        action="store_true",
        help="Combine compact tensors with checkpoint/<dataset>.pt",
    )
