"""Train or score a KSFormer with a single configuration file."""

import argparse
import json
import os
from pathlib import Path

import torch
import yaml

from .config import Basis, Config, Data, Model, Training
from .engine import fit, score


def _parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", help="auto, cpu, cuda or a specific GPU such as cuda:0")
    return parser


def train():
    parser = _parser("Train a potential functional or direct total-energy model.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--train", type=Path, help="Training archive directory")
    parser.add_argument("--validation", type=Path, help="Validation archive directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--ddp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use distributed data parallel training under torchrun",
    )
    parser.add_argument(
        "--init-checkpoint", type=Path, help="Fine-tune a previous run directory or its best.pt"
    )
    parser.add_argument("--response-weight", type=float, help="Weight of the adjacent-step response loss")
    parser.add_argument("--first-n", type=int, help="Select the first N steps per trajectory in all splits")
    parser.add_argument("--last-n", type=int, help="Include the last N steps per trajectory in all splits")
    parser.add_argument(
        "--train-first-n", type=int, help="Use the first N steps per trajectory in training only"
    )
    parser.add_argument("--stride", type=int, help="Take every Nth training step and keep the last selection")
    parser.add_argument(
        "--validation-last-n", type=int, help="Override the window for validation and evaluation"
    )
    parser.add_argument("--all-electron", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lmax", type=int, help="Maximum angular degree passed to KSFormer")
    parser.add_argument("--gauge", choices=("geometric",), help="Gauge of the archived potential moments")
    parser.add_argument("--attention", choices=("local", "global", "multiscale"))
    parser.add_argument("--cutoff", type=float, help="Local radius or multiscale switch start in angstrom")
    parser.add_argument("--radial-range", type=float, help="Radial encoding range in angstrom")
    parser.add_argument("--distance-bias", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--occupation-conditioning", choices=("none", "repeated"))
    parser.add_argument("--scheduler", choices=("cosine", "cosine_full"))
    parser.add_argument("--monitor", help="Validation metric to minimize for checkpoint selection")
    for option in ("grad-clip-norm", "min-lr-ratio", "band-weight"):
        parser.add_argument("--" + option, type=float)
    for option in (
        "epochs",
        "validation-every",
        "batch-size",
        "accumulate",
        "seed",
        "width",
        "depth",
        "heads",
    ):
        parser.add_argument("--" + option, type=int)
    args = parser.parse_args()
    try:
        values = yaml.safe_load(args.config.read_text())
        if not isinstance(values, dict):
            raise ValueError("Expected a YAML mapping")
        for name, section in (("data", Data), ("basis", Basis), ("train", Training), ("model", Model)):
            if not isinstance(values.get(name, {}), dict):
                raise ValueError(f"Expected a YAML mapping for {name}")
            for key in section.model_fields:
                if (val := getattr(args, key, None)) is not None:
                    values.setdefault(name, {})[key] = val
        checkpoint = fit(Config.model_validate(values))
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"Selected checkpoint: {checkpoint}")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))


def evaluate():
    parser = _parser("Score the selected checkpoint against held-out SCF-Traces archives.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    try:
        device = args.device
        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        print(json.dumps(score(args.run, args.data, device), indent=2, allow_nan=False))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    train()
