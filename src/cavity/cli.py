"""20-point geometry regression: independent GPR and MLP response models."""
import argparse

from .data import template
from .prediction import predict
from .training import train

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("template", help="Write CSV header; no fabricated training data")
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="+", choices=["gpr", "mlp"], default=["gpr", "mlp"])
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=2000)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        {"train": train, "predict": predict, "template": template}[args.command](args)
    except ValueError as exc:
        parser.error(str(exc))
