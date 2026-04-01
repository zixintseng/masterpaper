from __future__ import annotations

import argparse

from .config import load_config
from .engine import Trainer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate SocioGraph-Mamba.")
    parser.add_argument("--config", required=True, help="Path to config file.")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path.")
    parser.add_argument("--split", default=None, help="Optional split override.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_config(args.config)
    if args.split:
        config.setdefault("eval", {})
        config["eval"]["split"] = args.split
    trainer = Trainer(config)
    metrics = trainer.evaluate_checkpoint(args.ckpt, split_name=config.get("eval", {}).get("split", "test"))
    print(metrics)


if __name__ == "__main__":
    main()
