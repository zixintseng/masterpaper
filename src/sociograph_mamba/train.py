from __future__ import annotations

import argparse

from .config import load_config
from .engine import Trainer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SocioGraph-Mamba.")
    parser.add_argument("--config", required=True, help="Path to config file.")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_config(args.config)
    trainer = Trainer(config, resume_path=args.resume)
    summary = trainer.fit()
    print(summary)


if __name__ == "__main__":
    main()
