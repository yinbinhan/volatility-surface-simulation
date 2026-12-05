"""Train a model.

    python scripts/train.py --config configs/gp32.yaml [--set train.max_steps=1000 ...] [--resume CKPT]

Multi-GPU: ``accelerate launch scripts/train.py ...``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adseq.config import RunConfig  # noqa: E402
from adseq.data import load_sequences  # noqa: E402
from adseq.trainer import Trainer  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None, help="YAML config (defaults if omitted)")
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--resume", type=str, default=None, help="checkpoint to resume from")
    args = p.parse_args(argv)

    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    cfg = cfg.override(args.overrides)
    if not cfg.train.data_path:
        p.error("train.data_path is required")
    data = load_sequences(cfg.train.data_path, cfg.train.num_samples)
    trainer = Trainer(cfg, data, data_path=cfg.train.data_path, cli_args=vars(args), resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
