"""
Architecture Version 1 Training Entrypoint & Wrapper for SQL SLM.
Dispatches to the unified SQLTrainer configured for v1 (Pure Causal Canonical SLM).
"""

import sys
import argparse
from pathlib import Path

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from trainer import SQLTrainer
from dataset import SQLDataset

# Backward compatibility alias
SQLDataset_v1 = SQLDataset


def train_v1(args):
    args.version = 1
    if not getattr(args, "data_path", None):
        args.data_path = "data/sql_corpus.txt"
    trainer = SQLTrainer(args)
    return trainer.train()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from train import parse_args
    args = parse_args()
    args.version = 1
    train_v1(args)


if __name__ == "__main__":
    main()
