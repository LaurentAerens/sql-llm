"""
Architecture Version 2 Training Entrypoint & Wrapper for SQL SLM.
Dispatches to the unified SQLTrainer configured for v2 (Schema-Conditioned SLM).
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
SQLDataset_v2 = SQLDataset


def train_v2(args):
    args.version = 2
    if not getattr(args, "data_path", None):
        args.data_path = "data/sql_schema_corpus.txt"
    trainer = SQLTrainer(args)
    return trainer.train()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from train import parse_args
    args = parse_args()
    args.version = 2
    train_v2(args)


if __name__ == "__main__":
    main()
