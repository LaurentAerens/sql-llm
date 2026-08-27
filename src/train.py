import os
import sys
import argparse
from pathlib import Path

# Ensure root src is in sys.path
src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from v1.train_v1 import train_v1
from v2.train_v2 import train_v2


def main():
    parser = argparse.ArgumentParser(description="Unified SQL SLM Training CLI")
    parser.add_argument("--version", type=int, default=2, choices=[1, 2], help="Architecture generation (1: Pure Causal, 2: Schema-Conditioned)")
    parser.add_argument("--data_path", type=str, default=None, help="Custom training corpus file")
    parser.add_argument("--exp_name", type=str, default=None, help="Experiment name (default: SQL-vX.0)")
    parser.add_argument("--model_preset", type=str, default="small", choices=["tiny", "small", "medium", "deep", "wide"])
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=64)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--no_cuda", action="store_true")

    args = parser.parse_args()

    if args.exp_name is None:
        args.exp_name = f"SQL-v{args.version}.0"

    if args.data_path is None:
        args.data_path = "data/sql_corpus.txt" if args.version == 1 else "data/sql_schema_corpus.txt"

    print(f"==================================================")
    print(f"       🧠 SQL SLM Unified Training Pipeline")
    print(f"       Architecture Version: {args.version}")
    print(f"       Experiment Name:      {args.exp_name}")
    print(f"       Model Preset:         {args.model_preset}")
    print(f"       Corpus Data:          {args.data_path}")
    print(f"==================================================")

    if args.version == 1:
        train_v1(args)
    else:
        train_v2(args)


if __name__ == "__main__":
    main()

