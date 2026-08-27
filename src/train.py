"""
Universal Training Entrypoint & Version Dispatcher for SQL SLM.
Dispatches to the unified SQLTrainer for architecture versions (v1 and v2).
"""

import sys
import argparse
from pathlib import Path
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure src root is in sys.path
src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from trainer import SQLTrainer
from config import MODEL_PRESETS


def parse_args():
    parser = argparse.ArgumentParser(description="Unified SQL SLM Training CLI")
    parser.add_argument("--version", type=int, default=2, choices=[1, 2], help="Architecture version (1: Pure Causal, 2: Schema-Conditioned)")
    parser.add_argument("--data_path", "--data_file", dest="data_path", type=str, default=None, help="Path to training corpus file")
    parser.add_argument("--exp_name", type=str, default=None, help="Experiment output name")
    preset_choices = list(MODEL_PRESETS.keys()) + ["(none)", "none"]
    parser.add_argument("--model_preset", type=str, default="small", choices=preset_choices, help="Model preset")
    parser.add_argument("--n_layer", type=int, default=None, help="Number of transformer layers")
    parser.add_argument("--n_head", type=int, default=None, help="Number of attention heads")
    parser.add_argument("--n_embd", type=int, default=None, help="Embedding dimension")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Total training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--warmup_epochs", type=int, default=2, help="Warmup epochs")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--depth_loss_weight", type=float, default=0.2, help="Weight for depth loss")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Precision mode")
    parser.add_argument("--early_stopping_patience", type=int, default=6, help="Early stopping patience")
    parser.add_argument("--finetune_from", type=str, default=None, help="Base checkpoint for fine-tuning")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint")
    parser.add_argument("--demo", action="store_true", help="Run in demo mode with truncated corpus")
    parser.add_argument("--no_cuda", action="store_true", help="Force CPU training")
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = SQLTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
