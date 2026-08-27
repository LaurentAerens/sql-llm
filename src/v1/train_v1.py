import os
import argparse
import time
import json
import math
import sys
from pathlib import Path
from typing import Union, Optional, Tuple, List
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer
from v1.model_v1 import SQL_SLM_v1, SQL_SLMConfig_v1
from synthetic_generator import SQLSyntheticGenerator


class SQLDataset_v1(Dataset):
    """Chunked sequence dataset for v1 canonical SQL language modeling."""

    def __init__(
        self,
        text: str,
        tokenizer: SQLTokenizer,
        seq_len: int = 512,
        tokens_path: Union[str, Path] = "data/sql_v1_tokens.pt",
        depths_path: Union[str, Path] = "data/sql_v1_depths.pt",
        force_recompute: bool = False,
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len

        tokens_file = Path(tokens_path)
        depths_file = Path(depths_path)

        loaded_from_cache = False
        if tokens_file.exists() and depths_file.exists() and not force_recompute:
            try:
                self.tokens = torch.load(tokens_file, weights_only=False)
                self.depths = torch.load(depths_file, weights_only=False)
                if len(self.tokens) == len(self.depths):
                    loaded_from_cache = True
                    print(f"[+] Loaded cached token file:  {tokens_file} ({len(self.tokens):,} tokens)")
                    print(f"[+] Loaded cached depth file:  {depths_file} ({len(self.depths):,} depths)")
            except Exception as e:
                print(f"[!] Cached file load failed ({e}). Recomputing...")

        if not loaded_from_cache:
            print("[+] Pre-generating token and structural depth sequences from corpus...")
            raw_tokens = tokenizer.encode(text, add_special_tokens=False)
            self.tokens = torch.tensor(raw_tokens, dtype=torch.long)
            raw_depths = tokenizer.compute_depth_sequences(raw_tokens)
            self.depths = torch.tensor(raw_depths, dtype=torch.long)

            tokens_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.tokens, tokens_file)
            torch.save(self.depths, depths_file)
            print(f"[OK] Precomputed token file saved to:  {tokens_file}")
            print(f"[OK] Precomputed depth file saved to:  {depths_file}")

        num_samples = (len(self.tokens) - 1) // self.seq_len
        self.num_samples = max(1, num_samples)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        start_idx = idx * self.seq_len
        end_idx = start_idx + self.seq_len

        inputs = self.tokens[start_idx:end_idx]
        targets = self.tokens[start_idx + 1 : end_idx + 1]
        depth_inputs = self.depths[start_idx:end_idx]
        depth_targets = self.depths[start_idx + 1 : end_idx + 1]

        if len(inputs) < self.seq_len:
            pad_len = self.seq_len - len(inputs)
            inputs = torch.cat([inputs, torch.full((pad_len,), self.tokenizer.pad_id, dtype=torch.long)])
            depth_inputs = torch.cat([depth_inputs, torch.zeros((pad_len,), dtype=torch.long)])
        if len(targets) < self.seq_len:
            pad_len = self.seq_len - len(targets)
            targets = torch.cat([targets, torch.full((pad_len,), self.tokenizer.pad_id, dtype=torch.long)])
            depth_targets = torch.cat([depth_targets, torch.zeros((pad_len,), dtype=torch.long)])

        return inputs, targets, depth_inputs, depth_targets


def train_v1(args):
    presets = {
        "tiny": {"n_layer": 2, "n_head": 2, "n_embd": 32},
        "small": {"n_layer": 4, "n_head": 4, "n_embd": 64},
        "medium": {"n_layer": 6, "n_head": 8, "n_embd": 128},
        "deep": {"n_layer": 8, "n_head": 4, "n_embd": 64},
        "wide": {"n_layer": 4, "n_head": 8, "n_embd": 128},
    }

    if hasattr(args, "model_preset") and args.model_preset in presets:
        preset_cfg = presets[args.model_preset]
        args.n_layer = preset_cfg["n_layer"]
        args.n_head = preset_cfg["n_head"]
        args.n_embd = preset_cfg["n_embd"]

    device = torch.device("cuda" if torch.cuda.is_available() and not getattr(args, "no_cuda", False) else "cpu")
    print(f"[+] Initializing SQL SLM v1 Training on {device}...")

    corpus_path = Path(args.data_path)
    if not corpus_path.exists():
        print(f"[!] Corpus not found at {corpus_path}. Generating synthetic dataset...")
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        samples = SQLSyntheticGenerator.generate_corpus(num_samples=5000, include_schema_prefix=False)
        with open(corpus_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(s + "\n")

    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = SQLTokenizer()
    dataset = SQLDataset_v1(text, tokenizer, seq_len=args.seq_len)

    # Train / Val split (90% / 10%)
    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    config = SQL_SLMConfig_v1(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        max_depth=32,
        dropout=args.dropout,
        version=1,
    )

    model = SQL_SLM_v1(config).to(device)
    param_count = model.count_parameters()
    print(f"[+] Model Architecture: v1 (Pure Causal SLM) | Parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    depth_criterion = nn.CrossEntropyLoss()

    checkpoint_dir = Path("checkpoints") / args.exp_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(checkpoint_dir / "tokenizer.json")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_ppl": [],
        "val_ppl": [],
        "epochs": [],
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "model_version": 1,
        "parameters": param_count,
        "config": {
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "lr": args.lr,
        },
    }

    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for inputs, targets, depth_inputs, depth_targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            depth_inputs, depth_targets = depth_inputs.to(device), depth_targets.to(device)

            optimizer.zero_grad()
            logits, depth_logits, _ = model(inputs, depth_ids=depth_inputs)

            lm_loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            depth_loss = depth_criterion(depth_logits.view(-1, depth_logits.size(-1)), depth_targets.view(-1))
            loss = lm_loss + 0.1 * depth_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / max(1, len(train_loader))
        train_ppl = math.exp(min(avg_train_loss, 20.0))

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for inputs, targets, depth_inputs, depth_targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                depth_inputs, depth_targets = depth_inputs.to(device), depth_targets.to(device)

                logits, depth_logits, _ = model(inputs, depth_ids=depth_inputs)
                lm_loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                depth_loss = depth_criterion(depth_logits.view(-1, depth_logits.size(-1)), depth_targets.view(-1))
                total_val_loss += (lm_loss + 0.1 * depth_loss).item()

        avg_val_loss = total_val_loss / max(1, len(val_loader))
        val_ppl = math.exp(min(avg_val_loss, 20.0))

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["train_ppl"].append(train_ppl)
        history["val_ppl"].append(val_ppl)
        history["epochs"].append(epoch)

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            history["best_val_loss"] = best_val_loss
            history["best_epoch"] = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "model_version": 1,
                    "vocab_size": tokenizer.vocab_size,
                    "args": vars(args),
                    "best_val_loss": best_val_loss,
                },
                checkpoint_dir / "sql_slm_best.pt",
            )

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {avg_train_loss:.4f} (PPL: {train_ppl:.2f}) | "
            f"Val Loss: {avg_val_loss:.4f} (PPL: {val_ppl:.2f}) "
            f"{'[*] BEST' if is_best else ''}"
        )

        with open(checkpoint_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_time = time.time() - start_time
    print(f"[OK] Training complete in {total_time:.1f}s. Best checkpoint saved to {checkpoint_dir / 'sql_slm_best.pt'}")


def main():
    parser = argparse.ArgumentParser(description="Train SQL SLM v1")
    parser.add_argument("--data_path", type=str, default="data/sql_corpus.txt")
    parser.add_argument("--exp_name", type=str, default="SQL-v1.0")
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
    train_v1(args)


if __name__ == "__main__":
    main()

