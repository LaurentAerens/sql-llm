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
from v2.model_v2 import SQL_SLM_v2, SQL_SLMConfig_v2
from synthetic_generator import SQLSyntheticGenerator


class SQLDataset_v2(Dataset):
    """Sequence dataset with schema segment masking for v2 Schema-Conditioned SQL SLM."""

    def __init__(
        self,
        samples: List[str],
        tokenizer: SQLTokenizer,
        seq_len: int = 512,
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.data_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        schema_end_token = "[/SCHEMA]"
        schema_end_id = tokenizer.char_to_id.get(schema_end_token, tokenizer.unk_id)

        for text in samples:
            if not text.strip():
                continue
            raw_tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(raw_tokens) < 4:
                continue

            raw_depths = tokenizer.compute_depth_sequences(raw_tokens)

            # Compute segment IDs: 0 inside schema, 1 after [/SCHEMA]
            segments = []
            in_schema = True
            for tid in raw_tokens:
                if in_schema:
                    segments.append(0)
                    if tid == schema_end_id:
                        in_schema = False
                else:
                    segments.append(1)

            tok_tensor = torch.tensor(raw_tokens, dtype=torch.long)
            dep_tensor = torch.tensor(raw_depths, dtype=torch.long)
            seg_tensor = torch.tensor(segments, dtype=torch.long)

            # Slice or pad to seq_len
            if len(tok_tensor) > seq_len:
                tok_tensor = tok_tensor[:seq_len]
                dep_tensor = dep_tensor[:seq_len]
                seg_tensor = seg_tensor[:seq_len]

            inputs = tok_tensor[:-1]
            targets = tok_tensor[1:].clone()
            depth_inputs = dep_tensor[:-1]
            depth_targets = dep_tensor[1:]
            segment_inputs = seg_tensor[:-1]

            # Mask out targets that occur inside the schema (segment 0) so loss is only on SQL query
            for i in range(len(targets)):
                if seg_tensor[i] == 0:
                    targets[i] = tokenizer.pad_id

            curr_len = len(inputs)
            if curr_len < seq_len:
                pad_len = seq_len - curr_len
                inputs = torch.cat([inputs, torch.full((pad_len,), tokenizer.pad_id, dtype=torch.long)])
                targets = torch.cat([targets, torch.full((pad_len,), tokenizer.pad_id, dtype=torch.long)])
                depth_inputs = torch.cat([depth_inputs, torch.zeros((pad_len,), dtype=torch.long)])
                depth_targets = torch.cat([depth_targets, torch.zeros((pad_len,), dtype=torch.long)])
                segment_inputs = torch.cat([segment_inputs, torch.zeros((pad_len,), dtype=torch.long)])

            self.data_samples.append((inputs, targets, depth_inputs, depth_targets, segment_inputs))

        if not self.data_samples:
            # Fallback dummy sample
            dummy = torch.full((seq_len,), tokenizer.pad_id, dtype=torch.long)
            self.data_samples.append((dummy, dummy, dummy, dummy, dummy))

    def __len__(self) -> int:
        return len(self.data_samples)

    def __getitem__(self, idx: int):
        return self.data_samples[idx]


def train_v2(args):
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
    print(f"[+] Initializing SQL SLM v2 (Schema-Conditioned) Training on {device}...")

    corpus_path = Path(args.data_path)
    if not corpus_path.exists():
        print(f"[!] Schema corpus not found at {corpus_path}. Generating synthetic schema dataset...")
        corpus_path.parent.mkdir(parents=True, exist_ok=True)
        samples = SQLSyntheticGenerator.generate_corpus(num_samples=5000, include_schema_prefix=True)
        with open(corpus_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(s + "\n")
    else:
        with open(corpus_path, "r", encoding="utf-8") as f:
            samples = [line.strip() for line in f if line.strip()]

    tokenizer = SQLTokenizer()
    dataset = SQLDataset_v2(samples, tokenizer, seq_len=args.seq_len)

    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    config = SQL_SLMConfig_v2(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        max_depth=32,
        dropout=args.dropout,
        version=2,
    )

    model = SQL_SLM_v2(config).to(device)
    param_count = model.count_parameters()
    print(f"[+] Model Architecture: v2 (Schema-Conditioned SLM) | Parameters: {param_count:,}")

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
        "model_version": 2,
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

        for inputs, targets, depth_inputs, depth_targets, seg_inputs in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            depth_inputs, depth_targets = depth_inputs.to(device), depth_targets.to(device)
            seg_inputs = seg_inputs.to(device)

            optimizer.zero_grad()
            logits, depth_logits, _ = model(inputs, depth_ids=depth_inputs, segment_ids=seg_inputs)

            lm_loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            depth_loss = depth_criterion(depth_logits.view(-1, depth_logits.size(-1)), depth_targets.view(-1))
            loss = lm_loss + 0.1 * depth_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / max(1, len(train_loader))
        train_ppl = math.exp(min(avg_train_loss, 20.0))

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for inputs, targets, depth_inputs, depth_targets, seg_inputs in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                depth_inputs, depth_targets = depth_inputs.to(device), depth_targets.to(device)
                seg_inputs = seg_inputs.to(device)

                logits, depth_logits, _ = model(inputs, depth_ids=depth_inputs, segment_ids=seg_inputs)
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
                    "model_version": 2,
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
    parser = argparse.ArgumentParser(description="Train SQL SLM v2 (Schema-Conditioned)")
    parser.add_argument("--data_path", type=str, default="data/sql_schema_corpus.txt")
    parser.add_argument("--exp_name", type=str, default="SQL-v2.0")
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
    train_v2(args)


if __name__ == "__main__":
    main()

