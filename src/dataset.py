"""
Dataset pipeline and DataLoader builder for SQL language models.
Handles sequence chunking, padding, structural depth tracking, schema segment masking, and on-disk tensor caching.
"""

from pathlib import Path
from typing import Union, Optional, Tuple, Any, List
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from tokenizer import SQLTokenizer


class SQLDataset(Dataset):
    """
    Unified Dataset for SQL SLM (v1 Pure Causal and v2 Schema-Conditioned).
    Yields (token_inputs, token_targets, depth_inputs, depth_targets, segment_inputs) tensors.
    """

    def __init__(
        self,
        text_or_samples: Union[str, List[str]],
        tokenizer: SQLTokenizer,
        seq_len: int = 512,
        version: int = 2,
        tokens_path: Optional[Union[str, Path]] = None,
        depths_path: Optional[Union[str, Path]] = None,
        force_recompute: bool = False,
    ):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.version = version

        tokens_file = Path(tokens_path) if tokens_path else None
        depths_file = Path(depths_path) if depths_path else None

        loaded_from_cache = False
        if (
            tokens_file
            and depths_file
            and tokens_file.exists()
            and depths_file.exists()
            and not force_recompute
            and isinstance(text_or_samples, str)
        ):
            try:
                self.tokens = torch.load(tokens_file, weights_only=False)
                self.depths = torch.load(depths_file, weights_only=False)
                if len(self.tokens) == len(self.depths):
                    loaded_from_cache = True
            except Exception:
                loaded_from_cache = False

        if not loaded_from_cache:
            if isinstance(text_or_samples, list):
                # Sample-based dataset (e.g. queries or schema-prefixed lines)
                samples = text_or_samples
            else:
                samples = [s.strip() for s in text_or_samples.split("\n\n") if s.strip()]
                if len(samples) <= 1:
                    # Fallback to pure chunked text
                    samples = None

            if samples is not None and len(samples) > 1:
                self.samples_mode = True
                self.data_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
                schema_end_id = tokenizer.char_to_id.get("[/SCHEMA]", tokenizer.unk_id)

                for item in samples:
                    if not item.strip():
                        continue
                    raw_tokens = tokenizer.encode(item, add_special_tokens=False)
                    if len(raw_tokens) < 4:
                        continue

                    raw_depths = tokenizer.compute_depth_sequences(raw_tokens)

                    # Compute segments: 0 inside schema, 1 in query body
                    segments = []
                    in_schema = ("[SCHEMA]" in item)
                    for tid in raw_tokens:
                        if in_schema:
                            segments.append(0)
                            if tid == schema_end_id:
                                in_schema = False
                        else:
                            segments.append(1)

                    tok_t = torch.tensor(raw_tokens, dtype=torch.long)
                    dep_t = torch.tensor(raw_depths, dtype=torch.long)
                    seg_t = torch.tensor(segments, dtype=torch.long)

                    num_chunks = max(1, (len(tok_t) - 1) // self.seq_len + 1)
                    for c in range(num_chunks):
                        start = c * self.seq_len
                        end = start + self.seq_len
                        inp = tok_t[start:end]
                        tgt = tok_t[start + 1 : end + 1]
                        dinp = dep_t[start:end]
                        dtgt = dep_t[start + 1 : end + 1]
                        sinp = seg_t[start:end]

                        if len(inp) < self.seq_len:
                            pad_len = self.seq_len - len(inp)
                            inp = torch.cat([inp, torch.full((pad_len,), self.tokenizer.pad_id, dtype=torch.long)])
                            dinp = torch.cat([dinp, torch.zeros((pad_len,), dtype=torch.long)])
                            sinp = torch.cat([sinp, torch.ones((pad_len,), dtype=torch.long)])
                        if len(tgt) < self.seq_len:
                            pad_len = self.seq_len - len(tgt)
                            tgt = torch.cat([tgt, torch.full((pad_len,), self.tokenizer.pad_id, dtype=torch.long)])
                            dtgt = torch.cat([dtgt, torch.zeros((pad_len,), dtype=torch.long)])

                        self.data_samples.append((inp, tgt, dinp, dtgt, sinp))
                return

            # Pure continuous stream chunking
            self.samples_mode = False
            raw_text = text_or_samples if isinstance(text_or_samples, str) else "\n\n".join(text_or_samples)
            raw_tokens = tokenizer.encode(raw_text, add_special_tokens=False)
            self.tokens = torch.tensor(raw_tokens, dtype=torch.long)
            raw_depths = tokenizer.compute_depth_sequences(raw_tokens)
            self.depths = torch.tensor(raw_depths, dtype=torch.long)

            if tokens_file and depths_file:
                tokens_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.tokens, tokens_file)
                torch.save(self.depths, depths_file)

        self.samples_mode = False
        num_samples = (len(self.tokens) - 1) // self.seq_len
        self.num_samples = max(1, num_samples)

    def __len__(self) -> int:
        if getattr(self, "samples_mode", False):
            return len(self.data_samples)
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if getattr(self, "samples_mode", False):
            return self.data_samples[idx]

        start_idx = idx * self.seq_len
        end_idx = start_idx + self.seq_len

        inputs = self.tokens[start_idx:end_idx]
        targets = self.tokens[start_idx + 1 : end_idx + 1]
        depth_inputs = self.depths[start_idx:end_idx]
        depth_targets = self.depths[start_idx + 1 : end_idx + 1]
        segment_inputs = torch.ones_like(inputs)

        # Pad if short
        if len(inputs) < self.seq_len:
            pad_len = self.seq_len - len(inputs)
            inputs = torch.cat([inputs, torch.full((pad_len,), self.tokenizer.pad_id, dtype=torch.long)])
            depth_inputs = torch.cat([depth_inputs, torch.zeros((pad_len,), dtype=torch.long)])
            segment_inputs = torch.cat([segment_inputs, torch.ones((pad_len,), dtype=torch.long)])
        if len(targets) < self.seq_len:
            pad_len = self.seq_len - len(targets)
            targets = torch.cat([targets, torch.full((pad_len,), self.tokenizer.pad_id, dtype=torch.long)])
            depth_targets = torch.cat([depth_targets, torch.zeros((pad_len,), dtype=torch.long)])

        return inputs, targets, depth_inputs, depth_targets, segment_inputs


def create_dataloaders(
    dataset: SQLDataset,
    batch_size: int = 16,
    val_split: float = 0.1,
    pin_memory: bool = False,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Splits a SQLDataset into training and validation DataLoaders."""
    total_len = len(dataset)
    split_idx = int(total_len * (1.0 - val_split))

    train_indices = list(range(0, max(1, split_idx)))
    val_indices = list(range(max(1, split_idx), total_len))
    if not val_indices:
        val_indices = train_indices[: max(1, len(train_indices) // 5)]

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=pin_memory,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=num_workers,
    )

    return train_loader, val_loader

