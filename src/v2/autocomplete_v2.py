import math
import sys
from pathlib import Path
from typing import Optional, Tuple, List, Union, Any

import torch
import torch.nn.functional as F

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer, SymbolTable
from schema_engine import DBSchema
from v2.model_v2 import SQL_SLM_v2
from v1.autocomplete_v1 import sample_top_k


def complete_v2(
    model: SQL_SLM_v2,
    tokenizer: SQLTokenizer,
    prompt: str,
    schema: Optional[DBSchema] = None,
    db_path: Optional[Union[str, Path]] = None,
    max_tokens: int = 50,
    temperature: float = 0.7,
    top_k: int = 5,
    stop_at_semicolon: bool = True,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generates autocompletions using the v2 SQL SLM (Schema-Conditioned).
    Optionally connects to a live SQLite DB or DDL schema.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # 1. Resolve Schema
    if schema is None and db_path:
        path = Path(db_path)
        if path.exists():
            schema = DBSchema.from_sqlite(path)

    # 2. Build Schema Prefix & Initial Symbol Table
    if schema:
        schema_prefix, sym_tab = schema.to_canonical_tokens()
    else:
        schema_prefix = ""
        sym_tab = SymbolTable()

    # 3. Canonicalize user prompt
    canonical_prompt, sym_tab = tokenizer.canonicalize(prompt, known_schema=schema, symbol_table=sym_tab)

    if schema_prefix:
        full_input_str = f"{schema_prefix.strip()}\n{canonical_prompt}"
    else:
        full_input_str = canonical_prompt

    tokens = tokenizer.encode(full_input_str, add_special_tokens=False)
    if not tokens:
        tokens = [tokenizer.bos_id]

    depth_seq = tokenizer.compute_depth_sequences(tokens)
    current_depth = depth_seq[-1] if depth_seq else 0

    # Compute segments: 0 for schema prefix, 1 for query
    schema_end_token = "[/SCHEMA]"
    schema_end_id = tokenizer.char_to_id.get(schema_end_token, tokenizer.unk_id)
    segments = []
    in_schema = bool(schema_prefix)
    for tid in tokens:
        if in_schema:
            segments.append(0)
            if tid == schema_end_id:
                in_schema = False
        else:
            segments.append(1)

    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    depth_ids = torch.tensor([depth_seq], dtype=torch.long, device=device)
    segment_ids = torch.tensor([segments], dtype=torch.long, device=device)

    generated_tokens: List[int] = []
    semicolon_id = tokenizer.char_to_id.get(";", -1)

    with torch.no_grad():
        # Prefill schema + prompt into KV caches
        logits, depth_logits, kv_caches = model(
            input_ids,
            depth_ids=depth_ids,
            segment_ids=segment_ids,
            use_cache=True,
        )
        next_token_id = sample_top_k(logits[0, -1], top_k=top_k, temperature=temperature)

        for _ in range(max_tokens):
            if next_token_id == tokenizer.eos_id:
                break
            generated_tokens.append(next_token_id)
            if stop_at_semicolon and next_token_id == semicolon_id:
                break

            # Update running depth
            info = tokenizer.get_token_info(next_token_id)
            current_depth = max(0, current_depth + info.paren_delta + info.case_delta)

            step_input = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            step_depth = torch.tensor([[current_depth]], dtype=torch.long, device=device)
            step_seg = torch.tensor([[1]], dtype=torch.long, device=device) # Always query segment

            logits, _, kv_caches = model(
                step_input,
                depth_ids=step_depth,
                segment_ids=step_seg,
                kv_caches=kv_caches,
                use_cache=True,
            )
            next_token_id = sample_top_k(logits[0, -1], top_k=top_k, temperature=temperature)

    canonical_completion = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    full_canonical = canonical_prompt + canonical_completion
    full_restored = tokenizer.decanonicalize(full_canonical, sym_tab, known_schema=schema)

    return full_restored[len(prompt):]

