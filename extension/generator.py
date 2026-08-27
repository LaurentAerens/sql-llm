"""
Unified SQL Autocomplete Generator for VS Code Extension.
"""

from typing import Optional, List, Tuple, Union, Any, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import SQLTokenizer, SymbolTable


def sample_next_token(logits: torch.Tensor, temperature: float = 0.7, top_k: int = 5, top_p: float = 0.9) -> int:
    if temperature <= 1e-5:
        return torch.argmax(logits, dim=-1).item()
    scaled = logits / temperature
    if top_k > 0:
        val, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
        scaled[scaled < val[:, [-1]]] = -float("inf")
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = 0
        indices_to_remove = remove.scatter(1, sorted_indices, remove)
        scaled[indices_to_remove] = -float("inf")
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


class SQLGenerator:
    @staticmethod
    def generate(
        model: nn.Module,
        tokenizer: SQLTokenizer,
        device: torch.device,
        prompt: str,
        schema_context: Optional[str] = None,
        symbol_table: Optional[SymbolTable] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 5,
        top_p: float = 0.9,
        use_kv_cache: bool = True,
        guard_syntax: bool = True,
        auto_decanonicalize: bool = True,
        verbose: bool = False,
    ) -> str:
        model.eval()
        version = getattr(model, "version", 2)

        if symbol_table is None:
            canonical_prompt, sym_tab = tokenizer.canonicalize(prompt)
        else:
            canonical_prompt, sym_tab = tokenizer.canonicalize(prompt, symbol_table=symbol_table)

        if schema_context and version == 2:
            full_canonical_input = f"{schema_context.strip()}\n{canonical_prompt}"
        else:
            full_canonical_input = canonical_prompt

        tokens = tokenizer.encode(full_canonical_input, add_special_tokens=False)
        if not tokens:
            tokens = [tokenizer.bos_id]

        depth_seq = tokenizer.compute_depth_sequences(tokens)
        cur_depth = depth_seq[-1] if depth_seq else 0

        segments = []
        schema_end_id = tokenizer.char_to_id.get("[/SCHEMA]", tokenizer.unk_id)
        in_schema = (schema_context is not None and "[SCHEMA]" in schema_context)
        for tid in tokens:
            if in_schema:
                segments.append(0)
                if tid == schema_end_id:
                    in_schema = False
            else:
                segments.append(1)

        idx = torch.tensor([tokens], dtype=torch.long, device=device)
        depths = torch.tensor([depth_seq], dtype=torch.long, device=device)
        segs = torch.tensor([segments], dtype=torch.long, device=device) if version == 2 else None

        close_paren_id = tokenizer.char_to_id.get(")")
        stop_tokens = {tokenizer.eos_id, tokenizer.pad_id, tokenizer.char_to_id.get(";")}
        generated_ids: List[int] = []

        with torch.no_grad():
            if use_kv_cache:
                out = model(idx, depth_ids=depths, segment_ids=segs, use_cache=True) if version == 2 else model(idx, depth_ids=depths, use_cache=True)
                logits = out[0]
                kv_caches = out[2] if len(out) > 2 else None

                for _ in range(max_new_tokens):
                    next_token_logits = logits[:, -1, :].clone()
                    if guard_syntax and cur_depth == 0 and close_paren_id is not None:
                        next_token_logits[:, close_paren_id] = -float("inf")

                    next_token = sample_next_token(next_token_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                    if next_token in stop_tokens:
                        if next_token == tokenizer.char_to_id.get(";"):
                            generated_ids.append(next_token)
                        break

                    generated_ids.append(next_token)
                    info = tokenizer.get_token_info(next_token)
                    cur_depth = max(0, cur_depth + info.paren_delta + info.case_delta)

                    next_tok_t = torch.tensor([[next_token]], dtype=torch.long, device=device)
                    next_dep_t = torch.tensor([[cur_depth]], dtype=torch.long, device=device)
                    next_seg_t = torch.tensor([[1]], dtype=torch.long, device=device) if version == 2 else None

                    out = model(next_tok_t, depth_ids=next_dep_t, segment_ids=next_seg_t, kv_caches=kv_caches, use_cache=True) if version == 2 else model(next_tok_t, depth_ids=next_dep_t, kv_caches=kv_caches, use_cache=True)
                    logits = out[0]
                    kv_caches = out[2] if len(out) > 2 else None

            else:
                curr_idx, curr_depths, curr_segs = idx, depths, segs
                for _ in range(max_new_tokens):
                    out = model(curr_idx, depth_ids=curr_depths, segment_ids=curr_segs) if version == 2 else model(curr_idx, depth_ids=curr_depths)
                    next_token_logits = out[0][:, -1, :].clone()
                    if guard_syntax and cur_depth == 0 and close_paren_id is not None:
                        next_token_logits[:, close_paren_id] = -float("inf")

                    next_token = sample_next_token(next_token_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                    if next_token in stop_tokens:
                        if next_token == tokenizer.char_to_id.get(";"):
                            generated_ids.append(next_token)
                        break

                    generated_ids.append(next_token)
                    info = tokenizer.get_token_info(next_token)
                    cur_depth = max(0, cur_depth + info.paren_delta + info.case_delta)

                    curr_idx = torch.cat([curr_idx, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1)
                    curr_depths = torch.cat([curr_depths, torch.tensor([[cur_depth]], dtype=torch.long, device=device)], dim=1)
                    if version == 2 and curr_segs is not None:
                        curr_segs = torch.cat([curr_segs, torch.tensor([[1]], dtype=torch.long, device=device)], dim=1)

        raw_canonical_gen = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if auto_decanonicalize:
            return tokenizer.decanonicalize(canonical_prompt + raw_canonical_gen, sym_tab)
        return canonical_prompt + raw_canonical_gen

