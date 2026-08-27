"""
Unified Autoregressive Generation & IntelliSense Completion Engine for SQL SLM.
Supports single-token KV caching, top-k/top-p sampling, temperature control,
parenthesis/CASE syntax guarding, schema prefix conditioning (v2), and automatic identifier canonicalization.
"""

from typing import Optional, List, Tuple, Union, Any, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import SQLTokenizer, SymbolTable


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int = 5,
    top_p: float = 0.9,
) -> int:
    """
    Applies temperature scaling, top-k truncation, and top-p (nucleus) filtering,
    then samples or takes argmax.
    """
    if temperature <= 1e-5:
        return torch.argmax(logits, dim=-1).item()

    scaled_logits = logits / temperature

    # Top-K filtering
    if top_k > 0:
        val, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
        scaled_logits[scaled_logits < val[:, [-1]]] = -float("inf")

    # Top-P (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        scaled_logits[indices_to_remove] = -float("inf")

    probs = F.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


class SQLGenerator:
    """
    Unified text generation engine for SQL SLM architecture versions (v1, v2).
    """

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
        """
        Autoregressively generates SQL code completion from a given prompt.
        """
        model.eval()
        version = getattr(model, "version", 2)

        # 1. Canonicalize prompt
        if symbol_table is None:
            canonical_prompt, sym_tab = tokenizer.canonicalize(prompt)
        else:
            canonical_prompt, sym_tab = tokenizer.canonicalize(prompt, symbol_table=symbol_table)

        # 2. Build full canonical stream with optional schema prefix
        if schema_context and version == 2:
            full_canonical_input = f"{schema_context.strip()}\n{canonical_prompt}"
        else:
            full_canonical_input = canonical_prompt

        tokens = tokenizer.encode(full_canonical_input, add_special_tokens=False)
        if not tokens:
            tokens = [tokenizer.bos_id]

        depth_seq = tokenizer.compute_depth_sequences(tokens)
        cur_depth = depth_seq[-1] if depth_seq else 0

        # Compute segment IDs for v2 (0 inside schema, 1 in query body)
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

        if verbose:
            print(f"\n[+] Prompt: {repr(prompt)}")
            print(f"[+] Autocomplete (v{version}): ", end="", flush=True)

        close_paren_id = tokenizer.char_to_id.get(")")
        stop_tokens = {tokenizer.eos_id, tokenizer.pad_id, tokenizer.char_to_id.get(";")}
        generated_ids: List[int] = []

        with torch.no_grad():
            if use_kv_cache:
                # Initial forward pass to seed KV cache
                if version == 2:
                    out = model(idx, depth_ids=depths, segment_ids=segs, use_cache=True)
                else:
                    out = model(idx, depth_ids=depths, use_cache=True)

                logits = out[0]
                kv_caches = out[2] if len(out) > 2 else None

                for _ in range(max_new_tokens):
                    next_token_logits = logits[:, -1, :].clone()

                    if guard_syntax and cur_depth == 0 and close_paren_id is not None:
                        next_token_logits[:, close_paren_id] = -float("inf")

                    next_token = sample_next_token(
                        next_token_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )

                    if next_token in stop_tokens:
                        if next_token == tokenizer.char_to_id.get(";"):
                            generated_ids.append(next_token)
                        break

                    generated_ids.append(next_token)
                    info = tokenizer.get_token_info(next_token)
                    cur_depth = max(0, cur_depth + info.paren_delta + info.case_delta)

                    if verbose:
                        token_str = tokenizer.decode([next_token], skip_special_tokens=True)
                        print(token_str, end="", flush=True)

                    next_tok_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
                    next_depth_tensor = torch.tensor([[cur_depth]], dtype=torch.long, device=device)
                    next_seg_tensor = torch.tensor([[1]], dtype=torch.long, device=device) if version == 2 else None

                    if version == 2:
                        out = model(
                            next_tok_tensor,
                            depth_ids=next_depth_tensor,
                            segment_ids=next_seg_tensor,
                            kv_caches=kv_caches,
                            use_cache=True,
                        )
                    else:
                        out = model(
                            next_tok_tensor,
                            depth_ids=next_depth_tensor,
                            kv_caches=kv_caches,
                            use_cache=True,
                        )

                    logits = out[0]
                    kv_caches = out[2] if len(out) > 2 else None

            else:
                # Non-KV cache fallback
                curr_idx = idx
                curr_depths = depths
                curr_segs = segs

                for _ in range(max_new_tokens):
                    if version == 2:
                        out = model(curr_idx, depth_ids=curr_depths, segment_ids=curr_segs)
                    else:
                        out = model(curr_idx, depth_ids=curr_depths)

                    logits = out[0]
                    next_token_logits = logits[:, -1, :].clone()

                    if guard_syntax and cur_depth == 0 and close_paren_id is not None:
                        next_token_logits[:, close_paren_id] = -float("inf")

                    next_token = sample_next_token(
                        next_token_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )

                    if next_token in stop_tokens:
                        if next_token == tokenizer.char_to_id.get(";"):
                            generated_ids.append(next_token)
                        break

                    generated_ids.append(next_token)
                    info = tokenizer.get_token_info(next_token)
                    cur_depth = max(0, cur_depth + info.paren_delta + info.case_delta)

                    if verbose:
                        token_str = tokenizer.decode([next_token], skip_special_tokens=True)
                        print(token_str, end="", flush=True)

                    next_tok_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
                    next_depth_tensor = torch.tensor([[cur_depth]], dtype=torch.long, device=device)

                    curr_idx = torch.cat([curr_idx, next_tok_tensor], dim=1)
                    curr_depths = torch.cat([curr_depths, next_depth_tensor], dim=1)
                    if version == 2 and curr_segs is not None:
                        next_seg_tensor = torch.tensor([[1]], dtype=torch.long, device=device)
                        curr_segs = torch.cat([curr_segs, next_seg_tensor], dim=1)

        if verbose:
            print()

        raw_canonical_gen = tokenizer.decode(generated_ids, skip_special_tokens=True)

        if auto_decanonicalize:
            full_canonical = canonical_prompt + raw_canonical_gen
            restored_full = tokenizer.decanonicalize(full_canonical, sym_tab)
            return restored_full

        return canonical_prompt + raw_canonical_gen

