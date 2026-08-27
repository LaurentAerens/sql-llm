import math
import sys
from pathlib import Path
from typing import Optional, Tuple, List, Union

import torch
import torch.nn.functional as F

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer, SymbolTable
from v1.model_v1 import SQL_SLM_v1


def sample_top_k(logits: torch.Tensor, top_k: int = 5, temperature: float = 0.7) -> int:
    if temperature <= 0.0:
        return torch.argmax(logits).item()

    logits = logits / temperature
    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[-1]] = -float("Inf")

    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1).item()
    return next_token


def complete_v1(
    model: SQL_SLM_v1,
    tokenizer: SQLTokenizer,
    prompt: str,
    max_tokens: int = 50,
    temperature: float = 0.7,
    top_k: int = 5,
    stop_at_semicolon: bool = True,
    device: Optional[torch.device] = None,
) -> str:
    """
    Generates autocompletions using the v1 SQL SLM (Pure Causal).
    Canonicalizes prompt -> Generates canonical completion -> Decanonicalizes.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # 1. Canonicalize user prompt
    canonical_prompt, sym_tab = tokenizer.canonicalize(prompt)
    prompt_tokens = tokenizer.encode(canonical_prompt, add_special_tokens=False)

    if not prompt_tokens:
        prompt_tokens = [tokenizer.bos_id]

    depth_seq = tokenizer.compute_depth_sequences(prompt_tokens)
    current_depth = depth_seq[-1] if depth_seq else 0

    input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
    depth_ids = torch.tensor([depth_seq], dtype=torch.long, device=device)

    generated_tokens: List[int] = []
    semicolon_id = tokenizer.char_to_id.get(";", -1)

    with torch.no_grad():
        # Prefill prompt into KV caches
        logits, depth_logits, kv_caches = model(input_ids, depth_ids=depth_ids, use_cache=True)
        next_token_id = sample_top_k(logits[0, -1], top_k=top_k, temperature=temperature)

        # Autoregressive generation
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

            logits, _, kv_caches = model(
                step_input,
                depth_ids=step_depth,
                kv_caches=kv_caches,
                use_cache=True,
            )
            next_token_id = sample_top_k(logits[0, -1], top_k=top_k, temperature=temperature)

    canonical_completion = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    full_canonical = canonical_prompt + canonical_completion
    full_restored = tokenizer.decanonicalize(full_canonical, sym_tab)

    # Return only the newly completed portion
    return full_restored[len(prompt):]

