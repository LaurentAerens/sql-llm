"""
Architecture Version 1 Autocomplete Wrapper for SQL SLM.
Delegates to the unified SQLGenerator engine.
"""

import sys
from pathlib import Path
from typing import Optional
import torch

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer, SymbolTable
from generator import SQLGenerator
from v1.model_v1 import SQL_SLM_v1, SQL_SLMConfig_v1


def complete_v1(
    model: torch.nn.Module,
    tokenizer: SQLTokenizer,
    prompt: str,
    device: torch.device,
    max_tokens: int = 40,
    temperature: float = 0.5,
    top_k: int = 5,
    symbol_table: Optional[SymbolTable] = None,
) -> str:
    return SQLGenerator.generate(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        schema_context=None,
        symbol_table=symbol_table,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=True,
        auto_decanonicalize=True,
        verbose=False,
    )


# Backward compatibility alias
autocomplete_v1 = complete_v1
