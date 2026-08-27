"""
Architecture Version 2 Autocomplete Wrapper for SQL SLM.
Delegates to the unified SQLGenerator engine with schema conditioning.
"""

import sys
from pathlib import Path
from typing import Optional
import torch

src_dir = str(Path(__file__).resolve().parent.parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from tokenizer import SQLTokenizer, SymbolTable
from schema_engine import DBSchema
from generator import SQLGenerator
from v2.model_v2 import SQL_SLM_v2, SQL_SLMConfig_v2


def complete_v2(
    model: torch.nn.Module,
    tokenizer: SQLTokenizer,
    prompt: str,
    device: torch.device,
    schema: Optional[DBSchema] = None,
    max_tokens: int = 40,
    temperature: float = 0.5,
    top_k: int = 5,
    symbol_table: Optional[SymbolTable] = None,
) -> str:
    schema_context = schema.to_schema_string() if schema else None
    return SQLGenerator.generate(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        schema_context=schema_context,
        symbol_table=symbol_table,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=True,
        auto_decanonicalize=True,
        verbose=False,
    )


# Backward compatibility alias
autocomplete_v2 = complete_v2
