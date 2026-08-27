"""
SQL SLM Autocomplete for VS Code Extension.
"""

from typing import Optional, Union, Tuple
from pathlib import Path
import torch

from model import AutoModel
from tokenizer import SQLTokenizer, SymbolTable
from schema_engine import DBSchema
from generator import SQLGenerator


def complete(
    model: torch.nn.Module,
    tokenizer: SQLTokenizer,
    prompt: str,
    device: torch.device,
    schema: Optional[DBSchema] = None,
    max_tokens: int = 40,
    temperature: float = 0.5,
    top_k: int = 5,
) -> str:
    schema_context = schema.to_schema_string() if (schema and hasattr(schema, "to_schema_string")) else None
    return SQLGenerator.generate(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        schema_context=schema_context,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        use_kv_cache=True,
        auto_decanonicalize=True,
        verbose=False,
    )

