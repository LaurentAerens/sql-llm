"""
SQL SLM Autocomplete CLI & Public Inference Engine.
Provides model loading, interactive terminal playground, SQLite / DDL schema inspection, and batch evaluation interfaces.
"""

import sys
import argparse
from pathlib import Path
from typing import Optional, Union, Tuple
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from model import AutoModel, SQL_SLM
from tokenizer import SQLTokenizer, SymbolTable
from schema_engine import DBSchema
from generator import SQLGenerator


def find_default_checkpoint() -> Optional[Path]:
    checkpoints_dir = Path("checkpoints")
    if not checkpoints_dir.exists():
        return None
    for pt in checkpoints_dir.glob("**/sql_slm_best.pt"):
        return pt
    for pt in checkpoints_dir.glob("**/*.pt"):
        return pt
    return None


def load_model(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device_str: Optional[str] = None,
) -> Tuple[torch.nn.Module, SQLTokenizer, torch.device]:
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_path = Path(checkpoint_path) if checkpoint_path else find_default_checkpoint()

    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    tok_path = ckpt_path.parent / "tokenizer.json"
    tokenizer = SQLTokenizer.load(tok_path) if tok_path.exists() else SQLTokenizer()
    model, config, version = AutoModel.from_checkpoint(ckpt_path, device=device)
    return model, tokenizer, device


def autocomplete(
    model: torch.nn.Module,
    tokenizer: SQLTokenizer,
    device: torch.device,
    prompt: str,
    schema_context: Optional[str] = None,
    symbol_table: Optional[SymbolTable] = None,
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    top_k: int = 5,
    top_p: float = 0.9,
    use_kv_cache: bool = True,
    guard_syntax: bool = True,
    auto_decanonicalize: bool = True,
    verbose: bool = False,
) -> str:
    return SQLGenerator.generate(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        schema_context=schema_context,
        symbol_table=symbol_table,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        use_kv_cache=use_kv_cache,
        guard_syntax=guard_syntax,
        auto_decanonicalize=auto_decanonicalize,
        verbose=verbose,
    )


class SQLCompleter:
    """Backward-compatible wrapper class for autocomplete clients & extensions."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        self.model, self.tokenizer, self.device = load_model(checkpoint_path, device_str=device)

    def generate(
        self,
        prompt: str,
        schema_context: Optional[str] = None,
        max_tokens: int = 40,
        temperature: float = 0.7,
        top_k: int = 5,
        top_p: float = 0.9,
    ) -> str:
        full = autocomplete(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            prompt=prompt,
            schema_context=schema_context,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            verbose=False,
        )
        if full.startswith(prompt):
            return full[len(prompt) :]
        return full


def interactive_cli(model: torch.nn.Module, tokenizer: SQLTokenizer, device: torch.device, schema_context: Optional[str] = None):
    print("=" * 65)
    print("🗄️ SQL SLM Interactive Autocomplete Playground")
    ver = getattr(model, "version", "?")
    print(f"Model version: v{ver} | Device: {device}")
    if schema_context:
        print(f"Active Schema Context: {schema_context[:60]}...")
    print("Type SQL prefix and press Enter to autocomplete (type 'exit' to quit)")
    print("=" * 65)

    while True:
        try:
            prompt = input("\nSQL > ")
            if not prompt or prompt.strip().lower() in ("exit", "quit"):
                break
            result = autocomplete(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt=prompt,
                schema_context=schema_context,
                max_new_tokens=40,
                temperature=0.5,
                top_k=5,
                verbose=False,
            )
            print(f"Completed:\n{result}")
        except (KeyboardInterrupt, EOFError):
            break


def main():
    parser = argparse.ArgumentParser(description="SQL SLM Autocomplete CLI")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pt)")
    parser.add_argument("--prompt", type=str, default=None, help="SQL prompt to autocomplete")
    parser.add_argument("--db", type=str, default=None, help="Path to SQLite database file for schema conditioning (v2)")
    parser.add_argument("--schema_ddl", type=str, default=None, help="Path to DDL .sql file for schema conditioning (v2)")
    parser.add_argument("--max_tokens", type=int, default=40, help="Maximum completion tokens")
    parser.add_argument("--temperature", type=float, default=0.5, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=5, help="Top-k sampling threshold")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p nucleus threshold")
    parser.add_argument("--no_cuda", action="store_true", help="Force CPU inference")
    parser.add_argument("--no_kv", action="store_true", help="Disable single-token KV caching")
    args = parser.parse_args()

    try:
        model, tokenizer, device = load_model(args.checkpoint, device_str="cpu" if args.no_cuda else None)
    except FileNotFoundError as e:
        print(f"[!] {e}")
        return

    # Load schema context if specified
    schema_context = None
    if args.db:
        schema = DBSchema.from_sqlite(args.db)
        schema_context = schema.to_schema_string()
        print(f"[+] Loaded SQLite database schema: {len(schema.tables)} tables")
    elif args.schema_ddl:
        with open(args.schema_ddl, "r", encoding="utf-8") as f:
            schema = DBSchema.from_ddl(f.read())
        schema_context = schema.to_schema_string()
        print(f"[+] Loaded DDL schema: {len(schema.tables)} tables")

    if args.prompt is not None:
        completed = autocomplete(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=args.prompt,
            schema_context=schema_context,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            use_kv_cache=not args.no_kv,
            verbose=True,
        )
        print(f"\n[Result]:\n{completed}")
    else:
        interactive_cli(model, tokenizer, device, schema_context=schema_context)


if __name__ == "__main__":
    main()
