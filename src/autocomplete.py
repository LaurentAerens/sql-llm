import sys
import argparse
from pathlib import Path
from typing import Optional, Union
import torch

src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from model import AutoModel
from tokenizer import SQLTokenizer
from schema_engine import DBSchema
from v1.autocomplete_v1 import complete_v1
from v2.autocomplete_v2 import complete_v2


def find_default_checkpoint() -> Optional[Path]:
    checkpoints_dir = Path("checkpoints")
    if not checkpoints_dir.exists():
        return None
    # Prefer v2, then v1
    for pt in checkpoints_dir.glob("**/sql_slm_best.pt"):
        return pt
    return None


def main():
    parser = argparse.ArgumentParser(description="SQL SLM Autocomplete CLI")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (.pt)")
    parser.add_argument("--prompt", type=str, default=None, help="SQL prompt to autocomplete")
    parser.add_argument("--db", type=str, default=None, help="Path to SQLite database file for schema conditioning (v2)")
    parser.add_argument("--schema_ddl", type=str, default=None, help="Path to DDL .sql file for schema conditioning (v2)")
    parser.add_argument("--max_tokens", type=int, default=40, help="Maximum completion tokens")
    parser.add_argument("--temperature", type=float, default=0.5, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=5, help="Top-k sampling threshold")
    parser.add_argument("--no_cuda", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    ckpt_path = args.checkpoint or find_default_checkpoint()
    if ckpt_path is None or not Path(ckpt_path).exists():
        print(f"[!] No checkpoint found. Please specify --checkpoint or train a model first (py -3 src/train.py).")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"[+] Loading model from: {ckpt_path} onto {device}...")

    model, config, version = AutoModel.from_checkpoint(ckpt_path, device=device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[+] Loaded SQL SLM v{version} ({param_count:,} parameters)")

    # Load tokenizer
    tok_path = Path(ckpt_path).parent / "tokenizer.json"
    if tok_path.exists():
        tokenizer = SQLTokenizer.load(tok_path)
    else:
        tokenizer = SQLTokenizer()

    # Load schema if specified
    schema = None
    if args.schema_ddl and Path(args.schema_ddl).exists():
        with open(args.schema_ddl, "r", encoding="utf-8") as f:
            schema = DBSchema.from_ddl(f.read(), schema_name=Path(args.schema_ddl).stem)
            print(f"[+] Loaded schema from DDL: {len(schema.tables)} tables")
    elif args.db and Path(args.db).exists():
        schema = DBSchema.from_sqlite(args.db)
        print(f"[+] Introspected live SQLite database: {len(schema.tables)} tables")

    def run_completion(prompt_text: str):
        if version == 2:
            completion = complete_v2(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt_text,
                schema=schema,
                db_path=args.db,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                device=device,
            )
        else:
            completion = complete_v1(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt_text,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                device=device,
            )
        return completion

    if args.prompt is not None:
        comp = run_completion(args.prompt)
        print("\n" + "=" * 50)
        print(f"PROMPT:     {args.prompt}")
        print(f"COMPLETION: {comp}")
        print(f"FULL QUERY: {args.prompt}{comp}")
        print("=" * 50)
    else:
        print("\n[+] Entering interactive SQL autocomplete playground (type 'exit' or 'quit' to quit):")
        while True:
            try:
                p = input("\nSQL > ")
                if p.strip().lower() in ("exit", "quit"):
                    break
                if not p.strip():
                    continue
                comp = run_completion(p)
                print(f"[Ghost Text]: {comp}")
                print(f"[Full]:       {p}{comp}")
            except KeyboardInterrupt:
                break


if __name__ == "__main__":
    main()

