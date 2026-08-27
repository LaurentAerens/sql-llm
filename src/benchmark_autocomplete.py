import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import torch

src_dir = str(Path(__file__).resolve().parent)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from model import AutoModel
from tokenizer import SQLTokenizer
from schema_engine import DBSchema
from synthetic_generator import SQLSyntheticGenerator
from v1.autocomplete_v1 import complete_v1
from v2.autocomplete_v2 import complete_v2


def evaluate_checkpoint(
    checkpoint_path: Path,
    num_samples: int = 50,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, config, version = AutoModel.from_checkpoint(checkpoint_path, device=device)
    param_count = sum(p.numel() for p in model.parameters())

    tok_path = checkpoint_path.parent / "tokenizer.json"
    tokenizer = SQLTokenizer.load(tok_path) if tok_path.exists() else SQLTokenizer()

    schemas = SQLSyntheticGenerator.get_all_schemas()

    paren_balanced_count = 0
    fk_join_correct_count = 0
    total_fk_tests = 0
    group_by_correct_count = 0
    total_group_by_tests = 0
    total_latency_ms = 0.0

    print(f"\nEvaluating Checkpoint: {checkpoint_path.name} (v{version}, {param_count:,} params)...")

    # 1. Structural Balance & Latency Tests
    test_prompts = [
        "SELECT u.id, u.email FROM users u WHERE u.id IN (",
        "SELECT o.order_id, (CASE WHEN o.total_amount > 100 THEN 'VIP' ",
        "WITH cte AS (SELECT id, email FROM users WHERE id > 10) SELECT * FROM cte ",
        "SELECT dept_id, COUNT(doctor_id) FROM doctors GROUP BY ",
        "SELECT p.post_id, a.username FROM posts p JOIN authors a ON ",
    ]

    for i in range(num_samples):
        prompt = test_prompts[i % len(test_prompts)]
        schema = schemas[i % len(schemas)]

        t0 = time.time()
        if version == 2:
            completion = complete_v2(model, tokenizer, prompt, schema=schema, max_tokens=30, temperature=0.2, top_k=3, device=device)
        else:
            completion = complete_v1(model, tokenizer, prompt, max_tokens=30, temperature=0.2, top_k=3, device=device)
        elapsed_ms = (time.time() - t0) * 1000.0
        total_latency_ms += elapsed_ms

        full_query = prompt + completion

        # Check parenthesis balance
        open_p = full_query.count("(")
        close_p = full_query.count(")")
        if open_p == close_p or (")" in completion and close_p >= open_p):
            paren_balanced_count += 1

    # 2. Foreign Key Join Benchmark
    for schema in schemas:
        for fk in schema.foreign_keys:
            total_fk_tests += 1
            a1 = fk.from_table[0]
            a2 = fk.to_table[0]
            if a1 == a2:
                a2 = a2 + "2"
            prompt = f"SELECT {a1}.{fk.from_column}, {a2}.{fk.to_column} FROM {fk.from_table} {a1} JOIN {fk.to_table} {a2} ON "

            if version == 2:
                completion = complete_v2(model, tokenizer, prompt, schema=schema, max_tokens=20, temperature=0.0, top_k=1, device=device)
            else:
                completion = complete_v1(model, tokenizer, prompt, max_tokens=20, temperature=0.0, top_k=1, device=device)

            expected_1 = f"{a1}.{fk.from_column} = {a2}.{fk.to_column}"
            expected_2 = f"{a2}.{fk.to_column} = {a1}.{fk.from_column}"

            norm_comp = " ".join(completion.split())
            if expected_1 in norm_comp or expected_2 in norm_comp:
                fk_join_correct_count += 1

    # 3. GROUP BY Column Consistency Benchmark
    for schema in schemas:
        for tbl in schema.tables.values():
            if len(tbl.columns) >= 2:
                total_group_by_tests += 1
                c1 = tbl.columns[0].name
                c2 = tbl.columns[1].name
                prompt = f"SELECT {c1}, {c2}, COUNT(*) FROM {tbl.name} WHERE {c1} IS NOT NULL GROUP BY "

                if version == 2:
                    completion = complete_v2(model, tokenizer, prompt, schema=schema, max_tokens=20, temperature=0.0, top_k=1, device=device)
                else:
                    completion = complete_v1(model, tokenizer, prompt, max_tokens=20, temperature=0.0, top_k=1, device=device)

                norm_comp = " ".join(completion.split())
                if c1 in norm_comp and (c2 in norm_comp or "," in norm_comp):
                    group_by_correct_count += 1

    paren_acc = (paren_balanced_count / max(1, num_samples)) * 100.0
    fk_acc = (fk_join_correct_count / max(1, total_fk_tests)) * 100.0 if total_fk_tests else 0.0
    grp_acc = (group_by_correct_count / max(1, total_group_by_tests)) * 100.0 if total_group_by_tests else 0.0
    avg_lat = total_latency_ms / max(1, num_samples)

    metrics = {
        "checkpoint": str(checkpoint_path),
        "version": version,
        "parameters": param_count,
        "paren_balance_accuracy": round(paren_acc, 2),
        "fk_join_accuracy": round(fk_acc, 2),
        "group_by_consistency": round(grp_acc, 2),
        "avg_latency_ms": round(avg_lat, 2),
    }

    print("-" * 60)
    print(f"  Architecture Version:           v{version}")
    print(f"  Parameters:                     {param_count:,}")
    print(f"  Parenthesis Balance Accuracy:   {paren_acc:.1f}%")
    print(f"  Foreign Key Join Accuracy:      {fk_acc:.1f}% ({fk_join_correct_count}/{total_fk_tests})")
    print(f"  GROUP BY Consistency:           {grp_acc:.1f}% ({group_by_correct_count}/{total_group_by_tests})")
    print(f"  Average Autocomplete Latency:   {avg_lat:.2f} ms")
    print("-" * 60)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark SQL SLM Autocompletion")
    parser.add_argument("--checkpoint", type=str, default="all", help="Path to checkpoint or 'all'")
    parser.add_argument("--num_samples", type=int, default=30, help="Number of benchmark query trials")
    args = parser.parse_args()

    checkpoints = []
    if args.checkpoint == "all":
        checkpoints = list(Path("checkpoints").glob("**/sql_slm_best.pt"))
    else:
        p = Path(args.checkpoint)
        if p.exists():
            checkpoints = [p]

    if not checkpoints:
        print("[!] No checkpoints found in checkpoints/.")
        sys.exit(1)

    all_results = []
    for ckpt in checkpoints:
        res = evaluate_checkpoint(ckpt, num_samples=args.num_samples)
        all_results.append(res)


if __name__ == "__main__":
    main()

