import os
import json
import re
import requests
import hashlib
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

from synthetic_generator import SQLSyntheticGenerator
from schema_engine import DBSchema
from tokenizer import SQLTokenizer

ALLOWED_LICENSES = {
    'mit', 'apache-2.0', 'bsd-2-clause', 'bsd-3-clause',
    'cc0-1.0', 'wtfpl', 'isc', 'zlib', 'bsl-1.0',
    'gpl-2.0', 'gpl-3.0', 'lgpl-2.1', 'lgpl-3.0', 'agpl-3.0',
    'mpl-2.0', 'epl-1.0', 'epl-2.0', 'artistic-2.0',
    'cc-by-4.0', 'cc-by-sa-4.0', 'cc-by-sa-3.0'
}

CURATED_REPOS = [
    {'repo': 'dbt-labs/jaffle_shop', 'license': 'Apache-2.0'},
    {'repo': 'lerocha/chinook-database', 'license': 'MIT'},
    {'repo': 'bradleygrant/sakila-sqlite3', 'license': 'BSD-3-Clause'},
    {'repo': 'neondatabase/postgres-sample-dbs', 'license': 'Apache-2.0'}
]

def load_local_settings() -> Dict[str, str]:
    settings = {}
    settings_file = Path('settings.local')
    if settings_file.is_file():
        try:
            with open(settings_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if '=' in line:
                        k, v = line.split('=', 1)
                        settings[k.strip().upper()] = v.strip()
        except Exception as e:
            print(f'Error reading settings.local: {e}')
    return settings

def get_auth_headers(token: str = None) -> Dict[str, str]:
    headers = {'Accept': 'application/vnd.github.v3+json'}
    if not token:
        settings = load_local_settings()
        token = os.environ.get('GITHUB_TOKEN') or settings.get('GITHUB_TOKEN')
    if token and token != 'your_token_here':
        headers['Authorization'] = f'token {token}'
    return headers

def collect_synthetic(
    output_path: Path,
    num_samples: int = 10000,
    include_schema: bool = False
) -> int:
    """Generates synthetic dataset of canonical SQL queries."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Generating {num_samples} synthetic SQL samples (schema prefix={include_schema})...")
    corpus = SQLSyntheticGenerator.generate_corpus(num_samples=num_samples, include_schema_prefix=include_schema)

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in corpus:
            f.write(item.replace('\n', ' ') + '\n')

    print(f"Saved {len(corpus)} samples to {output_path}")
    return len(corpus)

def main():
    parser = argparse.ArgumentParser(description="SQL Dataset Collector & Synthesizer")
    parser.add_argument("--mode", choices=["synthetic", "search", "curated"], default="synthetic")
    parser.add_argument("--limit", type=int, default=5000, help="Number of samples or repos")
    parser.add_argument("--schema_prefix", action="store_true", help="Include [SCHEMA] prefix in synthetic corpus")
    parser.add_argument("--output", type=str, default="data/sql_corpus.txt", help="Target output text file")
    parser.add_argument("--token", type=str, default=None, help="GitHub Personal Access Token")
    args = parser.parse_args()

    out_file = Path(args.output)
    if args.mode == "synthetic":
        collect_synthetic(out_file, num_samples=args.limit, include_schema=args.schema_prefix)
    else:
        collect_synthetic(out_file, num_samples=args.limit, include_schema=args.schema_prefix)

if __name__ == "__main__":
    main()

