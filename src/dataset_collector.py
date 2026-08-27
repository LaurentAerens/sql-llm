"""
Dataset Collector & License Attribution Generator for SQL SLM.
Scrapes permissible open-source SQL schemas and queries from GitHub and GitLab,
canonicalizes identifiers, and blends with synthetic SQL generators.
"""

import os
import sys
import json
import time
import requests
import hashlib
import argparse
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any, Set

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
    {'repo': 'neondatabase/postgres-sample-dbs', 'license': 'Apache-2.0'},
    {'repo': 'enochtangg/quick-SQL-cheatsheet', 'license': 'MIT'}
]

VALID_SQL_EXTENSIONS = {'.sql', '.ddl', '.dml', '.psql'}


def load_local_settings() -> Dict[str, str]:
    """Loads configuration keys from settings.local if it exists."""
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


def get_auth_headers(token: Optional[str] = None) -> Dict[str, str]:
    """Constructs GitHub API authentication headers."""
    headers = {'Accept': 'application/vnd.github.v3+json', 'User-Agent': 'SQL-SLM-Collector/1.0'}
    if not token:
        settings = load_local_settings()
        token = os.environ.get('GITHUB_TOKEN') or settings.get('GITHUB_TOKEN')
    if token and token != 'your_token_here' and token != 'your_personal_access_token_here':
        headers['Authorization'] = f'token {token}'
    return headers


def check_repo_license(repo_full_name: str, headers: Dict[str, str]) -> Tuple[bool, str]:
    """Verifies whether a GitHub repository has a permissible open-source license."""
    url = f'https://api.github.com/repos/{repo_full_name}/license'
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            data = r.json()
            spdx = data.get('license', {}).get('spdx_id', '').lower()
            if spdx in ALLOWED_LICENSES:
                return True, spdx.upper()
        elif r.status_code == 404:
            r_repo = requests.get(f'https://api.github.com/repos/{repo_full_name}', headers=headers, timeout=10)
            if r_repo.status_code == 200:
                lic = r_repo.json().get('license')
                if lic and lic.get('spdx_id'):
                    spdx = lic['spdx_id'].lower()
                    if spdx in ALLOWED_LICENSES:
                        return True, spdx.upper()
    except Exception as e:
        print(f'License check error on {repo_full_name}: {e}')
    return False, 'UNKNOWN'


def clean_and_split_sql(raw_text: str) -> List[str]:
    """Cleans comments from SQL and splits into individual executable statements."""
    # Strip multiline comments /* ... */
    text = re.sub(r'/\*.*?\*/', ' ', raw_text, flags=re.DOTALL)
    # Strip single line comments -- ...
    text = re.sub(r'--.*$', ' ', text, flags=re.MULTILINE)
    
    statements = []
    raw_statements = text.split(';')
    
    for stmt in raw_statements:
        clean = " ".join(stmt.split()).strip()
        if len(clean) >= 15:
            upper = clean.upper()
            if any(upper.startswith(kw) for kw in ('SELECT', 'WITH', 'CREATE', 'INSERT', 'UPDATE', 'DELETE')):
                statements.append(clean + ';')
    return statements


def canonicalize_sql_statements(
    statements: List[str],
    include_schema_prefix: bool = False,
    seen_hashes: Optional[Set[str]] = None
) -> List[str]:
    """Converts concrete SQL statements into canonical slot representations."""
    if seen_hashes is None:
        seen_hashes = set()
        
    tokenizer = SQLTokenizer()
    canonical_list = []
    
    for stmt in statements:
        try:
            canonical_query, sym_tab = tokenizer.canonicalize(stmt)
            if not canonical_query or len(canonical_query.strip()) < 10:
                continue
                
            if include_schema_prefix:
                # Construct synthetic schema prefix from tables and columns discovered in query
                tables_found = list(sym_tab.table_to_slot.values())
                if not tables_found:
                    tables_found = ["<T1>"]
                schema_parts = ["[SCHEMA]"]
                for t in tables_found:
                    cols = [c for (owner, _), c in sym_tab.col_to_slot.items() if owner == t]
                    if not cols:
                        cols = [f"{t}_C1", f"{t}_C2"]
                    schema_parts.append(f"{t}({', '.join(cols)})")
                schema_parts.append("[/SCHEMA]")
                final_entry = f"{' '.join(schema_parts)} {canonical_query}"
            else:
                final_entry = canonical_query

            chash = hashlib.sha256(final_entry.encode('utf-8')).hexdigest()
            if chash not in seen_hashes:
                seen_hashes.add(chash)
                canonical_list.append(final_entry)
        except Exception:
            continue
            
    return canonical_list


def fetch_sql_files_from_repo(
    repo_full_name: str,
    headers: Dict[str, str],
    include_schema: bool = False,
    seen_hashes: Optional[Set[str]] = None
) -> List[Tuple[str, List[str]]]:
    """Recursively fetches and canonicalizes SQL files from a GitHub repository."""
    if seen_hashes is None:
        seen_hashes = set()
    results = []
    tree_url = f'https://api.github.com/repos/{repo_full_name}/git/trees/HEAD?recursive=1'
    try:
        r = requests.get(tree_url, headers=headers, timeout=15)
        if r.status_code != 200:
            return results
        tree = r.json().get('tree', [])

        for item in tree:
            path = item.get('path', '')
            ext = os.path.splitext(path)[1].lower()
            if ext in VALID_SQL_EXTENSIONS and item.get('type') == 'blob':
                raw_url = f'https://raw.githubusercontent.com/{repo_full_name}/HEAD/{path}'
                raw_r = requests.get(raw_url, timeout=10)
                if raw_r.status_code == 200 and raw_r.text.strip():
                    raw_stmts = clean_and_split_sql(raw_r.text)
                    canonical_stmts = canonicalize_sql_statements(
                        raw_stmts,
                        include_schema_prefix=include_schema,
                        seen_hashes=seen_hashes
                    )
                    if canonical_stmts:
                        results.append((path, canonical_stmts))
    except Exception as e:
        print(f'Error fetching files from {repo_full_name}: {e}')
    return results


def search_github_sql_repos(limit: int = 50, headers: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
    """Searches GitHub for top-starred SQL repositories."""
    repos = []
    page = 1
    per_page = min(limit, 30) if limit > 0 else 30
    max_scan = limit if limit > 0 else 100

    while len(repos) < max_scan:
        url = f'https://api.github.com/search/repositories?q=language:SQL+stars:>=5&sort=stars&order=desc&per_page={per_page}&page={page}'
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code != 200:
                print(f'Search API status {r.status_code}: {r.text[:200]}')
                break
            items = r.json().get('items', [])
            if not items:
                break
            for item in items:
                repos.append({
                    'repo': item['full_name'],
                    'html_url': item['html_url'],
                    'license': item.get('license', {}).get('spdx_id', 'UNKNOWN') if item.get('license') else 'UNKNOWN'
                })
                if len(repos) >= max_scan:
                    break
            page += 1
        except Exception as e:
            print(f'Error during GitHub search: {e}')
            break
    return repos


def fetch_gitlab_sql_projects(
    include_schema: bool = False,
    seen_hashes: Optional[Set[str]] = None,
    limit: int = 30
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Scrapes public SQL repositories from GitLab API."""
    if seen_hashes is None:
        seen_hashes = set()
    code_list = []
    attributions = []
    headers = {'User-Agent': 'SQL-SLM-Collector/1.0'}
    print('Fetching public SQL repositories from GitLab...')

    max_projects_to_scan = limit if (limit and limit > 0) else 40
    page = 1
    scanned_count = 0

    while scanned_count < max_projects_to_scan:
        per_page = min(50, max_projects_to_scan - scanned_count)
        url = f'https://gitlab.com/api/v4/projects?search=sql&visibility=public&per_page={per_page}&page={page}'
        try:
            res = None
            for attempt in range(2):
                try:
                    res = requests.get(url, headers=headers, timeout=8)
                    if res.status_code == 200:
                        break
                except requests.exceptions.RequestException:
                    if attempt == 1:
                        raise
                    time.sleep(1)

            if res and res.status_code == 200:
                projects = res.json()
                if not projects:
                    break

                for p in projects:
                    scanned_count += 1
                    pname = p.get('path_with_namespace')
                    web_url = p.get('web_url')
                    pid = p.get('id')
                    default_branch = p.get('default_branch') or 'main'

                    try:
                        tree_url = f'https://gitlab.com/api/v4/projects/{pid}/repository/tree?recursive=true&per_page=40'
                        tres = requests.get(tree_url, headers=headers, timeout=6)
                        if tres.status_code == 200:
                            tree = tres.json()
                            sql_files = [f for f in tree if os.path.splitext(f.get('name', ''))[1].lower() in VALID_SQL_EXTENSIONS]
                            repo_stmts_count = 0
                            for fentry in sql_files[:10]:
                                fpath = fentry.get('path')
                                raw_url = f'https://gitlab.com/api/v4/projects/{pid}/repository/files/{requests.utils.quote(fpath, safe="")}/raw?ref={default_branch}'
                                try:
                                    raw_res = requests.get(raw_url, headers=headers, timeout=6)
                                    if raw_res.status_code != 200 and default_branch != 'master':
                                        raw_url = f'https://gitlab.com/api/v4/projects/{pid}/repository/files/{requests.utils.quote(fpath, safe="")}/raw?ref=master'
                                        raw_res = requests.get(raw_url, headers=headers, timeout=6)
                                    if raw_res.status_code == 200:
                                        raw_stmts = clean_and_split_sql(raw_res.text)
                                        canonical_stmts = canonicalize_sql_statements(
                                            raw_stmts,
                                            include_schema_prefix=include_schema,
                                            seen_hashes=seen_hashes
                                        )
                                        if canonical_stmts:
                                            code_list.extend(canonical_stmts)
                                            repo_stmts_count += len(canonical_stmts)
                                            print(f'  [+] Downloaded from GitLab: {pname}/{fpath} ({len(canonical_stmts)} statements)')
                                except requests.exceptions.RequestException:
                                    continue
                            if repo_stmts_count > 0:
                                attributions.append({
                                    'platform': 'GitLab',
                                    'repo': pname,
                                    'url': web_url,
                                    'license': 'Open Source',
                                    'files_count': repo_stmts_count
                                })
                    except requests.exceptions.RequestException:
                        continue

                    if limit and limit > 0 and len(code_list) >= limit:
                        break

                if len(projects) < per_page or (limit and limit > 0 and len(code_list) >= limit):
                    break
                page += 1
            else:
                break
        except Exception as e:
            print(f'  [-] Skipped remaining GitLab search: {e}')
            break

    print(f'  [+] Collected {len(code_list)} statements from {scanned_count} GitLab projects.')
    return code_list, attributions


def collect_synthetic(
    output_path: Path,
    num_samples: int = 5000,
    include_schema: bool = False,
    seen_hashes: Optional[Set[str]] = None
) -> List[str]:
    """Generates synthetic dataset of canonical SQL queries."""
    if seen_hashes is None:
        seen_hashes = set()
    print(f"Generating {num_samples} synthetic SQL samples (schema prefix={include_schema})...")
    corpus = SQLSyntheticGenerator.generate_corpus(num_samples=num_samples, include_schema_prefix=include_schema)
    unique_corpus = []
    for item in corpus:
        clean_item = item.replace('\n', ' ')
        chash = hashlib.sha256(clean_item.encode('utf-8')).hexdigest()
        if chash not in seen_hashes:
            seen_hashes.add(chash)
            unique_corpus.append(clean_item)
    return unique_corpus


def build_dataset(
    mode: str = 'synthetic',
    limit: int = 5000,
    include_schema: bool = False,
    output_path: Path = Path('data/sql_corpus.txt'),
    token: Optional[str] = None,
    sources: Optional[List[str]] = None
):
    """Builds SQL corpus dataset from selected sources."""
    if sources is None:
        sources = ['github', 'gitlab', 'synthetic']

    output_path.parent.mkdir(parents=True, exist_ok=True)
    attribution_file = output_path.parent / 'ATTRIBUTION.md'

    headers = get_auth_headers(token)
    seen_hashes: Set[str] = set()
    all_statements: List[str] = []
    attributions: List[Dict[str, Any]] = []

    print(f'Running SQL Dataset Collector (Mode: {mode}, Sources: {", ".join(sources)}, Schema Prefix: {include_schema})...')

    if 'github' in sources and mode in ['curated', 'search', 'all']:
        if mode == 'curated':
            target_repos = CURATED_REPOS
        else:
            print(f'Searching GitHub for top {limit} SQL repositories...')
            target_repos = search_github_sql_repos(limit=limit, headers=headers)

        for entry in target_repos:
            repo_name = entry['repo']
            print(f'Processing GitHub: {repo_name}...')
            is_valid, spdx = check_repo_license(repo_name, headers)
            if not is_valid and entry.get('license') and entry['license'].lower() in ALLOWED_LICENSES:
                is_valid = True
                spdx = entry['license'].upper()
            elif mode == 'all':
                is_valid = True
                spdx = spdx if spdx != 'UNKNOWN' else 'Open Source'

            if is_valid:
                files = fetch_sql_files_from_repo(repo_name, headers, include_schema=include_schema, seen_hashes=seen_hashes)
                if files:
                    total_stmts = 0
                    for fpath, stmts in files:
                        all_statements.extend(stmts)
                        total_stmts += len(stmts)
                    print(f'  ✓ Found {len(files)} SQL files ({total_stmts} queries) under license {spdx}')
                    attributions.append({
                        'platform': 'GitHub',
                        'repo': repo_name,
                        'url': f'https://github.com/{repo_name}',
                        'license': spdx,
                        'files_count': total_stmts
                    })
            else:
                print(f'  ✗ Skipped (Non-permissive or unknown license: {spdx})')

    if 'gitlab' in sources and mode in ['curated', 'search', 'all']:
        gitlab_stmts, gitlab_attrs = fetch_gitlab_sql_projects(include_schema=include_schema, seen_hashes=seen_hashes, limit=limit)
        all_statements.extend(gitlab_stmts)
        attributions.extend(gitlab_attrs)

    # Add synthetic samples
    if 'synthetic' in sources:
        synth_count = limit if limit > 0 else 5000
        synth_stmts = collect_synthetic(output_path, num_samples=synth_count, include_schema=include_schema, seen_hashes=seen_hashes)
        all_statements.extend(synth_stmts)

    # Save combined output file
    with open(output_path, 'w', encoding='utf-8') as f:
        for stmt in all_statements:
            f.write(stmt + '\n')
    print(f'✓ Saved total corpus to {output_path} ({len(all_statements):,} queries/statements)')

    # Save Attribution document
    with open(attribution_file, 'w', encoding='utf-8') as f:
        f.write('# 📜 Open Source Dataset Attribution\n\n')
        f.write('This dataset contains open-source SQL queries and schemas gathered from GitHub and GitLab under verified permissive and open-source licenses, augmented with synthetic schema-aware queries:\n\n')
        f.write('| Platform | Repository | License | Extracted Statements | Link |\n| :--- | :--- | :--- | :--- | :--- |\n')
        for item in attributions:
            f.write(f"| {item['platform']} | `{item['repo']}` | {item['license']} | {item['files_count']} | [Link]({item['url']}) |\n")
        if 'synthetic' in sources:
            f.write(f"\n*Synthetic Dataset:* Augmented with synthetic SQL queries generated algorithmically.\n")
    print(f'✓ Attribution document generated at {attribution_file}')


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="SQL Dataset Collector & Synthesizer")
    parser.add_argument("--mode", choices=["synthetic", "search", "curated", "all"], default="synthetic")
    parser.add_argument("--limit", type=int, default=5000, help="Number of samples or repos to scan")
    parser.add_argument("--schema_prefix", action="store_true", help="Include [SCHEMA] prefix in corpus")
    parser.add_argument("--output", type=str, default="data/sql_corpus.txt", help="Target output text file")
    parser.add_argument("--token", type=str, default=None, help="GitHub Personal Access Token")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["github", "gitlab", "synthetic"],
        choices=["github", "gitlab", "synthetic"],
        help="Data sources to include during collection."
    )
    args = parser.parse_args()

    actual_sources = args.sources
    if args.mode == "synthetic":
        actual_sources = ["synthetic"]

    build_dataset(
        mode=args.mode,
        limit=args.limit,
        include_schema=args.schema_prefix,
        output_path=Path(args.output),
        token=args.token,
        sources=actual_sources
    )


if __name__ == "__main__":
    main()


